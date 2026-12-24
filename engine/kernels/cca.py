"""Fused CCA for one decode pass of one request (24 rows: 8 verify at P..P+7, 16 canvas at P+1..P+16).

One program per (row, head-of-10). Head h<8 is a q head, h>=8 is kv head h-8. Reads the raw projection p[24,1536],
the ring history x(P-2), x(P-1), v_del(P-1); writes q, K/V (verify rows -> cache slots P+j, canvas -> scratch),
and the verify rows' ring entries. Canvas history continues from the anchor: x(P-1), x(P)=verify row 0, v_del(P).
Math (docs/reference_algorithm.md 2.4): depthwise conv (k=2, bf16 out) -> grouped conv (k=2, fp32) -> + raw residual
-> L2 norm * sqrt(128) (* temp for keys) -> NeoX RoPE on dims 0..63 -> bf16.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT

RING = 16


@triton.jit
def _ld_x(p_ptr, xring_ptr, src_row, ring_pos, ch):
    """x vector (128 channels at `ch`) from p row `src_row` if >= 0, else from ring position `ring_pos` (zero if <0)."""
    from_p = src_row >= 0
    vp = tl.load(p_ptr + tl.maximum(src_row, 0) * 1536 + ch).to(tl.float32)
    slot = ((ring_pos % 16) + 16) % 16
    vr = tl.load(xring_ptr + slot * 1280 + ch).to(tl.float32)
    vr = tl.where(ring_pos >= 0, vr, 0.0)
    return tl.where(from_p, vp, vr)


@triton.jit
def _cca_kernel(p_ptr, xring_ptr, vdring_ptr, pos_ptr, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr,
                q_ptr, kcache_ptr, vcache_ptr, kc_ptr, vc_ptr):
    r = tl.program_id(0)          # 0..23
    h = tl.program_id(1)          # 0..9
    P = tl.load(pos_ptr)
    is_v = r < 8
    c = r - 8
    # source rows (p row index, or -1 => ring at position ring_pos)
    src0 = r
    src1 = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
    src2 = tl.where(is_v, tl.where(r >= 2, r - 2, -1), tl.where(c >= 2, r - 2, tl.where(c == 1, 0, -1)))
    rp1 = P + r - 1                                   # verify only (ring position of x(t-1))
    rp2 = tl.where(is_v, P + r - 2, P - 1)            # verify: x(t-2); canvas c==0: x(P-1)
    oi = tl.arange(0, 4)[:, None] * 32 + tl.arange(0, 32)[None, :]                      # [4,32] out index
    y = tl.zeros([4, 32], tl.float32)
    for ic in tl.static_range(4):
        offs_i = ic * 32 + tl.arange(0, 32)
        chi = h * 128 + offs_i
        x0 = _ld_x(p_ptr, xring_ptr, src0, 0, chi)
        x1 = _ld_x(p_ptr, xring_ptr, src1, rp1, chi)
        x2 = _ld_x(p_ptr, xring_ptr, src2, rp2, chi)
        w0 = tl.load(dw_ptr + chi * 2).to(tl.float32)
        w1 = tl.load(dw_ptr + chi * 2 + 1).to(tl.float32)
        b = tl.load(db_ptr + chi).to(tl.float32)
        d_prev = (w0 * x2 + w1 * x1 + b).to(tl.bfloat16).to(tl.float32)
        d_cur = (w0 * x1 + w1 * x0 + b).to(tl.bfloat16).to(tl.float32)
        # grouped conv: y[o] += sum_i d_prev[i] G[h,0,i,o] + d_cur[i] G[h,1,i,o]
        g0 = tl.load(gw_ptr + ((h * 2 + 0) * 128 + offs_i[:, None, None]) * 128 + oi[None, :, :]).to(tl.float32)
        y += tl.sum(d_prev[:, None, None] * g0, 0)
        g1 = tl.load(gw_ptr + ((h * 2 + 1) * 128 + offs_i[:, None, None]) * 128 + oi[None, :, :]).to(tl.float32)
        y += tl.sum(d_cur[:, None, None] * g1, 0)
    y += tl.load(gb_ptr + h * 128 + oi).to(tl.float32)
    # residual from raw projections of this row
    is_q = h < 8
    kvh = tl.where(is_q, h // 4, h - 8)
    k_raw = tl.load(p_ptr + r * 1536 + 1024 + kvh * 128 + oi).to(tl.float32)
    q_own = tl.load(p_ptr + r * 1536 + tl.minimum(h, 7) * 128 + oi).to(tl.float32)
    qb = p_ptr + r * 1536 + (kvh * 4) * 128 + oi
    q_mean = (tl.load(qb).to(tl.float32) + tl.load(qb + 128).to(tl.float32) + tl.load(qb + 256).to(tl.float32)
              + tl.load(qb + 384).to(tl.float32)) * 0.25
    y += 0.5 * (tl.where(is_q, q_own, q_mean) + k_raw)
    nrm = tl.sqrt(tl.sum(tl.sum(y * y, 1), 0))
    y = y * (11.313708498984761 / tl.maximum(nrm, 1e-12))
    tmp = tl.load(temp_ptr + kvh).to(tl.float32)
    y = tl.where(is_q, y, y * tmp)
    # NeoX RoPE on dims 0..63: rows 0,1 of the [4,32] layout
    pos = tl.where(is_v, P + r, P + 1 + c).to(tl.float32)
    ang = pos * tl.load(invf_ptr + tl.arange(0, 32))
    cs, sn = tl.cos(ang), tl.sin(ang)
    rid = tl.arange(0, 4)[:, None]
    a = tl.sum(tl.where(rid == 0, y, 0.0), 0)
    bb = tl.sum(tl.where(rid == 1, y, 0.0), 0)
    ra = a * cs - bb * sn
    rb = bb * cs + a * sn
    y = tl.where(rid == 0, ra[None, :], tl.where(rid == 1, rb[None, :], y))
    yb = y.to(tl.bfloat16)
    if is_q:
        tl.store(q_ptr + (r * 8 + h) * 128 + oi, yb)
    else:
        # K, and V for this kv head
        if kvh == 0:
            v = tl.load(p_ptr + r * 1536 + 1280 + oi)
        else:
            # v_del(t-1): verify j>=1 -> p[j-1]; j==0 -> ring(P-1); canvas c>=1 -> p[r-1]; c==0 -> p[0] (v_del(P))
            vsrc = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
            vp = tl.load(p_ptr + tl.maximum(vsrc, 0) * 1536 + 1408 + oi)
            slot = (((P - 1) % 16) + 16) % 16
            vr = tl.load(vdring_ptr + slot * 128 + oi)
            vr = tl.where(P - 1 >= 0, vr, 0.0).to(tl.bfloat16)
            v = tl.where(vsrc >= 0, vp, vr)
        if is_v:
            tl.store(kcache_ptr + ((P + r) * 2 + kvh) * 128 + oi, yb)
            tl.store(vcache_ptr + ((P + r) * 2 + kvh) * 128 + oi, v)
        else:
            tl.store(kc_ptr + (c * 2 + kvh) * 128 + oi, yb)
            tl.store(vc_ptr + (c * 2 + kvh) * 128 + oi, v)


@triton.jit
def _cca_tc_pre_kernel(p_ptr, xring_ptr, vdring_ptr, pos_ptr, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr, q_ptr,
                       kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, PDL: tl.constexpr, PS: tl.constexpr = 1536,
                       gy_ptr=None, gv_ptr=None, CG: tl.constexpr = False, CC: tl.constexpr = 16,
                       OFF: tl.constexpr = 0):
    """CCA with everything that does not depend on the qkv GEMM issued before the PDL wait: position,
    ring history x(P-2), x(P-1), v_del(P-1) (written by this layer's CCA in an earlier pass; slots this launch never
    writes), conv/norm parameters and the RoPE cos/sin. After the wait only the projection rows p are read.
    Loaded ring values are only consumed after the wait."""
    h = tl.program_id(0)
    gbase0 = gw_ptr + h * 2 * 128 * 128
    gin0 = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    g0 = tl.load(gbase0 + gin0)
    g1 = tl.load(gbase0 + 128 * 128 + gin0)
    r = tl.program_id(1) * 16 + tl.arange(0, 16)
    rmask = r < 8 + CC
    P = tl.load(pos_ptr)
    is_v = r < 8
    c = r - 8
    o = tl.arange(0, 128)
    ch = h * 128 + o
    src1 = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
    src2 = tl.where(is_v, tl.where(r >= 2, r - 2, -1), tl.where(c >= 2, r - 2, tl.where(c == 1, 0, -1)))
    rp1 = P + r - 1
    rp2 = tl.where(is_v, P + r - 2, P - 1)
    s1 = ((rp1 % 16) + 16) % 16
    s2 = ((rp2 % 16) + 16) % 16
    ur1 = (src1 < 0) & (rp1 >= 0) & rmask
    ur2 = (src2 < 0) & (rp2 >= 0) & rmask
    xr1 = tl.load(xring_ptr + s1[:, None] * 1280 + ch[None, :], mask=ur1[:, None], other=0.0)
    xr2 = tl.load(xring_ptr + s2[:, None] * 1280 + ch[None, :], mask=ur2[:, None], other=0.0)
    w0 = tl.load(dw_ptr + ch * 2).to(tl.float32)[None, :]
    w1 = tl.load(dw_ptr + ch * 2 + 1).to(tl.float32)[None, :]
    b = tl.load(db_ptr + ch).to(tl.float32)[None, :]
    gb = tl.load(gb_ptr + h * 128 + o).to(tl.float32)[None, :]
    is_q = h < 8
    kvh = tl.where(is_q, h // 4, h - 8)
    tmp = tl.load(temp_ptr + kvh).to(tl.float32)
    pos = tl.where(is_v, P + r, P + (1 + OFF) + c).to(tl.float32)
    ang = pos[:, None] * tl.load(invf_ptr + tl.arange(0, 32))[None, :]
    cs, sn = tl.cos(ang), tl.sin(ang)
    slot = (((P - 1) % 16) + 16) % 16
    vr = tl.load(vdring_ptr + slot * 128 + o, mask=(P - 1 >= 0) & (o >= 0), other=0.0)   # consumed after the wait
    if CG:      # trained canvas offsets (engine/drafter.py): the projection is linear, so they are a constant per canvas row
        cgm = ((c >= 0) & rmask)[:, None]
        gb = gb + tl.load(gy_ptr + (c[:, None] * 10 + h) * 128 + o[None, :], mask=cgm, other=0.0)
        gv = tl.load(gv_ptr + (c[:, None] * 2 + tl.maximum(h - 8, 0)) * 128 + o[None, :], mask=cgm & (h >= 8), other=0.0)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    rowp = p_ptr + r[:, None] * PS
    km = rmask[:, None]
    x0 = tl.load(rowp + ch[None, :], mask=km, other=0.0).to(tl.float32)
    fp1 = (src1 >= 0) & rmask
    fp2 = (src2 >= 0) & rmask
    xp1 = tl.load(p_ptr + tl.maximum(src1, 0)[:, None] * PS + ch[None, :], mask=fp1[:, None], other=0.0)
    xp2 = tl.load(p_ptr + tl.maximum(src2, 0)[:, None] * PS + ch[None, :], mask=fp2[:, None], other=0.0)
    kr = tl.load(rowp + 1024 + kvh * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    # the K-head programs' V rows with the other loads (else they are a round trip at the very end)
    vsrc_ = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
    v0_ = tl.load(rowp + 1280 + o[None, :], mask=km & ((h - 8) == 0), other=0.0)
    vp_ = tl.load(p_ptr + tl.maximum(vsrc_, 0)[:, None] * PS + 1408 + o[None, :],
                  mask=(((vsrc_ >= 0) & rmask) & ((h - 8) == 1))[:, None], other=0.0)
    v_pre = tl.where(h == 8, v0_, tl.where((vsrc_ >= 0)[:, None], vp_, vr[None, :]))
    # and the v_del ring rows of program h == 9 (else a second round trip before its conv)
    vd_pre = tl.load(rowp + 1408 + o[None, :], mask=((is_v & rmask) & (h == 9))[:, None], other=0.0)
    if is_q:
        own = tl.load(rowp + h * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    else:
        qb = rowp + kvh * 4 * 128
        own = (tl.load(qb + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 256 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 384 + o[None, :], mask=km, other=0.0).to(tl.float32)) * 0.25
    vrows = is_v & rmask
    tl.store(xring_ptr + ((P + r) % 16)[:, None] * 1280 + ch[None, :], x0.to(tl.bfloat16), mask=vrows[:, None])
    if h == 9:
        vd_now = vd_pre
        tl.store(vdring_ptr + ((P + r) % 16)[:, None] * 128 + o[None, :], vd_now, mask=vrows[:, None])
    x1 = tl.where(fp1[:, None], xp1, xr1).to(tl.float32)
    x2 = tl.where(fp2[:, None], xp2, xr2).to(tl.float32)
    d_prev = (w0 * x2 + w1 * x1 + b).to(tl.bfloat16)
    d_cur = (w0 * x1 + w1 * x0 + b).to(tl.bfloat16)
    y = tl.dot(d_prev, g0) + tl.dot(d_cur, g1)
    y += gb
    y += 0.5 * (own + kr)
    sc = 11.313708498984761 / tl.maximum(tl.sqrt(tl.sum(y * y, 1)), 1e-12)
    sc = tl.where(is_q, sc, sc * tmp)
    y = y * sc[:, None]
    ya = tl.reshape(tl.permute(tl.reshape(y, [16, 4, 32]), (0, 2, 1)), [16, 32, 2, 2])
    y_a, y_b = tl.split(ya)
    g0_, g2_ = tl.split(y_a)
    g1_, g3_ = tl.split(y_b)
    r0 = g0_ * cs - g1_ * sn
    r1 = g1_ * cs + g0_ * sn
    yy = tl.join(tl.join(r0, g2_), tl.join(r1, g3_))
    out = tl.reshape(tl.permute(tl.reshape(yy, [16, 32, 4]), (0, 2, 1)), [16, 128])
    ob = out.to(tl.bfloat16)
    vm = is_v & rmask
    cm = (r >= 8) & rmask
    if is_q:
        tl.store(q_ptr + (r[:, None] * 8 + h) * 128 + o[None, :], ob, mask=rmask[:, None])
    else:
        v = v_pre
        if CG:
            v = (v.to(tl.float32) + gv).to(tl.bfloat16)
        tl.store(kcache_ptr + ((P + r)[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=vm[:, None])
        tl.store(vcache_ptr + ((P + r)[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=vm[:, None])
        tl.store(kc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=cm[:, None])
        tl.store(vc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=cm[:, None])
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _ring_write_kernel(p_ptr, xring_ptr, vdring_ptr, pos_ptr, PDL: tl.constexpr):
    if PDL:
        gdc_wait()
    """Commit verify rows' raw q|k (1280) and v_del (128) to the ring. Run after _cca_kernel (reads old slots)."""
    j = tl.program_id(0)
    P = tl.load(pos_ptr)
    slot = (P + j) % 16
    offs = tl.arange(0, 2048)
    m = offs < 1280
    tl.store(xring_ptr + slot * 1280 + offs, tl.load(p_ptr + j * 1536 + offs, mask=m), mask=m)
    o2 = tl.arange(0, 128)
    tl.store(vdring_ptr + slot * 128 + o2, tl.load(p_ptr + j * 1536 + 1408 + o2))
    if PDL:
        gdc_launch_dependents()


def cca_decode_v1(p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc):
    _cca_kernel[(24, 10)](p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc,
                          num_warps=4)
    _ring_write_kernel[(8,)](p, x_ring, vd_ring, pos, num_warps=4, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)


def cca_decode(p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc, gy=None, gv=None,
               nc: int = 16, off: int = 0):
    """Tensor-core CCA; also commits the verify rows' ring entries (no separate ring-write launch).
    p may be wider than 1536 (router-fold columns appended); its row stride is taken from the tensor."""
    # weights loaded before the PDL wait, 16 warps: -0.13 ms/pass vs loading them after it (8 warps -0.015, 32 -0.07)
    _cca_tc_pre_kernel[(10, triton.cdiv(8 + nc, 16))](p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q,
                                k_cache, v_cache, kc, vc, CC=nc, OFF=off,
                                num_warps=16, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT, PS=p.stride(0),
                                **(dict(gy_ptr=gy, gv_ptr=gv, CG=True) if gy is not None else {}))
