"""Kernels for the batched decode pass (engine/batched.py): NB requests x 24 rows in one forward.

Row layout of a pass with NB requests (NB = the captured batch bucket):
  rows [0, 8 NB)            verify rows: request b, row j (position P_b + j)   -> row b * 8 + j
  rows [8 NB, 24 NB)        canvas rows: request b, canvas c (P_b + 1 + c)     -> row 8 NB + b * 16 + c
so the lm_head input (verify rows) and the draft-head input (canvas rows) are contiguous row blocks.
Requests are compacted to batch positions 0..nact-1 (nact read from device memory); positions >= nact of the bucket
are padding: they skip all state writes and their attention output is zero (rows stay finite).
Per-request KV cache / CCA rings live in slots (slot = slots[b]): k_cache[l] [NSLOT, S, 2, 128], ring [NSLOT, 16, *].

Numerics are the single-request kernels' (kernels/cca.py, attention.py, moe.py, verify.py, draft.py): same roundings;
only accumulation order differs where a GEMM is tiled differently.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT
from .noise import draft_hash, draft_key, draft_lnexp_h, noise_id
from .verify import _KEY_ETA, _KEY_RESID, _sys_fence

_NEG = tl.constexpr(-3.0e38)
_EPS = tl.constexpr(1e-5)
_LOG2E = 1.4426950408889634


@triton.jit
def _grow(b, r, NB, CC: tl.constexpr, VR: tl.constexpr = 8):
    """global row of local row r (0 .. VR + CC - 1) of request b; VR: verify rows per request"""
    return tl.where(r < VR, b * VR + r, NB * VR + b * CC + (r - VR))


@triton.jit
def _cgrow(ptr, r, QC, W: tl.constexpr, offs, CC: tl.constexpr):
    """trained canvas offsets (engine/drafter.py) of pass row r: row (r - QC) % CC of ptr [CC, W]; 0 on verify rows"""
    return tl.load(ptr + ((r - QC) % CC) * W + offs, mask=r >= QC, other=0.0)


# --------------------------------------------------------------------------------------------- embed + norm
@triton.jit(do_not_specialize=['NTOK'])
def _bembed_kernel(tok_ptr, emb_ptr, b_ptr, s_ptr, w_ptr, res_ptr, out_ptr, inv_ptr, NTOK, MASK_ID: tl.constexpr,
                   N: tl.constexpr, EL: tl.constexpr = False, ge_ptr=None, CG: tl.constexpr = False,
                   CC: tl.constexpr = 16, VR: tl.constexpr = 8):
    """_embed_norm_kernel (glue.py) for the batched row layout: rows < NTOK read tok[r] (verify rows: tok_v[b * 8 + j]),
    the rest (canvas rows) MASK."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    t = tl.minimum(r, NTOK - 1)
    if VR != 8:       # tok_v keeps 8 tokens per request
        t = t // VR * 8 + t % VR
    t = tl.load(tok_ptr + t).to(tl.int64)
    t = tl.where(r < NTOK, t, MASK_ID)
    e = tl.load(emb_ptr + t * N + offs).to(tl.float32)
    h = (e + tl.load(b_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    h = (h * tl.load(s_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if CG:
        h += _cgrow(ge_ptr, r, NTOK, N, offs, CC)
    if EL:
        tl.store(res_ptr + r * N + offs, h, eviction_policy="evict_last")
    else:
        tl.store(res_ptr + r * N + offs, h)
    xn = h.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    y = (xn * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * N + offs, (y * tl.load(w_ptr + offs).to(tl.float32)).to(tl.bfloat16))
    tl.store(inv_ptr + r, inv)


def bembed(tok_v, emb, b_in, s_in, w, res, out, inv, NB: int, mask_id: int, ntok: int | None = None,
           rows: int | None = None, el: bool = False, ge=None, nc: int = 16, nv: int = 8):
    _bembed_kernel[(rows or NB * (nv + nc),)](tok_v, emb, b_in, s_in, w, res, out, inv,
                                             ntok if ntok is not None else NB * nv, MASK_ID=mask_id, N=2048, EL=el, num_warps=8,
                                       **(dict(VR=nv) if nv != 8 else {}),
                                       **(dict(ge_ptr=ge, CG=True, CC=nc) if ge is not None else {}))


@triton.jit(do_not_specialize=['NB', 'S'])
def _bcca3_kernel(p_ptr, xring_ptr, vdring_ptr, pos_ptr, slot_ptr, nact_ptr, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr,
                  invf_ptr, q_ptr, kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, NB, S, PS: tl.constexpr, RB: tl.constexpr,
                  PDL: tl.constexpr = False, gy_ptr=None, gv_ptr=None, CG: tl.constexpr = False,
                  CC: tl.constexpr = 16, OFF: tl.constexpr = 0, HOFF: tl.constexpr = 0, VR: tl.constexpr = 8):
    """CCA of the batched pass: cca.py's math on RB consecutive pass rows (any requests) per program, with per-row
    request index, position and slot; every row's tensor-core products and reductions are its own. The K-head
    programs' V rows are loaded with the other rows right after the PDL wait and the v_del ring rows before it (else
    both are a dependent round trip at the very end)."""
    h = tl.program_id(0) + HOFF       # HOFF 8: the key heads only
    gr = tl.program_id(1) * RB + tl.arange(0, RB)
    gbase0 = gw_ptr + h * 2 * 128 * 128
    gin0 = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    g0 = tl.load(gbase0 + gin0)
    g1 = tl.load(gbase0 + 128 * 128 + gin0)
    nact = tl.load(nact_ptr)
    isv = gr < VR * NB
    b = tl.where(isv, gr // VR, (gr - VR * NB) // CC)
    r = tl.where(isv, gr % VR, VR + (gr - VR * NB) % CC)
    rmask = (gr < (VR + CC) * NB) & (b < nact)
    bb_ = tl.where(rmask, b, 0)
    slot = tl.load(slot_ptr + bb_).to(tl.int64)
    P = tl.load(pos_ptr + bb_)
    is_v = r < VR
    c = r - VR
    o = tl.arange(0, 128)
    ch = h * 128 + o
    src1 = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
    src2 = tl.where(is_v, tl.where(r >= 2, r - 2, -1), tl.where(c >= 2, r - 2, tl.where(c == 1, 0, -1)))
    g = gr
    g1r = _grow(b, tl.maximum(src1, 0), NB, CC, VR)
    g2r = _grow(b, tl.maximum(src2, 0), NB, CC, VR)
    rp1 = P + r - 1
    rp2 = tl.where(is_v, P + r - 2, P - 1)
    s1 = ((rp1 % 16) + 16) % 16
    s2 = ((rp2 % 16) + 16) % 16
    ur1 = (src1 < 0) & (rp1 >= 0) & rmask
    ur2 = (src2 < 0) & (rp2 >= 0) & rmask
    xring_b = xring_ptr + slot * (16 * 1280)
    vdring_b = vdring_ptr + slot * (16 * 128)
    xr1 = tl.load(xring_b[:, None] + s1[:, None] * 1280 + ch[None, :], mask=ur1[:, None], other=0.0)
    xr2 = tl.load(xring_b[:, None] + s2[:, None] * 1280 + ch[None, :], mask=ur2[:, None], other=0.0)
    w0 = tl.load(dw_ptr + ch * 2).to(tl.float32)[None, :]
    w1 = tl.load(dw_ptr + ch * 2 + 1).to(tl.float32)[None, :]
    bbias = tl.load(db_ptr + ch).to(tl.float32)[None, :]
    gb = tl.load(gb_ptr + h * 128 + o).to(tl.float32)[None, :]
    is_q = h < 8
    kvh = tl.where(is_q, h // 4, h - 8)
    tmp = tl.load(temp_ptr + kvh).to(tl.float32)
    pos = tl.where(is_v, P + r, P + (1 + OFF) + c).to(tl.float32)
    ang = pos[:, None] * tl.load(invf_ptr + tl.arange(0, 32))[None, :]
    cs, sn = tl.cos(ang), tl.sin(ang)
    vslot = (((P - 1) % 16) + 16) % 16
    if CG:
        cgm = ((c >= 0) & rmask)[:, None]
        gb = gb + tl.load(gy_ptr + (c[:, None] * 10 + h) * 128 + o[None, :], mask=cgm, other=0.0)
        gvo = tl.load(gv_ptr + (c[:, None] * 2 + tl.maximum(h - 8, 0)) * 128 + o[None, :], mask=cgm & (h >= 8), other=0.0)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    rowp = p_ptr + g.to(tl.int64)[:, None] * PS
    km = rmask[:, None]
    x0 = tl.load(rowp + ch[None, :], mask=km, other=0.0).to(tl.float32)
    fp1 = (src1 >= 0) & rmask
    fp2 = (src2 >= 0) & rmask
    xp1 = tl.load(p_ptr + g1r.to(tl.int64)[:, None] * PS + ch[None, :], mask=fp1[:, None], other=0.0)
    xp2 = tl.load(p_ptr + g2r.to(tl.int64)[:, None] * PS + ch[None, :], mask=fp2[:, None], other=0.0)
    kr = tl.load(rowp + 1024 + kvh * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    if is_q:
        own = tl.load(rowp + h * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    else:
        qb = rowp + kvh * 4 * 128
        own = (tl.load(qb + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 256 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 384 + o[None, :], mask=km, other=0.0).to(tl.float32)) * 0.25
    vrows = is_v & rmask
    tl.store(xring_b[:, None] + ((P + r) % 16)[:, None] * 1280 + ch[None, :], x0.to(tl.bfloat16), mask=vrows[:, None])
    if h == 9:
        vd_now = tl.load(rowp + 1408 + o[None, :], mask=vrows[:, None], other=0.0)
        tl.store(vdring_b[:, None] + ((P + r) % 16)[:, None] * 128 + o[None, :], vd_now, mask=vrows[:, None])
    x1 = tl.where(fp1[:, None], xp1, xr1).to(tl.float32)
    x2 = tl.where(fp2[:, None], xp2, xr2).to(tl.float32)
    d_prev = (w0 * x2 + w1 * x1 + bbias).to(tl.bfloat16)
    d_cur = (w0 * x1 + w1 * x0 + bbias).to(tl.bfloat16)
    y = tl.dot(d_prev, g0) + tl.dot(d_cur, g1)
    y += gb
    y += 0.5 * (own + kr)
    sc = 11.313708498984761 / tl.maximum(tl.sqrt(tl.sum(y * y, 1)), 1e-12)
    sc = tl.where(is_q, sc, sc * tmp)
    y = y * sc[:, None]
    ya = tl.reshape(tl.permute(tl.reshape(y, [RB, 4, 32]), (0, 2, 1)), [RB, 32, 2, 2])
    y_a, y_b = tl.split(ya)
    g0_, g2_ = tl.split(y_a)
    g1_, g3_ = tl.split(y_b)
    r0 = g0_ * cs - g1_ * sn
    r1 = g1_ * cs + g0_ * sn
    yy = tl.join(tl.join(r0, g2_), tl.join(r1, g3_))
    out = tl.reshape(tl.permute(tl.reshape(yy, [RB, 32, 4]), (0, 2, 1)), [RB, 128])
    ob = out.to(tl.bfloat16)
    vm = is_v & rmask
    cm = (r >= VR) & rmask
    if is_q:
        tl.store(q_ptr + (g.to(tl.int64)[:, None] * 8 + h) * 128 + o[None, :], ob, mask=rmask[:, None])
    else:
        if kvh == 0:
            v = tl.load(rowp + 1280 + o[None, :], mask=km, other=0.0)
        else:
            vsrc = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
            gv = _grow(b, tl.maximum(vsrc, 0), NB, CC, VR)
            vp = tl.load(p_ptr + gv.to(tl.int64)[:, None] * PS + 1408 + o[None, :],
                         mask=((vsrc >= 0) & rmask)[:, None], other=0.0)
            vr = tl.load(vdring_b[:, None] + vslot[:, None] * 128 + o[None, :],
                         mask=((P - 1 >= 0) & (vsrc < 0) & rmask)[:, None], other=0.0)
            v = tl.where((vsrc >= 0)[:, None], vp, vr)
        if CG:
            v = (v.to(tl.float32) + gvo).to(tl.bfloat16)
        kpos = (P + r).to(tl.int64)
        kcache_b = kcache_ptr + slot * S * 256
        vcache_b = vcache_ptr + slot * S * 256
        tl.store(kcache_b[:, None] + (kpos[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=vm[:, None])
        tl.store(vcache_b[:, None] + (kpos[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=vm[:, None])
        kcb = kc_ptr + b.to(tl.int64) * (CC * 256)
        vcb = vc_ptr + b.to(tl.int64) * (CC * 256)
        tl.store(kcb[:, None] + (c[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=cm[:, None])
        tl.store(vcb[:, None] + (c[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=cm[:, None])


def bcca(p, x_ring, vd_ring, pos, slots, nact, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc, NB, S,
         pdl: bool = False, gy=None, gv=None, nc: int = 16, off: int = 0, hoff: int = 0, rows: int | None = None, nv: int = 8):
    """rows: only the pass's first rows (a layer without canvas rows, trained drafter); programs on 16-row blocks of the pass (two verify blocks of requests or one canvas block); hoff 8: key heads"""
    _bcca3_kernel[(10 - hoff, triton.cdiv(rows or (nv + nc) * NB, 16))](p, x_ring, vd_ring, pos, slots, nact, dw, db, gw, gb, temp,
                                                  inv_freq,
                                                  q, k_cache, v_cache, kc, vc, NB, S, PS=p.stride(0), RB=16, PDL=pdl,
                                                  CC=nc, OFF=off, HOFF=hoff,
                                                  num_warps=8, launch_pdl=pdl, **(dict(VR=nv) if nv != 8 else {}),
                                                  **(dict(gy_ptr=gy, gv_ptr=gv, CG=True) if gy is not None else {}))


@triton.jit(do_not_specialize=['QC'])
def _bcanvas_in_kernel(a_ptr, r_ptr, i_ptr, s_ptr, ca_ptr, cr_ptr, ci_ptr, cs_ptr, QC, C: tl.constexpr):
    """the canvas rows enter the pass at a later layer (trained drafter): constant normed input, residual, norm factor and
    router state per canvas row"""
    i = tl.program_id(0)
    c = i % C
    r = QC + i
    o = tl.arange(0, 2048)
    k = tl.arange(0, 256)
    a, x = tl.load(ca_ptr + c * 2048 + o), tl.load(cr_ptr + c * 2048 + o)
    s, v = tl.load(cs_ptr + c * 256 + k), tl.load(ci_ptr + c)
    tl.store(a_ptr + r * 2048 + o, a)
    tl.store(r_ptr + r * 2048 + o, x, eviction_policy="evict_last")
    tl.store(s_ptr + r * 256 + k, s, eviction_policy="evict_last")
    tl.store(i_ptr + r, v)


def bcanvas_in(a_in, res, inv, rs, ci, NB: int, nc: int, nv: int = 8):
    _bcanvas_in_kernel[(NB * nc,)](a_in, res, inv, rs, *ci, NB * nv, C=nc, num_warps=4)


# --------------------------------------------------------------------------------------------- prefill CCA
@triton.jit(do_not_specialize=['s0', 'n'])
def _pcca_kernel(p_ptr, xring_ptr, vdring_ptr, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr, q_ptr,
                 kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, s0, n, CANVAS: tl.constexpr, PS: tl.constexpr):
    """CCA for one request's prefill chunk: n scheduled rows at positions s0..s0+n-1 (rows 0..n-1) and, if CANVAS, the
    16 canvas rows (rows n..n+15) anchored at A = s0+n-1. Same math as _bcca3_kernel; history before the chunk comes
    from the slot's ring (positions s0-1, s0-2). Scheduled rows' K/V go to the cache at their positions, canvas K/V to
    kc/vc. The ring itself is updated afterwards by _pring_kernel (rows of this launch read it)."""
    h = tl.program_id(0)
    r = tl.program_id(1) * 16 + tl.arange(0, 16)
    nrow = n + 16 if CANVAS else n
    rmask = r < nrow
    is_s = r < n
    c = r - n
    o = tl.arange(0, 128)
    ch = h * 128 + o
    gbase0 = gw_ptr + h * 2 * 128 * 128
    gin0 = tl.arange(0, 128)[:, None] * 128 + tl.arange(0, 128)[None, :]
    g0 = tl.load(gbase0 + gin0)
    g1 = tl.load(gbase0 + 128 * 128 + gin0)
    # source rows of x(t-1), x(t-2) (row index, or -1 => ring position)
    a = n - 1                                                     # anchor row (last scheduled row)
    src1 = tl.where(is_s, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, a))
    src2 = tl.where(is_s, tl.where(r >= 2, r - 2, -1),
                    tl.where(c >= 2, r - 2, tl.where(c == 1, a, tl.where(a >= 1, a - 1, -1))))
    rp1 = s0 + r - 1                                               # scheduled rows: ring position of x(t-1)
    rp2 = tl.where(is_s, s0 + r - 2, s0 + a - 1)                  # scheduled: x(t-2); canvas c==0: x(A-1)
    s1 = ((rp1 % 16) + 16) % 16
    s2 = ((rp2 % 16) + 16) % 16
    ur1 = (src1 < 0) & (rp1 >= 0) & rmask
    ur2 = (src2 < 0) & (rp2 >= 0) & rmask
    xr1 = tl.load(xring_ptr + s1[:, None] * 1280 + ch[None, :], mask=ur1[:, None], other=0.0)
    xr2 = tl.load(xring_ptr + s2[:, None] * 1280 + ch[None, :], mask=ur2[:, None], other=0.0)
    w0 = tl.load(dw_ptr + ch * 2).to(tl.float32)[None, :]
    w1 = tl.load(dw_ptr + ch * 2 + 1).to(tl.float32)[None, :]
    bb = tl.load(db_ptr + ch).to(tl.float32)[None, :]
    gb = tl.load(gb_ptr + h * 128 + o).to(tl.float32)[None, :]
    is_q = h < 8
    kvh = tl.where(is_q, h // 4, h - 8)
    tmp = tl.load(temp_ptr + kvh).to(tl.float32)
    pos = tl.where(is_s, s0 + r, s0 + a + 1 + c).to(tl.float32)
    ang = pos[:, None] * tl.load(invf_ptr + tl.arange(0, 32))[None, :]
    cs, sn = tl.cos(ang), tl.sin(ang)
    vslot = (((s0 - 1) % 16) + 16) % 16
    vr = tl.load(vdring_ptr + vslot * 128 + o, mask=(s0 - 1 >= 0) & (o >= 0), other=0.0)
    rowp = p_ptr + r.to(tl.int64)[:, None] * PS
    km = rmask[:, None]
    x0 = tl.load(rowp + ch[None, :], mask=km, other=0.0).to(tl.float32)
    fp1 = (src1 >= 0) & rmask
    fp2 = (src2 >= 0) & rmask
    xp1 = tl.load(p_ptr + tl.maximum(src1, 0).to(tl.int64)[:, None] * PS + ch[None, :], mask=fp1[:, None], other=0.0)
    xp2 = tl.load(p_ptr + tl.maximum(src2, 0).to(tl.int64)[:, None] * PS + ch[None, :], mask=fp2[:, None], other=0.0)
    kr = tl.load(rowp + 1024 + kvh * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    if is_q:
        own = tl.load(rowp + h * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    else:
        qb = rowp + kvh * 4 * 128
        own = (tl.load(qb + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 256 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 384 + o[None, :], mask=km, other=0.0).to(tl.float32)) * 0.25
    x1 = tl.where(fp1[:, None], xp1, xr1).to(tl.float32)
    x2 = tl.where(fp2[:, None], xp2, xr2).to(tl.float32)
    d_prev = (w0 * x2 + w1 * x1 + bb).to(tl.bfloat16)
    d_cur = (w0 * x1 + w1 * x0 + bb).to(tl.bfloat16)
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
    sm = is_s & rmask
    cm = (r >= n) & rmask
    if is_q:
        tl.store(q_ptr + (r.to(tl.int64)[:, None] * 8 + h) * 128 + o[None, :], ob, mask=rmask[:, None])
    else:
        if kvh == 0:
            v = tl.load(rowp + 1280 + o[None, :], mask=km, other=0.0)
        else:
            # v_del(t-1): scheduled i>=1 -> p[i-1]; i==0 -> ring(s0-1); canvas c>=1 -> p[r-1]; c==0 -> p[a] (v_del(A))
            vsrc = tl.where(is_s, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, a))
            vp = tl.load(p_ptr + tl.maximum(vsrc, 0).to(tl.int64)[:, None] * PS + 1408 + o[None, :],
                         mask=((vsrc >= 0) & rmask)[:, None], other=0.0)
            v = tl.where((vsrc >= 0)[:, None], vp, vr[None, :])
        kpos = (s0 + r).to(tl.int64)
        tl.store(kcache_ptr + (kpos[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=sm[:, None])
        tl.store(vcache_ptr + (kpos[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=sm[:, None])
        tl.store(kc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], ob, mask=cm[:, None])
        tl.store(vc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=cm[:, None])


@triton.jit(do_not_specialize=['s0', 'n'])
def _pring_kernel(p_ptr, xring_ptr, vdring_ptr, s0, n, PS: tl.constexpr):
    """Commit the raw q|k (1280) and v_del (128) of the last min(n, 16) scheduled rows to the ring."""
    j = tl.program_id(0)
    i = n - 16 + j
    if i < 0:
        return
    slot = (s0 + i) % 16
    offs = tl.arange(0, 2048)
    m = offs < 1280
    tl.store(xring_ptr + slot * 1280 + offs, tl.load(p_ptr + i.to(tl.int64) * PS + offs, mask=m), mask=m)
    o2 = tl.arange(0, 128)
    tl.store(vdring_ptr + slot * 128 + o2, tl.load(p_ptr + i.to(tl.int64) * PS + 1408 + o2))


def pcca(p, x_ring, vd_ring, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc, s0: int, n: int,
         canvas: bool):
    nrow = n + (16 if canvas else 0)
    _pcca_kernel[(10, triton.cdiv(nrow, 16))](p, x_ring, vd_ring, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache,
                                              kc, vc, s0, n, CANVAS=canvas, PS=p.stride(0), num_warps=8)
    _pring_kernel[(16,)](p, x_ring, vd_ring, s0, n, PS=p.stride(0), num_warps=4)


@triton.jit(do_not_specialize=['QC'])
def _bfold_kernel(o_ptr, OS: tl.constexpr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, xq_ptr, xs_ptr, p_ptr,
                  PSR: tl.constexpr, invp_ptr, c_ptr, db_ptr, rsprev_ptr, sc_ptr, u_ptr, N: tl.constexpr,
                  HAS_EDA: tl.constexpr, PDL: tl.constexpr, go_ptr=None, gc_ptr=None, QC=0, CG: tl.constexpr = False,
                  CC: tl.constexpr = 16):
    """glue.py::_resnorm_fold_kernel (decode rows) with every parameter load (norm weight too) before the PDL wait,
    all row loads issued right after it (one L2 round trip), the input-norm rsqrt computed once and the router state u
    stored first. Same expressions: bitwise-identical res / xq / xs / u."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    wn = tl.load(w_ptr + offs).to(tl.float32)
    k = tl.arange(0, 256)
    cv = tl.load(c_ptr + k)
    if CG:
        go = _cgrow(go_ptr, r, QC, N, offs, CC)
        cv += _cgrow(gc_ptr, r, QC, 256, k, CC)
    dbv = tl.load(db_ptr + k).to(tl.float32)
    if HAS_EDA:
        scv = tl.load(sc_ptr + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(o_ptr + r * OS + offs).to(tl.float32)
    if CG:
        x = (x + go).to(tl.bfloat16).to(tl.float32)
    res = tl.load(res_ptr + r * N + offs)
    f1 = tl.load(o_ptr + r * OS + N + k).to(tl.float32) + tl.load(o_ptr + r * OS + N + 256 + k).to(tl.float32)
    f2 = tl.load(p_ptr + r * PSR + 1536 + k).to(tl.float32) + tl.load(p_ptr + r * PSR + 1792 + k).to(tl.float32)
    invp = tl.load(invp_ptr + r)
    if HAS_EDA:
        rsp = tl.load(rsprev_ptr + r * 256 + k).to(tl.float32)
    res = (x + hb) * hs + (res + rb) * rsc
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    u = (inv * (f1 + f2 / invp + cv) + dbv).to(tl.bfloat16).to(tl.float32)
    if HAS_EDA:
        u = (u + rsp * scv).to(tl.bfloat16).to(tl.float32)
    # u (next layer's rs_prev) and the residual stay in L2 across the MoE (stored evict_last; a hint on the loads would
    # change the generated code)
    tl.store(u_ptr + r * 256 + k, u.to(tl.bfloat16), eviction_policy="evict_last")
    tl.store(res_ptr + r * N + offs, res, eviction_policy="evict_last")
    out = ((xn * inv).to(tl.bfloat16).to(tl.float32) * wn).to(tl.bfloat16)
    xb = tl.reshape(out.to(tl.float32), [N // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(xb), 1), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (xb / tl.exp2(sb - 127.0)[:, None]).to(tl.float8e4nv)
    tl.store(xq_ptr + r * N + tl.arange(0, N), tl.reshape(q, [N]))
    tl.store(xs_ptr + r * (N // 32) + tl.arange(0, N // 32), sb.to(tl.uint8))


@triton.jit
def _brnm_row(r, part, rt, w, res, hb, hs, rb, rsc, wn, res_ptr, out_ptr, inv_ptr, N: tl.constexpr,
              FQ: tl.constexpr = False, q_ptr=None, qs_ptr=None, QR0=0, gm=None, sm=None, CG: tl.constexpr = False,
              SM: tl.constexpr = False):
    """glue.py::_resnorm_moe_kernel (KS = 1) after its loads, for one row (same expressions).
    FQ (final norm): rows >= QR0 (canvas rows) also written as the draft head's FP8 input, with
    head.py::_rowwise_fp8_kernel's expressions on the stored bf16 row (row r - QR0 of q / qs)."""
    offs = tl.arange(0, N)
    acc = tl.zeros([N], tl.float32) + part
    x = acc.to(tl.bfloat16).to(tl.float32) * w
    x = tl.where(rt == 16, 0.0, x).to(tl.bfloat16)
    xf = x.to(tl.float32)
    if CG:
        if SM:
            xf = xf * (1.0 + sm)
        xf = (xf + gm).to(tl.bfloat16).to(tl.float32)
    res = (xf + hb) * hs + (res + rb) * rsc
    tl.store(res_ptr + r * N + offs, res, eviction_policy="evict_last")
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    y = (xn * inv).to(tl.bfloat16).to(tl.float32)
    h = (y * wn).to(tl.bfloat16)
    tl.store(out_ptr + r * N + offs, h)
    if FQ:
        if r >= QR0:
            hx = h.to(tl.float32)
            sq = tl.maximum(tl.math.div_rn(tl.max(tl.abs(hx), 0), 448.0), 1e-12)
            tl.store(q_ptr + (r - QR0) * N + offs, tl.math.div_rn(hx, sq).to(tl.float8e4nv))
            tl.store(qs_ptr + (r - QR0), sq)
    # inv_in (read by the fold after attention) stays in L2
    tl.store(inv_ptr + r, inv, eviction_policy="evict_last")


@triton.jit(do_not_specialize=['QR0', 'QC'])
def _brnm_kernel(part_ptr, route_ptr, rw_ptr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, out_ptr, inv_ptr,
                 N: tl.constexpr, PDL: tl.constexpr, FQ: tl.constexpr = False, q_ptr=None, qs_ptr=None, QR0=0,
                 rin_ptr=None, RIN: tl.constexpr = False, gm_ptr=None, sm_ptr=None, QC=0,
                 CG: tl.constexpr = False, SM: tl.constexpr = False, CC: tl.constexpr = 16, perm_ptr=None,
                 PERM: tl.constexpr = False):
    """PERM: the MoE output of row r is row perm[r] of part_ptr (skipped rows have none).
    Post-MoE residual + RMSNorm of the batched decode, one row per program: glue.py::_resnorm_moe_kernel(KS = 1)
    with every parameter load before the PDL wait. The MoE output is fp32 or bf16 (the one-launch MoE stores bf16(acc),
    the value this kernel rounds the fp32 one to; 0 + x in _brnm_row keeps its signed-zero canonicalization).
    RIN: the residual to add comes from rin_ptr (written by the side-stream fold kernel); the sum always goes to
    res_ptr."""
    r0 = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    wn = tl.load(w_ptr + offs).to(tl.float32)
    gm, sm = wn, wn      # (unused without CG)
    if CG:
        gm = _cgrow(gm_ptr, r0, QC, N, offs, CC)
        if SM:
            sm = tl.load(sm_ptr + offs, mask=r0 >= QC, other=0.0)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    src_ptr = rin_ptr if RIN else res_ptr
    rt0 = tl.load(route_ptr + r0)
    rp = r0
    if PERM:
        rp = tl.maximum(tl.load(perm_ptr + r0), 0)
    p0 = tl.load(part_ptr + rp * N + offs).to(tl.float32)
    w0 = tl.load(rw_ptr + r0).to(tl.bfloat16).to(tl.float32)
    res0 = tl.load(src_ptr + r0 * N + offs)
    _brnm_row(r0, p0, rt0, w0, res0, hb, hs, rb, rsc, wn, res_ptr, out_ptr, inv_ptr, N, FQ, q_ptr, qs_ptr, QR0, gm, sm,
              CG, SM)


@triton.jit(do_not_specialize=['QC'])
def _bfold_u_kernel(o_ptr, OS: tl.constexpr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, p_ptr, PSR: tl.constexpr,
                    invp_ptr, c_ptr, db_ptr, rsprev_ptr, sc_ptr, u_ptr, finv_ptr, N: tl.constexpr,
                    HAS_EDA: tl.constexpr, PDL: tl.constexpr, go_ptr=None, gc_ptr=None, QC=0, CG: tl.constexpr = False,
                  CC: tl.constexpr = 16):
    """The router-critical half of _bfold_kernel: the same loads and expressions up to the router
    state u, then only u and the row's norm factor inv are stored. The residual and the MoE input are written off the
    router chain, by _bfold_side_kernel or by the rest programs of brouter_gluon.py::_brmlp_rest_kernel (elementwise
    with this inv): bitwise-identical res / xq / xs / u."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    k = tl.arange(0, 256)
    cv = tl.load(c_ptr + k)
    if CG:
        go = _cgrow(go_ptr, r, QC, N, offs, CC)
        cv += _cgrow(gc_ptr, r, QC, 256, k, CC)
    dbv = tl.load(db_ptr + k).to(tl.float32)
    if HAS_EDA:
        scv = tl.load(sc_ptr + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(o_ptr + r * OS + offs).to(tl.float32)
    if CG:
        x = (x + go).to(tl.bfloat16).to(tl.float32)
    res = tl.load(res_ptr + r * N + offs)
    f1 = tl.load(o_ptr + r * OS + N + k).to(tl.float32) + tl.load(o_ptr + r * OS + N + 256 + k).to(tl.float32)
    f2 = tl.load(p_ptr + r * PSR + 1536 + k).to(tl.float32) + tl.load(p_ptr + r * PSR + 1792 + k).to(tl.float32)
    invp = tl.load(invp_ptr + r)
    if HAS_EDA:
        rsp = tl.load(rsprev_ptr + r * 256 + k).to(tl.float32)
    res = (x + hb) * hs + (res + rb) * rsc
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    u = (inv * (f1 + f2 / invp + cv) + dbv).to(tl.bfloat16).to(tl.float32)
    if HAS_EDA:
        u = (u + rsp * scv).to(tl.bfloat16).to(tl.float32)
    tl.store(u_ptr + r * 256 + k, u.to(tl.bfloat16), eviction_policy="evict_last")
    tl.store(finv_ptr + r, inv)


@triton.jit(do_not_specialize=['QC'])
def _bfold_side_kernel(o_ptr, OS: tl.constexpr, res_ptr, rout_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, xq_ptr,
                       xs_ptr, N: tl.constexpr, go_ptr=None, QC=0, CG: tl.constexpr = False,
                       CC: tl.constexpr = 16):
    """The fold's residual / MoE-input part of row r on a side stream beside the router chain
    (fold u -> fc1 -> fc2 + out): the residual with explicit per-column FMAs (= the fold's contraction),
    the row's norm factor recomputed with _bfold_u_kernel's expression, the MXFP8 MoE input with _bfold_kernel's.
    The new residual goes to rout_ptr (the fold u kernel reads res_ptr concurrently); the post-MoE norm reads it."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    wn = tl.load(w_ptr + offs).to(tl.float32)
    x = tl.load(o_ptr + r * OS + offs).to(tl.float32)
    if CG:
        x = (x + _cgrow(go_ptr, r, QC, N, offs, CC)).to(tl.bfloat16).to(tl.float32)
    res = tl.load(res_ptr + r * N + offs)
    a = x + hb
    b = res + rb
    res = tl.where(offs % 8 < 4, tl.fma(b, rsc, a * hs), tl.fma(a, hs, b * rsc))
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    tl.store(rout_ptr + r * N + offs, res, eviction_policy="evict_last")
    out = ((xn * inv).to(tl.bfloat16).to(tl.float32) * wn).to(tl.bfloat16)
    xb = tl.reshape(out.to(tl.float32), [N // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(xb), 1), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (xb / tl.exp2(sb - 127.0)[:, None]).to(tl.float8e4nv)
    tl.store(xq_ptr + r * N + tl.arange(0, N), tl.reshape(q, [N]))
    tl.store(xs_ptr + r * (N // 32) + tl.arange(0, N // 32), sb.to(tl.uint8))


# --------------------------------------------------------------------------------------------- router
@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit(do_not_specialize=['M'])
def _brfc_kernel(in_ptr, nw_ptr, w_ptr, b_ptr, out_ptr, M, NORM: tl.constexpr, BO: tl.constexpr, BR: tl.constexpr,
                 PDL: tl.constexpr = False):
    """glue.py::_router_fc_kernel for any number of rows: grid (256 / BO output-column tiles, row blocks of BR).
    PDL: weights loaded before the wait on the previous kernel."""
    t = tl.program_id(0)
    rows = tl.program_id(1) * BR + tl.arange(0, BR)
    rm = rows < M
    k = tl.arange(0, 256)
    cols = t * BO + tl.arange(0, BO)
    w = tl.load(w_ptr + cols[:, None] * 256 + k[None, :])
    bias = tl.load(b_ptr + cols).to(tl.float32)
    nw = tl.load(nw_ptr + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(in_ptr + rows[:, None] * 256 + k[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    if NORM:
        inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) / 256 + 1e-5)
        x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32) * nw[None, :]
    y = tl.dot(x.to(tl.bfloat16), tl.trans(w))
    y = (y + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    y = _gelu(y).to(tl.bfloat16)
    tl.store(out_ptr + rows[:, None] * 256 + cols[None, :], y, mask=rm[:, None])


@triton.jit(do_not_specialize=['M'])
def _brout_kernel(h_ptr, wo_ptr, bias_ptr, route_ptr, rw_ptr, M, BR: tl.constexpr):
    """glue.py::_router_out_kernel for any number of rows."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = rows < M
    k = tl.arange(0, 256)
    c = tl.arange(0, 32)
    cm = c < 17
    wo = tl.load(wo_ptr + c[:, None] * 256 + k[None, :], mask=cm[:, None], other=0.0)
    h = tl.load(h_ptr + rows[:, None] * 256 + k[None, :], mask=rm[:, None], other=0.0)
    lg = tl.dot(h, tl.trans(wo)).to(tl.bfloat16).to(tl.float32)
    lg = tl.where(cm[None, :], lg, -float("inf"))
    p = tl.exp(lg - tl.max(lg, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    biased = tl.where(cm[None, :], p + tl.load(bias_ptr + c, mask=cm, other=0.0)[None, :], -float("inf"))
    best = tl.max(biased, 1)
    kk = tl.min(tl.where(biased == best[:, None], c[None, :], 64), 1)
    w = tl.sum(tl.where(c[None, :] == kk[:, None], p, 0.0), 1)
    tl.store(route_ptr + rows, kk, mask=rm)
    tl.store(rw_ptr + rows, w, mask=rm)


def router_fc1(u, lw, h1, M: int, br: int, pdl: bool = False, bo: int = 32):
    """router fc1 (+ RMSNorm) of the router state rows u -> h1, on bo output columns x br rows per program"""
    _brfc_kernel[(256 // bo, triton.cdiv(M, br))](u, lw.r_norm, lw.r_fc1_w, lw.r_fc1_b, h1, M, NORM=True, BO=bo, BR=br,
                                                  PDL=pdl, num_warps=4, launch_pdl=pdl)


def router_fc2_out(h1, lw, route, rw, h2, M: int, br: int, bo: int = 32):
    """router fc2 -> h2, then out + softmax + biased argmax -> route / rw, in two launches"""
    _brfc_kernel[(256 // bo, triton.cdiv(M, br))](h1, lw.r_norm, lw.r_fc2_w, lw.r_fc2_b, h2, M, NORM=False, BO=bo,
                                                  BR=br, PDL=False, num_warps=4, launch_pdl=False)
    _brout_kernel[(triton.cdiv(M, br),)](h2, lw.r_out_w, lw.r_bias, route, rw, M, BR=br, num_warps=4, launch_pdl=False)


def battn_ref(q, k_cache, v_cache, kc, vc, pos, slots, nact, NB):
    """PyTorch reference of the batched joint attention (tests)."""
    import torch.nn.functional as F
    out = torch.zeros_like(q)
    D = 128
    for b in range(int(nact)):
        P, s = int(pos[b]), int(slots[b])
        rv = torch.arange(8, device=q.device) + b * 8
        rc = NB * 8 + b * 16 + torch.arange(16, device=q.device)
        K = k_cache[s, :P + 8].transpose(0, 1)[None]
        Vv = v_cache[s, :P + 8].transpose(0, 1)[None]
        mask = torch.arange(P + 8, device=q.device)[None, :] <= (P + torch.arange(8, device=q.device))[:, None]
        out[rv] = F.scaled_dot_product_attention(q[rv].transpose(0, 1)[None], K, Vv, attn_mask=mask, scale=D ** -0.5,
                                                 enable_gqa=True)[0].transpose(0, 1)
        Kx = torch.cat([k_cache[s, :P + 1], kc[b]], 0).transpose(0, 1)[None]
        Vx = torch.cat([v_cache[s, :P + 1], vc[b]], 0).transpose(0, 1)[None]
        out[rc] = F.scaled_dot_product_attention(q[rc].transpose(0, 1)[None], Kx, Vx, scale=D ** -0.5,
                                                 enable_gqa=True)[0].transpose(0, 1)
    return out


# --------------------------------------------------------------------------------------------- MoE (grouped)
@triton.jit(do_not_specialize=['M', 'MAXT'])
def _moe_align_kernel(route_ptr, srow_ptr, tile_e_ptr, M, MAXT, MP: tl.constexpr, BM: tl.constexpr, MAXTC: tl.constexpr,
                      MAXTP: tl.constexpr):
    """Sort rows by expert (0..15; route >= 16 = skip) into BM-row tiles: srow[t * BM + i] = row (or -1),
    tile_e[t] = expert of tile t (or -1). One program; ranks from one cumsum over the [MP, 16] one-hot matrix."""
    m = tl.arange(0, MP)
    rt = tl.load(route_ptr + m, mask=m < M, other=99)
    e16 = tl.arange(0, 16)
    for t0 in tl.static_range(0, MAXTC * BM, 1024):          # MAXTC: compile-time cap (no recompiles per M)
        o = t0 + tl.arange(0, 1024)
        tl.store(srow_ptr + o, tl.full([1024], -1, tl.int32), mask=o < MAXT * BM)
    if MP <= 512:   # small: ranks from one cumsum over the [MP, 16] one-hot matrix
        oh = (rt[:, None] == e16[None, :]).to(tl.int32)
        cnt = tl.sum(oh, 0)
        nt = (cnt + BM - 1) // BM
        ends = tl.cumsum(nt, 0)
        starts = ends - nt
        rank = tl.sum(tl.cumsum(oh, 0) * oh, 1) - 1
        st = tl.sum(oh * starts[None, :], 1)
        tl.debug_barrier()
        tl.store(srow_ptr + st * BM + rank, m, mask=rt < 16)
    else:           # large: one 1-D cumsum per expert
        cnt = tl.zeros([16], tl.int32)
        for e in tl.static_range(16):
            cnt = tl.where(e16 == e, tl.sum((rt == e).to(tl.int32), 0), cnt)
        nt = (cnt + BM - 1) // BM
        ends = tl.cumsum(nt, 0)
        starts = ends - nt
        tl.debug_barrier()
        for e in tl.static_range(16):
            mine = rt == e
            rank = tl.cumsum(mine.to(tl.int32), 0) - 1
            st = tl.sum(tl.where(e16 == e, starts, 0), 0)
            tl.store(srow_ptr + st * BM + rank, m, mask=mine)
    t = tl.arange(0, MAXTP)
    te = tl.sum((ends[None, :] <= t[:, None]).to(tl.int32), 1)
    tl.store(tile_e_ptr + t, tl.where(te < 16, te, -1), mask=t < MAXT)


@triton.jit
def _moe_gather_kernel(xq_ptr, xs_ptr, srow_ptr, tile_e_ptr, xqs_ptr, xss_ptr, BM: tl.constexpr, R: tl.constexpr):
    """Copy the MXFP8 input rows into tile order (padding rows -> zeros), R rows per program."""
    pid = tl.program_id(0)
    t = (pid * R) // BM
    if tl.load(tile_e_ptr + t) < 0:
        return
    i = pid * R + tl.arange(0, R)
    rows = tl.load(srow_ptr + i)
    rv = rows >= 0
    src = tl.maximum(rows, 0).to(tl.int64)
    k = tl.arange(0, 2048)
    x = tl.load(xq_ptr + src[:, None] * 2048 + k[None, :], mask=rv[:, None], other=0.0)
    tl.store(xqs_ptr + i.to(tl.int64)[:, None] * 2048 + k[None, :], x)
    ks = tl.arange(0, 64)
    xs = tl.load(xs_ptr + src[:, None] * 64 + ks[None, :], mask=rv[:, None], other=127)
    tl.store(xss_ptr + i.to(tl.int64)[:, None] * 64 + ks[None, :], xs)


@triton.jit
def _gmoe1_tma_kernel(x_desc, xs_ptr, tile_e_ptr, w_desc, ws_ptr, aq_ptr, as_ptr, BM: tl.constexpr, BN: tl.constexpr,
                      BK: tl.constexpr, NS: tl.constexpr):
    """Stage 1 on tile-ordered input (TMA A and weight tiles): act = silu(x Wg^T) * (x Wu^T) -> MXFP8 (tile order)."""
    t = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(tile_e_ptr + t)
    if e < 0:
        return
    i = tl.arange(0, BM)
    srt = (t * BM + i).to(tl.int64)
    n0 = nb * BN
    wg0 = e * 4096 + n0
    wu0 = wg0 + 2048
    acc_g = tl.zeros([BM, BN], tl.float32)
    acc_u = tl.zeros([BM, BN], tl.float32)
    for k0 in tl.range(0, 2048, BK, num_stages=NS):
        xq = x_desc.load([t * BM, k0])
        wg = w_desc.load([wg0, k0])
        wu = w_desc.load([wu0, k0])
        xs = _ld_sc32(xs_ptr, srt, i >= 0, k0, BK, BM)
        wgs = _ld_wsb(ws_ptr, wg0, k0, BN, BK)
        wus = _ld_wsb(ws_ptr, wu0, k0, BN, BK)
        acc_g = tl.dot_scaled(xq, xs, "e4m3", tl.trans(wg), wgs, "e4m3", acc_g)
        acc_u = tl.dot_scaled(xq, xs, "e4m3", tl.trans(wu), wus, "e4m3", acc_u)
    act = acc_g / (1.0 + tl.exp(-acc_g)) * acc_u
    ab = tl.reshape(act, [BM, BN // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(ab), 2), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = tl.reshape((ab / tl.exp2(sb - 127.0)[:, :, None]).to(tl.float8e4nv), [BM, BN])
    offs_n = n0 + tl.arange(0, BN)
    tl.store(aq_ptr + srt[:, None] * 2048 + offs_n[None, :], q)
    offs_sn = nb * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(as_ptr + srt[:, None] * 64 + offs_sn[None, :], sb.to(tl.uint8))


@triton.jit
def _gmoe2_tma_kernel(a_desc, as_ptr, srow_ptr, tile_e_ptr, w_desc, ws_ptr, out_ptr, BM: tl.constexpr, BN: tl.constexpr,
                      BK: tl.constexpr, NS: tl.constexpr):
    t = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(tile_e_ptr + t)
    if e < 0:
        return
    i = tl.arange(0, BM)
    rows = tl.load(srow_ptr + t * BM + i)
    rv = rows >= 0
    srt = (t * BM + i).to(tl.int64)
    n0 = nb * BN
    w0 = e * 2048 + n0
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in tl.range(0, 2048, BK, num_stages=NS):
        a = a_desc.load([t * BM, k0])
        w = w_desc.load([w0, k0])
        a_s = _ld_sc32(as_ptr, srt, i >= 0, k0, BK, BM)
        wsc = _ld_wsb(ws_ptr, w0, k0, BN, BK)
        acc = tl.dot_scaled(a, a_s, "e4m3", tl.trans(w), wsc, "e4m3", acc)
    offs_n = n0 + tl.arange(0, BN)
    tl.store(out_ptr + tl.maximum(rows, 0).to(tl.int64)[:, None] * 2048 + offs_n[None, :], acc, mask=rv[:, None])


@triton.jit
def _ld_sc32(ptr, rows, rmask, k0, BK: tl.constexpr, R: tl.constexpr):
    """e8m0 scales of R rows for K step k0 (row stride 64 bytes) read as 32-bit words and unpacked to bytes: byte-wide
    loads are not pipelined by Triton (one synchronous L2 round trip per K step)."""
    C: tl.constexpr = BK // 32
    p32 = ptr.to(tl.pointer_type(tl.int32))
    v = tl.load(p32 + rows[:, None] * 16 + (k0 // 128 + tl.arange(0, C // 4))[None, :], mask=rmask[:, None],
                other=0x7F7F7F7F)
    b0 = v & 255
    b1 = (v >> 8) & 255
    b2 = (v >> 16) & 255
    b3 = (v >> 24) & 255
    return tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), [R, C]).to(tl.uint8)


@triton.jit
def _ld_wsb(wsb_ptr, wrow0, k0, BW: tl.constexpr, BK: tl.constexpr):
    """weight scales of the BW-row tile at wrow0 for K step k0 from the pre-blocked layout (moe.py::block_scales):
    one contiguous BW * BK/32-byte chunk."""
    C: tl.constexpr = BK // 32
    blk = (wrow0 // BW) * (2048 // BK) + k0 // BK
    return tl.load(wsb_ptr + blk.to(tl.int64) * (BW * C) + tl.arange(0, BW)[:, None] * C + tl.arange(0, C)[None, :])


@triton.jit
def _gmoe1_swab_kernel(xs_ptr, tile_e_ptr, w_desc, ws_ptr, aq_ptr, as_ptr, BT: tl.constexpr, BW: tl.constexpr,
                       BK: tl.constexpr, NS: tl.constexpr, xq_ptr=None, srow_ptr=None):
    """Stage 1, swap-AB (weight rows = MMA M, BT tile-ordered tokens = N): for few rows per expert. The token rows
    are read in place through srow (no separate gather kernel); xs_ptr = the input rows' scales."""
    t = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(tile_e_ptr + t)
    if e < 0:
        return
    i = tl.arange(0, BT)
    srt = (t * BT + i).to(tl.int64)
    grow_ = tl.load(srow_ptr + t * BT + i)
    gv = grow_ >= 0
    gsrc = tl.maximum(grow_, 0).to(tl.int64)
    n0 = nb * BW
    wg0 = e * 4096 + n0
    wu0 = wg0 + 2048
    acc_g = tl.zeros([BW, BT], tl.float32)
    acc_u = tl.zeros([BW, BT], tl.float32)
    for k0 in tl.range(0, 2048, BK, num_stages=NS):
        wg = w_desc.load([wg0, k0])
        wu = w_desc.load([wu0, k0])
        wgs = _ld_wsb(ws_ptr, wg0, k0, BW, BK)
        wus = _ld_wsb(ws_ptr, wu0, k0, BW, BK)
        xq = tl.load(xq_ptr + gsrc[:, None] * 2048 + (k0 + tl.arange(0, BK))[None, :], mask=gv[:, None], other=0.0)
        xs = _ld_sc32(xs_ptr, gsrc, gv, k0, BK, BT)
        acc_g = tl.dot_scaled(wg, wgs, "e4m3", tl.trans(xq), xs, "e4m3", acc_g)
        acc_u = tl.dot_scaled(wu, wus, "e4m3", tl.trans(xq), xs, "e4m3", acc_u)
    act = tl.trans(acc_g / (1.0 + tl.exp(-acc_g)) * acc_u)                               # [BT, BW]
    ab = tl.reshape(act, [BT, BW // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(ab), 2), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = tl.reshape((ab / tl.exp2(sb - 127.0)[:, :, None]).to(tl.float8e4nv), [BT, BW])
    offs_n = n0 + tl.arange(0, BW)
    tl.store(aq_ptr + srt[:, None] * 2048 + offs_n[None, :], q)
    offs_sn = nb * (BW // 32) + tl.arange(0, BW // 32)
    tl.store(as_ptr + srt[:, None] * 64 + offs_sn[None, :], sb.to(tl.uint8))


@triton.jit
def _gmoe2_swab_kernel(a_desc, as_ptr, srow_ptr, tile_e_ptr, w_desc, ws_ptr, out_ptr, BT: tl.constexpr,
                       BW: tl.constexpr, BK: tl.constexpr, NS: tl.constexpr):
    t = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(tile_e_ptr + t)
    if e < 0:
        return
    i = tl.arange(0, BT)
    rows = tl.load(srow_ptr + t * BT + i)
    rv = rows >= 0
    srt = (t * BT + i).to(tl.int64)
    n0 = nb * BW
    w0 = e * 2048 + n0
    acc = tl.zeros([BW, BT], tl.float32)
    for k0 in tl.range(0, 2048, BK, num_stages=NS):
        w = w_desc.load([w0, k0])
        a = a_desc.load([t * BT, k0])
        wsc = _ld_wsb(ws_ptr, w0, k0, BW, BK)
        a_s = _ld_sc32(as_ptr, srt, i >= 0, k0, BK, BT)
        acc = tl.dot_scaled(w, wsc, "e4m3", tl.trans(a), a_s, "e4m3", acc)
    o = tl.trans(acc)                                                                    # [BT, BW]
    offs_n = n0 + tl.arange(0, BW)
    tl.store(out_ptr + tl.maximum(rows, 0).to(tl.int64)[:, None] * 2048 + offs_n[None, :], o, mask=rv[:, None])


class GroupedMoE:
    """Triton reference of the grouped MoE (bmoe_gluon.GluonGroupedMoE is the engine's; modal_apps/batched_check.py
    compares them): rows sorted into per-expert token tiles (one tiny align kernel), then two grouped block-scaled
    GEMMs. Output: fp32 [M, 2048] un-weighted expert outputs (o_part, KS = 1 layout)."""

    def __init__(self, mmax: int, device="cuda"):
        self.mmax = mmax
        cap = max((triton.cdiv(mmax, 128) + 16) * 128, (triton.cdiv(min(mmax, 384), 32) + 16) * 32,
                  (triton.cdiv(min(mmax, 192), 16) + 16) * 16)
        self.srow = torch.full((cap,), -1, dtype=torch.int32, device=device)
        self.tile_e = torch.full((cap // 16,), -1, dtype=torch.int32, device=device)
        self.aq = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.as_ = torch.zeros(cap, 64, dtype=torch.uint8, device=device)
        self.o_part = torch.zeros(mmax, 2048, dtype=torch.float32, device=device)
        self.xqs = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.xss = torch.zeros(cap, 64, dtype=torch.uint8, device=device)
        self._desc: dict = {}

    def _align(self, route, M: int, maxt: int, bm: int):
        mp = triton.next_power_of_2(self.mmax)
        maxtc = triton.cdiv(self.mmax, bm) + 16
        _moe_align_kernel[(1,)](route, self.srow, self.tile_e, M, maxt, MP=mp, BM=bm, MAXTC=maxtc,
                                MAXTP=triton.next_power_of_2(maxtc), num_warps=8 if mp <= 2048 else 16)

    def _d(self, t, rows, bk):
        key = (t.data_ptr(), rows, bk)
        if key not in self._desc:
            from triton.tools.tensor_descriptor import TensorDescriptor
            self._desc[key] = TensorDescriptor.from_tensor(t.view(-1, t.shape[-1]), [rows, bk])
        return self._desc[key]

    def __call__(self, xq, xs, route, gu_q, gu_s, dn_q, dn_s, M: int):
        from .moe import block_scales
        if M <= 384:      # swap-AB: BT-row token tiles, 128-row weight tiles
            bt, bw, bk = 16 if M <= 192 else 32, 128, 256
            maxt = triton.cdiv(M, bt) + 16
            self._align(route, M, maxt, bt)
            _gmoe1_swab_kernel[(maxt, 2048 // bw)](xs, self.tile_e, self._d(gu_q, bw, bk), block_scales(gu_s, bw, bk),
                                                   self.aq, self.as_, BT=bt, BW=bw, BK=bk, NS=3, num_warps=8, xq_ptr=xq,
                                                   srow_ptr=self.srow)
            _gmoe2_swab_kernel[(maxt, 2048 // bw)](self._d(self.aq, bt, bk), self.as_, self.srow, self.tile_e,
                                                   self._d(dn_q, bw, bk), block_scales(dn_s, bw, bk), self.o_part,
                                                   BT=bt, BW=bw, BK=bk, NS=3, num_warps=8)
            return self.o_part
        bm, bn1, bn2, bk = 128, 64, 128, 128
        maxt = triton.cdiv(M, bm) + 16
        self._align(route, M, maxt, bm)
        _moe_gather_kernel[(maxt * bm // 16,)](xq, xs, self.srow, self.tile_e, self.xqs, self.xss, BM=bm, R=16,
                                               num_warps=4)
        _gmoe1_tma_kernel[(maxt, 2048 // bn1)](self._d(self.xqs, bm, bk), self.xss, self.tile_e, self._d(gu_q, bn1, bk),
                                               block_scales(gu_s, bn1, bk), self.aq, self.as_, BM=bm, BN=bn1, BK=bk,
                                               NS=3, num_warps=8)
        _gmoe2_tma_kernel[(maxt, 2048 // bn2)](self._d(self.aq, bm, bk), self.as_, self.srow, self.tile_e,
                                               self._d(dn_q, bn2, bk), block_scales(dn_s, bn2, bk), self.o_part, BM=bm,
                                               BN=bn2, BK=bk, NS=3, num_warps=8)
        return self.o_part


# --------------------------------------------------------------------------------------------- verification
@triton.jit
def _bstats_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, am_ptr, NT, BV: tl.constexpr):
    """verify.py::_stats_kernel per request b: target rows b*8 + 0..7, draft rows dlog[b, 0..6] (bf16)."""
    t = tl.program_id(0)
    row = tl.program_id(1)
    b = tl.program_id(2)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    inv_t = tl.where(T > 0, 1.0 / T, 1.0)
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    if row < 8:
        x = tl.load(tgt_ptr + (b * 8 + row).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32)
    else:
        x = tl.load(dft_ptr + (b * 7 + row - 8).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32)
    x = tl.where(m, x * inv_t, _NEG)
    mx = tl.max(x, 0)
    se = tl.sum(tl.where(m, tl.exp(x - mx), 0.0), 0)
    am = tl.min(tl.where(x == mx, idx, 2147483647), 0)
    o = (b * 15 + row) * NT + t
    tl.store(mx_ptr + o, mx)
    tl.store(se_ptr + o, se)
    tl.store(am_ptr + o, am)


@triton.jit
def _blse_w_kernel(tgt_ptr, dft_ptr, tok_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, am_ptr, NT, lse_ptr, amax_ptr,
                   w_ptr, NTP: tl.constexpr, VR: tl.constexpr = 8):
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    inv_t = tl.where(T > 0, 1.0 / T, 1.0)
    r = tl.arange(0, 16)
    o = tl.arange(0, NTP)
    rm = r < 15
    msk = rm[:, None] & (o[None, :] < NT)
    off = (b * 15 + r[:, None]) * NT + o[None, :]
    mx = tl.load(mx_ptr + off, mask=msk, other=_NEG)
    se = tl.load(se_ptr + off, mask=msk, other=0.0)
    am = tl.load(am_ptr + off, mask=msk, other=2147483647)
    j8 = tl.arange(0, 8)
    jm = j8 < VR - 1
    x = tl.load(tok_ptr + b * 8 + 1 + j8, mask=jm, other=0)
    tv = tl.load(tgt_ptr + (b * VR + j8).to(tl.int64) * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    dv = tl.load(dft_ptr + (b * 7 + j8).to(tl.int64) * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    g = tl.max(mx, 1)
    lse = g + tl.log(tl.sum(se * tl.exp(mx - g[:, None]), 1))
    tl.store(lse_ptr + b * 16 + r, lse, mask=rm)
    tl.store(amax_ptr + b * 16 + r, tl.min(tl.where(mx == g[:, None], am, 2147483647), 1), mask=rm)
    lse_t = tl.sum(tl.where(r[None, :] == j8[:, None], lse[None, :], 0.0), 1)
    lse_d = tl.sum(tl.where(r[None, :] == j8[:, None] + 8, lse[None, :], 0.0), 1)
    ratio = tl.exp((tv - lse_t) - (dv - lse_d))
    w = 1.0
    ws = tl.where(j8 == 0, 1.0, 0.0)
    for i in tl.static_range(7):
        w = tl.minimum(w * tl.sum(tl.where(j8 == i, ratio, 0.0), 0), 1.0)
        ws = tl.where(j8 == i + 1, w, ws)
    tl.store(w_ptr + b * 8 + j8, ws)


@triton.jit
def _bresid_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, seed_ptr, s_ptr, gmx_ptr, gam_ptr, NT,
                   BV: tl.constexpr):
    t = tl.program_id(0)
    r = tl.program_id(1)
    b = tl.program_id(2)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    inv_t = 1.0 / T
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    lp = tl.load(tgt_ptr + (b * 8 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
        - tl.load(lse_ptr + b * 16 + r)
    p = tl.where(m, tl.exp(lp), 0.0)
    if r < 7:
        lq = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
            - tl.load(lse_ptr + b * 16 + 8 + r)
        q = tl.where(m, tl.exp(lq), 0.0)
        res = tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0)
    else:
        res = p
    o = (b * 8 + r) * NT + t
    tl.store(s_ptr + o, tl.sum(res, 0))
    seed = tl.load(seed_ptr + b)
    u = tl.maximum(tl.rand(seed + _KEY_RESID, r * V + idx), 1e-20)
    sc = tl.where(res > 0, tl.log(res) - tl.log(-tl.log(u)), _NEG)
    sc = tl.where(m, sc, _NEG)
    best = tl.max(sc, 0)
    tl.store(gmx_ptr + o, best)
    tl.store(gam_ptr + o, tl.min(tl.where(sc == best, idx, 2147483647), 0))


@triton.jit
def _brsum_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, s_ptr, NT, BV: tl.constexpr):
    """_bresid_kernel's residual tile sums only, for the rows the acceptance test reads (1..6): no sampling math."""
    t = tl.program_id(0)
    r = tl.program_id(1) + 1
    b = tl.program_id(2)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    inv_t = 1.0 / T
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    lp = tl.load(tgt_ptr + (b * 8 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
        - tl.load(lse_ptr + b * 16 + r)
    p = tl.where(m, tl.exp(lp), 0.0)
    lq = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
        - tl.load(lse_ptr + b * 16 + 8 + r)
    q = tl.where(m, tl.exp(lq), 0.0)
    res = tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0)
    tl.store(s_ptr + (b * 8 + r) * NT + t, tl.sum(res, 0))


@triton.jit
def _btau_kernel(temp_ptr, nact_ptr, w_ptr, s_ptr, NT, seed_ptr, taub_ptr, NTP: tl.constexpr):
    """_bfinal_kernel's acceptance walk (T > 0): tau per request, stored for the residual sampler and the final."""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    o = tl.arange(0, NTP)
    om = o < NT
    j8 = tl.arange(0, 8)
    seed = tl.load(seed_ptr + b)
    eta = tl.rand(seed + _KEY_ETA, j8)
    tau = 0
    for i in tl.static_range(1, 8):
        wi = tl.load(w_ptr + b * 8 + i)
        if i < 7:
            S = tl.sum(tl.load(s_ptr + (b * 8 + i) * NT + o, mask=om, other=0.0), 0)
            den = S + 1.0 - wi
            h = tl.where(den > 0, S / tl.maximum(den, 1e-30), 1.0)
        else:
            h = wi
            h = h + 0.0
        e_i = tl.sum(tl.where(j8 == i - 1, eta, 0.0), 0)
        tau = tl.where(e_i <= h, i, tau)
    tl.store(taub_ptr + b, tau)


@triton.jit
def _btau_g_kernel(temp_ptr, nact_ptr, w_ptr, s_ptr, NT, seed_ptr, taub_ptr, tok_ptr, amax_ptr, q_ptr, qs_ptr, q7_ptr,
                   s7_ptr, NTP: tl.constexpr, K: tl.constexpr, CC: tl.constexpr = 16, OFF: tl.constexpr = 0,
                   VR: tl.constexpr = 8, KS: tl.constexpr = 7):
    """_btau_kernel (same tau code) + the late draft head's row gather of request b: the 7 rows loaded in one [8, K]
    access before any store (else 7 dependent load -> store round trips: the stores may alias the next row's load)"""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    j8 = tl.arange(0, 8)
    if T == 0:
        drafts = tl.load(tok_ptr + b * 8 + 1 + j8, mask=j8 < VR - 1, other=-1)
        am = tl.load(amax_ptr + b * 16 + j8)
        match = (drafts == am) & (j8 < VR - 1)
        tau = tl.minimum(tl.min(tl.where(match, 8, j8), 0), VR - 1)
    else:
        o = tl.arange(0, NTP)
        om = o < NT
        seed = tl.load(seed_ptr + b)
        eta = tl.rand(seed + _KEY_ETA, j8)
        tau = 0
        for i in tl.static_range(1, VR):
            wi = tl.load(w_ptr + b * 8 + i)
            if i < VR - 1:
                S = tl.sum(tl.load(s_ptr + (b * 8 + i) * NT + o, mask=om, other=0.0), 0)
                den = S + 1.0 - wi
                h = tl.where(den > 0, S / tl.maximum(den, 1e-30), 1.0)
            else:
                h = wi
                h = h + 0.0
            e_i = tl.sum(tl.where(j8 == i - 1, eta, 0.0), 0)
            tau = tl.where(e_i <= h, i, tau)
        tl.store(taub_ptr + b, tau)
    k = tl.arange(0, K)
    i8 = tl.arange(0, 8)
    im = i8 < KS
    rows = b * CC + tl.minimum(tau + (1 - OFF) + i8, CC - 1)
    qv = tl.load(q_ptr + rows[:, None] * K + k[None, :], mask=im[:, None], other=0.0)
    qsv = tl.load(qs_ptr + rows, mask=im, other=0.0)
    tl.store(q7_ptr + (b * KS + i8)[:, None] * K + k[None, :], qv, mask=im[:, None])
    tl.store(s7_ptr + b * KS + i8, qsv, mask=im)


@triton.jit
def _bgumbel_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, seed_ptr, taub_ptr, gmx_ptr, gam_ptr, NT,
                    BV: tl.constexpr):
    """_bresid_kernel's Gumbel-max over the residual, for the one row the final kernel samples (row tau)."""
    t = tl.program_id(0)
    b = tl.program_id(1)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    r = tl.load(taub_ptr + b)
    inv_t = 1.0 / T
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    lp = tl.load(tgt_ptr + (b * 8 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
        - tl.load(lse_ptr + b * 16 + r)
    p = tl.where(m, tl.exp(lp), 0.0)
    if r < 7:
        lq = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
            - tl.load(lse_ptr + b * 16 + 8 + r)
        q = tl.where(m, tl.exp(lq), 0.0)
        res = tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0)
    else:
        res = p
    o = (b * 8 + r) * NT + t
    seed = tl.load(seed_ptr + b)
    u = tl.maximum(tl.rand(seed + _KEY_RESID, r * V + idx), 1e-20)
    sc = tl.where(res > 0, tl.log(res) - tl.log(-tl.log(u)), _NEG)
    sc = tl.where(m, sc, _NEG)
    best = tl.max(sc, 0)
    tl.store(gmx_ptr + o, best)
    tl.store(gam_ptr + o, tl.min(tl.where(sc == best, idx, 2147483647), 0))


@triton.jit
def _bfinal_kernel(tok_ptr, temp_ptr, nact_ptr, amax_ptr, w_ptr, s_ptr, gmx_ptr, gam_ptr, NT, seed_ptr, out_ptr,
                   OUTS, nout_ptr, pos_ptr, hist_ptr, rec_ptr, tau_ptr, NTP: tl.constexpr, taub_ptr=None,
                   TAU_IN: tl.constexpr = False, VR: tl.constexpr = 8):
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    o = tl.arange(0, NTP)
    om = o < NT
    j8 = tl.arange(0, 8)
    drafts = tl.load(tok_ptr + b * 8 + 1 + j8, mask=j8 < 7, other=-1)
    if T == 0:
        am = tl.load(amax_ptr + b * 16 + j8)
        match = (drafts == am) & (j8 < VR - 1)
        first_bad = tl.min(tl.where(match, 8, j8), 0)
        tau = tl.minimum(first_bad, VR - 1)
        y = tl.sum(tl.where(j8 == tau, am, 0), 0)
    elif TAU_IN:      # tau from _btau_kernel (same walk)
        tau = tl.load(taub_ptr + b)
        gm = tl.load(gmx_ptr + (b * 8 + tau) * NT + o, mask=om, other=_NEG)
        ga = tl.load(gam_ptr + (b * 8 + tau) * NT + o, mask=om, other=2147483647)
        best = tl.max(gm, 0)
        y = tl.min(tl.where(gm == best, ga, 2147483647), 0)
    else:
        seed = tl.load(seed_ptr + b)
        eta = tl.rand(seed + _KEY_ETA, j8)
        tau = 0
        for i in tl.static_range(1, 8):
            wi = tl.load(w_ptr + b * 8 + i)
            if i < 7:
                S = tl.sum(tl.load(s_ptr + (b * 8 + i) * NT + o, mask=om, other=0.0), 0)
                den = S + 1.0 - wi
                h = tl.where(den > 0, S / tl.maximum(den, 1e-30), 1.0)
            else:
                h = wi
                h = h + 0.0
            e_i = tl.sum(tl.where(j8 == i - 1, eta, 0.0), 0)
            tau = tl.where(e_i <= h, i, tau)
        gm = tl.load(gmx_ptr + (b * 8 + tau) * NT + o, mask=om, other=_NEG)
        ga = tl.load(gam_ptr + (b * 8 + tau) * NT + o, mask=om, other=2147483647)
        best = tl.max(gm, 0)
        y = tl.min(tl.where(gm == best, ga, 2147483647), 0)
    n0 = tl.load(nout_ptr + b)
    vals = tl.where(j8 < tau, drafts, y)
    tl.store(out_ptr + b * OUTS + n0 + j8, vals.to(tl.int64), mask=j8 <= tau)
    tl.store(nout_ptr + b, n0 + tau + 1)
    tl.store(pos_ptr + b, tl.load(pos_ptr + b) + (tau + 1).to(tl.int32))
    tl.atomic_add(hist_ptr + b * 8 + tau, 1)
    tl.store(rec_ptr + b * 10, n0 + tau + 1)
    tl.store(rec_ptr + b * 10 + 1, tau.to(tl.int64))
    tl.store(rec_ptr + b * 10 + 2 + j8, vals.to(tl.int64))
    tl.store(tau_ptr + b, tau.to(tl.int64))
    tl.store(tok_ptr + b * 8, y.to(tl.int64))        # Y = this request's next verify-row token (draft chain prev)


@triton.jit
def _bstats_l_kernel(src_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, am_ptr, NT, RS: tl.constexpr, RN: tl.constexpr,
                     R0: tl.constexpr, BV: tl.constexpr, AM: tl.constexpr = 2):
    """_bstats_kernel for RN rows of request b in one program: the 1-D per-row code unchanged (same layout and
    reduction tree), the next row's load issued before this row's reductions.
    AM: the tile argmax is only read for the target rows of greedy requests (tau / final kernels):
    2 = always computed, 1 = only if T == 0, 0 = never (draft rows)"""
    t = tl.program_id(0)
    b = tl.program_id(1)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    inv_t = tl.where(T > 0, 1.0 / T, 1.0)
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    base = src_ptr + (b * RS).to(tl.int64) * V + idx
    xn = tl.load(base, mask=m, other=_NEG)
    for i in tl.static_range(RN):
        x = xn.to(tl.float32)
        if i + 1 < RN:
            xn = tl.load(base + (i + 1) * V, mask=m, other=_NEG)
        x = tl.where(m, x * inv_t, _NEG)
        mx = tl.max(x, 0)
        se = tl.sum(tl.where(m, tl.exp(x - mx), 0.0), 0)
        o = (b * 15 + R0 + i) * NT + t
        tl.store(mx_ptr + o, mx)
        tl.store(se_ptr + o, se)
        if AM == 1:
            if T == 0:
                tl.store(am_ptr + o, tl.min(tl.where(x == mx, idx, 2147483647), 0))


@triton.jit
def _brsum_l_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, s_ptr, NT, BV: tl.constexpr,
                    VR: tl.constexpr = 8):
    """_brsum_kernel for rows 1..6 of request b in one program (1-D per-row code unchanged), next row prefetched"""
    t = tl.program_id(0)
    b = tl.program_id(1)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    inv_t = 1.0 / T
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    tb = tgt_ptr + (b * VR).to(tl.int64) * V + idx
    db = dft_ptr + (b * 7).to(tl.int64) * V + idx
    xt = tl.load(tb + V, mask=m, other=_NEG)
    xd = tl.load(db + V, mask=m, other=_NEG)
    for r in tl.static_range(1, VR - 1):
        lp = xt.to(tl.float32) * inv_t - tl.load(lse_ptr + b * 16 + r)
        lq = xd.to(tl.float32) * inv_t - tl.load(lse_ptr + b * 16 + 8 + r)
        if r < VR - 2:
            xt = tl.load(tb + (r + 1) * V, mask=m, other=_NEG)
            xd = tl.load(db + (r + 1) * V, mask=m, other=_NEG)
        p = tl.where(m, tl.exp(lp), 0.0)
        q = tl.where(m, tl.exp(lq), 0.0)
        res = tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0)
        tl.store(s_ptr + (b * 8 + r) * NT + t, tl.sum(res, 0))


@triton.jit
def _bres_row(tgt_ptr, dft_ptr, V, lse_ptr, w_ptr, b, r, inv_t, idx, m, rmap_ptr=None, VR: tl.constexpr = 8):
    """residual of row r over vocabulary entries idx: _bgumbel_kernel's res (the same expressions). rmap: row of the target
    tensor per (request, row) where the lm_head left them compact (btwo.py)"""
    row = b * VR + r
    if rmap_ptr is not None:
        row = tl.load(rmap_ptr + b * 8 + r)
    lp = tl.load(tgt_ptr + row.to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
        - tl.load(lse_ptr + b * 16 + r)
    p = tl.where(m, tl.exp(lp), 0.0)
    if r < VR - 1:
        lq = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t \
            - tl.load(lse_ptr + b * 16 + 8 + r)
        q = tl.where(m, tl.exp(lq), 0.0)
        res = tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0)
    else:
        res = p
    return res


@triton.jit
def _bres_sum_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, taub_ptr, s2_ptr, NT, BV: tl.constexpr,
                     rmap_ptr=None, VR: tl.constexpr = 8):
    """tile sums of row tau's residual where _brsum_l_kernel has none (tau 0: first draft rejected, tau 7: all
    accepted); other requests return at once"""
    t = tl.program_id(0)
    b = tl.program_id(1)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    r = tl.load(taub_ptr + b)
    if (r >= 1) & (r <= VR - 2):
        return
    idx = t * BV + tl.arange(0, BV)
    res = _bres_row(tgt_ptr, dft_ptr, V, lse_ptr, w_ptr, b, r, 1.0 / T, idx, idx < V, rmap_ptr, VR)
    tl.store(s2_ptr + b * NT + t, tl.sum(res, 0))


@triton.jit
def _bres_pick_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, taub_ptr, s_ptr, s2_ptr, seed_ptr,
                      tok_ptr, gmx_ptr, gam_ptr, NT, NTP: tl.constexpr, BV: tl.constexpr, rmap_ptr=None,
                      VR: tl.constexpr = 8):
    """inverse-CDF draw from row tau's residual (the distribution _bgumbel_kernel's Gumbel-max samples), one uniform
    per request: the tile from the tile sums, then the entry inside it from the recomputed residual. Written as
    _bgumbel_kernel's output (score 0 at tile slot 0, the rest -inf), so _bfinal_kernel is unchanged."""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    r = tl.load(taub_ptr + b)
    o = tl.arange(0, NTP)
    om = o < NT
    if (r >= 1) & (r <= VR - 2):
        ts = tl.load(s_ptr + (b * 8 + r) * NT + o, mask=om, other=0.0)
    else:
        ts = tl.load(s2_ptr + b * NT + o, mask=om, other=0.0)
    ts = tl.where(om, ts, 0.0)
    cs = tl.cumsum(ts, 0)
    tot = tl.max(cs, 0)
    seed = tl.load(seed_ptr + b)
    u = tl.rand(seed + _KEY_RESID, 8 * V + r)
    tgt = u * tot
    # first tile with mass whose running sum exceeds tgt (the parallel cumsum is not monotone in fp32: a count of
    # cs <= tgt can stop at a tile without mass)
    last = tl.maximum(tl.max(tl.where(ts > 0, o, -1), 0), 0)
    tile = tl.min(tl.where((ts > 0) & (cs > tgt), o, NTP), 0)
    tile = tl.where(tile == NTP, last, tile)
    prev = tl.sum(tl.where(o < tile, ts, 0.0), 0)
    j = tl.arange(0, BV)
    idx = tile * BV + j
    m = idx < V
    res = _bres_row(tgt_ptr, dft_ptr, V, lse_ptr, w_ptr, b, r, 1.0 / T, idx, m, rmap_ptr, VR)
    res = tl.where(m, res, 0.0)
    cl = tl.cumsum(res, 0)
    k = tl.min(tl.where((res > 0) & (cl > tgt - prev), j, BV), 0)
    k = tl.where(k == BV, tl.maximum(tl.max(tl.where(res > 0, j, -1), 0), 0), k)
    tok = tile * BV + k
    if tot <= 0:        # P = Q to rounding (r < 7): the rejected draft is a sample of P (amax is only set for greedy rows)
        tok = tl.load(tok_ptr + b * 8 + 1 + tl.minimum(r, VR - 2)).to(tl.int32)
    row = (b * 8 + r) * NT
    tl.store(gmx_ptr + row + o, tl.where(o == 0, 0.0, _NEG), mask=om)
    tl.store(gam_ptr + row, tok)


class BatchedVerifier:
    """Block verification per request (verify.py's math): tile stats, acceptance weights, residual sums of rows 1..6,
    the acceptance walk, then Gumbel-max on row tau only, commit. __call__ is the one-request pass's arrangement; the
    late tail (two or more requests) runs draft_stats beside lm_head, pre() up to tau and post() beside the draft
    head."""
    BV = 2048

    @property
    def icdf(self) -> bool:
        """ZAYA_BICDF (default 1; 0 = Gumbel-max): row tau's draw by inverse CDF (_bres_sum_kernel +
        _bres_pick_kernel) instead of Gumbel-max
        over every entry (_bgumbel_kernel): the same distribution, other random numbers"""
        return os.environ.get("ZAYA_BICDF", "1") == "1"

    def __init__(self, V: int, bmax: int, device="cuda", nv: int = 8):
        self.V, self.nv = V, nv          # nv: verify rows per request (nv - 1 drafts); every per-request array keeps room for 8
        self.vr = dict(VR=nv) if nv != 8 else {}
        self.nt = triton.cdiv(V, self.BV)
        self.ntp = triton.next_power_of_2(self.nt)
        f32 = dict(dtype=torch.float32, device=device)
        self.mx = torch.empty(bmax, 15, self.nt, **f32)
        self.se = torch.empty(bmax, 15, self.nt, **f32)
        self.am = torch.empty(bmax, 15, self.nt, dtype=torch.int32, device=device)
        self.lse = torch.empty(bmax, 16, **f32)
        self.amax = torch.empty(bmax, 16, dtype=torch.int32, device=device)
        self.w = torch.empty(bmax, 8, **f32)
        self.s = torch.empty(bmax, 8, self.nt, **f32)
        self.s2 = torch.zeros(bmax, self.nt, **f32)      # tile sums of row tau's residual for tau 0 / 7 (icdf)
        self.gmx = torch.empty(bmax, 8, self.nt, **f32)
        self.gam = torch.empty(bmax, 8, self.nt, dtype=torch.int32, device=device)
        self.taub = torch.zeros(bmax, dtype=torch.int32, device=device)

    def _stats(self, NB, src, temp, nact, draft: bool):
        _bstats_l_kernel[(self.nt, NB)](src, temp, nact, self.V, self.mx, self.se, self.am, self.nt,
                                        RN=self.nv - 1 if draft else self.nv, R0=8 if draft else 0, BV=self.BV, num_warps=8,
                                        AM=0 if draft else 1, RS=7 if draft else self.nv)

    def draft_stats(self, NB, dlog, temp, nact):
        """per-tile stats of the draft rows (stats rows 8..14; cached draft logits of the previous chain)"""
        self._stats(NB, dlog, temp, nact, True)

    def _lse_w(self, NB, target, dlog, tok_v, temp, nact):
        _blse_w_kernel[(NB,)](target, dlog, tok_v, temp, nact, self.V, self.mx, self.se, self.am, self.nt, self.lse,
                              self.amax, self.w, NTP=self.ntp, num_warps=4, **self.vr)

    def pre(self, NB, target, dlog, tok_v, temp, nact, seed, stats_ev=None, gather=None, nc: int = 16, off: int = 0,
            ks: int = 7):
        """up to tau (T > 0 rows: taub; greedy rows: from amax, see _btau_g_kernel). stats_ev: event recorded behind
        draft_stats on the caller's stream (None: runs it here); gather = (q, qs, q7, s7): the tau kernel also gathers
        the late draft head's rows"""
        V, nt = self.V, self.nt
        self._stats(NB, target, temp, nact, False)
        if stats_ev is None:
            self.draft_stats(NB, dlog, temp, nact)
        else:
            torch.cuda.current_stream().wait_event(stats_ev)
        self._lse_w(NB, target, dlog, tok_v, temp, nact)
        _brsum_l_kernel[(nt, NB)](target, dlog, temp, nact, V, self.lse, self.w, self.s, nt, BV=self.BV, num_warps=8, **self.vr)
        if gather is not None:
            _btau_g_kernel[(NB,)](temp, nact, self.w, self.s, nt, seed, self.taub, tok_v, self.amax, *gather,
                                  NTP=self.ntp, K=gather[0].shape[1], CC=nc, OFF=off, num_warps=4, **self.vr,
                                  **(dict(KS=ks) if ks != 7 else {}))
            return
        _btau_kernel[(NB,)](temp, nact, self.w, self.s, nt, seed, self.taub, NTP=self.ntp, num_warps=4)

    def post(self, NB, target, dlog, tok_v, temp, nact, seed, out, n_out, pos, hist, rec, tau, gnw: int = 8, rmap=None):
        """after tau: residual Gumbel-max of row tau, commit. gnw: the Gumbel kernel's warps (4 beside a co-running
        draft GEMM, which leaves room for 4-warp programs; same result)"""
        nt = self.nt
        if self.icdf:       # ZAYA_BICDF=1 (read at capture): one uniform per request instead of one per entry
            _bres_sum_kernel[(nt, NB)](target, dlog, temp, nact, self.V, self.lse, self.w, self.taub, self.s2, nt,
                                       BV=self.BV, rmap_ptr=rmap, num_warps=gnw, **self.vr)
            _bres_pick_kernel[(NB,)](target, dlog, temp, nact, self.V, self.lse, self.w, self.taub, self.s, self.s2,
                                     seed, tok_v, self.gmx, self.gam, nt, NTP=self.ntp, BV=self.BV, rmap_ptr=rmap,
                                     num_warps=8, **self.vr)
        else:
            assert rmap is None and self.nv == 8, "ZAYA_NV needs ZAYA_BICDF=1"
            _bgumbel_kernel[(nt, NB)](target, dlog, temp, nact, self.V, self.lse, self.w, seed, self.taub, self.gmx,
                                      self.gam, nt, BV=self.BV, num_warps=gnw)
        _bfinal_kernel[(NB,)](tok_v, temp, nact, self.amax, self.w, self.s, self.gmx, self.gam, nt, seed, out,
                              out.stride(0), n_out, pos, hist, rec, tau, NTP=self.ntp, taub_ptr=self.taub,
                              TAU_IN=True, num_warps=4, **self.vr)

    def __call__(self, NB, target, dlog, tok_v, temp, nact, seed, out, n_out, pos, hist, rec, tau):
        V, nt = self.V, self.nt
        _bstats_kernel[(nt, 15, NB)](target, dlog, temp, nact, V, self.mx, self.se, self.am, nt, BV=self.BV,
                                     num_warps=8)
        self._lse_w(NB, target, dlog, tok_v, temp, nact)
        _brsum_kernel[(nt, 6, NB)](target, dlog, temp, nact, V, self.lse, self.w, self.s, nt, BV=self.BV, num_warps=8)
        _btau_kernel[(NB,)](temp, nact, self.w, self.s, nt, seed, self.taub, NTP=self.ntp, num_warps=4)
        self.post(NB, target, dlog, tok_v, temp, nact, seed, out, n_out, pos, hist, rec, tau)

    def all_rows(self, NB, target, dlog, tok_v, temp, nact, seed, out, n_out, pos, hist, rec, tau):
        """reference for modal_apps/batched_check.py: residual sums and the sampling on all 8 rows in one kernel"""
        V, nt = self.V, self.nt
        _bstats_kernel[(nt, 15, NB)](target, dlog, temp, nact, V, self.mx, self.se, self.am, nt, BV=self.BV,
                                     num_warps=8)
        self._lse_w(NB, target, dlog, tok_v, temp, nact)
        _bresid_kernel[(nt, 8, NB)](target, dlog, temp, nact, V, self.lse, self.w, seed, self.s, self.gmx, self.gam,
                                    nt, BV=self.BV, num_warps=8)
        _bfinal_kernel[(NB,)](tok_v, temp, nact, self.amax, self.w, self.s, self.gmx, self.gam, nt, seed, out,
                              out.stride(0), n_out, pos, hist, rec, tau, NTP=self.ntp, num_warps=4)


@triton.jit(do_not_specialize=['step', 'B0', 'NT'])
def _bmk_step2_kernel(tok_ptr, tau_ptr, temp_ptr, seed_ptr, nact_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
                      dlog_ptr, step, V, NT, inv_scale, B0, BV: tl.constexpr, BB: tl.constexpr, NS: tl.constexpr,
                      NOISE: tl.constexpr = 0, slot_ptr=None, BC: tl.constexpr = False, PDL: tl.constexpr = False):
    """One step of the chain on a persistent grid (programs x request blocks of BB): the per-request operands (prev
    token row of W1, scales, canvas row, temperature, seed) are loaded once per program and the vocab tiles
    t = program_id(0) + k * programs are software-pipelined (W2 tile / canvas loads of the next tiles in flight), so
    the step streams W2 instead of paying three dependent loads per tile.
    Every element keeps a running (max, first index) over the program's tiles instead of two cross-warp reductions per
    tile; at the end each program atomic_max-es its rows' packed (score, index) into slot[b, step] (order-preserving
    key, ties -> smallest index). The next step reads its prev from slot[b, step - 1]; _bmk_finish_kernel writes
    tok[b, 1..7] and re-arms the slots.
    PDL: launched as a dependent of the previous step; the row operands that do not depend on it are
    computed before griddepcontrol.wait, the next step is released at the start."""
    if PDL:
        gdc_launch_dependents()
    nact = tl.load(nact_ptr)
    b0 = tl.program_id(1) * BB
    if b0 >= nact:
        return
    kk = tl.arange(0, 256)
    bb = B0 + b0 + tl.arange(0, BB)
    bm = bb < B0 + nact
    if PDL:     # operands written before the chain first, then wait for the previous step
        if BC:
            boff = (bb * 7 + step).to(tl.int64) * V
        else:
            brow = tl.minimum(tl.load(tau_ptr + bb, mask=bm, other=0) + 1 + step, 15)
            boff = (bb * 16 + brow).to(tl.int64) * V
        doff = (bb * 7 + step).to(tl.int64) * V
        T = tl.load(temp_ptr + bb, mask=bm, other=0.0)
        seed = tl.load(seed_ptr + bb, mask=bm, other=0)
        hk = draft_key(seed, step)
        inv_t = tl.where(T > 0, 1.0 / tl.where(T > 0, T, 1.0), 0.0)
        gdc_wait()
    sp = tl.load(slot_ptr + bb * 7 + tl.maximum(step - 1, 0), mask=bm & (step > 0), other=0)
    p0 = tl.load(tok_ptr + bb * 8, mask=bm & (step == 0), other=0)
    prev = tl.where(step > 0, _bmk_unpack_idx(sp), p0).to(tl.int64)
    a = tl.load(w1q_ptr + prev[:, None] * 256 + kk[None, :], mask=bm[:, None], other=0.0)
    sa = tl.load(w1s_ptr + prev, mask=bm, other=0.0)
    if not PDL:
        if BC:     # compact draft-head rows (late draft head): row b * 7 + step holds canvas row min(tau + 1 + step, 15)
            boff = (bb * 7 + step).to(tl.int64) * V
        else:
            brow = tl.minimum(tl.load(tau_ptr + bb, mask=bm, other=0) + 1 + step, 15)
            boff = (bb * 16 + brow).to(tl.int64) * V
        doff = (bb * 7 + step).to(tl.int64) * V
        T = tl.load(temp_ptr + bb, mask=bm, other=0.0)
        seed = tl.load(seed_ptr + bb, mask=bm, other=0)
        hk = draft_key(seed, step)      # NOISE == 1: per-row murmur3 prefix (noise.py)
        inv_t = tl.where(T > 0, 1.0 / tl.where(T > 0, T, 1.0), 0.0)
    rv = tl.full([BB, BV], float("-inf"), tl.float32)
    ri = tl.full([BB, BV], 0, tl.int32)
    for t in tl.range(tl.program_id(0), NT, tl.num_programs(0), num_stages=NS):
        idx = t * BV + tl.arange(0, BV)
        vm = idx < V
        w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + kk[None, :], mask=vm[:, None], other=0.0)
        s2 = tl.load(w2s_ptr + idx, mask=vm, other=0.0)
        msk = bm[:, None] & vm[None, :]
        bl = tl.load(b_ptr + boff[:, None] + idx[None, :], mask=msk, other=0.0)
        acc = tl.dot(a, tl.trans(w))                                           # [BB, BV] fp32
        m = (acc * sa[:, None] * s2[None, :]).to(tl.bfloat16).to(tl.float32)
        l = (bl.to(tl.float32) + m).to(tl.bfloat16).to(tl.float32)
        l = (l * inv_scale).to(tl.bfloat16)
        tl.store(dlog_ptr + doff[:, None] + idx[None, :], l, mask=msk)
        lf = l.to(tl.float32)
        if NOISE == 1:
            gl = draft_lnexp_h(draft_hash(hk[:, None], idx[None, :]))
        else:
            u = tl.maximum(tl.rand(seed[:, None] + 0 * idx[None, :],
                                   step * V + idx[None, :] + 0 * bb[:, None]), 1e-20)
            gl = tl.log(-tl.log(u))
        sc = tl.where((T > 0)[:, None], lf * inv_t[:, None] - gl, lf)
        sc = tl.where(vm[None, :], sc, -float("inf"))
        # tiles in increasing t: strict > keeps the smallest index of equal scores per lane
        upd = sc > rv
        ri = tl.where(upd, idx[None, :] + 0 * bb[:, None], ri)
        rv = tl.where(upd, sc, rv)

    best = tl.max(rv, 1)
    bi = tl.min(tl.where(rv == best[:, None], ri, 2147483647), 1)
    tl.atomic_max(slot_ptr + bb * 7 + step, _bmk_pack(best, bi), mask=bm, sem="relaxed")


@triton.jit
def _bmk_rows(B0, r0, nact, step, tok_ptr, tau_ptr, temp_ptr, seed_ptr, w1s_ptr, slot_ptr, V, R: tl.constexpr,
              BC: tl.constexpr):
    """per-row operands of _bmk_step2_kernel for rows r0 .. r0 + R - 1 of the request block"""
    bb = B0 + r0 + tl.arange(0, R)
    bm = bb < B0 + nact
    sp = tl.load(slot_ptr + bb * 7 + tl.maximum(step - 1, 0), mask=bm & (step > 0), other=0)
    p0 = tl.load(tok_ptr + bb * 8, mask=bm & (step == 0), other=0)
    prev = tl.where(step > 0, _bmk_unpack_idx(sp), p0).to(tl.int64)
    sa = tl.load(w1s_ptr + prev, mask=bm, other=0.0)
    if BC:
        boff = (bb * 7 + step).to(tl.int64) * V
    else:
        brow = tl.minimum(tl.load(tau_ptr + bb, mask=bm, other=0) + 1 + step, 15)
        boff = (bb * 16 + brow).to(tl.int64) * V
    doff = (bb * 7 + step).to(tl.int64) * V
    T = tl.load(temp_ptr + bb, mask=bm, other=0.0)
    seed = tl.load(seed_ptr + bb, mask=bm, other=0)
    hk = draft_key(seed, step)
    inv_t = tl.where(T > 0, 1.0 / tl.where(T > 0, T, 1.0), 0.0)
    return bb, bm, prev, sa, boff, doff, T, hk, inv_t


@triton.jit
def _bmk_elem(acc, bl, bb, sa, s2, idx, vm, msk, doff, dlog_ptr, inv_scale, T, hk, inv_t, rv, ri):
    """_bmk_step2_kernel's per-element tile code (NOISE = 1) on one row group (same expressions)"""
    m = (acc * sa[:, None] * s2[None, :]).to(tl.bfloat16).to(tl.float32)
    l = (bl.to(tl.float32) + m).to(tl.bfloat16).to(tl.float32)
    l = (l * inv_scale).to(tl.bfloat16)
    tl.store(dlog_ptr + doff[:, None] + idx[None, :], l, mask=msk)
    lf = l.to(tl.float32)
    gl = draft_lnexp_h(draft_hash(hk[:, None], idx[None, :]))
    sc = tl.where((T > 0)[:, None], lf * inv_t[:, None] - gl, lf)
    sc = tl.where(vm[None, :], sc, -float("inf"))
    upd = sc > rv
    ri = tl.where(upd, idx[None, :] + 0 * bb[:, None], ri)
    rv = tl.where(upd, sc, rv)
    return rv, ri


@triton.jit(do_not_specialize=['step', 'B0', 'NT'])
def _bmk_step3_kernel(tok_ptr, tau_ptr, temp_ptr, seed_ptr, nact_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
                      dlog_ptr, step, V, NT, inv_scale, B0, slot_ptr, BV: tl.constexpr, NS: tl.constexpr,
                      BC: tl.constexpr = False, PDL: tl.constexpr = False):
    """_bmk_step2_kernel (NOISE = 1, BB = 16) with the per-element work in two 8-row halves: the 16-row
    MMA as before, its accumulator split by rows, and a half without active requests skipped (B <= 8, the last
    block at 17-24 requests ...). Per row and element the same expressions -> same logits, scores and argmax."""
    if PDL:     # release the next step at the start, wait before reading the previous step's slots
        gdc_launch_dependents()
    nact = tl.load(nact_ptr)
    b0 = tl.program_id(1) * 16
    if b0 >= nact:
        return
    if PDL:
        gdc_wait()
    two = b0 + 8 < nact
    kk = tl.arange(0, 256)
    bb = B0 + b0 + tl.arange(0, 16)
    bm = bb < B0 + nact
    sp = tl.load(slot_ptr + bb * 7 + tl.maximum(step - 1, 0), mask=bm & (step > 0), other=0)
    p0 = tl.load(tok_ptr + bb * 8, mask=bm & (step == 0), other=0)
    prev = tl.where(step > 0, _bmk_unpack_idx(sp), p0).to(tl.int64)
    a = tl.load(w1q_ptr + prev[:, None] * 256 + kk[None, :], mask=bm[:, None], other=0.0)
    bb0, bm0, prev0, sa0, boff0, doff0, T0, hk0, it0 = _bmk_rows(B0, b0, nact, step, tok_ptr, tau_ptr, temp_ptr,
                                                                 seed_ptr, w1s_ptr, slot_ptr, V, 8, BC)
    bb1, bm1, prev1, sa1, boff1, doff1, T1, hk1, it1 = _bmk_rows(B0, b0 + 8, nact, step, tok_ptr, tau_ptr, temp_ptr,
                                                                 seed_ptr, w1s_ptr, slot_ptr, V, 8, BC)
    rv0 = tl.full([8, BV], float("-inf"), tl.float32)
    ri0 = tl.full([8, BV], 0, tl.int32)
    rv1 = tl.full([8, BV], float("-inf"), tl.float32)
    ri1 = tl.full([8, BV], 0, tl.int32)
    for t in tl.range(tl.program_id(0), NT, tl.num_programs(0), num_stages=NS):
        idx = t * BV + tl.arange(0, BV)
        vm = idx < V
        w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + kk[None, :], mask=vm[:, None], other=0.0)
        s2 = tl.load(w2s_ptr + idx, mask=vm, other=0.0)
        msk0 = bm0[:, None] & vm[None, :]
        bl0 = tl.load(b_ptr + boff0[:, None] + idx[None, :], mask=msk0, other=0.0)
        msk1 = bm1[:, None] & vm[None, :]
        bl1 = tl.load(b_ptr + boff1[:, None] + idx[None, :], mask=msk1, other=0.0)
        acc = tl.dot(a, tl.trans(w))                                           # [16, BV] fp32
        acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, [2, 8, BV]), [1, 2, 0]))
        rv0, ri0 = _bmk_elem(acc0, bl0, bb0, sa0, s2, idx, vm, msk0, doff0, dlog_ptr, inv_scale, T0, hk0, it0,
                             rv0, ri0)
        if two:
            rv1, ri1 = _bmk_elem(acc1, bl1, bb1, sa1, s2, idx, vm, msk1, doff1, dlog_ptr, inv_scale, T1, hk1, it1,
                                 rv1, ri1)
    best = tl.max(rv0, 1)
    bi = tl.min(tl.where(rv0 == best[:, None], ri0, 2147483647), 1)
    tl.atomic_max(slot_ptr + bb0 * 7 + step, _bmk_pack(best, bi), mask=bm0, sem="relaxed")
    if two:
        best = tl.max(rv1, 1)
        bi = tl.min(tl.where(rv1 == best[:, None], ri1, 2147483647), 1)
        tl.atomic_max(slot_ptr + bb1 * 7 + step, _bmk_pack(best, bi), mask=bm1, sem="relaxed")


@triton.jit
def _bmk_pack(f, i):
    """order-preserving (score, -index) int64 key: atomic_max = max score, ties -> smallest index (-0.0 -> +0.0)"""
    b = (f + 0.0).to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) & 0x7FFFFFFF)
    return (k.to(tl.int64) << 32) | (2147483647 - i).to(tl.int64)


@triton.jit
def _bmk_unpack_idx(p):
    return (2147483647 - (p & 0xFFFFFFFF)).to(tl.int64)


@triton.jit(do_not_specialize=['B0'])
def _bmk_finish_kernel(slot_ptr, tok_ptr, nact_ptr, B0, seed_ptr=None, BUMP: tl.constexpr = False, cnt_ptr=None,
                       NCNT: tl.constexpr = 0, KS: tl.constexpr = 7):
    """End of the chain: drafts tok[b, 1..7] from the step slots, slots re-armed (int64 min) for the next chain.
    BUMP: also the pass's seed bump (seed[b] + 1 for b < nact). NCNT > 0: program 0 also zeroes
    the NCNT step counters of _bmk_pers_kernel (that kernel has completed)."""
    if NCNT > 0:
        if tl.program_id(0) == 0:
            q = tl.arange(0, NCNT)
            tl.store(cnt_ptr + q, tl.zeros([NCNT], tl.int32))
    if tl.program_id(0) >= tl.load(nact_ptr):
        return
    b = B0 + tl.program_id(0)
    if BUMP:
        tl.store(seed_ptr + b, tl.load(seed_ptr + b) + 1)
    j = tl.arange(0, 8)
    jm = j < KS
    v = tl.load(slot_ptr + b * 7 + j, mask=jm, other=0)
    tl.store(tok_ptr + b * 8 + 1 + j, _bmk_unpack_idx(v), mask=jm)
    tl.store(slot_ptr + b * 7 + j, tl.full([8], -9223372036854775808, tl.int64), mask=jm)


@triton.jit
def _bmk_wait(cnt_ptr, tgt, err_ptr, SPIN: tl.constexpr):
    """spin (acquire) until the counter reaches tgt; gives up after SPIN polls and counts it in the error word (the
    chain's drafts are then wrong, never a wedged GPU; the scheduler loops check the word)"""
    cur = tl.atomic_add(cnt_ptr, 0, sem="acquire", scope="gpu")
    n = 0
    while (cur < tgt) & (n < SPIN):
        cur = tl.atomic_add(cnt_ptr, 0, sem="acquire", scope="gpu")
        n += 1
    if cur < tgt:
        tl.atomic_add(err_ptr, 1)


@triton.jit
def _bmk_pstep(step, j, P, blk, nact, tok_ptr, tau_ptr, temp_ptr, seed_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
               dlog_ptr, V, NT, inv_scale, B0, slot_ptr, cnt_ptr, err_ptr, BV: tl.constexpr, NS: tl.constexpr,
               BC: tl.constexpr, SPIN: tl.constexpr):
    """one chain step of request block blk for CTA j of P (see _bmk_pers_kernel)"""
    b0 = blk * 16
    two = b0 + 8 < nact
    kk = tl.arange(0, 256)
    bb = B0 + b0 + tl.arange(0, 16)
    bm = bb < B0 + nact
    if BC:
        boff = (bb * 7 + step).to(tl.int64) * V
    else:
        brow = tl.minimum(tl.load(tau_ptr + bb, mask=bm, other=0) + 1 + step, 15)
        boff = (bb * 16 + brow).to(tl.int64) * V
    doff = (bb * 7 + step).to(tl.int64) * V
    T = tl.load(temp_ptr + bb, mask=bm, other=0.0)
    seed = tl.load(seed_ptr + bb, mask=bm, other=0)
    hk = draft_key(seed, step)
    inv_t = tl.where(T > 0, 1.0 / tl.where(T > 0, T, 1.0), 0.0)
    if step > 0:
        # plain loads after the acquire (the acquire makes the released slots visible; .cg loads here cost ~1.6 us
        # per step)
        _bmk_wait(cnt_ptr + blk * 7 + step - 1, P, err_ptr, SPIN)
        sp = tl.load(slot_ptr + bb * 7 + step - 1, mask=bm, other=0)
        prev = _bmk_unpack_idx(sp)
    else:
        prev = tl.load(tok_ptr + bb * 8, mask=bm, other=0).to(tl.int64)
    a = tl.load(w1q_ptr + prev[:, None] * 256 + kk[None, :], mask=bm[:, None], other=0.0)
    if two:
        sa = tl.load(w1s_ptr + prev, mask=bm, other=0.0)
        rv = tl.full([16, BV], float("-inf"), tl.float32)
        ri = tl.full([16, BV], 0, tl.int32)
        for t in tl.range(j, NT, P, num_stages=NS):
            idx = t * BV + tl.arange(0, BV)
            vm = idx < V
            w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + kk[None, :], mask=vm[:, None], other=0.0)
            s2 = tl.load(w2s_ptr + idx, mask=vm, other=0.0)
            msk = bm[:, None] & vm[None, :]
            bl = tl.load(b_ptr + boff[:, None] + idx[None, :], mask=msk, other=0.0)
            acc = tl.dot(a, tl.trans(w))                                           # [16, BV] fp32
            rv, ri = _bmk_elem(acc, bl, bb, sa, s2, idx, vm, msk, doff, dlog_ptr, inv_scale, T, hk, inv_t, rv, ri)
        best = tl.max(rv, 1)
        bi = tl.min(tl.where(rv == best[:, None], ri, 2147483647), 1)
        tl.atomic_max(slot_ptr + bb * 7 + step, _bmk_pack(best, bi), mask=bm, sem="relaxed")
    else:
        # step3's code: halves of 8 rows (row operands re-derived per half from the same loads)
        bb0 = B0 + b0 + tl.arange(0, 8)
        bm0 = bb0 < B0 + nact
        if step > 0:
            sp0 = tl.load(slot_ptr + bb0 * 7 + step - 1, mask=bm0, other=0)
            prev0 = _bmk_unpack_idx(sp0)
        else:
            prev0 = tl.load(tok_ptr + bb0 * 8, mask=bm0, other=0).to(tl.int64)
        sa0 = tl.load(w1s_ptr + prev0, mask=bm0, other=0.0)
        if BC:
            boff0 = (bb0 * 7 + step).to(tl.int64) * V
        else:
            boff0 = (bb0 * 16 + tl.minimum(tl.load(tau_ptr + bb0, mask=bm0, other=0) + 1 + step, 15)).to(tl.int64) * V
        doff0 = (bb0 * 7 + step).to(tl.int64) * V
        T0 = tl.load(temp_ptr + bb0, mask=bm0, other=0.0)
        hk0 = draft_key(tl.load(seed_ptr + bb0, mask=bm0, other=0), step)
        it0 = tl.where(T0 > 0, 1.0 / tl.where(T0 > 0, T0, 1.0), 0.0)
        bb1 = bb0 + 8
        bm1 = bb1 < B0 + nact
        if step > 0:
            sp1 = tl.load(slot_ptr + bb1 * 7 + step - 1, mask=bm1, other=0)
            prev1 = _bmk_unpack_idx(sp1)
        else:
            prev1 = tl.load(tok_ptr + bb1 * 8, mask=bm1, other=0).to(tl.int64)
        sa1 = tl.load(w1s_ptr + prev1, mask=bm1, other=0.0)
        if BC:
            boff1 = (bb1 * 7 + step).to(tl.int64) * V
        else:
            boff1 = (bb1 * 16 + tl.minimum(tl.load(tau_ptr + bb1, mask=bm1, other=0) + 1 + step, 15)).to(tl.int64) * V
        doff1 = (bb1 * 7 + step).to(tl.int64) * V
        T1 = tl.load(temp_ptr + bb1, mask=bm1, other=0.0)
        hk1 = draft_key(tl.load(seed_ptr + bb1, mask=bm1, other=0), step)
        it1 = tl.where(T1 > 0, 1.0 / tl.where(T1 > 0, T1, 1.0), 0.0)
        rv0 = tl.full([8, BV], float("-inf"), tl.float32)
        ri0 = tl.full([8, BV], 0, tl.int32)
        rv1 = tl.full([8, BV], float("-inf"), tl.float32)
        ri1 = tl.full([8, BV], 0, tl.int32)
        for t in tl.range(j, NT, P, num_stages=NS):
            idx = t * BV + tl.arange(0, BV)
            vm = idx < V
            w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + kk[None, :], mask=vm[:, None], other=0.0)
            s2 = tl.load(w2s_ptr + idx, mask=vm, other=0.0)
            msk0 = bm0[:, None] & vm[None, :]
            bl0 = tl.load(b_ptr + boff0[:, None] + idx[None, :], mask=msk0, other=0.0)
            msk1 = bm1[:, None] & vm[None, :]
            bl1 = tl.load(b_ptr + boff1[:, None] + idx[None, :], mask=msk1, other=0.0)
            acc = tl.dot(a, tl.trans(w))                                           # [16, BV] fp32
            acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, [2, 8, BV]), [1, 2, 0]))
            rv0, ri0 = _bmk_elem(acc0, bl0, bb0, sa0, s2, idx, vm, msk0, doff0, dlog_ptr, inv_scale, T0, hk0, it0,
                                 rv0, ri0)
            if two:
                rv1, ri1 = _bmk_elem(acc1, bl1, bb1, sa1, s2, idx, vm, msk1, doff1, dlog_ptr, inv_scale, T1, hk1,
                                     it1, rv1, ri1)
        bh0 = tl.max(rv0, 1)
        bih0 = tl.min(tl.where(rv0 == bh0[:, None], ri0, 2147483647), 1)
        tl.atomic_max(slot_ptr + bb0 * 7 + step, _bmk_pack(bh0, bih0), mask=bm0, sem="relaxed")
        if two:
            bh1 = tl.max(rv1, 1)
            bih1 = tl.min(tl.where(rv1 == bh1[:, None], ri1, 2147483647), 1)
            tl.atomic_max(slot_ptr + bb1 * 7 + step, _bmk_pack(bh1, bih1), mask=bm1, sem="relaxed")
    # every thread's slot atomics before the release (CTA barrier, then one release add: CUTLASS semaphore order)
    tl.debug_barrier()
    tl.atomic_add(cnt_ptr + blk * 7 + step, 1, sem="release", scope="gpu")


@triton.jit(do_not_specialize=['B0', 'NT', 'P', 'NBLK'])
def _bmk_pers_kernel(tok_ptr, tau_ptr, temp_ptr, seed_ptr, nact_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
                     dlog_ptr, V, NT, inv_scale, B0, slot_ptr, cnt_ptr, err_ptr, P, NBLK, BV: tl.constexpr,
                     NS: tl.constexpr, BC: tl.constexpr = False, SPIN: tl.constexpr = 1048576):
    """The whole 7-step chain in one launch. Every (step, request block) is run by P CTAs: CTA j runs
    _bmk_step2_kernel's program j (tiles j, j + P, ...; same per-tile expressions, per-lane running max, packed
    atomic_max into slot[b, step]), then releases the (block, step) counter. CTA c = (step, block, j), step-major: a
    step > 0 CTA does everything that does not depend on the previous draft (its row operands) first, then waits
    (acquire, bounded) for the P CTAs of step - 1 of its block -- CTAs with lower indices, which the hardware
    dispatches first, so the wait cannot deadlock -- and reads prev from the slots. A block's next step starts as
    soon as its own previous step is done, and CTAs of the next step fill the SMs freed by the current one (no
    per-step launch, no two-wave quantization at > 16 requests). The counters are re-armed by _bmk_finish_kernel.
    Per block: step2's 16-row code if both halves hold active requests, else step3's single-half code."""
    c = tl.program_id(0)
    nact = tl.load(nact_ptr)
    sb = P * NBLK
    step = c // sb
    rr = c - step * sb
    blk = rr // P
    j = rr - blk * P
    if blk * 16 >= nact:
        return
    _bmk_pstep(step, j, P, blk, nact, tok_ptr, tau_ptr, temp_ptr, seed_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
               dlog_ptr, V, NT, inv_scale, B0, slot_ptr, cnt_ptr, err_ptr, BV, NS, BC, SPIN)


@triton.jit(do_not_specialize=['B0', 'NT', 'P', 'NBLK'])
def _bmk_wide_kernel(tok_ptr, tau_ptr, temp_ptr, seed_ptr, nact_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
                     dlog_ptr, V, NT, inv_scale, B0, slot_ptr, cnt_ptr, err_ptr, P, NBLK, BV: tl.constexpr,
                     RB: tl.constexpr, NS: tl.constexpr, SPIN: tl.constexpr = 1048576, KS: tl.constexpr = 7):
    """_bmk_pers_kernel (compact draft-head rows) on blocks of RB (32 / 64) requests: every (step, block) streams the
    whole of W2 (67 MB), so the traffic falls with the block size. Same expressions per element."""
    c = tl.program_id(0)
    nact = tl.load(nact_ptr)
    sb = P * NBLK
    step = c // sb
    rr = c - step * sb
    blk = rr // P
    j = rr - blk * P
    b0 = blk * RB
    if b0 >= nact:
        return
    kk = tl.arange(0, 256)
    bb = B0 + b0 + tl.arange(0, RB)
    bm = bb < B0 + nact
    boff = (bb * 7 + step).to(tl.int64) * V
    bsrc = (bb * KS + step).to(tl.int64) * V        # KS: draft rows per request in b_ptr
    T = tl.load(temp_ptr + bb, mask=bm, other=0.0)
    seed = tl.load(seed_ptr + bb, mask=bm, other=0)
    hk = draft_key(seed, step)
    inv_t = tl.where(T > 0, 1.0 / tl.where(T > 0, T, 1.0), 0.0)
    if step > 0:
        _bmk_wait(cnt_ptr + blk * 7 + step - 1, P, err_ptr, SPIN)
        prev = _bmk_unpack_idx(tl.load(slot_ptr + bb * 7 + step - 1, mask=bm, other=0))
    else:
        prev = tl.load(tok_ptr + bb * 8, mask=bm, other=0).to(tl.int64)
    a = tl.load(w1q_ptr + prev[:, None] * 256 + kk[None, :], mask=bm[:, None], other=0.0)
    sa = tl.load(w1s_ptr + prev, mask=bm, other=0.0)
    rv = tl.full([RB, BV], float("-inf"), tl.float32)
    ri = tl.full([RB, BV], 0, tl.int32)
    for t in tl.range(j, NT, P, num_stages=NS):
        idx = t * BV + tl.arange(0, BV)
        vm = idx < V
        w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + kk[None, :], mask=vm[:, None], other=0.0)
        s2 = tl.load(w2s_ptr + idx, mask=vm, other=0.0)
        msk = bm[:, None] & vm[None, :]
        bl = tl.load(b_ptr + bsrc[:, None] + idx[None, :], mask=msk, other=0.0)
        acc = tl.dot(a, tl.trans(w))
        rv, ri = _bmk_elem(acc, bl, bb, sa, s2, idx, vm, msk, boff, dlog_ptr, inv_scale, T, hk, inv_t, rv, ri)
    best = tl.max(rv, 1)
    bi = tl.min(tl.where(rv == best[:, None], ri, 2147483647), 1)
    tl.atomic_max(slot_ptr + bb * 7 + step, _bmk_pack(best, bi), mask=bm, sem="relaxed")
    tl.debug_barrier()
    tl.atomic_add(cnt_ptr + blk * 7 + step, 1, sem="release", scope="gpu")


class BatchedMarkov:
    """7-step Markov draft chain per request (same math as draft.py's), every step one sweep of W2 for all requests in
    blocks of 16, its result through packed atomic_max slots. Three arrangements, same tokens: one launch for the whole
    chain from 17 requests (two or more request blocks; with one there are no free SM slots for the next step's CTAs), a
    half-block step kernel up to 8, the plain step kernel between (and for the philox noise of ZAYA_DRAFT_NOISE)."""
    bv, bb = 64, 16             # vocab tile, requests per block
    # _bmk_wide_kernel: fewest requests, requests per block, vocab tile, warps, CTAs per SM. 64 / 96 / 128 requests
    # -0.07 / -0.21 / -0.28 ms per pass, bitwise
    wide = (49, 64, 32, 4, 6)

    def __init__(self, V: int, bmax: int, device="cuda"):
        self.V = V
        self.nt = triton.cdiv(V, self.bv)
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.progs = min(self.nt, nsm * 4)      # programs per step and request block
        self.ptot = nsm * 6                     # one launch: CTAs per step over all blocks
        self.noise = noise_id()
        self.pdl = _PDL_DEFAULT
        self.slot = torch.full((bmax * 7,), -9223372036854775808, dtype=torch.int64, device=device)
        # one launch: finished-CTA counters per (block, step), re-armed by the finish kernel; step waits that timed out
        # (never in a correct run; every pass's record carries the word)
        self.ncnt = triton.next_power_of_2(triton.cdiv(bmax, 16) * 7)
        self.cnt = torch.zeros(self.ncnt, dtype=torch.int32, device=device)
        self.err = torch.zeros(1, dtype=torch.int32, device=device)

    def __call__(self, NB, tok_v, tau, temp, seed, nact, w1q, w1s, w2q, w2s, B_all, dlog, inv_scale: float, b0: int = 0,
                 bc: bool = False, bump: bool = False, ks: int = 7):
        """tok_v int64 [*, 8] (col 0 = Y, written: cols 1..7 = drafts); tau int64 [*] (canvas row selection);
        B_all bf16 [* x 16, V] (bc: [* x 7, V], the gathered rows tau + 1 ..); dlog bf16 [*, 7, V]; seed int64 [*]
        (bumped here with `bump`)."""
        nblk = triton.cdiv(NB, self.bb)
        lo, rb, bv, nw, per = self.wide
        if NB >= lo and self.noise == 1 and bc:
            nblk, nt = triton.cdiv(NB, rb), triton.cdiv(self.V, bv)
            pp = min(self.ptot // 6 * per // nblk, nt)
            kw = dict(KS=ks) if ks != 7 else {}       # ks drafts per request instead of 7 (B_all [* x ks, V])
            _bmk_wide_kernel[(ks * nblk * pp,)](tok_v, tau, temp, seed, nact, w1q, w1s, w2q, w2s, B_all, dlog, self.V,
                                               nt, inv_scale, b0, self.slot, self.cnt, self.err, pp, nblk, BV=bv, RB=rb,
                                               NS=3, num_warps=nw, **kw)
            _bmk_finish_kernel[(NB,)](self.slot, tok_v, nact, b0, seed_ptr=seed, BUMP=bump, cnt_ptr=self.cnt,
                                      NCNT=self.ncnt, num_warps=1, **kw)
            return
        if NB >= 17 and self.noise == 1:
            pp = min(self.ptot // nblk, self.nt)
            _bmk_pers_kernel[(7 * nblk * pp,)](tok_v, tau, temp, seed, nact, w1q, w1s, w2q, w2s, B_all, dlog, self.V,
                                               self.nt, inv_scale, b0, self.slot, self.cnt, self.err, pp, nblk,
                                               BV=self.bv, NS=3, BC=bc, num_warps=4)
            _bmk_finish_kernel[(NB,)](self.slot, tok_v, nact, b0, seed_ptr=seed, BUMP=bump, cnt_ptr=self.cnt,
                                      NCNT=self.ncnt, num_warps=1)
            return
        for i in range(7):
            pdl = self.pdl and i > 0      # step 0 follows a cross-stream wait: triggers only (its wait is a no-op)
            if NB <= 8 and self.noise == 1:
                _bmk_step3_kernel[(self.progs, nblk)](tok_v, tau, temp, seed, nact, w1q, w1s, w2q, w2s, B_all, dlog, i,
                                                      self.V, self.nt, inv_scale, b0, self.slot, BV=self.bv, NS=3,
                                                      num_warps=4, BC=bc, PDL=self.pdl, launch_pdl=pdl)
            else:
                _bmk_step2_kernel[(self.progs, nblk)](tok_v, tau, temp, seed, nact, w1q, w1s, w2q, w2s, B_all, dlog, i,
                                                      self.V, self.nt, inv_scale, b0, BV=self.bv, BB=self.bb, NS=3,
                                                      num_warps=4, NOISE=self.noise, slot_ptr=self.slot, BC=bc,
                                                      PDL=self.pdl, launch_pdl=pdl)
        _bmk_finish_kernel[(NB,)](self.slot, tok_v, nact, b0, seed_ptr=seed, BUMP=bump, num_warps=1, cnt_ptr=None,
                                  NCNT=0)


@triton.jit(do_not_specialize=['NB'])
def _bhrec_kernel(rec_ptr, NB, e0_ptr, e1_ptr, e2_ptr, hring_ptr, ctr_ptr, RING: tl.constexpr, W: tl.constexpr,
                  BLOCK: tl.constexpr):
    """The pass's records rec[:NB] ([NB, 10] int64) and the error words (decode MoE / chain / prefill
    MoE timeout counters) straight into slot (pass counter % RING) of a pinned host ring [RING, W]; the
    sequence word (counter + 1, word W - 1) is stored after a system-scope fence. Replaces the scheduler loop's D2H
    copies of the record and of each error word after every graph replay (~11-26 us of stream time per pass)."""
    c = tl.load(ctr_ptr)
    base = hring_ptr + (c % RING) * W
    offs = tl.arange(0, BLOCK)
    n = NB * 10
    for o in range(0, n, BLOCK):
        m = o + offs < n
        tl.store(base + o + offs, tl.load(rec_ptr + o + offs, mask=m, other=0), mask=m)
    tl.store(base + (W - 4), tl.load(e0_ptr).to(tl.int64))
    tl.store(base + (W - 3), tl.load(e1_ptr).to(tl.int64))
    tl.store(base + (W - 2), tl.load(e2_ptr).to(tl.int64))
    _sys_fence()
    tl.debug_barrier()
    tl.store(base + (W - 1), c + 1)
    tl.store(ctr_ptr, c + 1)


def bhrec(rec, NB, errs, hring, ctr):
    """launch _bhrec_kernel: errs = three int32 / int64 one-element device tensors (zeros for unused sources)"""
    RING, W = hring.shape
    _bhrec_kernel[(1,)](rec, NB, errs[0], errs[1], errs[2], hring, ctr, RING=RING, W=W, BLOCK=1024, num_warps=4)
