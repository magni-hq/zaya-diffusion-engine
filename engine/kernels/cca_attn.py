"""CCA fused into split-K attention (one stage fewer per layer than cca.py + attention.py v2).

grid (10, NSPLIT) of the split kernel:
  q-head CTAs (h < 8, split sp): compute this head's CCA q for all 24 rows in registers (same math as
      cca._cca_tc_pre_kernel), then attend over the CACHED keys [0, P) of their split (written by earlier passes: every
      row may see all of them, no masking). Split 0 also stores q (for the combine) and this head's ring channels.
  kv CTAs (h = 8 + kvh, split 0 only): compute K/V of the 24 new rows; verify rows -> KV cache at P..P+7, canvas rows
      -> kc/vc scratch; ring channels (+ delayed-V ring).
combine kernel, grid (8 heads, 24 rows): merges the split partials with the new keys: verify key P+j is visible to
  verify row i iff j <= i and to canvas rows iff j == 0 (position P); the 16 canvas keys are visible to canvas rows.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT


@triton.jit
def _gx(p_ptr, xring_ptr, src, rpos, rmask, ch, PS: tl.constexpr):
    from_p = (src >= 0) & rmask
    vp = tl.load(p_ptr + tl.maximum(src, 0)[:, None] * PS + ch[None, :], mask=from_p[:, None], other=0.0)
    slot = ((rpos % 16) + 16) % 16
    use_r = (src < 0) & (rpos >= 0) & rmask
    vr = tl.load(xring_ptr + slot[:, None] * 1280 + ch[None, :], mask=use_r[:, None], other=0.0)
    return tl.where(from_p[:, None], vp, vr).to(tl.float32)


@triton.jit
def _cca_head32(p_ptr, xring_ptr, P, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr, h, PS: tl.constexpr):
    """CCA output (post norm + RoPE, fp32 [32, 128], rows >= 24 meaningless) for head h (0..7 q, 8..9 k)."""
    r = tl.arange(0, 32)
    rmask = r < 24
    is_v = r < 8
    c = r - 8
    o = tl.arange(0, 128)
    ch = h * 128 + o
    src1 = tl.where(is_v, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
    src2 = tl.where(is_v, tl.where(r >= 2, r - 2, -1), tl.where(c >= 2, r - 2, tl.where(c == 1, 0, -1)))
    rp1 = P + r - 1
    rp2 = tl.where(is_v, P + r - 2, P - 1)
    x0 = tl.load(p_ptr + r[:, None] * PS + ch[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    x1 = _gx(p_ptr, xring_ptr, src1, rp1, rmask, ch, PS)
    x2 = _gx(p_ptr, xring_ptr, src2, rp2, rmask, ch, PS)
    w0 = tl.load(dw_ptr + ch * 2).to(tl.float32)[None, :]
    w1 = tl.load(dw_ptr + ch * 2 + 1).to(tl.float32)[None, :]
    b = tl.load(db_ptr + ch).to(tl.float32)[None, :]
    d_prev = (w0 * x2 + w1 * x1 + b).to(tl.bfloat16)
    d_cur = (w0 * x1 + w1 * x0 + b).to(tl.bfloat16)
    gbase = gw_ptr + h * 2 * 128 * 128
    gin = tl.arange(0, 128)[:, None] * 128 + o[None, :]
    y = tl.dot(d_prev, tl.load(gbase + gin)) + tl.dot(d_cur, tl.load(gbase + 128 * 128 + gin))
    y += tl.load(gb_ptr + h * 128 + o).to(tl.float32)[None, :]
    is_q = h < 8
    kvh = tl.where(is_q, h // 4, h - 8)
    rowp = p_ptr + r[:, None] * PS
    km = rmask[:, None]
    kr = tl.load(rowp + 1024 + kvh * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    if is_q:
        own = tl.load(rowp + h * 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
    else:
        qb = rowp + kvh * 4 * 128
        own = (tl.load(qb + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 128 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 256 + o[None, :], mask=km, other=0.0).to(tl.float32)
               + tl.load(qb + 384 + o[None, :], mask=km, other=0.0).to(tl.float32)) * 0.25
    y += 0.5 * (own + kr)
    sc = 11.313708498984761 / tl.maximum(tl.sqrt(tl.sum(y * y, 1)), 1e-12)
    sc = tl.where(is_q, sc, sc * tl.load(temp_ptr + kvh).to(tl.float32))
    y = y * sc[:, None]
    ya = tl.reshape(tl.permute(tl.reshape(y, [32, 4, 32]), (0, 2, 1)), [32, 32, 2, 2])
    y_a, y_b = tl.split(ya)
    g0_, g2_ = tl.split(y_a)
    g1_, g3_ = tl.split(y_b)
    pos = tl.where(is_v, P + r, P + 1 + c).to(tl.float32)
    ang = pos[:, None] * tl.load(invf_ptr + tl.arange(0, 32))[None, :]
    cs, sn = tl.cos(ang), tl.sin(ang)
    yy = tl.join(tl.join(g0_ * cs - g1_ * sn, g2_), tl.join(g1_ * cs + g0_ * sn, g3_))
    return tl.reshape(tl.permute(tl.reshape(yy, [32, 32, 4]), (0, 2, 1)), [32, 128]), x0


@triton.jit
def _cca_attn_split_kernel(p_ptr, xring_ptr, vdring_ptr, pos_ptr, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr,
                           q_ptr, kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, o_ptr, m_ptr, l_ptr, scale,
                           PS: tl.constexpr, NSPLIT: tl.constexpr, BLOCK_N: tl.constexpr, MIN_KEYS: tl.constexpr,
                           NS: tl.constexpr, PDL: tl.constexpr):
    hh = tl.program_id(0)
    sp = tl.program_id(1)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    P = tl.load(pos_ptr)
    r = tl.arange(0, 32)
    rmask = r < 24
    vrows = (r < 8) & rmask
    o = tl.arange(0, 128)
    nsp = tl.maximum(tl.minimum(NSPLIT, tl.cdiv(P, MIN_KEYS)), 1)
    if hh < 8:
        if sp < nsp:
            y, x0 = _cca_head32(p_ptr, xring_ptr, P, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr, hh, PS)
            q = y.to(tl.bfloat16)
            if sp == 0:
                tl.store(q_ptr + (r[:, None] * 8 + hh) * 128 + o[None, :], q, mask=rmask[:, None])
                tl.store(xring_ptr + ((P + r) % 16)[:, None] * 1280 + (hh * 128 + o)[None, :], x0.to(tl.bfloat16),
                         mask=vrows[:, None])
            kvh = hh // 4
            nblk = tl.cdiv(P, BLOCK_N)
            per = tl.cdiv(nblk, nsp)
            b0 = sp * per
            b1 = tl.minimum(b0 + per, nblk)
            m_i = tl.full([32], -float("inf"), tl.float32)
            l_i = tl.zeros([32], tl.float32)
            acc = tl.zeros([32, 128], tl.float32)
            for bb in tl.range(b0, b1, num_stages=NS):
                offs_n = bb * BLOCK_N + tl.arange(0, BLOCK_N)
                kmask = offs_n < P
                k = tl.load(kcache_ptr + (offs_n[:, None] * 2 + kvh) * 128 + o[None, :], mask=kmask[:, None], other=0.0)
                v = tl.load(vcache_ptr + (offs_n[:, None] * 2 + kvh) * 128 + o[None, :], mask=kmask[:, None], other=0.0)
                s_ = tl.dot(q, tl.trans(k)) * scale
                s_ = tl.where(kmask[None, :], s_, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(s_, 1))
                m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.exp(m_i - m_safe)
                pr = tl.exp(s_ - m_safe[:, None])
                l_i = l_i * alpha + tl.sum(pr, 1)
                acc = acc * alpha[:, None] + tl.dot(pr.to(tl.bfloat16), v)
                m_i = m_new
            base = (hh * NSPLIT + sp) * 32
            tl.store(o_ptr + (base + r[:, None]) * 128 + o[None, :], acc)
            tl.store(m_ptr + base + r, m_i)
            tl.store(l_ptr + base + r, l_i)
    else:
        if sp == 0:
            kvh = hh - 8
            y, x0 = _cca_head32(p_ptr, xring_ptr, P, dw_ptr, db_ptr, gw_ptr, gb_ptr, temp_ptr, invf_ptr, hh, PS)
            kb = y.to(tl.bfloat16)
            rowp = p_ptr + r[:, None] * PS
            km = rmask[:, None]
            c = r - 8
            if kvh == 0:
                v = tl.load(rowp + 1280 + o[None, :], mask=km, other=0.0)
            else:
                vsrc = tl.where(r < 8, tl.where(r >= 1, r - 1, -1), tl.where(c >= 1, r - 1, 0))
                vp = tl.load(p_ptr + tl.maximum(vsrc, 0)[:, None] * PS + 1408 + o[None, :],
                             mask=((vsrc >= 0) & rmask)[:, None], other=0.0)
                slot = (((P - 1) % 16) + 16) % 16
                vr = tl.load(vdring_ptr + slot * 128 + o)
                vr = tl.where(P - 1 >= 0, vr, 0.0).to(tl.bfloat16)
                v = tl.where((vsrc >= 0)[:, None], vp, vr[None, :])
                vd_now = tl.load(rowp + 1408 + o[None, :], mask=vrows[:, None], other=0.0)
                tl.store(vdring_ptr + ((P + r) % 16)[:, None] * 128 + o[None, :], vd_now, mask=vrows[:, None])
            cm = (r >= 8) & rmask
            tl.store(kcache_ptr + ((P + r)[:, None] * 2 + kvh) * 128 + o[None, :], kb, mask=vrows[:, None])
            tl.store(vcache_ptr + ((P + r)[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=vrows[:, None])
            tl.store(kc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], kb, mask=cm[:, None])
            tl.store(vc_ptr + (c[:, None] * 2 + kvh) * 128 + o[None, :], v, mask=cm[:, None])
            tl.store(xring_ptr + ((P + r) % 16)[:, None] * 1280 + (hh * 128 + o)[None, :], x0.to(tl.bfloat16),
                     mask=vrows[:, None])
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _cca_attn_combine_kernel(q_ptr, kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, o_ptr, m_ptr, l_ptr, pos_ptr, out_ptr,
                             scale, NSPLIT: tl.constexpr, MIN_KEYS: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    h = tl.program_id(0)
    row = tl.program_id(1)
    kvh = h // 4
    P = tl.load(pos_ptr)
    nsp = tl.maximum(tl.minimum(NSPLIT, tl.cdiv(P, MIN_KEYS)), 1)
    d = tl.arange(0, 128)
    q = tl.load(q_ptr + (row * 8 + h) * 128 + d).to(tl.float32)
    # new keys of this pass: verify keys P..P+7 (16 slots, 8 used) and canvas keys
    j = tl.arange(0, 16)
    kv_new = tl.load(kcache_ptr + ((P + j)[:, None] * 2 + kvh) * 128 + d[None, :], mask=(j < 8)[:, None], other=0.0)
    s_new = tl.sum(kv_new.to(tl.float32) * q[None, :], 1) * scale
    vis_new = (j < 8) & tl.where(row < 8, j <= row, j == 0)
    s_new = tl.where(vis_new, s_new, -float("inf"))
    kc = tl.load(kc_ptr + (j[:, None] * 2 + kvh) * 128 + d[None, :]).to(tl.float32)
    s_c = tl.sum(kc * q[None, :], 1) * scale
    s_c = tl.where(row >= 8, s_c, -float("inf"))
    sps = tl.arange(0, NSPLIT)
    spm = sps < nsp
    base = (h * NSPLIT + sps) * 32 + row
    m_all = tl.load(m_ptr + base, mask=spm, other=-float("inf"))
    l_all = tl.load(l_ptr + base, mask=spm, other=0.0)
    o_all = tl.load(o_ptr + base[:, None] * 128 + d[None, :], mask=spm[:, None], other=0.0)
    m_tot = tl.maximum(tl.maximum(tl.max(m_all, 0), tl.max(s_new, 0)), tl.max(s_c, 0))
    wsp = tl.where(m_all == -float("inf"), 0.0, tl.exp(m_all - m_tot))
    l_tot = tl.sum(l_all * wsp, 0)
    acc = tl.sum(o_all * wsp[:, None], 0)
    p_new = tl.exp(s_new - m_tot)
    p_c = tl.exp(s_c - m_tot)
    l_tot += tl.sum(p_new, 0) + tl.sum(p_c, 0)
    v_new = tl.load(vcache_ptr + ((P + j)[:, None] * 2 + kvh) * 128 + d[None, :], mask=(j < 8)[:, None], other=0.0)
    vc = tl.load(vc_ptr + (j[:, None] * 2 + kvh) * 128 + d[None, :]).to(tl.float32)
    acc += tl.sum(p_new[:, None] * v_new.to(tl.float32), 0) + tl.sum(p_c[:, None] * vc, 0)
    tl.store(out_ptr + (row * 8 + h) * 128 + d, (acc / l_tot).to(tl.bfloat16))
    if PDL:
        gdc_launch_dependents()


class CCAAttention:
    """Fused CCA + joint attention for one decode pass (replaces cca_decode + JointAttentionV2)."""

    def __init__(self, device="cuda", nsplit: int = 16, block_n: int = 128, min_keys: int = 256, ns: int = 3,
                 warps: int = 8):
        self.nsplit, self.block_n, self.min_keys, self.ns, self.warps = nsplit, block_n, min_keys, ns, warps
        self.o = torch.empty(8 * nsplit * 32, 128, dtype=torch.float32, device=device)
        self.m = torch.empty(8 * nsplit * 32, dtype=torch.float32, device=device)
        self.l = torch.empty_like(self.m)
        self.scale = 128 ** -0.5

    def __call__(self, p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q, k_cache, v_cache, kc, vc, out):
        _cca_attn_split_kernel[(10, self.nsplit)](p, x_ring, vd_ring, pos, dw, db, gw, gb, temp, inv_freq, q, k_cache,
                                                  v_cache, kc, vc, self.o, self.m, self.l, self.scale, PS=p.stride(0),
                                                  NSPLIT=self.nsplit, BLOCK_N=self.block_n, MIN_KEYS=self.min_keys,
                                                  NS=self.ns, num_warps=self.warps, PDL=_PDL_DEFAULT,
                                                  launch_pdl=_PDL_DEFAULT)
        _cca_attn_combine_kernel[(8, 24)](q, k_cache, v_cache, kc, vc, self.o, self.m, self.l, pos, out, self.scale,
                                          NSPLIT=self.nsplit, MIN_KEYS=self.min_keys, num_warps=2, PDL=_PDL_DEFAULT,
                                          launch_pdl=_PDL_DEFAULT)
        return out
