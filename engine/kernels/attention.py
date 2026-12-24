"""Joint verify+canvas attention for one request (batch 1), CUDA-graph safe (P read from device memory).

Rows 0..7 (verify) at positions P..P+7: causal over cache keys 0..P+j (their K/V were written this pass).
Rows 8..23 (canvas) at P+1..P+16: cache keys 0..P plus all 16 canvas keys (bidirectional).
GQA: q head h -> kv head h // 4. Scale 1/sqrt(128).

Pass 1 (split-K over the cache): grid (2 kv heads, NSPLIT). Each program owns 96 query vectors
(4 q heads x 24 rows, padded to 128) and a contiguous key range; writes fp32 partial (acc, m, l).
Pass 2 (combine): grid (2 kv heads, 24 rows): merges splits, adds the canvas-canvas block for canvas rows.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT

NROWS, NV, NC = 24, 8, 16
HD = 128
_HD, _QPK, _NC = tl.constexpr(128), tl.constexpr(4), tl.constexpr(16)


@triton.jit
def _attn_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, scale,
                       NSPLIT: tl.constexpr, BLOCK_N: tl.constexpr, MIN_KEYS: tl.constexpr, PDL: tl.constexpr,
                       NS: tl.constexpr = 1):
    if PDL:
        gdc_wait()
    kvh = tl.program_id(0)
    sp = tl.program_id(1)
    P = tl.load(pos_ptr)
    total = P + 8                                            # keys 0..P+7
    nblk = tl.cdiv(total, BLOCK_N)
    nsp = tl.minimum(NSPLIT, tl.cdiv(total, MIN_KEYS))      # live splits: >= MIN_KEYS keys each
    if sp >= nsp:
        return
    per = tl.cdiv(nblk, nsp)
    b0 = sp * per
    b1 = tl.minimum(b0 + per, nblk)
    offs_m = tl.arange(0, 128)
    valid_m = offs_m < 96
    qh = offs_m // 24                                        # 0..3 (garbage beyond 96, masked)
    row = offs_m % 24
    head = kvh * _QPK + qh
    offs_d = tl.arange(0, _HD)
    q = tl.load(q_ptr + (row[:, None] * 8 + head[:, None]) * _HD + offs_d[None, :], mask=valid_m[:, None], other=0.0)
    limit = tl.where(row < 8, P + row, P)                    # last visible cache key per row
    m_i = tl.full([128], -float("inf"), tl.float32)
    l_i = tl.zeros([128], tl.float32)
    acc = tl.zeros([128, _HD], tl.float32)
    for b in tl.range(b0, b1, num_stages=NS):
        offs_n = b * BLOCK_N + tl.arange(0, BLOCK_N)
        kmask = offs_n < total
        k = tl.load(k_ptr + (offs_n[:, None] * 2 + kvh) * _HD + offs_d[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        vis = (offs_n[None, :] <= limit[:, None]) & kmask[None, :]
        s = tl.where(vis, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + (offs_n[:, None] * 2 + kvh) * _HD + offs_d[None, :], mask=kmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    base = (kvh * NSPLIT + sp) * 128
    tl.store(o_ptr + (base + offs_m[:, None]) * _HD + offs_d[None, :], acc)
    tl.store(m_ptr + base + offs_m, m_i)
    tl.store(l_ptr + base + offs_m, l_i)
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _attn_combine_kernel(q_ptr, kc_ptr, vc_ptr, o_ptr, m_ptr, l_ptr, pos_ptr, out_ptr, scale,
                         NSPLIT: tl.constexpr, MIN_KEYS: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_wait()
    kvh = tl.program_id(0)
    row = tl.program_id(1)
    nsp = tl.minimum(NSPLIT, tl.cdiv(tl.load(pos_ptr) + 8, MIN_KEYS))
    offs_h = tl.arange(0, _QPK)
    offs_d = tl.arange(0, _HD)
    mrow = offs_h * 24 + row                                 # the 4 query slots of this row in the split layout
    m_tot = tl.full([_QPK], -float("inf"), tl.float32)
    for sp in range(nsp):
        m_tot = tl.maximum(m_tot, tl.load(m_ptr + (kvh * NSPLIT + sp) * 128 + mrow))
    is_canvas = row >= 8
    head = kvh * _QPK + offs_h
    q = tl.load(q_ptr + (row * 8 + head[:, None]) * _HD + offs_d[None, :]).to(tl.float32)       # [4, 128]
    offs_c = tl.arange(0, _NC)
    kc = tl.load(kc_ptr + (offs_c[:, None] * 2 + kvh) * _HD + offs_d[None, :]).to(tl.float32)  # [16, 128]
    sc = tl.sum(q[:, None, :] * kc[None, :, :], 2) * scale                                     # [4, 16]
    sc = tl.where(is_canvas, sc, -float("inf"))
    m_tot = tl.maximum(m_tot, tl.max(sc, 1))
    l_tot = tl.zeros([_QPK], tl.float32)
    acc = tl.zeros([_QPK, _HD], tl.float32)
    for sp in range(nsp):
        base = (kvh * NSPLIT + sp) * 128
        m_s = tl.load(m_ptr + base + mrow)
        w = tl.where(m_s == -float("inf"), 0.0, tl.exp(m_s - m_tot))
        l_tot += tl.load(l_ptr + base + mrow) * w
        acc += tl.load(o_ptr + (base + mrow[:, None]) * _HD + offs_d[None, :]) * w[:, None]
    p = tl.exp(sc - m_tot[:, None])                                                             # [4, 16]
    l_tot += tl.sum(p, 1)
    vc = tl.load(vc_ptr + (offs_c[:, None] * 2 + kvh) * _HD + offs_d[None, :]).to(tl.float32)
    acc += tl.sum(p[:, :, None] * vc[None, :, :], 1)
    out = acc / l_tot[:, None]
    head = kvh * _QPK + offs_h
    tl.store(out_ptr + (row * 8 + head[:, None]) * _HD + offs_d[None, :], out.to(tl.bfloat16))
    if PDL:
        gdc_launch_dependents()


class JointAttention:
    """Static workspace; call(q[24,8,128], k_cache_l[S,2,128], v_cache_l, kc[16,2,128], vc, pos[1] int32)."""

    def __init__(self, device="cuda", nsplit: int = 64, block_n: int = 64, min_keys: int = 256, ns: int = 1,
                 warps: int = 8):
        self.nsplit, self.block_n, self.min_keys, self.ns, self.warps = nsplit, block_n, min_keys, ns, warps
        self.o = torch.empty(2 * nsplit * 128, HD, dtype=torch.float32, device=device)
        self.m = torch.empty(2 * nsplit * 128, dtype=torch.float32, device=device)
        self.l = torch.empty_like(self.m)
        self.scale = HD ** -0.5

    def __call__(self, q, k_cache, v_cache, kc, vc, pos, out):
        _attn_split_kernel[(2, self.nsplit)](q, k_cache, v_cache, pos, self.o, self.m, self.l, self.scale,
                                             NSPLIT=self.nsplit, BLOCK_N=self.block_n, MIN_KEYS=self.min_keys, NS=self.ns, num_warps=self.warps, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)
        _attn_combine_kernel[(2, NROWS)](q, kc, vc, self.o, self.m, self.l, pos, out, self.scale,
                                         NSPLIT=self.nsplit, MIN_KEYS=self.min_keys, num_warps=4, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)
        return out


@triton.jit
def _attn2_split_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, o_ptr, m_ptr, l_ptr, scale,
                        NSPLIT: tl.constexpr, BLOCK_N: tl.constexpr, MIN_KEYS: tl.constexpr, NS: tl.constexpr,
                        PDL: tl.constexpr):
    """One program per (q head, split): 24 rows (padded to 32) of one head against a contiguous key range."""
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    h = tl.program_id(0)
    sp = tl.program_id(1)
    kvh = h // 4
    P = tl.load(pos_ptr)
    total = P + 8
    nblk = tl.cdiv(total, BLOCK_N)
    nsp = tl.minimum(NSPLIT, tl.cdiv(total, MIN_KEYS))
    if sp < nsp:
        per = tl.cdiv(nblk, nsp)
        b0 = sp * per
        b1 = tl.minimum(b0 + per, nblk)
        row = tl.arange(0, 32)
        rv = row < 24
        d = tl.arange(0, 128)
        q = tl.load(q_ptr + (row[:, None] * 8 + h) * 128 + d[None, :], mask=rv[:, None], other=0.0)
        limit = tl.where(row < 8, P + row, P)
        m_i = tl.full([32], -float("inf"), tl.float32)
        l_i = tl.zeros([32], tl.float32)
        acc = tl.zeros([32, 128], tl.float32)
        for b in tl.range(b0, b1, num_stages=NS):
            offs_n = b * BLOCK_N + tl.arange(0, BLOCK_N)
            kmask = offs_n < total
            k = tl.load(k_ptr + (offs_n[:, None] * 2 + kvh) * 128 + d[None, :], mask=kmask[:, None], other=0.0)
            v = tl.load(v_ptr + (offs_n[:, None] * 2 + kvh) * 128 + d[None, :], mask=kmask[:, None], other=0.0)
            s_ = tl.dot(q, tl.trans(k)) * scale
            vis = (offs_n[None, :] <= limit[:, None]) & kmask[None, :]
            s_ = tl.where(vis, s_, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s_, 1))
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(s_ - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
        base = (h * NSPLIT + sp) * 32
        tl.store(o_ptr + (base + row[:, None]) * 128 + d[None, :], acc)
        tl.store(m_ptr + base + row, m_i)
        tl.store(l_ptr + base + row, l_i)
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _attn2_combine_kernel(q_ptr, kc_ptr, vc_ptr, o_ptr, m_ptr, l_ptr, pos_ptr, out_ptr, scale,
                          NSPLIT: tl.constexpr, MIN_KEYS: tl.constexpr, PDL: tl.constexpr):
    """One program per (q head, row): merge the splits, plus the canvas-canvas block for canvas rows."""
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    h = tl.program_id(0)
    row = tl.program_id(1)
    kvh = h // 4
    nsp = tl.minimum(NSPLIT, tl.cdiv(tl.load(pos_ptr) + 8, MIN_KEYS))
    d = tl.arange(0, 128)
    c = tl.arange(0, 16)
    q = tl.load(q_ptr + (row * 8 + h) * 128 + d).to(tl.float32)
    kc = tl.load(kc_ptr + (c[:, None] * 2 + kvh) * 128 + d[None, :]).to(tl.float32)
    sc = tl.sum(kc * q[None, :], 1) * scale                                     # [16]
    sc = tl.where(row >= 8, sc, -float("inf"))
    # all split partials in one vectorized round trip
    sps = tl.arange(0, NSPLIT)
    spm = sps < nsp
    base = (h * NSPLIT + sps) * 32 + row
    m_all = tl.load(m_ptr + base, mask=spm, other=-float("inf"))
    l_all = tl.load(l_ptr + base, mask=spm, other=0.0)
    o_all = tl.load(o_ptr + base[:, None] * 128 + d[None, :], mask=spm[:, None], other=0.0)
    m_tot = tl.maximum(tl.max(m_all, 0), tl.max(sc, 0))
    wsp = tl.where(m_all == -float("inf"), 0.0, tl.exp(m_all - m_tot))
    l_tot = tl.sum(l_all * wsp, 0)
    acc = tl.sum(o_all * wsp[:, None], 0)
    p = tl.exp(sc - m_tot)
    l_tot += tl.sum(p, 0)
    vc = tl.load(vc_ptr + (c[:, None] * 2 + kvh) * 128 + d[None, :]).to(tl.float32)
    acc += tl.sum(p[:, None] * vc, 0)
    tl.store(out_ptr + (row * 8 + h) * 128 + d, (acc / l_tot).to(tl.bfloat16))
    if PDL:
        gdc_launch_dependents()


class JointAttentionV2:
    """Per-q-head variant (more, lighter CTAs). Same interface as JointAttention."""

    def __init__(self, device="cuda", nsplit: int = 32, block_n: int = 64, min_keys: int = 256, ns: int = 2,
                 warps: int = 4):
        self.nsplit, self.block_n, self.min_keys, self.ns, self.warps = nsplit, block_n, min_keys, ns, warps
        self.o = torch.empty(8 * nsplit * 32, HD, dtype=torch.float32, device=device)
        self.m = torch.empty(8 * nsplit * 32, dtype=torch.float32, device=device)
        self.l = torch.empty_like(self.m)
        self.scale = HD ** -0.5

    def __call__(self, q, k_cache, v_cache, kc, vc, pos, out):
        _attn2_split_kernel[(8, self.nsplit)](q, k_cache, v_cache, pos, self.o, self.m, self.l, self.scale,
                                              NSPLIT=self.nsplit, BLOCK_N=self.block_n, MIN_KEYS=self.min_keys,
                                              NS=self.ns, num_warps=self.warps, PDL=_PDL_DEFAULT,
                                              launch_pdl=_PDL_DEFAULT)
        _attn2_combine_kernel[(8, NROWS)](q, kc, vc, self.o, self.m, self.l, pos, out, self.scale,
                                          NSPLIT=self.nsplit, MIN_KEYS=self.min_keys, num_warps=2,
                                          PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)
        return out


_LOG2E = 1.4426950408889634


def joint_attention_ref(q, k_cache, v_cache, kc, vc, P: int):
    """Plain PyTorch reference of the same semantics (for tests)."""
    import torch.nn.functional as F
    out = torch.empty_like(q)
    K = k_cache[:P + 8].transpose(0, 1)[None]
    Vv = v_cache[:P + 8].transpose(0, 1)[None]
    mask = torch.arange(P + 8, device=q.device)[None, :] <= (P + torch.arange(8, device=q.device))[:, None]
    out[:8] = F.scaled_dot_product_attention(q[:8].transpose(0, 1)[None], K, Vv, attn_mask=mask, scale=HD ** -0.5,
                                             enable_gqa=True)[0].transpose(0, 1)
    Kx = torch.cat([k_cache[:P + 1], kc], 0).transpose(0, 1)[None]
    Vx = torch.cat([v_cache[:P + 1], vc], 0).transpose(0, 1)[None]
    out[8:] = F.scaled_dot_product_attention(q[8:].transpose(0, 1)[None], Kx, Vx, scale=HD ** -0.5,
                                             enable_gqa=True)[0].transpose(0, 1)
    return out
