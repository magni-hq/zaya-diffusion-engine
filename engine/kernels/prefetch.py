"""L2 prefetch of the next MoE's first weights for the single engine (engine/fast.py, ZAYA_MOE_LPF), on a side stream
(forked inside the decode CUDA graph) while the main stream computes. Bulk prefetches need no shared memory, so the
kernel does not starve the main stream's CTAs. (The batched engine's: kernels/blowb.py.)
"""

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

from .moe_gluon import _pick_active, _popc16


@gluon.jit
def _bulk_pf_gl(p, en, n):
    return ttgl.inline_asm_elementwise(
        "{ .reg .pred q; setp.ne.s32 q, $2, 0; @q cp.async.bulk.prefetch.L2.global [$1], $3; mov.u32 $0, 0; }",
        "=r,l,r,r", [p, en, n], dtype=ttgl.int32, is_pure=False, pack=1)


@gluon.jit
def _lpf1_kernel(w1_ptr, s1_ptr, hist_ptr, sink_ptr, NU: ttgl.constexpr, G: ttgl.constexpr, U: ttgl.constexpr,
                 SMK: ttgl.constexpr):
    """Single engine (engine/fast.py, ZAYA_MOE_LPF): NU bulk L2 prefetches of 16 KiB over G programs, of the stage-1
    weights of the n experts this layer routed to in the previous pass (hist: their mask), in the order the one-launch
    MoE reads them: the blocked scales (256 KiB per expert), then K step after K step (32 KiB) over the 32 tiles
    (256 KiB each, moe_gluon.tile_weights) of all n experts. Expert by expert instead makes the MoE slower. More
    than 1 MiB per program, or more than ~40 programs, leaves prefetches queued in the SMs' TMA units in front of the
    MoE's own loads (slower than no prefetch)."""
    T: ttgl.constexpr = 32 * ttgl.num_warps()
    L: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [ttgl.num_warps()], [0])
    i = ttgl.arange(0, T, layout=L)
    ML: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    sm = ttgl.allocate_shared_memory(ttgl.int32, [SMK * 256], ML)
    sm.slice(0, T, dim=0).store(i)
    mask = ttgl.load(hist_ptr) & 0xFFFF
    n = ttgl.maximum(_popc16(mask), 1)
    u = i * G + ttgl.program_id(0)
    is_w = u >= n * 16
    v = ttgl.maximum(u - n * 16, 0)
    s = v // (n * 64)                # K step
    r = v % (n * 64)                 # half K step of tile r // 2 (over all n experts)
    a = ttgl.where(is_w, ttgl.where(s < 8, r // 64, 99), u // 16)
    off = ttgl.where(is_w, (r % 64 // 2) * 16 + s * 2 + r % 2, u % 16)
    e = _pick_active(mask, a)
    e8 = ttgl.maximum(e, 0).to(ttgl.int64)
    p = ttgl.where(is_w, w1_ptr + e8 * 8388608 + off.to(ttgl.int64) * U,
                   s1_ptr + e8 * 262144 + off.to(ttgl.int64) * U)
    d = _bulk_pf_gl(p, ((u < NU) & (e >= 0)).to(ttgl.int32), ttgl.full([T], U, ttgl.int32, layout=L))
    d += sm.slice(0, T, dim=0).load(L)
    ttgl.store(sink_ptr + i, d, mask=d < 0)       # (never: keeps the shared memory and the prefetches alive)


def lpf1(w1, s1, hist, sink, mb: int, ctas: int, smk: int = 64):
    """mb MiB of the stage-1 weights of hist's experts into L2 (w1: tile_weights copy, s1: blocked scales)"""
    assert w1.numel() == 16 * 8388608 and s1.numel() == 16 * 262144 and 0 < mb << 20 <= ctas * 128 * 16384
    _lpf1_kernel[(ctas,)](w1.view(torch.int8), s1.view(torch.int8), hist, sink, NU=(mb << 20) // 16384, G=ctas,
                          U=16384, SMK=smk, num_warps=4)
