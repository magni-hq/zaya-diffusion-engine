"""L2 prefetch of the next MoE's expert weights for the batched decode pass (engine/batched.py, ZAYA_BMOE_LPF).

HBM is saturated while the one-launch MoE runs and nearly idle between the attention's K/V reads and the MoE (o_proj,
fold, router, align). A side-stream kernel forked after o_proj brings the first weights of the MoE's item queue into L2
in that window. Prefetches are hints: no value changes (bitwise). Measured: placed earlier (post-MoE norm .. CCA)
the lines do not survive the attention's traffic; lines brought in by prefetch instructions live in at most ~32 MB of
L2; prefetches issued by the MoE itself queue in front of its own TMA loads (+0.1..+0.5 ms per pass).
"""

from __future__ import annotations

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

_U = 16384      # bytes per bulk prefetch instruction


@gluon.jit
def _lpf_kernel(w1_ptr, s1_ptr, sink_ptr, NU: ttgl.constexpr, G: ttgl.constexpr, U: ttgl.constexpr,
                SMK: ttgl.constexpr):
    """NU bulk L2 prefetches of U bytes over G programs, in the one-launch MoE's claim order: per expert its 8 MiB of
    W1 (tile_w64 copy), then its 256 KiB of stage-1 scales (shuffle_scales copy). Route-independent: from 8 requests up
    a layer touches 14-15.5 of the 16 experts. SMK KiB of shared memory are held so the programs spread over the SMs
    (without it the dispatcher packs them onto 8-28 of 148)."""
    T: ttgl.constexpr = 32 * ttgl.num_warps()
    E: ttgl.constexpr = (8388608 + 262144) // U
    L: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [ttgl.num_warps()], [0])
    i = ttgl.arange(0, T, layout=L)
    ML: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    sm = ttgl.allocate_shared_memory(ttgl.int32, [SMK * 256], ML)
    sm.slice(0, T, dim=0).store(i)
    d = i * 0
    for j in ttgl.static_range((NU + G * T - 1) // (G * T)):
        u = (j * G + ttgl.program_id(0)) * T + i
        e = (u // E).to(ttgl.int64)
        q = u % E
        p = ttgl.where(q < 8388608 // U, w1_ptr + e * 8388608 + q.to(ttgl.int64) * U,
                       s1_ptr + e * 262144 + (q - 8388608 // U).to(ttgl.int64) * U)
        d += ttgl.inline_asm_elementwise(
            "{ .reg .pred q; setp.ne.s32 q, $2, 0; @q cp.async.bulk.prefetch.L2.global [$1], $3; mov.u32 $0, 0; }",
            "=r,l,r,r", [p, (u < NU).to(ttgl.int32), ttgl.full([T], U, ttgl.int32, layout=L)], dtype=ttgl.int32,
            is_pure=False, pack=1)
    d += sm.slice(0, T, dim=0).load(L)
    ttgl.store(sink_ptr + i, d, mask=d < 0)       # (never: keeps the shared memory and the prefetches alive)


def lpf(w1, s1, sink, mb: int, ctas: int, smk: int = 64):
    """the first mb MiB of a layer's stage-1 weights into L2 (w1: tile_w64 copy, s1: shuffled scales, 16 experts)"""
    assert w1.numel() == 16 * 8388608 and s1.numel() == 16 * 262144 and 0 < mb <= 128
    _lpf_kernel[(ctas,)](w1.view(torch.int8), s1.view(torch.int8), sink, NU=(mb << 20) // _U, G=ctas, U=_U, SMK=smk,
                         num_warps=4)
