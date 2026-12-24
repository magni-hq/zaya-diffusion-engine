"""Skinny BF16 GEMM for the decode pass (M <= 32 rows): out[M, N] = bf(x[M, K] @ W[N, K]^T), fp32 accumulate.

Grid over N tiles. With PDL the kernel triggers its dependents immediately and loads its first weight chunks before
waiting on the previous kernel (weights never depend on it), so weight streaming overlaps the previous kernel's tail.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_gemm_kernel(x_ptr, w_ptr, out_ptr, M, N, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                        NS: tl.constexpr = 3):
    nt = tl.program_id(0)
    offs_n = nt * BN + tl.arange(0, BN)
    offs_m = tl.arange(0, 32)
    nm = offs_n < N
    # weight-only prologue: first chunk is independent of the previous kernel
    k0 = tl.arange(0, BK)
    w = tl.load(w_ptr + offs_n[:, None] * K + k0[None, :], mask=nm[:, None], other=0.0)
    acc = tl.zeros([32, BN], tl.float32)
    x = tl.load(x_ptr + offs_m[:, None] * K + k0[None, :], mask=offs_m[:, None] < M, other=0.0)
    acc += tl.dot(x, tl.trans(w))
    for kb in tl.range(BK, K, BK, num_stages=NS):
        kk = kb + tl.arange(0, BK)
        w = tl.load(w_ptr + offs_n[:, None] * K + kk[None, :], mask=nm[:, None], other=0.0)
        x = tl.load(x_ptr + offs_m[:, None] * K + kk[None, :], mask=offs_m[:, None] < M, other=0.0)
        acc += tl.dot(x, tl.trans(w))
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.bfloat16),
             mask=(offs_m[:, None] < M) & nm[None, :])


def skinny_gemm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, bn: int = 16, bk: int = 256, ns: int = 3,
                warps: int = 4):
    M, K = x.shape
    N = w.shape[0]
    _skinny_gemm_kernel[(triton.cdiv(N, bn),)](x, w, out, M, N, K=K, BN=bn, BK=bk, NS=ns, num_warps=warps,
                                               launch_pdl=False)
    return out
