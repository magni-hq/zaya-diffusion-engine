"""Per-pass head helpers: one-kernel per-row FP8 quantization of the draft-head input (replaces ~10 small torch ops:
float, abs, amax, div, clamp, div, cast, zero-pad, scale fill/copy). Bit-identical to engine.quant.rowwise_fp8:
s = max(amax / 448, 1e-12) (IEEE division), q = RNE-saturating cast of x / s (IEEE division)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rowwise_fp8_kernel(x_ptr, q_ptr, s_ptr, K: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, K)
    x = tl.load(x_ptr + r * K + k).to(tl.float32)
    s = tl.maximum(tl.math.div_rn(tl.max(tl.abs(x), 0), 448.0), 1e-12)
    tl.store(q_ptr + r * K + k, tl.math.div_rn(x, s).to(tl.float8e4nv))
    tl.store(s_ptr + r, s)


def rowwise_fp8_into(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor):
    """x [N, K] bf16 contiguous -> q [N, K] fp8 e4m3fn, s [N, 1] fp32 (K a power of two)."""
    n, k = x.shape
    _rowwise_fp8_kernel[(n,)](x, q, s, K=k, num_warps=4)
    return q, s


@triton.jit
def _fp8_head_kernel(w_desc, x_desc, sw_ptr, sx_ptr, out_ptr, V, NT, K: tl.constexpr, BN: tl.constexpr,
                     BK: tl.constexpr, NR: tl.constexpr, NS: tl.constexpr):
    """out[r, n] = bf16((sum_k x[r, k] w[n, k]) * sw[n] * sx[r]) for a [V, K] FP8 weight with per-row scales and
    NR (=16) FP8 activation rows: swap-AB tiles acc[BN vocab rows, NR] on tensor cores, TMA weight stream. The weight is
    pre-tiled: tile (t, k) is one contiguous BN x BK block."""
    pid = tl.program_id(0)
    r = tl.arange(0, NR)
    sx = tl.load(sx_ptr + r)
    for t in range(pid, NT, NT):      # one tile per program
        acc = tl.zeros([BN, NR], tl.float32)
        for k in tl.range(0, K, BK, num_stages=NS):
            w = w_desc.load([(t * (K // BK) + k // BK) * BN, 0])
            x = x_desc.load([0, k])
            acc = tl.dot(w, tl.trans(x), acc)
        n = t * BN + tl.arange(0, BN)
        nm = n < V
        sw = tl.load(sw_ptr + n, mask=nm, other=0.0)
        y = (acc * sw[:, None] * sx[None, :]).to(tl.bfloat16)
        tl.store(out_ptr + r[None, :] * V + n[:, None], y, mask=nm[:, None])


_PRETILED: dict = {}


class FP8Head:
    """Draft head GEMM: x [16, K] fp8 (+ sx [16] fp32) times w [V, K] fp8 (+ sw [V] fp32) -> out [16, V] bf16. The
    weight is re-laid out once as contiguous BN x BK blocks (90.2 -> 83.2 us; same MMAs and K order: bit-identical
    output)."""
    bn, bk = 128, 128        # vocab tile, K step

    def __init__(self, w: torch.Tensor, sw: torch.Tensor):
        from triton.tools.tensor_descriptor import TensorDescriptor
        bn, bk = self.bn, self.bk
        self.V, self.K = w.shape
        self.sw = sw.reshape(-1).float().contiguous()
        self.nt = triton.cdiv(self.V, bn)
        key = w.data_ptr()
        if key not in _PRETILED:      # one copy per weight (several decoders share it)
            nk = self.K // bk
            wp = torch.zeros(self.nt * bn, self.K, dtype=w.dtype, device=w.device)
            wp[:self.V] = w
            _PRETILED[key] = wp.view(self.nt, bn, nk, bk).permute(0, 2, 1, 3).contiguous().view(self.nt * nk * bn, bk)
        self.w = _PRETILED[key]
        self.w_desc = TensorDescriptor.from_tensor(self.w, [bn, bk])
        self._xd: dict = {}

    def __call__(self, xq: torch.Tensor, sx: torch.Tensor, out: torch.Tensor):
        from triton.tools.tensor_descriptor import TensorDescriptor
        key = xq.data_ptr()
        if key not in self._xd:
            self._xd[key] = TensorDescriptor.from_tensor(xq, [xq.shape[0], self.bk])
        _fp8_head_kernel[(self.nt,)](self.w_desc, self._xd[key], self.sw, sx, out, self.V, self.nt, K=self.K,
                                     BN=self.bn, BK=self.bk, NR=xq.shape[0], NS=3, num_warps=4)
        return out
