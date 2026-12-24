"""Quantizers matching the reference (vLLM zaya image) bit-for-bit where it matters.

MXFP8 (experts): per 32-element block along the last dim, E8M0 scale 2^ceil(log2(amax/448)), RNE cast to E4M3.
Mirrors vllm/model_executor/layers/quantization/utils/mxfp8_utils.py::_mxfp8_e4m3_quantize_torch.

Per-row FP8 (draft heads): FP32 scale amax/448 per row (weights) / per token (activations). Draft precision only
changes acceptance, never the output distribution.
"""

from __future__ import annotations

import torch

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0


def mxfp8_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (q fp8 same shape, scale_biased uint8 [..., K//32])."""
    shp = x.shape
    xb = x.float().view(*shp[:-1], shp[-1] // 32, 32)
    amax = xb.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / FP8_MAX)) + 127.0).clamp(0, 254)
    q = (xb / torch.exp2(sb - 127.0).unsqueeze(-1)).view(shp).to(FP8)
    return q, sb.to(torch.uint8)


def mxfp8_dequantize(q: torch.Tensor, sb: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    shp = q.shape
    s = torch.exp2(sb.float() - 127.0).unsqueeze(-1)
    return (q.float().view(*shp[:-1], shp[-1] // 32, 32) * s).view(shp).to(dtype)


def mxfp8_qdq(x: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize (exact emulation of MXFP8 activations), fp32 out."""
    return mxfp8_dequantize(*mxfp8_quantize(x))


def rowwise_fp8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row FP8 with fp32 scale amax/448. Returns (q [N,K] fp8, scale [N] fp32)."""
    wf = w.float()
    s = (wf.abs().amax(-1) / FP8_MAX).clamp(min=1e-12)
    return (wf / s.unsqueeze(-1)).to(FP8), s
