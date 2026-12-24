"""Top-1 MoE with MXFP8 experts for the batch-1 decode pass (24 rows), CUDA-graph safe.

Numerics = the reference MXFP8 path: E4M3 weights and activations, E8M0 scale per 32 along K (2^ceil(log2(amax/448))),
fp32 accumulation, activation re-quantized to MXFP8 before the down projection:
  stage 1: act = silu(x Wg^T) * (x Wu^T) -> MXFP8
  stage 2: out = bf(bf(act Wd^T) * bf(w))
The input arrives pre-quantized (xq, xs) from the fused post-attention norm (kernels/glue.py).

Both stages run as one Gluon launch (moe_gluon._moe12_gl_kernel, tcgen05 block-scaled MMAs, Blackwell only). Stage 1
works on 128-row tiles of gate/up-paired weights, so the activation function and its MXFP8 quantization are the tile's
epilogue; stage 2 splits K in two halves and leaves fp32 partials that the next norm sums (glue._resnorm_moe_kernel).
CTAs in launch order take the routed experts' tiles, so only those experts' weights are read. The K loops are
bandwidth-bound (~10 TB/s from L2 + HBM in the engine).
"""

from __future__ import annotations

import torch

from . import PDL
from .moe_gluon import H_, I_, moe12


def pair_gate_up(gu: torch.Tensor, bw: int = 128) -> torch.Tensor:
    """Row permutation of a [E, 2I, K] gate|up tensor (fp8 values or e8m0 scales) so every bw-row tile holds bw/2 gate
    rows followed by the matching bw/2 up rows: tile t = [gate t*bw/2 .. +bw/2 | up t*bw/2 .. +bw/2]. Exact (layout)."""
    E_, two_i, K_ = gu.shape
    i_ = two_i // 2
    h = bw // 2
    g = gu[:, :i_].reshape(E_, i_ // h, h, K_)
    u = gu[:, i_:].reshape(E_, i_ // h, h, K_)
    return torch.stack([g, u], dim=2).reshape(E_, two_i, K_).contiguous()


def block_scales(sc: torch.Tensor, bw: int = 128, bk: int = 256) -> torch.Tensor:
    """[E, rows, K/32] e8m0 scales -> contiguous blocks [E*rows/bw, (K/32)/(bk/32), bw, bk/32]: the scales one
    (bw-row tile, bk-wide K step) needs are one contiguous bw*bk/32-byte chunk (exact layout change)."""
    E_, rows, ks = sc.shape
    c = bk // 32
    return sc.reshape(E_ * rows // bw, bw, ks // c, c).permute(0, 2, 1, 3).contiguous()


class MoE:
    """Workspace for M <= 32 rows. route int32 [M] in 0..16 (16 = skip); xq / xs = MXFP8 input. The output stays as
    fp32 partials o_part [ks, 32, H]; the next norm finishes it (Glue.resnorm_moe)."""
    bw, bk, ks = 128, 256, 2        # weight tile rows, K step, stage-2 K splits

    def __init__(self, M: int, device="cuda"):
        assert M <= 32
        self.M = M
        self.aq = torch.empty(M, I_, dtype=torch.float8_e4m3fn, device=device)
        self.as_ = torch.empty(M, I_ // 32, dtype=torch.uint8, device=device)
        self.o_part = torch.zeros(self.ks, 32, H_, dtype=torch.float32, device=device)
        # per layer (+1 for layer=None): ready counters [0, 32) and timed-out-wait count [128]
        self.cnt_gl = torch.zeros(65, 160, dtype=torch.int32, device=device)
        self.hist = torch.zeros(64, 1, dtype=torch.int32, device=device)   # per-layer routed-expert mask

    def __call__(self, xq, xs, route, gu_pair, dn_w, dn_sb, layer=None):
        """gu_pair = (tiled gate/up-paired weights, paired scales, their block scales), dn_w = tiled down projection,
        dn_sb its block scales (moe_gluon.tile_weights, pair_gate_up, block_scales)"""
        moe12(xq, xs, route, gu_pair[0], gu_pair[2], self.aq, self.as_, dn_w, dn_sb, self.o_part,
              self.cnt_gl[layer if layer is not None else 64], self.M,
              hist=self.hist[layer] if layer is not None else None, pdl=PDL, bk=self.bk, ks=self.ks)
