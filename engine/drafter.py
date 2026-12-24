"""Trained drafter (optional): the recipe's drafting with trained constants, no extra kernel per pass.

Block verification returns samples of the target model for any draft distribution, so everything here changes how many
drafts are accepted, never what is generated. Applied to rows that only draft:
  canvas rows   an offset per canvas row and layer on the mask embedding, the qkv projection, the attention output and
                the MoE output, and a scale per layer on the MoE output; in the upper layers also their own qkv weights
                (trained as a low-rank change, merged: one more GEMM per such layer)
  draft tables  the draft head (trained as a low-rank change, merged) and both Markov tables, same shapes and formats
Verify rows read none of it. The CCA is linear in the projection before its normalisation, so the projection offset
becomes one constant per canvas row and head (gy, gv); the attention offset enters the folded router projection as gc.
"""

from __future__ import annotations

import os
import weakref

import torch

from . import ref as R
from .quant import rowwise_fp8


class Drafter:
    def __init__(self, m: R.ZayaRef, path: str):
        t = {k: v.to(m.dev) for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
        L, f32 = len(m.layers), torch.float32
        # canvas rows per request, and the recipe's canvas row the first of them stands for (row r drafts position P + 1 + r)
        C, self.off = t["re"].shape[0], int(t["off"]) if "off" in t else 0
        self.nc = C
        self.nv = int(t["nv"]) if "nv" in t else 8          # verify rows per request this drafter is meant for (--batched)
        assert C <= R.CANVAS and C % 2 == 0 and t["re"].shape[1] == R.H, "drafter file: canvas shape"
        self.ge = t["re"].to(f32).contiguous()                              # [C, H]
        has = lambda k: k in t and bool(t[k].any())                         # noqa: E731
        # groups a file does not have (or has as zeros) are None: the plain kernels run there
        self.go = t["go"].to(f32).contiguous() if has("go") else None       # [L, C, H]
        self.gm = t["gm"].to(f32).contiguous() if has("gm") or has("sm") else None
        self.sm = t["sm"].to(f32).contiguous() if has("sm") else None       # [L, H]
        self.gy = self.gv = self.gc = None
        if has("gp"):
            self.gy = torch.zeros(L, C, 10, 128, dtype=f32, device=m.dev)
            self.gv = torch.zeros(L, C, 2, 128, dtype=f32, device=m.dev)
        if has("go"):
            self.gc = torch.zeros(L, C, 256, dtype=f32, device=m.dev)
        for l, lw in enumerate(m.layers):
            if has("go"):
                dp = lw.r_down_w.double() * lw.pa_norm.double()
                self.gc[l] = ((t["go"][l].double() * lw.pa_scale[0].double()) @ dp.t()).float()
            if not has("gp"):
                continue
            p = t["gp"][l].double()
            x = torch.cat([p.new_zeros(2, 1280), p[:, :1280]])              # rows c - 2, c - 1, c (none before row 0)
            d = (lw.dw_w[:, 0].double() * x[:-1] + lw.dw_w[:, 1].double() * x[1:]).view(C + 1, 10, 128)
            gw = lw.g_w.double()
            y = torch.einsum("nhi,hio->nho", d[:-1], gw[:, 0]) + torch.einsum("nhi,hio->nho", d[1:], gw[:, 1])
            q, k = p[:, :1024].view(C, 8, 128), p[:, 1024:1280].view(C, 2, 128)
            y[:, :8] += 0.5 * (q + k.repeat_interleave(4, 1))
            y[:, 8:] += 0.5 * (q.view(C, 2, 4, 128).mean(2) + k)
            self.gy[l] = y.float()
            self.gv[l, :, 0] = p[:, 1280:1408].float()
            self.gv[l, 1:, 1] = p[:-1, 1408:1536].float()
        # canvas rows that see the drafts verified in the same pass: score offset per layer and query head (unscaled scores)
        self.vb = (t["vb"].to(f32) * 128 ** 0.5).contiguous() if "vb" in t else None
        # canvas rows that enter the pass at layer l0 with a constant state per row: normed input, residual, norm factor,
        # router state
        self.l0 = int(t["l0"]) if "l0" in t else 0
        self.cin = None
        if self.l0:
            res = t["cres"].to(f32).contiguous()
            inv = torch.rsqrt(res.to(torch.bfloat16).float().pow(2).mean(-1) + R.EPS)
            self.cin = (R.rmsnorm(res.to(torch.bfloat16), m.layers[self.l0].in_norm).contiguous(), res, inv.contiguous(),
                        t["crs"].to(torch.bfloat16).contiguous())
        # own qkv weights of the canvas rows: {layer: [1536, H] bf16}; with_fold() appends the router-fold rows
        self.qkv = {}
        if has("qa") and has("qb"):
            for i, l in enumerate(t["layers"].tolist()):
                w = m.layers[l].qkv
                self.qkv[l] = (w.float() + t["qb"][i].float() @ t["qa"][i].float()).to(torch.bfloat16)
        # drafting tables in the engine's formats (per-row FP8)
        dq = lambda q, s: q.float() * s.view(-1, 1).float()                 # noqa: E731
        dh = dq(m.dh_q, m.dh_s)
        for i in range(0, dh.shape[0], 32768):
            dh[i:i + 32768] += t["B"][i:i + 32768].float() @ t["A"].float()
        self.dh_q, self.dh_s = rowwise_fp8(dh)
        del dh
        self.w1_q, self.w1_s = rowwise_fp8(dq(m.mk_w1_q, m.mk_w1_s) + t["d1"].float())
        self.w2t_q, self.w2t_s = rowwise_fp8(dq(m.mk_w2t_q, m.mk_w2t_s) + t["d2"].float())

    def moe_args(self, l: int, **kw) -> dict:
        """arguments of the post-MoE norm kernels of layer l"""
        if self.gm is None:
            return {}
        return dict(gm_ptr=self.gm[l], CG=True, **(dict(sm_ptr=self.sm[l], SM=True) if self.sm is not None else {}), **kw)

    def with_fold(self, fold: list[dict]) -> dict[int, torch.Tensor]:
        """the canvas rows' qkv weights with the fold rows behind them, the layout of fold[l]["qkv"]"""
        return {l: torch.cat([w, fold[l]["qkv"][w.shape[0]:]]).contiguous() for l, w in self.qkv.items()}


_loaded = weakref.WeakValueDictionary()


def load(m: R.ZayaRef, path: str) -> Drafter:
    """the drafter of a file, one copy for all decoders of a model that use it (the single-request server has a decoder
    per temperature); freed with the last of them"""
    key = (id(m), os.path.abspath(path), os.stat(path).st_mtime_ns)
    d = _loaded.get(key)
    if d is None:
        d = _loaded[key] = Drafter(m, path)
        torch.cuda.empty_cache()        # the file's tensors and the fp32 tables it was built from
    return d


class Recipe:
    """The model's own draft head and Markov tables (the published recipe)."""

    def __init__(self, m: R.ZayaRef):
        self.dh_q, self.dh_s = m.dh_q, m.dh_s
        self.w1_q, self.w1_s, self.w2t_q, self.w2t_s = m.mk_w1_q, m.mk_w1_s, m.mk_w2t_q, m.mk_w2t_s
