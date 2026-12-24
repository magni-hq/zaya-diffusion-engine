"""Eager PyTorch reference of ZAYA1.5-8B-Diffusion single-forward decoding (batch 1).

This is the correctness oracle for the fast engine. It follows docs/reference_algorithm.md (Zyphra's vLLM fork):
CCA with ring-buffer conv state, GQA attention, EDA router with skip class, top-1 SwiGLU experts (MXFP8 or BF16),
canvas rows (16 mask tokens) riding along every pass, block verification (Sun et al. 2024), FP8 draft head with a
rank-256 Markov chain at draft temperature scale 0.6.

Slow by design (thousands of small launches per pass); never used for timing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from .quant import mxfp8_qdq, mxfp8_quantize, mxfp8_dequantize, rowwise_fp8

H, L, NQ, NKV, D = 2048, 40, 8, 2, 128
E, I, R, V = 16, 2048, 256, 262272
ROT, THETA, EPS = 64, 5_000_000.0, 1e-5
MASK_ID, CANVAS, NDRAFT = 4, 16, 7
EOS_IDS = (1, 106)
RING = 16  # >= 9; CCA history ring indexed by absolute position


def bf(x):
    return x.to(torch.bfloat16)


def rmsnorm(x_bf16: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x_bf16.float()
    y = bf(xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))
    return bf(y.float() * w.float())


@dataclass
class LayerW:
    in_norm: torch.Tensor
    qkv: torch.Tensor            # [1536, 2048] bf16: q 1024 | k 256 | v_cur 128 | v_del 128
    dw_w: torch.Tensor           # [1280, 2] (tap0 = t-1, tap1 = t)
    dw_b: torch.Tensor           # [1280]
    g_w: torch.Tensor            # [10, 2, 128in, 128out] fp32
    g_b: torch.Tensor            # [1280]
    temp: torch.Tensor           # [2]
    o_proj: torch.Tensor         # [2048, 1024]
    pa_scale: tuple              # (hs_scale, hs_bias, res_scale, res_bias)
    pa_norm: torch.Tensor
    r_down_w: torch.Tensor
    r_down_b: torch.Tensor
    r_states_scale: torch.Tensor | None
    r_norm: torch.Tensor
    r_fc1_w: torch.Tensor
    r_fc1_b: torch.Tensor
    r_fc2_w: torch.Tensor
    r_fc2_b: torch.Tensor
    r_out_w: torch.Tensor        # [17, 256]
    r_bias: torch.Tensor         # [17] fp32
    gate_up: torch.Tensor        # [16, 4096, 2048] (bf16 or fp8)
    gate_up_s: torch.Tensor | None
    down: torch.Tensor           # [16, 2048, 2048]
    down_s: torch.Tensor | None
    pm_scale: tuple


def load_checkpoint(model_dir: str | Path, device="cuda", expert_mode: str = "mxfp8"):
    from safetensors import safe_open

    model_dir = Path(model_dir)
    wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    files: dict[str, list[str]] = {}
    for k, f in wmap.items():
        files.setdefault(f, []).append(k)
    t: dict[str, torch.Tensor] = {}
    for f, keys in files.items():
        with safe_open(model_dir / f, framework="pt", device=str(device)) as fh:
            for k in keys:
                t[k] = fh.get_tensor(k)
    return t


class ZayaRef:
    def __init__(self, tensors: dict, device="cuda", expert_mode: str = "mxfp8", max_len: int = 40960,
                 draft_temp_scale: float = 0.6):
        self.dev = device
        self.expert_mode = expert_mode
        self.max_len = max_len
        self.draft_temp_scale = draft_temp_scale
        g = lambda k: t.pop(k)  # noqa: E731
        t = tensors
        self.embed = g("model.embed_tokens.weight")
        self.in_scale = g("model.input_hidden_states_scale")
        self.in_bias = g("model.input_hidden_states_bias")
        self.final_norm = g("model.norm.weight")
        self.layers: list[LayerW] = []
        for l in range(L):
            p = f"model.layers.{l}."
            qkv = torch.cat([g(p + "self_attn.qkv_proj.q_proj.weight"), g(p + "self_attn.qkv_proj.k_proj.weight"),
                             g(p + "self_attn.qkv_proj.v_proj_current.weight"),
                             g(p + "self_attn.qkv_proj.v_proj_delayed.weight")], 0)
            gw = g(p + "self_attn.qkv_proj.conv_qk_grouped.weight")  # [1280, 128, 2]
            gw = gw.view(10, 128, 128, 2).permute(0, 3, 2, 1).float().contiguous()  # [h, tap, in, out]
            gu = g(p + "mlp.experts.gate_up_proj")
            dn = g(p + "mlp.experts.down_proj")
            gu_s = dn_s = None
            if expert_mode == "mxfp8":
                gu, gu_s = mxfp8_quantize(gu)
                dn, dn_s = mxfp8_quantize(dn)
            rs = lambda n: tuple(g(p + f"{n}.{x}") for x in  # noqa: E731
                                 ("hidden_states_scale", "hidden_states_bias", "residual_scale", "residual_bias"))
            self.layers.append(LayerW(
                in_norm=g(p + "input_layernorm.weight"), qkv=qkv.contiguous(),
                dw_w=g(p + "self_attn.qkv_proj.conv_qk_depthwise.weight").view(1280, 2),
                dw_b=g(p + "self_attn.qkv_proj.conv_qk_depthwise.bias"),
                g_w=gw, g_b=g(p + "self_attn.qkv_proj.conv_qk_grouped.bias"),
                temp=g(p + "self_attn.qk_norm.temp"), o_proj=g(p + "self_attn.o_proj.weight"),
                pa_scale=rs("post_attention_residual_scale"), pa_norm=g(p + "post_attention_layernorm.weight"),
                r_down_w=g(p + "mlp.gate.down_proj.weight"), r_down_b=g(p + "mlp.gate.down_proj.bias"),
                r_states_scale=t.pop(p + "mlp.gate.router_states_scale", None),
                r_norm=g(p + "mlp.gate.router_mlp.norm.weight"),
                r_fc1_w=g(p + "mlp.gate.router_mlp.fc1.weight"), r_fc1_b=g(p + "mlp.gate.router_mlp.fc1.bias"),
                r_fc2_w=g(p + "mlp.gate.router_mlp.fc2.weight"), r_fc2_b=g(p + "mlp.gate.router_mlp.fc2.bias"),
                r_out_w=g(p + "mlp.gate.router_mlp.out_proj.weight"),
                r_bias=g(p + "mlp.gate.balancing_biases").float(),
                gate_up=gu, gate_up_s=gu_s, down=dn, down_s=dn_s, pm_scale=rs("post_mlp_residual_scale")))
        # Draft heads (FP8 per-row like the reference; affects acceptance only).
        self.dh_q, self.dh_s = rowwise_fp8(g("diffusion_output_layer.weight"))
        w1 = g("diffusion_markov_head.w1")                  # [V, 256]
        self.mk_w1_q, self.mk_w1_s = rowwise_fp8(w1)
        self.mk_w2t_q, self.mk_w2t_s = rowwise_fp8(g("diffusion_markov_head.w2").t().contiguous())  # [V, 256]
        inv = 1.0 / (THETA ** (torch.arange(0, ROT, 2, device=device, dtype=torch.float32) / ROT))
        self.inv_freq = inv
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        """Allocate state once; later calls zero it in place so captured CUDA graphs stay valid."""
        if getattr(self, "k_cache", None) is not None:
            self.reset_inplace()
            return
        self.k_cache = torch.zeros(L, self.max_len, NKV, D, dtype=torch.bfloat16, device=self.dev)
        self.v_cache = torch.zeros_like(self.k_cache)
        self.x_ring = torch.zeros(L, RING, 1280, dtype=torch.bfloat16, device=self.dev)
        self.vd_ring = torch.zeros(L, RING, 128, dtype=torch.bfloat16, device=self.dev)

    def reset_inplace(self):
        """Zero the CCA rings in place (keeps buffer addresses valid for captured CUDA graphs). KV needs no reset:
        every read is bounded by the current position and positions are rewritten before they become visible."""
        self.x_ring.zero_()
        self.vd_ring.zero_()

    def _hist(self, ring, l, positions):
        out = ring[l, [p % RING for p in positions]].clone()
        for i, p in enumerate(positions):
            if p < 0:
                out[i] = 0
        return out

    # ------------------------------------------------------------------ pieces
    def _rope(self, y: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # y [n, heads, 128] fp32; NeoX on dims 0..63
        ang = pos.float()[:, None] * self.inv_freq[None, :]          # [n, 32]
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        a, b = y[..., :32], y[..., 32:64]
        return torch.cat([a * cos - b * sin, b * cos + a * sin, y[..., 64:]], -1)

    def _cca(self, lw: LayerW, p: torch.Tensor, x_hist: torch.Tensor, vd_prev: torch.Tensor, pos: torch.Tensor):
        """p [n,1536] bf16 for consecutive positions; x_hist [2,1280] = x(t0-2), x(t0-1); vd_prev [128] = v_del(t0-1)."""
        n = p.shape[0]
        x = p[:, :1280]
        X = torch.cat([x_hist, x], 0).float()                                  # [n+2, 1280]
        Dd = bf(lw.dw_w[:, 0].float() * X[:-1] + lw.dw_w[:, 1].float() * X[1:] + lw.dw_b.float())  # d(t0-1..)
        Dh = Dd.float().view(n + 1, 10, 128)
        y = torch.einsum("nhi,hio->nho", Dh[:-1], lw.g_w[:, 0]) + torch.einsum("nhi,hio->nho", Dh[1:], lw.g_w[:, 1])
        y = y + lw.g_b.float().view(10, 128)
        q_raw = p[:, :1024].float().view(n, 8, 128)
        k_raw = p[:, 1024:1280].float().view(n, 2, 128)
        y[:, :8] += 0.5 * (q_raw + k_raw.repeat_interleave(4, dim=1))
        y[:, 8:] += 0.5 * (q_raw.view(n, 2, 4, 128).mean(2) + k_raw)
        y = y * (math.sqrt(128.0) / y.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        y[:, 8:] = y[:, 8:] * lw.temp.float().view(1, 2, 1)
        y = self._rope(y, pos)
        q, k = bf(y[:, :8]), bf(y[:, 8:])
        vcur = p[:, 1280:1408]
        vdel = p[:, 1408:1536]
        vdel_shift = torch.cat([vd_prev[None], vdel[:-1]], 0)
        v = torch.stack([vcur, vdel_shift], 1)                                 # [n, 2, 128]
        return q, k, v, x, vdel

    def _router(self, lw: LayerW, m_in: torch.Tensor, rs_prev):
        u = bf(F.linear(m_in, lw.r_down_w, lw.r_down_b))
        if lw.r_states_scale is not None and rs_prev is not None:
            u = bf(u.float() + rs_prev.float() * lw.r_states_scale.float())
        rs = u
        z = rmsnorm(u, lw.r_norm)
        z = bf(F.gelu(F.linear(z, lw.r_fc1_w, lw.r_fc1_b).float()))
        z = bf(F.gelu(F.linear(z, lw.r_fc2_w, lw.r_fc2_b).float()))
        logits = F.linear(z, lw.r_out_w).float()
        probs = torch.softmax(logits, -1)
        k = torch.argmax(probs + lw.r_bias, -1)
        w = probs.gather(-1, k[:, None])[:, 0]
        return k, w, rs

    def _experts(self, lw: LayerW, m_in: torch.Tensor, k: torch.Tensor, w: torch.Tensor):
        out = torch.zeros(m_in.shape[0], H, dtype=torch.float32, device=m_in.device)
        for e in torch.unique(k).tolist():
            if e == E:
                continue
            idx = (k == e).nonzero()[:, 0]
            xe = m_in[idx]
            if self.expert_mode == "mxfp8":
                xq = mxfp8_qdq(xe)
                gu = xq @ mxfp8_dequantize(lw.gate_up[e], lw.gate_up_s[e]).t()
                act = F.silu(gu[:, :I]) * gu[:, I:]
                o = mxfp8_qdq(act) @ mxfp8_dequantize(lw.down[e], lw.down_s[e]).t()
            else:
                gu = xe.float() @ lw.gate_up[e].float().t()
                act = bf(F.silu(gu[:, :I]) * gu[:, I:]).float()
                o = act @ lw.down[e].float().t()
            out[idx] = bf(o).float()
        return bf(out * bf(w)[:, None].float())  # router weight applied in BF16 (spec 2.6)

    @staticmethod
    def _resnorm(x, res, sc, norm_w):
        hs_s, hs_b, r_s, r_b = (t.float() for t in sc)
        res = (x.float() + hs_b) * hs_s + (res + r_b) * r_s
        return rmsnorm(bf(res), norm_w), res

    def _attend_rows(self, l: int, q: torch.Tensor, pos: torch.Tensor, S: int) -> torch.Tensor:
        """causal attention of the scheduled rows over the cache rows 0..S-1"""
        K = self.k_cache[l, :S].transpose(0, 1)[None]                           # [1, 2, S, D]
        Vv = self.v_cache[l, :S].transpose(0, 1)[None]
        mask = torch.arange(S, device=self.dev)[None, :] <= pos[:, None]        # [n, S]
        return F.scaled_dot_product_attention(q.transpose(0, 1)[None], K, Vv, attn_mask=mask, scale=D ** -0.5,
                                              enable_gqa=True)[0].transpose(0, 1)

    # ------------------------------------------------------------------ forward
    @torch.no_grad()
    def forward(self, tokens: list[int], start: int, canvas_anchor: int | None, logits_rows: str = "all",
                trace: list | None = None, stop=None, pad: bool = False):
        """Scheduled rows `tokens` at positions start..start+n-1 (causal, write KV + CCA state). If canvas_anchor is
        given, 16 mask rows at anchor+1..anchor+16 ride along (bidirectional, attend cache 0..anchor, write nothing).
        stop: called before every layer; a true return value ends the pass with None (the request is gone).
        pad (start = 0 with a canvas): few attention shapes (sdpa_len), same results; zeroes the KV rows behind the prompt.
        Returns (logits fp32 [n or 1, V], canvas_hidden bf16 [16, H] or None)."""
        n = len(tokens)
        dev = self.dev
        nc = CANVAS if canvas_anchor is not None else 0
        tok = torch.tensor(tokens + [MASK_ID] * nc, device=dev)
        pos_s = torch.arange(start, start + n, device=dev)
        A = canvas_anchor
        pad = pad and start == 0 and A == n - 1
        if pad:
            np_ = min(sdpa_len(n), self.max_len)
            sx = sdpa_len(n + nc)
            at = torch.arange(sx, device=dev)
            mask_s, mask_c = at[None, :np_] <= at[:np_, None], (at < n + nc)[None, :].expand(nc, sx)
        pos_c = torch.arange(A + 1, A + 1 + nc, device=dev) if nc else pos_s[:0]
        e = self.embed[tok]
        h0 = bf((e + self.in_bias) * self.in_scale)
        res = h0.float()
        x_in = None
        rs = None
        for l, lw in enumerate(self.layers):
            if stop is not None and stop():
                return None
            if l == 0:
                a_in = rmsnorm(bf(res), lw.in_norm)
            else:
                a_in, res = self._resnorm(x_in, res, self.layers[l - 1].pm_scale, lw.in_norm)
            p = F.linear(a_in, lw.qkv)                                          # [n+nc, 1536]
            # scheduled rows
            x_hist = self._hist(self.x_ring, l, [start - 2, start - 1])
            vd_prev = self._hist(self.vd_ring, l, [start - 1])[0]
            q_s, k_s, v_s, x_s, vdel_s = self._cca(lw, p[:n], x_hist, vd_prev, pos_s)
            self.k_cache[l, start:start + n] = k_s
            self.v_cache[l, start:start + n] = v_s
            attn = torch.empty(n + nc, NQ, D, dtype=torch.bfloat16, device=dev)
            if pad:
                self.k_cache[l, n:np_] = 0
                self.v_cache[l, n:np_] = 0
                qs = q_s.new_zeros(1, NQ, np_, D)
                qs[0, :, :n] = q_s.transpose(0, 1)
                attn[:n] = F.scaled_dot_product_attention(
                    qs, self.k_cache[l, :np_].transpose(0, 1)[None], self.v_cache[l, :np_].transpose(0, 1)[None],
                    attn_mask=mask_s, scale=D ** -0.5, enable_gqa=True)[0, :, :n].transpose(0, 1)
            else:
                attn[:n] = self._attend_rows(l, q_s, pos_s, start + n)
            if nc:
                # canvas history: x(A-1), x(A) and v_del(A) — A is a scheduled row of this pass or already in state
                def x_at(pp):
                    if start <= pp < start + n:
                        return x_s[pp - start]
                    return self._hist(self.x_ring, l, [pp])[0]

                def vd_at(pp):
                    if start <= pp < start + n:
                        return vdel_s[pp - start]
                    return self._hist(self.vd_ring, l, [pp])[0]
                xh = torch.stack([x_at(A - 1), x_at(A)])
                q_c, k_c, v_c, _, _ = self._cca(lw, p[n:], xh, vd_at(A), pos_c)
                tail = [k_c.new_zeros(sx - n - nc, NKV, D)] if pad else []
                Kx = torch.cat([self.k_cache[l, :A + 1], k_c, *tail], 0).transpose(0, 1)[None]
                Vx = torch.cat([self.v_cache[l, :A + 1], v_c, *tail], 0).transpose(0, 1)[None]
                attn[n:] = F.scaled_dot_product_attention(q_c.transpose(0, 1)[None], Kx, Vx,
                                                          attn_mask=mask_c if pad else None, scale=D ** -0.5,
                                                          enable_gqa=True)[0].transpose(0, 1)
            # commit CCA state of scheduled rows (after canvas read its history)
            # (only the last RING rows survive; one copy launch per row of a 20k-token prompt held the GPU for 10 s)
            for i in range(max(0, n - RING), n):
                self.x_ring[l, (start + i) % RING] = x_s[i]
                self.vd_ring[l, (start + i) % RING] = vdel_s[i]
            o = F.linear(attn.reshape(n + nc, NQ * D), lw.o_proj)
            m_in, res = self._resnorm(o, res, lw.pa_scale, lw.pa_norm)
            k, w, rs = self._router(lw, m_in, rs)
            x_in = self._experts(lw, m_in, k, w)
            if trace is not None:
                qq = torch.cat([q_s, q_c]) if nc else q_s
                trace.append({"p": p, "q": qq, "attn": attn, "m_in": m_in, "route": k, "moe": x_in})
        hs_s, hs_b, r_s, r_b = (t.float() for t in self.layers[-1].pm_scale)
        res = (x_in.float() + hs_b) * hs_s + (res + r_b) * r_s
        hid = rmsnorm(bf(res), self.final_norm)
        rows = hid[:n] if logits_rows == "all" else hid[n - 1:n]
        logits = F.linear(rows, self.embed).float()
        return logits, (hid[n:] if nc else None)

    # ------------------------------------------------------------------ drafting
    def draft_head(self, hrows: torch.Tensor) -> torch.Tensor:
        xq, xs = rowwise_fp8(hrows)
        return bf((xq.float() @ self.dh_q.float().t()) * xs[:, None] * self.dh_s[None, :])

    def markov(self, prev: int) -> torch.Tensor:
        a = self.mk_w1_q[prev].float() * self.mk_w1_s[prev]
        return bf((self.mk_w2t_q.float() @ a) * self.mk_w2t_s)

    def draft(self, canvas_hidden, a: int, Y: int, temperature: float, gen: torch.Generator):
        rows = [min(a + 1 + i, CANVAS - 1) for i in range(NDRAFT)]
        B = self.draft_head(canvas_hidden[rows])
        drafts, dl = [], []
        prev = Y
        for i in range(NDRAFT):
            l_ = bf(B[i].float() + self.markov(prev).float())
            l_ = bf(l_.float() * (1.0 / self.draft_temp_scale))
            dl.append(l_.float())
            if temperature == 0.0:
                d = int(torch.argmax(l_.float()))
            else:
                d = int(torch.argmax(l_.float() / temperature + _gumbel(V, gen, self.dev)))
            drafts.append(d)
            prev = d
        return drafts, torch.stack(dl)


def sdpa_len(n: int) -> int:
    """length the prefill's attention calls are padded to (ZayaRef.forward pad=True): torch runs them through cuDNN,
    which builds and keeps a graph (~1.5 MB of host memory, ~35 ms) for every shape it sees. With masked padding keys and
    discarded padding queries the results are bitwise those of the unpadded call, as long as a call with <= 128
    queries stays at <= 128: cuDNN computes those with another kernel"""
    step = 64 if n <= 128 else 256 if n <= 4096 else 512
    return -(-n // step) * step


def _gumbel(n, gen, dev):
    u = torch.rand(n, generator=gen, device=dev, dtype=torch.float64).clamp_(1e-300, 1.0)
    return (-torch.log(-torch.log(u))).float()


def target_probs(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    p = torch.softmax(logits.double() / temperature, -1)
    if top_p < 1.0:
        sp, si = p.sort(-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        sp = sp * keep
        p = torch.zeros_like(p).scatter_(-1, si, sp)
        p = p / p.sum(-1, keepdim=True)
    return p


def block_verify(P: torch.Tensor, Q: torch.Tensor, drafts: list[int], gen: torch.Generator):
    """Block verification (Sun et al. 2024) exactly as the reference sampler.
    P [8, V] target probs (rows 0..7), Q [7, V] draft probs, drafts X_1..X_7. Returns (tau, Y)."""
    g = len(drafts)
    w = [1.0]
    for i in range(1, g + 1):
        x = drafts[i - 1]
        w.append(min(1.0, w[-1] * float(P[i - 1, x]) / max(float(Q[i - 1, x]), 1e-300)))
    eta = torch.rand(g, generator=gen, dtype=torch.float64, device=P.device).tolist()
    tau = 0
    for i in range(1, g + 1):
        if i < g:
            S = float(torch.clamp(w[i] * P[i] - Q[i], min=0).sum())
            den = S + 1.0 - w[i]
            h = S / den if den > 0 else 1.0
        else:
            h = w[g]
        if eta[i - 1] <= h:
            tau = i
    if tau == g:
        dist = P[g]
    else:
        dist = torch.clamp(w[tau] * P[tau] - Q[tau], min=0)
        if float(dist.sum()) <= 0:
            dist = P[tau]
    Y = int(torch.multinomial(dist / dist.sum(), 1, generator=gen))
    return tau, Y


@dataclass
class GenResult:
    tokens: list[int] = field(default_factory=list)
    taus: list[int] = field(default_factory=list)


@torch.no_grad()
def generate_sf(m: ZayaRef, prompt: list[int], max_new: int, temperature: float = 1.0, top_p: float = 1.0,
                seed: int = 0, stop_on_eos: bool = True) -> GenResult:
    """Single-forward self-speculative decoding with block verification (greedy if temperature == 0)."""
    gen = torch.Generator(device=m.dev)
    gen.manual_seed(seed)
    m.reset()
    Lp = len(prompt)
    logits, canvas = m.forward(prompt, 0, Lp - 1, logits_rows="last")
    if temperature == 0.0:
        Y = int(torch.argmax(logits[0]))
    else:
        Y = int(torch.multinomial(target_probs(logits[0], temperature, top_p).float(), 1, generator=gen))
    out = GenResult(tokens=[Y])
    P = Lp
    drafts, dlog = m.draft(canvas, 0, Y, temperature, gen)
    while len(out.tokens) < max_new and not (stop_on_eos and out.tokens[-1] in EOS_IDS):
        logits, canvas = m.forward([Y] + drafts, P, P)
        if temperature == 0.0:
            tgt = logits.argmax(-1).tolist()
            tau = 0
            while tau < NDRAFT and drafts[tau] == tgt[tau]:
                tau += 1
            Y = tgt[tau]
        else:
            Pt = target_probs(logits, temperature, top_p)
            Qd = torch.softmax(dlog.double() / temperature, -1)
            tau, Y = block_verify(Pt, Qd, drafts, gen)
        new = drafts[:tau] + [Y]
        for t_ in new:
            out.tokens.append(t_)
            if stop_on_eos and t_ in EOS_IDS:
                break
        out.taus.append(tau)
        P = P + tau + 1
        drafts, dlog = m.draft(canvas, tau, Y, temperature, gen)
    out.tokens = out.tokens[:max_new]
    return out


@torch.no_grad()
def generate_ar(m: ZayaRef, prompt: list[int], max_new: int, temperature: float = 0.0, seed: int = 0,
                stop_on_eos: bool = True) -> list[int]:
    gen = torch.Generator(device=m.dev)
    gen.manual_seed(seed)
    m.reset()
    logits, _ = m.forward(prompt, 0, None, logits_rows="last")
    toks = []
    P = len(prompt)
    while True:
        if temperature == 0.0:
            y = int(torch.argmax(logits[-1]))
        else:
            y = int(torch.multinomial(target_probs(logits[-1], temperature, 1.0).float(), 1, generator=gen))
        toks.append(y)
        if len(toks) >= max_new or (stop_on_eos and y in EOS_IDS):
            return toks
        logits, _ = m.forward([y], P, None)
        P += 1
