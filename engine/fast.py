"""Device-resident single-forward decode for one request (batch 1).

One CUDA graph = one whole decode pass: 24-row forward (8 verify + 16 canvas) through 40 layers, lm_head on the 8
verify rows, block verification against the cached draft logits, FP8 draft head + 7-step Markov chain for the next
drafts, and the commit of tau+1 tokens into a device output buffer. All state (position, tokens, drafts, draft logits,
KV cache, CCA rings, RNG) lives on the GPU; the host only enqueues replays and drains a small pinned ring of per-pass
outputs (count + 8 tokens) with async copies, never blocking the GPU.

Weights and the KV/ring buffers are shared with engine.ref.ZayaRef (same layouts), whose forward is the reference prefill.
"""

from __future__ import annotations

import os
import time

import torch
import torch.nn.functional as F

from . import ref as R
from .drafter import Recipe, load as load_drafter
from .kernels.attn_cluster import JointAttentionCL
from .kernels.cca import cca_decode
from .kernels.draft import SupersetMarkovChain
from .kernels.glue import Glue
from .kernels.head import FP8Head, rowwise_fp8_into
from .kernels.moe import MoE, block_scales, pair_gate_up
from .kernels.moe_gluon import tile_weights
from .kernels.prefetch import lpf1
from .kernels.verify import Verifier
from .prefill import single_prefill

NV, NC, NR = 8, 16, 24
R_EOS = set(R.EOS_IDS)


def bf(x):
    return x.to(torch.bfloat16)


MAX_OUT = 8192      # most new tokens per request (output buffer)


class FastDecoder:
    ref_prefill = False     # True: prefill with the eager reference forward (checks only; 0.2-1.9 s per prompt)

    def __init__(self, m: R.ZayaRef, temperature: float = 1.0, max_out: int = MAX_OUT, drafter: str | None = None):
        self.m = m
        # drafter: file of a trained drafter (engine/drafter.py; the server's --drafter sets ZAYA_DRAFTER); none = the recipe's
        drafter = drafter or os.environ.get("ZAYA_DRAFTER")
        self.dr = load_drafter(m, drafter) if drafter else Recipe(m)
        self.cg = self.dr if drafter else None
        if drafter and (self.dr.l0 or self.dr.vb is not None):
            raise ValueError("this drafter's canvas rows enter above layer 0 or see the drafts: it needs --batched")
        # canvas rows per pass and the recipe's canvas row the first of them stands for (a trained drafter may have fewer)
        self.nc, self.off = (self.dr.nc, self.dr.off) if drafter else (NC, 0)
        NR = self.nr = NV + self.nc
        dev = self.dev = m.dev
        self.T = float(temperature)
        self.greedy = self.T == 0.0
        self.max_out = max_out
        # per-layer packed weights for kernels
        self.gw = [bf(lw.g_w).contiguous() for lw in m.layers]
        self.inv_freq = m.inv_freq.float().contiguous()
        # device state
        i32 = dict(dtype=torch.int32, device=dev)
        i64 = dict(dtype=torch.int64, device=dev)
        self.pos = torch.zeros(1, **i32)                    # P: position of t_P (first verify row)
        self.tok_in = torch.full((NR,), R.MASK_ID, **i64)    # [t_P, d1..d7, 16 x mask]
        self.dlog = torch.zeros(R.NDRAFT, R.V, dtype=torch.float32, device=dev)   # cached draft logits (/0.6)
        self.n_out = torch.zeros(1, **i64)
        # headroom for the passes still in flight after EOS / max_new (<= 8 tokens each; generate() keeps <= 16)
        self.out = torch.zeros(max_out + 160, **i64)
        self.pass_rec = torch.zeros(10, **i64)              # last pass: [n_out_after, tau, its tau + 1 tokens ...]
        # the verifier also writes each pass record into this pinned host ring (slot = pass counter % 64, word 15 =
        # counter + 1, written last), so generate() streams passes as they finish without a D2H copy + event per
        # replay (-0.004 ms/pass with the GIL-releasing 20 us sleep-poll of generate())
        self.hring = torch.zeros(64, 16, dtype=torch.int64, pin_memory=True)
        self.pass_ctr = torch.zeros(1, **i64)
        self.ctr_base = 0                                   # host copy of pass_ctr at start()
        self.tau_hist = torch.zeros(R.NDRAFT + 1, **i64)
        # activations
        self.q = torch.empty(NR, 8, 128, dtype=torch.bfloat16, device=dev)
        self.kc = torch.empty(self.nc, 2, 128, dtype=torch.bfloat16, device=dev)
        self.vc = torch.empty_like(self.kc)
        self.attn = torch.empty(NR, 8, 128, dtype=torch.bfloat16, device=dev)
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        # residual ping-pong: the post-attention norm of layer l reads resbuf[l % 2] and writes the new residual to
        # resbuf[(l + 1) % 2]; the post-MoE norm updates that one in place
        self.res = torch.empty(NR, R.H, dtype=torch.float32, device=dev)
        self.resbuf = [self.res, torch.empty_like(self.res)]
        self.a_in = torch.empty(NR, R.H, **bf16)
        self.m_in = torch.empty(NR, R.H, **bf16)
        self.hid = torch.empty(NR, R.H, **bf16)
        self.xq = torch.empty(NR, R.H, dtype=torch.float8_e4m3fn, device=dev)
        self.xs = torch.empty(NR, R.H // 32, dtype=torch.uint8, device=dev)
        self.route = torch.empty(NR, dtype=torch.int32, device=dev)
        self.rw = torch.empty(NR, dtype=torch.float32, device=dev)
        self.glue = Glue(NR, dev)
        self.glue.cg = self.cg
        self.mk = (self.dr.w1_q, self.dr.w1_s, self.dr.w2t_q, self.dr.w2t_s)
        self.chain = SupersetMarkovChain(R.V, *self.mk, dev, rmax=self.off + self.nc - 1)
        self.dlog_ev = torch.cuda.Event()
        self.mk_side = torch.cuda.Stream(device=dev, priority=0)
        self.g_ev = torch.cuda.Event()
        self.rng_seed = torch.zeros(1, **i64)
        self.verifier = Verifier(R.V, dev)
        self.tau_buf = torch.zeros(1, **i64)
        self.y_buf = torch.zeros(1, **i64)
        # one-launch cluster split-K attention: the 16 split CTAs of a head merge their partials through DSMEM
        # (kernels/attn_cluster.py), with the o_proj (+ router fold) fused: fp32 partials per head [8, 24, 2560],
        # summed in order and rounded to bf16 by the post-attention norm
        self.attn_k = JointAttentionCL(self.nc)
        self.o_part = torch.empty(self.attn_k.ngroups, NR, 2560, dtype=torch.float32, device=dev)
        # router fold (vLLM router_fold.py): router down_proj computed by extra rows of the qkv and o_proj GEMMs
        self.fold = [self._make_fold(lw) for lw in m.layers]
        self.cqkv = self.cg.with_fold(self.fold) if self.cg else {}
        self.p_full = torch.empty(NR, 2048, dtype=torch.bfloat16, device=dev)
        self.moe = MoE(NR, dev)
        # the MoE's weight copies: gate/up-paired stage-1 weights (exact row permutation; the act-free stage 1), both
        # stages with every 128x256 tile contiguous, and their block scales
        self.gu_pair, self.dn_w, self.dn_sb = [], [], []
        for lw in m.layers:
            ps = pair_gate_up(lw.gate_up_s, self.moe.bw)
            self.gu_pair.append((tile_weights(pair_gate_up(lw.gate_up, self.moe.bw)), ps,
                                 block_scales(ps, self.moe.bw)))
            self.dn_w.append(tile_weights(lw.down, 128, self.moe.bk))
            self.dn_sb.append(block_scales(lw.down_s, 128, self.moe.bk))
        torch.cuda.empty_cache()
        # lm_head + verifier on a high-priority stream so the verifier's CTAs are not queued behind the draft GEMM
        # (graph node priorities are honoured: nsys shows the verifier done ~65 us before the draft GEMM)
        self.logits_buf = torch.empty(NV, R.V, dtype=torch.bfloat16, device=dev)
        self.hi = torch.cuda.Stream(device=dev, priority=-5)
        self.fp8head = FP8Head(self.dr.dh_q, self.dr.dh_s)
        self.dh_x = torch.empty(16, R.H, dtype=torch.float8_e4m3fn, device=dev)
        self.dh_sx = torch.empty(16, 1, dtype=torch.float32, device=dev)
        self.B_all = torch.zeros(NC, R.V, dtype=torch.bfloat16, device=dev)
        self.lpf_sink = torch.zeros(128, dtype=torch.int32, device=dev)
        self.side = torch.cuda.Stream(device=dev)
        self.graph = None

    # ------------------------------------------------------------------ forward (24 rows)
    def _forward(self, trace: list | None = None, logits: bool = True):
        m, g = self.m, self.glue
        g.embed_norm(self.tok_in, m.embed, m.in_bias, m.in_scale, m.layers[0].in_norm, self.res, self.a_in)
        # ZAYA_MOE_LPF = MiB (read at capture; 0 = off): after each attention a side stream prefetches the first MiB
        # this layer's MoE will read (W1 of the experts it routed to in the previous pass, K step by K step) into L2
        # while fold and router leave HBM idle. Bitwise; same-process A/B -0.036 / -0.040 / -0.042 / -0.033 ms per pass
        # at 0.4k / 2.5k / 6.5k / 13k prompt tokens. 16-24 and 40 MiB: less; forks before the attention: slower.
        lpf = int(os.environ.get("ZAYA_MOE_LPF", "32"))
        for l, lw in enumerate(m.layers):
            if l > 0:
                self._post_moe_norm(l - 1, lw.in_norm, self.a_in, self.resbuf[l % 2])
            if l in self.cqkv:      # the canvas rows' own weights (engine/drafter.py)
                self._fi_mm(self.a_in[:NV], self.fold[l]["qkv"], self.p_full[:NV])
                self._fi_mm(self.a_in[NV:], self.cqkv[l], self.p_full[NV:])
            else:
                self._fi_mm(self.a_in, self.fold[l]["qkv"], self.p_full)
            cca_decode(self.p_full, m.x_ring[l], m.vd_ring[l], self.pos, lw.dw_w, lw.dw_b, self.gw[l], lw.g_b, lw.temp,
                       self.inv_freq, self.q, m.k_cache[l], m.v_cache[l], self.kc, self.vc,
                       *((self.cg.gy[l], self.cg.gv[l]) if self.cg and self.cg.gy is not None else ()), nc=self.nc,
                       off=self.off)
            self.attn_k(self.q, m.k_cache[l], m.v_cache[l], self.kc, self.vc, self.pos,
                        self.attn if trace is not None else None, w=self.fold[l]["o"], opart=self.o_part)
            if lpf:
                self._lpf(l, lpf)
            g.resnorm_fold_router(l, lw, self.fold[l], self.o_part, self.p_full, self.resbuf[l % 2],
                                  self.resbuf[(l + 1) % 2], self.xq, self.xs, self.route, self.rw, self.m_in)
            self.moe(self.xq, self.xs, self.route, self.gu_pair[l], self.dn_w[l], self.dn_sb[l], layer=l)
            if trace is not None:
                acc = self.moe.o_part[:, :self.nr].sum(0)
                x = bf(bf(acc).float() * bf(self.rw).float()[:, None])
                x = torch.where((self.route == 16)[:, None], torch.zeros_like(x), x)      # the MoE output
                trace.append({"p": self.p_full[:, :1536].clone(), "q": self.q.clone(), "attn": self.attn.clone(),
                              "m_in": self.m_in.clone(), "route": self.route.clone(), "moe": x})
        self._post_moe_norm(len(m.layers) - 1, m.final_norm, self.hid, self.resbuf[len(m.layers) % 2])
        if lpf:     # join the prefetch stream (its kernels finished long before)
            torch.cuda.current_stream().wait_stream(self.side)
        if not logits:
            return None, self.hid[NV:]
        return F.linear(self.hid[:NV], m.embed).float(), self.hid[NV:]     # [8, V] target logits

    def _lpf(self, l, mb: int):
        """after the attention: the first mb MiB this layer's MoE will read (kernels/prefetch.py::lpf1), side stream"""
        self.side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.side):
            lpf1(self.gu_pair[l][0], self.gu_pair[l][2], self.moe.hist[l], self.lpf_sink, mb, mb)

    @staticmethod
    def _make_fold(lw):
        """D' = D diag(w); D1 = D' diag(s_x) W_o; D2 = D' diag(s_r / w'); c = D' (b_x s_x + b_r s_r), in FP64,
        D1/D2 stored as BF16 hi + lo rows appended to o_proj / qkv (no added rounding of their own)."""
        d = lw.r_down_w.double()
        w = lw.pa_norm.double()
        sx, bx, sr, br = (t.double() for t in lw.pa_scale)
        wp = lw.in_norm.double()
        assert float(wp.abs().min()) > 0, "input norm weight has zeros; router fold not applicable"
        dp = d * w[None, :]
        d1 = (dp * sx[None, :]) @ lw.o_proj.double()
        d2 = dp * (sr / wp)[None, :]
        c = (dp @ (bx * sx + br * sr)).float().contiguous()

        def hilo(x):
            hi = x.to(torch.bfloat16)
            return hi, (x - hi.double()).to(torch.bfloat16)
        d1h, d1l = hilo(d1)
        d2h, d2l = hilo(d2)
        return {"qkv": torch.cat([lw.qkv, d2h, d2l], 0).contiguous(),
                "o": torch.cat([lw.o_proj, d1h, d1l], 0).contiguous(), "c": c}

    def _post_moe_norm(self, l, w, out, res):
        self.glue.resnorm_moe(self.moe.o_part, self.moe.ks, self.route, self.rw, res, self.m.layers[l].pm_scale, w, out, l)

    @staticmethod
    def _fi_mm(x, w, out):
        """FlashInfer low-M Blackwell BF16 GEMM (CuTeDSL, launched with PDL so it chains with our kernels)."""
        from flashinfer import mm_bf16
        mm_bf16(x, w.t(), pdl=True, out=out, out_dtype=torch.bfloat16, backend="cute-dsl")

    # ------------------------------------------------------------------ drafting
    def _draft_head(self, h, out):
        """FP8 draft head on the canvas rows h: one quant kernel, then the GEMM into out [16, V] bf16. A shorter canvas
        fills the rows its positions have in the full one (off ..); the chain reads no other"""
        if h.shape[0] == NC:
            rowwise_fp8_into(h, self.dh_x, self.dh_sx)
        else:
            a, b = self.off, self.off + h.shape[0]
            rowwise_fp8_into(h, self.dh_x[a:b], self.dh_sx[a:b])
        self.fp8head(self.dh_x, self.dh_sx.view(-1), out)

    def _sample_gumbel(self, logits):   # logits fp32 [V] (already / T) -> int64 [1]
        u = torch.rand(logits.shape[-1], device=self.dev, dtype=torch.float32).clamp_(1e-20, 1.0)
        return torch.argmax(logits - torch.log(-torch.log(u)), -1, keepdim=True)

    def _draft_from_all(self, a, Y, logits: bool = True):
        """Markov chain on the draft-head logits B_all of all 16 canvas rows (row min(a + 1 + i, 15) chosen on device);
        a: int64 [1] accepted drafts of the last pass, Y: int64 [1]. Writes tok_in[0:8], bumps the seed."""
        m = self.m
        self.chain.run(Y, self.B_all, a, *self.mk, self.dlog, self.tok_in,
                       self.rng_seed, 1.0 / m.draft_temp_scale, self.T, logits=logits)

    # ------------------------------------------------------------------ one pass
    def _step(self):
        main, m = torch.cuda.current_stream(), self.m
        # beside this pass's forward: its chain noise (needs only the seed) and the last pass's draft logits
        self.mk_side.wait_stream(main)
        with torch.cuda.stream(self.mk_side):
            self.chain.gumbel(self.rng_seed, self.T)
            self.g_ev.record(self.mk_side)
            self.chain.logits_deferred(self.B_all, *self.mk, self.dlog,
                                       self.tok_in, 1.0 / m.draft_temp_scale)
            self.dlog_ev.record(self.mk_side)
        _, canvas_h = self._forward(logits=False)
        # draft head on all canvas rows runs on a side stream, concurrent with lm_head + verification
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.dlog_ev)     # B_all is still read by last pass's deferred draft logits
            self._draft_head(canvas_h, self.B_all)
        self.hi.wait_stream(main)
        with torch.cuda.stream(self.hi):
            self._fi_mm(self.hid[:NV], m.embed, self.logits_buf)
            self.hi.wait_event(self.dlog_ev)
            self.verifier(self.logits_buf, self.dlog, self.tok_in, self.T, self.rng_seed, self.out, self.n_out,
                          self.pos, self.tau_hist, self.pass_rec, self.tau_buf, self.y_buf, hring=self.hring,
                          ctr=self.pass_ctr)
        # chain right behind the superset build (kernel-to-kernel PDL)
        self.side.wait_stream(self.hi)
        with torch.cuda.stream(self.side):
            self.side.wait_event(self.g_ev)
            self.chain.prep(self.B_all, self.rng_seed, self.T, 1.0 / m.draft_temp_scale, gumbel=False, tau=self.tau_buf)
            self._draft_from_all(self.tau_buf, self.y_buf, logits=False)
        main.wait_stream(self.hi)
        main.wait_stream(self.side)

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def start(self, prompt: list[int], seed: int = 0, stop=None):
        """Prefill (engine/prefill.py; writes KV/rings), sample Y, draft from the prefill canvas. None if
        stop() turned true during the prefill."""
        m = self.m
        torch.manual_seed(seed)
        self.rng_seed.fill_((seed % 1_000_000) * 1_000_003 + 17)   # stays < 2^40: the draft key domain
        Lp = len(prompt)
        # V rows behind the prompt that this request's passes can read before writing them (up to max_out new
        # tokens + passes in flight + one key tile): the cluster attention's last 64-key tile multiplies the V of
        # not yet written keys by exactly zero weights, so a NaN / Inf V left there by an earlier request would
        # poison every pass of this one. Part of the prefill (before the first token).
        behind = self.max_out + 256
        if self.ref_prefill:
            m.reset_inplace()
            m.v_cache[:, Lp:Lp + behind].zero_()
            res = m.forward(prompt, 0, Lp - 1, logits_rows="last", stop=stop, pad=True)
        else:
            res = single_prefill(m, self.fold).run(prompt, behind, stop)
        if res is None:
            return None
        logits, canvas = res
        if self.greedy:
            Y = logits[0].argmax(-1, keepdim=True)
        else:
            Y = self._sample_gumbel(torch.log_softmax(logits[0] / self.T, -1))
        self.pos.fill_(Lp)
        self.n_out.fill_(1)
        self.out[0:1].copy_(Y)
        self.tau_hist.zero_()
        # pass counters keep increasing across requests: stale ring slots never match
        self.ctr_base += 1 << 20
        self.pass_ctr.fill_(self.ctr_base)
        self._draft_head(canvas, self.B_all)
        self.chain.prep(self.B_all, self.rng_seed, self.T, 1.0 / m.draft_temp_scale)
        self._draft_from_all(torch.zeros(1, dtype=torch.int64, device=self.dev), Y)
        return int(Y)

    def capture(self):
        if not self.ref_prefill:
            single_prefill(self.m, self.fold)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):     # warm up Triton/cuBLAS outside capture (state is restored by caller)
                self._step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    def step(self):
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()


@torch.no_grad()
def generate(dec: FastDecoder, prompt: list[int], max_new: int, seed: int = 0, on_tokens=None, depth: int = 4,
             stop=None):
    """Run decode passes until EOS / max_new, reading each pass's record from the pinned host ring as it finishes (no
    per-pass copy or event); up to `depth` passes are kept in flight and those after the end are discarded.
    stop: polled during the prefill and after every pass; true ends the request (its client is gone).
    Returns (tokens, per-pass accepted-draft counts)."""
    Y = dec.start(prompt, seed, stop)
    if Y is None:
        return [], []
    toks = [Y]
    if on_tokens:
        on_tokens([Y])
    if Y in R_EOS or max_new <= 1:
        return toks, []
    ring = dec.hring
    W = ring.shape[0]
    base = dec.ctr_base
    issued = j = 0
    taus: list[int] = []
    finished, t_wait = False, 0.0
    while not finished:
        while issued - j < depth:
            dec.step()
            issued += 1
        slot = ring[(base + j) % W]
        want = base + j + 1
        polls = 0
        while int(slot[15]) != want:
            time.sleep(2e-5)      # releases the GIL: the server's event loop thread streams tokens meanwhile
            polls += 1
            if polls % 10000 == 0:
                t_wait = time.perf_counter() if polls == 10000 else t_wait
                _check_stuck(slot, want, time.perf_counter() - t_wait)
        rec = slot[:10].tolist()
        j += 1
        tau = rec[1]
        taus.append(tau)
        emit = []
        for t in rec[2:2 + tau + 1]:
            emit.append(t)
            if t in R_EOS or len(toks) + len(emit) >= max_new:
                finished = True
                break
        toks.extend(emit)
        if on_tokens and emit:
            on_tokens(emit)
        if stop is not None and stop():
            finished = True
    # drain in-flight passes (their output is discarded)
    torch.cuda.synchronize()
    _check_moe_timeouts(dec)
    return toks[:max_new], taus


class EngineStuck(RuntimeError):
    """no pass record arrives any more: the decode stream failed or hangs"""


def _check_stuck(slot, want: int, waited: float):
    """called about once a second while no pass finishes (a pass takes ~2 ms). query() raises the stream's CUDA error"""
    if torch.cuda.current_stream().query() and int(slot[15]) != want:
        raise EngineStuck("a decode pass ended without its record")
    if waited > 60:
        raise EngineStuck("no decode pass finished for 60 s")


def _check_moe_timeouts(dec: FastDecoder):
    """The one-launch MoE gives up a ready-counter wait after 2^21 polls instead of hanging the GPU and counts it in
    cnt_gl[:, 128]; such a pass's MoE output is wrong. Never let that pass silently: fail the request (checked once per
    request, after the final synchronize)."""
    n = int(dec.moe.cnt_gl[:, 128].sum())
    seen = getattr(dec, "_moe_timeouts_seen", 0)
    if n != seen:
        dec._moe_timeouts_seen = n
        raise RuntimeError(f"fused MoE: {n - seen} ready-counter wait(s) timed out in this request; its output "
                           "is not exact")
