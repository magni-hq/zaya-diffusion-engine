"""Batched device-resident decode: up to BMAX concurrent requests in one CUDA-graph pass (continuous batching).

Each pass runs NB x 24 rows (NB = a captured batch bucket >= the number of active requests) through the 40 layers,
then the lm_head on the NB x 8 verify rows, the FP8 draft head on the NB x 16 canvas rows, block verification and the
7-step Markov draft chain per request. From 22 requests the model's own drafter runs in a shorter shape, 6 verify and 8
canvas rows with a 5-step chain (WIDE, _view()); step() picks the shape of every pass. Per-request state (position,
tokens, cached draft logits, draft-head logits, RNG counter, temperature, output buffer) lives on the GPU at batch positions 0..nact-1; KV cache and CCA rings live in
slots (slots[b]). Requests join between passes (prefill + first draft, then appended at position nact) and leave
between passes (the last position's state is moved into the hole). The host only replays graphs and drains a pinned
ring of per-pass records (tau + 8 tokens per request), a few passes behind the GPU.

The single-request engine (engine/fast.py) is untouched; this module only shares the weights (and the router-fold
weights) with it. Kernels: engine/kernels/batched.py (row layout documented there), glue/head from the existing set.
Math per request is the single-request pass's: same CCA/attention/router/MoE/verification/drafting definitions.
"""

from __future__ import annotations

import copy
import os
import threading
import time
from dataclasses import dataclass, field

import torch
import triton

from flashinfer import mm_bf16

from . import fastlaunch as _FL
from . import ref as R
from .drafter import Recipe, load as load_drafter
from .kernels import PDL as _PDL
from .kernels import batched as KB
from .kernels.battn import BalancedAttention
from .kernels.bhead import BatchedFP8Head, BatchedLmHead
from .kernels.blowb import lpf
from .kernels.bmoe_gluon import GluonGroupedMoE
from .kernels.b2gemm import PairGemm
from .kernels.btail import ManyChain, ManyVerifier
from .kernels.btwo import TwoStepHead
from .kernels.bnorm_loop import _brnm_loop_kernel
from .kernels.brouter_gluon import brfc1_gl, brmlp_gl, brmlp_rest
from .kernels.fi_moe import FlashInferDaMoE, FlashInferMoE
from .kernels.head import rowwise_fp8_into
from .prefill import MANY_ROWS, Prefiller

# ZAYA_FASTLAUNCH (default 1): cached Triton/Gluon launches (engine/fastlaunch.py; same kernels and arguments, less
# host work: a short prefill 18 -> 11 ms host in a slow container, bitwise)
_FL.install()

NV, NC, NR = 8, 16, 24


def _bf(x):
    return x.to(torch.bfloat16)


class BGlue:
    """Norm and router launches of the decode pass (M = 24 x requests rows, set per captured bucket) with their row
    buffers. The fp32 residual, the router state and the norm factor inv_in are loaded and stored with an L2 evict_last
    policy (EL), so they survive the MoE's and the attention's streaming in L2 and the next norm reads them from L2, not
    HBM (24 / 32 / 48 requests -0.035 / -0.05 / -0.08 ms per pass)."""

    def __init__(self, mmax: int, moe, pdl: bool, device="cuda"):
        self.M, self.moe, self.pdl = mmax, moe, pdl
        self.h1 = torch.zeros(mmax, 256, dtype=torch.bfloat16, device=device)
        self.inv_in = torch.zeros(mmax, dtype=torch.float32, device=device)
        self.finv = torch.zeros(mmax, dtype=torch.float32, device=device)    # post-attention norm factor
        self.rs = [torch.zeros(mmax, 256, dtype=torch.bfloat16, device=device) for _ in range(2)]
        self.rin = None           # residual written by the side-stream fold for the next norm (None: in place)
        self.res2 = torch.zeros(mmax, R.H, dtype=torch.float32, device=device)      # its buffer
        self.fside = torch.cuda.Stream(device=device, priority=0)
        self.cg = None            # trained canvas offsets (drafter.Drafter); None = the recipe's canvas rows
        self.qc = 0               # first canvas row of the pass (8 x requests)

    # many rows: (from rows, output columns per fc1 program), (from rows, 16-row blocks per fc2 + out program: one fits an
    # SM, above 148 x 16 rows 1 runs in two waves). Together -0.1 ms per pass at 128 requests, bitwise
    fc1_wide, mlp_wide = (2000, 64), (2369, 2)
    # post-MoE norm on persistent programs: (from rows, programs), 296 = two per SM (ZAYA_BNORM_LOOP=0: one program per
    # row). Bitwise; 96 / 128 requests with the 8-row drafter -0.035 / -0.06 ms per pass, 64 requests equal
    nloop = (1536, 296)

    def resnorm_moe(self, route, rw, res, sc, w, out, fq=None, l: int = 0):
        """residual += MoE output of layer l, then the RMSNorm into out. fq = (q, qs, r0): the final norm also writes rows >= r0 as
        FP8 + row scales (the draft head's input, as rowwise_fp8_into: no separate quant kernel waiting for SMs behind
        lm_head). The residual to add is read from self.rin if the fold before wrote it there."""
        rin, self.rin = self.rin, None
        hs, hb, rs_, rb = sc
        perm = self.moe.perm(self.M)
        if (self.M >= self.nloop[0] and not fq and perm is not None and rin is None
                and os.environ.get("ZAYA_BNORM_LOOP", "1") != "0"):
            G = self.nloop[1]
            _brnm_loop_kernel[(G,)](self.moe.out_part(self.M), route, rw, res, hs, hb, rs_, rb, w, out, self.inv_in, perm,
                                    self.M, G=G, N=2048, num_warps=16, PDL=self.pdl, launch_pdl=self.pdl,
                                    **(self.cg.moe_args(l, QC=self.qc, CC=self.cg.nc) if self.cg and self.M > self.qc else {}))
            return
        KB._brnm_kernel[(self.M,)](self.moe.out_part(self.M), route, rw, res, hs, hb, rs_, rb, w, out, self.inv_in,
                                   N=2048, num_warps=16, PDL=self.pdl, launch_pdl=self.pdl,
                                   **(self.cg.moe_args(l, QC=self.qc, CC=self.cg.nc) if self.cg and self.M > self.qc else {}),
                                   **(dict(rin_ptr=rin, RIN=True) if rin is not None else {}),
                                   **(dict(perm_ptr=perm, PERM=True) if perm is not None else {}),
                                   **(dict(FQ=True, q_ptr=fq[0], qs_ptr=fq[1], QR0=fq[2]) if fq else {}))

    def resnorm_fold_router(self, l: int, lw, fold, o_full, p_full, res, xq, xs, route, rw):
        """Post-attention residual + RMSNorm + MXFP8 MoE input (xq, xs) with the folded router down projection, then the
        router MLP.

        Up to 384 and at 432-768 rows (18-32 requests) the norm kernel computes only the router state and the row's
        norm factor, so fc1 starts early; the residual and the MoE input are written off the router chain: by extra
        programs of the fc2 + out kernel (8 / 12 / 16 requests -0.055 / -0.075 / -0.06 ms per pass), from 432 rows by a
        kernel on a side stream joined before the MoE align (there the extra programs delay fc2 + out; 18-30 requests
        -0.02..-0.04 ms). The side kernel writes the new residual to a second buffer: the norm kernel reads the old one
        concurrently."""
        M, pdl = self.M, self.pdl
        rs_prev, rs_new = self.rs[(l + 1) % 2], self.rs[l % 2]
        eda = lw.r_states_scale is not None
        hs, hb, rs_, rb = lw.pa_scale
        side = 432 <= M <= 768
        cgo = self.cg is not None and self.cg.go is not None and M > self.qc
        go = dict(go_ptr=self.cg.go[l], QC=self.qc, CG=True, CC=self.cg.nc) if cgo else {}
        gc = dict(gc_ptr=self.cg.gc[l], **go) if cgo else {}
        if not (M <= 384 or side):
            KB._bfold_kernel[(M,)](o_full, o_full.stride(0), res, hs, hb, rs_, rb, lw.pa_norm, xq, xs, p_full,
                                   p_full.stride(0), self.inv_in, fold["c"], lw.r_down_b, rs_prev,
                                   lw.r_states_scale if eda else lw.r_down_b, rs_new, N=2048, HAS_EDA=eda, num_warps=8,
                                   PDL=pdl, launch_pdl=pdl, **gc)
            # above 768 rows the router runs on 32-row blocks (another MMA shape: not the same rounding)
            KB.router_fc1(rs_new, lw, self.h1, M, br=16 if M <= 768 else 32, pdl=pdl,
                          bo=self.fc1_wide[1] if M >= self.fc1_wide[0] else 32)
            brmlp_gl(self.h1, lw, route, rw, M, pdl=pdl, sm32=M > 768,
                     blocks=self.mlp_wide[1] if M >= self.mlp_wide[0] else 1, ids=self.moe.ids(M))
            return
        KB._bfold_u_kernel[(M,)](o_full, o_full.stride(0), res, hs, hb, rs_, rb, p_full, p_full.stride(0), self.inv_in,
                                 fold["c"], lw.r_down_b, rs_prev, lw.r_states_scale if eda else lw.r_down_b, rs_new,
                                 self.finv, N=2048, HAS_EDA=eda, num_warps=8, PDL=pdl, launch_pdl=pdl, **gc)
        cur = torch.cuda.current_stream()
        if side:
            self.fside.wait_stream(cur)
            with torch.cuda.stream(self.fside):
                KB._bfold_side_kernel[(M,)](o_full, o_full.stride(0), res, self.res2, hs, hb, rs_, rb, lw.pa_norm, xq,
                                            xs, N=2048, num_warps=8, **go)
        if M <= 192:     # fc1 with its weight fragments loaded before the wait: 8 requests -0.01 ms, 12 / 16 equal
            brfc1_gl(rs_new, lw, self.h1, M, pdl)
        else:
            KB.router_fc1(rs_new, lw, self.h1, M, br=16, pdl=pdl)
        brmlp_rest(self.h1, lw, route, rw, M, pdl, o_full, res, xq, xs, self.finv, rpp=2 if M >= 288 else 4,
                   rest=not side, go=self.cg.go[l] if cgo else None, qc=self.qc,
                   nc=self.cg.nc if cgo else 16)
        if side:
            cur.wait_stream(self.fside)
            self.rin = self.res2


def make_fold(m: R.ZayaRef):
    from .fast import FastDecoder
    return [FastDecoder._make_fold(lw) for lw in m.layers]


class KVPool:
    """Contiguous runs of KV units, first fit: free(start) takes the run's start. Plain host bookkeeping; the caller
    holds the scheduler's lock."""

    def __init__(self, units: int):
        self.units = units
        self.used: dict[int, int] = {}       # start -> length

    def alloc(self, n: int) -> int | None:
        at = 0
        for s in sorted(self.used):
            if s - at >= n:
                break
            at = s + self.used[s]
        if at + n > self.units:
            return None
        self.used[at] = n
        return at

    def free(self, start: int):
        del self.used[start]


class BatchedDecoder:
    UNIT = 1024             # KV positions per unit of the pool (kv_positions)
    # most requests per pass that use the one-launch MoE / the draft GEMM beside the commit kernels (_tail_late)
    FD_MAX, CO_MAX = 128, 128
    WIDE_MANY = 1000        # fewest rows of a wide pass that use it
    MANY_MIN = 49           # fewest requests (of 24 rows) per pass that use FlashInfer's MoE
    # the recipe's passes of many requests have 6 verify rows and its canvas rows 1 .. 8 (_view): from 22 requests, and until
    # fewer than 19 are left (tokens per pass over ms against 8 + 16 rows: 18 requests -3%, 20 0, 22 +3%, 48 +10%, 128 +9%; the
    # gap keeps a count at the edge from switching back and forth). ZAYA_WIDE = "6:8+1:22:19"; 0 = 8 + 16 rows at every size
    WIDE = "6:8+1:22:19"
    CCA_MIN = 49            # fewest requests per pass that use the tcgen05 CCA (kernels/bcca_sf.py)

    def __init__(self, m: R.ZayaRef, bmax: int = 48, slot_len: int = 26624, max_out: int = 4096, fold=None,
                 buckets: list[int] | None = None, depth: int = 4, drafter: str | None = None,
                 kv_positions: int = 0, nv: int | None = None, canvas: str | None = None):
        """nv: verify rows per request, nv - 1 drafts per pass. Default: what the drafter file says (`nv`), 8 for the recipe and
        for files without it; ZAYA_NV overrides that for measurements. Block verification is exact for any draft count; the
        per-request arrays keep their places for 8 rows / 7 drafts.
        canvas: "rows" or "rows+first" of the recipe's 16 canvas rows that ride in a pass (default ZAYA_CANVAS, else all 16):
        the model's own rows, only fewer. Drafts are read from rows tau + 1 .. tau + nv - 1 (the last row where there is none)"""
        self.m = m
        # drafter: file of a trained drafter (engine/drafter.py; the server's --drafter sets ZAYA_DRAFTER); none = the recipe's
        drafter = drafter or os.environ.get("ZAYA_DRAFTER")
        self.dr = load_drafter(m, drafter) if drafter else Recipe(m)
        self.cg = self.dr if drafter else None
        self.nv = nv or int(os.environ.get("ZAYA_NV") or (self.dr.nv if drafter else NV))
        assert 2 <= self.nv <= NV
        dev = self.dev = m.dev
        # KV memory: bmax slots of slot_len positions, or (kv_positions) one pool of UNIT-position units of which every
        # request takes the contiguous run it needs (take / give). A slot is the run's first unit: the kernels address
        # position p of it at slot * S + p either way. The CCA rings are indexed by the slot as well
        self.max_len = m.max_len
        self.pool = KVPool(triton.cdiv(kv_positions, self.UNIT)) if kv_positions else None
        self.S = self.UNIT if self.pool else slot_len
        nslot = self.pool.units if self.pool else bmax
        self.bmax, self.max_out, self.depth = bmax, max_out, depth
        # canvas rows per request and the canvas row that comes first (a trained drafter may have a shorter canvas)
        explicit = nv or canvas or os.environ.get("ZAYA_NV") or os.environ.get("ZAYA_CANVAS")
        n, _, o = (canvas or os.environ.get("ZAYA_CANVAS") or str(NC)).partition("+")
        self.nc, self.off = (self.dr.nc, self.dr.off) if drafter else (int(n), int(o or 0))
        assert self.nc % 2 == 0 and self.nc + self.off <= NC
        self.nr = self.nv + self.nc
        self.mmax = bmax * self.nr
        L, V, H = len(m.layers), R.V, R.H
        self.gw = [_bf(lw.g_w).contiguous() for lw in m.layers]
        self.inv_freq = m.inv_freq.float().contiguous()
        self.fold = fold if fold is not None else make_fold(m)
        i32 = dict(dtype=torch.int32, device=dev)
        i64 = dict(dtype=torch.int64, device=dev)
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        # per-request state (batch positions)
        self.nact = torch.zeros(1, **i32)
        self.one = torch.ones(1, **i32)
        self.slots = torch.zeros(bmax, **i32)
        self.pos = torch.zeros(bmax, **i32)
        self.tok_v = torch.zeros(bmax, NV, **i64)
        self.tau = torch.zeros(bmax, **i64)
        self.seed = torch.zeros(bmax, **i64)
        self.temp = torch.ones(bmax, dtype=torch.float32, device=dev)
        self.outw = max_out + 8 * (depth + 4)
        self.out = torch.zeros(bmax, self.outw, **i64)
        self.n_out = torch.zeros(bmax, **i64)
        self.hist = torch.zeros(bmax, 8, **i64)
        self.rec = torch.zeros(bmax, 10, **i64)
        # one kernel of every pass writes rec[:NB] and the timeout error words (_error_words) into this pinned host ring
        # (KB.bhrec; slot = pass counter % 16, sequence word last); the scheduler loop reads them there after the pass's
        # event instead of enqueueing a D2H copy of each behind every graph replay (11-26 us of decode-stream time)
        self.hring = torch.zeros(16, bmax * 10 + 4, dtype=torch.int64, pin_memory=True)
        self.hctr = torch.zeros(1, **i64)
        self.dlog = torch.zeros(bmax, R.NDRAFT, V, **bf16)
        self.B_all = torch.zeros(bmax * NC, V, **bf16)
        # KV cache and CCA rings per slot
        self.K = torch.zeros(L, nslot, self.S, 2, 128, **bf16)
        self.Vc = torch.zeros_like(self.K)
        self.xr = torch.zeros(L, nslot, 16, 1280, **bf16)
        self.vdr = torch.zeros(L, nslot, 16, 128, **bf16)
        # activations
        M = self.mmax
        self.res = torch.zeros(M, H, dtype=torch.float32, device=dev)
        self.a_in = torch.zeros(M, H, **bf16)
        self.p_full = torch.zeros(M + 8, 2048, **bf16)[:M]        # (the CCA reads whole 8-row chunks)
        self.q = torch.zeros(M, 8, 128, **bf16)
        self.kc = torch.zeros(bmax, self.nc, 2, 128, **bf16)
        self.vc = torch.zeros_like(self.kc)
        self.attn = torch.zeros(M, 8, 128, **bf16)
        self.o_full = torch.zeros(M, 2560, **bf16)
        self.xq = torch.zeros(M, H, dtype=torch.float8_e4m3fn, device=dev)
        self.xs = torch.zeros(M, H // 32, dtype=torch.uint8, device=dev)
        self.route = torch.zeros(M, **i32)
        self.rw = torch.zeros(M, dtype=torch.float32, device=dev)
        self.hid = torch.zeros(M, H, **bf16)
        # + 64 rows: lm_head row padding (_LM_ROWS) also at the largest bucket
        self.logits = torch.zeros(bmax * NV + 64, V, **bf16)
        self.dh_x = torch.zeros(bmax * NC, H, dtype=torch.float8_e4m3fn, device=dev)
        self.dh_sx = torch.zeros(bmax * NC, 1, dtype=torch.float32, device=dev)
        self.dh_sw = self.dr.dh_s.view(1, -1).float().contiguous()
        self.attn_k = BalancedAttention(bmax, dev, pdl=_PDL, nc=self.nc, off=self.off, nv=self.nv, fill=not drafter)
        self.attn_v = self.attn_k.verify_only()      # layers before the canvas rows enter (trained drafter, l0)
        # persistent tcgen05 grouped MoE: both stages in one launch up to 48 requests (from 1: -0.25..-1.25 us/layer
        # at 1-9 requests vs the two-launch stages), its output in bf16 for the post-MoE norm
        self.moe = GluonGroupedMoE(M, dev, fd_rows=(self.nr, self.FD_MAX * NR), nact=self.nact, out16=True,
                                   nc=self.nc, nv=self.nv)
        # many requests: FlashInfer's TensorRT-LLM kernels (same output, see fi_moe.py): 57 / 70 / 77 us per layer at 1536 /
        # 2304 / 3072 rows in a CUDA graph against 83 / 87 / 96 of the prompts' 128-row-tile MoE
        if bmax >= self.MANY_MIN:
            fim = FlashInferDaMoE if os.environ.get("ZAYA_FI_DA", "1") == "1" else FlashInferMoE
            self.moe.many = fim(M, dev, pdl=_PDL)
            # a trained drafter whose canvas rows enter late: the verify-only layers of 126+ requests too (-0.05 ms per pass)
            self.moe.many_min = 1000 if self.nv < NV or (self.cg and self.cg.l0) else self.MANY_MIN * 24
        self.cca = self._pass_cca(self.nc) if bmax >= self.CCA_MIN else None
        self.cca_v = self._pass_cca(0) if self.cca is not None and self.cg and self.cg.l0 else None      # layers below l0
        self.glue = BGlue(M, self.moe, _PDL, dev)
        self.glue.cg = self.cg
        self.verifier = KB.BatchedVerifier(V, bmax, dev, nv=self.nv)
        self.chain = KB.BatchedMarkov(V, bmax, dev)
        # tail streams: hside beside the main stream, vs (higher priority: its CTAs are dispatched first)
        self.hside = torch.cuda.Stream(device=dev, priority=0)
        self.vs = torch.cuda.Stream(device=dev, priority=-2)
        # L2 prefetch of the next MoE's weights (_lpf)
        self.lpf_s = torch.cuda.Stream(device=dev)
        self.lpf_sink = torch.zeros(128, dtype=torch.int32, device=dev)
        # late draft head: the 7 canvas rows per request the chain reads
        self.dh_x7 = torch.zeros(bmax * 7, H, dtype=torch.float8_e4m3fn, device=dev)
        self.dh_s7 = torch.zeros(bmax * 7, 1, dtype=torch.float32, device=dev)
        self.B7 = torch.zeros(bmax * 7, V, **bf16)
        self.bdh = BatchedFP8Head(self.dr.dh_q, self.dr.dh_s.view(-1))
        self.blm = BatchedLmHead(m.embed)
        self.inv_scale = 1.0 / m.draft_temp_scale
        # many requests (_tail_many): log sum exp of every draft row (tempered), written by the chain that made its logits
        self.dl = torch.zeros(bmax, 8, dtype=torch.float32, device=dev)
        self.dl_ok = False        # dl belongs to dlog (host side; step() recomputes it when the chain before was another)
        self.mchain = ManyChain(V, bmax, self.dl, self.inv_scale, dev, _PDL) if bmax >= self.MANY_MIN else None
        self.mver = ManyVerifier(self.verifier, bmax, self.dl, dev)
        if self.mchain is not None:
            self.plm = PairGemm(m.embed, None, tiled=False)
            self.pdh = PairGemm(self.dr.dh_q, self.dr.dh_s.view(-1), maxnreg=128)
            self.mver.fuse(self.plm.nt)
            self.two = TwoStepHead(self.plm, self.mver, bmax, H, device=dev)
            self.btab = self.mchain.rows(self.B_all) if self.mchain.ok and self.nc <= 8 else None
        if buckets is None:
            # 13 / 15 / 19 save 0.05 / 0.05 / 0.08 ms per pass against the next even size; 7, 9, 21 and 23-31 save
            # less than 0.03, 11 and 17 are slower
            buckets = [b for b in (1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 14, 15, 16, 18, 19, 20, 22, 24, 26, 28, 30, 32, 36, 40,
                                   44, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128) if b <= bmax]
            if buckets[-1] != bmax:
                buckets.append(bmax)
        self.buckets = buckets
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.bridge = None
        self.many: dict[int, bool] = {}       # bucket -> its graph has the tail of _tail_many
        self.free_slots = list(range(bmax))
        self.places: dict[int, int] = {}      # pool: slot -> the id taken from free_slots with it
        self.slot_host = [0] * bmax
        self._gemm_weights()
        self.cqkv = self.cg.with_fold(self.fold) if self.cg else {}
        self.cqkv_t = {l: w.t().contiguous() for l, w in self.cqkv.items()}
        self.prefiller = Prefiller(self)
        self.n_host = 0
        self.wide, self.short = None, False
        wd = os.environ.get("ZAYA_WIDE") or self.WIDE
        if not drafter and not explicit and wd != "0":
            v, c, hi, lo = wd.split(":")
            self.wide_from, self.wide_to = int(hi), int(lo)
            if self.buckets[-1] >= self.wide_from:
                n, _, o = c.partition("+")
                self.wide = self._view(int(v), int(n), int(o or 0))
                self.stay = {b: None for b in self.buckets if self.wide_to <= b < self.wide_from}        # wide graphs of these
                self.bridge_nb = max((b for b in self.buckets if b < self.wide_to), default=0)
        self.jtrace = None        # (trace) perf_counter stamps inside join(): seeds, sample, state, draft head, chain

    def _view(self, nv: int, nc: int, off: int):
        """This decoder with another pass shape: nv verify rows and the recipe's canvas rows off .. off + nc - 1 (the last one's
        key and value also stand for the rows left out). State, weights and scratch are shared, so any pass can follow any
        other as long as it verifies no more drafts than the one before made: step() sees to that"""
        assert nc % 2 == 0 and nc + off <= NC and 2 <= nv <= NV
        d = copy.copy(self)
        d.nv, d.nc, d.off, d.nr, d.wide = nv, nc, off, nv + nc, None
        d.attn_k = BalancedAttention(self.bmax, self.dev, pdl=_PDL, nc=nc, off=off, nv=nv, fill=True)
        d.attn_v = d.attn_k.verify_only()
        d.moe = copy.copy(self.moe)
        d.moe.nv, d.moe.nc, d.moe.many_min = nv, nc, self.WIDE_MANY
        d.moe.fd_rows = (d.nr, self.FD_MAX * NR)
        d.glue = copy.copy(self.glue)
        d.glue.moe = d.moe
        d.cca = d._pass_cca(nc) if self.cca is not None else None
        d.verifier = KB.BatchedVerifier(R.V, self.bmax, self.dev, nv=nv)
        d.mver = ManyVerifier(d.verifier, self.bmax, self.dl, self.dev)
        if self.mchain is not None:
            d.mver.fuse(self.plm.nt)
            d.two = TwoStepHead(self.plm, d.mver, self.bmax, R.H, device=self.dev)
            d.btab = self.mchain.rows(self.B_all) if self.mchain.ok and nc <= 8 else None
        return d

    def _pass_cca(self, nc: int):
        """the CCA derived from vLLM's tcgen05 kernel (ZAYA_BCCA_SF=0: off), None where vLLM's ZAYA code is missing"""
        if os.environ.get("ZAYA_BCCA_SF", "1") == "0":
            return None
        try:
            from .kernels.bcca_sf import PassCca
            cca = PassCca(self.inv_freq, self.max_len + 256, nc=nc, off=self.off, pdl=_PDL, nv=self.nv)
            cca.compile(trained=nc > 0 and self.cg is not None and self.cg.gy is not None)
            return cca
        except Exception as e:  # noqa: BLE001
            print(f"[bcca_sf] unavailable ({type(e).__name__}: {str(e)[:200]}), kernels/batched.py::bcca runs", flush=True)
            return None

    # ------------------------------------------------------------------ one pass (NB requests)
    def _forward(self, NB: int):
        m, g = self.m, self.glue
        M = NB * self.nr
        g.M, g.qc = M, NB * self.nv
        l0 = self.cg.l0 if self.cg else 0         # first layer with canvas rows (trained drafter; else 0)
        if l0:
            M = g.M = NB * self.nv
        KB.bembed(self.tok_v, m.embed, m.in_bias, m.in_scale, m.layers[0].in_norm, self.res, self.a_in, g.inv_in, NB,
                  R.MASK_ID, el=True, ge=self.cg.ge if self.cg and not l0 else None, nc=self.nc, rows=M, nv=self.nv)
        self.attn_k.schedule(self.pos, self.nact, NB)
        lpf = self._lpf_mb(NB)
        gp = self.cg is not None and self.cg.gy is not None
        sf = self.cca is not None and NB >= self.CCA_MIN and os.environ.get("ZAYA_BCCA_SF", "1") != "0"
        for l, lw in enumerate(m.layers):
            if l > 0:
                g.resnorm_moe(self.route, self.rw, self.res, m.layers[l - 1].pm_scale, lw.in_norm, self.a_in, l=l - 1)
            if l0 and l == l0:
                M = g.M = NB * self.nr
                KB.bcanvas_in(self.a_in, self.res, g.inv_in, g.rs[(l + 1) % 2], self.cg.cin, NB, self.nc, self.nv)
            cv = l >= l0
            fd = self.fold[l]
            if cv and l in self.cqkv:
                self._qkv_split(l, NB)
            else:
                self._dense("qkv", l, self.a_in, self.p_full, M)
            gy, gv = (self.cg.gy[l], self.cg.gv[l]) if gp else (None, None)
            if sf:
                gy, gv = (gy, gv) if cv else (None, None)
                (self.cca if cv else self.cca_v)(
                         self.p_full, self.xr[l], self.vdr[l], self.pos, self.slots, self.nact, lw.dw_w, lw.dw_b, self.gw[l],
                         lw.g_b, lw.temp, self.q, self.K[l], self.Vc[l], self.kc, self.vc, NB, self.S, gy=gy, gv=gv)
            else:
                KB.bcca(self.p_full, self.xr[l], self.vdr[l], self.pos, self.slots, self.nact, lw.dw_w, lw.dw_b, self.gw[l],
                        lw.g_b, lw.temp, self.inv_freq, self.q, self.K[l], self.Vc[l], self.kc, self.vc, NB, self.S,
                        pdl=_PDL, gy=gy, gv=gv, nc=self.nc, off=self.off, rows=M, nv=self.nv)
            (self.attn_k if cv else self.attn_v)(self.q, self.K[l], self.Vc[l], self.kc, self.vc, self.pos, self.slots,
                                                 self.nact, self.attn, NB, self.S,
                                                 vb=self.cg.vb[l] if cv and self.cg and self.cg.vb is not None else None)
            self._dense("o", l, self.attn.view(-1, 1024), self.o_full, M)
            if lpf:
                self._lpf(lw, lpf)
            g.resnorm_fold_router(l, lw, fd, self.o_full, self.p_full, self.res, self.xq, self.xs, self.route, self.rw)
            self.moe(self.xq, self.xs, self.route, lw.gate_up, lw.gate_up_s, lw.down, lw.down_s, M)
        if lpf:     # join the prefetch stream (its kernels finished long before)
            torch.cuda.current_stream().wait_stream(self.lpf_s)
        g.resnorm_moe(self.route, self.rw, self.res, m.layers[-1].pm_scale, m.final_norm, self.hid,
                      fq=(self.dh_x, self.dh_sx, NB * self.nv), l=len(m.layers) - 1)

    def _lpf_mb(self, NB: int) -> int:
        """ZAYA_BMOE_LPF = "lo-hi" requests (read at capture; "0" = off): after o_proj a side stream prefetches the
        first ZAYA_BMOE_LPF_MB MiB of this layer's expert weights into L2 while fold, router and align leave HBM idle
        (kernels/blowb.py; bitwise). Returns the MiB, 0 = none. Default 1-24 requests, 48 MiB: same container per pass
        1 / 2 / 4 / 8 / 12 / 16 / 20 / 24 requests -0.04 / -0.13 / -0.16 / -0.15 / -0.12 / -0.08 / -0.05 / -0.03 ms;
        28-48 within noise or worse (the attention and the router chain leave less idle HBM time)"""
        lo, _, hi = os.environ.get("ZAYA_BMOE_LPF", "1-24").partition("-")
        if not int(lo) <= NB <= int(hi or 0) or not self.moe.use_fd(NB * self.nr):
            return 0
        return int(os.environ.get("ZAYA_BMOE_LPF_MB", "48"))

    def _lpf(self, lw, mb: int):
        self.lpf_s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.lpf_s):
            lpf(self.moe._tiled(lw.gate_up), self.moe._shuffled(lw.gate_up_s, 1), self.lpf_sink, mb, self.moe.nsm)

    # Dense qkv / o_proj GEMM per decode row count (24 x bucket): {rows: (rows computed, weight pre-transposed?)}.
    # cuBLAS picks slow kernels at some row counts (qkv 5.7 us at 72 / 96 rows, 4.6 at 120): it then runs on a few more
    # rows (their outputs are never read; its rows do not depend on the row count at these shapes) and / or on the
    # pre-transposed [K, N] copy of the weight (other heuristics, same fp32 accumulation in K order): bitwise the plain
    # call, which the row counts not listed use. Per pass -0.005..-0.05 ms at 4-14 / 18-30 / 44 requests.
    _GPLAN = {"qkv": {48: (48, True), 72: (120, True), 96: (120, True), 120: (120, True), 144: (144, True),
                      168: (192, True), 192: (192, True), 216: (216, True), 240: (240, True), 264: (264, True),
                      288: (312, True), 312: (312, True), 336: (384, True), 432: (432, True), 480: (528, True),
                      528: (528, True), 576: (576, True), 624: (624, True), 672: (720, False), 768: (768, True),
                      864: (864, True), 1056: (1152, True), 1152: (1152, True)},
              "o": {48: (48, True), 72: (72, True), 96: (96, True), 120: (120, True), 144: (144, True),
                    168: (192, True), 192: (192, True), 216: (240, True), 240: (240, True), 264: (312, True),
                    288: (312, True), 312: (312, True), 336: (384, False), 432: (480, True), 480: (480, True),
                    528: (552, True), 576: (672, True), 624: (648, True), 672: (672, True), 720: (768, False),
                    960: (1008, True), 1152: (1152, True)}}

    def _dense(self, kind: str, l: int, x, out, M: int):
        """decode GEMM out[:M] = x[:M] w^T, w = fold[l][kind]: FlashInfer's CuTeDSL GEMM for one request, else cuBLAS
        per _GPLAN"""
        w = self.fold[l][kind]
        if M <= 32:
            mm_bf16(x[:M], w.t(), out=out[:M], out_dtype=torch.bfloat16, backend="cute-dsl")
            return
        M2, pre = self._GPLAN[kind].get(M, (M, False))
        if M2 > min(x.shape[0], out.shape[0]):     # no rows to pad into (small bmax)
            M2 = M
        torch.mm(x[:M2], self.wts[l, kind] if pre else w.t(), out=out[:M2])

    def _qkv_split(self, l: int, NB: int):
        """qkv of a layer where a trained drafter gives the canvas rows their own weights: verify rows, then canvas rows"""
        V, M = NB * self.nv, NB * self.nr
        for a, b, w in ((0, V, self.fold[l]["qkv"]), (V, M, self.cqkv[l])):
            if b - a <= 32:
                mm_bf16(self.a_in[a:b], w.t(), out=self.p_full[a:b], out_dtype=torch.bfloat16, backend="cute-dsl")
            else:
                torch.mm(self.a_in[a:b], self.wts[l, "qkv"] if a == 0 else self.cqkv_t[l], out=self.p_full[a:b])

    def _gemm_weights(self):
        """the pre-transposed weights _GPLAN asks for (~0.5 GB)"""
        self.wts = {(l, k): fd[k].t().contiguous() for k in ("qkv", "o") for l,
                    fd in enumerate(self.fold) if any(pre for M, (_, pre) in self._GPLAN[k].items() if M <= self.mmax)}

    # verify rows whose lm_head cuBLAS runs on more rows instead (it picks a slow tile there: -2.4 / -8.7 / -3.6 / -9 /
    # -3 / -14 us; the extra rows are canvas rows into unused logits rows; rows are independent: bitwise)
    _LM_ROWS = {40: 48, 64: 72, 112: 144, 128: 144, 160: 208, 192: 208}

    def _lm(self, NB: int):
        """lm_head on the verify rows: at 2-4 requests the tcgen05 kernel of kernels/bhead.py (-0.029 / -0.073 / -0.076
        ms per pass; bitwise FlashInfer's CuTeDSL GEMM, which runs for one request), else cuBLAS"""
        M = NB * self.nv
        if 2 <= NB <= 4 and self.nv == NV:
            self.blm(self.hid, self.logits, M)
        elif M <= 32:
            mm_bf16(self.hid[:M], self.m.embed.t(), out=self.logits[:M], out_dtype=torch.bfloat16, backend="cute-dsl")
        else:
            M2 = self._LM_ROWS.get(M, M)
            M2 = M2 if M2 <= self.logits.shape[0] else M
            torch.mm(self.hid[:M2], self.m.embed.t(), out=self.logits[:M2])

    def _fp8_gemm(self, x, sx, out):
        """CUTLASS FP8 draft head: out [n, V] = x [n, H] (row scales sx) W^T"""
        torch._scaled_mm(x, self.dr.dh_q.t(), scale_a=sx, scale_b=self.dh_sw, out_dtype=torch.bfloat16, out=out)

    def _hrec_side(self, NB: int, after):
        """the pass's host-ring record kernel beside the draft chain, as soon as the commit kernel on stream `after` has
        written rec (joined at the end of the pass). The chain's timeout word is then the one up to the previous pass: a
        chain timeout only touches the drafts (and draft logits) the NEXT pass verifies, and that pass's record carries
        it, so it is still raised before any token that depends on it is emitted."""
        self.hside.wait_stream(after)
        with torch.cuda.stream(self.hside):
            KB.bhrec(self.rec, NB, _error_words(self), self.hring, self.hctr)

    def _chain(self, NB: int, B, **kw):
        d = self.dr
        self.chain(NB, self.tok_v, self.tau, self.temp, self.seed, self.nact, d.w1_q, d.w1_s, d.w2t_q,
                   d.w2t_s, B, self.dlog, self.inv_scale, bump=True, **kw)

    def _step(self, NB: int, ks: int | None = None, wide: bool = False):
        """one pass: forward, then lm_head, verification, draft head and draft chain. ks: drafts to make (default nv - 1);
        wide: with the shape for many requests also below WIDE's size"""
        if self.wide is not None and (wide or NB >= self.wide_from):
            return self.wide._step(NB, ks)
        self._forward(NB)
        main = torch.cuda.current_stream()
        if self._many_tail(NB):
            self._tail_many(NB, ks)
        elif NB >= 2 or self.nc < NC or self.nv < NV:
            self._tail_late(NB, ks)
        else:       # draft head on all canvas rows beside lm_head + verifier
            self.hside.wait_stream(main)
            with torch.cuda.stream(self.hside):
                self._fp8_gemm(self.dh_x[:NB * NC], self.dh_sx[:NB * NC], self.B_all[:NB * NC])
            self._lm(NB)
            self.verifier(NB, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed, self.out, self.n_out,
                          self.pos, self.hist, self.rec, self.tau)
            main.wait_stream(self.hside)
            self._hrec_side(NB, main)
            self._chain(NB, self.B_all)
        main.wait_stream(self.hside)

    def _tail_late(self, NB: int, ks: int | None = None):
        """late draft head tail: lm_head -> verifier up to tau -> [gather 7 canvas rows per request -> FP8 draft
        GEMM] beside [residual Gumbel-max + commit] -> chain on the compact rows. Same values (row-independent GEMM,
        same canvas rows per chain step), same tokens. The draft rows' verifier stats (last pass's draft logits) run
        beside lm_head."""
        ver, main, vs = self.verifier, torch.cuda.current_stream(), self.vs
        self.hside.wait_stream(main)
        with torch.cuda.stream(self.hside):
            ver.draft_stats(NB, self.dlog, self.temp, self.nact)
            ev = torch.cuda.Event()
            ev.record(self.hside)
        self._lm(NB)
        # 2-4 requests: the draft GEMM on all 16 canvas rows right behind lm_head (they fit one row block, so it costs
        # the same as the 7 rows and needs no tau), the whole verifier beside it in the SM space _bdh3_kernel leaves
        # (-0.016 / -0.021 / -0.018 ms per pass, 5-8 requests 0)
        early = NB <= 4 and self.nc == NC and self.nv == NV
        ks = ks or (self.nv - 1 if NB >= self.chain.wide[0] else 7)      # draft rows per request (the chains of fewer requests always make 7)
        if early:
            vs.wait_stream(main)
            with torch.cuda.stream(vs):
                self.bdh(self.dh_x, self.dh_sx.view(-1), self.B_all, NB * NC, small=True)
        ver.pre(NB, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed, ev,
                gather=None if early else (self.dh_x, self.dh_sx, self.dh_x7, self.dh_s7), nc=self.nc, off=self.off, ks=ks)
        # 5-9 and 17-48 requests: the draft GEMM is _bdh3_kernel too, launched first on the priority stream, and the
        # Gumbel + commit kernels co-run in the registers and shared memory it leaves. Elsewhere CUTLASS takes the whole
        # SMs, so Gumbel + commit go first. Both are bitwise the 16-row GEMM's rows.
        co = 5 <= NB <= 9 or 17 <= NB <= self.CO_MAX
        if not early:
            vs.wait_stream(main)
        ps, gs = (main, vs) if co or early else (vs, main)
        with torch.cuda.stream(ps):
            ver.post(NB, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed, self.out, self.n_out,
                     self.pos, self.hist, self.rec, self.tau, gnw=4 if co else 8)
        if not early:
            with torch.cuda.stream(gs):
                M7 = NB * ks
                if co:
                    self.bdh(self.dh_x7, self.dh_s7.view(-1), self.B7, M7)
                else:
                    self._fp8_gemm(self.dh_x7[:M7], self.dh_s7[:M7], self.B7[:M7])
        self._hrec_side(NB, ps)
        main.wait_stream(vs)
        self._chain(NB, self.B_all if early else self.B7, bc=not early, ks=ks)

    def _many_tail(self, NB: int) -> bool:
        """ZAYA_BTAIL (default 1, read at capture; 0 = _tail_late): the tail of kernels/btail.py from 49 requests"""
        return (NB >= self.MANY_MIN and self.mchain is not None and self.mchain.ok
                and os.environ.get("ZAYA_BTAIL", "1") == "1")

    def _tail_many(self, NB: int, ks: int | None = None):
        """_tail_late for 49+ requests: no kernel reads the draft logits for their log sums (the chain that wrote them left
        them in dl), residual sums only of the rows the acceptance walk can reach, vLLM's kernel for the chain steps"""
        main, vs, d = torch.cuda.current_stream(), self.vs, self.dr
        lm = os.environ.get("ZAYA_BTAIL_LM", "1") == "1"        # statistics of the verify rows in the lm_head's epilogue
        dh = os.environ.get("ZAYA_BTAIL_DH", "2")               # draft head on CTA pairs: 0 = no, 1 = 7 rows, 2 = all rows
        # verify rows 0-1 of every request, then only the rows the acceptance walk can reach: 1 + 1 blocks of 256 rows
        two = lm and NB > 64 and self.verifier.icdf and os.environ.get("ZAYA_BTAIL_TWO", "1") == "1"
        rmap = self.two.rmap if two else None
        if two:
            self.two(NB, self.hid, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed)
        elif lm:
            self.plm(self.hid, None, self.logits, NB * self.nv, (self.temp, self.nact, *self.mver.st), nv=self.nv)
        else:
            self._lm(NB)
        rows = dh == "2" and self.btab is not None

        def head():
            vs.wait_stream(main)
            with torch.cuda.stream(vs):
                if rows:
                    self.pdh(self.dh_x, self.dh_sx.view(-1), self.B_all, NB * self.nc)
                elif dh == "0":
                    self.bdh(self.dh_x7, self.dh_s7.view(-1), self.B7, NB * 7)
                else:
                    self.pdh(self.dh_x7, self.dh_s7.view(-1), self.B7, NB * 7)
        if rows:
            head()
        self.mver.pre(NB, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed,
                      (self.dh_x, self.dh_sx, self.dh_x7, self.dh_s7), self.nc, self.off, lm, self.btab if rows else None, rmap)
        if not rows:
            head()
        self.verifier.post(NB, self.logits, self.dlog, self.tok_v, self.temp, self.nact, self.seed, self.out, self.n_out,
                           self.pos, self.hist, self.rec, self.tau, gnw=4, rmap=rmap)
        self._hrec_side(NB, main)
        main.wait_stream(vs)
        self.mchain(NB, self.tok_v, self.temp, self.seed, self.nact, d.w1_q, d.w1_s, d.w2t_q, d.w2t_s,
                    self.B_all if rows else self.B7, self.dlog, rows, ks or self.nv - 1)

    def capture(self, buckets: list[int] | None = None):
        """One CUDA graph per bucket (captured with nact = 0: every per-request kernel reads nact at replay)."""
        nact0 = int(self.nact.item())
        assert nact0 == 0, "capture before admitting requests"
        todo = [(NB, None, False) for NB in (buckets or self.buckets)]
        if self.wide is not None and not buckets:
            todo += [(NB, None, True) for NB in self.stay] + ([(self.bridge_nb, 7, True)] if self.bridge_nb else [])
        for NB, ks, wide in todo:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step(NB, ks, wide)
            torch.cuda.current_stream().wait_stream(s)
            gph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gph):
                self._step(NB, ks, wide)
            if wide:
                if ks:
                    self.bridge = gph
                else:
                    self.stay[NB] = gph
                continue
            self.graphs[NB] = gph
            self.many[NB] = self._many_tail(NB)
        torch.cuda.synchronize()

    @torch.no_grad()
    def warmup_prefill(self):
        """Compile every prefill/admission kernel variant before serving (Triton specializes integer arguments on
        divisibility by 16, and multi-chunk prompts use the no-canvas CCA variant): full + partial chunks, both
        residues, and one admission per temperature mode."""
        C = self.prefiller.C
        lens = [5, 16, 33, 200, 600, C + 5, C + 16, 2 * C]       # every MoE tile height (16 / 32 / 128 rows)
        # one prompt per class of the size-derived constexprs of the prefill kernels (grouped-MoE align: MP =
        # next_pow2(rows), MAXTP = next_pow2(rows / 32 + 16); router row block 16 / 32): an unseen class compiled
        # ~0.6 s inside the first benchmark requests' prefills
        seen = set()
        for n in range(1, C + 1):
            rows = n + 16
            key = (max(triton.next_power_of_2(rows), 32), triton.next_power_of_2((rows + 31) // 32 + 16), rows <= 768)
            if key not in seen:
                seen.add(key)
                lens.append(n)
        for L in sorted(set(lens)):
            b, _ = self.admit([2] * L, seed=0, temperature=1.0 if L % 2 else 0.0)
            self.remove(b)
        # grouped prefills above 768 rows: router row block 16 at those row counts, every size class of the row count
        for rows in (1024, 2048, 4096, MANY_ROWS):
            k = rows // 256
            if len(self.free_slots) >= k:
                slots = [self.take(240, 256) for _ in range(k)]
                self.prefill_many([[2] * 240] * k, slots)
                for slot in slots:
                    self.give(slot)
        torch.cuda.synchronize()

    def bucket(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        raise ValueError(n)

    def step(self, NB: int):
        g, ks, wide = self.graphs.get(NB), None, False
        if self.wide is not None and NB < self.wide_from and self.short:
            # after a wide pass: another one, or below wide_to the pass between: wide, but making the 7 drafts the next one verifies
            wide = True
            if NB in self.stay:
                g = self.stay[NB]
            else:
                NB, ks, g = self.bridge_nb, 7, self.bridge
        if self.wide is not None:
            self.short = (wide or NB >= self.wide_from) and not ks
        many = self.many[NB] if g is not None and not wide else self._many_tail(NB)
        if many and not self.dl_ok:
            self.mchain.refresh(0, NB, self.dlog, self.temp, self.nact, True)
        self.dl_ok = many
        if g is not None:
            g.replay()
        else:
            self._step(NB, ks, wide)

    # ------------------------------------------------------------------ join / leave
    @property
    def max_prompt(self) -> int:
        """longest prompt that fits next to max_out new tokens, the passes in flight and the canvas rows"""
        room = min(self.max_len, self.pool.units * self.S) if self.pool else self.S
        return room - self.behind(self.max_out)

    def behind(self, new: int) -> int:
        """KV positions behind the prompt of a request with `new` tokens: them, the passes in flight, the canvas rows"""
        return new + 8 * (self.depth + 4) + NR

    def take(self, Lp: int, new: int | None = None) -> int | None:
        """reserve KV for a prompt of Lp tokens + new (default max_out) tokens: its slot, None if there is no room"""
        if not self.free_slots:
            return None
        if self.pool is None:
            return self.free_slots.pop(0)
        need = Lp + self.behind(self.max_out if new is None else min(new, self.max_out)) + 256      # + one key tile
        slot = self.pool.alloc(min(triton.cdiv(need, self.S), self.pool.units))
        if slot is not None:
            self.places[slot] = self.free_slots.pop()       # (here free_slots only counts who may still join)
        return slot

    def give(self, slot: int):
        if self.pool is not None:
            self.pool.free(slot)
            slot = self.places.pop(slot)
        self.free_slots.append(slot)

    def check_len(self, Lp: int):
        if Lp > self.max_prompt:
            raise ValueError(f"prompt of {Lp} tokens + {self.max_out} new does not fit ({self.max_prompt} at most)")

    def kv_vzero(self, slot: int, Lp: int):
        """zero the slot's V rows behind the prompt that its decode passes can read before writing them, [Lp, Lp +
        max_out + in-flight passes + canvas + one key block), at admission (on the prefill stream, before the prefill
        writes its canvas rows there). The decode attention loads whole key blocks past the written keys and multiplies
        their V by exactly zero weights: a NaN / Inf V left there by the slot's previous request would poison this one
        0.064 ms of prefill-stream time per request, no decode pass touched. (K needs
        no reset: those scores are masked.)"""
        n = self.pool.used[slot] * self.S if self.pool else self.S
        at = slot * self.S
        self.Vc.flatten(1, 2)[:, at + Lp:at + min(n, Lp + self.behind(self.max_out) + 256)].zero_()

    @torch.no_grad()
    def prefill(self, prompt: list[int], slot: int):
        """Prefill into a (reserved, inactive) slot on the current stream: KV + CCA rings. Returns (logits, canvas)."""
        self.check_len(len(prompt))
        return self.prefiller.run(prompt, slot)

    def many_class(self, n: int) -> int:
        """grouped-prefill class of an n-token prompt: its solo prefill's router row block (16 up to 768 rows, else
        32; prompts of one group share it), 0 = cannot be grouped (more than one chunk)"""
        return 0 if n > self.prefiller.C else self.prefiller.router_br(n + 16)

    @torch.no_grad()
    def prefill_many(self, prompts: list[list[int]], slots: list[int]):
        """Prefiller.run_many: several single-chunk prompts of one router row-block class, each bitwise its solo
        prefill"""
        for p in prompts:
            self.check_len(len(p))
        if len(prompts) == 1:
            return [self.prefill(p, s) for p, s in zip(prompts, slots)]
        return self.prefiller.run_many(prompts, slots)

    @torch.no_grad()
    def admit(self, prompt: list[int], seed: int = 0, temperature: float = 1.0) -> tuple[int, int]:
        """Prefill (single request) into a free slot, sample Y, first draft. The request is appended at batch
        position nact. Returns (position, Y)."""
        assert self.n_host < self.bmax and self.free_slots
        self.check_len(len(prompt))
        slot = self.take(len(prompt))
        assert slot is not None, "no KV memory left"
        logits, canvas = self.prefill(prompt, slot)
        return self.join(slot, len(prompt), logits, canvas, seed, temperature)

    @torch.no_grad()
    def join(self, slot: int, Lp: int, logits, canvas, seed: int = 0, temperature: float = 1.0, defer: bool = False):
        """Append a prefilled slot at batch position nact (between passes, main stream): sample Y, first draft.
        Returns (position, Y) -- Y as an int, or (defer=True, no host sync) as a 1-element device tensor."""
        d = self.dr
        b = self.n_host
        assert b < self.bmax
        if b == 0:
            self.short = False        # nobody is left with fewer than 7 drafts
        T = float(temperature)
        jt = self.jtrace
        # the generators torch.manual_seed seeds that matter here (CPU + CUDA); it also seeds XPU / MTIA, whose
        # lazy seeding formats a Python stack (traceback + linecache stats): ~0.4 of a 1.2 ms join
        torch.default_generator.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if jt is not None:
            jt.append(time.perf_counter())
        if T == 0.0:
            Y = logits[0].argmax(-1, keepdim=True)
        else:
            u = torch.rand(logits.shape[-1], device=self.dev, dtype=torch.float32).clamp_(1e-20, 1.0)
            Y = torch.argmax(torch.log_softmax(logits[0] / T, -1) - torch.log(-torch.log(u)), -1, keepdim=True)
        if jt is not None:
            jt.append(time.perf_counter())
        self.slot_host[b] = slot
        sd = (seed % 1_000_000) * 1_000_003 + 17
        # the position's scalar state by fill_ kernels (the Python scalar is a kernel argument). `cuda_tensor[b] =
        # python_scalar` copies a pageable CPU scalar tensor (cudaMemcpyAsync + stream synchronize): the decode loop
        # waited for every pass in flight at each join (~10 ms, ~2 passes).
        self.slots[b:b + 1].fill_(slot)
        self.pos[b:b + 1].fill_(Lp)
        self.tok_v[b, 0:1].copy_(Y)
        self.tau[b:b + 1].fill_(0)
        self.seed[b:b + 1].fill_(sd)
        self.temp[b:b + 1].fill_(T)
        self.n_out[b:b + 1].fill_(1)
        self.out[b, 0:1].copy_(Y)
        self.hist[b].zero_()
        if jt is not None:
            jt.append(time.perf_counter())
        # first draft from the prefill canvas (batched kernels on this position only)
        h = canvas.contiguous()
        rowwise_fp8_into(h, self.dh_x[:NC], self.dh_sx[:NC])
        self._fp8_gemm(self.dh_x[:NC], self.dh_sx[:NC], self.B_all[b * NC:(b + 1) * NC])
        # full arrays + runtime position offset (sliced pointers would change 16-byte alignment with b and make
        # Triton compile a new specialization at admission time)
        if jt is not None:
            jt.append(time.perf_counter())
        self.chain(1, self.tok_v, self.tau, self.temp, self.seed, self.one, d.w1_q, d.w1_s, d.w2t_q,
                   d.w2t_s, self.B_all, self.dlog, self.inv_scale, b0=b)
        if jt is not None:
            jt.append(time.perf_counter())
        self.seed[b] += 1
        if self.dl_ok:
            self.mchain.refresh(b, 1, self.dlog, self.temp, self.nact, False)
        self.n_host += 1
        self.nact.fill_(self.n_host)
        return (b, Y) if defer else (b, int(Y))

    @torch.no_grad()
    def remove(self, b: int, free: bool = True) -> int:
        """Free position b: its slot is released (free=False: returned to the caller, which frees it once the passes
        still in flight are done with it) and the last position's state moves into b."""
        last = self.n_host - 1
        slot = self.slot_host[b]
        if free:
            self.give(slot)
        self.slot_host[b] = self.slot_host[last]
        if b != last:
            for t in (self.slots, self.pos, self.tok_v, self.tau, self.seed, self.temp, self.out, self.n_out,
                      self.hist, self.rec, self.dlog, self.dl):
                t[b].copy_(t[last])
            self.B_all[b * NC:(b + 1) * NC].copy_(self.B_all[last * NC:(last + 1) * NC])
        self.n_host = last
        self.nact.fill_(last)
        return slot


# ---------------------------------------------------------------------------------------------- scheduler
@dataclass
class Req:
    prompt: list[int]
    max_new: int
    temperature: float = 1.0
    seed: int = 0
    push: object = None                  # callable(list[int]) for streaming
    toks: list = field(default_factory=list)
    taus: list = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event)
    finished: bool = False
    error: Exception | None = None
    t_admit: float = 0.0
    t_prefill: float = 0.0
    t_submit: float = 0.0
    y_pend: object = None                # pipelined join: Y in a pinned host tensor, emitted at the first drain
    t_in: object = None                  # (received, rendered, sent) perf_counter times in the HTTP process (trace)


class Scheduler:
    """Continuous batching loop on one thread: admit waiting requests between passes, replay the bucket's graph, drain
    per-pass records `depth` passes behind, retire finished requests (compacting batch positions).

    Async prefill (ZAYA_BPREFILL_ASYNC=1): a worker thread prefills waiting requests into reserved free slots on its own
    CUDA stream while the decode passes keep running; the loop only joins prefilled requests (sample Y, first draft)
    at the drained safe point."""

    def __init__(self, dec: BatchedDecoder):
        self.dec = dec
        self.q: list[Req] = []
        self.cv = threading.Condition()
        self.active: list[Req] = []          # batch position -> request
        self.stop = False
        self.error: Exception | None = None  # fatal: the engine cannot serve any more (_die)
        self.on_fatal = None
        self.pf_live: list[Req] = []         # requests being prefilled
        self.passes = 0
        self.pass_rows = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.async_pf = os.environ.get("ZAYA_BPREFILL_ASYNC", "1") == "1"
        self.ready: list = []                # (req, slot, logits, canvas) prefilled, waiting to join
        # ZAYA_BPREFILL_HOLD=r: hold decode while >= r x (active requests) wait for prefill (burst batching). Off by
        # default (inf): a held burst put every prefill on the critical path of the requests already decoding
        # (measured: same-container long-request time per pass -4..5% at c32/c128 with it off)
        self.pf_ratio = float(os.environ.get("ZAYA_BPREFILL_HOLD", "inf"))
        self.inflight = 0
        self.n_prefilled = 0
        self.pf_info = None
        self.slot_pend: list = []            # (event, slot): retired, still referenced by passes in flight
        # ZAYA_BOPLOG=1 (tests): every decode-stream operation in enqueue order -- ("join", req, slot), ("remove", b),
        # ("pass", NB) -- for a synchronous replay of the same schedule (batched_check stage `replay`)
        self.oplog = [] if os.environ.get("ZAYA_BOPLOG", "0") == "1" else None
        self.on_drain = None
        # ZAYA_BTRACE=1: timeline of passes (host issue time, bucket, active requests, GPU start/end by timing events),
        # prefills (host + prefill-stream GPU times), joins, retires and holds; read + reset by take_trace()
        self.trace = os.environ.get("ZAYA_BTRACE", "0") == "1"
        self.tr_lock = threading.Lock()
        self.tr_ref = None
        self._tr_new()
        if self.async_pf:
            import sys
            sys.setswitchinterval(0.0005)   # the prefill thread launches many kernels: keep the loop responsive
            self.pf_stream = torch.cuda.Stream(device=dec.dev)
            self.pf_thread = threading.Thread(target=self._prefill_loop, daemon=True)

    def _tr_new(self):
        self.tr = {"pass": [], "pf": [], "ev": []}

    def _tr_ev(self, *a):
        if self.trace:
            self.tr["ev"].append((time.perf_counter(),) + a)

    def take_trace(self) -> dict:
        """the timeline since the last call (host times: perf_counter s; GPU times: s on the same clock, from timing
        events relative to a reference event recorded when the decode stream was idle)"""
        if not self.trace or self.tr_ref is None:
            return {}
        with self.tr_lock:
            tr = self.tr
            self._tr_new()
        ref_ev, ref_t = self.tr_ref

        def gt(ev):
            ev.synchronize()
            return ref_t + ref_ev.elapsed_time(ev) / 1000.0
        out = {"pass": [], "pf": [], "ev": tr["ev"]}
        for t_h, NB, nact, e0, e1, h_ms in tr["pass"]:
            out["pass"].append((t_h, NB, nact, gt(e0), gt(e1), h_ms))
        for rid, n, slot, t0, t1, e0, e1, *x in tr["pf"]:
            out["pf"].append((rid, n, slot, t0, t1, gt(e0), gt(e1), *x))
        return out

    def start(self):
        if self.trace:
            import sys
            try:
                cpu_max = open("/sys/fs/cgroup/cpu.max").read().strip()
            except OSError:
                cpu_max = "?"
            print(f"[sched] cpus affinity {len(os.sched_getaffinity(0))} os {os.cpu_count()} cgroup cpu.max {cpu_max}",
                  file=sys.stderr, flush=True)
        self.thread.start()
        if self.async_pf:
            self.pf_thread.start()
        if os.environ.get("ZAYA_BWATCHDOG", "1") == "1":
            threading.Thread(target=self._watchdog, daemon=True).start()

    def _watchdog(self):
        """stall report: work pending but no decode pass and no prefill finished for 15 s -> scheduler state and every
        thread's stack to stderr (once per stall); after 120 s the engine is given up (_die: clients get an error;
        kernels compiled on a cold start, before any pass, take up to ~30 s)"""
        import faulthandler
        import sys
        last = (-1, -1)
        t_last = time.time()
        reported = False
        while not self.stop:
            time.sleep(1.0)
            cur = (self.passes, self.n_prefilled)
            busy = bool(self.active or self.q or self.ready or self.inflight)
            if cur != last or not busy:
                last, t_last, reported = cur, time.time(), False
                continue
            if time.time() - t_last > 15 and not reported:
                reported = True
                print(f"[watchdog] stall {time.time() - t_last:.0f} s: active {len(self.active)} "
                      f"(finished {sum(r.finished for r in self.active)}) q {len(self.q)} inflight {self.inflight} "
                      f"ready {len(self.ready)} n_host {self.dec.n_host} free_slots {len(self.dec.free_slots)} "
                      f"pending {self._pending()} passes {self.passes} prefill {self.pf_info}", file=sys.stderr,
                      flush=True)
                faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
                self._stall_probe()
            if time.time() - t_last > 120:
                self._die(TimeoutError("no decode pass or prefill finished for 120 s"))

    def _stall_probe(self):
        """device state behind a stall, read on a fresh non-blocking stream from a helper thread (the decode or
        prefill stream may be stuck) + nvidia-smi utilisation"""
        import subprocess
        import sys

        def rd():
            try:
                s = torch.cuda.Stream(device=self.dec.dev)
                with torch.cuda.stream(s):
                    vals = {k: getattr(self.dec, k)[:self.dec.bmax].to("cpu", non_blocking=True)
                            for k in ("pos", "slots", "tau", "n_out", "nact")}
                s.synchronize()
                print("[watchdog] device", {k: v.tolist() for k, v in vals.items()}, file=sys.stderr, flush=True)
            except Exception as e:  # noqa: BLE001
                print("[watchdog] device read failed", repr(e), file=sys.stderr, flush=True)
        th = threading.Thread(target=rd, daemon=True)
        th.start()
        th.join(timeout=10)
        if th.is_alive():
            print("[watchdog] device read blocked", file=sys.stderr, flush=True)
        print("[watchdog] host", {"slot_host": self.dec.slot_host[:self.dec.n_host],
                                  "ctx": [len(r.prompt) + len(r.toks) for r in self.active],
                                  "bucket": self.dec.bucket(max(len(self.active), 1))}, file=sys.stderr, flush=True)
        try:
            print("[watchdog] smi", subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,power.draw",
                                                    "--format=csv,noheader"], capture_output=True, text=True,
                                                   timeout=10).stdout.strip(), file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print("[watchdog] smi failed", repr(e), file=sys.stderr, flush=True)

    def submit(self, r: Req) -> Req:
        r.t_submit = time.time()
        # trace: ("submit", t, request, prompt len, parent received, rendered, sent to this process) (perf_counter)
        self._tr_ev("submit", time.perf_counter(), id(r), len(r.prompt), *(r.t_in or ()))
        with self.cv:
            if self.error is None:
                self.q.append(r)
                self.cv.notify_all()
                return r
        self._fail(r, self.error)
        return r

    def cancel(self, r: Req):
        """the client is gone: drop r if it is still queued, else let the loop retire it between two passes (being
        prefilled: its slot is freed instead of joining)"""
        with self.cv:
            i = next((i for i, x in enumerate(self.q) if x is r), None)
            if i is not None:
                self.q.pop(i)
            r.finished = True
        if i is not None:
            r.done.set()

    def _emit(self, r: Req, toks: list[int]):
        emit = []
        for t in toks:
            emit.append(t)
            if t in R.EOS_IDS or len(r.toks) + len(emit) >= r.max_new:
                r.finished = True
                break
        r.toks.extend(emit)
        if r.push and emit:
            r.push(emit)

    def _fail(self, r: Req, e: Exception):
        r.error = e
        r.finished = True
        r.done.set()

    def _die(self, e: Exception):
        """the engine cannot go on (any thread may find out): every request gets the error, later ones too (submit)"""
        with self.cv:
            first = self.error is None
            self.error = self.error or e
            self.stop = True
            reqs = list(self.active) + self.q + [x[0] for x in self.ready] + self.pf_live
            self.q, self.ready, self.pf_live = [], [], []
            self.cv.notify_all()
        for r in reqs:
            if r.finished and r.error is None:       # complete (or cancelled), it only waited to be retired
                r.done.set()
            else:
                self._fail(r, self.error)
        if first and self.on_fatal is not None:
            self.on_fatal(self.error)

    def _next_prefill(self) -> int:
        """queue index to prefill next (call with self.cv held): the shortest prompt unless the oldest request has
        waited longer than 2 s. A burst of arrivals then starts decoding the cheap prompts first instead of queueing
        them behind long prefills (outputs are unchanged)."""
        if time.time() - self.q[0].t_submit > 2.0:
            return 0
        return min(range(len(self.q)), key=lambda i: len(self.q[i].prompt))

    def _pick_group(self, single_chunk: bool = False):
        """next prefill group from the queue (call with self.cv held): the request _next_prefill picks plus more
        prompts of its router row-block class (Prefiller.run_many), in the same order, while they fit in MANY_ROWS
        rows. Prompts above 4096 tokens go alone. single_chunk: only when the picked prompt is a single chunk (a
        preemption point of a long prefill), else None. None too while its KV does not fit the pool: it waits for
        requests to finish, and nothing overtakes it."""
        dec = self.dec
        i0 = self._next_prefill()
        if single_chunk and dec.many_class(len(self.q[i0].prompt)) == 0:
            return None
        slot = dec.take(len(self.q[i0].prompt), self.q[i0].max_new)
        if slot is None:
            return None
        group, slots = [self.q.pop(i0)], [slot]
        rows = len(group[0].prompt) + 16
        cls = dec.many_class(len(group[0].prompt))
        if rows <= 4112 and cls:
            while (self.q and dec.free_slots
                   and dec.n_host + self.inflight + len(self.ready) + len(group) < dec.bmax):
                i = self._next_prefill()
                n2 = len(self.q[i].prompt) + 16
                if rows + n2 > MANY_ROWS or n2 > 4112 or dec.many_class(n2 - 16) != cls:
                    break
                slot = dec.take(n2 - 16, self.q[i].max_new)
                if slot is None:
                    break
                group.append(self.q.pop(i))
                slots.append(slot)
                rows += n2
        self.inflight += len(group)
        self.pf_live += group
        return group, slots

    def _can_prefill(self) -> bool:
        dec = self.dec
        return bool(self.q and dec.free_slots and dec.n_host + self.inflight + len(self.ready) < dec.bmax)

    @torch.no_grad()
    def _prefill_loop(self):
        pf_err = _moe_word(self.dec.prefiller.moe), torch.zeros(1, dtype=torch.int32, pin_memory=True)
        while not self.stop:
            with self.cv:
                while not self.stop and not self._can_prefill():
                    self.cv.wait(timeout=0.05)
                if self.stop:
                    return
                pick = self._pick_group()
                if pick is None:
                    self.cv.wait(timeout=0.05)
                    continue
            self._pf_do(pick[0], pick[1], pf_err)

    def _pf_preempt_point(self, pf_err):
        """between two chunks of a long prompt, prefill single-chunk prompts that are waiting
        (a short request arriving while a 13-21k prompt is prefilled no longer waits for all of its chunks)"""
        while not self.stop:
            with self.cv:
                if not self._can_prefill():
                    return
                pick = self._pick_group(single_chunk=True)
            if pick is None:
                return
            self._pf_do(pick[0], pick[1], pf_err)

    def _pf_do(self, group, slots, pf_err):
        """prefill one group on the prefill stream, wait for it, hand it to the decode loop (ready list)"""
        dec = self.dec
        try:
            for r in group:
                r.t_admit = time.time()
            self.pf_info = ([len(r.prompt) for r in group], slots)
            if self.trace:
                pe0, pe1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                pt0 = time.perf_counter()
                pc0 = time.thread_time()
                pe0.record(self.pf_stream)
            with torch.cuda.stream(self.pf_stream):
                if len(group) > 1:
                    res = dec.prefill_many([r.prompt for r in group], slots)
                elif dec.many_class(len(group[0].prompt)) == 0:      # more than one chunk
                    dec.check_len(len(group[0].prompt))
                    for x in dec.prefiller.run_gen(group[0].prompt, slots[0]):
                        if x is not None:
                            res = [x]
                            break
                        self._pf_preempt_point(pf_err)
                else:
                    res = [dec.prefill(group[0].prompt, slots[0])]
                pf_err[1].copy_(pf_err[0], non_blocking=True)      # the prefill MoE's timeout word, read after the sync
            if self.trace:
                pe1.record(self.pf_stream)
                pl1, pc1 = time.perf_counter(), time.thread_time()
            self.pf_stream.synchronize()
            _raise_timeouts({"prefill MoE": int(pf_err[1][0])})
            if self.trace:
                with self.tr_lock:
                    t1 = time.perf_counter()
                    for r, slot in zip(group, slots):
                        # + host launch end and this thread's CPU seconds while launching
                        self.tr["pf"].append((id(r), len(r.prompt), slot, pt0, t1, pe0, pe1, pl1, pc1 - pc0))
            with self.cv:
                for r, slot, (logits, canvas) in zip(group, slots, res):
                    r.t_prefill = time.time() - r.t_admit
                    self.n_prefilled += 1
                    if self.error is None:      # (else _die failed it already)
                        self.ready.append((r, slot, logits, canvas))
                self.inflight -= len(group)
                self.pf_live = [x for x in self.pf_live if not any(x is r for r in group)]
                self.cv.notify_all()
        except Exception as e:  # noqa: BLE001
            with self.cv:
                for slot in slots:
                    dec.give(slot)
                self.inflight -= len(group)
                self.pf_live = [x for x in self.pf_live if not any(x is r for r in group)]
                self.cv.notify_all()
            for r in group:
                self._fail(r, e)
            if not isinstance(e, (ValueError, torch.OutOfMemoryError)):
                # a kernel timeout (its error word stays set) or a CUDA error: no later prefill could succeed
                import traceback
                traceback.print_exc()
                self._die(e)

    def _pending(self) -> int:
        """requests that are being or can be prefilled now (call with self.cv held)"""
        free = self.dec.bmax - self.dec.n_host - self.inflight - len(self.ready)
        return min(len(self.q), max(free, 0), len(self.dec.free_slots)) + self.inflight + len(self.ready)

    def _defer_y(self, r: Req, y):
        """pipelined join: Y (device tensor) -> pinned host copy, emitted by the first drain that includes r"""
        yh = torch.empty(1, dtype=torch.int64, pin_memory=True)
        yh.copy_(y.view(1), non_blocking=True)
        r.y_pend = yh

    def _join_ready(self):
        dec = self.dec
        with self.cv:
            ready, self.ready = self.ready, []
        for r, slot, logits, canvas in ready:
            if r.finished:      # cancelled during its prefill
                with self.cv:
                    dec.give(slot)
                    self.cv.notify_all()
                r.done.set()
                continue
            try:
                # allocated on the prefill stream, read here on the decode stream: keep the blocks from being
                # reused by the next prefill before these reads ran
                logits.record_stream(torch.cuda.current_stream())
                canvas.record_stream(torch.cuda.current_stream())
                tj = time.perf_counter()
                if self.trace:
                    dec.jtrace = []
                b, y = dec.join(slot, len(r.prompt), logits, canvas, r.seed, r.temperature, defer=True)
                jst = dec.jtrace
                dec.jtrace = None
                if jst is not None:
                    jst.append(time.perf_counter())
                if self.oplog is not None:
                    self.oplog.append(("join", r, slot))
                self.active.append(r)
                self._defer_y(r, y)
                self._tr_ev("join", tj, id(r), len(r.prompt), jst)
            except Exception as e:  # noqa: BLE001
                with self.cv:
                    dec.give(slot)
                self._fail(r, e)

    def _admit_waiting(self):
        if self.async_pf:
            self._join_ready()
            return
        dec = self.dec
        while True:      # prefill + join enqueued behind the passes in flight (same stream: slot reuse is safe)
            with self.cv:
                if not self.q or dec.n_host >= dec.bmax or not dec.free_slots:
                    return
                slot = dec.take(len(self.q[0].prompt), self.q[0].max_new)
                if slot is None:
                    return
                r = self.q.pop(0)
            r.t_admit = time.time()
            try:
                dec.check_len(len(r.prompt))
                logits, canvas = dec.prefill(r.prompt, slot)
                b, y = dec.join(slot, len(r.prompt), logits, canvas, r.seed, r.temperature, defer=True)
                if self.oplog is not None:
                    self.oplog.append(("join", r, slot))
            except Exception as e:  # noqa: BLE001
                dec.give(slot)
                self._fail(r, e)
                continue
            self.active.append(r)
            self._defer_y(r, y)

    def _retire(self, defer: bool):
        """remove finished requests; defer=True (async prefill): passes in flight still write the slot, so it goes back
        to the free list only after an event behind them completes (_reclaim)"""
        dec = self.dec
        b = 0
        while b < len(self.active):
            r = self.active[b]
            if r.finished:
                last = len(self.active) - 1
                with self.cv:
                    slot = dec.remove(b, free=not defer)
                    if self.oplog is not None:
                        self.oplog.append(("remove", b))
                    if defer:
                        ev = torch.cuda.Event()
                        ev.record(torch.cuda.current_stream())
                        self.slot_pend.append((ev, slot))
                    self.cv.notify_all()
                self.active[b] = self.active[last]
                self.active.pop()
                r.done.set()
                self._tr_ev("retire", id(r), len(r.toks), len(r.taus))
                continue                       # position b now holds the moved request
            b += 1

    def _reclaim(self):
        if not self.slot_pend:
            return
        keep = [(ev, sl) for ev, sl in self.slot_pend if not ev.query()]
        freed = [sl for ev, sl in self.slot_pend if (ev, sl) not in keep]
        if freed:
            with self.cv:
                self.slot_pend = keep
                for sl in freed:
                    self.dec.give(sl)
                self.cv.notify_all()

    def _drain(self, rec, snap):
        for b, r in enumerate(snap):
            if r.y_pend is not None:        # pipelined join: Y before this pass's tokens
                y, r.y_pend = int(r.y_pend[0]), None
                self._emit(r, [y])
                if r.max_new <= 1:
                    r.finished = True
            if r.finished:
                continue
            tau = rec[b][1]
            r.taus.append(tau)
            self._emit(r, rec[b][2:2 + tau + 1])
        if self.on_drain is not None:      # engine/bproc.py: one message per pass to the HTTP process
            self.on_drain()

    def _loop(self):
        """decode loop; an exception fails every request (clients get an error instead of waiting forever)"""
        try:
            self._loop_body()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self._die(e)
        if self.error is not None:      # another thread stopped the loop: requests it was joining meanwhile
            self._die(self.error)

    @torch.no_grad()
    def _loop_body(self):
        """up to `depth` passes in flight at all times; retires and joins are enqueued on the decode stream behind them
        (no drain: the GPU only idles when there is nothing to decode). Y of a joined request is emitted when the first
        pass that includes it drains, and a retired request's slot goes back to the prefill thread only once the passes
        in flight are done with it."""
        dec = self.dec
        depth = dec.depth
        events = [torch.cuda.Event() for _ in range(depth)]
        snaps: list = [None] * depth
        stream = torch.cuda.current_stream()
        if self.trace:
            torch.cuda.synchronize()
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            self.tr_ref = (ev, time.perf_counter())
        torch.cuda.synchronize()
        base = int(dec.hctr.item())          # pass counter at loop start
        issued = done = 0
        while not self.stop:
            self._reclaim()
            if any(r.finished for r in self.active):
                self._retire(defer=self.async_pf)
            self._admit_waiting()
            if not self.active:
                if issued == done:
                    with self.cv:
                        if not self.q and not self.ready and not self.slot_pend:
                            self.cv.wait(timeout=0.05)
                        else:
                            self.cv.wait(timeout=0.002)
                    continue
            hold = False
            if self.async_pf and self.pf_ratio < 1e6:
                with self.cv:      # decode held for a prefill burst (ZAYA_BPREFILL_HOLD)
                    hold = not self.ready and self._pending() >= len(self.active) * self.pf_ratio
            if self.active and not hold and issued - done < depth:
                NB = dec.bucket(len(self.active))
                if self.trace:
                    t_h = time.perf_counter()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(stream)
                    dec.step(NB)
                    e1.record(stream)
                    with self.tr_lock:
                        self.tr["pass"].append((t_h, NB, len(self.active), e0, e1, 1000 * (time.perf_counter() - t_h)))
                else:
                    dec.step(NB)
                k = issued % depth
                if self.oplog is not None:
                    self.oplog.append(("pass", NB))
                events[k].record(stream)
                snaps[k] = list(self.active)
                issued += 1
                self.passes += 1
                self.pass_rows += len(self.active)
                continue
            if done < issued:
                k = done % depth
                events[k].synchronize()
                rows, err = _read_record(dec.hring, base + done, len(snaps[k]))
                if self.async_pf:      # (the prefill thread checks its own word after every prefill)
                    err.pop("prefill MoE")
                _raise_timeouts(err)
                self._drain(rows, snaps[k])
                snaps[k] = None
                done += 1
                continue
            if hold:
                th = time.perf_counter()
                with self.cv:
                    self.cv.wait(timeout=0.002)
                self._tr_ev("hold", th, len(self.active))


# ------------------------------------------------------------------------------------- pass records and error words
def _moe_word(moe):
    """error word of a one-launch grouped MoE (_bmoe_fdw_kernel): a stage-2 wait for its tile gives up after ~0.7 s
    instead of wedging the GPU and is counted here (never re-armed); the output is wrong from then on"""
    return moe.fdcnt[moe.fd_maxtp - 1:moe.fd_maxtp]


def _error_words(dec):
    """the timeout counters every pass's record carries: decode MoE, one-launch draft chain (step waits), prefill MoE
    (its prefills run ahead of the passes that use them)"""
    return [_moe_word(dec.moe), dec.chain.err, _moe_word(dec.prefiller.moe)]


def _read_record(hring, j: int, n: int):
    """host-ring slot of pass j: (records of its first n requests, {error word: count}); called after the pass's event
    completed (its record kernel fenced the slot before the sequence word)"""
    RING, W = hring.shape
    slot = hring[j % RING]
    t0 = time.perf_counter()
    while int(slot[W - 1]) != j + 1:      # visible once the event completed; bounded wait as a guard
        if time.perf_counter() - t0 > 5.0:
            raise RuntimeError(f"host ring slot of pass {j + 1} not written (word {int(slot[W - 1])})")
        time.sleep(1e-5)
    err = dict(zip(("decode MoE", "draft chain", "prefill MoE"), slot[W - 4:W - 1].tolist()))
    return slot[:n * 10].view(n, 10).tolist(), err


def _raise_timeouts(err: dict):
    """a timed-out wait makes the pass's output wrong: fail the requests instead of streaming wrong tokens"""
    for what, n in err.items():
        if n:
            raise RuntimeError(f"{what}: {n} counter wait(s) timed out; output would not be exact. Restart the server")


@torch.no_grad()
def generate_many(dec: BatchedDecoder, prompts: list[list[int]], max_new: int, seeds=None, temperature: float = 1.0):
    """Offline helper (tests): run all prompts through the scheduler concurrently. Returns [(tokens, taus)]."""
    sch = Scheduler(dec)
    reqs = [Req(p, max_new, temperature, (seeds[i] if seeds else i)) for i, p in enumerate(prompts)]
    for r in reqs:
        sch.q.append(r)
    sch.start()
    for r in reqs:
        r.done.wait()
    sch.stop = True
    sch.thread.join(timeout=10)
    if sch.async_pf:
        sch.pf_thread.join(timeout=10)
    for r in reqs:
        if r.error:
            raise r.error
    return [(r.toks[:max_new], r.taus) for r in reqs]


class BatchedServerEngine:
    """engine/server.py's Engine interface (render, metrics_text, run) on top of the batched scheduler."""

    def __init__(self, model_dir: str, bmax: int = 48, slot_len: int = 26624, max_out: int = 4096,
                 max_len: int = 40960, kv_positions: int = 0):
        import faulthandler
        import signal
        faulthandler.register(signal.SIGUSR1, all_threads=True)    # stack dump on demand (hang diagnosis)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        t = R.load_checkpoint(model_dir)
        self.m = R.ZayaRef(t, expert_mode="mxfp8", max_len=max_len)
        del t
        torch.cuda.empty_cache()
        self.dec = BatchedDecoder(self.m, bmax=bmax, slot_len=slot_len, max_out=max_out, kv_positions=kv_positions)
        self.dec.capture()
        self.dec.warmup_prefill()
        self.sched = Scheduler(self.dec)
        self.sched.start()
        self.lock = threading.Lock()
        self.counters = {"drafts": 0, "accepted": 0, "per_pos": [0] * R.NDRAFT, "gen_tokens": 0, "prompt_tokens": 0}
        self.verbose = os.environ.get("ZAYA_BATCHED_LOG", "1") == "1"

    @property
    def fatal(self) -> str | None:
        return repr(self.sched.error) if self.sched.error is not None else None

    def render(self, body: dict) -> list[int]:
        from .chat import render as render_chat
        t0 = time.time()
        ids = render_chat(self.tok, body["messages"], body.get("tools"), **(body.get("chat_template_kwargs") or {}))
        self.log(f"render {len(ids)} tok {1000 * (time.time() - t0):.1f} ms")
        return ids

    def log(self, msg: str):
        if self.verbose:
            print(f"[batched {time.time():.3f}] {msg}", flush=True)

    def metrics_text(self) -> str:
        c = self.counters
        lines = [f"vllm:spec_decode_num_drafts_total {c['drafts']}",
                 f"vllm:spec_decode_num_accepted_tokens_total {c['accepted']}",
                 f"vllm:generation_tokens_total {c['gen_tokens']}",
                 f"vllm:prompt_tokens_total {c['prompt_tokens']}",
                 f"zaya:batched_passes_total {self.sched.passes}",
                 f"zaya:batched_pass_requests_total {self.sched.pass_rows}"]
        lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {v}'
                  for i, v in enumerate(c["per_pos"])]
        return "\n".join(lines) + "\n"

    def fit(self, n_prompt: int, max_tokens: int | None) -> int:
        from .chat import fit_request
        return fit_request(n_prompt, max_tokens, self.dec.max_prompt, self.dec.max_out)

    def run(self, prompt: list[int], max_tokens: int, temperature: float, seed: int, push, cancel):
        t0 = time.time()
        r = self.sched.submit(Req(prompt, max_tokens, float(temperature), seed, push))
        cancel.attach(lambda: self.sched.cancel(r))
        r.done.wait()
        self.log(f"req {len(prompt)} tok: queue {r.t_admit - t0:.3f} s prefill {r.t_prefill:.3f} s "
                 f"total {time.time() - t0:.2f} s out {len(r.toks)}")
        if r.error:
            raise r.error
        toks, taus = r.toks[:max_tokens], r.taus
        with self.lock:
            c = self.counters
            c["prompt_tokens"] += len(prompt)
            c["gen_tokens"] += len(toks)
            c["drafts"] += len(taus)
            c["accepted"] += sum(taus)
            for tau in taus:
                for i in range(tau):
                    c["per_pos"][i] += 1
        return toks
