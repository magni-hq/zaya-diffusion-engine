"""Chunked prefill for the batched engine: writes K/V and CCA rings straight into a request's slot.

The prompt runs in chunks of C rows (the last chunk also carries the 16 canvas rows anchored at the last prompt token,
as ref.forward(prompt, 0, Lp - 1) does). Per layer: input norm (glue), qkv GEMM (router-fold columns appended),
prefill CCA (kernels/batched.py::_pcca_kernel, history from the slot's ring), causal attention over the slot's cache
(FlashInfer, bottom-right aligned causal mask), canvas attention (cache 0..A plus
the 16 canvas keys), o_proj, post-attention norm + router (glue), grouped MXFP8 MoE. Same model math as engine/ref.py
(the reference prefill), with the decode pass's kernels' roundings instead of the eager ones.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton

from . import ref as R
from .kernels import PDL
from .kernels import batched as KB
from .kernels import zfa2 as Z
from .kernels.bmoe_gluon import GluonGroupedMoE
from .kernels.brouter_gluon import brmlp_gl
from .kernels.glue import _resnorm_fold_kernel, _resnorm_moe_kernel
from .kernels.pmoe_gluon import PrefillMoE

MANY_ROWS = 8192        # most rows of a grouped prefill (run_many)


def fmha_host_plan(n: int, kv: int, heads: int, nbuckets: int, tile: int = 256):
    """FlashInfer's CUTLASS sm100 FMHA work plan (flashinfer/attention/blackwell/plan.cuh::plan_kernel) for one causal
    segment of n query rows over kv keys, computed on the host. Returns int32 CPU tensors (work_indptr [nbuckets + 1],
    qo_tile_indices, head_indices, batch_indices), the arrays plan_kernel writes when it runs as intended.

    Why not plan_kernel: with decode passes running on another stream, the prefill stream intermittently wedged at
    layer 0 of a chunk (where the plan is built: last finished stage pcca, 3/3 located hangs), and prefill outputs
    differed from the same prompt's solo run; with this host plan neither happened. plan_kernel
    (flashinfer 0.7.6) is launched with programmatic stream serialization but never executes griddepcontrol.wait,
    every thread re-reads the segment offsets from global memory to size its loops around __syncthreads, and its
    shared minimum warp_min_cost[0] is overwritten by warp 0 for the next tile with no barrier after the other warps'
    read of the previous result. A thread that reads a stale offset or a torn minimum gets different trip counts
    (barrier deadlock) or a plan whose two passes disagree (tiles skipped / doubled / uninitialised entries).

    The same items are placed longest-first over all heads (plan_kernel walks head by head, so
    the first heads' big tiles fill every bucket and later heads' big tiles stack on them: makespan 12,032 vs 8,192
    key-units at 8192 x 8192 causal, where 8,192 is one item's own cost). Every (q tile, head) item is still computed
    whole by one CTA, so only its placement changes, not the output."""
    import heapq
    nt = -(-n // tile)
    heap = [(0, b) for b in range(nbuckets)]        # (cost, bucket): min cost, ties to the lower bucket (CostIndex)
    per: list = [[] for _ in range(nbuckets)]
    items = [(kv - (nt - t - 1) * tile, t, h) for h in range(heads) for t in range(nt - 1, -1, -1)]
    items.sort(key=lambda x: -x[0])         # stable: equal costs keep plan_kernel's (head, tile) order
    for cost, t, h in items:
        c, b = heapq.heappop(heap)
        per[b].append((t, h))
        heapq.heappush(heap, (c + cost, b))
    indptr = [0]
    tiles: list = []
    hs: list = []
    for b in range(nbuckets):
        for t, h in per[b]:
            tiles.append(t)
            hs.append(h)
        indptr.append(len(tiles))
    i32 = torch.int32
    return (torch.tensor(indptr, dtype=i32), torch.tensor(tiles, dtype=i32), torch.tensor(hs, dtype=i32),
            torch.zeros(len(tiles), dtype=i32))


class PrefillGlue:
    """Norm and router launches of a prefill chunk (M rows, set per chunk) with their row buffers"""

    def __init__(self, mmax: int, pdl: bool, device):
        self.M, self.pdl = mmax, pdl
        self.h1 = torch.zeros(mmax, 256, dtype=torch.bfloat16, device=device)
        self.h2 = torch.zeros(mmax, 256, dtype=torch.bfloat16, device=device)
        self.inv_in = torch.zeros(mmax, dtype=torch.float32, device=device)
        self.rs = [torch.zeros(mmax, 256, dtype=torch.bfloat16, device=device) for _ in range(2)]

    def resnorm_moe(self, o_part, route, rw, res, sc, w, out):
        hs, hb, rs_, rb = sc
        _resnorm_moe_kernel[(self.M,)](o_part, route, rw, res, hs, hb, rs_, rb, w, out, self.inv_in, N=2048, KS=1,
                                       num_warps=16, PDL=self.pdl, launch_pdl=self.pdl)

    def resnorm_fold_router(self, l: int, lw, fold, o_full, p_full, res, xq, xs, route, rw, br: int):
        """post-attention residual + RMSNorm + MXFP8 MoE input + folded router down projection, then the router MLP on
        br-row blocks (router_br)"""
        rs_prev, rs_new = self.rs[(l + 1) % 2], self.rs[l % 2]
        eda = lw.r_states_scale is not None
        hs, hb, rs_, rb = lw.pa_scale
        _resnorm_fold_kernel[(self.M,)](o_full, o_full.stride(0), res, hs, hb, rs_, rb, lw.pa_norm, xq, xs, p_full,
                                        p_full.stride(0), self.inv_in, fold["c"], lw.r_down_b, rs_prev,
                                        lw.r_states_scale if eda else lw.r_down_b, rs_new, N=2048, HAS_EDA=eda,
                                        num_warps=8, PDL=self.pdl, launch_pdl=self.pdl)
        if self.M <= 2048:
            KB.router_fc1(rs_new, lw, self.h1, self.M, br=br)
            brmlp_gl(self.h1, lw, route, rw, self.M, pdl=False, sm32=br == 32)
        else:
            # long chunks: every 16-row program of the Gluon kernel stages all of fc2's weights (13k tokens +2% GPU
            # time). 64 output columns per program (32 rows normalized / read for 64 columns, half the programs): -19 /
            # -18% at 6k / 13k rows, +12% at 1.1k
            KB.router_fc1(rs_new, lw, self.h1, self.M, br=br, bo=64)
            KB.router_fc2_out(self.h1, lw, route, rw, self.h2, self.M, br=br, bo=64)


class Prefiller:
    def __init__(self, dec, chunk: int = 8192):
        """chunk: rows per pass over the layers (a 6k prompt 66 -> 34 ms with 8192 instead of 2048)"""
        self.dec = dec
        dev = dec.dev
        self.C = chunk
        M = chunk + 16
        H = R.H
        bf16 = dict(dtype=torch.bfloat16, device=dev)
        self.res = torch.zeros(M, H, dtype=torch.float32, device=dev)
        self.a_in = torch.zeros(M, H, **bf16)
        self.p_full = torch.zeros(M, 2048, **bf16)
        self.q = torch.zeros(M, 8, 128, **bf16)
        self.attn = torch.zeros(M, 8, 128, **bf16)
        self.o_full = torch.zeros(M, 2560, **bf16)
        self.xq = torch.zeros(M, H, dtype=torch.float8_e4m3fn, device=dev)
        self.xs = torch.zeros(M, H // 32, dtype=torch.uint8, device=dev)
        self.route = torch.zeros(M, dtype=torch.int32, device=dev)
        self.rw = torch.zeros(M, dtype=torch.float32, device=dev)
        self.hid = torch.zeros(M, H, **bf16)
        self.tok = torch.zeros(M, dtype=torch.int64, device=dev)      # grouped prefills: up to chunk + 16 rows
        self.glue = PrefillGlue(M, PDL, dev)
        # the decoder's grouped MoE (sharing its weight copies), both stages in one launch up to 1536 rows: per layer at
        # 800 / 1536 rows -10 / -25 us GPU vs the two-launch stages, one launch less (short prefills are host-bound)
        self.moe = GluonGroupedMoE(M, dev, fd_rows=(1, 1536))
        self.moe._shuf, self.moe._tile = dec.moe._shuf, dec.moe._tile
        # from 2048 rows the warp-specialized 128 x 128-tile prefill MoE (bitwise the same; shares o_part). CUDA-graph
        # time per layer, engine routes: 1.1k / 1.6k rows +40 / +8%, 2.1k / 2.6k / 3.1k / 3.6k / 4.1k -12 / -16 / -24 /
        # -30 / -32%
        self.pmoe_min = 2048
        self.pmoe = PrefillMoE(self.moe, M, dev)
        # the causal FA2 calls flashinfer would run unsplit (128-row tiles, >= ~2.4k rows) run its same device function
        # under another CTA schedule (kernels/zfa2.py: 64-row q tiles with the same 64-key tiles, longest dispatched
        # first, and flashinfer's key-split shapes of whole prompts; per-row math unchanged: bitwise)
        self._fa2_mod = None
        self._zfa2 = None
        q0 = torch.zeros(8, 8, 128, **bf16)
        k0 = torch.zeros(8, 2, 128, **bf16)
        try:
            self._zfa2 = Z.ZFA2(Z.fa2_args(q0, k0, k0), "64rev+s", dev)
        except Exception as ex:      # (no nvcc / build failure: flashinfer's own FA2 kernel, same outputs)
            print(f"zfa2 build failed, using flashinfer's FA2 kernel: {ex!r}"[:500], flush=True)
        self.scale = 128 ** -0.5
        self._plan = None
        self._host_plans: dict = {}
        self._wts: dict = {}

    def router_br(self, rows: int) -> int:
        """router MLP row block of a prefill of `rows` rows (its numerics: another MMA shape above 768 rows)"""
        return 16 if rows <= 768 else 32

    def set_pdl(self, on: bool):
        """programmatic dependent launches of the prefill's own kernels on/off (profiles: per-kernel times with PDL
        count the wait of early-launched kernels)"""
        on = bool(on)
        self.glue.pdl = on
        self.moe.pdl = on and PDL

    def _upload_plan(self, n: int, kv: int, heads: int, device):
        """segment offsets + FMHA work plan for (n, kv), computed on the host (fmha_host_plan: same arrays as
        FlashInfer's plan kernel, without its shared-memory race) and sent in one pinned async copy on the current
        stream. Host arrays are cached per shape (immutable, so a pending copy never sees them change)."""
        flat = self._host_plans.get((n, kv))
        if flat is None:
            nsm = torch.cuda.get_device_properties(device).multi_processor_count
            parts = [torch.tensor([0, n, 0, kv], dtype=torch.int32), *fmha_host_plan(n, kv, heads, nsm)]
            flat = (torch.cat(parts).pin_memory(), [p.numel() for p in parts])
            if len(self._host_plans) >= 512:
                self._host_plans.pop(next(iter(self._host_plans)))
            self._host_plans[(n, kv)] = flat
        host, sizes = flat
        dev = torch.empty(host.numel(), dtype=torch.int32, device=device)
        dev.copy_(host, non_blocking=True)
        seg, wi, qt, hd, bt = torch.split(dev, sizes)
        return seg[0:2], seg[2:4], (wi, qt, hd, bt)

    def _fa2(self, q, K, Vv, out, causal: bool):
        """flashinfer.single_prefill_with_kv_cache(q, K, Vv, causal, kv_layout="NHD", sm_scale) computed into out:
        the wrapper's module and arguments (bf16, head dim 128, no positional encoding / mask / soft cap)"""
        import flashinfer.prefill as FP
        if self._fa2_mod is None:
            backend = FP.determine_attention_backend(q.device, FP.PosEncodingMode.NONE.value, False, False, q.dtype,
                                                     K.dtype, head_dim_qk=q.shape[-1], head_dim_vo=Vv.shape[-1])
            mod = FP.get_single_prefill_module(backend, q.dtype, K.dtype, q.dtype, q.shape[-1], Vv.shape[-1],
                                               FP.PosEncodingMode.NONE.value, False, False, False, False)
            tmp = torch.empty(FP.SINGLE_KERNEL_TMP_SIZE, dtype=torch.uint8, device=q.device)
            self._fa2_mod = (mod, tmp, FP.MaskMode.CAUSAL.value, FP.MaskMode.NON_CAUSAL.value,
                             FP.TensorLayout["NHD"].value)
        mod, tmp, mc, mn, lay = self._fa2_mod
        z = self._zfa2
        if causal and z is not None:
            nc = z.plan(q.shape[0], K.shape[0], q.shape[1], K.shape[1])
            if nc is not None:
                z.mod.run(q, K, Vv, tmp, out, self.scale, z.cfg, nc)
                return out
        # tmp is reused by every call on this (prefill) stream, as the wrapper's fresh tmp would be by stream order
        mod.run(q, K, Vv, tmp, out, None, mc if causal else mn, lay, -1, None, None, 0.0, self.scale, None, None,
                None, 1.0, 1e4, None, None)
        return out

    def _attn(self, q, K, Vv, out):
        """causal attention q [n, 8, 128] over K / V [kv_len, 2, 128] (the cache up to the chunk's last row),
        bottom-right aligned, into out"""
        n, kv = q.shape[0], K.shape[0]
        if n * kv < 4096 * 8192:
            self._fa2(q, K, Vv, out, True)
            return
        # FlashInfer's CUTLASS sm100 FMHA (~2x FA2 at 6k x 13k, slower on small chunks). Segment offsets and the work
        # plan depend only on (n, kv): built once per chunk and reused by all 40 layers.
        from flashinfer.prefill import fmha_varlen
        if self._plan is None or self._plan[0] != (n, kv):
            self._plan = ((n, kv), *self._upload_plan(n, kv, q.shape[1], q.device))
        _, qs, ks, plan = self._plan
        fmha_varlen(q, K, Vv, qs, ks, plan_info=plan, max_qo_len=n, out=out, causal=True, sm_scale=self.scale)

    def _wt(self, l: int, fd):
        """(qkv, o_proj) weight views transposed for torch.mm (cached per layer: same storage and strides)"""
        w = self._wts.get(l)
        if w is None or w[0] is not fd["qkv"] or w[1] is not fd["o"]:
            w = self._wts[l] = (fd["qkv"], fd["o"], fd["qkv"].t(), fd["o"].t())
        return w[2], w[3]

    def _moe(self, lw, rows: int):
        mo = self.pmoe if rows >= self.pmoe_min else self.moe
        mo(self.xq, self.xs, self.route, lw.gate_up, lw.gate_up_s, lw.down, lw.down_s, rows)

    def _resnorm_moe(self, sc, w, out):
        self.glue.resnorm_moe(self.moe.o_part, self.route, self.rw, self.res, sc, w, out)

    def _cca(self, lw, gw, state, slot, p, q, s0: int, n: int, last: bool):
        """CCA of rows s0 .. s0 + n - 1 (last: and the 16 canvas rows, whose K / V go right after them in the slot:
        decode writes positions >= Lp before it reads them). state: the layer's rings and K / V of all slots. Returns
        the slot's K and V"""
        xr, vdr = state[0][slot], state[1][slot]
        K, V = (t.flatten(0, 1)[slot * self.dec.S:] for t in state[2:])
        e = s0 + n
        KB.pcca(p, xr, vdr, lw.dw_w, lw.dw_b, gw, lw.g_b, lw.temp, self.dec.inv_freq, q, K, V, K[e:e + 16], V[e:e + 16],
                s0, n, last)
        return K, V

    def _state(self, l: int):
        dec = self.dec
        return dec.xr[l], dec.vdr[l], dec.K[l], dec.Vc[l]

    @torch.no_grad()
    def run(self, prompt: list[int], slot: int):
        """Returns (logits of the last prompt row, fp32 [V]; canvas hidden bf16 [16, H])."""
        for res in self.run_gen(prompt, slot):
            if res is not None:
                return res

    @torch.no_grad()
    def run_gen(self, prompt: list[int], slot: int):
        """run() as a generator: yields None after every chunk but the last (a safe point: every chunk restarts from
        the slot's KV / rings, so another prompt can be prefilled into another slot in between), then the result"""
        dec, m, g = self.dec, self.dec.m, self.glue
        self._plan = None
        dec.xr[:, slot].zero_()
        dec.vdr[:, slot].zero_()
        Lp = len(prompt)
        dec.kv_vzero(slot, Lp)
        ptok = torch.tensor(prompt, dtype=torch.int64).pin_memory()
        logits = canvas = None
        for s0 in range(0, Lp, self.C):
            n = min(self.C, Lp - s0)
            last = s0 + n == Lp
            rows = n + (16 if last else 0)
            self.tok[:n].copy_(ptok[s0:s0 + n], non_blocking=True)
            g.M = rows
            KB.bembed(self.tok, m.embed, m.in_bias, m.in_scale, m.layers[0].in_norm, self.res, self.a_in, g.inv_in,
                      1, R.MASK_ID, ntok=n, rows=rows)
            # layer-invariant views of this chunk (same tensors as the per-layer slices: host work only)
            a_r, p_r, o_r = self.a_in[:rows], self.p_full[:rows], self.o_full[:rows]
            q_n, at_n, at_rv = self.q[:n], self.attn[:n], self.attn[:rows].view(rows, 1024)
            q_c, at_c = self.q[n:n + 16], self.attn[n:n + 16]
            br = self.router_br(rows)
            for l, lw in enumerate(m.layers):
                if l > 0:
                    self._resnorm_moe(m.layers[l - 1].pm_scale, lw.in_norm, self.a_in)
                fd = dec.fold[l]
                w_qkv, w_o = self._wt(l, fd)
                torch.mm(a_r, w_qkv, out=p_r)
                K, V = self._cca(lw, dec.gw[l], self._state(l), slot, self.p_full, self.q, s0, n, last)
                self._attn(q_n, K[:s0 + n], V[:s0 + n], at_n)
                if last:      # canvas rows: the whole cache + the 16 canvas keys
                    self._fa2(q_c, K[:s0 + n + 16], V[:s0 + n + 16], at_c, False)
                torch.mm(at_rv, w_o, out=o_r)
                g.resnorm_fold_router(l, lw, fd, self.o_full, self.p_full, self.res, self.xq, self.xs, self.route,
                                      self.rw, br)
                self._moe(lw, rows)
            if not last:
                yield None
            if last:
                self._resnorm_moe(m.layers[-1].pm_scale, m.final_norm, self.hid)
                logits = F.linear(self.hid[n - 1:n], m.embed).float()
                canvas = self.hid[n:n + 16].clone()
        yield logits, canvas

    @torch.no_grad()
    def run_many(self, prompts: list[list[int]], slots: list[int]):
        """Several short prompts in one pass over the layers (the prefill of a short prompt is host-bound: ~400
        kernel launches, 12-17 ms whatever its length). Row-wise kernels (embedding, GEMMs, norms, fold, router MLP,
        grouped MoE) run once on all rows; the CCA, the attention and the canvas attention run per prompt with exactly
        the shapes of its solo prefill. Each prompt is one chunk (+ its 16 canvas rows); all rows together <= MANY_ROWS.
        Every prompt's KV, rings, logits and canvas are bitwise those of run(prompt, slot) (batched_check stage
        `pfmany`). Returns [(logits, canvas)].

        The only row-count-dependent choice that changes numerics is the router MLP row block (router_br), so the group
        runs with its members' solo row block; all members must share it (BatchedDecoder.many_class)."""
        dec, m, g = self.dec, self.dec.m, self.glue
        self._plan = None
        ns = [len(p) for p in prompts]
        offs, M = [], 0
        for n in ns:
            offs.append(M)
            M += n + 16
        brs = {self.router_br(n + 16) for n in ns}
        assert M <= min(MANY_ROWS, self.C + 16) and len(brs) == 1 and max(ns) <= self.C, ns
        br = brs.pop()
        for s, p in zip(slots, prompts):
            dec.xr[:, s].zero_()
            dec.vdr[:, s].zero_()
            dec.kv_vzero(s, len(p))
        toks = []
        for p in prompts:
            toks += list(p) + [R.MASK_ID] * 16
        ptok = torch.tensor(toks, dtype=torch.int64).pin_memory()
        self.tok[:M].copy_(ptok, non_blocking=True)
        g.M = M
        KB.bembed(self.tok, m.embed, m.in_bias, m.in_scale, m.layers[0].in_norm, self.res, self.a_in, g.inv_in,
                  1, R.MASK_ID, ntok=M, rows=M)
        # per-prompt layer-invariant views (same tensors as the per-layer slices: host work only)
        views = [(n, slot, self.p_full[off:], self.q[off:], self.q[off:off + n], self.attn[off:off + n],
                  self.q[off + n:off + n + 16], self.attn[off + n:off + n + 16]) for n, off,
                 slot in zip(ns, offs, slots)]
        a_m, p_m, at_mv, o_m = self.a_in[:M], self.p_full[:M], self.attn[:M].view(M, 1024), self.o_full[:M]
        for l, lw in enumerate(m.layers):
            if l > 0:
                self._resnorm_moe(m.layers[l - 1].pm_scale, lw.in_norm, self.a_in)
            fd = dec.fold[l]
            w_qkv, w_o = self._wt(l, fd)
            torch.mm(a_m, w_qkv, out=p_m)
            state, gw = self._state(l), dec.gw[l]
            for n, slot, p_o, q_o, q_n, at_n, q_c, at_c in views:
                K, V = self._cca(lw, gw, state, slot, p_o, q_o, 0, n, True)
                self._attn(q_n, K[:n], V[:n], at_n)
                self._fa2(q_c, K[:n + 16], V[:n + 16], at_c, False)
            torch.mm(at_mv, w_o, out=o_m)
            g.resnorm_fold_router(l, lw, fd, self.o_full, self.p_full, self.res, self.xq, self.xs, self.route, self.rw,
                                  br)
            self._moe(lw, M)
        self._resnorm_moe(m.layers[-1].pm_scale, m.final_norm, self.hid)
        out = []
        for n, off in zip(ns, offs):
            out.append((F.linear(self.hid[off + n - 1:off + n], m.embed).float(), self.hid[off + n:off + n + 16].clone()))
        return out


class SinglePrefill:
    """The chunked prefill for the single-request engine (engine/fast.py): writes the model's own KV cache and CCA rings
    (engine/ref.py) as if they were the only slot of a batched decoder. One per model, shared by its decoders."""

    def __init__(self, m: R.ZayaRef, fold: list):
        self.dev, self.m, self.fold = m.dev, m, fold
        self.gw = [lw.g_w.to(torch.bfloat16).contiguous() for lw in m.layers]
        self.inv_freq = m.inv_freq.float().contiguous()
        self.xr, self.vdr, self.K, self.Vc = (t.unsqueeze(1) for t in (m.x_ring, m.vd_ring, m.k_cache, m.v_cache))
        self.moe = SimpleNamespace(_shuf={}, _tile={})      # the prefill MoE fills them with its weight copies
        self.S = m.max_len
        self.behind = 0
        self.prefiller = Prefiller(self)

    def kv_vzero(self, slot: int, Lp: int):
        """V rows behind the prompt that the request's passes can read before writing them (FastDecoder.start)"""
        self.Vc[:, slot, Lp:Lp + self.behind].zero_()

    def run(self, prompt: list[int], behind: int, stop=None):
        """(logits [1, V] fp32 of the last prompt row, canvas rows [16, H]); None if stop() turned true between chunks"""
        self.behind = behind
        for res in self.prefiller.run_gen(prompt, 0):
            if res is not None:
                return res
            if stop is not None and stop():
                return None

    def warm(self):
        """compile every kernel variant before the first request (the size classes of BatchedDecoder.warmup_prefill)"""
        C = self.prefiller.C
        seen, lens = set(), {5, 16, 33, 200, 600, C + 5, C + 16, 2 * C}
        for n in range(1, C + 1):
            rows = n + 16
            key = (max(triton.next_power_of_2(rows), 32), triton.next_power_of_2((rows + 31) // 32 + 16), rows <= 768)
            if key not in seen:
                seen.add(key)
                lens.add(n)
        for n in sorted(lens):
            self.run([2] * n, 256)
        torch.cuda.synchronize()


def single_prefill(m: R.ZayaRef, fold: list) -> SinglePrefill:
    """the model's SinglePrefill, built and warmed at the first call"""
    sp = getattr(m, "_single_prefill", None)
    if sp is None:
        sp = m._single_prefill = SinglePrefill(m, fold)
        sp.warm()
    return sp
