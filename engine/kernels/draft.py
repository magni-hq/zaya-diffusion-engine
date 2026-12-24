"""Markov draft chains of the single-request engine (7 sequential steps), CUDA-graph safe. SupersetMarkovChain is the
one the engine runs; MarkovChain (full W2 sweep per step) and LazyMarkovChain check it (modal_apps/fast_check.py).

Step i (spec 5.5): m = bf(W2^T . W1[prev]) (FP8 per-row, same scheme as the reference), l = bf(B_i + m),
l = bf(l / draft_temp_scale), cache l (fp32) as the draft logits verification uses, d_i ~ softmax(l / T) via
Gumbel-max (argmax if greedy), prev = d_i. Randomness: noise.py (ZAYA_DRAFT_NOISE: murmur3 of (seed, step, idx),
or philox tl.rand(seed, step * V + idx)); the seed is bumped every pass, so every graph replay draws fresh noise.
Draft numerics only affect acceptance, never the output distribution.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT
from .noise import draft_hash, draft_key, draft_lnexp_h, noise_id

BV = 256


@triton.jit
def _markov_tile_kernel(prev_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr, dlog_ptr, pmax_ptr, pidx_ptr, seed_ptr,
                        step, V, inv_scale, inv_t, tau_ptr, GREEDY: tl.constexpr, BV: tl.constexpr,
                        ROWSEL: tl.constexpr, KC: tl.constexpr, PDL: tl.constexpr, NOISE: tl.constexpr = 0):
    if PDL:
        gdc_wait()
    t = tl.program_id(0)
    if ROWSEL:   # b_ptr = draft-head logits of all 16 canvas rows; this step uses canvas row min(tau + 1 + step, 15)
        brow = tl.minimum(tl.load(tau_ptr) + 1 + step, 15).to(tl.int64)
        b_ptr = b_ptr + brow * V
    prev = tl.load(prev_ptr).to(tl.int64)
    sa = tl.load(w1s_ptr + prev)
    idx = t * BV + tl.arange(0, BV)
    vm = idx < V
    acc = tl.zeros([BV], tl.float32)
    for k0 in tl.static_range(0, 256, KC):
        k = k0 + tl.arange(0, KC)
        a = tl.load(w1q_ptr + prev * 256 + k).to(tl.float32)
        w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + k[None, :], mask=vm[:, None], other=0.0,
                    eviction_policy="evict_last").to(tl.float32)            # re-read by all 7 steps: keep in L2
        acc += tl.sum(w * a[None, :], 1)
    m = acc * sa * tl.load(w2s_ptr + idx, mask=vm, other=0.0)
    m = m.to(tl.bfloat16).to(tl.float32)
    l = (tl.load(b_ptr + idx, mask=vm, other=0.0).to(tl.float32) + m).to(tl.bfloat16).to(tl.float32)
    l = (l * inv_scale).to(tl.bfloat16).to(tl.float32)
    tl.store(dlog_ptr + idx, l, mask=vm, eviction_policy="evict_first")
    if GREEDY:
        sc = l
    else:
        seed = tl.load(seed_ptr)
        if NOISE == 1:
            gl = draft_lnexp_h(draft_hash(draft_key(seed, step), idx))
        else:
            u = tl.maximum(tl.rand(seed, step * V + idx), 1e-20)
            gl = tl.log(-tl.log(u))
        sc = l * inv_t - gl
    sc = tl.where(vm, sc, -float("inf"))
    best = tl.max(sc, 0)
    bi = tl.min(tl.where(sc == best, idx, 2147483647), 0)
    tl.store(pmax_ptr + t, best)
    tl.store(pidx_ptr + t, bi)
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _argmax_reduce_kernel(pmax_ptr, pidx_ptr, NT, out_ptr, out2_ptr, NTP: tl.constexpr, PDL: tl.constexpr):
    if PDL:
        gdc_wait()
    o = tl.arange(0, NTP)
    m = o < NT
    v = tl.load(pmax_ptr + o, mask=m, other=-float("inf"))
    i = tl.load(pidx_ptr + o, mask=m, other=2147483647)
    best = tl.max(v, 0)
    bi = tl.min(tl.where(v == best, i, 2147483647), 0).to(tl.int64)
    tl.store(out_ptr, bi)
    tl.store(out2_ptr, bi)
    if PDL:
        gdc_launch_dependents()


class MarkovChain:
    def __init__(self, V: int, device="cuda"):
        self.V = V
        self.bv = 128   # 0.143 -> 0.119 ms/pass on B200
        self.kc = 64
        self.warps = 4
        self.nt = triton.cdiv(V, self.bv)
        self.pmax = torch.empty(self.nt, dtype=torch.float32, device=device)
        self.pidx = torch.empty(self.nt, dtype=torch.int32, device=device)
        self.prev = torch.zeros(1, dtype=torch.int64, device=device)
        self.noise = noise_id()

    def run(self, Y, B, w1q, w1s, w2q, w2s, dlog, drafts_out, seed, inv_scale: float, temperature: float,
            tau=None):
        """Y int64 [1]; B bf16 [7, V]; dlog fp32 [7, V]; drafts_out int64 [7]; seed int64 [1] (device)."""
        greedy = temperature == 0.0
        inv_t = 0.0 if greedy else 1.0 / temperature
        self.prev.copy_(Y)
        nsteps = dlog.shape[0]
        for i in range(nsteps):
            _markov_tile_kernel[(self.nt,)](self.prev, w1q, w1s, w2q, w2s, B if tau is not None else B[i], dlog[i],
                                            self.pmax, self.pidx, seed, i, self.V, inv_scale, inv_t,
                                            tau if tau is not None else self.prev, GREEDY=greedy, BV=self.bv,
                                            ROWSEL=tau is not None, KC=self.kc, num_warps=self.warps, PDL=_PDL_DEFAULT,
                                            launch_pdl=_PDL_DEFAULT, NOISE=self.noise)
            _argmax_reduce_kernel[(1,)](self.pmax, self.pidx, self.nt, self.prev, drafts_out[i:i + 1],
                                        NTP=triton.next_power_of_2(self.nt), num_warps=4, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)


# ---------------------------------------------------------------------------------------------------------------
# Lazy exact chain. Per step only the vocab entries whose rigorous upper bound reaches a lower bound on the max are
# evaluated exactly (W2 rows read only for those); the full draft logits the verifier needs are produced afterwards
# by one batched kernel that reads W2 once. Both evaluate rows with the same helper (_mrow, same BVE/KC/num_warps),
# so the sampled draft is exactly the Gumbel-argmax of the logits the verifier sees.
#   bound:  |m_v| <= sa * ||a|| * s2_v * ||w2_v||  (Cauchy-Schwarz), widened for the bf16 roundings of m, B + m and
#           l * inv_scale (each <= 2^-8 relative) and fp32 slack.
# Slots (int64 [8]): slot[i] = (value, index) of step i's draft packed as order-preserving
# (float key << 32 | (INT32_MAX - idx)) for atomic_max (ties -> smallest index, as before).

_I64_MIN = -9223372036854775808


@triton.jit
def _pack(f, i):
    b = f.to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) & 0x7FFFFFFF)
    return (k.to(tl.int64) << 32) | (2147483647 - i).to(tl.int64)


@triton.jit
def _unpack_idx(p):
    return (2147483647 - (p & 0xFFFFFFFF)).to(tl.int64)


@triton.jit
def _unpack_val(p):
    k = (p >> 32).to(tl.int32)
    b = k ^ ((k >> 31) & 0x7FFFFFFF)
    return b.to(tl.float32, bitcast=True)


@triton.jit
def _mrow(w1q_ptr, w2q_ptr, w2s_ptr, prev, sa, idx, msk, KC: tl.constexpr):
    """m_v = bf(sa * s2_v * <w1q[prev], w2q[v]>) for the rows idx (masked rows are garbage)."""
    acc = tl.zeros(idx.shape, tl.float32)
    for k0 in tl.static_range(0, 256, KC):
        k = k0 + tl.arange(0, KC)
        a = tl.load(w1q_ptr + prev * 256 + k).to(tl.float32)
        w = tl.load(w2q_ptr + idx[:, None].to(tl.int64) * 256 + k[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(w * a[None, :], 1)
    m = acc * sa * tl.load(w2s_ptr + idx, mask=msk, other=0.0)
    return m.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _lazy_prev(slot_ptr, y_ptr, step):
    if step == 0:
        prev = tl.load(y_ptr).to(tl.int64)
    else:
        prev = _unpack_idx(tl.load(slot_ptr + step - 1))
    return prev


@triton.jit
def _gumbel(seed_ptr, step, V, idx, GREEDY: tl.constexpr, NOISE: tl.constexpr = 0):
    if GREEDY:
        g = tl.zeros(idx.shape, tl.float32)
    elif NOISE == 1:
        g = -draft_lnexp_h(draft_hash(draft_key(tl.load(seed_ptr), step), idx))
    else:
        u = tl.maximum(tl.rand(tl.load(seed_ptr), step * V + idx), 1e-20)
        g = -tl.log(-tl.log(u))
    return g


@triton.jit
def _ub(b_ptr, nrm_ptr, idx, vm, amax, g, inv_scale, inv_t, GREEDY: tl.constexpr):
    bv = tl.load(b_ptr + idx, mask=vm, other=0.0).to(tl.float32)
    M = amax * tl.load(nrm_ptr + idx, mask=vm, other=0.0)
    hi = inv_scale * (bv + M + 0.015625 * (tl.abs(bv) + M))
    if GREEDY:
        u = hi
    else:
        u = hi * inv_t + g
    return u + 1e-3 * tl.abs(u) + 1e-3


@triton.jit
def _exact_sc(b_ptr, idx, msk, m, g, inv_scale, inv_t, GREEDY: tl.constexpr):
    l = (tl.load(b_ptr + idx, mask=msk, other=0.0).to(tl.float32) + m).to(tl.bfloat16).to(tl.float32)
    l = (l * inv_scale).to(tl.bfloat16).to(tl.float32)
    if GREEDY:
        sc = l
    else:
        sc = l * inv_t + g
    return sc, l


@triton.jit
def _lazy_step_kernel(slot_ptr, y_ptr, tau_ptr, drafts_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, nrm_ptr, b_ptr,
                      seed_ptr, cnt_ptr, step, V, inv_scale, inv_t, GREEDY: tl.constexpr, BVE: tl.constexpr, KC: tl.constexpr,
                      COUNT: tl.constexpr, NSTEPS: tl.constexpr, PDL: tl.constexpr, NOISE: tl.constexpr = 0):
    """One chain step, one 128-entry tile per program: bound every entry, evaluate exactly the best-bound entry
    (tile-local lower bound L), then every entry whose bound reaches L; atomic_max the tile's exact best into
    slot[step]. Entries below L cannot beat the tile maximum, so the global max is exact."""
    if PDL:
        gdc_wait()
    t = tl.program_id(0)
    prev = _lazy_prev(slot_ptr, y_ptr, step)
    b_ptr = b_ptr + tl.minimum(tl.load(tau_ptr) + 1 + step, 15).to(tl.int64) * V
    kk = tl.arange(0, 256)
    a = tl.load(w1q_ptr + prev * 256 + kk).to(tl.float32)
    sa = tl.load(w1s_ptr + prev)
    amax = sa * tl.sqrt(tl.sum(a * a, 0)) * 1.0078125
    idx = t * BVE + tl.arange(0, BVE)
    vm = idx < V
    g = _gumbel(seed_ptr, step, V, idx, GREEDY, NOISE)
    ub = tl.where(vm, _ub(b_ptr, nrm_ptr, idx, vm, amax, g, inv_scale, inv_t, GREEDY), -float("inf"))
    ubest = tl.max(ub, 0)
    bi = tl.min(tl.where(ub == ubest, idx, 2147483647), 0)
    m1 = idx == bi
    sc1, _l1 = _exact_sc(b_ptr, idx, m1, _mrow(w1q_ptr, w2q_ptr, w2s_ptr, prev, sa, idx, m1, KC), g, inv_scale,
                         inv_t, GREEDY)
    L = tl.max(tl.where(m1, sc1, -float("inf")), 0)
    cand = vm & (ub >= L) & (idx != bi)
    nc = tl.sum(cand.to(tl.int32), 0)
    best = L
    bidx = bi
    if nc > 0:
        sc2, _l2 = _exact_sc(b_ptr, idx, cand, _mrow(w1q_ptr, w2q_ptr, w2s_ptr, prev, sa, idx, cand, KC), g,
                             inv_scale, inv_t, GREEDY)
        sc2 = tl.where(cand, sc2, -float("inf"))
        tb = tl.max(sc2, 0)
        ti = tl.min(tl.where(sc2 == tb, idx, 2147483647), 0)
        take = (tb > best) | ((tb == best) & (ti < bidx))
        best = tl.where(take, tb, best)
        bidx = tl.where(take, ti, bidx)
    tl.atomic_max(slot_ptr + step, _pack(best, bidx))
    if COUNT:
        tl.atomic_add(cnt_ptr + step, nc + 1)
    if t == 0:
        if step > 0:
            tl.store(drafts_ptr + step - 1, prev)
        if step + 1 < NSTEPS:
            tl.store(slot_ptr + step + 1, -9223372036854775807 - 1)
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _lazy_dlog_kernel(slot_ptr, y_ptr, tau_ptr, drafts_ptr, tok0_ptr, seed_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr,
                      b_ptr, dlog_ptr, V, inv_scale, NSTEPS: tl.constexpr, BVE: tl.constexpr, KC: tl.constexpr,
                      PDL: tl.constexpr):
    """Full draft logits of all steps; one program per W2 tile loops the steps (tile read from HBM once, then L1).
    Prevs come from drafts[] (published by the step kernels); program 0 also writes the last draft, tok_in[0] = Y,
    bumps the RNG seed (no step kernel is left to read it) and re-arms slot[0] (no program here reads it)."""
    if PDL:
        gdc_wait()
    t = tl.program_id(0)
    idx = t * BVE + tl.arange(0, BVE)
    vm = idx < V
    tau1 = tl.load(tau_ptr) + 1
    y = tl.load(y_ptr).to(tl.int64)
    for j in tl.static_range(NSTEPS):
        if j == 0:
            prev = y
        else:
            prev = tl.load(drafts_ptr + j - 1).to(tl.int64)
        bp = b_ptr + tl.minimum(tau1 + j, 15).to(tl.int64) * V
        sa = tl.load(w1s_ptr + prev)
        m = _mrow(w1q_ptr, w2q_ptr, w2s_ptr, prev, sa, idx, vm, KC)
        l = (tl.load(bp + idx, mask=vm, other=0.0).to(tl.float32) + m).to(tl.bfloat16).to(tl.float32)
        l = (l * inv_scale).to(tl.bfloat16).to(tl.float32)
        tl.store(dlog_ptr + j * V + idx, l, mask=vm, eviction_policy="evict_first")
    if t == 0:
        tl.store(drafts_ptr + NSTEPS - 1, _unpack_idx(tl.load(slot_ptr + NSTEPS - 1)))
        tl.store(tok0_ptr, y)
        tl.store(seed_ptr, tl.load(seed_ptr) + 1)
        tl.store(slot_ptr, -9223372036854775807 - 1)
    if PDL:
        gdc_launch_dependents()


class LazyMarkovChain:
    """Drop-in for MarkovChain.run(..., tau=...) (row-selected draft-head logits). One small launch per step + one
    batched logits launch, instead of 7 full W2 sweeps (+7 reductions) on the critical path."""

    def __init__(self, V: int, w2q, w2s, device="cuda"):
        self.V = V
        self.bve = 128
        self.kc = 64
        self.warps = 4
        self.count = True
        # per-row bound factor s2_v * ||w2_v|| (fp32; the kernel widens it)
        self.nrm = (w2s.float() * w2q.float().pow(2).sum(1).sqrt()).contiguous()
        self.slot = torch.full((8,), _I64_MIN, dtype=torch.int64, device=device)
        self.cnt = torch.zeros(8, dtype=torch.int32, device=device)
        self.prev = torch.zeros(1, dtype=torch.int64, device=device)
        self.noise = noise_id()

    def run(self, Y, B, w1q, w1s, w2q, w2s, dlog, drafts_out, seed, inv_scale: float, temperature: float, tau=None,
            tok_in=None):
        """Also writes tok_in[0] = Y (tok_in given: drafts_out should be tok_in[1:]) and bumps seed by 1."""
        assert tau is not None, "lazy chain needs row-selected draft-head logits"
        greedy = temperature == 0.0
        inv_t = 0.0 if greedy else 1.0 / temperature
        n = dlog.shape[0]
        nt = triton.cdiv(self.V, self.bve)
        for i in range(n):
            _lazy_step_kernel[(nt,)](self.slot, Y, tau, drafts_out, w1q, w1s, w2q, w2s, self.nrm, B, seed, self.cnt, i,
                                     self.V, inv_scale, inv_t, GREEDY=greedy, BVE=self.bve, KC=self.kc,
                                     COUNT=self.count, NSTEPS=n, num_warps=self.warps, PDL=_PDL_DEFAULT,
                                     launch_pdl=_PDL_DEFAULT, NOISE=self.noise)
        _lazy_dlog_kernel[(nt,)](self.slot, Y, tau, drafts_out, tok_in if tok_in is not None else self.prev, seed, w1q,
                                 w1s, w2q, w2s, B, dlog, self.V, inv_scale, NSTEPS=n, BVE=self.bve, KC=self.kc,
                                 num_warps=self.warps, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)


# ---------------------------------------------------------------------------------------------------------------
# Shared by the superset chain and its logits kernel: both go through _pmm (same [16, 256] x [256, 64] fp8 tl.dot, same
# num_warps) and _plval, with the chain's A row at the step's row index, so the logits a step compares are bit-identical
# to the logits the verifier gets.

PBN = 64        # rows per tensor-core tile (superset entries, logits)


@triton.jit
def _pmm(a16, w):
    """[16, 256] fp8 x [PBN, 256] fp8 -> [16, PBN] fp32. The only place chain logits are multiplied."""
    return tl.dot(a16, tl.trans(w))


@triton.jit
def _plval(acc, sa, s2, bv, inv_scale):
    m = ((acc * sa) * s2).to(tl.bfloat16).to(tl.float32)
    l = (bv + m).to(tl.bfloat16).to(tl.float32)
    return (l * inv_scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pdlog_kernel(tok_ptr, tau_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr, dlog_ptr, V, NT, inv_scale,
                  NSTEPS: tl.constexpr, BN: tl.constexpr, PDL: tl.constexpr, RMAX: tl.constexpr = 15):
    """Draft logits of all steps: prevs tok[0..NSTEPS-1] in rows 0..NSTEPS-1 of one [16, 256] A; each W2 tile read
    once."""
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    kk = tl.arange(0, 256)
    r16 = tl.arange(0, 16)
    rv = r16 < NSTEPS
    prevs = tl.minimum(tl.load(tok_ptr + r16, mask=rv, other=0), V - 1).to(tl.int64)
    a16 = tl.load(w1q_ptr + prevs[:, None] * 256 + kk[None, :], mask=rv[:, None], other=0.0)
    sa = tl.load(w1s_ptr + prevs, mask=rv, other=0.0)
    brow = tl.minimum(tl.load(tau_ptr) + 1 + r16, RMAX).to(tl.int64)
    for t in range(tl.program_id(0), NT, tl.num_programs(0)):
        rows = t * BN + tl.arange(0, BN)
        rm = rows < V
        w = tl.load(w2q_ptr + rows[:, None].to(tl.int64) * 256 + kk[None, :], mask=rm[:, None], other=0.0)
        acc = _pmm(a16, w)
        s2 = tl.load(w2s_ptr + rows, mask=rm, other=0.0)
        msk = rv[:, None] & rm[None, :]
        bv = tl.load(b_ptr + brow[:, None] * V + rows[None, :], mask=msk, other=0.0).to(tl.float32)
        l = _plval(acc, sa[:, None], s2[None, :], bv, inv_scale)
        tl.store(dlog_ptr + r16[:, None] * V + rows[None, :], l, mask=msk, eviction_policy="evict_first")


# ---------------------------------------------------------------------------------------------------------------
# Superset chain (the single engine's). At init, the exact range [mlo_v, mhi_v] of the Markov term m_v(t) over ALL
# previous tokens t is computed once (fp32 GEMM over the V x V table, widened for the kernel's roundings), so a bound
# on step i's score that holds for every prev exists before the chain starts. With the step's Gumbel noise and
# draft-head row known, S_i = {v : ub_i(v) >= max_u lb_i(u)} contains every possible draft of step i (~900 of 262k
# entries measured, max ~4.5k). The supersets are built on the side stream for all 56 (step, tau) pairs while the
# verifier runs (row = step + 1 + tau <= 14); each step kernel then evaluates its whole superset exactly, with the W2
# rows, noise and logits rows loaded before the PDL wait, so the critical path per step is: CTA partials -> prev -> W1
# row -> one [16, 256] x [256, 64] tensor-core tile per CTA -> partial. Same _pmm/_plval as the logits kernel
# (bit-identical).

SNPAIR = 64     # (step, tau) pairs, pair = step * 8 + tau (56 used)


@triton.jit
def _rowbound(bv, mx, mn, mab, inv_scale):
    """(hi, lo) of the step logit l = bf(bf(B + m) / 0.6) over m in [mn, mx] (|m| <= mab); 2^-6 covers the bf16
    roundings. Scores: ub = hi * inv_t + g + slack, lb = lo * inv_t + g - slack (see _sslack)."""
    w = 0.015625 * (tl.abs(bv) + mab)
    return inv_scale * (bv + mx + w), inv_scale * (bv + mn - w)


@triton.jit
def _sslack(x):
    return 1e-3 * tl.abs(x) + 1e-3


@triton.jit
def _sgumbel_kernel(g_ptr, seed_ptr, V, SUB: tl.constexpr, NOISE: tl.constexpr = 0):
    """Gumbel noise of the 7 steps. NOISE 1: g = -ln E of noise.py (the batched chain's noise: same draft for the
    same logits); 0 (old): steps 0-3 = philox(seed, v) outputs 0-3, steps 4-6 = philox(seed, V + v) 0-2.
    Needs only the seed, so it runs at the start of the pass, off the critical path."""
    idx = tl.program_id(0) * SUB + tl.arange(0, SUB)
    vm = idx < V
    sd = tl.load(seed_ptr)
    if NOISE == 1:
        for i in tl.static_range(7):
            tl.store(g_ptr + i * V + idx, -draft_lnexp_h(draft_hash(draft_key(sd, i), idx)), mask=vm)
    else:
        u0, u1, u2, u3 = tl.rand4x(sd, idx)
        u4, u5, u6, _u7 = tl.rand4x(sd, V + idx)
        tl.store(g_ptr + idx, -tl.log(-tl.log(tl.maximum(u0, 1e-20))), mask=vm)
        tl.store(g_ptr + V + idx, -tl.log(-tl.log(tl.maximum(u1, 1e-20))), mask=vm)
        tl.store(g_ptr + 2 * V + idx, -tl.log(-tl.log(tl.maximum(u2, 1e-20))), mask=vm)
        tl.store(g_ptr + 3 * V + idx, -tl.log(-tl.log(tl.maximum(u3, 1e-20))), mask=vm)
        tl.store(g_ptr + 4 * V + idx, -tl.log(-tl.log(tl.maximum(u4, 1e-20))), mask=vm)
        tl.store(g_ptr + 5 * V + idx, -tl.log(-tl.log(tl.maximum(u5, 1e-20))), mask=vm)
        tl.store(g_ptr + 6 * V + idx, -tl.log(-tl.log(tl.maximum(u6, 1e-20))), mask=vm)


@triton.jit
def _sprep_kernel(b_ptr, mhi_ptr, mlo_ptr, mab_ptr, g_ptr, llo_ptr, V, inv_scale, inv_t, GREEDY: tl.constexpr,
                  SUB: tl.constexpr, NIT: tl.constexpr, PDL: tl.constexpr = False):
    """Superset build, pass 1 of 3: a lower bound llo[pair] on every step score maximum, valid for any prev
    (pair = step * 8 + tau, draft-head row step + 1 + tau). Per draft-head row the CTA's entry with the largest lo
    is taken; its lb for each pair is a valid lower bound (relaxed atomic_max; -inf re-armed by the final kernel)."""
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    c = tl.program_id(0)
    r16 = tl.arange(0, 16)
    rv = (r16 >= 1) & (r16 <= 14)
    bestv = tl.full([16], -float("inf"), tl.float32)
    besti = tl.zeros([16], tl.int32)
    for it in range(NIT):
        idx = (c * NIT + it) * SUB + tl.arange(0, SUB)
        vm = idx < V
        mx = tl.load(mhi_ptr + idx, mask=vm, other=0.0)
        mn = tl.load(mlo_ptr + idx, mask=vm, other=0.0)
        ma = tl.load(mab_ptr + idx, mask=vm, other=0.0)
        m2 = rv[:, None] & vm[None, :]
        bv = tl.load(b_ptr + r16[:, None].to(tl.int64) * V + idx[None, :], mask=m2, other=0.0).to(tl.float32)
        _hi, lo = _rowbound(bv, mx[None, :], mn[None, :], ma[None, :], inv_scale)
        lo = tl.where(m2, lo, -float("inf"))
        tv = tl.max(lo, 1)
        ti = tl.min(tl.where(lo == tv[:, None], idx[None, :], 2147483647), 1)
        take = tv > bestv
        bestv = tl.where(take, tv, bestv)
        besti = tl.where(take, ti, besti)
    # pairs: p = i * 8 + tau -> row i + 1 + tau
    p = tl.arange(0, 64)
    pv = p < 56
    i_p = p // 8
    row = i_p + 1 + p % 8
    lov = tl.sum(tl.where(r16[None, :] == row[:, None], bestv[None, :], 0.0), 1)
    vix = tl.sum(tl.where(r16[None, :] == row[:, None], besti[None, :], 0), 1)
    if GREEDY:
        lb = lov
    else:
        lb = lov * inv_t + tl.load(g_ptr + i_p * V + vix, mask=pv, other=0.0)
    lb = lb - _sslack(lb)
    tl.atomic_max(llo_ptr + p, lb, mask=pv & (lov > -float("inf")), sem="relaxed")


@triton.jit
def _smask_kernel(b_ptr, mhi_ptr, mlo_ptr, mab_ptr, g_ptr, llo_ptr, cnt_ptr, uidx_ptr, ubits_ptr, V, inv_scale,
                  inv_t, GREEDY: tl.constexpr, SUB: tl.constexpr, NIT: tl.constexpr, PDL: tl.constexpr = False):
    """Pass 2: per entry the 56-bit mask of pairs whose ub reaches llo[pair] (each row's hi once, then one add +
    compare per pair); entries with any bit are compacted into (uidx, ubits), one relaxed atomic per tile."""
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    c = tl.program_id(0)
    for it in range(NIT):
        idx = (c * NIT + it) * SUB + tl.arange(0, SUB)
        vm = idx < V
        mx = tl.load(mhi_ptr + idx, mask=vm, other=0.0)
        mn = tl.load(mlo_ptr + idx, mask=vm, other=0.0)
        ma = tl.load(mab_ptr + idx, mask=vm, other=0.0)
        bits = tl.zeros([SUB], tl.int64)
        for r in tl.static_range(1, 15):
            bv = tl.load(b_ptr + r * V + idx, mask=vm, other=0.0).to(tl.float32)
            hi, _lo = _rowbound(bv, mx, mn, ma, inv_scale)
            for i in tl.static_range(7):
                if r - 1 - i >= 0 and r - 1 - i <= 7:
                    if GREEDY:
                        ub = hi
                    else:
                        ub = hi * inv_t + tl.load(g_ptr + i * V + idx, mask=vm, other=0.0)
                    ub = ub + _sslack(ub)
                    bits = bits | ((ub >= tl.load(llo_ptr + i * 8 + r - 1 - i)).to(tl.int64) << (i * 8 + r - 1 - i))
        anyb = (bits != 0) & vm
        ai = anyb.to(tl.int32)
        base = tl.atomic_add(cnt_ptr + 63, tl.sum(ai, 0), sem="relaxed")
        pos = base + tl.cumsum(ai, 0) - ai
        tl.store(uidx_ptr + pos, idx, mask=anyb)
        tl.store(ubits_ptr + pos, bits, mask=anyb)


@triton.jit
def _sexpand_kernel(cnt_ptr, uidx_ptr, ubits_ptr, lst_ptr, CAP, TE: tl.constexpr, PDL: tl.constexpr = False):
    """Pass 3: union entries -> per-pair lists (one relaxed atomic per pair and tile, slots by an in-tile scan)."""
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    c = tl.program_id(0)
    p = tl.arange(0, 64)
    nu = tl.load(cnt_ptr + 63)
    for t in range(c, tl.cdiv(nu, TE), tl.num_programs(0)):
        o = t * TE + tl.arange(0, TE)
        om = o < nu
        vi = tl.load(uidx_ptr + o, mask=om, other=0)
        bb = tl.load(ubits_ptr + o, mask=om, other=0)
        sel = (((bb[None, :] >> p[:, None].to(tl.int64)) & 1) != 0) & (p < 56)[:, None] & om[None, :]
        si = sel.to(tl.int32)
        npr = tl.sum(si, 1)
        base = tl.atomic_add(cnt_ptr + p, npr, mask=npr > 0, sem="relaxed")
        slot = base[:, None] + tl.cumsum(si, 1) - si
        tl.store(lst_ptr + p[:, None] * CAP + slot, vi[None, :] + p[:, None] * 0, mask=sel & (slot < CAP))


@triton.jit
def _smid(rows, rm, bv, gv, mhi_ptr, mlo_ptr, mab_ptr, inv_scale, inv_t, GREEDY: tl.constexpr):
    """Packed (prev-independent midpoint score, index) of a tile's entries: the midpoint of the step score's range
    over all prevs (_rowbound) plus the noise. Ranks guesses for speculation only (any guess set is exact)."""
    hi, lo = _rowbound(bv, tl.load(mhi_ptr + rows, mask=rm, other=0.0), tl.load(mlo_ptr + rows, mask=rm, other=0.0),
                       tl.load(mab_ptr + rows, mask=rm, other=0.0), inv_scale)
    key = 0.5 * (hi + lo)
    if not GREEDY:
        key = key * inv_t + gv
    return _pack(tl.where(rm, key, -float("inf")), rows.to(tl.int32))


@triton.jit
def _stopk(x, N: tl.constexpr, K: tl.constexpr):
    """First K of x [N] sorted descending (packed words)."""
    srt = tl.sort(x, descending=True)
    rr = tl.arange(0, N // K)
    return tl.max(tl.where((rr == 0)[:, None], tl.reshape(srt, (N // K, K)), -9223372036854775807), 0)


@triton.jit
def _sspec(a16g, sag, rows, rm, w, s2, bv, gv, inv_scale, inv_t, GREEDY: tl.constexpr):
    """Packed (score, index) tile maxima for 16 guessed prevs at once (rows of one MMA, same per-element result)."""
    l = _plval(_pmm(a16g, w), sag[:, None], s2[None, :], bv[None, :], inv_scale)
    if GREEDY:
        sc = l
    else:
        sc = l * inv_t + gv[None, :]
    sc = tl.where(rm[None, :], sc, -float("inf"))
    return tl.max(_pack(sc, rows.to(tl.int32)[None, :] + tl.zeros([16, 1], tl.int32)), 1)


@triton.jit
def _sbuild_kernel(b_ptr, mhi_ptr, mlo_ptr, mab_ptr, g_ptr, bslot_ptr, cnt_ptr, lst_ptr, tau_ptr, V, CAP, inv_scale,
                   inv_t, NCTA, GREEDY: tl.constexpr, SUB: tl.constexpr, NCP: tl.constexpr, PDL: tl.constexpr = False,
                   RMAX: tl.constexpr = 15):
    """The superset build in one launch, for this pass's tau only: 7 (step, tau) pairs, rows tau + 1 .. tau + 7,
    instead of all 56. One SUB-entry block per CTA (NCTA <= #SMs: all co-resident). The Markov ranges and the steps'
    noise are loaded before the PDL wait (they do not depend on the draft head); tau is taken from the verifier
    through a flag (vdone, set by its final kernel), not a graph edge, so this kernel can launch early behind the
    draft-head GEMM. Pass 1 (as _sprep_kernel: the block's best lower bound per step) is published as one packed word
    per (CTA, step) (low word 1 = valid; cleared by the chain's final CTA); every CTA polls all of them (a grid barrier
    and the max in one), then pass 2 (as _smask_kernel) on the same registers appends survivors to the step lists (one
    relaxed atomic per step and CTA, slots by an in-block scan). Same bounds and slack as the 56-pair kernels; the
    lists differ only in order (the chain's argmax is order-free: ties -> smallest index)."""
    c = tl.program_id(0)
    i8 = tl.arange(0, 8)
    iv = i8 < 7
    idx = c * SUB + tl.arange(0, SUB)
    vm = idx < V
    m2 = iv[:, None] & vm[None, :]
    mx = tl.load(mhi_ptr + idx, mask=vm, other=0.0)
    mn = tl.load(mlo_ptr + idx, mask=vm, other=0.0)
    ma = tl.load(mab_ptr + idx, mask=vm, other=0.0)
    if GREEDY:
        gt = tl.zeros([8, SUB], tl.float32)
    else:
        gt = tl.load(g_ptr + i8[:, None] * V + idx[None, :], mask=m2, other=0.0)
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    tau = tl.load(tau_ptr)
    rowi = tl.minimum(tau + 1 + i8, RMAX).to(tl.int64)
    pr = i8 * 8 + tau                      # pair of step i
    bv = tl.load(b_ptr + rowi[:, None] * V + idx[None, :], mask=m2, other=0.0).to(tl.float32)
    hi, lo = _rowbound(bv, mx[None, :], mn[None, :], ma[None, :], inv_scale)
    # ---- pass 1: lower bound on every step's score maximum (any prev), published per CTA
    lo = tl.where(m2, lo, -float("inf"))
    pk = tl.max(_pack(lo, idx[None, :] + i8[:, None] * 0), 1)
    tv = _unpack_val(pk)
    ti = _unpack_idx(pk)
    ok = iv & (tv > -float("inf"))
    if GREEDY:
        lb = tv
    else:
        lb = tv * inv_t + tl.load(g_ptr + i8 * V + ti, mask=ok, other=0.0)
    lb = tl.where(ok, lb - _sslack(lb), -float("inf"))
    lbk = lb.to(tl.int32, bitcast=True)
    lbk = lbk ^ ((lbk >> 31) & 0x7FFFFFFF)
    tl.store(bslot_ptr + c * 8 + i8, (lbk.to(tl.int64) << 32) | 1, cache_modifier=".cg")
    # pass-2 scores meanwhile (independent of the threshold)
    if GREEDY:
        ub = hi
    else:
        ub = hi * inv_t + gt
    ub = ub + _sslack(ub)
    # ---- all CTAs' bounds: poll until every word is published, threshold = max per step
    q = tl.arange(0, NCP)
    qm = (q < NCTA)[:, None] & (i8 < 8)[None, :]
    bp_ = bslot_ptr + q[:, None] * 8 + i8[None, :]
    wv = tl.load(bp_, mask=qm, other=1, volatile=True)
    nz = tl.sum(tl.sum(((wv & 0xFFFFFFFF) == 0).to(tl.int32), 1), 0)
    while nz > 0:
        wv = tl.load(bp_, mask=qm, other=1, volatile=True)
        nz = tl.sum(tl.sum(((wv & 0xFFFFFFFF) == 0).to(tl.int32), 1), 0)
    kmax = (tl.max(tl.where(qm, wv, -9223372036854775807), 0) >> 32).to(tl.int32)
    thr = (kmax ^ ((kmax >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    # ---- pass 2 + 3: entries whose ub reaches the threshold, appended to the step's list
    sel = (ub >= thr[:, None]) & m2
    si = sel.to(tl.int32)
    # ranks by 32-entry chunks: in-chunk scans (within a warp) + a scan of the chunk counts
    si3 = tl.reshape(si, (8, SUB // 32, 32))
    cc = tl.sum(si3, 2)                                     # [8, SUB / 32]
    npr = tl.sum(cc, 1)
    if tl.max(npr, 0) > 0:
        pb = tl.atomic_add(cnt_ptr + pr, npr, mask=npr > 0, sem="relaxed")
        cpre = tl.cumsum(cc, 1) - cc
        rk = tl.cumsum(si3, 2) - si3
        slot = tl.reshape(pb[:, None, None] + cpre[:, :, None] + rk, (8, SUB))
        tl.store(lst_ptr + pr[:, None].to(tl.int64) * CAP + slot, idx[None, :] + i8[:, None] * 0,
                 mask=sel & (slot < CAP))


@triton.jit
def _stile(lp, n, t, full, V, BN: tl.constexpr):
    """Rows (and validity) of tile t of a (step, tau) superset list."""
    o = t * BN + tl.arange(0, BN)
    if full:
        rows = o.to(tl.int64)
        rm = o < V
    else:
        rm = o < n
        rows = tl.load(lp + o, mask=rm, other=0).to(tl.int64)
    return rows, rm


@triton.jit
def _maxsum(a, na, b, nb):
    return tl.maximum(a, b), na + nb


@triton.jit
def _spoll(slot_ptr, G, GP: tl.constexpr):
    """Spin until all G slots of a step are published (non-zero low word), return their max (packed)."""
    q = tl.arange(0, GP)
    qm = q < G
    # masked lanes: the smallest "published" word (low word 1); max and the unpublished count in one reduction
    v = tl.load(slot_ptr + q, mask=qm, other=-9223372036854775807, volatile=True)
    mx, nz = tl.reduce((v, ((v & 0xFFFFFFFF) == 0).to(tl.int32)), 0, _maxsum)
    while nz > 0:
        v = tl.load(slot_ptr + q, mask=qm, other=-9223372036854775807, volatile=True)
        mx, nz = tl.reduce((v, ((v & 0xFFFFFFFF) == 0).to(tl.int32)), 0, _maxsum)
    return mx


@triton.jit
def _sld(lp, n, t, full, V, w2q_ptr, w2s_ptr, bp, gp_, BN: tl.constexpr, GREEDY: tl.constexpr):
    """Everything of tile t that does not depend on prev: rows, mask, W2 rows, scales, logits row, noise."""
    rows, rm = _stile(lp, n, t, full, V, BN)
    w = tl.load(w2q_ptr + rows[:, None] * 256 + tl.arange(0, 256)[None, :], mask=rm[:, None], other=0.0)
    s2 = tl.load(w2s_ptr + rows, mask=rm, other=0.0)
    bv = tl.load(bp + rows, mask=rm, other=0.0).to(tl.float32)
    if GREEDY:
        gv = tl.zeros([BN], tl.float32)
    else:
        gv = tl.load(gp_ + rows, mask=rm, other=0.0)
    return rows, rm, w, s2, bv, gv


@triton.jit
def _sevp(a16, sa, step, rows, rm, w, s2, bv, gv, inv_scale, inv_t, GREEDY: tl.constexpr):
    """Packed (score, index) max of a preloaded tile: one reduction (ties -> smallest index, as _pack orders)."""
    r16 = tl.arange(0, 16)
    acc = tl.sum(tl.where((r16 == step)[:, None], _pmm(a16, w), 0.0), 0)
    l = _plval(acc, sa, s2, bv, inv_scale)
    if GREEDY:
        sc = l
    else:
        sc = l * inv_t + gv
    sc = tl.where(rm, sc, -float("inf"))
    return tl.max(_pack(sc, rows.to(tl.int32)), 0)


@triton.jit
def _schain_kernel(slot_ptr, y_ptr, tau_ptr, tok_ptr, seed_ptr, tausv_ptr, w1q_ptr, w1s_ptr, w2q_ptr, w2s_ptr, b_ptr,
                   g_ptr, lst_ptr, cnt_ptr, llo_ptr, V, G, inv_scale, inv_t, CAP, GREEDY: tl.constexpr,
                   GP: tl.constexpr, BN: tl.constexpr, NSTEPS: tl.constexpr, NRESET: tl.constexpr, PDL: tl.constexpr,
                   NBS: tl.constexpr = 0, bslot_ptr=None, SPT: tl.constexpr = 4, gs_ptr=None, mhi_ptr=None,
                   mlo_ptr=None, mab_ptr=None,
                   RMAX: tl.constexpr = 15):
    """The whole 7-step chain in one launch: CTAs [step * G, step * G + G) evaluate step `step`'s superset (G tiles in
    flight, W2 rows / logits row / noise loaded up front), then wait for step - 1's G published partials (packed
    (score, index) words, one relaxed atomic exchange each, polled from L2) instead of a kernel boundary. CTA
    NSTEPS * G finishes the chain (last draft, seed bump, saved tau, re-armed builders and slots). Same _pmm/_plval
    tile evaluation as the per-step kernels and _pdlog_kernel (bit-identical scores). All CTAs are co-resident
    (<= 7 G + 1 small CTAs) and dispatched in index order, so the spin waits cannot deadlock."""
    c = tl.program_id(0)
    step = c // G
    j = c - step * G
    if step == NSTEPS:      # finisher
        fin = _spoll(slot_ptr + (NSTEPS - 1) * GP, G, GP)
        tl.store(tok_ptr + NSTEPS, _unpack_idx(fin))
        tl.store(seed_ptr, tl.load(seed_ptr) + 1)
        tl.store(tausv_ptr, tl.load(tau_ptr))
        qr = tl.arange(0, NRESET)
        tl.store(cnt_ptr + qr, tl.zeros([NRESET], tl.int32))
        tl.store(llo_ptr + qr, tl.full([NRESET], -float("inf"), tl.float32))
        qs = tl.arange(0, GP)
        for s in range(NSTEPS):    # every reader of these slots has published its own (so has read them)
            tl.store(slot_ptr + s * GP + qs, tl.zeros([GP], tl.int64))
        # guess candidates (read by the next step's CTAs, which have all published)
        qg = tl.arange(0, GP * SPT)
        for s in range(NSTEPS):
            tl.store(gs_ptr + s * GP * SPT + qg, tl.zeros([GP * SPT], tl.int64))
        if NBS > 0:                # the fused build's pass-1 words (that kernel has completed)
            qb = tl.arange(0, NBS)
            tl.store(bslot_ptr + qb, tl.zeros([NBS], tl.int64))
    else:
        kk = tl.arange(0, 256)
        r16 = tl.arange(0, 16)
        if PDL:      # the superset lists (and, with the fused build, tau) come from the preceding kernel
            gdc_wait()
            gdc_launch_dependents()
        tau = tl.load(tau_ptr)
        bp = b_ptr + tl.minimum(tau + 1 + step, RMAX).to(tl.int64) * V
        gp_ = g_ptr + step * V
        pair = (step * 8 + tau).to(tl.int64)
        lp = lst_ptr + pair * CAP
        n = tl.load(cnt_ptr + pair)
        full = n > CAP
        ntile = tl.where(full, tl.cdiv(V, BN), tl.cdiv(n, BN))
        rows, rm, w, s2, bv, gv = _sld(lp, n, j, full, V, w2q_ptr, w2s_ptr, bp, gp_, BN, GREEDY)
        # a second tile in registers (supersets up to 2 G tiles need no load after the wait)
        rows2, rm2, w_2, s22, bv2, gv2 = _sld(lp, n, j + G, full, V, w2q_ptr, w2s_ptr, bp, gp_, BN, GREEDY)
        # later tiles of this CTA's share: W2 rows into L2 while waiting
        for t in range(j + 2 * G, ntile, G):
            r2, m2 = _stile(lp, n, t, full, V, BN)
            tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l",
                                      [w2q_ptr + r2[:, None] * 256 + (tl.arange(0, 2) * 128)[None, :]],
                                      dtype=tl.int32, is_pure=False, pack=1)
        # this step's prev is in step - 1's superset: warm L2 with the W1 rows it may load
        if step > 0:
            lpp = lst_ptr + (pair - 8) * CAP
            np_ = tl.load(cnt_ptr + pair - 8)
            fp = np_ > CAP
            ntp = tl.where(fp, 0, tl.cdiv(np_, BN))
            for t in range(j, ntp, G):
                r1, m1 = _stile(lpp, np_, t, fp, V, BN)
                tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l",
                                          [w1q_ptr + r1[:, None] * 256 + (tl.arange(0, 2) * 128)[None, :]],
                                          dtype=tl.int32, is_pure=False, pack=1)
                tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [w1s_ptr + r1],
                                          dtype=tl.int32, is_pure=False, pack=1)
        # speculation: publish this tile's top midpoint candidates (the next step's guesses), then
        # evaluate this tile for the 16 best guesses of the previous step's draft, before it is known
        if (step < NSTEPS - 1) & (step + 1 >= 2):
            cand = _smid(rows, rm, bv, gv, mhi_ptr, mlo_ptr, mab_ptr, inv_scale, inv_t, GREEDY)
            cand2 = _smid(rows2, rm2, bv2, gv2, mhi_ptr, mlo_ptr, mab_ptr, inv_scale, inv_t, GREEDY)
            cand = tl.reshape(tl.join(cand, cand2), (2 * BN,))
            ct = _stopk(cand, 2 * BN, SPT)
            tl.store(gs_ptr + (step * GP + j) * SPT + tl.arange(0, SPT), ct, cache_modifier=".cg")
        if step >= 2:
            q4 = tl.arange(0, GP * SPT)
            qm = q4 < G * SPT
            gq = gs_ptr + (step - 1) * GP * SPT + q4
            gw_ = tl.load(gq, mask=qm, other=-9223372036854775807, volatile=True)
            nz = tl.sum((gw_ == 0).to(tl.int32), 0)
            while nz > 0:
                gw_ = tl.load(gq, mask=qm, other=-9223372036854775807, volatile=True)
                nz = tl.sum((gw_ == 0).to(tl.int32), 0)
            gp16 = _stopk(gw_, GP * SPT, 16)
            gidx = _unpack_idx(gp16)
            gok = _unpack_val(gp16) > -float("inf")
            a16g = tl.load(w1q_ptr + gidx[:, None] * 256 + kk[None, :], mask=gok[:, None], other=0.0)
            sag = tl.load(w1s_ptr + gidx, mask=gok, other=0.0)
            spec = _sspec(a16g, sag, rows, rm, w, s2, bv, gv, inv_scale, inv_t, GREEDY)
            spec = tl.maximum(spec, _sspec(a16g, sag, rows2, rm2, w_2, s22, bv2, gv2, inv_scale, inv_t,
                                           GREEDY))
        else:
            gidx = tl.zeros([16], tl.int64) - 1
            gok = gidx > 0
            spec = tl.zeros([16], tl.int64)
        # ---- prev = draft of step - 1
        if step == 0:
            prev = tl.load(y_ptr).to(tl.int64)
        else:
            prev = _unpack_idx(_spoll(slot_ptr + (step - 1) * GP, G, GP))
        if j == 0:
            tl.store(tok_ptr + step, prev)
        prev = tl.minimum(prev, V - 1)
        sbest = tl.full([], -9223372036854775807, tl.int64)
        # one reduction: the hit guess's partial, or the sentinel
        sbest = tl.max(tl.where(gok & (gidx == prev), spec, -9223372036854775807), 0)
        hit = sbest != -9223372036854775807
        if hit:
            best = sbest
        else:
            a16 = tl.load(w1q_ptr + prev * 256 + r16[:, None] * 0 + kk[None, :], mask=(r16 == step)[:, None],
                          other=0.0)
            sa = tl.load(w1s_ptr + prev)
            best = _sevp(a16, sa, step, rows, rm, w, s2, bv, gv, inv_scale, inv_t, GREEDY)
            if j + G < ntile:
                best = tl.maximum(best, _sevp(a16, sa, step, rows2, rm2, w_2, s22, bv2, gv2, inv_scale, inv_t,
                                              GREEDY))
        for t in range(j + 2 * G, ntile, G):    # supersets larger than 2 G tiles
            a16 = tl.load(w1q_ptr + prev * 256 + r16[:, None] * 0 + kk[None, :], mask=(r16 == step)[:, None],
                          other=0.0)
            sa = tl.load(w1s_ptr + prev)
            rows, rm, w, s2, bv, gv = _sld(lp, n, t, full, V, w2q_ptr, w2s_ptr, bp, gp_, BN, GREEDY)
            best = tl.maximum(best, _sevp(a16, sa, step, rows, rm, w, s2, bv, gv, inv_scale, inv_t, GREEDY))
        tl.atomic_xchg(slot_ptr + step * GP + j, best, sem="relaxed")


def markov_ranges(w1q, w1s, w2q, w2s, chunk: int = 2048):
    """Per vocab entry v: rigorous [mlo_v, mhi_v] containing the chain's m_v(t) = bf(s1_t s2_v <w1q_t, w2q_v>) for
    every token t, and mab_v = max(|mlo_v|, |mhi_v|). fp32 GEMM (no TF32) over all t, then widened by 2^-7 relative
    (bf16 rounding of m) + 4e-3 * max_t A_t * nrm_v (accumulation error of any order/precision of the fp8 dot)."""
    V = w2q.shape[0]
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        W2f = (w2q.float() * w2s.float()[:, None]).contiguous()
        mhi = torch.full((V,), -float("inf"), dtype=torch.float32, device=w2q.device)
        mlo = torch.full((V,), float("inf"), dtype=torch.float32, device=w2q.device)
        amax = 0.0
        for i in range(0, w1q.shape[0], chunk):
            a = w1q[i:i + chunk].float() * w1s[i:i + chunk].float()[:, None]
            amax = max(amax, float(a.pow(2).sum(1).sqrt().max()))
            blk = a @ W2f.t()
            mhi = torch.maximum(mhi, blk.max(0).values)
            mlo = torch.minimum(mlo, blk.min(0).values)
            del blk
        nrm = W2f.double().pow(2).sum(1).sqrt()
        slack = (4e-3 * amax) * nrm
        mhi = (mhi.double() + 2 ** -7 * mhi.double().abs() + slack).float()
        mlo = (mlo.double() - 2 ** -7 * mlo.double().abs() - slack).float()
        mab = torch.maximum(mhi.abs(), mlo.abs())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return mhi.contiguous(), mlo.contiguous(), mab.contiguous()


class SupersetMarkovChain:
    """The single engine's draft chain: gumbel() early (needs only the seed), prep() builds the supersets on the side
    stream, run() is the critical path (writes tok_in[0..7] = Y, d1..d7, bumps the seed), the draft logits inline or
    deferred to the start of the next pass (logits_deferred)."""

    def __init__(self, V: int, w1q, w1s, w2q, w2s, device="cuda", rmax: int = 15):
        self.V = V
        self.rmax = rmax          # last canvas row with draft-head logits (later steps read it again)
        i32, i64 = dict(dtype=torch.int32, device=device), dict(dtype=torch.int64, device=device)
        self.nt = triton.cdiv(V, PBN)
        self.noise = noise_id()
        self.G = torch.zeros(7, V, dtype=torch.float32, device=device)     # Gumbel noise of the 7 steps
        self.tau_sv = torch.zeros(1, **i64)                                # tau of the pass that made the drafts
        self.mhi, self.mlo, self.mab = markov_ranges(w1q, w1s, w2q, w2s)
        # superset lists per (step, tau) pair, as long as the vocabulary: they never overflow
        self.cap = V
        self.cnt = torch.zeros(SNPAIR, **i32)
        self.lst = torch.zeros(SNPAIR, self.cap, **i32)
        # three-kernel build of all pairs (first draft of a request, tau not needed): best lower bound per pair, union
        self.llo = torch.full((SNPAIR,), -float("inf"), dtype=torch.float32, device=device)
        self.uidx = torch.zeros(V, **i32)
        self.ubits = torch.zeros(V, **i64)
        # one-launch build: blocks of 2048 entries; one CTA per SM at most, whatever its register use: all CTAs
        # co-resident, since each polls the words of all others
        self.fncta = triton.cdiv(V, 2048)
        nsm = torch.cuda.get_device_properties(device).multi_processor_count
        assert self.fncta <= nsm, "superset build: more CTAs than SMs"
        self.bslot = torch.zeros(triton.next_power_of_2(self.fncta), 8, **i64)     # pass-1 words (0 = not yet)
        # chain: 32 CTAs per step, their published partials and guess candidates (4 per CTA)
        self.g = 32
        self.slots = torch.zeros(8, self.g, **i64)
        self.gslot = torch.zeros(8, self.g, 4, **i64)

    def _logits(self, B_all, tau, w1q, w1s, w2q, w2s, dlog, tok_in, inv_scale, pdl):
        _pdlog_kernel[(min(64, self.nt),)](tok_in, tau, w1q, w1s, w2q, w2s, B_all, dlog, self.V, self.nt, inv_scale,
                                           NSTEPS=dlog.shape[0], BN=PBN, PDL=pdl, RMAX=self.rmax, launch_pdl=pdl,
                                           num_warps=4)

    def logits_deferred(self, B_all, w1q, w1s, w2q, w2s, dlog, tok_in, inv_scale: float):
        """Draft logits of the drafts in tok_in (B_all and tau of the pass that drafted them)."""
        self._logits(B_all, self.tau_sv, w1q, w1s, w2q, w2s, dlog, tok_in, inv_scale, pdl=False)

    def gumbel(self, seed, temperature: float):
        """Noise of this pass's 7 steps (needs only the seed: run it early, on any stream)."""
        if temperature != 0.0:
            _sgumbel_kernel[(triton.cdiv(self.V, 1024),)](self.G, seed, self.V, SUB=1024, num_warps=4,
                                                          NOISE=self.noise)

    def prep(self, B_all, seed, temperature: float, inv_scale: float, gumbel: bool = True, tau=None):
        """tau: this pass's accepted-draft count (int64 [1]): the build then makes only its 7 lists, in one launch"""
        greedy = temperature == 0.0
        inv_t = 0.0 if greedy else 1.0 / temperature
        kw = dict(GREEDY=greedy, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)
        if gumbel:
            self.gumbel(seed, temperature)
        if tau is not None:
            _sbuild_kernel[(self.fncta,)](B_all, self.mhi, self.mlo, self.mab, self.G, self.bslot, self.cnt, self.lst,
                                          tau, self.V, self.cap, inv_scale, inv_t, self.fncta, SUB=2048,
                                          NCP=triton.next_power_of_2(self.fncta), RMAX=self.rmax, num_warps=16, **kw)
            return
        _sprep_kernel[(triton.cdiv(self.V, 1024),)](B_all, self.mhi, self.mlo, self.mab, self.G, self.llo, self.V,
                                                    inv_scale, inv_t, SUB=256, NIT=4, num_warps=4, **kw)
        _smask_kernel[(triton.cdiv(self.V, 256),)](B_all, self.mhi, self.mlo, self.mab, self.G, self.llo, self.cnt,
                                                   self.uidx, self.ubits, self.V, inv_scale, inv_t, SUB=256, NIT=1,
                                                   num_warps=4, **kw)
        _sexpand_kernel[(128,)](self.cnt, self.uidx, self.ubits, self.lst, self.cap, TE=64, num_warps=4,
                                PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)

    def run(self, Y, B_all, tau, w1q, w1s, w2q, w2s, dlog, tok_in, seed, inv_scale: float, temperature: float,
            logits: bool = True):
        greedy = temperature == 0.0
        inv_t = 0.0 if greedy else 1.0 / temperature
        n = dlog.shape[0]
        _schain_kernel[(n * self.g + 1,)](self.slots, Y, tau, tok_in, seed, self.tau_sv, w1q, w1s, w2q, w2s, B_all,
                                          self.G, self.lst, self.cnt, self.llo, self.V, self.g, inv_scale, inv_t,
                                          self.cap, GREEDY=greedy, GP=self.g, BN=PBN, NSTEPS=n, NRESET=SNPAIR,
                                          PDL=_PDL_DEFAULT, NBS=self.bslot.numel(), bslot_ptr=self.bslot, SPT=4,
                                          gs_ptr=self.gslot, mhi_ptr=self.mhi, mlo_ptr=self.mlo, mab_ptr=self.mab,
                                          RMAX=self.rmax, launch_pdl=_PDL_DEFAULT, num_warps=4)
        if logits:
            self._logits(B_all, tau, w1q, w1s, w2q, w2s, dlog, tok_in, inv_scale, pdl=_PDL_DEFAULT)
