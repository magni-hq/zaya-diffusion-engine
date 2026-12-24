"""Fused block verification + commit for one decode pass (replaces ~25 PyTorch ops). Same math as
engine/sampling.block_verify (tested lossless in tests/test_block_verify.py):

  P_j = softmax(target_j / T) (j = 0..7), Q_i = softmax(draft_i / T) (i = 0..6), X_i = draft token i+1
  w_0 = 1, w_i = min(1, w_{i-1} P_{i-1}(X_i) / Q_{i-1}(X_i));  S_i = sum_x max(w_i P_i(x) - Q_i(x), 0) (i = 1..6)
  h_i = S_i / (S_i + 1 - w_i) (i < 7), h_7 = w_7;  tau = max{i : eta_i <= h_i} (0 if none)
  Y ~ P_7 if tau = 7 else normalize(max(w_tau P_tau - Q_tau, 0))      (greedy: tau = leading matches, Y = argmax)

Kernels: A per-tile row stats (max, sumexp, argmax) | B LSEs and w | C per-tile S_i partials and Gumbel-argmax of
every candidate residual row | D pick tau, Y, commit tokens/positions/counters. Philox noise keyed by a device
counter so CUDA-graph replays draw fresh randomness; residual, eta and the draft chain use independent streams.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BVT = 2048
_NEG = tl.constexpr(-3.0e38)


# Philox key domains: draft noise uses key = seed (pass counter, < 2^40 for any seed the server sees); the verifier's
# streams live in disjoint key ranges (Philox splits the 64-bit seed into two 32-bit keys), so no stream of any pass or
# request can ever reuse another's numbers. (Earlier seed + 7919 / seed + 1000003 collided across requests.)
_KEY_RESID = tl.constexpr(1 << 40)
_KEY_ETA = tl.constexpr(2 << 40)

@triton.jit
def _stats_kernel(tgt_ptr, dft_ptr, V, inv_t, mx_ptr, se_ptr, am_ptr, NT, BV: tl.constexpr):
    """rows 0..7 = target, 8..14 = draft (pre-temperature cached logits). Partials [15, NT]."""
    t = tl.program_id(0)
    row = tl.program_id(1)
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    if row < 8:
        x = tl.load(tgt_ptr + row * V + idx, mask=m, other=_NEG).to(tl.float32)
    else:
        x = tl.load(dft_ptr + (row - 8) * V + idx, mask=m, other=_NEG)
    x = tl.where(m, x * inv_t, _NEG)
    mx = tl.max(x, 0)
    se = tl.sum(tl.where(m, tl.exp(x - mx), 0.0), 0)
    am = tl.min(tl.where(x == mx, idx, 2147483647), 0)
    tl.store(mx_ptr + row * NT + t, mx)
    tl.store(se_ptr + row * NT + t, se)
    tl.store(am_ptr + row * NT + t, am)


@triton.jit
def _lse_w_kernel(tgt_ptr, dft_ptr, tok_ptr, V, inv_t, mx_ptr, se_ptr, am_ptr, NT, lse_ptr, amax_ptr, w_ptr,
                  NTP: tl.constexpr):
    """All 15 row LSEs from the tile partials in one vectorized pass, then the w chain (one CTA)."""
    _lse_w(tgt_ptr, dft_ptr, tok_ptr, V, inv_t, mx_ptr, se_ptr, am_ptr, NT, lse_ptr, amax_ptr, w_ptr, NTP)


@triton.jit
def _lse_w(tgt_ptr, dft_ptr, tok_ptr, V, inv_t, mx_ptr, se_ptr, am_ptr, NT, lse_ptr, amax_ptr, w_ptr,
           NTP: tl.constexpr):
    r = tl.arange(0, 16)
    o = tl.arange(0, NTP)
    rm = r < 15
    msk = rm[:, None] & (o[None, :] < NT)
    off = r[:, None] * NT + o[None, :]
    mx = tl.load(mx_ptr + off, mask=msk, other=_NEG, cache_modifier=".cg")    # partials of other CTAs: via L2
    se = tl.load(se_ptr + off, mask=msk, other=0.0, cache_modifier=".cg")
    am = tl.load(am_ptr + off, mask=msk, other=2147483647, cache_modifier=".cg")
    j8 = tl.arange(0, 8)
    jm = j8 < 7
    x = tl.load(tok_ptr + 1 + j8, mask=jm, other=0)                         # drafts X_1..X_7
    tv = tl.load(tgt_ptr + j8 * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    dv = tl.load(dft_ptr + j8 * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    g = tl.max(mx, 1)
    lse = g + tl.log(tl.sum(se * tl.exp(mx - g[:, None]), 1))
    tl.store(lse_ptr + r, lse, mask=rm)
    tl.store(amax_ptr + r, tl.min(tl.where(mx == g[:, None], am, 2147483647), 1), mask=rm)
    lse_t = tl.sum(tl.where(r[None, :] == j8[:, None], lse[None, :], 0.0), 1)        # lse of target rows 0..7
    lse_d = tl.sum(tl.where(r[None, :] == j8[:, None] + 8, lse[None, :], 0.0), 1)    # lse of draft rows 0..6
    ratio = tl.exp((tv - lse_t) - (dv - lse_d))
    w = 1.0
    ws = tl.where(j8 == 0, 1.0, 0.0)
    for i in tl.static_range(7):
        w = tl.minimum(w * tl.sum(tl.where(j8 == i, ratio, 0.0), 0), 1.0)
        ws = tl.where(j8 == i + 1, w, ws)
    tl.store(w_ptr + j8, ws)


@triton.jit
def _resid_kernel(tgt_ptr, dft_ptr, V, inv_t, lse_ptr, w_ptr, seed_ptr, s_ptr, gmx_ptr, gam_ptr, NT, BV: tl.constexpr):
    """Row r in 0..7: S partial (r = 1..6) and Gumbel-argmax partial of residual row r (r = 7: P_7 itself)."""
    t = tl.program_id(0)
    r = tl.program_id(1)
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    lp = tl.load(tgt_ptr + r * V + idx, mask=m, other=_NEG).to(tl.float32) * inv_t - tl.load(lse_ptr + r)
    p = tl.where(m, tl.exp(lp), 0.0)
    if r < 7:
        lq = tl.load(dft_ptr + r * V + idx, mask=m, other=_NEG) * inv_t - tl.load(lse_ptr + 8 + r)
        q = tl.where(m, tl.exp(lq), 0.0)
        res = tl.maximum(tl.load(w_ptr + r) * p - q, 0.0)
    else:
        res = p
    tl.store(s_ptr + r * NT + t, tl.sum(res, 0))
    seed = tl.load(seed_ptr)
    u = tl.maximum(tl.rand(seed + _KEY_RESID, r * V + idx), 1e-20)   # own Philox key domain (high bits)
    sc = tl.where(res > 0, tl.log(res) - tl.log(-tl.log(u)), _NEG)
    sc = tl.where(m, sc, _NEG)
    best = tl.max(sc, 0)
    tl.store(gmx_ptr + r * NT + t, best)
    tl.store(gam_ptr + r * NT + t, tl.min(tl.where(sc == best, idx, 2147483647), 0))


@triton.jit
def _sys_fence():
    """fence.sc.sys in every thread: its host-ring stores are visible system-wide before the sequence word."""
    tl.inline_asm_elementwise("fence.sc.sys; mov.u32 $0, $1;", "=r,r", [tl.zeros([1], tl.int32)], dtype=tl.int32,
                              is_pure=False, pack=1)


@triton.jit
def _finalize_kernel(tok_ptr, amax_ptr, w_ptr, s_ptr, gmx_ptr, gam_ptr, NT, seed_ptr, out_ptr, nout_ptr, pos_ptr,
                     hist_ptr, rec_ptr, tau_ptr, y_ptr, GREEDY: tl.constexpr, NTP: tl.constexpr, hring_ptr=None,
                     ctr_ptr=None, HREC: tl.constexpr = False, RING: tl.constexpr = 64):
    _finalize(tok_ptr, amax_ptr, w_ptr, s_ptr, gmx_ptr, gam_ptr, NT, seed_ptr, out_ptr, nout_ptr, pos_ptr,
              hist_ptr, rec_ptr, tau_ptr, y_ptr, GREEDY, NTP, hring_ptr, ctr_ptr, HREC, RING)


@triton.jit
def _finalize(tok_ptr, amax_ptr, w_ptr, s_ptr, gmx_ptr, gam_ptr, NT, seed_ptr, out_ptr, nout_ptr, pos_ptr,
              hist_ptr, rec_ptr, tau_ptr, y_ptr, GREEDY: tl.constexpr, NTP: tl.constexpr, hring_ptr=None,
              ctr_ptr=None, HREC: tl.constexpr = False, RING: tl.constexpr = 64):
    o = tl.arange(0, NTP)
    om = o < NT
    j8 = tl.arange(0, 8)
    drafts = tl.load(tok_ptr + 1 + j8, mask=j8 < 7, other=-1)              # X_1..X_7 in slots 0..6
    if GREEDY:
        am = tl.load(amax_ptr + j8)                                        # argmax of target rows 0..7
        match = (drafts == am) & (j8 < 7)
        first_bad = tl.min(tl.where(match, 8, j8), 0)                       # index of first mismatch (or 8)
        tau = tl.minimum(first_bad, 7)
        y = tl.sum(tl.where(j8 == tau, am, 0), 0)
    else:
        seed = tl.load(seed_ptr)
        eta = tl.rand(seed + _KEY_ETA, j8)                                      # eta_1..eta_7 in slots 0..6
        tau = 0
        for i in tl.static_range(1, 8):
            wi = tl.load(w_ptr + i)
            if i < 7:
                S = tl.sum(tl.load(s_ptr + i * NT + o, mask=om, other=0.0, cache_modifier=".cg"), 0)
                den = S + 1.0 - wi
                h = tl.where(den > 0, S / tl.maximum(den, 1e-30), 1.0)
            else:
                h = wi
                h = h + 0.0
            e_i = tl.sum(tl.where(j8 == i - 1, eta, 0.0), 0)
            tau = tl.where(e_i <= h, i, tau)
        gm = tl.load(gmx_ptr + tau * NT + o, mask=om, other=_NEG, cache_modifier=".cg")
        ga = tl.load(gam_ptr + tau * NT + o, mask=om, other=2147483647, cache_modifier=".cg")
        best = tl.max(gm, 0)
        y = tl.min(tl.where(gm == best, ga, 2147483647), 0)
    # commit X_1..X_tau, Y
    n0 = tl.load(nout_ptr)
    vals = tl.where(j8 < tau, drafts, y)
    tl.store(out_ptr + n0 + j8, vals.to(tl.int64), mask=j8 <= tau)
    tl.store(nout_ptr, n0 + tau + 1)
    tl.store(pos_ptr, tl.load(pos_ptr) + (tau + 1).to(tl.int32))
    tl.atomic_add(hist_ptr + tau, 1)
    tl.store(rec_ptr, n0 + tau + 1)
    tl.store(rec_ptr + 1, tau.to(tl.int64))
    tl.store(rec_ptr + 2 + j8, vals.to(tl.int64))
    tl.store(tau_ptr, tau.to(tl.int64))
    tl.store(y_ptr, y.to(tl.int64))
    if HREC:   # the same record straight into a pinned host ring (slot = pass counter % RING), sequence word last
        c = tl.load(ctr_ptr)
        hp = hring_ptr + (c % RING) * 16
        tl.store(hp, n0 + tau + 1)
        tl.store(hp + 1, tau.to(tl.int64))
        tl.store(hp + 2 + j8, vals.to(tl.int64))
        _sys_fence()
        tl.debug_barrier()
        tl.store(hp + 15, c + 1)
        tl.store(ctr_ptr, c + 1)


class Verifier:
    def __init__(self, V: int, device="cuda"):
        self.V = V
        self.nt = triton.cdiv(V, BVT)
        f32 = dict(dtype=torch.float32, device=device)
        self.mx = torch.empty(15, self.nt, **f32)
        self.se = torch.empty(15, self.nt, **f32)
        self.am = torch.empty(15, self.nt, dtype=torch.int32, device=device)
        self.lse = torch.empty(15, **f32)
        self.amax = torch.empty(15, dtype=torch.int32, device=device)
        self.w = torch.empty(8, **f32)
        self.s = torch.empty(8, self.nt, **f32)
        self.gmx = torch.empty(8, self.nt, **f32)
        self.gam = torch.empty(8, self.nt, dtype=torch.int32, device=device)
        self.ntp = triton.next_power_of_2(self.nt)

    def __call__(self, target, draft, tok_in, temperature, seed, out, n_out, pos, hist, rec, tau, y, hring=None,
                 ctr=None):
        """hring (pinned [n, 16] int64) + ctr: the pass record also goes to the host ring (see _finalize_kernel)"""
        greedy = temperature == 0.0
        inv_t = 1.0 if greedy else 1.0 / temperature
        _stats_kernel[(self.nt, 15)](target, draft, self.V, inv_t, self.mx, self.se, self.am, self.nt, BV=BVT,
                                     num_warps=8)
        _lse_w_kernel[(1,)](target, draft, tok_in, self.V, inv_t, self.mx, self.se, self.am, self.nt, self.lse,
                            self.amax, self.w, NTP=self.ntp, num_warps=4)
        if not greedy:
            _resid_kernel[(self.nt, 8)](target, draft, self.V, inv_t, self.lse, self.w, seed, self.s, self.gmx,
                                        self.gam, self.nt, BV=BVT, num_warps=8)
        _finalize_kernel[(1,)](tok_in, self.amax, self.w, self.s, self.gmx, self.gam, self.nt, seed, out, n_out, pos,
                               hist, rec, tau, y, GREEDY=greedy, NTP=self.ntp, hring_ptr=hring, ctr_ptr=ctr,
                               HREC=hring is not None, RING=hring.shape[0] if hring is not None else 64, num_warps=4)
