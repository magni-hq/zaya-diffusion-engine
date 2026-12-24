"""Everything behind the last layer for 49 or more requests per pass (engine/batched.py::_tail_many, ZAYA_BTAIL): the
verifier kernels that read less, and the draft chain on vLLM's kernel.

Draft chain: every step is vLLM's fused CuTe-DSL kernel (vllm/models/zaya/nvidia/specialized_decode/sampling/
cutedsl_fp8_markov.py, Apache-2.0, called from the installed package): Markov GEMM + draft head row -> the draft logits it
caches, and per vocabulary range the maximum and the sum of exp(l / T). _bt_select_kernel then draws the token from
exactly softmax(cached logits / T): the range by inverse CDF over the range masses, the entry inside the range by
Gumbel-max (the two-stage draw of vLLM's _fp8_markov_two_stage_select_kernel on the kernel's own ranges). The masses also
give log(sum(exp(l / T))) of the row, which the next pass's verifier needs (dl), so it no longer reads the draft logits
for it.

Verifier: a row's residual sum S_i only matters if its uniform eta_i <= h_i, and h_i = S_i / (S_i + 1 - w_i) <= w_i
because S_i <= w_i; and no row matters if the last one accepts (eta_7 <= w_7). _bt_lsew_kernel marks the rows left, the sum
kernel visits only those. tau is the same as with all sums."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from .noise import draft_hash, draft_key, draft_lnexp_h
from .verify import _KEY_ETA

_NEG = tl.constexpr(-3.0e38)


# --------------------------------------------------------------------------------------------- draft chain
@triton.jit
def _bt_prep_kernel(tok_ptr, nact_ptr, prev_ptr, idx_ptr, NB, NBP: tl.constexpr):
    """operands of the chain's first step: previous token = the pass's new token, state row b (-1: no request there)"""
    b = tl.arange(0, NBP)
    m = b < NB
    tl.store(prev_ptr + b, tl.load(tok_ptr + b * 8, mask=m, other=0), mask=m)
    tl.store(idx_ptr + b, tl.where(b < tl.load(nact_ptr), b, -1), mask=m)


@triton.jit
def _bt_select_kernel(pm_ptr, ps_ptr, pa_ptr, PS, lo_ptr, hi_ptr, NP, nact_ptr, temp_ptr, seed_ptr, dlog_ptr, V, prev_ptr,
                      tok_ptr, dl_ptr, STEP: tl.constexpr, NPP: tl.constexpr, BW: tl.constexpr, LAST: tl.constexpr,
                      PDL: tl.constexpr):
    """request b's token of step STEP from the range statistics (max pm, sum of exp(x - max) ps, first index at the
    max pa) of the NP ranges [lo, hi); dl[b, STEP] = log sum exp of the row's tempered logits. LAST: the seed bump"""
    if PDL:
        gdc_wait()
        gdc_launch_dependents()
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    j = tl.arange(0, NPP)
    jm = j < NP
    lo = tl.load(lo_ptr + j, mask=jm, other=0)
    hi = tl.load(hi_ptr + j, mask=jm, other=0)
    ok = jm & (hi > lo)
    m = tl.load(pm_ptr + b * PS + j, mask=ok, other=_NEG)
    m = tl.where(ok, m, _NEG)
    mm = tl.max(m, 0)
    T = tl.load(temp_ptr + b)
    seed = tl.load(seed_ptr + b)
    if T == 0:
        a = tl.load(pa_ptr + b * PS + j, mask=ok, other=2147483647)
        tok = tl.min(tl.where(ok & (m == mm), a, 2147483647), 0)
        dl = 0.0
    else:
        s = tl.load(ps_ptr + b * PS + j, mask=ok, other=0.0)
        w = tl.where(ok, s * tl.exp(m - mm), 0.0)
        cs = tl.cumsum(w, 0)
        tot = tl.max(cs, 0)
        dl = mm + tl.log(tot)
        hk = draft_key(seed, STEP)
        # one more value of the row's noise stream, at an index no token has
        h = draft_hash(hk, tl.full([1], -1, tl.int32))
        u = tl.sum(h.to(tl.float32) * 2.3283064365386963e-10, 0)
        # the first range with mass whose running sum exceeds u: a count of cs <= u can stop at an empty range, because
        # the parallel cumsum is not monotone in fp32
        c = tl.min(tl.where((w > 0) & (cs > u * tot), j, NPP), 0)
        c = tl.where(c == NPP, tl.max(tl.where(w > 0, j, 0), 0), c)
        l0 = tl.sum(tl.where(j == c, lo, 0), 0)
        h0 = tl.sum(tl.where(j == c, hi, 0), 0)
        v = l0 + tl.arange(0, BW)
        vm = v < h0
        lf = tl.load(dlog_ptr + (b * 7 + STEP).to(tl.int64) * V + v, mask=vm, other=0.0).to(tl.float32)
        sc = tl.where(vm, lf * (1.0 / T) - draft_lnexp_h(draft_hash(hk, v)), _NEG)
        best = tl.max(sc, 0)
        tok = tl.min(tl.where(vm & (sc == best), v, 2147483647), 0)
    tl.store(dl_ptr + b * 8 + STEP, dl)
    tl.store(tok_ptr + b * 8 + 1 + STEP, tok.to(tl.int64))
    if LAST:
        tl.store(seed_ptr + b, seed + 1)
    else:
        tl.store(prev_ptr + b, tok.to(tl.int64))


@triton.jit(do_not_specialize=['B0'])
def _bt_dlse_kernel(dlog_ptr, temp_ptr, nact_ptr, dl_ptr, B0, V, BV: tl.constexpr, ALL: tl.constexpr):
    """dl of a draft row from its cached logits (requests whose chain ran on another kernel)"""
    p = tl.program_id(0)
    b, r = B0 + p // 7, p % 7
    if ALL:
        if b >= tl.load(nact_ptr):
            return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    inv_t = 1.0 / T
    m, s = _NEG + 0.0, 0.0
    base = dlog_ptr + (b * 7 + r).to(tl.int64) * V
    for t in range(0, V, BV):
        v = t + tl.arange(0, BV)
        vm = v < V
        x = tl.where(vm, tl.load(base + v, mask=vm, other=0.0).to(tl.float32) * inv_t, _NEG)
        n = tl.maximum(m, tl.max(x, 0))
        s = s * tl.exp(m - n) + tl.sum(tl.where(vm, tl.exp(x - n), 0.0), 0)
        m = n
    tl.store(dl_ptr + b * 8 + r, m + tl.log(s))


class ManyChain:
    """7-step chain per request on vLLM's step kernel; ok = False where the package does not have it"""

    def __init__(self, V: int, bmax: int, dl: torch.Tensor, inv_scale: float, device="cuda", pdl: bool = True):
        self.V, self.bmax, self.dl, self.pdl = V, bmax, dl, pdl
        self.ok, self.tab = False, {}
        try:
            from vllm.models.zaya.nvidia.specialized_decode.sampling import cutedsl_fp8_markov as cm
            self.cm = cm
            self.hb = cm.CuTeDSLFp8MarkovHighB(vocab=V, rank=256, max_rows=bmax,
                                               device=torch.device("cuda", torch.cuda.current_device()), pdl=pdl)
            assert all(cm._flipped_grid_config(n, V, cm._high_b_vb(n), self.hb.sm_count) for n in (64, bmax))
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[btail] vLLM draft chain unavailable ({type(e).__name__}: {str(e)[:200]})", flush=True)
            return
        self.prev = torch.zeros(bmax, dtype=torch.int64, device=device)
        self.idx = torch.zeros(bmax, dtype=torch.int32, device=device)
        self.isc = torch.full((bmax * 7,), float(inv_scale), dtype=torch.float32, device=device)
        self.hbt = None     # runner of the step kernel that reads its canvas rows through a table (rows())

    def rows(self, B: torch.Tensor) -> torch.Tensor | None:
        """the row table [7, tb] of canvas logits B: its last row (int32, written by the tau kernel each pass; admission may
        overwrite it in between). None: no table kernel, the chain reads compact rows only"""
        from . import btail_cute as bc
        tb = -(-self.bmax // 8) * 8
        self.tab_off, self.tb = (B.shape[0] - 1) * self.V, tb
        hb = self.cm.CuTeDSLFp8MarkovHighB(vocab=self.V, rank=256, max_rows=self.bmax, device=self.hb.device, pdl=self.pdl)
        self.hbt, self.tk = hb, bc.table_kernel(self.tab_off)
        return B[-1].view(torch.int32)[:7 * tb]

    def ranges(self, gy: int, ms: int, nv: int, ct: int):
        """[lo, hi) token range of every slot of the step kernel's statistics (its kernel(): t_start, seg_end)"""
        key = (gy, ms, nv, ct)
        if key not in self.tab:
            tt = -(-self.V // nv)
            q, r = divmod(tt, gy)
            lo, hi = [], []
            t = 0
            for y in range(gy):
                e = t + q + (y < r)
                cur, sl = t, 0
                while cur < e:
                    n = min(e, (cur // ct + 1) * ct)
                    lo.append(cur * nv)
                    hi.append(min(n * nv, self.V))
                    cur, sl = n, sl + 1
                assert sl <= ms
                lo += [0] * (ms - sl)
                hi += [0] * (ms - sl)
                t = e
            assert t == tt
            i32 = dict(dtype=torch.int32, device=self.prev.device)
            self.tab[key] = (torch.tensor(lo, **i32), torch.tensor(hi, **i32), max(b - a for a, b in zip(lo, hi)))
        return self.tab[key]

    def __call__(self, NB, tok_v, temp, seed, nact, w1q, w1s, w2q, w2s, B7, dlog, table: bool = False, ks: int = 7):
        """as BatchedMarkov(bc=True, bump=True), other random numbers and range-wise draws; writes dl as well.
        table: B7 is the tensor given to rows(), read through its table; ks: drafts made"""
        cm, V = self.cm, self.V
        hb = self.hbt if table else self.hb
        vb = cm._high_b_vb(NB)
        mt, nv, wg, gy, ms, _ = cm._flipped_grid_config(NB, V, vb, hb.sm_count)
        base = cm.Fp8MarkovTcgen05FlippedExactGridKernel
        try:
            if table:
                cm.Fp8MarkovTcgen05FlippedExactGridKernel = self.tk
            fn = hb._get_flipped(mt, nv, vb, wg, ms, True, torch.int32)
        finally:
            cm.Fp8MarkovTcgen05FlippedExactGridKernel = base
        b0, b1 = (V, 2 * self.tb) if table else (7 * V, V)
        lo, hi, bw = self.ranges(gy, ms, nv, vb // nv)
        ps = gy * ms
        n = NB * ps
        om, os_, oa = hb._out_max_buf[:n], hb._out_sum_buf[:n], hb._part_arg_i32_buf[:n]
        fv = cm._flat_view
        ops = (fv(w1q, torch.uint8), w1s.reshape(-1), fv(w2q, torch.uint8), w2s.reshape(-1), fv(B7, torch.uint16),
               fv(dlog, torch.uint16), self.isc, self.idx[:NB], temp, om, os_, oa)
        s = cm.launch_stream(hb.device)
        _bt_prep_kernel[(1,)](tok_v, nact, self.prev, self.idx, NB, NBP=triton.next_power_of_2(self.bmax), num_warps=4)
        for i in range(ks):
            fn(self.prev[:NB], *ops, NB, V, V, i, gy, b0, b1, 7 * V, V, 7, ps, s)
            _bt_select_kernel[(NB,)](om, os_, oa, ps, lo, hi, ps, nact, temp, seed, dlog, V, self.prev, tok_v, self.dl,
                                     STEP=i, NPP=triton.next_power_of_2(ps), BW=triton.next_power_of_2(bw), LAST=i == ks - 1,
                                     PDL=self.pdl, launch_pdl=self.pdl, num_warps=4)

    def refresh(self, b0: int, n: int, dlog, temp, nact, all_: bool):
        """dl of requests b0 .. b0 + n - 1 from their cached logits (all_: only those below nact)"""
        _bt_dlse_kernel[(n * 7,)](dlog, temp, nact, self.dl, b0, self.V, BV=4096, ALL=all_, num_warps=8)


# --------------------------------------------------------------------------------------------- verifier
@triton.jit
def _bt_lsew_kernel(tgt_ptr, dft_ptr, tok_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, am_ptr, NT, dl_ptr, seed_ptr,
                    lse_ptr, amax_ptr, w_ptr, need_ptr, NTP: tl.constexpr, RS: tl.constexpr = 15, FUSED: tl.constexpr = False,
                    VR: tl.constexpr = 8):
    """batched.py::_blse_w_kernel with the draft rows' log sums from dl, + need[b]: bit r = the acceptance walk can
    depend on row r's residual sum (r = 1..6). RS: statistics rows per request; FUSED: those of the lm_head
    (b2gemm.py, 256-wide tiles, no tile argmax: greedy rows look their argmax up in the first tile that holds the max)"""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    inv_t = tl.where(T > 0, 1.0 / T, 1.0)
    r = tl.arange(0, 8)
    o = tl.arange(0, NTP)
    msk = o[None, :] < NT
    off = (b * RS + r[:, None]) * NT + o[None, :]
    mx = tl.load(mx_ptr + off, mask=msk, other=_NEG)
    se = tl.load(se_ptr + off, mask=msk, other=0.0)
    jm = r < VR - 1
    x = tl.load(tok_ptr + b * 8 + 1 + r, mask=jm, other=0)
    tv = tl.load(tgt_ptr + (b * VR + r).to(tl.int64) * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    dv = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + x, mask=jm, other=0.0).to(tl.float32) * inv_t
    lse_d = tl.load(dl_ptr + b * 8 + r, mask=jm, other=0.0)
    g = tl.max(mx, 1)
    lse_t = g + tl.log(tl.sum(se * tl.exp(mx - g[:, None]), 1))
    tl.store(lse_ptr + b * 16 + r, lse_t)
    tl.store(lse_ptr + b * 16 + 8 + r, lse_d, mask=jm)
    if T == 0 and FUSED:
        t1 = tl.min(tl.where((mx == g[:, None]) & msk, o[None, :], NTP), 1)
        ix = t1[:, None] * 256 + tl.arange(0, 256)[None, :]
        lg = tl.load(tgt_ptr + (b * VR + r[:, None]).to(tl.int64) * V + ix, mask=ix < V, other=_NEG).to(tl.float32)
        tl.store(amax_ptr + b * 16 + r, tl.min(tl.where(lg == g[:, None], ix, 2147483647), 1))
        return
    if T == 0:
        am = tl.load(am_ptr + off, mask=msk, other=2147483647)
        tl.store(amax_ptr + b * 16 + r, tl.min(tl.where(mx == g[:, None], am, 2147483647), 1))
        return
    ratio = tl.exp((tv - lse_t) - (dv - lse_d))
    w = 1.0
    ws = tl.where(r == 0, 1.0, 0.0)
    for i in tl.static_range(VR - 1):
        w = tl.minimum(w * tl.sum(tl.where(r == i, ratio, 0.0), 0), 1.0)
        ws = tl.where(r == i + 1, w, ws)
    tl.store(w_ptr + b * 8 + r, ws)
    # eta_i decides row i + 1. The margin covers the rounding of S_i
    eta = tl.rand(tl.load(seed_ptr + b) + _KEY_ETA, r)
    e1 = tl.sum(tl.where(r[None, :] == r[:, None] - 1, eta[None, :], 0.0), 1)       # e1[i] = eta[i - 1]
    last = tl.sum(tl.where((r == VR - 1) & (e1 <= ws), 1, 0), 0)
    bits = tl.sum(tl.where((r >= 1) & (r <= VR - 2) & (e1 <= ws * 1.001 + 1e-6), 1 << r, 0), 0)
    tl.store(need_ptr + b, tl.where(last > 0, 0, bits))


@triton.jit
def _bt_rsum_kernel(tgt_ptr, dft_ptr, temp_ptr, nact_ptr, V, lse_ptr, w_ptr, need_ptr, s_ptr, NT, BV: tl.constexpr,
                    rmap_ptr=None, VR: tl.constexpr = 8):
    """batched.py::_brsum_l_kernel for the rows in need[b]"""
    t = tl.program_id(0)
    b = tl.program_id(1)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    if T == 0:
        return
    need = tl.load(need_ptr + b)
    if need == 0:
        return
    inv_t = 1.0 / T
    idx = t * BV + tl.arange(0, BV)
    m = idx < V
    tb = tgt_ptr + (b * VR).to(tl.int64) * V + idx
    db = dft_ptr + (b * 7).to(tl.int64) * V + idx
    for r in range(1, VR - 1):
        if ((need >> r) & 1) != 0:
            if rmap_ptr is not None:
                xt = tl.load(tgt_ptr + tl.load(rmap_ptr + b * 8 + r).to(tl.int64) * V + idx, mask=m, other=_NEG)
            else:
                xt = tl.load(tb + r * V, mask=m, other=_NEG)
            xd = tl.load(db + r * V, mask=m, other=_NEG)
            p = tl.where(m, tl.exp(xt.to(tl.float32) * inv_t - tl.load(lse_ptr + b * 16 + r)), 0.0)
            q = tl.where(m, tl.exp(xd.to(tl.float32) * inv_t - tl.load(lse_ptr + b * 16 + 8 + r)), 0.0)
            tl.store(s_ptr + (b * 8 + r) * NT + t, tl.sum(tl.maximum(tl.load(w_ptr + b * 8 + r) * p - q, 0.0), 0))


@triton.jit
def _bt_tau(b, T, tok_ptr, amax_ptr, w_ptr, s_ptr, NT, seed_ptr, need_ptr, NTP: tl.constexpr, VR: tl.constexpr = 8):
    """acceptance walk of batched.py::_btau_g_kernel; rows not in need cannot accept"""
    j8 = tl.arange(0, 8)
    if T == 0:
        drafts = tl.load(tok_ptr + b * 8 + 1 + j8, mask=j8 < VR - 1, other=-1)
        am = tl.load(amax_ptr + b * 16 + j8)
        match = (drafts == am) & (j8 < VR - 1)
        tau = tl.minimum(tl.min(tl.where(match, 8, j8), 0), VR - 1)
    else:
        o = tl.arange(0, NTP)
        eta = tl.rand(tl.load(seed_ptr + b) + _KEY_ETA, j8)
        need = tl.load(need_ptr + b)
        ws = tl.load(w_ptr + b * 8 + j8)
        nd = ((need >> j8) & 1) != 0
        S = tl.sum(tl.load(s_ptr + (b * 8 + j8[:, None]) * NT + o[None, :], mask=nd[:, None] & (o[None, :] < NT),
                           other=0.0), 1)
        den = S + 1.0 - ws
        h = tl.where(den > 0, S / tl.maximum(den, 1e-30), 1.0)
        h = tl.where(j8 == VR - 1, ws, tl.where(nd, h, -1.0))
        tau = 0
        for i in tl.static_range(1, VR):
            e_i = tl.sum(tl.where(j8 == i - 1, eta, 0.0), 0)
            tau = tl.where(e_i <= tl.sum(tl.where(j8 == i, h, 0.0), 0), i, tau)
    return tau


@triton.jit
def _bt_tau_g_kernel(temp_ptr, nact_ptr, w_ptr, s_ptr, NT, seed_ptr, taub_ptr, tok_ptr, amax_ptr, need_ptr, q_ptr, qs_ptr,
                     q7_ptr, s7_ptr, NTP: tl.constexpr, K: tl.constexpr, CC: tl.constexpr, OFF: tl.constexpr, VR: tl.constexpr = 8):
    """tau per request + the 7 canvas rows its draft chain reads, gathered for the draft head"""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        return
    T = tl.load(temp_ptr + b)
    tau = _bt_tau(b, T, tok_ptr, amax_ptr, w_ptr, s_ptr, NT, seed_ptr, need_ptr, NTP, VR)
    tl.store(taub_ptr + b, tau)
    k = tl.arange(0, K)
    i8 = tl.arange(0, 8)
    im = i8 < 7
    rows = b * CC + tl.minimum(tau + (1 - OFF) + i8, CC - 1)
    qv = tl.load(q_ptr + rows[:, None] * K + k[None, :], mask=im[:, None], other=0.0)
    qsv = tl.load(qs_ptr + rows, mask=im, other=0.0)
    tl.store(q7_ptr + (b * 7 + i8)[:, None] * K + k[None, :], qv, mask=im[:, None])
    tl.store(s7_ptr + b * 7 + i8, qsv, mask=im)


@triton.jit
def _bt_tau_r_kernel(temp_ptr, nact_ptr, w_ptr, s_ptr, NT, seed_ptr, taub_ptr, tok_ptr, amax_ptr, need_ptr, tab_ptr,
                     TB: tl.constexpr, NTP: tl.constexpr, CC: tl.constexpr, OFF: tl.constexpr, VR: tl.constexpr = 8):
    """tau per request + the canvas rows of its chain into the row table [7, TB] (every request: the chain kernel reads
    the rows of padding requests too)"""
    b = tl.program_id(0)
    tau = 0
    if b < tl.load(nact_ptr):
        tau = _bt_tau(b, tl.load(temp_ptr + b), tok_ptr, amax_ptr, w_ptr, s_ptr, NT, seed_ptr, need_ptr, NTP, VR)
        tl.store(taub_ptr + b, tau)
    i8 = tl.arange(0, 8)
    tl.store(tab_ptr + i8 * TB + b, b * CC + tl.minimum(tau + (1 - OFF) + i8, CC - 1), mask=i8 < 7)


class ManyVerifier:
    """pre() of a BatchedVerifier for many requests (same buffers, so its post() follows unchanged)"""

    def __init__(self, ver, bmax: int, dl: torch.Tensor, device="cuda"):
        self.v, self.dl = ver, dl
        self.need = torch.zeros(bmax, dtype=torch.int32, device=device)
        self.st = None      # (max, sum exp) [bmax * 8, NT] written by the fused lm_head (b2gemm.PairGemm)

    def fuse(self, nt: int):
        self.st = tuple(torch.zeros(self.need.numel() * 8, nt, dtype=torch.float32, device=self.need.device) for _ in range(2))

    def pre(self, NB, target, dlog, tok_v, temp, nact, seed, gather, nc: int, off: int, fused: bool = False, tab=None, rmap=None):
        v = self.v
        V, nt = v.V, v.nt
        if not fused:
            v._stats(NB, target, temp, nact, False)
        mx, se, n = (*self.st, self.st[0].shape[1]) if fused else (v.mx, v.se, nt)
        if rmap is None:        # else btwo.TwoStepHead did the statistics and the walk weights
            _bt_lsew_kernel[(NB,)](target, dlog, tok_v, temp, nact, V, mx, se, v.am, n, self.dl, seed, v.lse, v.amax, v.w,
                                   self.need, NTP=triton.next_power_of_2(n), RS=v.nv if fused else 15, FUSED=fused, num_warps=4, **v.vr)
        _bt_rsum_kernel[(nt, NB)](target, dlog, temp, nact, V, v.lse, v.w, self.need, v.s, nt, BV=v.BV, rmap_ptr=rmap,
                                  num_warps=8, **v.vr)
        if tab is not None:     # draft head on all canvas rows: only the chain needs the rows
            _bt_tau_r_kernel[(NB,)](temp, nact, v.w, v.s, nt, seed, v.taub, tok_v, v.amax, self.need, tab,
                                    TB=tab.numel() // 7, NTP=v.ntp, CC=nc, OFF=off, num_warps=4, **v.vr)
            return
        _bt_tau_g_kernel[(NB,)](temp, nact, v.w, v.s, nt, seed, v.taub, tok_v, v.amax, self.need, *gather, NTP=v.ntp,
                                K=gather[0].shape[1], CC=nc, OFF=off, num_warps=4, **v.vr)
