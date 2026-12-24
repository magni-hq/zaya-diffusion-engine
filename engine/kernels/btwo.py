"""lm_head of the verify rows in two steps for many requests: rows 0 .. K1-1 of every request, then only the rows the
acceptance walk can still reach. Exact: tau = max{i : eta_i <= h_i} with h_i <= w_i, w_i = min(1, w_(i-1) p_(i-1)/q_(i-1))
and p <= 1, so the draft side alone bounds every later w_i by min(1, w_(i-1)/q_(i-1)). With the pass's eta (they are a
function of the seed) the last i that can still pass is known before its target row exists; a later row can neither be
tau nor supply the residual draw. Greedy requests need the later rows only when all of the first drafts matched.

Logits lie compact (row rmap[b, r] of the target tensor), so the row map goes to every kernel that reads them."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .batched import _KEY_ETA

_NEG = tl.constexpr(-3.0e38)


@triton.jit
def _tw_first_kernel(hid_ptr, x_ptr, temp_ptr, nact_ptr, rinv_ptr, cnt_ptr, H: tl.constexpr, K1: tl.constexpr, VR: tl.constexpr = 8):
    """rows 0 .. K1-1 of request b, compact; 1 / T of every row; the row count"""
    b = tl.program_id(0)
    n = tl.load(nact_ptr)
    if b == 0:
        tl.store(cnt_ptr, n * K1)
    if b >= n:
        return
    T = tl.load(temp_ptr + b)
    h = tl.arange(0, H)
    for r in tl.static_range(K1):
        tl.store(x_ptr + (b * K1 + r) * H + h, tl.load(hid_ptr + (b * VR + r) * H + h))
        tl.store(rinv_ptr + b * K1 + r, tl.where(T > 0, 1.0 / T, 1.0))


@triton.jit
def _tw_lse(mx_ptr, se_ptr, NT, rows, rm, NTP: tl.constexpr):
    o = tl.arange(0, NTP)
    msk = rm[:, None] & (o[None, :] < NT)
    off = rows[:, None] * NT + o[None, :]
    mx = tl.load(mx_ptr + off, mask=msk, other=_NEG)
    se = tl.load(se_ptr + off, mask=msk, other=0.0)
    g = tl.max(mx, 1)
    first = tl.min(tl.where((mx == g[:, None]) & msk, o[None, :], NTP), 1)
    return g + tl.log(tl.sum(se * tl.exp(mx - g[:, None]), 1)), g, first


@triton.jit
def _tw_amax(tgt_ptr, V, rows, rm, g, first):
    ix = first[:, None] * 256 + tl.arange(0, 256)[None, :]
    lg = tl.load(tgt_ptr + rows[:, None].to(tl.int64) * V + ix, mask=rm[:, None] & (ix < V), other=_NEG).to(tl.float32)
    return tl.min(tl.where(lg == g[:, None], ix, 2147483647), 1)


@triton.jit
def _tw_walk1_kernel(tgt_ptr, dft_ptr, tok_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, NT, dl_ptr, seed_ptr, lse_ptr,
                     amax_ptr, w_ptr, need_ptr, last_ptr, NTP: tl.constexpr, K1: tl.constexpr, VR: tl.constexpr = 8):
    """w_1 .. w_K1, then last[b] = the last row the walk can still reach"""
    b = tl.program_id(0)
    if b >= tl.load(nact_ptr):
        tl.store(last_ptr + b, 0)
        return
    T = tl.load(temp_ptr + b)
    inv_t = tl.where(T > 0, 1.0 / T, 1.0)
    r = tl.arange(0, 8)
    q = tl.arange(0, K1)
    rows = b * K1 + q
    on = q < K1
    lse_t, g, first = _tw_lse(mx_ptr, se_ptr, NT, rows, on, NTP)
    x = tl.load(tok_ptr + b * 8 + 1 + r, mask=r < VR - 1, other=0)
    if T == 0:
        am = _tw_amax(tgt_ptr, V, rows, on, g, first)
        tl.store(amax_ptr + b * 16 + r, -1)
        tl.store(amax_ptr + b * 16 + q, am)
        miss = tl.sum((am != tl.load(tok_ptr + b * 8 + 1 + q)).to(tl.int32), 0)
        tl.store(last_ptr + b, tl.where(miss == 0, VR - 1, 0))
        return
    dv = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + x, mask=r < VR - 1, other=0.0).to(tl.float32) * inv_t
    lq = dv - tl.load(dl_ptr + b * 8 + r, mask=r < VR - 1, other=0.0)
    tv = tl.load(tgt_ptr + rows.to(tl.int64) * V + tl.load(tok_ptr + b * 8 + 1 + q)).to(tl.float32) * inv_t
    tl.store(lse_ptr + b * 16 + q, lse_t)
    tl.store(lse_ptr + b * 16 + 8 + r, tl.load(dl_ptr + b * 8 + r), mask=r < VR - 1)
    lp = tv - lse_t
    eta = tl.rand(tl.load(seed_ptr + b) + _KEY_ETA, r)
    w = 1.0
    ws = tl.where(r == 0, 1.0, 0.0)
    last = 0
    for i in tl.static_range(1, VR):
        num = 0.0
        if i <= K1:
            num = tl.sum(tl.where(q == i - 1, lp, 0.0), 0)
        w = tl.minimum(w * tl.exp(num - tl.sum(tl.where(r == i - 1, lq, 0.0), 0)), 1.0)
        if i <= K1:
            ws = tl.where(r == i, w, ws)
        e = tl.sum(tl.where(r == i - 1, eta, 0.0), 0)
        last = tl.where(e <= w * 1.001 + 1e-6, i, last)       # (the margin covers rounding)
    tl.store(last_ptr + b, last)
    tl.store(w_ptr + b * 8 + r, ws)
    e1 = tl.sum(tl.where(r[None, :] == r[:, None] - 1, eta[None, :], 0.0), 1)
    bits = tl.sum(tl.where((r >= 1) & (r < K1) & (e1 <= ws * 1.001 + 1e-6), 1 << r, 0), 0)
    tl.store(need_ptr + b, bits)                              # final unless last >= K1 (_tw_walk2_kernel)


@triton.jit
def _tw_pack_kernel(last_ptr, temp_ptr, nact_ptr, rmap_ptr, src_ptr, rinv_ptr, cnt_ptr, NB, NBP: tl.constexpr,
                    K1: tl.constexpr, VR: tl.constexpr = 8):
    """rows K1 .. last[b] behind each other: row map, source rows, 1 / T, count"""
    b = tl.arange(0, NBP)
    on = b < tl.minimum(tl.load(nact_ptr), NB)
    last = tl.load(last_ptr + b, mask=on, other=0)
    n = tl.where(last >= K1, last - K1 + 1, 0)
    st = tl.cumsum(n, 0) - n
    tl.store(cnt_ptr, tl.sum(n, 0))
    T = tl.load(temp_ptr + b, mask=on, other=1.0)
    inv = tl.where(T > 0, 1.0 / T, 1.0)
    P2 = NB * K1
    for r in tl.static_range(8):
        if r < K1:
            tl.store(rmap_ptr + b * 8 + r, b * K1 + r, mask=b < NB)
        else:
            m = on & (r <= last)
            d = st + r - K1
            tl.store(rmap_ptr + b * 8 + r, tl.where(m, P2 + d, 0), mask=b < NB)
            tl.store(src_ptr + d, b * VR + r, mask=m)
            tl.store(rinv_ptr + P2 + d, inv, mask=m)


@triton.jit
def _tw_second_kernel(hid_ptr, x_ptr, src_ptr, cnt_ptr, H: tl.constexpr, R: tl.constexpr):
    n = tl.load(cnt_ptr)
    h = tl.arange(0, H)
    for i in tl.static_range(R):
        d = tl.program_id(0) * R + i
        if d < n:
            tl.store(x_ptr + d * H + h, tl.load(hid_ptr + tl.load(src_ptr + d) * H + h))


@triton.jit
def _tw_walk2_kernel(tgt_ptr, dft_ptr, tok_ptr, temp_ptr, nact_ptr, V, mx_ptr, se_ptr, NT, seed_ptr, lse_ptr, amax_ptr,
                     w_ptr, need_ptr, last_ptr, rmap_ptr, NTP: tl.constexpr, K1: tl.constexpr, VR: tl.constexpr = 8):
    """the walk of the requests with rows in the second step"""
    b = tl.program_id(0)
    last = tl.load(last_ptr + b)
    if (b >= tl.load(nact_ptr)) | (last < K1):
        return
    T = tl.load(temp_ptr + b)
    r = tl.arange(0, 8)
    rows = tl.load(rmap_ptr + b * 8 + r)
    on = (r >= K1) & (r <= last)
    lse_t, g, first = _tw_lse(mx_ptr, se_ptr, NT, rows, on, NTP)
    if T == 0:
        tl.store(amax_ptr + b * 16 + r, _tw_amax(tgt_ptr, V, rows, on, g, first), mask=on)
        return
    tl.store(lse_ptr + b * 16 + r, lse_t, mask=on)
    inv_t = 1.0 / T
    x = tl.load(tok_ptr + b * 8 + 1 + r, mask=r < VR - 1, other=0)
    onj = on & (r < VR - 1)
    tv = tl.load(tgt_ptr + rows.to(tl.int64) * V + x, mask=onj, other=0.0).to(tl.float32) * inv_t
    dv = tl.load(dft_ptr + (b * 7 + r).to(tl.int64) * V + x, mask=onj, other=0.0).to(tl.float32) * inv_t
    ratio = tl.exp((tv - lse_t) - (dv - tl.load(lse_ptr + b * 16 + 8 + r, mask=onj, other=0.0)))
    ws = tl.load(w_ptr + b * 8 + r)
    w = tl.sum(tl.where(r == K1, ws, 0.0), 0)
    for i in tl.static_range(K1 + 1, VR):
        w = tl.where(i <= last, tl.minimum(w * tl.sum(tl.where(r == i - 1, ratio, 0.0), 0), 1.0), 0.0)
        ws = tl.where(r == i, w, ws)
    tl.store(w_ptr + b * 8 + r, ws)
    eta = tl.rand(tl.load(seed_ptr + b) + _KEY_ETA, r)
    e1 = tl.sum(tl.where(r[None, :] == r[:, None] - 1, eta[None, :], 0.0), 1)
    all7 = tl.sum(tl.where((r == VR - 1) & (last == VR - 1) & (e1 <= ws), 1, 0), 0)
    bits = tl.sum(tl.where((r >= 1) & (r <= VR - 2) & (r <= last) & (e1 <= ws * 1.001 + 1e-6), 1 << r, 0), 0)
    tl.store(need_ptr + b, tl.where(all7 > 0, 0, bits))


class TwoStepHead:
    """lm_head + statistics + walk weights of a ManyVerifier mv; logits land compact, self.rmap [bmax, 8] says where"""

    def __init__(self, gemm, mv, bmax: int, H: int, k1: int = 2, device="cuda"):
        i32 = dict(dtype=torch.int32, device=device)
        self.g, self.mv, self.bmax, self.H, self.k1 = gemm, mv, bmax, H, k1
        self.x = torch.zeros(bmax * 8, H, dtype=torch.bfloat16, device=device)
        self.rinv = torch.ones(bmax * 8, dtype=torch.float32, device=device)
        self.rmap, self.src = torch.zeros(bmax * 8, **i32), torch.zeros(bmax * 8, **i32)
        self.last, self.cnt = torch.zeros(bmax, **i32), torch.zeros(2, **i32)

    def __call__(self, NB, hid, logits, dlog, tok_v, temp, nact, seed):
        mv, v, g, k1 = self.mv, self.mv.v, self.g, self.k1
        V, p2, n2 = v.V, NB * k1, NB * (v.nv - k1)
        mx, se = mv.st
        nt = mx.shape[1]
        kw = dict(NTP=triton.next_power_of_2(nt), K1=k1, num_warps=4, **v.vr)
        _tw_first_kernel[(NB,)](hid, self.x, temp, nact, self.rinv, self.cnt, H=self.H, K1=k1, num_warps=4, **v.vr)
        g(self.x, None, logits, p2, (self.rinv, None, mx, se), cnt=self.cnt)
        _tw_walk1_kernel[(NB,)](logits, dlog, tok_v, temp, nact, V, mx, se, nt, mv.dl, seed, v.lse, v.amax, v.w, mv.need,
                                self.last, **kw)
        _tw_pack_kernel[(1,)](self.last, temp, nact, self.rmap, self.src, self.rinv, self.cnt[1:], NB,
                              NBP=triton.next_power_of_2(self.bmax), K1=k1, num_warps=4, **v.vr)
        _tw_second_kernel[(triton.cdiv(n2, 4),)](hid, self.x[p2:], self.src, self.cnt[1:], H=self.H, R=4, num_warps=4)
        g(self.x[p2:], None, logits[p2:], n2, (self.rinv[p2:], None, mx[p2:], se[p2:]), cnt=self.cnt[1:])
        _tw_walk2_kernel[(NB,)](logits, dlog, tok_v, temp, nact, V, mx, se, nt, seed, v.lse, v.amax, v.w, mv.need,
                                self.last, self.rmap, **kw)
