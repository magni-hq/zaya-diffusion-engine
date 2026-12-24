"""Batched decode attention with a balanced split schedule: with the same number of key ranges
per request, one long request in a batch of short ones would set the kernel time.

Here the work unit is CH consecutive key blocks of one request, CH chosen on the device so the whole batch makes about
TARGET units per kv head: every CTA streams about the same number of K/V bytes whatever the context mix. Per unit the
math is the single engine's split attention (4 q heads x 24 rows of a kv head against TMA K/V tiles, online softmax, the
canvas-canvas block folded into the request's first unit); the combine merges a request's units with an online
log-sum-exp in fp32.
"""

from __future__ import annotations

import copy

import torch
import triton
import triton.language as tl

from .batched import _LOG2E
from .battn_gluon import GluonSplit, comb_gl, comb_gl2, comb_list


@triton.jit(do_not_specialize=['NB'])
def _bsched_kernel(pos_ptr, nact_ptr, u_ptr, c_ptr, NB, BN: tl.constexpr, TARGET: tl.constexpr, NBP: tl.constexpr,
                   UP: tl.constexpr):
    """The pass's split schedule (battn_gluon.py::_sched, the same units), once for all layers, the longest units
    first: u[0] = units, u[8 + 8 r ..] = request, first key block, key blocks, unit index (where its partials go), 1 if it
    is its request's only unit. c[0] = requests with more than one unit, c[4 + 4 i ..] = request, first unit, units."""
    bc = tl.arange(0, NBP)
    nact = tl.load(nact_ptr)
    live = (bc < nact) & (bc < NB)
    P = tl.load(pos_ptr + bc, mask=bc < NB, other=0)
    nblk = tl.where(live, (P + 8 + BN - 1) // BN, 0)
    CH = tl.maximum((tl.sum(nblk, 0) + TARGET - 1) // TARGET, 1)
    nch = (nblk + CH - 1) // CH
    ends = tl.cumsum(nch, 0)
    starts = ends - nch
    total = tl.sum(nch, 0)
    w = tl.arange(0, UP)
    b = tl.sum((ends[None, :] <= w[:, None]).to(tl.int32), 1)
    sel = bc[None, :] == b[:, None]
    b0 = (w - tl.sum(tl.where(sel, starts[None, :], 0), 1)) * CH
    nbb = tl.sum(tl.where(sel, nblk[None, :], 0), 1)
    nb = tl.where(w < total, tl.minimum(b0 + CH, nbb) - b0, 0)
    r = tl.sum(((nb[None, :] > nb[:, None]) | ((nb[None, :] == nb[:, None]) & (w[None, :] < w[:, None]))).to(tl.int32), 1)
    m = w < total
    e = u_ptr + 8 + r * 8
    tl.store(e, b, mask=m)
    tl.store(e + 1, b0, mask=m)
    tl.store(e + 2, nb, mask=m)
    tl.store(e + 3, w, mask=m)
    tl.store(e + 4, (nbb <= CH).to(tl.int32), mask=m)
    tl.store(u_ptr, total)
    mm = nch > 1
    ci = tl.cumsum(mm.to(tl.int32), 0) - 1
    ce = c_ptr + 4 + tl.maximum(ci, 0) * 4
    tl.store(ce, bc, mask=mm)
    tl.store(ce + 1, starts, mask=mm)
    tl.store(ce + 2, nch, mask=mm)
    tl.store(c_ptr, tl.sum(mm.to(tl.int32), 0))


class BalancedAttention:
    """Attention of the batched pass (canvas block folded into a request's first unit): a warp-specialized tcgen05
    split kernel on 64-key blocks, then the combine (both kernels/battn_gluon.py)."""
    block_n = 64
    rings = (4, 3)          # K / V blocks in flight per program
    # fewest requests (>= 12) per pass where the split writes the rows of one-unit requests and the combine skips them:
    # 64 / 96 / 128 requests -0.08 / -0.03 / -0.24 ms per pass, bitwise
    one_min = 49
    tab_min = 49            # fewest requests (>= one_min) per pass whose units come from one table per pass (schedule())
    # 49+ requests: units per kv head (same container, ms per pass, recipe / trained drafter, 128 -> 56 units:
    # 64 req 8.71 -> 8.38 / 7.92 -> 7.69, 96 req 11.90 -> 11.35 / 10.41 -> 9.93, 128 req 14.46 -> 13.94 / 12.34 -> 11.99;
    # 32-48 units slower again). Other unit sums, so not bitwise the 128-unit split above 48 requests.
    many_min, many_target = 49, 56

    def __init__(self, bmax: int, device="cuda", pdl: bool = False, nc: int = 16, off: int = 0, nv: int = 8, fill: bool = False):
        self.nv, self.vr = nv, dict(VR=nv) if nv != 8 else {}        # verify rows per request
        self.pdl, self.nc, self.off = pdl, nc, off        # nc: canvas rows per request (even), off: the first one's place
        self.fill = fill and nc < 16      # the canvas rows left out are replaced by copies of the last one, as keys and values
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.gsplit = GluonSplit()
        n = (max(256, self.nsm // 2) + bmax) * 8 * 32
        self.utab = torch.zeros(8 + 8 * 1024, dtype=torch.int32, device=device)
        self.ctab = torch.zeros(4 + 4 * 256, dtype=torch.int32, device=device)
        self.o = torch.zeros(n, 128, dtype=torch.float32, device=device)
        self.m = torch.full((n,), -float("inf"), dtype=torch.float32, device=device)
        self.l = torch.zeros(n, dtype=torch.float32, device=device)
        self.qk_scale = 128 ** -0.5 * _LOG2E

    def schedule(self, pos, nact, NB: int):
        """once per pass, before its first layer"""
        if NB >= self.tab_min:
            tg = self.target(NB)
            _bsched_kernel[(1,)](pos, nact, self.utab, self.ctab, NB, BN=self.block_n, TARGET=tg,
                                 NBP=max(16, triton.next_power_of_2(NB)), UP=triton.next_power_of_2(tg + NB), num_warps=16)

    def target(self, NB: int) -> int:
        """units per kv head: one wave of CTAs up to 35 requests (2 kv heads x units <= SMs, rounding adds <= NB
        units), above that two waves (24 requests -0.22 ms, 40 +0.27 with one wave). The unit count decides how the
        sums over the keys are grouped: the buckets 13 / 15 / 19 take the next one's, so 13 requests get the same bits
        in the 13 and the 14 bucket"""
        if NB in (13, 15, 19):
            NB += 1
        if NB >= self.many_min:
            return self.many_target
        return 128 if NB >= 36 else max(16, self.nsm // 2 - NB)

    def verify_only(self):
        """the same schedule and buffers for a layer without canvas rows"""
        a = copy.copy(self)
        a.nc = 0
        return a

    def __call__(self, q, k_cache, v_cache, kc, vc, pos, slots, nact, out, NB: int, S: int, vb=None):
        """vb [8] fp32: canvas rows see the pass's drafts with these score offsets per query head (trained drafter)"""
        nbp = max(16, triton.next_power_of_2(NB))
        tg = self.target(NB)
        self.gsplit(self, q, k_cache, v_cache, kc, vc, pos, slots, nact, NB, S, tg, nbp, out, vb)
        if NB >= self.tab_min:
            comb_list(self, out, NB)
        elif NB >= 12:     # 2 rows x 1 head per program, the next row's partials loading while a row merges
            comb_gl2(self, pos, nact, out, NB, tg, nbp)
        else:            # 2 heads per program (4 / 8 requests: -0.05 / -0.02 ms per pass)
            comb_gl(self, pos, nact, out, NB, tg, nbp)
        return out
