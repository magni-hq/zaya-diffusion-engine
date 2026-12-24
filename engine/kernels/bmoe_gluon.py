"""Grouped (many-row) MXFP8 top-1 MoE for the batched decode pass, explicit tcgen05 (Gluon), same numerics as
kernels/batched.py::GroupedMoE (swap-AB block-scaled MMAs, fp32 accumulation over K in 256-wide steps, MXFP8 act).

Why: the Triton grouped MoE (tl.dot_scaled) waits for every MMA right after issuing it (block scales go through
registers into one tensor-memory buffer), so it sat at ~3.7 TB/s whatever the tiling. Here, as in kernels/moe_gluon.py
(the single-request path), all operands of a K step come by TMA into an NBUF-deep ring, every K step's block scales are
in tensor memory before the first MMA, and the MMAs are issued back to back.

Layout of one layer call (M rows, top-1 route per row, route 16 = skip):
  1. _bmoe_align_gather_kernel (Triton, many CTAs): rows sorted by expert into BT-row tiles (srow[t*BT + i] = row or
     -1, tile_e[t] = expert or -1) and the MXFP8 input rows + scales copied into tile order (xqs, xss). Every CTA
     recomputes the per-expert counts with two histograms (cheap), ranks its own R rows, copies them and writes -1 into
     the padding slots of its SQ-slot range.
  2. stage 1 (grid tiles x 32 column tiles): weight tile = 64 gate rows + the matching 64 up rows of the expert (two
     TMA boxes into one 128-row smem tile), tokens = the BT tile rows; act = silu(g) * u -> MXFP8 in tile order (aq).
  3. stage 2 (grid tiles x 16 column tiles): out[row] = act Wd^T (fp32, scattered to the original rows = o_part,
     consumed by glue's _resnorm_moe_kernel with KS = 1).
Tiles are ordered expert-major, tile index fastest in the grid, so the token tiles of one expert that share a weight
tile run side by side (one HBM read, the rest from L2).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, TensorMemoryScalesLayout,
                                                                 allocate_tensor_memory, fence_async_shared, mbarrier,
                                                                 tcgen05_copy, tcgen05_mma_scaled, tma)

from . import PDL as _PDL
from .moe_gluon import _gdc_launch, _gdc_wait, _scale_reg_layout

_H = ttgl.constexpr(2048)


# ----------------------------------------------------------------------------------------- align + gather (Triton)
@triton.jit(do_not_specialize=['M', 'NB', 'MAXT'])
def _bmoe_align_gather_kernel(route_ptr, nact_ptr, M, NB, MAXT, xq_ptr, xs_ptr, srow_ptr, tile_e_ptr, xqs_ptr, xss_ptr,
                              ntile_ptr, MP: tl.constexpr, BT: tl.constexpr, R: tl.constexpr, SQ: tl.constexpr,
                              MAXTP: tl.constexpr, PAD: tl.constexpr, PDL: tl.constexpr = False, fdc_ptr=None,
                              FDZ: tl.constexpr = 0, CC: tl.constexpr = 16, VR: tl.constexpr = 8):
    g = tl.program_id(0)
    if PDL:   # everything below reads the router's output; stage 1 may launch (it waits for this kernel)
        gdc_wait()
        if FDZ > 0:     # re-arm the one-launch MoE's counters for the launch after this kernel:
            #             the previous launch is complete (behind the wait); the stores are performed (membar.gl)
            #             before this program signals the dependent launch, whose first claims come before its wait
            if g == 0:
                o = tl.arange(0, 128)
                tl.store(fdc_ptr + o, tl.zeros([128], tl.int32), mask=o < FDZ)
                tl.inline_asm_elementwise("membar.gl; mov.u32 $0, $1;", "=r,r", [g], dtype=tl.int32, is_pure=False,
                                          pack=1)
            tl.debug_barrier()
        gdc_launch_dependents()
    elif FDZ > 0:
        if g == 0:
            o = tl.arange(0, 128)
            tl.store(fdc_ptr + o, tl.zeros([128], tl.int32), mask=o < FDZ)
    _align_body(g, route_ptr, nact_ptr, M, NB, MAXT, xq_ptr, xs_ptr, srow_ptr, tile_e_ptr, xqs_ptr, xss_ptr, ntile_ptr,
                MP, BT, R, SQ, MAXTP, PAD, CC, VR)


@triton.jit
def _align_body(g, route_ptr, nact_ptr, M, NB, MAXT, xq_ptr, xs_ptr, srow_ptr, tile_e_ptr, xqs_ptr, xss_ptr, ntile_ptr,
                MP: tl.constexpr, BT: tl.constexpr, R: tl.constexpr, SQ: tl.constexpr, MAXTP: tl.constexpr,
                PAD: tl.constexpr, CC: tl.constexpr, VR: tl.constexpr = 8):
    """program g of the align + gather"""
    # this program's MXFP8 rows + scales loaded first (not masked by the route): the row copy's load round trip
    # overlaps the routes'
    rh = g * R + tl.arange(0, R)
    srh = tl.where(rh < M, rh, 0).to(tl.int64)
    kh = tl.arange(0, 2048)
    xh = tl.load(xq_ptr + srh[:, None] * 2048 + kh[None, :])
    k16h = tl.arange(0, 16)
    xsh = tl.load(xs_ptr.to(tl.pointer_type(tl.int32)) + srh[:, None] * 16 + k16h[None, :])
    nact = 0
    if PAD:
        nact = tl.load(nact_ptr)
    m = tl.arange(0, MP)
    rt = tl.load(route_ptr + m, mask=m < M, other=31)
    if PAD:   # rows of padding requests (batch position >= nact) take no expert
        req = tl.where(m < NB * VR, m // VR, (m - NB * VR) // CC)
        rt = tl.where(req < nact, rt, 31)
    rt = tl.where((rt >= 0) & (rt < 16), rt, 31)
    e32 = tl.arange(0, 32)
    cnt = tl.where(e32 < 16, tl.histogram(rt, 32), 0)
    pre = tl.where(e32 < 16, tl.histogram(tl.where(m < g * R, rt, 31), 32), 0)
    nt = (cnt + BT - 1) // BT
    ends = tl.cumsum(nt, 0)
    starts = ends - nt
    # this program's R rows: rank within their expert, slot, copy into tile order
    r = g * R + tl.arange(0, R)
    rr = tl.load(route_ptr + r, mask=r < M, other=31)
    if PAD:
        rq = tl.where(r < NB * VR, r // VR, (r - NB * VR) // CC)
        rr = tl.where(rq < nact, rr, 31)
    valid = (rr >= 0) & (rr < 16) & (r < M)
    oh = ((rr[:, None] == e32[None, :]) & valid[:, None]).to(tl.int32)
    rank = tl.sum(tl.cumsum(oh, 0) * oh, 1) - 1
    base = tl.sum(oh * (starts * BT + pre)[None, :], 1)
    slot = base + rank
    tl.store(srow_ptr + slot, r, mask=valid)
    dst = tl.where(valid, slot, 0).to(tl.int64)
    k = tl.arange(0, 2048)
    tl.store(xqs_ptr + dst[:, None] * 2048 + k[None, :], xh, mask=valid[:, None])
    d32 = xss_ptr.to(tl.pointer_type(tl.int32))
    k16 = tl.arange(0, 16)
    tl.store(d32 + dst[:, None] * 16 + k16[None, :], xsh, mask=valid[:, None])
    # padding slots of this program's slot range -> -1
    # per tile of the range ([SQ / BT, 32] work instead of [SQ, 32]; same slots)
    ti = g * (SQ // BT) + tl.arange(0, SQ // BT)
    tte = tl.sum((ends[None, :] <= ti[:, None]).to(tl.int32), 1)
    tsel = e32[None, :] == tte[:, None]
    fill = tl.where(tte < 16, tl.sum(tl.where(tsel, cnt[None, :], 0), 1)
                    - (ti - tl.sum(tl.where(tsel, starts[None, :], 0), 1)) * BT, 0)
    jj = tl.arange(0, BT)
    s2 = ti[:, None] * BT + jj[None, :]
    tl.store(srow_ptr + s2, tl.full([SQ // BT, BT], -1, tl.int32),
             mask=(jj[None, :] >= fill[:, None]) & (s2 < MAXT * BT))
    tl.store(tile_e_ptr + ti, tl.where(tte < 16, tte, -1), mask=ti < MAXT)    # (not in program 0 below)
    if g == 0:
        tl.store(ntile_ptr, tl.sum(nt, 0))


@gluon.jit
def _issue(w_desc, x_desc, r0, r1, xrow, k, bar, ws, xs, BT: ttgl.constexpr, BK: ttgl.constexpr):
    """TK: weights pre-tiled (tile_w64: every [64, BK] box one contiguous block, 2048/BK boxes per 64 rows)."""
    mbarrier.expect(bar, 128 * BK + BT * BK)
    tma.async_load(w_desc, [((r0 // 64) * (2048 // BK) + k // BK) * 64, 0], bar, ws.slice(0, 64, dim=0))
    tma.async_load(w_desc, [((r1 // 64) * (2048 // BK) + k // BK) * 64, 0], bar, ws.slice(64, 64, dim=0))
    tma.async_load(x_desc, [xrow, k], bar, xs)


@gluon.jit
def _smid(dep):
    return ttgl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [dep], dtype=ttgl.int32, is_pure=False, pack=1)


# ------------------------------------------------------------------------------------- persistent Gluon stages
@gluon.jit
def _pitem(idx, ntiles, tile_e_ptr, STAGE: ttgl.constexpr, BT: ttgl.constexpr):
    """work item idx -> (token tile t, column tile c, weight rows r0 | r1, first token row); column-major over tiles so
    the token tiles of one expert that share a weight tile are processed side by side"""
    t = idx % ntiles
    c = idx // ntiles
    e = ttgl.load(tile_e_ptr + t)
    if STAGE == 1:
        r0 = e * 4096 + c * 64
        r1 = r0 + 2048
        wb = e * 32 + c
    else:
        r0 = e * 2048 + c * 128
        r1 = r0 + 64
        wb = e * 16 + c
    return t, c, r0, r1, t * BT, wb


@gluon.jit
def _pkstep(k: ttgl.constexpr, a_d, b_d, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar,
            mma_bar, acc_t, BT: ttgl.constexpr, BK: ttgl.constexpr, NBUF: ttgl.constexpr):
    """K step k of an item: wait for its slot, MMA, wait for that MMA and refill the slot with step k + NBUF (of this
    item, or of the next item: the ring streams across item boundaries). NK / NBUF is even, so slot phases are
    static."""
    NK: ttgl.constexpr = 2048 // BK
    s: ttgl.constexpr = k % NBUF
    ph: ttgl.constexpr = (k // NBUF) & 1
    mbarrier.wait(ld_bar.index(s), ph)
    tcgen05_mma_scaled(w_s.slice(s * 128, 128, dim=0), x_s.slice(s * BT, BT, dim=0).permute((1, 0)), acc_t, a_d, b_d,
                       "e4m3", "e4m3", use_acc=k > 0, mbarriers=[mma_bar.index(s)])
    mbarrier.wait(mma_bar.index(s), ph)
    if k + NBUF < NK:
        _issue(w_desc, x_desc, r0, r1, xrow, (k + NBUF) * BK, ld_bar.index(s), w_s.slice(s * 128, 128, dim=0),
               x_s.slice(s * BT, BT, dim=0), BT, BK)
    else:
        if has_next:
            _issue(w_desc, x_desc, n0, n1, nxrow, (k + NBUF - NK) * BK, ld_bar.index(s), w_s.slice(s * 128, 128, dim=0),
                   x_s.slice(s * BT, BT, dim=0), BT, BK)


@gluon.jit
def _pscales(ws_desc, xs_desc, xrow, wb, sc_bar, wsc_s, xsc_s, BT: ttgl.constexpr):
    mbarrier.expect(sc_bar, 128 * 64 + BT * 64)
    # pre-shuffled weight scales: the item's 8 KiB in tcgen05.cp order, one box
    tma.async_load(ws_desc, [wb * 32, 0], sc_bar, wsc_s)
    tma.async_load(xs_desc, [xrow, 0], sc_bar, xsc_s)


@gluon.jit
def _pst(a_d, b_d, wv, xv, i: ttgl.constexpr, C: ttgl.constexpr, b_l: ttgl.constexpr):
    tcgen05_copy(wv.slice(i * C, C, dim=1), a_d)
    b_d.store(xv.slice(i * C, C, dim=1).load(b_l))


@gluon.jit
def _bmoe_persist_kernel(x_desc, xs_desc, srow_ptr, tile_e_ptr, ntile_ptr, w_desc, ws_desc, out_ptr, os_ptr,
                         STAGE: ttgl.constexpr, NC: ttgl.constexpr, BT: ttgl.constexpr, BK: ttgl.constexpr,
                         NBUF: ttgl.constexpr, PDL: ttgl.constexpr):
    """Persistent stage 1 (STAGE 1: out = aq, os = as, tile order) or stage 2 (STAGE 2: out = o_part rows via srow):
    CTA p takes items p, p + G, ...; the weight/activation ring and the block scales are fetched one item ahead."""
    NK: ttgl.constexpr = 2048 // BK
    ttgl.static_assert(NK == 8)
    ttgl.static_assert((NBUF == 2) or (NBUF == 4))
    C: ttgl.constexpr = BK // 32
    NW: ttgl.constexpr = ttgl.num_warps()
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    w_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF * 128, BK], w_desc.layout)
    x_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF * BT, BK], x_desc.layout)
    wsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [32, 256], ws_desc.layout)
    xsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [BT, 64], xs_desc.layout)
    EPL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0, 1])
    if STAGE == 1:
        ep_s = ttgl.allocate_shared_memory(ttgl.float32, [128, BT], EPL)
    ld_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    mma_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    sc_bar = mbarrier.allocate_mbarrier()
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ld_bar.index(i), count=1)
        mbarrier.init(mma_bar.index(i), count=1)
    mbarrier.init(sc_bar, count=1)
    fence_async_shared()
    acc_t = allocate_tensor_memory(ttgl.float32, [128, BT], TensorMemoryLayout([128, BT], col_stride=1))
    SL: ttgl.constexpr = TensorMemoryScalesLayout()
    a0 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a1 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a2 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a3 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a4 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a5 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a6 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    a7 = allocate_tensor_memory(ttgl.uint8, [128, C], SL)
    b0 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b1 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b2 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b3 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b4 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b5 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b6 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b7 = allocate_tensor_memory(ttgl.uint8, [BT, C], SL)
    b_l: ttgl.constexpr = ttgl.constexpr(_scale_reg_layout(BT, C, NW))
    PL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    # offset = kc*512 + l*16 + q*4 + c4 for row q*32 + l, column kc*4 + c4 (MX scale chunks)
    CHL: ttgl.constexpr = ttgl.SharedLinearLayout(
        offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8],
                      [0, 16], [0, 32]])
    wv = wsc_s._reinterpret(ttgl.uint8, [128, 64], CHL)
    xv = xsc_s._reinterpret(ttgl.uint8, [BT, 64], PL)
    # PDL. Stage 1: wait for the align kernel, then let stage 2 launch. Stage 2: the work list (align's output, final
    # before stage 1 began) and the first item's weights + weight scales are fetched before the wait on stage 1; only
    # the activation loads come after it.
    if PDL:
        if STAGE == 1:
            _gdc_wait()
            _gdc_launch()
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    if pid < nitems:
        t, c, r0, r1, xrow, wb = _pitem(pid, ntiles, tile_e_ptr, STAGE, BT)
        if PDL and STAGE == 2:
            mbarrier.expect(sc_bar, 128 * 64 + BT * 64)
            tma.async_load(ws_desc, [wb * 32, 0], sc_bar, wsc_s)
            for i in ttgl.static_range(NBUF):
                mbarrier.expect(ld_bar.index(i), 128 * BK + BT * BK)
                tma.async_load(w_desc, [((r0 // 64) * (2048 // BK) + i) * 64, 0], ld_bar.index(i),
                               w_s.slice(i * 128, 64, dim=0))
                tma.async_load(w_desc, [((r1 // 64) * (2048 // BK) + i) * 64, 0], ld_bar.index(i),
                               w_s.slice(i * 128 + 64, 64, dim=0))
            _gdc_wait()
            _gdc_launch()
            tma.async_load(xs_desc, [xrow, 0], sc_bar, xsc_s)
            for i in ttgl.static_range(NBUF):
                tma.async_load(x_desc, [xrow, i * BK], ld_bar.index(i), x_s.slice(i * BT, BT, dim=0))
        else:
            _pscales(ws_desc, xs_desc, xrow, wb, sc_bar, wsc_s, xsc_s, BT)
            for i in ttgl.static_range(NBUF):
                _issue(w_desc, x_desc, r0, r1, xrow, i * BK, ld_bar.index(i), w_s.slice(i * 128, 128, dim=0),
                       x_s.slice(i * BT, BT, dim=0), BT, BK)
    else:
        if PDL and STAGE == 2:
            _gdc_wait()
            _gdc_launch()
    nmine = (nitems - pid + G - 1) // G
    for it in range(nmine):
        idx = pid + it * G
        t, c, r0, r1, xrow, wb = _pitem(idx, ntiles, tile_e_ptr, STAGE, BT)
        has_next = idx + G < nitems
        t2, c2, n0, n1, nxrow, nwb = _pitem(ttgl.minimum(idx + G, nitems - 1), ntiles, tile_e_ptr, STAGE, BT)
        # this item's block scales -> tensor memory (the previous item's MMAs are all complete)
        mbarrier.wait(sc_bar, it & 1)
        _pst(a0, b0, wv, xv, 0, C, b_l)
        _pst(a1, b1, wv, xv, 1, C, b_l)
        _pst(a2, b2, wv, xv, 2, C, b_l)
        _pst(a3, b3, wv, xv, 3, C, b_l)
        _pst(a4, b4, wv, xv, 4, C, b_l)
        _pst(a5, b5, wv, xv, 5, C, b_l)
        _pst(a6, b6, wv, xv, 6, C, b_l)
        _pst(a7, b7, wv, xv, 7, C, b_l)
        ttgl.barrier()
        fence_async_shared()
        _pkstep(0, a0, b0, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        if has_next:      # the next item's scales stream in during this item's K loop (the copies above are done:
            _pscales(ws_desc, xs_desc, nxrow, nwb, sc_bar, wsc_s, xsc_s, BT)   # MMA 0 completed)
        _pkstep(1, a1, b1, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(2, a2, b2, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(3, a3, b3, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(4, a4, b4, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(5, a5, b5, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(6, a6, b6, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        _pkstep(7, a7, b7, w_desc, x_desc, r0, r1, xrow, n0, n1, nxrow, has_next, w_s, x_s, ld_bar, mma_bar, acc_t, BT,
                BK, NBUF)
        acc_l: ttgl.constexpr = acc_t.get_reg_layout()
        acc = acc_t.load(acc_l)
        if STAGE == 1:
            # rows [0, 64) = gate, [64, 128) = up of intermediate columns c*64 + [0, 64); columns = tokens
            ep_s.store(acc)
            ttgl.barrier()
            LE: ttgl.constexpr = ttgl.BlockedLayout([8, 1], [4, 8], [1, NW], [0, 1])
            jj = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LE))
            mm = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, LE))
            srt = (xrow + mm).to(ttgl.int64)
            for grp in ttgl.static_range(2):
                gt = ep_s.slice(grp * 32, 32, dim=0).load(LE)
                up = ep_s.slice(64 + grp * 32, 32, dim=0).load(LE)
                act = gt / (1.0 + ttgl.exp(-gt)) * up                                    # [32 cols j, BT rows m]
                amax = ttgl.maximum(ttgl.max(ttgl.abs(act), 0), 1.1754943508222875e-38)
                sb = ttgl.minimum(ttgl.maximum(ttgl.ceil(ttgl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
                q = (act / ttgl.exp2(sb - 127.0)[None, :]).to(ttgl.float8e4nv)
                col = c * 64 + grp * 32
                ttgl.store(out_ptr + srt[None, :] * 2048 + col + jj[:, None], q)
                ttgl.store(os_ptr + srt * 64 + col // 32, sb.to(ttgl.uint8))
        else:
            rn = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, acc_l))
            cm = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, acc_l))
            rows = ttgl.load(srow_ptr + xrow + cm)
            ok = rows >= 0
            dst = ttgl.maximum(rows, 0).to(ttgl.int64)
            ttgl.store(out_ptr + dst[None, :] * 2048 + c * 128 + rn[:, None], acc, mask=ok[None, :])
    for i in ttgl.static_range(NBUF):
        mbarrier.invalidate(ld_bar.index(i))
        mbarrier.invalidate(mma_bar.index(i))
    mbarrier.invalidate(sc_bar)


@gluon.jit
def _fitem(idx, N1, tile_e_ptr, BT: ttgl.constexpr):
    """fused work item idx -> (stage 1?, token tile t, weight rows r0 | r1, first token row, scale item wb).
    Items [0, N1): stage 1 (32 column tiles per token tile), then stage 2 (16 per token tile), token-tile-major: a
    token tile's column items are consecutive, so its stage-2 items become ready early."""
    s1 = (idx < N1).to(ttgl.int32)
    if s1 != 0:
        t = idx // 32
        c = idx % 32
        e = ttgl.load(tile_e_ptr + t)
        r0 = e * 4096 + c * 64
        r1 = r0 + 2048
        wb = e * 32 + c
    else:
        j = idx - N1
        t = j // 16
        c = j % 16
        e = ttgl.load(tile_e_ptr + t)
        r0 = e * 2048 + c * 128
        r1 = r0 + 64
        wb = e * 16 + c
    return s1, t, c, r0, r1, t * BT, wb


# ---------------------------------------------- both stages in one persistent dynamic-queue kernel (decode)
@gluon.jit
def _fd_w(s1, w1_desc, w2_desc, r0, r1, k: ttgl.constexpr, bar, ws, BK: ttgl.constexpr):
    """weight boxes of K step k (tile_w64 copies: [64, BK] box (r, k) at row ((r / 64) * (2048 / BK) + k) * 64)"""
    if s1 != 0:
        tma.async_load(w1_desc, [((r0 // 64) * (2048 // BK) + k) * 64, 0], bar, ws.slice(0, 64, dim=0))
        tma.async_load(w1_desc, [((r1 // 64) * (2048 // BK) + k) * 64, 0], bar, ws.slice(64, 64, dim=0))
    else:
        tma.async_load(w2_desc, [((r0 // 64) * (2048 // BK) + k) * 64, 0], bar, ws.slice(0, 64, dim=0))
        tma.async_load(w2_desc, [((r1 // 64) * (2048 // BK) + k) * 64, 0], bar, ws.slice(64, 64, dim=0))


@gluon.jit
def _fd_x(s1, x1_desc, x2_desc, xrow, k: ttgl.constexpr, bar, xs, BK: ttgl.constexpr):
    if s1 != 0:
        tma.async_load(x1_desc, [xrow, k * BK], bar, xs)
    else:
        tma.async_load(x2_desc, [xrow, k * BK], bar, xs)


@gluon.jit
def _fd_wsc(s1, ws1_desc, ws2_desc, wb, bar, wsc_s):
    if s1 != 0:
        tma.async_load(ws1_desc, [wb * 32, 0], bar, wsc_s)
    else:
        tma.async_load(ws2_desc, [wb * 32, 0], bar, wsc_s)


@gluon.jit
def _fd_xsc(s1, xs1_desc, xs2_desc, xrow, bar, xsc_s):
    if s1 != 0:
        tma.async_load(xs1_desc, [xrow, 0], bar, xsc_s)
    else:
        tma.async_load(xs2_desc, [xrow, 0], bar, xsc_s)


@gluon.jit
def _fd_ld(ptr):
    """relaxed gpu-scope load by every thread (L2, not L1): a value another thread / CTA wrote"""
    return ttgl.inline_asm_elementwise("ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", [ptr], dtype=ttgl.int32,
                                       is_pure=False, pack=1)


@gluon.jit
def _fd_wait(cnt_ptr, t, MAXTP: ttgl.constexpr):
    """spin (relaxed loads, every thread) until tile t's 32 stage-1 items are published; bounded: after 2^20 polls
    (~0.7 s) the error word cnt[MAXTP - 1] is set and the wait gives up (wrong output instead of a wedged GPU)"""
    v = _fd_ld(cnt_ptr + 2 + t)
    n = v * 0
    while (v < 32) & (n < 1048576):
        v = _fd_ld(cnt_ptr + 2 + t)
        n += 1
    if v < 32:
        ttgl.atomic_add(cnt_ptr + MAXTP - 1, 1, sem="relaxed", scope="gpu")


@gluon.jit
def _fd_ldu(ptr):
    """relaxed gpu-scope load of a word another CTA updates, made CTA-uniform (min over every thread's load): warps
    that read a counter at slightly different times would otherwise take different control paths around barriers"""
    NW: ttgl.constexpr = ttgl.num_warps()
    L: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [NW], [0])
    p = ptr + ttgl.zeros([32 * NW], ttgl.int32, layout=L)
    v = ttgl.inline_asm_elementwise("ld.relaxed.gpu.global.u32 $0, [$1];", "=r,l", [p], dtype=ttgl.int32,
                                    is_pure=False, pack=1)
    return ttgl.min(v, 0)


@gluon.jit
def _fd_kstep(k: ttgl.constexpr, a_d, b_d, cs1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow,
              has_next, n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT: ttgl.constexpr, BK: ttgl.constexpr,
              NBUF: ttgl.constexpr):
    NK: ttgl.constexpr = 2048 // BK
    s: ttgl.constexpr = k % NBUF
    ph: ttgl.constexpr = (k // NBUF) & 1
    mbarrier.wait(ld_bar.index(s), ph)
    tcgen05_mma_scaled(w_s.slice(s * 128, 128, dim=0), x_s.slice(s * BT, BT, dim=0).permute((1, 0)), acc_t, a_d, b_d,
                       "e4m3", "e4m3", use_acc=k > 0, mbarriers=[mma_bar.index(s)])
    mbarrier.wait(mma_bar.index(s), ph)
    if k + NBUF < NK:
        mbarrier.expect(ld_bar.index(s), 128 * BK + BT * BK)
        _fd_w(cs1, w1_desc, w2_desc, r0, r1, k + NBUF, ld_bar.index(s), w_s.slice(s * 128, 128, dim=0), BK)
        _fd_x(cs1, x1_desc, x2_desc, xrow, k + NBUF, ld_bar.index(s), x_s.slice(s * BT, BT, dim=0), BK)
    else:
        if has_next != 0:
            mbarrier.expect(ld_bar.index(s), 128 * BK + BT * BK)
            _fd_w(ns1, w1_desc, w2_desc, n0, n1, k + NBUF - NK, ld_bar.index(s), w_s.slice(s * 128, 128, dim=0), BK)
            if n_ready != 0:
                _fd_x(ns1, x1_desc, x2_desc, nxrow, k + NBUF - NK, ld_bar.index(s), x_s.slice(s * BT, BT, dim=0), BK)


@gluon.jit
def _fdw_sget(buf, s):
    """scalar read of mailbox s of a pair of int32 [32] smem mailboxes (all 32 entries hold the value)"""
    L: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [ttgl.num_warps()], [0])
    v = ttgl.max(buf[0].load(L), 0)
    if s != 0:
        v = ttgl.max(buf[1].load(L), 0)
    return v


@gluon.jit
def _fdw_sput(buf, s, v):
    L: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [ttgl.num_warps()], [0])
    x = ttgl.full([32], 0, ttgl.int32, layout=L) + v
    if s == 0:
        buf[0].store(x)
    else:
        buf[1].store(x)


@gluon.jit
def _fdw_ctl(cnt_ptr, ntile_ptr, clm_s, pub_s, clm_rdy, clm_free, pub_rdy, pub_free, req_bar, PDL: ttgl.constexpr):
    """control warp of an item pipeline (_bmoe_fdw_kernel): claims the pipeline's items from the device counter cnt[0]
    -- claim j (the pipeline's item j) in mailbox j % 2; claim 0 before the PDL wait (the counter was re-armed by the
    previous launch, complete before this grid launched), claim 1 once item 0 is known to exist, claim j + 2 when item j
    is finished -- and publishes each finished stage-1 item on its token tile's counter cnt[2 + t] (gpu fence,
    cumulative over the pipeline's barrier + mailbox handoff, then a relaxed add). Every item is claimed by a running
    pipeline (no static first item that a not-yet-resident CTA would hold while others wait on its tile). Its blocking
    atomics / fences never stall the warps that wait on the TMA / MMA barriers."""
    i0 = ttgl.atomic_add(cnt_ptr, 1, sem="relaxed", scope="gpu")
    _fdw_sput(clm_s, 0, i0)
    mbarrier.arrive(clm_rdy.index(0), count=1)
    if PDL:
        _gdc_wait()
    N = ttgl.load(ntile_ptr) * 48
    # claim item i + 1 only when the main partition asks for it (K step KC of item i): the next item is
    #        bound to this CTA ~half an item before it starts instead of a whole item (list scheduling)
    i = 0
    while i0 < N:
        s = i % 2
        mbarrier.wait(req_bar.index(s), (i // 2) & 1)
        j = i + 1
        if j >= 2:
            mbarrier.wait(clm_free.index(j % 2), ((j - 2) // 2) & 1)
        nx = ttgl.atomic_add(cnt_ptr, 1, sem="relaxed", scope="gpu")
        _fdw_sput(clm_s, j % 2, nx)
        mbarrier.arrive(clm_rdy.index(j % 2), count=1)
        mbarrier.wait(pub_rdy.index(s), (i // 2) & 1)      # item i finished (its stores behind the handoff)
        t = _fdw_sget(pub_s, s)
        mbarrier.arrive(pub_free.index(s), count=1)
        if t >= 0:
            ttgl.inline_asm_elementwise(
                "{ .reg .pred p; .reg .u32 r; mov.u32 r, %laneid; setp.eq.u32 p, r, 0; @p fence.acq_rel.gpu; "
                "@p red.relaxed.gpu.global.add.s32 [$1], 1; mov.u32 $0, 0; }",
                "=r,l", [cnt_ptr + 2 + t], dtype=ttgl.int32, is_pure=False, pack=1)
        i0 = nx
        i += 1
    i0 = N + 0
    i1 = N + 0
    if i0 < N:     # (a claimed item must be processed: claim 1 only behind a real item 0)
        i1 = ttgl.atomic_add(cnt_ptr, 1, sem="relaxed", scope="gpu")
        _fdw_sput(clm_s, 1, i1)
        mbarrier.arrive(clm_rdy.index(1), count=1)
    i = 0
    while i0 < N:
        s = i % 2
        mbarrier.wait(pub_rdy.index(s), (i // 2) & 1)      # item i finished (its stores behind the handoff)
        t = _fdw_sget(pub_s, s)
        mbarrier.arrive(pub_free.index(s), count=1)
        i2 = N + 0
        if i1 < N:        # claim j = i + 2 (mailbox j % 2, freed when the pipeline read claim i)
            j = i + 2
            mbarrier.wait(clm_free.index(j % 2), ((j - 2) // 2) & 1)
            i2 = ttgl.atomic_add(cnt_ptr, 1, sem="relaxed", scope="gpu")
            _fdw_sput(clm_s, j % 2, i2)
            mbarrier.arrive(clm_rdy.index(j % 2), count=1)
        if t >= 0:
            ttgl.inline_asm_elementwise(
                "{ .reg .pred p; .reg .u32 r; mov.u32 r, %laneid; setp.eq.u32 p, r, 0; @p fence.acq_rel.gpu; "
                "@p red.relaxed.gpu.global.add.s32 [$1], 1; mov.u32 $0, 0; }",
                "=r,l", [cnt_ptr + 2 + t], dtype=ttgl.int32, is_pure=False, pack=1)
        i0 = i1
        i1 = i2
        i += 1


@gluon.jit
def _fdw_req(it, req_bar, KC: ttgl.constexpr, k: ttgl.constexpr):
    """late claims: at K step KC of item it, ask the control warp to claim item it + 1 now"""
    if k == KC:
        mbarrier.arrive(req_bar.index(it % 2), count=1)


@gluon.jit
def _fdw_next(it, clm_s, clm_rdy, clm_free, N, N1, tile_e_ptr, cnt_ptr, sc_bar, ws1_desc, ws2_desc, xs1_desc, xs2_desc,
              wsc_s, xsc_s, BT: ttgl.constexpr, MAXTP: ttgl.constexpr):
    """read claim it + 1 (mailbox (it + 1) % 2), decode it, check its tile, start its scale loads"""
    js = (it + 1) % 2
    mbarrier.wait(clm_rdy.index(js), ((it + 1) // 2) & 1)
    nxt = _fdw_sget(clm_s, js)
    ttgl.barrier()
    mbarrier.arrive(clm_free.index(js), count=1)
    has_next = (nxt < N).to(ttgl.int32)
    ns1, nt_, nc_, n0, n1, nxrow, nwb = _fitem(ttgl.minimum(nxt, N - 1), N1, tile_e_ptr, BT)
    n_ready = ((ns1 != 0) | (_fd_ldu(cnt_ptr + 2 + ttgl.minimum(nt_, MAXTP - 3)) >= 32)).to(ttgl.int32)
    if has_next != 0:   # the next item's scales stream in during this item's K loop (MMA 0 done: copies done)
        mbarrier.expect(sc_bar, 128 * 64 + BT * 64)
        _fd_wsc(ns1, ws1_desc, ws2_desc, nwb, sc_bar, wsc_s)
        if n_ready != 0:
            _fd_xsc(ns1, xs1_desc, xs2_desc, nxrow, sc_bar, xsc_s)
    return nxt, has_next, ns1, nt_, n0, n1, nxrow, n_ready


@gluon.jit
def _fdw_main(x1_desc, xs1_desc, x2_desc, xs2_desc, srow_ptr, tile_e_ptr, ntile_ptr, w1_desc, ws1_desc, w2_desc,
              ws2_desc, aq_ptr, as_ptr, out_ptr, cnt_ptr, w_s, x_s, wsc_s, xsc_s, ep_s, ld_bar, mma_bar, sc_bar, acc_t,
              sa, sb, clm_s, pub_s, clm_rdy, clm_free, pub_rdy, pub_free, req_bar, BT: ttgl.constexpr,
              BK: ttgl.constexpr, NBUF: ttgl.constexpr, MAXTP: ttgl.constexpr, PDL: ttgl.constexpr,
              KC: ttgl.constexpr = 0, OUT16: ttgl.constexpr = False):
    """main partition of _bmoe_fdw_kernel (4 warps): per item (claimed by the control warp) the TMA ring / MMA K loop /
    epilogue of _bmoe_persist_kernel. Each K step's block scales go to tensor memory just before its MMA (steps 5-7
    before MMA 5: its completion frees the scale smem for the next item's loads at KU = 6), not all before MMA 0 (the
    item's first MMAs no longer wait for 8 serial tcgen05.st + wait::st). OUT16: bf16(acc) is stored (the value the
    post-MoE norm rounds the fp32 output to); the stage-2 epilogue through ep_s (16-byte token-row stores instead of 32
    scattered 2-byte stores per thread)"""
    C: ttgl.constexpr = BK // 32
    NW: ttgl.constexpr = ttgl.num_warps()
    a0 = sa[0]
    a1 = sa[1]
    a2 = sa[2]
    a3 = sa[3]
    a4 = sa[4]
    a5 = sa[5]
    a6 = sa[6]
    a7 = sa[7]
    b0 = sb[0]
    b1 = sb[1]
    b2 = sb[2]
    b3 = sb[3]
    b4 = sb[4]
    b5 = sb[5]
    b6 = sb[6]
    b7 = sb[7]
    b_l: ttgl.constexpr = ttgl.constexpr(_scale_reg_layout(BT, C, NW))
    PL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    CHL: ttgl.constexpr = ttgl.SharedLinearLayout(
        offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8],
                      [0, 16], [0, 32]])
    wv = wsc_s._reinterpret(ttgl.uint8, [128, 64], CHL)
    xv = xsc_s._reinterpret(ttgl.uint8, [BT, 64], PL)
    if PDL:
        _gdc_wait()
    ntiles = ttgl.load(ntile_ptr)
    mbarrier.wait(clm_rdy.index(0), 0)          # item 0 (claimed by the control warp before the PDL wait)
    cur = _fdw_sget(clm_s, 0)
    ttgl.barrier()
    mbarrier.arrive(clm_free.index(0), count=1)
    N1 = ntiles * 32
    N = N1 + ntiles * 16
    if cur < N:
        s1, t, c, r0, r1, xrow, wb = _fitem(cur, N1, tile_e_ptr, BT)
        if s1 == 0:     # (tiny batches only: more CTAs than stage-1 items) wait for the tile
            _fd_wait(cnt_ptr, t, MAXTP)
        mbarrier.expect(sc_bar, 128 * 64 + BT * 64)
        _fd_wsc(s1, ws1_desc, ws2_desc, wb, sc_bar, wsc_s)
        _fd_xsc(s1, xs1_desc, xs2_desc, xrow, sc_bar, xsc_s)
        for i in ttgl.static_range(NBUF):
            mbarrier.expect(ld_bar.index(i), 128 * BK + BT * BK)
            _fd_w(s1, w1_desc, w2_desc, r0, r1, i, ld_bar.index(i), w_s.slice(i * 128, 128, dim=0), BK)
            _fd_x(s1, x1_desc, x2_desc, xrow, i, ld_bar.index(i), x_s.slice(i * BT, BT, dim=0), BK)
    it = 0
    while cur < N:
        s1, t, c, r0, r1, xrow, wb = _fitem(cur, N1, tile_e_ptr, BT)
        # this item's block scales -> tensor memory (the previous item's MMAs are all complete)
        mbarrier.wait(sc_bar, it & 1)
        tcgen05_copy(wv.slice(0 * C, C, dim=1), a0)
        b0.store(xv.slice(0 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        # (the next item is not known yet: steps before KU refill this item's own slots)
        has_next = it * 0
        n_ready = it * 0
        ns1 = it * 0
        n0 = r0
        n1 = r1
        nxrow = xrow
        nxt = N + it * 0
        nt_ = t
        # the next item (claim it + 1, posted by the control warp: when this item
        # reached K step KC) is read before K step KU; its scales stream in during this item's K loop
        _fdw_req(it, req_bar, KC, 0)
        _fd_kstep(0, a0, b0, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fdw_req(it, req_bar, KC, 1)
        # this step's block scales -> tensor memory while its data is in flight
        tcgen05_copy(wv.slice(1 * C, C, dim=1), a1)
        b1.store(xv.slice(1 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        _fd_kstep(1, a1, b1, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fdw_req(it, req_bar, KC, 2)
        # this step's block scales -> tensor memory while its data is in flight
        tcgen05_copy(wv.slice(2 * C, C, dim=1), a2)
        b2.store(xv.slice(2 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        _fd_kstep(2, a2, b2, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fdw_req(it, req_bar, KC, 3)
        # this step's block scales -> tensor memory while its data is in flight
        tcgen05_copy(wv.slice(3 * C, C, dim=1), a3)
        b3.store(xv.slice(3 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        _fd_kstep(3, a3, b3, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fdw_req(it, req_bar, KC, 4)
        # this step's block scales -> tensor memory while its data is in flight
        tcgen05_copy(wv.slice(4 * C, C, dim=1), a4)
        b4.store(xv.slice(4 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        _fd_kstep(4, a4, b4, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fdw_req(it, req_bar, KC, 5)
        # (steps 5-7 before MMA 5: its completion frees the scale smem for the next item's loads)
        tcgen05_copy(wv.slice(5 * C, C, dim=1), a5)
        tcgen05_copy(wv.slice(6 * C, C, dim=1), a6)
        tcgen05_copy(wv.slice(7 * C, C, dim=1), a7)
        b5.store(xv.slice(5 * C, C, dim=1).load(b_l))
        b6.store(xv.slice(6 * C, C, dim=1).load(b_l))
        b7.store(xv.slice(7 * C, C, dim=1).load(b_l))
        ttgl.barrier()
        fence_async_shared()
        _fd_kstep(5, a5, b5, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        nxt, has_next, ns1, nt_, n0, n1, nxrow, n_ready = _fdw_next(it, clm_s, clm_rdy, clm_free, N, N1, tile_e_ptr,
                                                                    cnt_ptr, sc_bar, ws1_desc, ws2_desc, xs1_desc,
                                                                    xs2_desc, wsc_s, xsc_s, BT, MAXTP)
        _fd_kstep(6, a6, b6, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        _fd_kstep(7, a7, b7, s1, w1_desc, w2_desc, x1_desc, x2_desc, r0, r1, xrow, ns1, n0, n1, nxrow, has_next,
                  n_ready, w_s, x_s, ld_bar, mma_bar, acc_t, BT, BK, NBUF)
        acc_l: ttgl.constexpr = acc_t.get_reg_layout()
        acc = acc_t.load(acc_l)
        ptile = t * 0 - 1
        if s1 != 0:
            # rows [0, 64) = gate, [64, 128) = up of intermediate columns c*64 + [0, 64); columns = tokens
            ep_s.store(acc)
            ttgl.barrier()
            LE: ttgl.constexpr = ttgl.BlockedLayout([8, 1], [4, 8], [1, NW], [0, 1])
            jj = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LE))
            mm = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, LE))
            srt = (xrow + mm).to(ttgl.int64)
            for grp in ttgl.static_range(2):
                gt = ep_s.slice(grp * 32, 32, dim=0).load(LE)
                up = ep_s.slice(64 + grp * 32, 32, dim=0).load(LE)
                act = gt / (1.0 + ttgl.exp(-gt)) * up                                    # [32 cols j, BT rows m]
                amax = ttgl.maximum(ttgl.max(ttgl.abs(act), 0), 1.1754943508222875e-38)
                sb_ = ttgl.minimum(ttgl.maximum(ttgl.ceil(ttgl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
                q = (act / ttgl.exp2(sb_ - 127.0)[None, :]).to(ttgl.float8e4nv)
                col = c * 64 + grp * 32
                ttgl.store(aq_ptr + srt[None, :] * 2048 + col + jj[:, None], q)
                ttgl.store(as_ptr + srt * 64 + col // 32, sb_.to(ttgl.uint8))
            ptile = t
        elif OUT16:     # through ep_s: token-major 16-byte row segments
            LV: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [2, 16], [NW, 1], [1, 0])
            mv = ttgl.arange(0, BT, layout=ttgl.SliceLayout(1, LV))
            nv = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LV))
            rows = ttgl.load(srow_ptr + xrow + mv)     # (4 per thread; the smem round trip below hides the load)
            ep_s.store(acc)          # (EPL: element (r, m) at m * 128 + r: a token's 128 columns contiguous)
            ttgl.barrier()
            v = ep_s.permute((1, 0)).load(LV)                                   # [BT tokens, 128 columns]
            dst = ttgl.maximum(rows, 0).to(ttgl.int64)
            ttgl.store(out_ptr + dst[:, None] * 2048 + c * 128 + nv[None, :], v.to(ttgl.bfloat16),
                       mask=(rows >= 0)[:, None])
        else:
            rn = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, acc_l))
            cm = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, acc_l))
            rows = ttgl.load(srow_ptr + xrow + cm)
            dst = ttgl.maximum(rows, 0).to(ttgl.int64)
            ttgl.store(out_ptr + dst[None, :] * 2048 + c * 128 + rn[:, None], acc, mask=(rows >= 0)[None, :])
        ttgl.barrier()      # epilogue stores before the mailbox handoff (the control warp publishes them) / ep_s reuse
        ps = it % 2
        if it >= 2:
            mbarrier.wait(pub_free.index(ps), ((it - 2) // 2) & 1)
        _fdw_sput(pub_s, ps, ptile)
        ttgl.barrier()
        mbarrier.arrive(pub_rdy.index(ps), count=1)
        if has_next * (1 - n_ready) != 0:   # the next (stage-2) item's activations: wait for its tile, then load
            _fd_wait(cnt_ptr, nt_, MAXTP)
            ttgl.barrier()
            _fd_xsc(ns1, xs1_desc, xs2_desc, nxrow, sc_bar, xsc_s)
            for i in ttgl.static_range(NBUF):
                _fd_x(ns1, x1_desc, x2_desc, nxrow, i, ld_bar.index(i), x_s.slice(i * BT, BT, dim=0), BK)
        cur = nxt
        it += 1


@gluon.jit
def _bmoe_fdw_kernel(x1_desc, xs1_desc, x2_desc, xs2_desc, srow_ptr, tile_e_ptr, ntile_ptr, w1_desc, ws1_desc, w2_desc,
                     ws2_desc, aq_ptr, as_ptr, out_ptr, cnt_ptr, BT: ttgl.constexpr, BK: ttgl.constexpr,
                     NBUF: ttgl.constexpr, PDL: ttgl.constexpr, MAXTP: ttgl.constexpr, KC: ttgl.constexpr = 0,
                     KU: ttgl.constexpr = 2, OUT16: ttgl.constexpr = False):
    """Both grouped-MoE stages in one persistent launch with a device work queue (decode).
    Items in order: all stage-1 items token-tile-major (a tile's 32 column items consecutive, so tiles complete one
    after another and the tiles of one expert still share each weight tile in L2), then all stage-2 items (16 per
    tile). Same per-item math as _bmoe_persist_kernel (32-row tiles, same MMA K chain and epilogues), so the outputs
    are bitwise the same; only order and synchronisation differ: no stage-1 -> stage-2 kernel boundary (a stage-2
    item waits only for its own tile's 32 stage-1 items) and no static item rounds (every CTA takes the next item when
    it is ready for one, so the CTAs finish together). Per CTA: a 4-warp main partition (ring / MMA / epilogue) and a
    1-warp control partition that claims items one ahead (cnt[0]) and publishes finished stage-1 items on their tile
    counter (cnt[2 + t], gpu fence + relaxed add) -- blocking atomics / fences in a warp that also waits on the ring's
    mbarriers can leave it a full phase behind (a parity wait on a reused phase never returns), so they live in their
    own warp. Two CTAs per SM need maxnreg (the warp-specialized default partition otherwise raises itself to 256
    registers and the second CTA's setmaxnreg blocks). cnt: [0] claim counter, [1] CTAs finished, [2 + t] stage-1
    items done of tile t, [MAXTP - 1] wait-timeout error word (never set in a correct run). The last CTA re-arms."""
    NK: ttgl.constexpr = 2048 // BK
    ttgl.static_assert(NK == 8)
    ttgl.static_assert((NBUF == 2) or (NBUF == 4))
    C: ttgl.constexpr = BK // 32
    NW: ttgl.constexpr = ttgl.num_warps()
    ttgl.static_assert(NW == 4)
    w_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF * 128, BK], w1_desc.layout)
    x_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF * BT, BK], x1_desc.layout)
    wsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [32, 256], ws1_desc.layout)
    xsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [BT, 64], xs1_desc.layout)
    EPL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0, 1])
    ep_s = ttgl.allocate_shared_memory(ttgl.float32, [128, BT], EPL)
    MBL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])
    clm_s = (ttgl.allocate_shared_memory(ttgl.int32, [32], MBL), ttgl.allocate_shared_memory(ttgl.int32, [32], MBL))
    pub_s = (ttgl.allocate_shared_memory(ttgl.int32, [32], MBL), ttgl.allocate_shared_memory(ttgl.int32, [32], MBL))
    ld_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    mma_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    sc_bar = mbarrier.allocate_mbarrier()
    clm_rdy = mbarrier.allocate_mbarrier(batch=2)
    clm_free = mbarrier.allocate_mbarrier(batch=2)
    pub_rdy = mbarrier.allocate_mbarrier(batch=2)
    pub_free = mbarrier.allocate_mbarrier(batch=2)
    req_bar = mbarrier.allocate_mbarrier(batch=2)
    ttgl.static_assert((KU >= 2) and (KU <= 6) and (KC < KU))
    # the next item is read before K step KU; steps NK - NBUF .. NK - 1 start its first NBUF steps, so KU <= NK - NBUF
    # (NBUF 4 with the default late claims 4:6 left the next item's steps 0, 1 unissued: a hang)
    ttgl.static_assert(KU <= NK - NBUF)
    ttgl.static_assert((KU == 6))
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ld_bar.index(i), count=1)
        mbarrier.init(mma_bar.index(i), count=1)
    mbarrier.init(sc_bar, count=1)
    for i in ttgl.static_range(2):
        mbarrier.init(clm_rdy.index(i), count=1)
        mbarrier.init(clm_free.index(i), count=1)
        mbarrier.init(pub_rdy.index(i), count=1)
        mbarrier.init(pub_free.index(i), count=1)
        mbarrier.init(req_bar.index(i), count=1)
    acc_t = allocate_tensor_memory(ttgl.float32, [128, BT], TensorMemoryLayout([128, BT], col_stride=1))
    SL: ttgl.constexpr = TensorMemoryScalesLayout()
    sa = (allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
          allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
          allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
          allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL))
    sb = (allocate_tensor_memory(ttgl.uint8, [BT, C], SL), allocate_tensor_memory(ttgl.uint8, [BT, C], SL),
          allocate_tensor_memory(ttgl.uint8, [BT, C], SL), allocate_tensor_memory(ttgl.uint8, [BT, C], SL),
          allocate_tensor_memory(ttgl.uint8, [BT, C], SL), allocate_tensor_memory(ttgl.uint8, [BT, C], SL),
          allocate_tensor_memory(ttgl.uint8, [BT, C], SL), allocate_tensor_memory(ttgl.uint8, [BT, C], SL))
    fence_async_shared()
    ttgl.warp_specialize([(_fdw_main, (x1_desc, xs1_desc, x2_desc, xs2_desc, srow_ptr, tile_e_ptr, ntile_ptr, w1_desc,
                                       ws1_desc, w2_desc, ws2_desc, aq_ptr, as_ptr, out_ptr, cnt_ptr, w_s, x_s, wsc_s,
                                       xsc_s, ep_s, ld_bar, mma_bar, sc_bar, acc_t, sa, sb, clm_s, pub_s, clm_rdy,
                                       clm_free, pub_rdy, pub_free, req_bar, BT, BK, NBUF, MAXTP, PDL, KC, OUT16)),
                          (_fdw_ctl, (cnt_ptr, ntile_ptr, clm_s, pub_s, clm_rdy, clm_free, pub_rdy, pub_free, req_bar,
                                      PDL))], [1], [48])
    for i in ttgl.static_range(NBUF):
        mbarrier.invalidate(ld_bar.index(i))
        mbarrier.invalidate(mma_bar.index(i))
    mbarrier.invalidate(sc_bar)
    for i in ttgl.static_range(2):
        mbarrier.invalidate(clm_rdy.index(i))
        mbarrier.invalidate(clm_free.index(i))
        mbarrier.invalidate(pub_rdy.index(i))
        mbarrier.invalidate(pub_free.index(i))
        mbarrier.invalidate(req_bar.index(i))
    if PDL:
        _gdc_launch()


# ------------------------------------------------------------------------------------------------------ host side
def tile_w64(w, bk: int = 256):
    """[E, rows, K] fp8 -> [E*rows/64 * K/bk * 64, bk]: box (r, k) of 64 rows x bk at rows ((r*K/bk) + k)*64 (exact
    layout change, contiguous 16 KiB per TMA box)."""
    E_, rows, K_ = w.shape
    return w.reshape(E_, rows // 64, 64, K_ // bk, bk).permute(0, 1, 3, 2, 4).reshape(-1, bk).contiguous()


def shuffle_scales(sc: torch.Tensor, stage: int) -> torch.Tensor:
    """[E, rows, 64] e8m0 expert scales -> per work item (expert e, column tile c) 8 KiB in tcgen05.cp order:
    offset kc*512 + l*16 + q*4 + c4 holds the scale of item row q*32 + l, K block kc*4 + c4 (stage 1 item rows: 64 gate
    rows c*64.. then the matching 64 up rows; stage 2: down rows c*128..). Returns [items*32, 256] (exact copy)."""
    E_ = sc.shape[0]
    if stage == 1:
        g = sc[:, :2048].reshape(E_, 32, 2, 32, 64)
        u = sc[:, 2048:].reshape(E_, 32, 2, 32, 64)
        blk = torch.cat([g, u], 2)                                   # [e, c, q, l, col]
        nc = 32
    else:
        blk = sc.reshape(E_, 16, 4, 32, 64)
        nc = 16
    blk = blk.reshape(E_, nc, 4, 32, 16, 4).permute(0, 1, 4, 3, 2, 5)  # [e, c, kc, l, q, c4]
    return blk.contiguous().view(-1, 256)


def _gdesc(t, block, plain=False):
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    if plain:   # unswizzled (block scales; reinterpreted as a plain row-major buffer in the kernel)
        lay = ttgl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=len(block))
    else:
        lay = ttgl.NVMMASharedLayout.get_default_for(list(block), ttgl.float8e4nv)
    return TensorDescriptor.from_tensor(t, list(block), lay)


class GluonGroupedMoE:
    """Grouped MoE of the decoder and of the prefill: align + gather (tile table, 32-row token tiles), then both stages
    in one launch (_bmoe_fdw_kernel) for fd_rows = (lo, hi) rows per call, else as two persistent launches
    (_bmoe_persist_kernel). Same call and same output as the Triton reference (kernels/batched.py::GroupedMoE):
    o_part [M, 2048] fp32, in the caller's row order; out_part(M) says where a call of M rows leaves it. nact: rows of
    padding requests take no expert (decoder). out16: the one-launch MoE stores bf16(acc) into o_part16 instead (the
    value the post-MoE norm rounds the fp32 output to)."""
    bt, bk = 32, 256            # token tile rows, K step
    ctas_per_sm = 2
    # one-launch MoE: its work queue's counters ([0, fd_maxtp - 1) claims and per-tile ready counts) and its error word
    # fdcnt[fd_maxtp - 1] (waits for a stage-1 tile that timed out; never re-armed)
    fd_maxtp = 128

    def __init__(self, mmax: int, device="cuda", fd_rows: tuple | None = None, nact=None, out16: bool = False,
                 nc: int = 16, nv: int = 8):
        self.nv = nv              # verify rows per request
        self.fd_rows, self.nact, self.pdl = fd_rows, nact, _PDL
        self.nc = nc              # canvas rows per request (which rows belong to padding requests)
        self.many, self.many_min = None, 0      # pmoe_gluon.PrefillMoE (128-row tiles) for calls of >= many_min rows
        cap = (triton.cdiv(mmax, 16) + 16) * 128
        self.srow = torch.full((cap,), -1, dtype=torch.int32, device=device)
        self.tile_e = torch.full((cap // 16 + 1,), -1, dtype=torch.int32, device=device)
        self.xqs = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.xss = torch.full((cap, 64), 127, dtype=torch.uint8, device=device)
        self.aq = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.as_ = torch.full((cap, 64), 127, dtype=torch.uint8, device=device)
        self.o_part = torch.zeros(mmax, 2048, dtype=torch.float32, device=device)
        self.out16 = out16
        self.o_part16 = torch.zeros(mmax, 2048, dtype=torch.bfloat16, device=device) if out16 else None
        self.ntile = torch.zeros(2, dtype=torch.int32, device=device)
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.fdcnt = torch.zeros(self.fd_maxtp + 4 * self.nsm, dtype=torch.int32, device=device)
        self._desc: dict = {}
        self._shuf: dict = {}     # expert weight copies, cached per tensor (shared with the prefill's instance):
        self._tile: dict = {}     # pre-shuffled block scales and tile_w64 weights

    def use_fd(self, M: int) -> bool:
        return (self.fd_rows is not None and self.fd_rows[0] <= M <= self.fd_rows[1]
                and (self.many is None or M < self.many_min))

    def perm(self, M: int):
        """where out_part holds each row of an M-row call (fi_moe.py); None: in row order"""
        return getattr(self.many, "perm", None) if self.many is not None and M >= self.many_min else None

    def ids(self, M: int):
        """where the router also writes the expert ids an M-row call of fi_moe.py takes; None: nowhere"""
        return getattr(self.many, "ids", None) if self.many is not None and M >= self.many_min else None

    def out_part(self, M: int):
        """MoE output tensor of an M-row call, for the post-MoE norm"""
        if self.perm(M) is not None:
            return self.many.out
        return self.o_part16 if self.out16 and self.use_fd(M) else self.o_part

    def _d(self, t, block, plain=False):
        key = (t.data_ptr(), tuple(t.shape), tuple(block), plain)
        d = self._desc.get(key)
        if d is None:
            d = self._desc[key] = _gdesc(t, block, plain)
        return d

    def _shuffled(self, sc, stage):
        key = (sc.data_ptr(), stage)
        sh = self._shuf.get(key)
        if sh is None:
            sh = self._shuf[key] = shuffle_scales(sc, stage)
        return sh

    def _tiled(self, w):
        """tile_w64 copy of an expert weight: every [64, 256] TMA box one contiguous 16 KiB"""
        key = (w.data_ptr(), tuple(w.shape))
        t = self._tile.get(key)
        if t is None:
            t = self._tile[key] = tile_w64(w, self.bk)
        return t

    def _wdesc(self, w, sc, stage):
        """descriptors of a stage's weight tiles and block scales"""
        return self._d(self._tiled(w), [64, self.bk]), self._d(self._shuffled(sc, stage), [32, 256], True)

    def _xdesc(self, x, s):
        """descriptors of a stage's tile-ordered activation rows and their scales"""
        return self._d(x, [self.bt, self.bk]), self._d(s, [self.bt, 64], True)

    def align(self, route, M: int):
        """4 rows per program (the row copy is the align's critical path); before a one-launch MoE program 0 also
        re-arms its counters"""
        pad = self.nact is not None
        maxt = triton.cdiv(M, self.bt) + 16
        G = max(triton.cdiv(M, 4), triton.cdiv(maxt * self.bt, 256))
        _bmoe_align_gather_kernel[(G,)](route, self.nact if pad else route, M, M // (self.nv + self.nc), maxt, self._xq, self._xs,
                                        self.srow, self.tile_e, self.xqs, self.xss, self.ntile,
                                        MP=max(triton.next_power_of_2(M), 32), BT=self.bt, R=4, SQ=256,
                                        MAXTP=triton.next_power_of_2(maxt), PAD=pad, PDL=self.pdl, fdc_ptr=self.fdcnt,
                                        FDZ=self.fd_maxtp - 1 if self.use_fd(M) else 0, CC=self.nc, num_warps=8, **(dict(VR=self.nv) if self.nv != 8 else {}),
                                        launch_pdl=self.pdl)

    def _persist(self, stage: int, x, s, w, sc, out, out_s):
        xd, xsd = self._xdesc(x, s)
        wd, wsd = self._wdesc(w, sc, stage)
        _bmoe_persist_kernel[(self.nsm * self.ctas_per_sm,)](xd, xsd, self.srow, self.tile_e, self.ntile, wd, wsd, out,
                                                             out_s, STAGE=stage, NC=32 if stage == 1 else 16,
                                                             BT=self.bt, BK=self.bk, NBUF=2, PDL=self.pdl, num_warps=4,
                                                             launch_pdl=self.pdl)

    def _one_launch(self, gu_q, gu_s, dn_q, dn_s):
        # late claims: the next item is claimed at K step 4 of the current one and read before step 6. The stage-2
        # epilogue (bf16 output) through the idle stage-1 epilogue buffer as 16-byte token-row stores
        x1, xs1 = self._xdesc(self.xqs, self.xss)
        x2, xs2 = self._xdesc(self.aq, self.as_)
        w1, ws1 = self._wdesc(gu_q, gu_s, 1)
        w2, ws2 = self._wdesc(dn_q, dn_s, 2)
        _bmoe_fdw_kernel[(self.nsm * self.ctas_per_sm,)](
            x1, xs1, x2, xs2, self.srow, self.tile_e, self.ntile, w1, ws1, w2, ws2, self.aq, self.as_,
            self.o_part16 if self.out16 else self.o_part, self.fdcnt, BT=self.bt, BK=self.bk, NBUF=2, PDL=self.pdl,
            MAXTP=self.fd_maxtp, KC=4, KU=6, OUT16=self.out16, num_warps=4, maxnreg=128, launch_pdl=self.pdl)

    def __call__(self, xq, xs, route, gu_q, gu_s, dn_q, dn_s, M: int):
        if self.many is not None and M >= self.many_min:
            return self.many(xq, xs, route, gu_q, gu_s, dn_q, dn_s, M)
        self._xq, self._xs = xq, xs
        self.align(route, M)
        if self.use_fd(M):
            self._one_launch(gu_q, gu_s, dn_q, dn_s)
        else:
            self._persist(1, self.xqs, self.xss, gu_q, gu_s, self.aq, self.as_)
            self._persist(2, self.aq, self.as_, dn_q, dn_s, self.o_part, self.o_part)
        return self.out_part(M)
