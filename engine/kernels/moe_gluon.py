"""The single engine's MoE in one Gluon (explicit tcgen05) launch, numerics of kernels/moe.py:
  stage 1 = gate/up-paired 128-row tiles, silu(g)*u -> MXFP8 in the epilogue
  stage 2 = split-K fp32 partials part[ks, M, H], finished by glue's _resnorm_moe_kernel

Why: the Triton lowering of tl.dot_scaled waits for every MMA right after issuing it (block scales come through
registers into single-buffered tensor memory), so each K step costs load-wait + scale copy + MMA round trip + four
CTA barriers (~0.65 us/step measured in-engine with the weights already in L2). Here every operand of a K step comes by
TMA into an NBUF-deep ring, all K steps' block scales are written to tensor memory once up front, and the MMAs are
issued back to back; a ring slot is refilled as soon as the MMA that read it (one step behind) has completed.
"""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, TensorMemoryScalesLayout,
                                                                 allocate_tensor_memory, fence_async_shared, mbarrier,
                                                                 tcgen05_mma_scaled, tma)

I_ = H_ = 2048
_I = ttgl.constexpr(2048)
_H = ttgl.constexpr(2048)


from triton.runtime.jit import constexpr_function  # noqa: E402


@constexpr_function
def _scale_reg_layout(rows, cols, num_warps):
    from triton.experimental.gluon.language.nvidia.blackwell import tensor_memory_descriptor_type
    ty = tensor_memory_descriptor_type(ttgl.uint8, [rows, cols], TensorMemoryScalesLayout(), [rows, cols])
    return ty.get_reg_layout(num_warps=num_warps)


@gluon.jit
def _gdc_wait():
    ttgl.inline_asm_elementwise("griddepcontrol.wait; // dummy $0", "=r", [], dtype=ttgl.int32, is_pure=False, pack=1)


@gluon.jit
def _gdc_launch():
    ttgl.inline_asm_elementwise("griddepcontrol.launch_dependents; // dummy $0", "=r", [], dtype=ttgl.int32,
                                is_pure=False, pack=1)


@gluon.jit
def _bor(a, b):
    return a | b


@gluon.jit
def _route_mask(rt):
    ok = (rt >= 0) & (rt < 16)
    return ttgl.reduce(ttgl.where(ok, 1 << ttgl.where(ok, rt, 0), 0), 0, _bor)


@gluon.jit
def _pick_active(mask, a):
    """Id of the a-th set bit of the 16-bit mask (ascending), -2 if fewer than a+1 bits are set."""
    cnt = 0
    sel = -2
    for b in ttgl.static_range(16):
        bit = (mask >> b) & 1
        sel = ttgl.where((bit == 1) & (cnt == a), b, sel)
        cnt += bit
    return sel


@gluon.jit
def _popc16(m):
    c = 0
    for b in ttgl.static_range(16):
        c += (m >> b) & 1
    return c


@gluon.jit
def _st_scales(wa, xb, BW: ttgl.constexpr, C: ttgl.constexpr):
    a_d = allocate_tensor_memory(ttgl.uint8, [BW, C], TensorMemoryScalesLayout(), wa)
    b_d = allocate_tensor_memory(ttgl.uint8, [32, C], TensorMemoryScalesLayout(), xb)
    return a_d, b_d


@gluon.jit
def _wload(w_desc, row0, k, bar, ws, BW: ttgl.constexpr, BK: ttgl.constexpr, TK: ttgl.constexpr):
    """Weight tile [row0:+BW, k:+BK]. TK > 0: weights pre-tiled (tile_weights: every [BW, BK] tile one contiguous
    block, TK tiles per BW rows) so the TMA reads 32 KiB sequentially instead of BW strided 256-byte rows."""
    if TK > 0:
        tma.async_load(w_desc, [((row0 // BW) * TK + k // BK) * BW, 0], bar, ws)
    else:
        tma.async_load(w_desc, [row0, k], bar, ws)


@gluon.jit
def _issue(w_desc, x_desc, row0, k, bar, ws, xs, BW: ttgl.constexpr, BK: ttgl.constexpr, TK: ttgl.constexpr):
    mbarrier.expect(bar, BW * BK + 32 * BK)
    _wload(w_desc, row0, k, bar, ws, BW, BK, TK)
    tma.async_load(x_desc, [0, k], bar, xs)


@gluon.jit
def _step(i: ttgl.constexpr, a_d, b_d, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW: ttgl.constexpr,
          BK: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr, TK: ttgl.constexpr):
    """K step i: wait for its ring slot, issue its MMA (async), wait for that MMA and refill the slot (two loads in
    flight with two slots)."""
    s: ttgl.constexpr = i % NBUF
    mbarrier.wait(ld_bar.index(s), (i // NBUF) & 1)
    tcgen05_mma_scaled(w_s.index(s), x_s.index(s).permute((1, 0)), acc_t, a_d, b_d, "e4m3", "e4m3", use_acc=i > 0,
                       mbarriers=[mma_bar.index(s)])
    if i + NBUF < NK:
        mbarrier.wait(mma_bar.index(s), (i // NBUF) & 1)
        _issue(w_desc, x_desc, row0, k0 + (i + NBUF) * BK, ld_bar.index(s), w_s.index(s), x_s.index(s), BW, BK, TK)


@gluon.jit
def _issue_w(w_desc, ws_desc, row0, k0, wblk0, ld_bar, sc_bar, w_s, wsc_s, BW: ttgl.constexpr, BK: ttgl.constexpr,
             NK: ttgl.constexpr, NBUF: ttgl.constexpr, TK: ttgl.constexpr):
    """Weight half of the ring's first fill (its barriers expect the activation bytes too, see _issue_x) and all NK
    steps' blocked weight scales (NK contiguous 1 KiB blocks from block wblk0) into wsc_s, by TMA."""
    for i in ttgl.static_range(NBUF):
        if i < NK:
            mbarrier.expect(ld_bar.index(i), BW * BK + 32 * BK)
            _wload(w_desc, row0, k0 + i * BK, ld_bar.index(i), w_s.index(i), BW, BK, TK)
    mbarrier.expect(sc_bar.index(0), NK * BW * (BK // 32))
    tma.async_load(ws_desc, [wblk0 * (BW * (BK // 32) // 256), 0], sc_bar.index(0), wsc_s)


@gluon.jit
def _issue_x(x_desc, xsd, k0, ld_bar, sc_bar, x_s, xsc_s, BK: ttgl.constexpr, NK: ttgl.constexpr,
             NBUF: ttgl.constexpr):
    """Activation half of the ring's first fill and the activation scales of all NK steps ([32, NK*BK/32])."""
    for i in ttgl.static_range(NBUF):
        if i < NK:
            tma.async_load(x_desc, [0, k0 + i * BK], ld_bar.index(i), x_s.index(i))
    mbarrier.expect(sc_bar.index(1), 32 * NK * (BK // 32))
    tma.async_load(xsd, [0, k0 // 32], sc_bar.index(1), xsc_s)


@gluon.jit
def _kloop(w_desc, x_desc, row0, k0, w_s, x_s, wsc_s, xsc_s, ld_bar, mma_bar, sc_bar, acc_t, BW: ttgl.constexpr,
           BK: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr, TK: ttgl.constexpr):
    """acc[BW, 32] = sum over NK (4 or 8) K steps from k0 of deq(W[row0:+BW, k]) * deq(X[0:32, k])^T; X rows >= M are
    zero (TMA out-of-bounds fill; their outputs are never stored). Expects _issue_w and _issue_x issued. Block scales
    go smem -> registers -> one tensor-memory buffer per step (scale buffers cannot be multi-buffered or sliced)."""
    ttgl.static_assert((NK == 2) or (NK == 4) or (NK == 8))
    C: ttgl.constexpr = BK // 32
    a_l: ttgl.constexpr = ttgl.constexpr(_scale_reg_layout(BW, C, ttgl.num_warps()))
    b_l: ttgl.constexpr = ttgl.constexpr(_scale_reg_layout(32, C, ttgl.num_warps()))
    PL2: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    mbarrier.wait(sc_bar.index(0), 0)
    mbarrier.wait(sc_bar.index(1), 0)
    wv = wsc_s._reinterpret(ttgl.uint8, [NK * BW, C], PL2)
    xv = xsc_s._reinterpret(ttgl.uint8, [32, NK * C], PL2)
    a0, b0 = _st_scales(wv.slice(0 * BW, BW, dim=0).load(a_l), xv.slice(0, C, dim=1).load(b_l), BW, C)
    a1, b1 = _st_scales(wv.slice(1 * BW, BW, dim=0).load(a_l), xv.slice(C, C, dim=1).load(b_l), BW, C)
    if NK >= 4:
        a2, b2 = _st_scales(wv.slice(2 * BW, BW, dim=0).load(a_l), xv.slice(2 * C, C, dim=1).load(b_l), BW, C)
        a3, b3 = _st_scales(wv.slice(3 * BW, BW, dim=0).load(a_l), xv.slice(3 * C, C, dim=1).load(b_l), BW, C)
    if NK == 8:
        a4, b4 = _st_scales(wv.slice(4 * BW, BW, dim=0).load(a_l), xv.slice(4 * C, C, dim=1).load(b_l), BW, C)
        a5, b5 = _st_scales(wv.slice(5 * BW, BW, dim=0).load(a_l), xv.slice(5 * C, C, dim=1).load(b_l), BW, C)
        a6, b6 = _st_scales(wv.slice(6 * BW, BW, dim=0).load(a_l), xv.slice(6 * C, C, dim=1).load(b_l), BW, C)
        a7, b7 = _st_scales(wv.slice(7 * BW, BW, dim=0).load(a_l), xv.slice(7 * C, C, dim=1).load(b_l), BW, C)
    ttgl.barrier()
    _step(0, a0, b0, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
    _step(1, a1, b1, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
    if NK >= 4:
        _step(2, a2, b2, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
        _step(3, a3, b3, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
    if NK == 8:
        _step(4, a4, b4, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
        _step(5, a5, b5, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
        _step(6, a6, b6, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
        _step(7, a7, b7, w_desc, x_desc, row0, k0, w_s, x_s, ld_bar, mma_bar, acc_t, BW, BK, NK, NBUF, TK)
    mbarrier.wait(mma_bar.index((NK - 1) % NBUF), ((NK - 1) // NBUF) & 1)


@gluon.jit
def _alloc(w_desc, x_desc, ws_desc, xsd, BW: ttgl.constexpr, BK: ttgl.constexpr, NBUF: ttgl.constexpr):
    w_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, BW, BK], w_desc.layout)
    x_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, 32, BK], x_desc.layout)
    wsc_s = ttgl.allocate_shared_memory(ttgl.uint8, ws_desc.block_shape, ws_desc.layout)
    xsc_s = ttgl.allocate_shared_memory(ttgl.uint8, xsd.block_shape, xsd.layout)
    ld_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    mma_bar = mbarrier.allocate_mbarrier(batch=NBUF)
    sc_bar = mbarrier.allocate_mbarrier(batch=2)
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ld_bar.index(i), count=1)
        mbarrier.init(mma_bar.index(i), count=1)
    mbarrier.init(sc_bar.index(0), count=1)
    mbarrier.init(sc_bar.index(1), count=1)
    fence_async_shared()
    acc_t = allocate_tensor_memory(ttgl.float32, [BW, 32], TensorMemoryLayout([BW, 32], col_stride=1))
    return w_s, x_s, wsc_s, xsc_s, ld_bar, mma_bar, sc_bar, acc_t


@gluon.jit
def _free(ld_bar, mma_bar, sc_bar, NBUF: ttgl.constexpr):
    for i in ttgl.static_range(NBUF):
        mbarrier.invalidate(ld_bar.index(i))
        mbarrier.invalidate(mma_bar.index(i))
    mbarrier.invalidate(sc_bar.index(0))
    mbarrier.invalidate(sc_bar.index(1))


@gluon.jit
def _publish(cnt_ptr, v, TID: ttgl.constexpr):
    """Thread TID adds v to the counter with release semantics at GPU scope, after a CTA barrier (every thread's
    prior global stores are ordered before it, as in a cooperative-groups grid sync). TID outside warp 0: the fence
    then does not wait for the TMA loads warp 0 has in flight."""
    return ttgl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .b32 t; mov.u32 t, %tid.x; setp.eq.u32 p, t, $3;"
        " @p red.release.gpu.global.add.u32 [$1], $2; mov.u32 $0, 0; }",
        "=r,l,r,r", [cnt_ptr, v, v * 0 + TID], dtype=ttgl.int32, is_pure=False, pack=1)


@gluon.jit
def _consume(cnt_ptr, diag_ptr, spin):
    """Thread 0 spins (acquire, GPU scope) until the counter's low 5 bits reach 16 (all 16 producers of this launch
    published), then adds 1 (the 16 consumers bring the counter to the next multiple of 32, so it needs no reset
    between launches). Gives up after `spin` polls (a safety net against a hang) and counts that in diag. Warp 0
    reconverges explicitly (bar.warp.sync) before any warp-synchronous instruction; the caller follows with a CTA
    barrier and the async-proxy fence."""
    return ttgl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .b32 v, t, n; mov.u32 v, 16; mov.u32 n, 0; mov.u32 t, %tid.x; setp.ne.u32 p, t, 0;"
        " @p bra LAB_DONE;"
        " LAB_WAIT: ld.acquire.gpu.global.u32 v, [$1]; and.b32 v, v, 31; setp.ge.u32 p, v, 16; @p bra LAB_GOT;"
        " add.u32 n, n, 1; setp.lt.u32 p, n, $3; @p bra LAB_WAIT; red.relaxed.gpu.global.add.u32 [$2], 1;"
        " LAB_GOT: red.relaxed.gpu.global.add.u32 [$1], 1;"
        " LAB_DONE: bar.warp.sync -1; mov.u32 $0, v; }",
        "=r,l,l,r", [cnt_ptr, diag_ptr, spin], dtype=ttgl.int32, is_pure=False, pack=1)


@gluon.jit
def _fence_async_global(dep):
    return ttgl.inline_asm_elementwise("fence.proxy.async.global; mov.u32 $0, 0;", "=r,r", [dep], dtype=ttgl.int32,
                                       is_pure=False, pack=1)


@gluon.jit
def _moe12_gl_kernel(x_desc, xsd, route_ptr, w_desc, ws_desc, aq_ptr, as_ptr, a_desc, asd, w2_desc, ws2_desc, part_ptr,
                     cnt_ptr, M, hist_ptr, spin, BK: ttgl.constexpr, NBUF: ttgl.constexpr, PDL: ttgl.constexpr,
                     HIST: ttgl.constexpr, TK: ttgl.constexpr, TK2: ttgl.constexpr, KS: ttgl.constexpr):
    """Both MoE stages in one launch (1-D grid of 16 * 32 CTAs, compact order: CTA lin works for the (lin // 32)-th
    routed expert e). CTA lin first computes stage-1 tile t = lin % 32 of e (intermediate columns t*64 + [0, 64), act +
    MXFP8 to aq/as), then stage-2 unit (nt, ks) = ((lin % 32) // KS, lin % KS) of e. Right after publishing its stage-1
    tile the CTA streams its stage-2 weight tiles into the freed ring slots (they land during the wait; issued before
    the epilogue they delay the release fence). Unit ks needs the activation columns [ks * I/KS, +I/KS), written by the
    32/KS stage-1 tiles t // (32/KS) == ks of e: they publish to counter cnt[2 * e + ks] (release) and the unit's CTA
    spins on it (acquire) before loading the activation by TMA. No deadlock: blocks are dispatched in index order, a
    CTA spins only after its own stage 1, and the producers it waits for lie in its own group of 32 consecutive CTAs,
    so they are resident or done whenever >= 32 CTAs fit. Only thread 0 polls (a warp diverged by a spin loop must
    reconverge before tcgen05 / bar.sync: polling from all threads without bar.warp.sync hung ~1 launch in 10^4 in the
    engine)."""
    BW: ttgl.constexpr = 128
    NK: ttgl.constexpr = _H // BK
    NT: ttgl.constexpr = 2 * _I // BW
    NST: ttgl.constexpr = _H // BK
    KR: ttgl.constexpr = _I // KS
    NK2: ttgl.constexpr = KR // BK
    NST2: ttgl.constexpr = _I // BK
    NPROD: ttgl.constexpr = NT // KS
    ttgl.static_assert(NPROD == 16)
    ttgl.static_assert(NT == (_H // BW) * KS)
    NW: ttgl.constexpr = ttgl.num_warps()
    lin = ttgl.program_id(0)
    w_s, x_s, wsc_s, xsc_s, ld_bar, mma_bar, sc_bar, acc_t = _alloc(w_desc, x_desc, ws_desc, xsd, BW, BK, NBUF)
    w2sc_s = ttgl.allocate_shared_memory(ttgl.uint8, ws2_desc.block_shape, ws2_desc.layout)
    a2sc_s = ttgl.allocate_shared_memory(ttgl.uint8, asd.block_shape, asd.layout)
    ld2 = mbarrier.allocate_mbarrier(batch=NBUF)
    mma2 = mbarrier.allocate_mbarrier(batch=NBUF)
    sc2 = mbarrier.allocate_mbarrier(batch=2)
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ld2.index(i), count=1)
        mbarrier.init(mma2.index(i), count=1)
    mbarrier.init(sc2.index(0), count=1)
    mbarrier.init(sc2.index(1), count=1)
    fence_async_shared()
    t = lin % NT
    if PDL:
        _gdc_wait()
        _gdc_launch()
    LR: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [NW], [0])
    offs_r = ttgl.arange(0, 32, layout=LR)
    rt = ttgl.load(route_ptr + offs_r, mask=offs_r < M, other=-1)
    rmask = _route_mask(rt)
    e = _pick_active(rmask, lin // NT)
    if HIST:
        if lin == 0:
            h = ttgl.load(hist_ptr)
            ttgl.store(hist_ptr, ((h & 0xFFFF) << 16) | rmask)
    if e >= 0:
        # ---------------- stage 1: tile t of expert e
        row0 = e * 2 * _I + t * BW
        _issue_w(w_desc, ws_desc, row0, 0, row0 // BW * NST, ld_bar, sc_bar, w_s, wsc_s, BW, BK, NK, NBUF, TK)
        _issue_x(x_desc, xsd, 0, ld_bar, sc_bar, x_s, xsc_s, BK, NK, NBUF)
        _kloop(w_desc, x_desc, row0, 0, w_s, x_s, wsc_s, xsc_s, ld_bar, mma_bar, sc_bar, acc_t, BW, BK, NK, NBUF, TK)
        # ring free: start this CTA's stage-2 weight tiles (+ their block scales) now
        nt = (lin % NT) // KS
        ks = lin % KS
        row2 = e * _H + nt * BW
        acc_l: ttgl.constexpr = acc_t.get_reg_layout()
        acc = acc_t.load(acc_l)
        ep_s = ttgl.allocate_shared_memory(ttgl.float32, [BW, 32],
                                           ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0, 1]))
        ep_s.store(acc)
        ttgl.barrier()
        LE: ttgl.constexpr = ttgl.BlockedLayout([8, 1], [4, 8], [1, NW], [0, 1])
        jj = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LE))
        mm = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LE))
        rte = ttgl.convert_layout(rt, ttgl.SliceLayout(0, LE))
        mine = rte == e
        for grp in ttgl.static_range(2):
            g = ep_s.slice(grp * 32, 32, dim=0).load(LE)
            u = ep_s.slice(64 + grp * 32, 32, dim=0).load(LE)
            act = g / (1.0 + ttgl.exp(-g)) * u
            amax = ttgl.maximum(ttgl.max(ttgl.abs(act), 0), 1.1754943508222875e-38)
            sb = ttgl.minimum(ttgl.maximum(ttgl.ceil(ttgl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
            q = (act / ttgl.exp2(sb - 127.0)[None, :]).to(ttgl.float8e4nv)
            col = t * 64 + grp * 32
            ttgl.store(aq_ptr + mm[None, :] * _I + col + jj[:, None], q, mask=mine[None, :])
            ttgl.store(as_ptr + mm * (_I // 32) + col // 32, sb.to(ttgl.uint8), mask=mine)
        ttgl.barrier()
        _publish(cnt_ptr + 2 * e + t // NPROD, e * 0 + 1, 0)
        _issue_w(w2_desc, ws2_desc, row2, ks * KR, row2 // BW * NST2 + ks * NK2, ld2, sc2, w_s, w2sc_s, BW, BK,
                 NK2, NBUF, TK2)
        # ---------------- stage 2: unit (nt, ks) of expert e
        _consume(cnt_ptr + 2 * e + ks, cnt_ptr + 128, spin)   # cnt[128] counts timed-out waits (should be 0)
        ttgl.barrier()
        _fence_async_global(e)
        _issue_x(a_desc, asd, ks * KR, ld2, sc2, x_s, a2sc_s, BK, NK2, NBUF)
        _kloop(w2_desc, a_desc, row2, ks * KR, w_s, x_s, w2sc_s, a2sc_s, ld2, mma2, sc2, acc_t, BW, BK, NK2, NBUF, TK2)
        acc2 = acc_t.load(acc_l)
        rn = ttgl.arange(0, BW, layout=ttgl.SliceLayout(1, acc_l))
        cm = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, acc_l))
        rte2 = ttgl.convert_layout(rt, ttgl.SliceLayout(0, acc_l))
        ttgl.store(part_ptr + (ks * 32 + cm[None, :]) * _H + nt * BW + rn[:, None], acc2, mask=(rte2 == e)[None, :])
    _free(ld_bar, mma_bar, sc_bar, NBUF)
    _free(ld2, mma2, sc2, NBUF)
    if PDL:
        pass


_desc_cache: dict = {}


def _desc(t, block, dtype=None, plain=False):
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    key = (t.data_ptr(), tuple(t.shape), tuple(block))
    d = _desc_cache.get(key)
    if d is None:
        if plain:   # unswizzled (reinterpreted as a plain row-major buffer in the kernel)
            lay = ttgl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=len(block))
        else:
            lay = ttgl.NVMMASharedLayout.get_default_for(list(block), dtype or ttgl.float8e4nv)
        d = TensorDescriptor.from_tensor(t, list(block), lay)
        _desc_cache[key] = d
    return d


def _scale_descs(wsb, xs, nk, bk):
    c = bk // 32
    return _desc(wsb.view(-1, 256), [nk * 128 * c // 256, 256], plain=True), _desc(xs, [32, nk * c], plain=True)


def tile_weights(w, bw=128, bk=256):
    """[E, rows, K] fp8 -> contiguous [E*rows/bw*K/bk*bw, bk]: tile (r, k) of the old layout at rows
    ((r*K/bk) + k)*bw .. +bw (exact layout change, for TK > 0)."""
    E_, rows, K_ = w.shape
    return w.reshape(E_, rows // bw, bw, K_ // bk, bk).permute(0, 1, 3, 2, 4).reshape(-1, bk).contiguous()


def moe12(xq, xs, route, w_pair, wsb1, aq, as_, w_dn, wsb2, part, cnt, M, hist=None, pdl=True, bk=256, ks=2,
          spin=1 << 21):
    """Both stages in one launch (_moe12_gl_kernel). cnt: int32 [>= 129] zero-initialised counters ([0, 32) used),
    private to this call site (they return to a multiple of 32 after every launch); cnt[128] counts waits that gave up
    after `spin` polls."""
    E = 16
    wsd, xsd = _scale_descs(wsb1, xs, I_ // bk, bk)
    wsd2, asd = _scale_descs(wsb2, as_, I_ // ks // bk, bk)
    return _moe12_gl_kernel[(E * 2 * I_ // 128,)](_desc(xq, [32, bk]), xsd, route, _desc(w_pair, [128, bk]), wsd, aq,
                                                  as_, _desc(aq, [32, bk]), asd, _desc(w_dn, [128, bk]), wsd2, part,
                                                  cnt, M, hist, spin, BK=bk, NBUF=2, PDL=pdl, HIST=hist is not None,
                                                  TK=I_ // bk, TK2=I_ // bk, KS=ks, num_warps=4, launch_pdl=pdl)
