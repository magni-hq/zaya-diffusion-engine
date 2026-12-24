"""Gluon (explicit tcgen05) split kernel for the balanced batched decode attention (kernels/battn.py): same work units
(CH key blocks of one request x one kv head, 4 q heads x 24 rows = 96 of 128 tile rows), same partial layout, so
kernels/battn.py's combine merges its output.

Why: the Triton split kernel runs each key block as load -> QK^T -> wait -> softmax over 8 warps -> rescale the
accumulator in tensor memory -> PV -> wait (~2.5 us per 128-key block, ~18% of the tensor-core rate). Here one thread
owns one tile row (4 warps, 32x32b tensor-memory layout: row max / sum need no shuffles), QK^T of block j+1 runs on the
tensor core while block j's softmax runs (two S buffers in tensor memory), PV is asynchronous, and the accumulator is
rescaled only when some row's max grew by more than 2^TAU (FA4-style lazy rescale: P and l use the same stale
reference max, so O / l is unchanged).
"""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, allocate_tensor_memory,
                                                                 fence_async_shared, mbarrier, tcgen05_mma, tma)

from .moe_gluon import _gdc_launch, _gdc_wait


@gluon.jit
def _sched(pos_ptr, nact_ptr, NB, w, BN: ttgl.constexpr, TARGET: ttgl.constexpr, NBP: ttgl.constexpr):
    """The split schedule of kernels/battn.py for work unit w: (request b, unit index j in the request, request's key
    blocks, CH, total units)"""
    L2: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    br = ttgl.arange(0, NBP, layout=ttgl.SliceLayout(1, L2))
    bc = ttgl.arange(0, NBP, layout=ttgl.SliceLayout(0, L2))
    nact = ttgl.load(nact_ptr)
    live = (bc < nact) & (bc < NB)
    P = ttgl.load(pos_ptr + bc, mask=live, other=0)
    nblk = ttgl.where(live, (P + 8 + BN - 1) // BN, 0)
    tot = ttgl.sum(nblk, 0)
    CH = ttgl.maximum((tot + TARGET - 1) // TARGET, 1)
    nch = (nblk + CH - 1) // CH
    # ends[r] = sum_{c <= r} nch[c]
    ends = ttgl.sum(ttgl.where(bc[None, :] <= br[:, None], nch[None, :], 0), 1)
    total = ttgl.sum(nch, 0)
    b = ttgl.sum((ends <= w).to(ttgl.int32), 0)
    nch_r = ttgl.convert_layout(nch, ttgl.SliceLayout(1, L2))
    nblk_r = ttgl.convert_layout(nblk, ttgl.SliceLayout(1, L2))
    sel = br == b
    j = w - ttgl.sum(ttgl.where(sel, ends - nch_r, 0), 0)
    nb_b = ttgl.sum(ttgl.where(sel, nblk_r, 0), 0)
    return b, j, nb_b, CH, total


# ------------------------------------------------------------------------------- warp-specialized split kernel
@gluon.jit
def _ws_loader(k_desc, v_desc, k_s, v_s, kready, kfree, vready, vfree, row0, b0, nb, kcol,
               BN: ttgl.constexpr, NK: ttgl.constexpr, NV: ttgl.constexpr, nold=0, EARLY: ttgl.constexpr = False,
               KL: ttgl.constexpr = 0):
    """1 warp: K and V rings (separate depths: a K slot frees when its QK^T completes, a V slot when its PV does).
    EARLY: the kernel did not wait on the previous kernel (CCA) yet: blocks [0, nold) hold only keys of earlier
    passes and stream at once; the PDL wait comes before the first block with this pass's keys. KL: K of block j is
    issued before V of block j - KL (a V slot waiting for its PV does not hold back the next K)."""
    for jj in range(nb + KL):
        if jj < nb:
            if EARLY:
                if jj == nold:
                    _gdc_wait()
            sk = jj % NK
            if jj >= NK:
                mbarrier.wait(kfree.index(sk), ((jj - NK) // NK) & 1)
            mbarrier.expect(kready.index(sk), BN * 128 * 2)
            tma.async_load(k_desc, [row0 + (b0 + jj) * BN, kcol], kready.index(sk), k_s.index(sk))
        if jj >= KL:
            jv = jj - KL
            sv = jv % NV
            if jv >= NV:
                mbarrier.wait(vfree.index(sv), ((jv - NV) // NV) & 1)
            mbarrier.expect(vready.index(sv), BN * 128 * 2)
            tma.async_load(v_desc, [row0 + (b0 + jv) * BN, kcol], vready.index(sv), v_s.index(sv))


@gluon.jit
def _ws_mma(q_s, k_s, v_s, p_0, p_1, s_t0, s_t1, o_t0, o_t1, kready, kfree, vready, vfree, sready, scons, pready, pfree,
            nb, NK: ttgl.constexpr, NV: ttgl.constexpr, LAG: ttgl.constexpr = 1):
    """1 warp: QK^T of block j into S buffer j % 2 (after that buffer's softmax partition consumed block j - 2), then
    PV of block j - LAG into O buffer (j - LAG) % 2 once its P (p_0 / p_1: the partitions' P operands, shared or tensor
    memory) is ready; every MMA signals on completion.
    LAG 2 (with the softmax releasing S right after its tensor-memory load): a partition's next QK^T no longer
    waits behind its own PV, so S of block j + 2 is computed while block j's softmax runs (same MMAs, same order per
    S / O buffer)."""
    for jj in range(nb + LAG):
        if jj < nb:
            sk = jj % NK
            mbarrier.wait(kready.index(sk), (jj // NK) & 1)
            if jj >= 2:
                mbarrier.wait(scons.index(jj % 2), ((jj - 2) // 2) & 1)
            if jj % 2 == 0:
                tcgen05_mma(q_s, k_s.index(sk).permute((1, 0)), s_t0, use_acc=False,
                            mbarriers=[sready.index(0), kfree.index(sk)])
            else:
                tcgen05_mma(q_s, k_s.index(sk).permute((1, 0)), s_t1, use_acc=False,
                            mbarriers=[sready.index(1), kfree.index(sk)])
        if jj >= LAG:
            pj = jj - LAG
            mbarrier.wait(pready.index(pj % 2), (pj // 2) & 1)
            sv = pj % NV
            mbarrier.wait(vready.index(sv), (pj // NV) & 1)
            if pj % 2 == 0:
                tcgen05_mma(p_0, v_s.index(sv), o_t0, use_acc=pj >= 2,
                            mbarriers=[pfree.index(0), vfree.index(sv)])
            else:
                tcgen05_mma(p_1, v_s.index(sv), o_t1, use_acc=pj >= 2,
                            mbarriers=[pfree.index(1), vfree.index(sv)])


@gluon.jit
def _canvas_keys(t_s, t_ptr, b, kvh, NW: ttgl.constexpr, CC: ttgl.constexpr, FILL: ttgl.constexpr = False):
    """the CC canvas keys (or values) of request b, kv head kvh -> a 16-row shared-memory tile; FILL: the last one again in
    the places of the rows a shorter canvas leaves out (else empty)"""
    LC: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [2, 16], [NW, 1], [1, 0])
    c16 = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, LC))
    dc = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LC))
    ptr = t_ptr + b * (CC * 256) + (c16[:, None] * 2 + kvh) * 128 + dc[None, :]
    if CC == 16:
        t_s.store(ttgl.load(ptr))
    elif FILL:
        t_s.store(ttgl.load(t_ptr + b * (CC * 256) + (ttgl.minimum(c16, CC - 1)[:, None] * 2 + kvh) * 128 + dc[None, :]))
    else:
        t_s.store(ttgl.load(ptr, mask=(c16 < CC)[:, None], other=0.0))


@gluon.jit
def _see_bias(vb_ptr, kvh, s_t, CC: ttgl.constexpr, SEE: ttgl.constexpr, VR: ttgl.constexpr = 8):
    """per tile row: the trained score offset of its query head on the drafts' keys (vb_ptr: [8] fp32, unscaled scores)"""
    RL: ttgl.constexpr = ttgl.SliceLayout(1, s_t.get_reg_layout())
    bias = ttgl.zeros([128], ttgl.float32, layout=RL)
    if SEE >= 0:
        i_r = ttgl.arange(0, 128, layout=RL)
        bias = ttgl.load(vb_ptr + kvh * 4 + ttgl.minimum(i_r // (VR + CC), 3))
    return bias


@gluon.jit
def _ws_softmax(s_t, o_t, p_buf, sready_b, scons_b, pready_b, pfree_b, st_s, nb, b0, P, total, qk_scale,
                PAR: ttgl.constexpr, BN: ttgl.constexpr, TAU: ttgl.constexpr, CC: ttgl.constexpr, SEE: ttgl.constexpr = -1,
                sbias=None, VR: ttgl.constexpr = 8):
    """Softmax partition PAR (4 warps, one tile row per thread) for blocks PAR, PAR + 2, ... with its own S, P and O
    buffers and its own running (reference max, sum): scores -> lazy max -> P (bf16, shared). O is rescaled only when
    some row max grew by > 2^TAU, after this partition's previous PV. The two partitions' states merge at the end.
    No explicit barrier before the scons / pready arrives (the arrive's lowering syncs the partition first); the any-row
    rescale vote comes right after the max (its shared-memory round trip overlaps the exponentials); P is converted to
    bf16 before the wait for the previous PV."""
    s_l: ttgl.constexpr = s_t.get_reg_layout()
    RL: ttgl.constexpr = ttgl.SliceLayout(1, s_l)
    i_r = ttgl.arange(0, 128, layout=RL)
    rr = i_r % (VR + CC)
    rowv = i_r < 4 * (VR + CC)
    # SEE >= 0 (a trained drafter's canvas starting at the recipe's canvas row SEE): canvas row c also sees the pass's
    # drafts at positions up to P + SEE + c - 1 (the ones accepted when row c drafts next), their scores plus sbias
    if SEE >= 0:
        limit = ttgl.where(rr < VR, P + rr, ttgl.minimum(ttgl.maximum(P + rr - VR - 1 + SEE, P), P + VR - 1))
    else:
        limit = ttgl.where(rr < VR, P + rr, P)
    m_ref = ttgl.full([128], -float("inf"), ttgl.float32, layout=RL)
    l_i = ttgl.zeros([128], ttgl.float32, layout=RL)
    cols = ttgl.arange(0, BN, layout=ttgl.SliceLayout(0, s_l))
    for k in range(0, (nb - PAR + 1) // 2):
        jj = 2 * k + PAR
        mbarrier.wait(sready_b, k & 1)
        s = s_t.load(s_l)
        mbarrier.arrive(scons_b, count=1)
        # blocks wholly below P are visible to every row: no mask (the scale is folded into the exp2 FMA)
        if (b0 + jj + 1) * BN <= P:
            m_blk = ttgl.max(s, 1) * qk_scale
        else:
            kcol = (b0 + jj) * BN + cols
            vis = (kcol[None, :] <= limit[:, None]) & (kcol < total)[None, :] & rowv[:, None]
            if SEE >= 0:
                s = ttgl.where((kcol[None, :] > P) & (rr >= VR)[:, None], s + sbias[:, None], s)
            s = ttgl.where(vis, s, -float("inf"))
            m_blk = ttgl.max(s, 1) * qk_scale
        need = (m_blk > m_ref + TAU) & rowv
        anyn = ttgl.max(ttgl.where(need, 1, 0), 0)
        m_upd = ttgl.where(need, m_blk, m_ref)
        alpha = ttgl.where(m_ref == -float("inf"), 0.0, ttgl.exp2(m_ref - m_upd))
        m_use = ttgl.where(m_upd == -float("inf"), 0.0, m_upd)
        p = ttgl.exp2(s * qk_scale - m_use[:, None])
        l_i = l_i * alpha + ttgl.sum(p, 1)
        m_ref = m_upd
        pb16 = ttgl.convert_layout(p.to(ttgl.bfloat16), p_buf.get_reg_layout())
        if k >= 1:       # this partition's previous PV done: P buffer and O are ours
            mbarrier.wait(pfree_b, (k - 1) & 1)
            resc = anyn > 0
            if resc:
                o_l: ttgl.constexpr = o_t.get_reg_layout()
                o_t.store(o_t.load(o_l) * ttgl.convert_layout(alpha, ttgl.SliceLayout(1, o_l))[:, None])
        p_buf.store(pb16)
        mbarrier.arrive(pready_b, count=1)
    if PAR == 1:     # hand the state to the merge (default partition) through shared memory
        st_s.slice(0, 128).store(m_ref)
        st_s.slice(128, 128).store(l_i)
    return m_ref, l_i


@gluon.jit
def _ws_softmax1(s_t, o_t, p_buf, sready_b, scons_b, pready_b, pfree_b, st_s, nb, b0, P, total, qk_scale,
                 BN: ttgl.constexpr, TAU: ttgl.constexpr, CC: ttgl.constexpr, SEE: ttgl.constexpr = -1, vb_ptr=None,
                 kvh=0, VR: ttgl.constexpr = 8):
    _ws_softmax(s_t, o_t, p_buf, sready_b, scons_b, pready_b, pfree_b, st_s, nb, b0, P, total, qk_scale, 1, BN, TAU,
                CC, SEE, _see_bias(vb_ptr, kvh, s_t, CC, SEE, VR), VR)


@gluon.jit
def _ws_loader_p(k_desc, v_desc, k_s, v_s, kready, kfree, vready, vfree, row0, b0, nb, kcol,
                 BN: ttgl.constexpr, NK: ttgl.constexpr, NV: ttgl.constexpr, nold, EARLY: ttgl.constexpr,
                 KL: ttgl.constexpr = 0):
    _ws_loader(k_desc, v_desc, k_s, v_s, kready, kfree, vready, vfree, row0, b0, nb, kcol, BN, NK, NV, nold, EARLY,
               KL)


@gluon.jit
def _ws_softmax0q(s_t, o_t, p_buf, sready_b, scons_b, pready_b, pfree_b, st_s, nb, b0, P, total, qk_scale, q_ptr, q_s,
                  q_rdy, b, kvh, NB, BN: ttgl.constexpr, TAU: ttgl.constexpr, CC: ttgl.constexpr, j=0,
                  kc_ptr=None, vc_ptr=None, kc_s=None, vc_s=None, sc_t=None, cbar=None, SEE: ttgl.constexpr = -1,
                  vb_ptr=None, VR: ttgl.constexpr = 8, FILL: ttgl.constexpr = False):
    """even-block partition with PDL: PDL wait, the Q tile -> shared memory (MMA warp waits on q_rdy), then
    the even-block softmax"""
    NW: ttgl.constexpr = ttgl.num_warps()
    _gdc_wait()
    LQ: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    iq = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, LQ))
    dq = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LQ))
    rq = iq % (VR + CC)
    gq = ttgl.where(rq < VR, b * VR + rq, NB * VR + b * CC + (rq - VR)).to(ttgl.int64)
    hq = kvh * 4 + ttgl.minimum(iq // (VR + CC), 3)
    q_s.store(ttgl.load(q_ptr + (gq[:, None] * 8 + hq[:, None]) * 128 + dq[None, :],
                        mask=(iq < 4 * (VR + CC))[:, None],
                        other=0.0))
    fence_async_shared()
    ttgl.barrier()
    mbarrier.arrive(q_rdy, count=1)
    if j == 0:   # canvas keys/values -> shared and the canvas scores Q Kc^T now (the tail only finishes them)
        _canvas_keys(kc_s, kc_ptr, b, kvh, NW, CC, FILL)
        _canvas_keys(vc_s, vc_ptr, b, kvh, NW, CC, FILL)
        fence_async_shared()
        ttgl.barrier()
        tcgen05_mma(q_s, kc_s.permute((1, 0)), sc_t, use_acc=False, mbarriers=[cbar])
    return _ws_softmax(s_t, o_t, p_buf, sready_b, scons_b, pready_b, pfree_b, st_s, nb, b0, P, total, qk_scale, 0, BN,
                       TAU, CC, SEE, _see_bias(vb_ptr, kvh, s_t, CC, SEE, VR), VR)


@gluon.jit
def _ws_mma_q(q_s, k_s, v_s, p_0, p_1, s_t0, s_t1, o_t0, o_t1, kready, kfree, vready, vfree, sready, scons, pready,
              pfree, nb, q_rdy, NK: ttgl.constexpr, NV: ttgl.constexpr, LAG: ttgl.constexpr = 1):
    mbarrier.wait(q_rdy, 0)
    _ws_mma(q_s, k_s, v_s, p_0, p_1, s_t0, s_t1, o_t0, o_t1, kready, kfree, vready, vfree, sready, scons, pready, pfree,
            nb, NK, NV, LAG)


@gluon.jit
def _fa_ws_split_kernel(q_ptr, k_desc, v_desc, pos_ptr, slot_ptr, nact_ptr, o_ptr, m_ptr, l_ptr, qk_scale, NB, S,
                        kc_ptr, vc_ptr, BN: ttgl.constexpr, TARGET: ttgl.constexpr, NBP: ttgl.constexpr,
                        NK: ttgl.constexpr, NV: ttgl.constexpr, TAU: ttgl.constexpr, PDL: ttgl.constexpr,
                        TST: ttgl.constexpr = 0, CC: ttgl.constexpr = 16, ONE: ttgl.constexpr = False, out_ptr=None,
                        u_ptr=None, TAB: ttgl.constexpr = False, SEE: ttgl.constexpr = -1, vb_ptr=None, VR: ttgl.constexpr = 8,
                        FILL: ttgl.constexpr = False):
    """FILL: a shorter canvas fills the places of the rows it leaves out (_canvas_keys).
    SEE, vb_ptr: a trained drafter's canvas rows see the drafts (_ws_softmax).
    TAB: the units come from the pass's table (battn.py::_bsched_kernel), longest first, instead of _sched.
    ONE (needs TST): a request with a single unit gets its attention rows from here, the combine skips it.
    With PDL: schedule and the K/V blocks of earlier passes' keys before the wait on the CCA kernel (it
    writes only this pass's keys P..P+7, q, kc, vc); the Q tile and blocks with this pass's keys after it."""
    kvh = ttgl.program_id(0)
    w = ttgl.program_id(1)
    NW: ttgl.constexpr = ttgl.num_warps()
    ttgl.static_assert(NW == 4)
    q_lay: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([128, 128], ttgl.bfloat16)
    c_lay: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([16, 128], ttgl.bfloat16)
    pc_lay: ttgl.constexpr = ttgl.NVMMASharedLayout.get_default_for([128, 16], ttgl.bfloat16)
    q_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 128], q_lay)
    k_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [NK, BN, 128], k_desc.layout)
    v_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [NV, BN, 128], v_desc.layout)
    kc_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [16, 128], c_lay)
    vc_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [16, 128], c_lay)
    pc_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [128, 16], pc_lay)
    kready = mbarrier.allocate_mbarrier(batch=NK)
    kfree = mbarrier.allocate_mbarrier(batch=NK)
    vready = mbarrier.allocate_mbarrier(batch=NV)
    vfree = mbarrier.allocate_mbarrier(batch=NV)
    sready = mbarrier.allocate_mbarrier(batch=2)
    scons = mbarrier.allocate_mbarrier(batch=2)
    pready = mbarrier.allocate_mbarrier(batch=2)
    pfree = mbarrier.allocate_mbarrier(batch=2)
    cbar = mbarrier.allocate_mbarrier()
    for i in ttgl.static_range(NK):
        mbarrier.init(kready.index(i), count=1)
        mbarrier.init(kfree.index(i), count=1)
    for i in ttgl.static_range(NV):
        mbarrier.init(vready.index(i), count=1)
        mbarrier.init(vfree.index(i), count=1)
    for i in ttgl.static_range(2):
        mbarrier.init(sready.index(i), count=1)
        mbarrier.init(scons.index(i), count=1)
        mbarrier.init(pready.index(i), count=1)
        mbarrier.init(pfree.index(i), count=1)
    mbarrier.init(cbar, count=1)
    fence_async_shared()
    s_t0 = allocate_tensor_memory(ttgl.float32, [128, BN], TensorMemoryLayout([128, BN], col_stride=1))
    s_t1 = allocate_tensor_memory(ttgl.float32, [128, BN], TensorMemoryLayout([128, BN], col_stride=1))
    o_t = allocate_tensor_memory(ttgl.float32, [128, 128], TensorMemoryLayout([128, 128], col_stride=1))
    o_t1 = allocate_tensor_memory(ttgl.float32, [128, 128], TensorMemoryLayout([128, 128], col_stride=1))
    sc_t = allocate_tensor_memory(ttgl.float32, [128, 16], TensorMemoryLayout([128, 16], col_stride=1))
    st_s = ttgl.allocate_shared_memory(ttgl.float32, [256],
                                       ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0]))
    # P buffers in tensor memory: bf16 packed, BN / 2 columns each
    pp_t = allocate_tensor_memory(ttgl.float32, [128, BN], TensorMemoryLayout([128, BN], col_stride=1))
    pp_b = pp_t._reinterpret(ttgl.bfloat16, [128, 2 * BN], TensorMemoryLayout([128, 2 * BN], col_stride=1))
    pb0 = pp_b.slice(0, BN)
    pb1 = pp_b.slice(BN, BN)
    q_rdy = mbarrier.allocate_mbarrier()
    mbarrier.init(q_rdy, count=1)
    fence_async_shared()
    if TAB:
        total_u = ttgl.load(u_ptr)
        b = ttgl.load(u_ptr + 8 + w * 8)
        b0 = ttgl.load(u_ptr + 9 + w * 8)
        nb = ttgl.load(u_ptr + 10 + w * 8)
        wo = ttgl.load(u_ptr + 11 + w * 8)
        single = ttgl.load(u_ptr + 12 + w * 8) != 0
        j = b0
    else:
        b, j, nb_b, CH, total_u = _sched(pos_ptr, nact_ptr, NB, w, BN, TARGET, NBP)
        b0 = j * CH
        nb = ttgl.minimum(b0 + CH, nb_b) - b0
        wo = w
        single = nb_b <= CH
    if PDL:
        if w >= total_u:
            _gdc_wait()
        if w < total_u:
            P = ttgl.load(pos_ptr + b)
            total = P + 8
            row0 = ttgl.load(slot_ptr + b) * S
            nold = ttgl.minimum(ttgl.maximum(P // BN - b0, 0), nb)      # blocks of keys < P only
            m_ref, l_i = ttgl.warp_specialize(
                [(_ws_softmax0q,
                  (s_t0, o_t, pb0, sready.index(0), scons.index(0), pready.index(0), pfree.index(0), st_s, nb, b0, P,
                   total, qk_scale, q_ptr, q_s, q_rdy, b, kvh, NB, BN, TAU, CC, j, kc_ptr, vc_ptr, kc_s,
                   vc_s, sc_t, cbar, SEE, vb_ptr, VR, FILL)),
                 (_ws_softmax1, (s_t1, o_t1, pb1, sready.index(1), scons.index(1), pready.index(1), pfree.index(1),
                                 st_s, nb, b0, P, total, qk_scale, BN, TAU, CC, SEE, vb_ptr, kvh, VR)),
                 (_ws_loader_p, (k_desc, v_desc, k_s, v_s, kready, kfree, vready, vfree, row0, b0, nb, kvh * 128, BN,
                                 NK, NV, nold, True, 2)),
                 (_ws_mma_q, (q_s, k_s, v_s, pb0, pb1, s_t0, s_t1, o_t, o_t1, kready, kfree, vready, vfree, sready,
                              scons, pready, pfree, nb, q_rdy, NK, NV, 2))], [4, 1, 1], [192, 48, 48])
            _ws_split_tail(m_ref, l_i, o_t, o_t1, s_t0, st_s, sc_t, q_s, kc_s, vc_s, pc_s, pfree, cbar, kc_ptr, vc_ptr,
                           o_ptr, m_ptr, l_ptr, nb, b, j, wo, kvh, qk_scale, True, TST, CC, ONE, single, out_ptr, NB, VR, FILL)
    if not PDL:
        if w < total_u:
            P = ttgl.load(pos_ptr + b)
            total = P + 8
            row0 = ttgl.load(slot_ptr + b) * S
            LQ: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
            iq = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, LQ))
            dq = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LQ))
            rq = iq % (VR + CC)
            gq = ttgl.where(rq < VR, b * VR + rq, NB * VR + b * CC + (rq - VR)).to(ttgl.int64)
            hq = kvh * 4 + ttgl.minimum(iq // (VR + CC), 3)
            q_s.store(ttgl.load(q_ptr + (gq[:, None] * 8 + hq[:, None]) * 128 + dq[None, :],
                        mask=(iq < 4 * (VR + CC))[:, None],
                                other=0.0))
            fence_async_shared()
            ttgl.barrier()
            m_ref, l_i = ttgl.warp_specialize(
                [(_ws_softmax, (s_t0, o_t, pb0, sready.index(0), scons.index(0), pready.index(0), pfree.index(0), st_s,
                                nb, b0, P, total, qk_scale, 0, BN, TAU, CC, SEE,
                                _see_bias(vb_ptr, kvh, s_t0, CC, SEE, VR), VR)),
                 (_ws_softmax1, (s_t1, o_t1, pb1, sready.index(1), scons.index(1), pready.index(1), pfree.index(1),
                                 st_s, nb, b0, P, total, qk_scale, BN, TAU, CC, SEE, vb_ptr, kvh, VR)),
                 (_ws_loader_p, (k_desc, v_desc, k_s, v_s, kready, kfree, vready, vfree, row0, b0, nb, kvh * 128, BN,
                                 NK, NV, 0, False, 2)),
                 (_ws_mma, (q_s, k_s, v_s, pb0, pb1, s_t0, s_t1, o_t, o_t1, kready, kfree, vready, vfree, sready, scons,
                            pready, pfree, nb, NK, NV, 2))], [4, 1, 1], [192, 48, 48])
            _ws_split_tail(m_ref, l_i, o_t, o_t1, s_t0, st_s, sc_t, q_s, kc_s, vc_s, pc_s, pfree, cbar, kc_ptr, vc_ptr,
                           o_ptr, m_ptr, l_ptr, nb, b, j, wo, kvh, qk_scale, False, TST, CC, ONE, single, out_ptr, NB, VR, FILL)
    if PDL:
        _gdc_launch()


@gluon.jit
def _ost(o_ptr, x, w, kvh, c: ttgl.constexpr, NW: ttgl.constexpr, CC: ttgl.constexpr, VR: ttgl.constexpr = 8):
    """columns [32 c, 32 c + 32) of a unit's O ([128, 32] fp32, tensor-memory row layout) -> its partial rows, through
    a row-contiguous layout (a warp stores 4 rows x 128 bytes per instruction)"""
    LS: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    xs = ttgl.convert_layout(x, LS)
    io = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, LS))
    do = c * 32 + ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LS))
    pb = ((w * 8 + kvh * 4 + ttgl.minimum(io // (VR + CC), 3)) * 32 + io % (VR + CC)).to(ttgl.int64)
    ttgl.store(o_ptr + pb[:, None] * 128 + do[None, :], xs, mask=(io < 4 * (VR + CC))[:, None])


@gluon.jit
def _ost1(out_ptr, x, l_i, b, kvh, NB, c: ttgl.constexpr, NW: ttgl.constexpr, CC: ttgl.constexpr,
          VR: ttgl.constexpr = 8):
    """columns [32 c, 32 c + 32) of a request's only unit: its finished attention rows O / l (what the combine computes from
    one partial)"""
    LS: ttgl.constexpr = ttgl.BlockedLayout([1, 4], [4, 8], [NW, 1], [1, 0])
    xs = ttgl.convert_layout(x, LS)
    ls = ttgl.convert_layout(l_i, ttgl.SliceLayout(1, LS))
    io = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, LS))
    do = c * 32 + ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LS))
    rq = io % (VR + CC)
    gr = ttgl.where(rq < VR, b * VR + rq, NB * VR + b * CC + (rq - VR)).to(ttgl.int64)
    pb = gr * 8 + kvh * 4 + ttgl.minimum(io // (VR + CC), 3)
    ttgl.store(out_ptr + pb[:, None] * 128 + do[None, :], (xs / ls[:, None]).to(ttgl.bfloat16),
               mask=(io < 4 * (VR + CC))[:, None])


@gluon.jit
def _ws_split_tail(m_ref, l_i, o_t, o_t1, s_t0, st_s, sc_t, q_s, kc_s, vc_s, pc_s, pfree, cbar, kc_ptr, vc_ptr, o_ptr,
                   m_ptr, l_ptr, nb, b, j, w, kvh, qk_scale, CPRE: ttgl.constexpr, TST: ttgl.constexpr,
                   CC: ttgl.constexpr, ONE: ttgl.constexpr = False, single=False, out_ptr=None, NB=0, VR: ttgl.constexpr = 8,
                   FILL: ttgl.constexpr = False):
    """after the key loop: merge the two softmax partitions, the canvas block (unit 0), partial O / m / l stores.
    TST: the merge and the O store in 32-column chunks; a unit without the canvas block stores its merged chunks from
    registers, and every O store goes through a row-contiguous layout (a warp writes whole 128-byte lines instead of
    16 bytes of 32 rows: the row-per-thread store was ~1.7 us of the tail). Same expressions per element: bitwise."""
    NW: ttgl.constexpr = ttgl.num_warps()
    lc: ttgl.constexpr = o_t.slice(0, 32).get_reg_layout()
    SC: ttgl.constexpr = ttgl.SliceLayout(1, lc)
    s_l: ttgl.constexpr = s_t0.get_reg_layout()
    RL: ttgl.constexpr = ttgl.SliceLayout(1, s_l)
    i_r = ttgl.arange(0, 128, layout=RL)
    rr = i_r % (VR + CC)
    rowv = i_r < 4 * (VR + CC)
    mbarrier.wait(pfree.index(0), ((nb + 1) // 2 - 1) & 1)
    if nb >= 2:
        mbarrier.wait(pfree.index(1), (nb // 2 - 1) & 1)
        ttgl.barrier()
        m1 = st_s.slice(0, 128).load(RL)
        l1 = st_s.slice(128, 128).load(RL)
        m_new = ttgl.maximum(m_ref, m1)
        m_s = ttgl.where(m_new == -float("inf"), 0.0, m_new)
        a0 = ttgl.where(m_ref == -float("inf"), 0.0, ttgl.exp2(m_ref - m_s))
        a1 = ttgl.where(m1 == -float("inf"), 0.0, ttgl.exp2(m1 - m_s))
        o_lm: ttgl.constexpr = o_t.get_reg_layout()
        OSL: ttgl.constexpr = ttgl.SliceLayout(1, o_lm)
        if TST:
            a0c = ttgl.convert_layout(a0, SC)
            a1c = ttgl.convert_layout(a1, SC)
            for c in ttgl.static_range(4):
                omc = (o_t.slice(c * 32, 32).load(lc) * a0c[:, None]
                       + o_t1.slice(c * 32, 32).load(lc) * a1c[:, None])
                if j == 0:
                    o_t.slice(c * 32, 32).store(omc)
                else:
                    _ost(o_ptr, omc, w, kvh, c, NW, CC, VR)
        else:
            om = (o_t.load(o_lm) * ttgl.convert_layout(a0, OSL)[:, None]
                  + o_t1.load(o_lm) * ttgl.convert_layout(a1, OSL)[:, None])
            o_t.store(om)
        l_i = l_i * a0 + l1 * a1
        m_ref = m_new
    if j == 0:   # canvas-canvas block (canvas rows only): 16 keys from kc / vc
        if not CPRE:
            _canvas_keys(kc_s, kc_ptr, b, kvh, NW, CC, FILL)
            _canvas_keys(vc_s, vc_ptr, b, kvh, NW, CC, FILL)
            fence_async_shared()
            ttgl.barrier()
            tcgen05_mma(q_s, kc_s.permute((1, 0)), sc_t, use_acc=False, mbarriers=[cbar])
        sc_l: ttgl.constexpr = sc_t.get_reg_layout()
        mbarrier.wait(cbar, 0)
        sc = sc_t.load(sc_l) * qk_scale
        rrc = ttgl.convert_layout(rr, ttgl.SliceLayout(1, sc_l))
        rvc = ttgl.convert_layout(rowv, ttgl.SliceLayout(1, sc_l))
        cvis = ((rrc >= VR) & rvc)[:, None]
        if CC < 16 and not FILL:     # a shorter canvas: the rest of the 16-key tile is empty
            cvis = cvis & (ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, sc_l)) < CC)[None, :]
        sc = ttgl.where(cvis, sc, -float("inf"))
        m_c = ttgl.convert_layout(m_ref, ttgl.SliceLayout(1, sc_l))
        m_new = ttgl.maximum(m_c, ttgl.max(sc, 1))
        alpha = ttgl.where(m_c == -float("inf"), 0.0, ttgl.exp2(m_c - m_new))
        m_use = ttgl.where(m_new == -float("inf"), 0.0, m_new)
        pc = ttgl.exp2(sc - m_use[:, None])
        o_l: ttgl.constexpr = o_t.get_reg_layout()
        o_t.store(o_t.load(o_l) * ttgl.convert_layout(alpha, ttgl.SliceLayout(1, o_l))[:, None])
        l_i = l_i * ttgl.convert_layout(alpha, RL) + ttgl.convert_layout(ttgl.sum(pc, 1), RL)
        m_ref = ttgl.convert_layout(m_new, RL)
        pc_s.store(pc.to(ttgl.bfloat16))
        fence_async_shared()
        ttgl.barrier()
        tcgen05_mma(pc_s, vc_s, o_t, use_acc=True, mbarriers=[cbar])
        mbarrier.wait(cbar, 1)
    if TST:
        need_ld = (nb < 2) | (j == 0)
    else:
        need_ld = nb >= 0
    if TST:
        if need_ld:
            for c in ttgl.static_range(4):
                oc = o_t.slice(c * 32, 32).load(lc)
                if ONE:
                    if single:
                        _ost1(out_ptr, oc, l_i, b, kvh, NB, c, NW, CC, VR)
                    else:
                        _ost(o_ptr, oc, w, kvh, c, NW, CC, VR)
                else:
                    _ost(o_ptr, oc, w, kvh, c, NW, CC, VR)
    elif need_ld:
        o_l2: ttgl.constexpr = o_t.get_reg_layout()
        o = o_t.load(o_l2)
        OR: ttgl.constexpr = ttgl.SliceLayout(1, o_l2)
        io = ttgl.arange(0, 128, layout=OR)
        do = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, o_l2))
        pb = ((w * 8 + kvh * 4 + ttgl.minimum(io // (VR + CC), 3)) * 32 + io % (VR + CC)).to(ttgl.int64)
        ttgl.store(o_ptr + pb[:, None] * 128 + do[None, :], o, mask=(io < 4 * (VR + CC))[:, None])
    pbr = ((w * 8 + kvh * 4 + ttgl.minimum(i_r // (VR + CC), 3)) * 32 + rr).to(ttgl.int64)
    ttgl.store(m_ptr + pbr, m_ref, mask=rowv)
    ttgl.store(l_ptr + pbr, l_i, mask=rowv)


def _kv_desc(t, bn):
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    lay = ttgl.NVMMASharedLayout.get_default_for([bn, 128], ttgl.bfloat16)
    return TensorDescriptor.from_tensor(t.view(t.shape[0] * t.shape[1], 256), [bn, 128], lay)


@gluon.jit
def _comb_gl_kernel(o_ptr, m_ptr, l_ptr, pos_ptr, nact_ptr, out_ptr, NB, BN: ttgl.constexpr, TARGET: ttgl.constexpr,
                    NBP: ttgl.constexpr, CW: ttgl.constexpr, H: ttgl.constexpr, PDL: ttgl.constexpr,
                    CC: ttgl.constexpr = 16, VR: ttgl.constexpr = 8):
    """Combine: merges the units' partials of H heads of one (row, request) per program (2 warps per head, 2 H warps)
    with an online log-sum-exp over unit chunks [CW, 128] (2 warps by unit, 4 columns per thread; unit vectors on the
    lanes of the head's warps). These layouts fix the rounding of every reduction."""
    hg = ttgl.program_id(0)
    row = ttgl.program_id(1)
    b = ttgl.program_id(2)
    L3: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 4], [1, 1, 32], [H, 2, 1], [2, 1, 0])
    LV: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [H, 2], [1, 0])
    LO: ttgl.constexpr = ttgl.SliceLayout(1, L3)          # [H, 128]
    LW: ttgl.constexpr = ttgl.SliceLayout(2, L3)          # [H, CW] for the o weighting
    if PDL:
        _gdc_launch()
    hh = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LO))
    d = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LO))
    gr = ttgl.where(row < VR, b * VR + row, NB * VR + b * CC + (row - VR)).to(ttgl.int64)
    optr = out_ptr + (gr * 8 + hh[:, None]) * 128 + d[None, :]
    nact = ttgl.load(nact_ptr)
    if b >= nact:
        if PDL:
            _gdc_wait()
        ttgl.store(optr, ttgl.zeros([H, 128], ttgl.bfloat16, LO))
        return
    # the request's units (_sched)
    LS: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [2 * H, 1], [1, 0])
    br = ttgl.arange(0, NBP, layout=ttgl.SliceLayout(1, LS))
    bc = ttgl.arange(0, NBP, layout=ttgl.SliceLayout(0, LS))
    live = (bc < nact) & (bc < NB)
    P = ttgl.load(pos_ptr + bc, mask=live, other=0)
    nblk = ttgl.where(live, (P + 8 + BN - 1) // BN, 0)
    CH = ttgl.maximum((ttgl.sum(nblk, 0) + TARGET - 1) // TARGET, 1)
    nch = (nblk + CH - 1) // CH
    ends = ttgl.sum(ttgl.where(bc[None, :] <= br[:, None], nch[None, :], 0), 1)
    sel = br == b
    n = ttgl.sum(ttgl.where(sel, ttgl.convert_layout(nch, ttgl.SliceLayout(1, LS)), 0), 0)
    s0 = ttgl.sum(ttgl.where(sel, ends - ttgl.convert_layout(nch, ttgl.SliceLayout(1, LS)), 0), 0)
    if PDL:
        _gdc_wait()
    hv = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LV))
    hw = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LW))
    m_run = ttgl.full([H], -float("inf"), ttgl.float32, ttgl.SliceLayout(1, LV))
    l_run = ttgl.zeros([H], ttgl.float32, ttgl.SliceLayout(1, LV))
    acc = ttgl.zeros([H, 128], ttgl.float32, LO)
    d3 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, L3)))
    for c0 in range(0, n, CW):
        uv = c0 + ttgl.arange(0, CW, layout=ttgl.SliceLayout(0, LV))
        uw = c0 + ttgl.arange(0, CW, layout=ttgl.SliceLayout(0, LW))
        umv = (uv < n)[None, :]
        umw = (uw < n)[None, :]
        bv = ((s0 + uv)[None, :] * 8 + hv[:, None]) * 32 + row
        bw = ((s0 + uw)[None, :] * 8 + hw[:, None]) * 32 + row
        m_all = ttgl.load(m_ptr + bv, mask=umv, other=-float("inf"))
        l_all = ttgl.load(l_ptr + bv, mask=umv, other=0.0)
        m_w = ttgl.load(m_ptr + bw, mask=umw, other=-float("inf"))
        o_all = ttgl.load(o_ptr + bw.to(ttgl.int64)[:, :, None] * 128 + d3[None, None, :], mask=umw[:, :, None],
                          other=0.0)
        m_new = ttgl.maximum(m_run, ttgl.max(m_all, 1))
        a = ttgl.where(m_run == -float("inf"), 0.0, ttgl.exp2(m_run - m_new))
        wu = ttgl.where(m_all == -float("inf"), 0.0, ttgl.exp2(m_all - m_new[:, None]))
        m_new_w = ttgl.convert_layout(m_new, ttgl.SliceLayout(1, LW))
        wu_w = ttgl.where(m_w == -float("inf"), 0.0, ttgl.exp2(m_w - m_new_w[:, None]))
        l_run = l_run * a + ttgl.sum(l_all * wu, 1)
        acc = acc * ttgl.convert_layout(a, ttgl.SliceLayout(1, LO))[:, None] + ttgl.sum(o_all * wu_w[:, :, None], 1)
        m_run = m_new
    ttgl.store(optr, (acc / ttgl.convert_layout(l_run, ttgl.SliceLayout(1, LO))[:, None]).to(ttgl.bfloat16))


@gluon.jit
def _cmb_ld(o_ptr, m_ptr, l_ptr, s0, n, c0, row, hg, CW: ttgl.constexpr, H: ttgl.constexpr, L3: ttgl.constexpr,
            LV: ttgl.constexpr, LW: ttgl.constexpr):
    """_comb_gl_kernel's loads of one unit chunk [c0, c0 + CW) of (row, heads hg * H ..)"""
    hv = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LV))
    hw = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LW))
    d3 = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, L3)))
    uv = c0 + ttgl.arange(0, CW, layout=ttgl.SliceLayout(0, LV))
    uw = c0 + ttgl.arange(0, CW, layout=ttgl.SliceLayout(0, LW))
    umv = (uv < n)[None, :]
    umw = (uw < n)[None, :]
    bv = ((s0 + uv)[None, :] * 8 + hv[:, None]) * 32 + row
    bw = ((s0 + uw)[None, :] * 8 + hw[:, None]) * 32 + row
    m_all = ttgl.load(m_ptr + bv, mask=umv, other=-float("inf"))
    l_all = ttgl.load(l_ptr + bv, mask=umv, other=0.0)
    m_w = ttgl.load(m_ptr + bw, mask=umw, other=-float("inf"))
    o_all = ttgl.load(o_ptr + bw.to(ttgl.int64)[:, :, None] * 128 + d3[None, None, :], mask=umw[:, :, None],
                      other=0.0)
    return m_all, l_all, m_w, o_all


@gluon.jit
def _cmb_step(m_run, l_run, acc, m_all, l_all, m_w, o_all, LO: ttgl.constexpr, LW: ttgl.constexpr):
    """_comb_gl_kernel's online merge of one chunk (same expressions, same layouts)"""
    m_new = ttgl.maximum(m_run, ttgl.max(m_all, 1))
    a = ttgl.where(m_run == -float("inf"), 0.0, ttgl.exp2(m_run - m_new))
    wu = ttgl.where(m_all == -float("inf"), 0.0, ttgl.exp2(m_all - m_new[:, None]))
    m_new_w = ttgl.convert_layout(m_new, ttgl.SliceLayout(1, LW))
    wu_w = ttgl.where(m_w == -float("inf"), 0.0, ttgl.exp2(m_w - m_new_w[:, None]))
    l_run = l_run * a + ttgl.sum(l_all * wu, 1)
    acc = acc * ttgl.convert_layout(a, ttgl.SliceLayout(1, LO))[:, None] + ttgl.sum(o_all * wu_w[:, :, None], 1)
    return m_new, l_run, acc


@gluon.jit
def _wait_dep(x):
    """griddepcontrol.wait that consumes x (so the code computing x stays before the wait); returns x"""
    return ttgl.inline_asm_elementwise("griddepcontrol.wait; mov.b32 $0, $1;", "=r,r", [x], dtype=ttgl.int32,
                                       is_pure=False, pack=1)


@gluon.jit
def _comb_gl2_kernel(o_ptr, m_ptr, l_ptr, pos_ptr, nact_ptr, out_ptr, NB, BN: ttgl.constexpr, TARGET: ttgl.constexpr,
                     NBP: ttgl.constexpr, CW: ttgl.constexpr, H: ttgl.constexpr, PDL: ttgl.constexpr,
                    CC: ttgl.constexpr = 16, ONE: ttgl.constexpr = False, VR: ttgl.constexpr = 8):
    """_comb_gl_kernel for 2 rows of one request per program (H heads): nact and the positions load together, the
    request's unit range comes from a 1-D schedule (the same integers as the [NBP, NBP] prefix-sum tile) computed
    before the PDL wait, and while one row merges the next row's partials are already loading. Padding requests
    (b >= nact: no units, nothing loaded) store zeros through the same path. Per row the merge is _comb_gl_kernel's
    code in its layouts: bitwise identical output."""
    hg = ttgl.program_id(0)
    rb = ttgl.program_id(1)
    b = ttgl.program_id(2)
    L3: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 4], [1, 1, 32], [H, 2, 1], [2, 1, 0])
    LV: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [H, 2], [1, 0])
    LO: ttgl.constexpr = ttgl.SliceLayout(1, L3)          # [H, 128]
    LW: ttgl.constexpr = ttgl.SliceLayout(2, L3)          # [H, CW] for the o weighting
    L1: ttgl.constexpr = ttgl.BlockedLayout([1], [32], [2 * H], [0])
    if PDL:
        _gdc_launch()
    hh = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LO))
    d = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LO))
    nact = ttgl.load(nact_ptr)
    # the request's units: s0 = sum of nch over requests < b, n = nch[b] (_sched), over chunks of
    # SW requests (integer sums: any chunking gives the same values; 32-wide chunks keep registers at NBP = 64)
    SW: ttgl.constexpr = NBP
    NCK: ttgl.constexpr = (NBP + SW - 1) // SW
    tot = 0
    for c in ttgl.static_range(NCK):
        bc = c * SW + ttgl.arange(0, SW, layout=L1)
        Pc = ttgl.load(pos_ptr + bc, mask=bc < NB, other=0)
        tot += ttgl.sum(ttgl.where((bc < nact) & (bc < NB), (Pc + 8 + BN - 1) // BN, 0), 0)
    CH = ttgl.maximum((tot + TARGET - 1) // TARGET, 1)
    n = 0
    s0 = 0
    for c in ttgl.static_range(NCK):
        bc = c * SW + ttgl.arange(0, SW, layout=L1)
        Pc = ttgl.load(pos_ptr + bc, mask=bc < NB, other=0)
        nch = (ttgl.where((bc < nact) & (bc < NB), (Pc + 8 + BN - 1) // BN, 0) + CH - 1) // CH
        n += ttgl.sum(ttgl.where(bc == b, nch, 0), 0)
        s0 += ttgl.sum(ttgl.where(bc < b, nch, 0), 0)
    if PDL:
        s0 = _wait_dep(s0 + n * 0x10000)     # n < 2^15 units
        n = s0 // 0x10000
        s0 = s0 % 0x10000
    pad = b >= nact
    if ONE:
        if n == 1:      # the split kernel wrote this request's rows
            return
    if n <= CW:     # one chunk per row: rows pipelined (row rr + 1's loads in flight while row rr merges)
        cur = _cmb_ld(o_ptr, m_ptr, l_ptr, s0, n, 0, rb * 2, hg, CW, H, L3, LV, LW)
        for rr in ttgl.static_range(2):
            row = rb * 2 + rr
            if rr + 1 < 2:
                nxt = _cmb_ld(o_ptr, m_ptr, l_ptr, s0, n, 0, row + 1, hg, CW, H, L3, LV, LW)
            m_run = ttgl.full([H], -float("inf"), ttgl.float32, ttgl.SliceLayout(1, LV))
            l_run = ttgl.zeros([H], ttgl.float32, ttgl.SliceLayout(1, LV))
            acc = ttgl.zeros([H, 128], ttgl.float32, LO)
            m_run, l_run, acc = _cmb_step(m_run, l_run, acc, cur[0], cur[1], cur[2], cur[3], LO, LW)
            gr = ttgl.where(row < VR, b * VR + row, NB * VR + b * CC + (row - VR)).to(ttgl.int64)
            res = (acc / ttgl.convert_layout(l_run, ttgl.SliceLayout(1, LO))[:, None]).to(ttgl.bfloat16)
            if row < VR + CC:      # (an odd row count: the last pair has one row)
                ttgl.store(out_ptr + (gr * 8 + hh[:, None]) * 128 + d[None, :], ttgl.where(pad, 0.0, res).to(ttgl.bfloat16))
            if rr + 1 < 2:
                cur = nxt
    else:
        for rr in ttgl.static_range(2):
            row = rb * 2 + rr
            m_run = ttgl.full([H], -float("inf"), ttgl.float32, ttgl.SliceLayout(1, LV))
            l_run = ttgl.zeros([H], ttgl.float32, ttgl.SliceLayout(1, LV))
            acc = ttgl.zeros([H, 128], ttgl.float32, LO)
            for c0 in range(0, n, CW):
                ch_ = _cmb_ld(o_ptr, m_ptr, l_ptr, s0, n, c0, row, hg, CW, H, L3, LV, LW)
                m_run, l_run, acc = _cmb_step(m_run, l_run, acc, ch_[0], ch_[1], ch_[2], ch_[3], LO, LW)
            gr = ttgl.where(row < VR, b * VR + row, NB * VR + b * CC + (row - VR)).to(ttgl.int64)
            if row < VR + CC:      # (an odd row count: the last pair has one row)
                ttgl.store(out_ptr + (gr * 8 + hh[:, None]) * 128 + d[None, :],
                           (acc / ttgl.convert_layout(l_run, ttgl.SliceLayout(1, LO))[:, None]).to(ttgl.bfloat16))


@gluon.jit
def _comb_list_kernel(o_ptr, m_ptr, l_ptr, c_ptr, out_ptr, NB, CW: ttgl.constexpr, H: ttgl.constexpr,
                      PDL: ttgl.constexpr, RQ: ttgl.constexpr, CC: ttgl.constexpr = 16,
                      VR: ttgl.constexpr = 8):
    """_comb_gl2_kernel for the requests with more than one unit only (c_ptr: the pass's list of (request, first unit,
    units), battn.py::_bsched_kernel), RQ programs of 2 rows x 1 head per request, on a fixed grid: program i takes the
    work items i, i + grid, .. Per row the same loads and merge steps: bitwise."""
    hg0 = ttgl.program_id(0)
    L3: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 4], [1, 1, 32], [H, 2, 1], [2, 1, 0])
    LV: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [1, 32], [H, 2], [1, 0])
    LO: ttgl.constexpr = ttgl.SliceLayout(1, L3)
    LW: ttgl.constexpr = ttgl.SliceLayout(2, L3)
    if PDL:
        _gdc_launch()
    nm = ttgl.load(c_ptr)
    if PDL:
        nm = _wait_dep(nm)
    d = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, LO))
    for it in range(hg0, nm * RQ, ttgl.num_programs(0)):
        i = it // RQ
        q = it % RQ
        b = ttgl.load(c_ptr + 4 + i * 4)
        s0 = ttgl.load(c_ptr + 5 + i * 4)
        n = ttgl.load(c_ptr + 6 + i * 4)
        hg = q % 8
        rb = q // 8
        hh = hg * H + ttgl.arange(0, H, layout=ttgl.SliceLayout(1, LO))
        for rr in ttgl.static_range(2):
            row = rb * 2 + rr
            m_run = ttgl.full([H], -float("inf"), ttgl.float32, ttgl.SliceLayout(1, LV))
            l_run = ttgl.zeros([H], ttgl.float32, ttgl.SliceLayout(1, LV))
            acc = ttgl.zeros([H, 128], ttgl.float32, LO)
            for c0 in range(0, n, CW):
                ch_ = _cmb_ld(o_ptr, m_ptr, l_ptr, s0, n, c0, row, hg, CW, H, L3, LV, LW)
                m_run, l_run, acc = _cmb_step(m_run, l_run, acc, ch_[0], ch_[1], ch_[2], ch_[3], LO, LW)
            gr = ttgl.where(row < VR, b * VR + row, NB * VR + b * CC + (row - VR)).to(ttgl.int64)
            if row < VR + CC:      # (an odd row count: the last pair has one row)
                ttgl.store(out_ptr + (gr * 8 + hh[:, None]) * 128 + d[None, :],
                           (acc / ttgl.convert_layout(l_run, ttgl.SliceLayout(1, LO))[:, None]).to(ttgl.bfloat16))


def comb_list(att, out, NB: int):
    rq = 8 * ((att.nv + att.nc + 1) // 2)
    _comb_list_kernel[(min(att.nsm * 16, NB * rq),)](att.o, att.m, att.l, att.ctab, out, NB, CW=16, H=1, PDL=att.pdl,
                                                     RQ=rq, CC=att.nc, num_warps=2, launch_pdl=att.pdl, **att.vr)


def comb_gl2(att, pos, nact, out, NB: int, tg: int, nbp: int):
    """combine with one head x 2 rows per program"""
    _comb_gl2_kernel[(8, (att.nv + att.nc + 1) // 2, NB)](att.o, att.m, att.l, pos, nact, out, NB, BN=att.block_n, TARGET=tg,
                                 NBP=nbp, CW=16,
                                  H=1, PDL=att.pdl, CC=att.nc, num_warps=2, launch_pdl=att.pdl, **att.vr,
                                  **(dict(ONE=True) if NB >= att.one_min else {}))


def comb_gl(att, pos, nact, out, NB: int, tg: int, nbp: int):
    """combine with 2 heads x one row per program"""
    _comb_gl_kernel[(4, att.nv + att.nc, NB)](att.o, att.m, att.l, pos, nact, out, NB, BN=att.block_n, TARGET=tg,
                                 NBP=nbp, CW=16,
                                 H=2, PDL=att.pdl, CC=att.nc, num_warps=4, launch_pdl=att.pdl, **att.vr)


class GluonSplit:
    """Split stage of kernels/battn.py::BalancedAttention: the warp-specialized kernel _fa_ws_split_kernel with a K
    ring of 4 and a V ring of 3 blocks.

    What overlaps inside a CTA (every choice is bitwise; tail / mixed contexts at 24-48 requests 24-47 -> 19-36 us): K
    / V blocks of earlier passes' keys stream before the PDL wait on the CCA kernel; the canvas blocks are loaded and
    scored right behind Q; the MMA warp issues PV of block j - 2 after QK^T of block j (LAG), so a softmax
    partition's next scores are computed during its current softmax, which frees its S buffer right after the
    load; the loader issues K of block j before V of block j - 2 (KL), so a V slot held by the later PV does not hold
    back the next K; P goes through tensor memory, PV is a TS-MMA: no shared store + proxy fence per block."""

    def __init__(self):
        self._desc: dict = {}

    def __call__(self, att, q, k_cache, v_cache, kc, vc, pos, slots, nact, NB: int, S: int, tg: int, nbp: int, out=None, vb=None):
        bn = att.block_n
        key = (k_cache.data_ptr(), v_cache.data_ptr(), k_cache.shape[0], k_cache.shape[1], bn)
        d = self._desc.get(key)
        if d is None:
            d = self._desc[key] = (_kv_desc(k_cache, bn), _kv_desc(v_cache, bn))
        # tail merge + O store in 32-column chunks through a row-contiguous store layout: 3-6 requests -0.004..-0.055 ms
        # per pass, 12-24 -0.018..-0.039; 2 mixed, 7-10 neutral to worse
        tst = 1 if 3 <= NB <= 6 or NB >= 12 else 0
        _fa_ws_split_kernel[(2, tg + NB)](q, d[0], d[1], pos, slots, nact, att.o, att.m, att.l, att.qk_scale, NB, S, kc,
                                          vc, BN=bn, TARGET=tg, NBP=nbp, NK=att.rings[0], NV=att.rings[1], TAU=8.0, PDL=att.pdl, TST=tst,
                                          CC=att.nc, **att.vr, **(dict(FILL=True) if att.fill and att.nc else {}),
                                          num_warps=4, launch_pdl=att.pdl,
                                          **(dict(ONE=True, out_ptr=out) if NB >= att.one_min else {}),
                                          **(dict(u_ptr=att.utab, TAB=True) if NB >= att.tab_min else {}),
                                          **(dict(SEE=att.off, vb_ptr=vb) if vb is not None else {}))
