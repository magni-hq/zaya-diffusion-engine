"""Batched router MLP (Gluon): fc1 (_brfc1_gl_kernel), then fc2 + out / softmax / biased argmax in one launch per
16-row block (_brmlp_gl_kernel), instead of kernels/batched.py's _brfc_kernel (fc1) + _brfc_kernel (fc2) +
_brout_kernel.

Program g takes rows 16 g .. 16 g + 15 (one m16 tensor-core tile; rows >= M masked):
  fc1:  x = u rows (router state); z = bf(bf(x * rsqrt(mean(x^2) + eps)) * norm_w); h1 = bf(gelu(bf(z W1^T + b1)))
  fc2:  h2 = bf(gelu(bf(h1 W2^T + b2)))
  out:  logits = bf(h2 Wo^T) (17 classes), p = softmax, k = argmax(p + bias), route = k, rw = p[k].
Weights are staged before the PDL wait: fc1's in registers (the transposed mma B operand), fc2's and out_proj's in
shared memory. After the wait: one load of the 16 input rows, then the mma.sync chains with the activations passed
through shared memory only.

Bitwise identical to the Triton kernels (same roundings and expression order; the RMSNorm sum uses the layout of the
Triton fc1 kernel's [16, 256] load, one row per warp, 8 contiguous elements per lane; mma.sync m16n8k16 chains in
the same K order with the bias as the initial accumulator, which is what Triton makes of dot + bias; the softmax
reductions run in the mma layout of the logits as in _brout_kernel)."""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.ampere import async_copy, mma_v2

from .moe_gluon import _gdc_launch, _gdc_wait

_EPS = ttgl.constexpr(1e-5)


@gluon.jit
def _gelu(x):
    return 0.5 * x * (1.0 + ttgl.erf(x * 0.7071067811865476))


@gluon.jit
def _stage_w(w_s, w_ptr, LT: ttgl.constexpr, NW: ttgl.constexpr):
    """[256 out, 256 in] bf16 weight, row-contiguous coalesced loads -> shared memory (64-row chunks)"""
    RC: ttgl.constexpr = 4 * NW
    rn = ttgl.arange(0, RC, layout=ttgl.SliceLayout(1, LT))
    ck = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
    for c in ttgl.static_range(256 // RC):
        w_s.slice(c * RC, RC, dim=0).store(ttgl.load(w_ptr + (c * RC + rn)[:, None] * 256 + ck[None, :]))


@gluon.jit
def _stage_w_acp(w_s, w_ptr, LT: ttgl.constexpr, NW: ttgl.constexpr):
    """_stage_w with cp.async (all 8 chunks in flight at once, no register round trip; same smem contents).
    The caller commits and waits (async_copy.commit_group / wait_group) before reading w_s."""
    RC: ttgl.constexpr = 4 * NW
    rn = ttgl.arange(0, RC, layout=ttgl.SliceLayout(1, LT))
    ck = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
    for c in ttgl.static_range(256 // RC):
        async_copy.async_copy_global_to_shared(w_s.slice(c * RC, RC, dim=0),
                                               w_ptr + (c * RC + rn)[:, None] * 256 + ck[None, :])


@gluon.jit
def _ecol(e_s, c: ttgl.constexpr, L1: ttgl.constexpr):
    return e_s.slice(c, 1, dim=1).load(L1)


@gluon.jit
def _equad(e_s, c0: ttgl.constexpr, CR: ttgl.constexpr, L1: ttgl.constexpr):
    """one thread's partial of a row in the Triton mma layout: its two n8-tile repetitions (CR apart) x 2 columns"""
    v = ((_ecol(e_s, c0, L1) + _ecol(e_s, c0 + 1, L1)) + _ecol(e_s, c0 + CR, L1)) + _ecol(e_s, c0 + CR + 1, L1)
    return v


@gluon.jit
def _ewarp(e_s, w: ttgl.constexpr, CW: ttgl.constexpr, CR: ttgl.constexpr, L1: ttgl.constexpr):
    """a warp's partial of a row: its 4 quad lanes' partials combined by shfl.bfly (xor 2, then xor 1)"""
    s0 = _equad(e_s, w * CW + 0, CR, L1)
    s1 = _equad(e_s, w * CW + 2, CR, L1)
    s2 = _equad(e_s, w * CW + 4, CR, L1)
    s3 = _equad(e_s, w * CW + 6, CR, L1)
    t = (s0 + s2) + (s1 + s3)
    return t


@gluon.jit
def _sum32(e, MMA: ttgl.constexpr, NW: ttgl.constexpr, CW: ttgl.constexpr, CR: ttgl.constexpr):
    """row sums of e [16, 32] (fp32, layout MMA) in the order of Triton's tl.sum(axis 1) over the [32, 32] mma
    layout of _brout_kernel at BR = 32 / 4 warps (warps_per_cta [2, 2]): per thread its 4 elements, then the quad
    lanes, then the two column warps. Exact emulation through shared memory, column by column."""
    E_S: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0])
    L1: ttgl.constexpr = ttgl.BlockedLayout([1, 1], [32, 1], [NW, 1], [1, 0])
    e_s = ttgl.allocate_shared_memory(ttgl.float32, [16, 32], E_S)
    e_s.store(e)
    ttgl.barrier()
    tot = _ewarp(e_s, 0, CW, CR, L1) + _ewarp(e_s, 1, CW, CR, L1)
    return ttgl.convert_layout(ttgl.sum(tot, 1), ttgl.SliceLayout(1, MMA))


@gluon.jit
def _sum32r(e, MMA: ttgl.constexpr, NW: ttgl.constexpr):
    """_sum32 for the order found bitwise with each row in one thread's registers: column
    c = rep * 16 + wn * 8 + q * 2 + j; per (wn, q): ((j0 rep0 + j0 rep1) + j1 rep0) + j1 rep1; quad lanes xor 2 then
    xor 1; then the two warps."""
    LR: ttgl.constexpr = ttgl.BlockedLayout([1, 32], [32, 1], [NW, 1], [1, 0])
    x = ttgl.convert_layout(e, LR)
    x6 = ttgl.reshape(x, [16, 2, 2, 2, 2, 2])           # rep, wn, qh, ql, j
    j0, j1 = ttgl.split(x6)                               # [16, rep, wn, qh, ql]
    j0a, j0b = ttgl.split(ttgl.permute(j0, (0, 2, 3, 4, 1)))     # [16, wn, qh, ql] at rep 0 / 1
    j1a, j1b = ttgl.split(ttgl.permute(j1, (0, 2, 3, 4, 1)))
    sq = ((j0a + j0b) + j1a) + j1b
    q0, q1 = ttgl.split(ttgl.permute(sq, (0, 1, 3, 2)))  # qh = 0 / 1: [16, wn, ql]
    u = q0 + q1
    l0, l1 = ttgl.split(u)                                # ql = 0 / 1: [16, wn]
    t = l0 + l1
    w0, w1 = ttgl.split(t)
    return ttgl.convert_layout(w0 + w1, ttgl.SliceLayout(1, MMA))


@gluon.jit
def _mma_k(a_s, b_s, acc, DA: ttgl.constexpr, DB: ttgl.constexpr, KC: ttgl.constexpr):
    """acc += A[16, 256] B[256, N] with A in a_s [16, 256] and B^T in b_s [N, 256] (shared), K in KC-wide chunks in
    order (the same mma.sync k16 sequence per accumulator as one K = 256 product)"""
    for k in ttgl.static_range(256 // KC):
        a = a_s.slice(k * KC, KC, dim=1).load(DA)
        b = b_s.slice(k * KC, KC, dim=1).permute((1, 0)).load(DB)
        acc = mma_v2(a, b, acc)
    return acc


@gluon.jit
def _brmlp_gl_kernel(x_ptr, w2_ptr, b2_ptr, wo_ptr, bias_ptr, route_ptr, rw_ptr, M, PDL: ttgl.constexpr,
                     SM32: ttgl.constexpr = 0, BL: ttgl.constexpr = 1, ids_ptr=None, IDS: ttgl.constexpr = False):
    """BL: 16-row blocks per program, one after the other with the weights staged once (one program fits an SM: with 1,
    3072 rows run in two waves). IDS: also ids = route, 0 for rows without an expert (fi_moe.py).
    SM32 (> 768 rows): the softmax row sum in the order of the BR = 32 Triton _brout_kernel
    (_sum32), everything else unchanged."""
    NW: ttgl.constexpr = ttgl.num_warps()
    MMA: ttgl.constexpr = ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, NW], instr_shape=[16, 8])
    DA: ttgl.constexpr = ttgl.DotOperandLayout(0, MMA, 2)
    DB: ttgl.constexpr = ttgl.DotOperandLayout(1, MMA, 2)
    LT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])     # [rows, 256] row-contiguous
    SH: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
    pid = ttgl.program_id(0)
    nm = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, MMA))
    b2 = ttgl.load(b2_ptr + nm).to(ttgl.float32)
    cm32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, MMA))
    cmask = cm32 < 17
    bias = ttgl.load(bias_ptr + cm32, mask=cmask, other=0.0)
    w_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [256, 256], SH)
    _stage_w(w_s, w2_ptr, LT, NW)
    wo_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [32, 256], SH)
    LO: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    ro = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LO))
    co = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LO))
    wo_s.store(ttgl.load(wo_ptr + ro[:, None] * 256 + co[None, :], mask=(ro < 17)[:, None], other=0.0))
    a_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [16, 256], SH)
    if PDL:
        _gdc_launch()
        _gdc_wait()
    for bk in ttgl.static_range(BL):
        r0 = (pid * BL + bk) * 16
        rx = r0 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, LT))
        kk = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
        xm = (rx < M)[:, None]
        x = ttgl.load(x_ptr + rx[:, None] * 256 + kk[None, :], mask=xm, other=0.0)
        rm = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, MMA))[:, None]
        if bk > 0:
            ttgl.barrier()      # every warp has read the last block's a_s
        a_s.store(x)
        ttgl.barrier()
        # (the same mma chain; K-chunks keep W2 out of registers when several blocks share the program)
        if BL > 1:
            y2 = _mma_k(a_s, w_s, ttgl.where(rm >= 0, b2[None, :], 0.0), DA, DB, 16)
        else:
            y2 = mma_v2(a_s.load(DA), w_s.permute((1, 0)).load(DB), ttgl.where(rm >= 0, b2[None, :], 0.0))
        h2 = _gelu(y2.to(ttgl.bfloat16).to(ttgl.float32)).to(ttgl.bfloat16)
        ttgl.barrier()                             # every warp has read ha
        a_s.store(h2)
        ttgl.barrier()
        ya = a_s.load(DA)
        wo = wo_s.permute((1, 0)).load(DB)
        lg = mma_v2(ya, wo, ttgl.full([16, 32], 0.0, ttgl.float32, MMA)).to(ttgl.bfloat16).to(ttgl.float32)
        c = cm32
        lg = ttgl.where(cmask[None, :], lg, -float("inf"))
        p = ttgl.exp(lg - ttgl.max(lg, 1)[:, None])
        if SM32 == 2:
            p = p / _sum32r(p, MMA, NW)[:, None]
        elif SM32:
            p = p / _sum32(p, MMA, NW, 8, 16)[:, None]
        else:
            p = p / ttgl.sum(p, 1)[:, None]
        biased = ttgl.where(cmask[None, :], p + bias[None, :], -float("inf"))
        best = ttgl.max(biased, 1)
        kq = ttgl.min(ttgl.where(biased == best[:, None], c[None, :], 64), 1)
        w = ttgl.sum(ttgl.where(c[None, :] == kq[:, None], p, 0.0), 1)
        r16 = r0 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, MMA))
        ttgl.store(route_ptr + r16, kq, mask=r16 < M)
        ttgl.store(rw_ptr + r16, w, mask=r16 < M)
        if IDS:
            ttgl.store(ids_ptr + r16, ttgl.where(kq < 16, kq, 0), mask=r16 < M)


@gluon.jit
def _brfc1_gl_kernel(x_ptr, nw_ptr, w_ptr, b_ptr, out_ptr, M, PDL: ttgl.constexpr):
    """kernels/batched.py::_brfc_kernel(NORM, BO = 32, BR = 16) in Gluon: the 32-column W1 tile is
    loaded before the PDL wait straight into the mma B-operand registers (the Triton kernel converts it through
    shared memory after the wait). Same RMSNorm layout (8 contiguous elements per lane, rows over the 4 warps), same
    m16n8k16 chain with the bias as the initial accumulator, same epilogue: bitwise identical h1."""
    MMA: ttgl.constexpr = ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, 4], instr_shape=[16, 8])
    DA: ttgl.constexpr = ttgl.DotOperandLayout(0, MMA, 2)
    DB: ttgl.constexpr = ttgl.DotOperandLayout(1, MMA, 2)
    LT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    t = ttgl.program_id(0)
    rb = ttgl.program_id(1)
    kb = ttgl.arange(0, 256, layout=ttgl.SliceLayout(1, DB))
    nb = t * 32 + ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, DB))
    w = ttgl.load(w_ptr + nb[None, :] * 256 + kb[:, None])
    nm = t * 32 + ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, MMA))
    bias = ttgl.load(b_ptr + nm).to(ttgl.float32)
    kx = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
    nw = ttgl.load(nw_ptr + kx).to(ttgl.float32)
    rm = rb * 16 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, MMA))
    acc0 = ttgl.where(rm[:, None] >= 0, bias[None, :], 0.0)
    if PDL:
        _gdc_launch()
        _gdc_wait()
    rx = rb * 16 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, LT))
    x = ttgl.load(x_ptr + rx[:, None] * 256 + kx[None, :], mask=(rx < M)[:, None], other=0.0).to(ttgl.float32)
    inv = 1.0 / ttgl.sqrt(ttgl.sum(x * x, 1) / 256 + _EPS)
    z = ((x * inv[:, None]).to(ttgl.bfloat16).to(ttgl.float32) * nw[None, :]).to(ttgl.bfloat16)
    y = mma_v2(ttgl.convert_layout(z, DA), w, acc0)
    h = _gelu(y.to(ttgl.bfloat16).to(ttgl.float32)).to(ttgl.bfloat16)
    ttgl.store(out_ptr + rm[:, None] * 256 + nm[None, :], h, mask=(rm < M)[:, None])


def brfc1_gl(u, lw, h1, M: int, pdl: bool):
    """router fc1 (RMSNorm + W1 + GELU) of rows 0..M-1 of u -> h1; one program per (32 columns, 16 rows)"""
    _brfc1_gl_kernel[(8, triton.cdiv(M, 16))](u, lw.r_norm, lw.r_fc1_w, lw.r_fc1_b, h1, M, PDL=pdl, num_warps=4,
                                              launch_pdl=pdl)


@gluon.jit
def _fold_rest(r0, o_ptr, OS: ttgl.constexpr, res_ptr, hs, hb, rsc, rb, wn, xq_ptr, xs_ptr, finv_ptr, R: ttgl.constexpr,
               L3: ttgl.constexpr, go_ptr=None, QC=0, CG: ttgl.constexpr = False, CC: ttgl.constexpr = 16):
    """The fold's residual / MoE-input part for rows r0 .. r0 + R - 1 in a [R, 64, 32] layout (32-element MX blocks,
    8 contiguous elements per thread): residual with the fold kernel's per-column FMA contraction (columns 0..3 of
    every 8: fma(res + rb, rsc, (x + hb) hs), 4..7: fma(x + hb, hs, (res + rb) rsc)), the normalized row with the
    fold's inv, MXFP8 (amax per 32-block, power-of-two scale, e4m3) -> res, xq, xs. Elementwise and exact max only:
    bitwise equal to the fold kernel's outputs."""
    LR: ttgl.constexpr = ttgl.SliceLayout(1, ttgl.SliceLayout(2, L3))
    LB: ttgl.constexpr = ttgl.SliceLayout(0, ttgl.SliceLayout(2, L3))
    LE: ttgl.constexpr = ttgl.SliceLayout(0, ttgl.SliceLayout(1, L3))
    rr = r0 + ttgl.arange(0, R, layout=LR)
    bk = ttgl.arange(0, 64, layout=LB)
    el = ttgl.arange(0, 32, layout=LE)
    col = bk[None, :, None] * 32 + el[None, None, :]
    row = rr[:, None, None]
    x = ttgl.load(o_ptr + row * OS + col).to(ttgl.float32)
    res = ttgl.load(res_ptr + row * 2048 + col)
    inv = ttgl.load(finv_ptr + rr)
    if CG:      # trained canvas offsets (engine/drafter.py)
        go = ttgl.load(go_ptr + ((row - QC) % CC) * 2048 + col, mask=(row >= QC) & (col >= 0), other=0.0)
        x = (x + go).to(ttgl.bfloat16).to(ttgl.float32)
    a = x + hb[None, :, :]
    b = res + rb[None, :, :]
    res = ttgl.where((el % 8 < 4)[None, None, :], ttgl.fma(b, rsc[None, :, :], a * hs[None, :, :]),
                     ttgl.fma(a, hs[None, :, :], b * rsc[None, :, :]))
    xn = res.to(ttgl.bfloat16).to(ttgl.float32)
    # residual kept in L2 (stored evict_last) across the MoE for the post-MoE norm
    ttgl.store(res_ptr + row * 2048 + col, res, eviction_policy="evict_last")
    out = ((xn * inv[:, None, None]).to(ttgl.bfloat16).to(ttgl.float32) * wn[None, :, :]).to(ttgl.bfloat16)
    xb = out.to(ttgl.float32)
    amax = ttgl.maximum(ttgl.max(ttgl.abs(xb), 2), 1.1754943508222875e-38)
    sb = ttgl.minimum(ttgl.maximum(ttgl.ceil(ttgl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (xb / ttgl.exp2(sb - 127.0)[:, :, None]).to(ttgl.float8e4nv)
    ttgl.store(xq_ptr + row * 2048 + col, q)
    ttgl.store(xs_ptr + rr[:, None] * 64 + bk[None, :], sb.to(ttgl.uint8))


@gluon.jit
def _brmlp_rest_kernel(x_ptr, w2_ptr, b2_ptr, wo_ptr, bias_ptr, route_ptr, rw_ptr, M, NBLK, o_ptr, OS: ttgl.constexpr,
                       res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, wn_ptr, xq_ptr, xs_ptr, finv_ptr, PDL: ttgl.constexpr,
                       RPP: ttgl.constexpr, go_ptr=None, QC=0, CG: ttgl.constexpr = False, CC: ttgl.constexpr = 16):
    """_brmlp_gl_kernel in programs 0 .. NBLK - 1 and, in the programs after those, RPP rows each of the fold's
    residual / MoE-input part (_fold_rest): beside fc2 + out instead of beside fc1, so the fc1
    kernel keeps its 192 small CTAs and this kernel's CTAs (shared memory for W2) are resident early.
    W2 is staged by cp.async (all of it in flight at once) instead of 8 load -> store rounds;
    same shared-memory contents, same math."""
    NW: ttgl.constexpr = ttgl.num_warps()
    pid = ttgl.program_id(0)
    if pid < NBLK:
        MMA: ttgl.constexpr = ttgl.NVMMADistributedLayout(version=[2, 0], warps_per_cta=[1, NW], instr_shape=[16, 8])
        DA: ttgl.constexpr = ttgl.DotOperandLayout(0, MMA, 2)
        DB: ttgl.constexpr = ttgl.DotOperandLayout(1, MMA, 2)
        LT: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
        SH: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=8, per_phase=1, max_phase=8, order=[1, 0])
        nm = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, MMA))
        b2 = ttgl.load(b2_ptr + nm).to(ttgl.float32)
        cm32 = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, MMA))
        cmask = cm32 < 17
        bias = ttgl.load(bias_ptr + cm32, mask=cmask, other=0.0)
        w_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [256, 256], SH)
        _stage_w_acp(w_s, w2_ptr, LT, NW)
        async_copy.commit_group()
        wo_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [32, 256], SH)
        ro = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LT))
        co = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
        wo_s.store(ttgl.load(wo_ptr + ro[:, None] * 256 + co[None, :], mask=(ro < 17)[:, None], other=0.0))
        a_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [16, 256], SH)
        if PDL:
            _gdc_launch()
            _gdc_wait()
        async_copy.wait_group(0)
        rx = pid * 16 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, LT))
        kk = ttgl.arange(0, 256, layout=ttgl.SliceLayout(0, LT))
        x = ttgl.load(x_ptr + rx[:, None] * 256 + kk[None, :], mask=(rx < M)[:, None], other=0.0)
        rm = ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, MMA))[:, None]
        a_s.store(x)
        # A / B fragments K-chunk by K-chunk next to the mma chain (same chain: bitwise)
        ttgl.barrier()
        y2 = _mma_k(a_s, w_s, ttgl.where(rm >= 0, b2[None, :], 0.0), DA, DB, 16)
        h2 = _gelu(y2.to(ttgl.bfloat16).to(ttgl.float32)).to(ttgl.bfloat16)
        ttgl.barrier()
        a_s.store(h2)
        ttgl.barrier()
        ya = a_s.load(DA)
        wo = wo_s.permute((1, 0)).load(DB)
        lg = mma_v2(ya, wo, ttgl.full([16, 32], 0.0, ttgl.float32, MMA)).to(ttgl.bfloat16).to(ttgl.float32)
        c = cm32
        lg = ttgl.where(cmask[None, :], lg, -float("inf"))
        p = ttgl.exp(lg - ttgl.max(lg, 1)[:, None])
        p = p / ttgl.sum(p, 1)[:, None]
        biased = ttgl.where(cmask[None, :], p + bias[None, :], -float("inf"))
        best = ttgl.max(biased, 1)
        kq = ttgl.min(ttgl.where(biased == best[:, None], c[None, :], 64), 1)
        w = ttgl.sum(ttgl.where(c[None, :] == kq[:, None], p, 0.0), 1)
        r16 = pid * 16 + ttgl.arange(0, 16, layout=ttgl.SliceLayout(1, MMA))
        ttgl.store(route_ptr + r16, kq, mask=r16 < M)
        ttgl.store(rw_ptr + r16, w, mask=r16 < M)
    else:
        L3: ttgl.constexpr = ttgl.BlockedLayout([1, 1, 8], [1, 8, 4], [1, NW, 1], [2, 1, 0])
        LP: ttgl.constexpr = ttgl.SliceLayout(0, L3)
        pb = ttgl.arange(0, 64, layout=ttgl.SliceLayout(1, LP))
        pe = ttgl.arange(0, 32, layout=ttgl.SliceLayout(0, LP))
        pc = pb[:, None] * 32 + pe[None, :]
        hb = ttgl.load(hb_ptr + pc).to(ttgl.float32)
        hs = ttgl.load(hs_ptr + pc).to(ttgl.float32)
        rb = ttgl.load(rb_ptr + pc).to(ttgl.float32)
        rsc = ttgl.load(rs_ptr + pc).to(ttgl.float32)
        wn = ttgl.load(wn_ptr + pc).to(ttgl.float32)
        if PDL:
            _gdc_launch()
            _gdc_wait()
        _fold_rest((pid - NBLK) * RPP, o_ptr, OS, res_ptr, hs, hb, rsc, rb, wn, xq_ptr, xs_ptr, finv_ptr, RPP, L3,
                   go_ptr, QC, CG, CC)


def brmlp_rest(h1, lw, route, rw, M: int, pdl: bool, o_full, res, xq, xs, finv, rpp: int, rest: bool,
               go=None, qc: int = 0, nc: int = 16):
    """fc2 + out (programs < M / 16) and, with rest, the fold's residual / MoE-input rows (the programs after those, rpp
    rows each)"""
    hs, hb, rs_, rb = lw.pa_scale
    nb = triton.cdiv(M, 16)
    while M % rpp:      # whole programs only: a remainder would leave the last rows without residual and MoE input
        rpp //= 2
    _brmlp_rest_kernel[(nb + (M // rpp if rest else 0),)](h1, lw.r_fc2_w, lw.r_fc2_b, lw.r_out_w, lw.r_bias, route, rw,
                                                          M, nb, o_full, o_full.stride(0), res, hs, hb, rs_, rb,
                                                          lw.pa_norm, xq, xs, finv, PDL=pdl, RPP=rpp, num_warps=8,
                                                          launch_pdl=pdl,
                                                          **(dict(go_ptr=go, QC=qc, CG=True, CC=nc) if go is not None else {}))


def brmlp_gl(h1, lw, route, rw, M: int, pdl: bool, sm32: bool = False, blocks: int = 1, ids=None):
    """router fc2 + out from h1 -> route / rw (and ids) for rows 0..M-1; one program per `blocks` blocks of 16 rows. sm32: the softmax row sum in the
    order of the 32-row Triton _brout_kernel (the router's numerics above 768 rows)"""
    _brmlp_gl_kernel[(triton.cdiv(M, 16 * blocks),)](h1, lw.r_fc2_w, lw.r_fc2_b, lw.r_out_w, lw.r_bias, route, rw, M, PDL=pdl,
                                                     SM32=2 if sm32 else 0, num_warps=8, launch_pdl=pdl, BL=blocks,
                                                     **(dict(ids_ptr=ids, IDS=True) if ids is not None else {}))
