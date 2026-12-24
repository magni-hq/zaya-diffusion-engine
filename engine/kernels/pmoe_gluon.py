"""Prefill grouped MXFP8 MoE (many rows): warp-specialized persistent Gluon stages, same math as bmoe_gluon.py.

Why: the decode MoE (_bmoe_persist_kernel) at prefill sizes works on 128 weight rows x 32 token tiles and waits for
every MMA before refilling its 2-slot ring, so each item re-reads its 256 KiB weight tile from L2 for only 32 tokens and
the tensor core idles between K steps (~200 us/layer at 6k rows, ~16% of the FP8 roofline).

Here (one CTA per SM, 4 + 1 + 1 warps):
  loader (1 warp)   TMA of weight boxes (64 gate + 64 up rows | 128 down rows) and the 128-token tile into a 4-deep
                    ring of 128-wide K steps; the item's block scales (8 KiB weights + 8 KiB tokens, both already in
                    tcgen05.cp chunk order) into a double buffer
  mma (1 warp)      block scales -> tensor memory by tcgen05.cp (two scale sets: item parity), then 16 scaled MMAs
                    issued back to back into one of two TMEM accumulators; slots are released by MMA completion
  epilogue (4 warps, default partition)  stage 1: silu(gate) * up -> MXFP8 rows in tile order + scales in chunk order;
                    stage 2: fp32 rows scattered to the original token rows (o_part)
Bitwise equal to the decode kernels: every output element is the same chain of K=32 block-scaled MMA steps in K order
(the tile shape only changes which elements share an instruction), and the epilogue expressions are the same.

Token scales in "chunk order" (tcgen05.cp 32x128b.warpx4 source): per 128-row tile 8 KiB, offset
kc*512 + (m % 32)*16 + (m // 32)*4 + (j % 4) for tile row m and K block j = kc*4 + j%4.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, TensorMemoryScalesLayout,
                                                                 allocate_tensor_memory, fence_async_shared, mbarrier,
                                                                 tcgen05_commit, tcgen05_copy, tcgen05_mma_scaled, tma)

TILE = 128    # tokens per tile (host)
BT = ttgl.constexpr(128)      # tokens per tile
BK = ttgl.constexpr(128)      # K per ring slot


# ------------------------------------------------------------------------------------------ align + gather (Triton)
@triton.jit(do_not_specialize=['M'])
def _pf_blk_kernel(route_ptr, blk_ptr, M, R: tl.constexpr):
    """blk[g, e] = rows of block g (rows g*R .. g*R+R-1) routed to expert e (e < 16; other bins 0)"""
    g = tl.program_id(0)
    r = g * R + tl.arange(0, R)
    rt = tl.load(route_ptr + r, mask=r < M, other=31)
    rt = tl.where((rt >= 0) & (rt < 16), rt, 31)
    e32 = tl.arange(0, 32)
    tl.store(blk_ptr + g * 32 + e32, tl.where(e32 < 16, tl.histogram(rt, 32), 0))


@triton.jit(do_not_specialize=['M', 'NB'])
def _dm_blk_kernel(route_ptr, nact_ptr, out_ptr, blk_ptr, M, NB, R: tl.constexpr, CC: tl.constexpr):
    """_pf_blk_kernel for a decode pass (NB requests: 8 verify rows each, then CC canvas rows each): rows of padding
    requests take no expert; out: the routes with those rows at 31, for the align"""
    g = tl.program_id(0)
    r = g * R + tl.arange(0, R)
    rt = tl.load(route_ptr + r, mask=r < M, other=31)
    req = tl.where(r < NB * 8, r // 8, (r - NB * 8) // CC)
    rt = tl.where((rt >= 0) & (rt < 16) & (req < tl.load(nact_ptr)), rt, 31)
    tl.store(out_ptr + r, rt, mask=r < M)
    e32 = tl.arange(0, 32)
    tl.store(blk_ptr + g * 32 + e32, tl.where(e32 < 16, tl.histogram(rt, 32), 0))


@triton.jit(do_not_specialize=['M', 'MAXT', 'NBLK'])
def _pm_align_kernel(route_ptr, blk_ptr, M, MAXT, xq_ptr, xs_ptr, srow_ptr, tile_e_ptr, xqs_ptr, xsh_ptr, ntile_ptr,
                     NBLK, NBP: tl.constexpr, BT: tl.constexpr, R: tl.constexpr, RC: tl.constexpr,
                     SQ: tl.constexpr, MAXTP: tl.constexpr):
    """align + gather of the prefill (as bmoe_gluon.py's), the token scales written in tcgen05.cp chunk order per
    BT=128 tile"""
    g = tl.program_id(0)
    e32 = tl.arange(0, 32)
    b = tl.arange(0, NBP)
    bc = tl.load(blk_ptr + b[:, None] * 32 + e32[None, :], mask=(b < NBLK)[:, None], other=0)
    cnt = tl.sum(bc, 0)
    pre = tl.sum(tl.where((b < g)[:, None], bc, 0), 0)
    nt = (cnt + BT - 1) // BT
    ends = tl.cumsum(nt, 0)
    starts = ends - nt
    run = (starts * BT + pre).to(tl.int32)
    for c in tl.static_range(R // RC):
        r = g * R + c * RC + tl.arange(0, RC)
        rr = tl.load(route_ptr + r, mask=r < M, other=31)
        valid = (rr >= 0) & (rr < 16) & (r < M)
        oh = ((rr[:, None] == e32[None, :]) & valid[:, None]).to(tl.int32)
        rank = tl.sum(tl.cumsum(oh, 0) * oh, 1) - 1
        slot = tl.sum(oh * run[None, :], 1) + rank
        run += tl.sum(oh, 0)
        tl.store(srow_ptr + slot, r, mask=valid)
        src = r.to(tl.int64)
        dst = tl.where(valid, slot, 0).to(tl.int64)
        k = tl.arange(0, 2048)
        x = tl.load(xq_ptr + src[:, None] * 2048 + k[None, :], mask=valid[:, None], other=0.0)
        tl.store(xqs_ptr + dst[:, None] * 2048 + k[None, :], x, mask=valid[:, None])
        p32 = xs_ptr.to(tl.pointer_type(tl.int32))
        d32 = xsh_ptr.to(tl.pointer_type(tl.int32))
        kc = tl.arange(0, 16)
        xs = tl.load(p32 + src[:, None] * 16 + kc[None, :], mask=valid[:, None], other=0)
        tt = dst // BT
        mm = dst % BT
        doff = tt * 2048 + (mm % 32) * 4 + mm // 32
        tl.store(d32 + doff[:, None] + kc[None, :] * 128, xs, mask=valid[:, None])
    s = g * SQ + tl.arange(0, SQ)
    tile = s // BT
    te = tl.sum((ends[None, :] <= tile[:, None]).to(tl.int32), 1)
    sel = (e32[None, :] == te[:, None]).to(tl.int32)
    idx = s - tl.sum(sel * starts[None, :], 1) * BT
    pad = (te >= 16) | (idx >= tl.sum(sel * cnt[None, :], 1))
    tl.store(srow_ptr + s, tl.full([SQ], -1, tl.int32), mask=pad & (s < MAXT * BT))
    if g == 0:
        t = tl.arange(0, MAXTP)
        tt2 = tl.sum((ends[None, :] <= t[:, None]).to(tl.int32), 1)
        tl.store(tile_e_ptr + t, tl.where(tt2 < 16, tt2, -1), mask=t < MAXT)
        tl.store(ntile_ptr, tl.sum(nt, 0))


@gluon.jit
def _pm_item(idx, ntiles, tile_e_ptr):
    t = idx % ntiles
    c = idx // ntiles
    e = ttgl.load(tile_e_ptr + t)
    r0 = e * 4096 + c * 64
    r1 = r0 + 2048
    wb = e * 32 + c
    return t, c, r0, r1, wb


@gluon.jit
def _pm_load_item(idx, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_b, xsc_b, ready, free,
                  sready_b, sfree_b, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    t, c, r0, r1, wb = _pm_item(idx, ntiles, tile_e_ptr)
    mbarrier.wait(sfree_b, (u & 1) ^ 1)
    mbarrier.expect(sready_b, 2 * 8192)
    tma.async_load(wsc_desc, [wb * 32, 0], sready_b, wsc_b)
    tma.async_load(xsc_desc, [t * 32, 0], sready_b, xsc_b)
    kb = (2 * u + (idx // ttgl.num_programs(0)) % 2) * NK     # this CTA's ring step count before the item
    for k in ttgl.static_range(NK):
        s = (kb + k) % NBUF
        mbarrier.wait(free.index(s), (((kb + k) // NBUF) & 1) ^ 1)
        mbarrier.expect(ready.index(s), 128 * BK + BT * BK)
        tma.async_load(w_desc, [r0, k * BK], ready.index(s), w_s.index(s).slice(0, 64, dim=0))
        tma.async_load(w_desc, [r1, k * BK], ready.index(s), w_s.index(s).slice(64, 64, dim=0))
        tma.async_load(x_desc, [t * BT, k * BK], ready.index(s), x_s.index(s))


@gluon.jit
def _pm_loader(x_desc, xsc_desc, w_desc, wsc_desc, tile_e_ptr, ntile_ptr, w_s, x_s, wsc_s, xsc_s, ready, free, sready,
               sfree, NC: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm_load_item(p, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_s.index(0),
                      xsc_s.index(0), ready, free, sready.index(0), sfree.index(0), NK, NBUF)
        if p + G < nitems:
            _pm_load_item(p + G, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_s.index(1),
                          xsc_s.index(1), ready, free, sready.index(1), sfree.index(1), NK, NBUF)
        u += 1


@gluon.jit
def _pm_mma_item(u, q, w_s, x_s, wsc_b, xsc_b, acc_b, sa, sb, ready, free, sready_b, sfree_b, accr_b, accf_b,
                 NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    C: ttgl.constexpr = BK // 32
    # offset kc*512 + l*16 + q*4 + c4 for row q*32 + l, column kc*4 + c4 (MX scale chunks)
    CHL: ttgl.constexpr = ttgl.SharedLinearLayout(
        offset_bases=[[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8],
                      [0, 16], [0, 32]])
    mbarrier.wait(accf_b, (u & 1) ^ 1)
    mbarrier.wait(sready_b, u & 1)
    wv = wsc_b._reinterpret(ttgl.uint8, [128, 64], CHL)
    xv = xsc_b._reinterpret(ttgl.uint8, [128, 64], CHL)
    # (4: no loads, no scale copies)
    for k in ttgl.static_range(NK):
        tcgen05_copy(wv.slice(k * C, C, dim=1), sa[k])
        tcgen05_copy(xv.slice(k * C, C, dim=1), sb[k])
    tcgen05_commit(sfree_b)
    kb = q * NK
    for k in ttgl.static_range(NK):
        s = (kb + k) % NBUF
        mbarrier.wait(ready.index(s), ((kb + k) // NBUF) & 1)
        if k == NK - 1:
            tcgen05_mma_scaled(w_s.index(s), x_s.index(s).permute((1, 0)), acc_b, sa[k], sb[k], "e4m3", "e4m3",
                               use_acc=True, mbarriers=[free.index(s), accr_b])
        else:
            tcgen05_mma_scaled(w_s.index(s), x_s.index(s).permute((1, 0)), acc_b, sa[k], sb[k], "e4m3", "e4m3",
                               use_acc=k > 0, mbarriers=[free.index(s)])


@gluon.jit
def _pm_mma(ntile_ptr, w_s, x_s, wsc_s, xsc_s, acc_t, sa0, sb0, sa1, sb1, ready, free, sready, sfree, accr, accf,
            NC: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm_mma_item(u, 2 * u, w_s, x_s, wsc_s.index(0), xsc_s.index(0), acc_t.index(0), sa0, sb0, ready, free,
                     sready.index(0), sfree.index(0), accr.index(0), accf.index(0), NK, NBUF)
        if p + G < nitems:
            _pm_mma_item(u, 2 * u + 1, w_s, x_s, wsc_s.index(1), xsc_s.index(1), acc_t.index(1), sa1, sb1, ready, free,
                         sready.index(1), sfree.index(1), accr.index(1), accf.index(1), NK, NBUF)
        u += 1


@gluon.jit
def _pm_epi_item(idx, u, ntiles, tile_e_ptr, out_ptr, os_ptr, acc_b, accr_b, accf_b, ep_s):
    NW: ttgl.constexpr = ttgl.num_warps()
    t, c, r0, r1, wb = _pm_item(idx, ntiles, tile_e_ptr)
    mbarrier.wait(accr_b, u & 1)
    EC: ttgl.constexpr = 8 * NW                 # tokens per epilogue chunk (LE covers [32, EC])
    LE: ttgl.constexpr = ttgl.BlockedLayout([8, 1], [4, 8], [1, NW], [0, 1])
    jj = ttgl.arange(0, 32, layout=ttgl.SliceLayout(1, LE))
    mm = ttgl.arange(0, EC, layout=ttgl.SliceLayout(0, LE))
    sub_l: ttgl.constexpr = acc_b.slice(0, EC).get_reg_layout()
    for ch in ttgl.static_range(BT // EC):
        ep_s.store(acc_b.slice(ch * EC, EC).load(sub_l))
        ttgl.barrier()
        if ch == BT // EC - 1:
            mbarrier.arrive(accf_b, count=1)     # every chunk of this accumulator is in registers / smem
        ml = ch * EC + mm
        srt = (t * BT + ml).to(ttgl.int64)
        for grp in ttgl.static_range(2):
            gt = ep_s.slice(grp * 32, 32, dim=0).load(LE)
            up = ep_s.slice(64 + grp * 32, 32, dim=0).load(LE)
            act = gt / (1.0 + ttgl.exp(-gt)) * up                                    # [32 cols j, EC rows m]
            amax = ttgl.maximum(ttgl.max(ttgl.abs(act), 0), 1.1754943508222875e-38)
            sb = ttgl.minimum(ttgl.maximum(ttgl.ceil(ttgl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
            q = (act / ttgl.exp2(sb - 127.0)[None, :]).to(ttgl.float8e4nv)
            col = c * 64 + grp * 32
            ttgl.store(out_ptr + srt[None, :] * 2048 + col + jj[:, None], q)
            j = col // 32
            off = t.to(ttgl.int64) * 8192 + (j // 4) * 512 + (ml % 32) * 16 + (ml // 32) * 4 + j % 4
            ttgl.store(os_ptr + off, sb.to(ttgl.uint8))
        ttgl.barrier()


@gluon.jit
def _pm_epi(tile_e_ptr, ntile_ptr, out_ptr, os_ptr, acc_t, accr, accf, ep_s, NC: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm_epi_item(p, u, ntiles, tile_e_ptr, out_ptr, os_ptr, acc_t.index(0), accr.index(0), accf.index(0), ep_s)
        if p + G < nitems:
            _pm_epi_item(p + G, u, ntiles, tile_e_ptr, out_ptr, os_ptr, acc_t.index(1), accr.index(1), accf.index(1),
                         ep_s)
        u += 1


@gluon.jit
def _sc16():
    SL: ttgl.constexpr = TensorMemoryScalesLayout()
    C: ttgl.constexpr = BK // 32
    return (allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL),
            allocate_tensor_memory(ttgl.uint8, [128, C], SL), allocate_tensor_memory(ttgl.uint8, [128, C], SL))


@gluon.jit
def _pmoe_kernel(x_desc, xsc_desc, w_desc, wsc_desc, tile_e_ptr, ntile_ptr, out_ptr, os_ptr, NC: ttgl.constexpr,
                 NBUF: ttgl.constexpr = 4, WR0: ttgl.constexpr = 48, WR1: ttgl.constexpr = 48):
    """stage 1 (both gate and up), one CTA per SM"""
    EPL: ttgl.constexpr = ttgl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0, 1])
    NK: ttgl.constexpr = 2048 // BK
    w_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, 128, BK], w_desc.layout)
    x_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, BT, BK], x_desc.layout)
    wsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [2, 32, 256], wsc_desc.layout)
    xsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [2, 32, 256], xsc_desc.layout)
    ep_s = ttgl.allocate_shared_memory(ttgl.float32, [128, 64], EPL)
    ready = mbarrier.allocate_mbarrier(batch=NBUF)
    free = mbarrier.allocate_mbarrier(batch=NBUF)
    sready = mbarrier.allocate_mbarrier(batch=2)
    sfree = mbarrier.allocate_mbarrier(batch=2)
    accr = mbarrier.allocate_mbarrier(batch=2)
    accf = mbarrier.allocate_mbarrier(batch=2)
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=1)
    for i in ttgl.static_range(2):
        mbarrier.init(sready.index(i), count=1)
        mbarrier.init(sfree.index(i), count=1)
        mbarrier.init(accr.index(i), count=1)
        mbarrier.init(accf.index(i), count=1)
    fence_async_shared()
    acc_t = allocate_tensor_memory(ttgl.float32, [2, 128, BT], TensorMemoryLayout([128, BT], col_stride=1))
    sa0 = _sc16()
    sb0 = _sc16()
    sa1 = _sc16()
    sb1 = _sc16()
    ttgl.warp_specialize([(_pm_epi, (tile_e_ptr, ntile_ptr, out_ptr, os_ptr, acc_t, accr, accf, ep_s, NC)),
                          (_pm_loader, (x_desc, xsc_desc, w_desc, wsc_desc, tile_e_ptr, ntile_ptr, w_s, x_s, wsc_s,
                                        xsc_s, ready, free, sready, sfree, NC, NK, NBUF)),
                          (_pm_mma, (ntile_ptr, w_s, x_s, wsc_s, xsc_s, acc_t, sa0, sb0, sa1, sb1, ready, free, sready,
                                     sfree, accr, accf, NC, NK, NBUF))], [1, 1], [WR0, WR1])


# ------------------------------------------------------------------------- 2-CTA stage 2
# A CTA pair (cluster of 2) shares one 256 x 128 x 128 tcgen05 MMA per K step (cta_group::2): each CTA holds its own
# 128 weight rows (A) and HALF of the 128-token tile (B: 64 tokens), the hardware reads the other half from the peer's
# shared memory. Per CTA and K step the ring moves 16 + 8 KiB instead of 16 + 16 KiB, and the MMAs read 24 instead of
# 32 KiB of shared memory for the same 128 x 128 x 128 accumulator work (the 1-CTA kernel is bound by shared memory).
# Per CTA the item is the 1-CTA kernel's item: stage 1 CTA r of pair item (t, p) computes chunk 2p + r (64 gate + 64 up
# rows), stage 2 rows (2p + r) * 128; each accumulator element is the same chain of K = 32 block-scaled MMAs in K
# order (verified bitwise against it). Scales: A rows per CTA, B (token) scales of all
# 128 tokens in BOTH CTAs (tcgen05.cp cta_group::2 from each CTA's shared memory; split B scales give wrong results).
_C2_CHL = [[0, 1], [0, 2], [32, 0], [64, 0], [1, 0], [2, 0], [4, 0], [8, 0], [16, 0], [0, 4], [0, 8], [0, 16], [0, 32]]
_C2_ACC = ttgl.constexpr(TensorMemoryLayout([128, 128], col_stride=1, cga_layout=[[1, 0]], two_ctas=True))
_C2_SA = ttgl.constexpr(TensorMemoryScalesLayout(cga_layout=[[1, 0]]))
_C2_SB = ttgl.constexpr(TensorMemoryScalesLayout(cga_layout=[[0, 0]]))
_C2_CHLA = ttgl.constexpr(ttgl.SharedLinearLayout(offset_bases=_C2_CHL, block_bases=[[128, 0]]))
_C2_CHLB = ttgl.constexpr(ttgl.SharedLinearLayout(offset_bases=_C2_CHL, block_bases=[[0, 0]]))


@gluon.jit
def _pm2_item(idx, ntiles, tile_e_ptr):
    t = idx % ntiles
    p = idx // ntiles
    e = ttgl.load(tile_e_ptr + t)
    r0 = e * 2048 + p * 256       # 128 down rows per CTA
    wb0 = e * 16 + 2 * p
    return t, p, r0, wb0


@gluon.jit
def _pm2_load_item(idx, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_b, xsc_b, ready, free,
                   sready_b, sfree_b, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    t, p, r0, wb0 = _pm2_item(idx, ntiles, tile_e_ptr)
    mbarrier.wait(sfree_b, (u & 1) ^ 1)
    mbarrier.expect(sready_b, wsc_desc.nbytes_per_cta + xsc_desc.nbytes_per_cta)
    tma.async_load(wsc_desc, [wb0 * 32, 0], sready_b, wsc_b)
    tma.async_load(xsc_desc, [t * 32, 0], sready_b, xsc_b, multicast=True)     # (same 8 KiB in both CTAs)
    kb = (2 * u + (idx // ttgl.num_programs(0)) % 2) * NK
    for k in ttgl.static_range(NK):
        s = (kb + k) % NBUF
        mbarrier.wait(free.index(s), (((kb + k) // NBUF) & 1) ^ 1)
        mbarrier.expect(ready.index(s), w_desc.nbytes_per_cta + x_desc.nbytes_per_cta)
        tma.async_load(w_desc, [r0, k * BK], ready.index(s), w_s.index(s))
        tma.async_load(x_desc, [t * BT, k * BK], ready.index(s), x_s.index(s))


@gluon.jit
def _pm2_loader(x_desc, xsc_desc, w_desc, wsc_desc, tile_e_ptr, ntile_ptr, w_s, x_s, wsc_s, xsc_s, ready, free, sready,
                sfree, NC: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm2_load_item(p, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_s.index(0),
                       xsc_s.index(0), ready, free, sready.index(0), sfree.index(0), NK, NBUF)
        if p + G < nitems:
            _pm2_load_item(p + G, u, ntiles, tile_e_ptr, x_desc, xsc_desc, w_desc, wsc_desc, w_s, x_s, wsc_s.index(1),
                           xsc_s.index(1), ready, free, sready.index(1), sfree.index(1), NK, NBUF)
        u += 1


@gluon.jit
def _pm2_mma_item(u, q, w_s, x_s, wsc_b, xsc_b, acc_b, sa, sb, ready, free, sready_b, sfree_b, accr_b, accf_b,
                  NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    C: ttgl.constexpr = BK // 32
    mbarrier.wait(accf_b, (u & 1) ^ 1)
    mbarrier.wait(sready_b, u & 1)
    wv = wsc_b._reinterpret(ttgl.uint8, [256, 64], _C2_CHLA)
    xv = xsc_b._reinterpret(ttgl.uint8, [128, 64], _C2_CHLB)
    for k in ttgl.static_range(NK):
        tcgen05_copy(wv.slice(k * C, C, dim=1), sa[k])
        tcgen05_copy(xv.slice(k * C, C, dim=1), sb[k])
    tcgen05_commit(sfree_b)
    kb = q * NK
    for k in ttgl.static_range(NK):
        s = (kb + k) % NBUF
        mbarrier.wait(ready.index(s), ((kb + k) // NBUF) & 1)
        if k == NK - 1:
            tcgen05_mma_scaled(w_s.index(s), x_s.index(s).permute((1, 0)), acc_b, sa[k], sb[k], "e4m3", "e4m3",
                               use_acc=True, mbarriers=[free.index(s), accr_b])
        else:
            tcgen05_mma_scaled(w_s.index(s), x_s.index(s).permute((1, 0)), acc_b, sa[k], sb[k], "e4m3", "e4m3",
                               use_acc=k > 0, mbarriers=[free.index(s)])


@gluon.jit
def _pm2_mma(ntile_ptr, w_s, x_s, wsc_s, xsc_s, acc_t, sa0, sb0, sa1, sb1, ready, free, sready, sfree, accr, accf,
             NC: ttgl.constexpr, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm2_mma_item(u, 2 * u, w_s, x_s, wsc_s.index(0), xsc_s.index(0), acc_t.index(0), sa0, sb0, ready, free,
                      sready.index(0), sfree.index(0), accr.index(0), accf.index(0), NK, NBUF)
        if p + G < nitems:
            _pm2_mma_item(u, 2 * u + 1, w_s, x_s, wsc_s.index(1), xsc_s.index(1), acc_t.index(1), sa1, sb1, ready,
                          free, sready.index(1), sfree.index(1), accr.index(1), accf.index(1), NK, NBUF)
        u += 1


@gluon.jit
def _pm2_epi_item(idx, u, ntiles, tile_e_ptr, srow_ptr, out_ptr, acc_b, accr_b, accf_b):
    t, p, r0, wb0 = _pm2_item(idx, ntiles, tile_e_ptr)
    mbarrier.wait(accr_b, u & 1)
    acc_l: ttgl.constexpr = acc_b.get_reg_layout()
    acc = acc_b.load(acc_l)
    ttgl.barrier()
    mbarrier.arrive(accf_b, count=1)
    rn = ttgl.arange(0, 256, layout=ttgl.SliceLayout(1, acc_l))       # cluster row = CTA * 128 + local row
    cm = ttgl.arange(0, BT, layout=ttgl.SliceLayout(0, acc_l))
    rows = ttgl.load(srow_ptr + t * BT + cm)
    dst = ttgl.maximum(rows, 0).to(ttgl.int64)
    smask = (rows >= 0)[None, :]
    ttgl.store(out_ptr + dst[None, :] * 2048 + p * 256 + rn[:, None], acc, mask=smask)
    ttgl.barrier()


@gluon.jit
def _pm2_epi(tile_e_ptr, ntile_ptr, srow_ptr, out_ptr, acc_t, accr, accf, NC: ttgl.constexpr):
    pid = ttgl.program_id(0)
    G = ttgl.num_programs(0)
    ntiles = ttgl.load(ntile_ptr)
    nitems = ntiles * NC
    u = 0
    for p in range(pid, nitems, 2 * G):
        _pm2_epi_item(p, u, ntiles, tile_e_ptr, srow_ptr, out_ptr, acc_t.index(0), accr.index(0), accf.index(0))
        if p + G < nitems:
            _pm2_epi_item(p + G, u, ntiles, tile_e_ptr, srow_ptr, out_ptr, acc_t.index(1), accr.index(1), accf.index(1))
        u += 1


@gluon.jit
def _sc16_2(M: ttgl.constexpr, SL: ttgl.constexpr):
    C: ttgl.constexpr = BK // 32
    return (allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL),
            allocate_tensor_memory(ttgl.uint8, [M, C], SL), allocate_tensor_memory(ttgl.uint8, [M, C], SL))


@gluon.jit
def _pm2_kernel(x_desc, xsc_desc, w_desc, wsc_desc, srow_ptr, tile_e_ptr, ntile_ptr, out_ptr, NC: ttgl.constexpr,
                NBUF: ttgl.constexpr = 4, WR0: ttgl.constexpr = 48, WR1: ttgl.constexpr = 48):
    """stage 2 on CTA pairs"""
    NK: ttgl.constexpr = 2048 // BK
    w_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, 256, BK], w_desc.layout)
    x_s = ttgl.allocate_shared_memory(ttgl.float8e4nv, [NBUF, BT, BK], x_desc.layout)
    wsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [2, 64, 256], wsc_desc.layout)
    xsc_s = ttgl.allocate_shared_memory(ttgl.uint8, [2, 32, 256], xsc_desc.layout)
    ready = mbarrier.allocate_mbarrier(batch=NBUF, two_ctas=True)
    free = mbarrier.allocate_mbarrier(batch=NBUF)
    sready = mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
    sfree = mbarrier.allocate_mbarrier(batch=2)
    accr = mbarrier.allocate_mbarrier(batch=2)
    accf = mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=1)
    for i in ttgl.static_range(2):
        mbarrier.init(sready.index(i), count=1)
        mbarrier.init(sfree.index(i), count=1)
        mbarrier.init(accr.index(i), count=1)
        mbarrier.init(accf.index(i), count=1)
    fence_async_shared()
    acc_t = allocate_tensor_memory(ttgl.float32, [2, 256, BT], _C2_ACC)
    sa0 = _sc16_2(256, _C2_SA)
    sb0 = _sc16_2(128, _C2_SB)
    sa1 = _sc16_2(256, _C2_SA)
    sb1 = _sc16_2(128, _C2_SB)
    ttgl.warp_specialize([(_pm2_epi, (tile_e_ptr, ntile_ptr, srow_ptr, out_ptr, acc_t, accr, accf, NC)),
                          (_pm2_loader, (x_desc, xsc_desc, w_desc, wsc_desc, tile_e_ptr, ntile_ptr, w_s, x_s, wsc_s,
                                         xsc_s, ready, free, sready, sfree, NC, NK, NBUF)),
                          (_pm2_mma, (ntile_ptr, w_s, x_s, wsc_s, xsc_s, acc_t, sa0, sb0, sa1, sb1, ready, free, sready,
                                      sfree, accr, accf, NC, NK, NBUF))], [1, 1], [WR0, WR1])


def _c2desc(t, block, cga, plain=False):
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    if plain:
        lay = ttgl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=8, rank=2, cga_layout=cga)
    else:
        lay = ttgl.NVMMASharedLayout.get_default_for(list(block), ttgl.float8e4nv, cga_layout=cga)
    return TensorDescriptor.from_tensor(t, list(block), lay)


# ------------------------------------------------------------------------------------------------------ host side
class PrefillMoE:
    """Same call and output (o_part, shared with `base`) as bmoe_gluon.GluonGroupedMoE, for many rows. Stage 1 runs one
    CTA per SM on 128-row tiles (_pmoe_kernel), stage 2 on CTA pairs with 256-row tiles (_pm2_kernel; stage 1 on pairs
    gains nothing: its K-step handshake and epilogue bind, not shared-memory bytes)."""
    nbuf1, nbuf2 = 5, 6         # ring depth of the stages: 5 x 32 KiB, 6 x 24 KiB (no stage-1 epilogue buffer)
    # registers of the loader / MMA worker partitions. At 48, 48 the MMA warp spilled its 64 tensor-memory scale
    # addresses to local memory and reloaded them around every tcgen05.cp / MMA issue: stages -23 / -27% at 8k rows
    wregs = (48, 128)

    def __init__(self, base, mmax: int, device="cuda", r: int = 64):
        self.r = r              # rows per align program
        self.base = base
        self.ntmax = triton.cdiv(mmax, TILE) + 16
        cap = self.ntmax * TILE
        self.srow = torch.full((cap,), -1, dtype=torch.int32, device=device)
        self.tile_e = torch.full((self.ntmax + 1,), -1, dtype=torch.int32, device=device)
        self.ntile = torch.zeros(1, dtype=torch.int32, device=device)
        self.xqs = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.xsh = torch.full((self.ntmax * 32, 256), 127, dtype=torch.uint8, device=device)
        self.aq = torch.zeros(cap, 2048, dtype=torch.float8_e4m3fn, device=device)
        self.ash = torch.full((self.ntmax * 32, 256), 127, dtype=torch.uint8, device=device)
        self.nbp = triton.next_power_of_2(triton.cdiv(mmax, r))
        self.blk = torch.zeros(32 * self.nbp, dtype=torch.int32, device=device)
        self.route = torch.zeros(mmax, dtype=torch.int32, device=device) if base.nact is not None else None
        self.G = torch.cuda.get_device_properties(device).multi_processor_count
        self._desc: dict = {}

    @property
    def o_part(self):
        return self.base.o_part

    def _d(self, t, block, plain=False, cga=None):
        """TMA descriptor, cached; cga: layout over a CTA pair (_pm2_kernel)"""
        from .bmoe_gluon import _gdesc
        key = (t.data_ptr(), tuple(t.shape), tuple(block), plain, str(cga))
        d = self._desc.get(key)
        if d is None:
            d = self._desc[key] = _gdesc(t, block, plain) if cga is None else _c2desc(t, block, cga, plain)
        return d

    def __call__(self, xq, xs, route, gu_q, gu_s, dn_q, dn_s, M: int):
        b = self.base
        maxt = triton.cdiv(M, TILE) + 16
        nblk = triton.cdiv(M, self.r)
        if b.nact is None:
            _pf_blk_kernel[(nblk,)](route, self.blk, M, R=self.r, num_warps=4)
        else:
            _dm_blk_kernel[(nblk,)](route, b.nact, self.route, self.blk, M, M // (8 + b.nc), R=self.r, CC=b.nc,
                                    num_warps=4)
            route = self.route
        _pm_align_kernel[(max(nblk, triton.cdiv(maxt * TILE, 256)),)](
            route, self.blk, M, maxt, xq, xs, self.srow, self.tile_e, self.xqs, self.xsh, self.ntile, nblk,
            NBP=self.nbp, BT=TILE, R=self.r, RC=16, SQ=256, MAXTP=triton.next_power_of_2(self.ntmax), num_warps=8)
        _pmoe_kernel[(self.G,)](self._d(self.xqs, [TILE, TILE]), self._d(self.xsh, [32, 256], True),
                                self._d(gu_q.view(-1, 2048), [64, TILE]), b._d(b._shuffled(gu_s, 1), [32, 256], True),
                                self.tile_e, self.ntile, self.aq, self.ash, NC=32, NBUF=self.nbuf1, num_warps=8,
                                WR0=self.wregs[0], WR1=self.wregs[1])
        sp, bc = [[1, 0]], [[0, 0]]       # the pair splits the rows / each CTA holds all of them
        _pm2_kernel[(self.G // 2,)](self._d(self.aq, [TILE, TILE], cga=sp), self._d(self.ash, [32, 256], True, bc),
                                    self._d(dn_q.view(-1, 2048), [256, TILE], cga=sp),
                                    self._d(b._shuffled(dn_s, 2), [64, 256], True, sp), self.srow, self.tile_e,
                                    self.ntile, b.o_part, NC=8, NBUF=self.nbuf2, num_warps=8, num_ctas=2,
                                    WR0=self.wregs[0], WR1=self.wregs[1])
        return b.o_part
