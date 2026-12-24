# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CCA of the batched pass on a persistent tcgen05 kernel, all 10 heads (kernels/batched.py::_bcca3_kernel's math).

Derived from vLLM's ZAYA code (Apache-2.0): ZayaCcaSfTcgen05Kernel of vllm/models/zaya/nvidia/cutedsl_cca.py. Its
primitives are imported from the installed vllm package; this file holds a changed copy of the kernel body. Kept: one
program per SM, the head's grouped weights copied to shared memory before the PDL wait, output channels on the MMA's M
side with 32 rows on N, 16-byte loads (8 channels per thread), each depthwise row computed once for both taps, warps
0-7 load and issue while warps 8-15 do norm and RoPE of the tile before.
Changed:
  * the engine's pass layout: 8-row chunks of the verify rows, then of the canvas rows (8, 10, 12 or 16 per request),
    rows of positions >= nact are not written
  * K / V go to the engine's cache slots (verify rows) and to kc / vc (canvas rows); q to [M, 8, 128]
  * both state rings have 16 positions and share one slot index
  * positions and slots are copied to shared memory before the PDL wait and the first tile's cos / sin rows with them
  * a trained drafter's offsets of the canvas rows (gy before the norm, gv on V), staged in shared memory
Not bitwise _bcca3_kernel (summation order; cos / sin from a table). Positions must be >= 2 (any chat prompt is).
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Boolean, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream
from vllm.cute_utils import _tcgen05
from vllm.models.zaya.nvidia import cutedsl_cca as Z

NQ, NKV, D, QK, HALF_V, DOFF = 8, 2, 128, 1280, 128, 1408
THREADS = 512
X_CHUNK = 2560              # [2 history + 8 rows, 128] bf16
OFF_D = 65536               # 2 x [d_prev | d_cur], 32 rows, bf16
OFF_RES = OFF_D + 32768     # 2 x [32, 128] fp32
OFF_X = OFF_RES + 32768     # 4 chunks
OFF_CS = OFF_X + 4 * X_CHUNK      # 2 x [32, 64] fp32
OFF_OUT = OFF_CS + 16384    # [32, 128] bf16
OFF_NORM = OFF_OUT + 8192
OFF_PS = OFF_NORM + 512     # pos [256], slot [256]
OFF_ST = OFF_PS + 2048      # static rows of the head: tap 0, tap 1, depthwise bias, grouped bias, bias + gy per canvas row
MAX_NB = 256


def _chunk(c, nb, ch: int, cc: int, vr: int = 8):
    """8-row chunk c of the pass -> (canvas mask 0 / -1, request, chunk of the request's canvas, first pass row).
    vr verify rows per request: their chunks keep 8 rows, of which the last 8 - vr are computed and not written"""
    d = c - nb
    v = d >> Int32(31)
    n = v ^ Int32(-1)
    dn = d & n
    rq = dn // Int32(ch) if ch > 1 else dn
    hf = dn - rq * Int32(ch) if ch > 1 else Int32(0)
    req = (c & v) | (rq & n)
    row = ((c * Int32(vr)) & v) | ((nb * Int32(vr) + rq * Int32(cc) + hf * Int32(8)) & n)
    return n, req, hf, row


@Z._asm()
def _cp_wait(left: int):
    return f"cp.async.wait_group {left};", "~{memory}", ()


@Z._asm(Int64)
def _now():
    return "mov.u64 $0, %globaltimer;", "=l", ()


def _depthwise(xc, i, col, wp, wc, bd):
    """depthwise conv of 8 channels at rows i, i + 1 of a chunk's shared-memory rows, bf16 pairs"""
    a = Z.ld_shared_u32x4_nc(xc + (i * Int32(16) + col) * Int32(16))
    b = Z.ld_shared_u32x4_nc(xc + ((i + Int32(1)) * Int32(16) + col) * Int32(16))
    r = []
    for j in range(4):
        a0, a1 = Z.unpack_bf16x2(a[j])
        b0, b1 = Z.unpack_bf16x2(b[j])
        r.append(Z.pack_bf16x2(Z.fma_f32(wc[2 * j], b0, Z.fma_f32(wp[2 * j], a0, bd[2 * j])),
                               Z.fma_f32(wc[2 * j + 1], b1, Z.fma_f32(wp[2 * j + 1], a1, bd[2 * j + 1]))))
    return r


def _row_sums(sq, lane):
    """sums over the warp's lanes of 16 values per lane, by recursive halving (16 shuffles, not 80; the same summation
    tree as five butterflies): lane i returns the sum of value i // 2"""
    cur = [sq[k] for k in range(16)]
    for sh in (16, 8, 4, 2):
        n = sh // 2
        up = (lane & Int32(sh)) != Int32(0)
        nxt = []
        for k in range(n):
            keep = Float32(cutlass.select_(up, cur[k + n], cur[k]))
            send = Float32(cutlass.select_(up, cur[k], cur[k + n]))
            nxt.append(keep + cute.arch.shuffle_sync_bfly(send, sh))
        cur = nxt
    return cur[0] + cute.arch.shuffle_sync_bfly(cur[0], 1)


class PassCcaKernel:
    def __init__(self, *, cc: int, off: int, trained: bool, pdl: bool, dbg: bool = False, vr: int = 8):
        assert cc in (0, 6, 8, 10, 12, 14, 16)      # 0: verify rows only (layers before a late drafter's canvas rows)
        assert 2 <= vr <= 8
        self.vr = vr
        self.cc, self.off, self.trained, self.pdl, self.dbg = cc, off, trained, pdl, dbg
        self.ch = (cc + 7) // 8                 # chunks per request's canvas
        self.full = cc % 8 == 0 and vr == 8
        self.st_rows = 4 + (cc if trained else 0)
        self.off_gv = OFF_ST + self.st_rows * 512                   # [CC, 2, 128] fp32
        self.buf_bytes = self.off_gv + (cc * 1024 if trained else 0)
        self.smem_bytes = self.buf_bytes + 512

    @cute.jit
    def _ts(self, dbg_ptr: Int64, slot: Int32) -> None:
        """measurement build: globaltimer of phase `slot` -> dbg[program, thread 0 / 256, slot]"""
        if cutlass.const_expr(self.dbg):
            t, _, _ = cute.arch.thread_idx()
            if (t & Int32(255)) == Int32(0):
                b, _, _ = cute.arch.block_idx()
                v = _now()
                Z.st_global_u32x2(dbg_ptr + (Int64(b) * Int64(64) + Int64((t >> Int32(8)) * Int32(32) + slot)) * Int64(8),
                                  Uint32(v & Int64(0xFFFFFFFF)), Uint32(v >> Int64(32)))

    @cute.jit
    def _prefetch_cs(self, dst: Int32, cs_ptr: Int64, pos_ptr: Int64, tile: Int32, nb: Int32, total_chunks: Int32,
                     t: Int32, k: Int32) -> None:
        """cos / sin row of tile row t (16-byte piece k of 8 each) -> shared memory"""
        c = tile * Int32(4) + (t >> Int32(3))
        if c < total_chunks:
            n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
            p = Z.ld_global_i32(pos_ptr + Int64(req) * Int64(4))
            p = p + (t & Int32(7)) + ((Int32(1 + self.off) + hf * Int32(8)) & n)
            g = cs_ptr + (Int64(p) * Int64(64) + Int64(k * Int32(4))) * Int64(4)
            Z.cp_async_16(dst + (t * Int32(16) + k) * Int32(16), g)
            Z.cp_async_16(dst + (t * Int32(16) + Int32(8) + k) * Int32(16), g + Int64(128))
        Z.cp_async_commit()

    @cute.jit
    def _store_row(self, c: Int32, nb: Int32, total_chunks: Int32, nact: Int32, row8: Int32, head: Int32, col: Int32,
                   w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, ps: Int32, q_ptr: Int64, kcache_ptr: Int64,
                   kc_ptr: Int64, S: Int32) -> None:
        if c < total_chunks:
            n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
            live = req < nact
            if cutlass.const_expr(not self.full):
                live = live and hf * Int32(8) + row8 < ((Int32(self.cc) & n) | (Int32(self.vr) & (n ^ Int32(-1))))
            if live:
                if head < Int32(NQ):
                    Z.st_global_u32x4(
                        q_ptr + (Int64(row + row8) * Int64(1024) + Int64(head * Int32(D) + col * Int32(8))) * Int64(2),
                        w0, w1, w2, w3)
                else:
                    e = Int64((head - Int32(NQ)) * Int32(D) + col * Int32(8))
                    if n == Int32(0):
                        p = Z.ld_shared_i32(ps + req * Int32(4))
                        s = Z.ld_shared_i32(ps + Int32(1024) + req * Int32(4))
                        Z.st_global_u32x4(
                            kcache_ptr + ((Int64(s) * Int64(S) + Int64(p + row8)) * Int64(256) + e) * Int64(2),
                            w0, w1, w2, w3)
                    else:
                        r = req * Int32(self.cc) + hf * Int32(8) + row8
                        Z.st_global_u32x4(kc_ptr + (Int64(r) * Int64(256) + e) * Int64(2), w0, w1, w2, w3)

    @cute.jit
    def _load(self, tile: Int32, wg: Int32, row8: Int32, col: Int32, head: Int32, nb: Int32, total_chunks: Int32,
              nact: Int32, ps: Int32, pos_ptr: Int64, slot_ptr: Int64, first: Boolean, p_ptr: Int64, xring_ptr: Int64,
              PS: Int32, xw: cute.Tensor, hw: cute.Tensor, kw: cute.Tensor) -> None:
        """this thread's 8 channels of one row of both chunks of a tile: x, history (row8 < 2), the residual's columns.
        first: positions and slots from global memory (their shared-memory copy has not arrived yet)"""
        chb = head * Int32(D) + col * Int32(8)
        for hi in cutlass.range_constexpr(2):
            c = tile * Int32(4) + wg * Int32(2) + Int32(hi)
            n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
            if c < total_chunks and req < nact:
                rowp = p_ptr + Int64(row + row8) * Int64(PS) * Int64(2)
                g0, g1, g2, g3 = Z.ld_global_u32x4(rowp + Int64(chb * Int32(2)))
                xw[4 * hi], xw[4 * hi + 1], xw[4 * hi + 2], xw[4 * hi + 3] = g0, g1, g2, g3
                if head < Int32(NQ):
                    ko = (Int32(NQ) + (head >> Int32(2))) * Int32(D) + col * Int32(8)
                    g0, g1, g2, g3 = Z.ld_global_u32x4(rowp + Int64(ko * Int32(2)))
                    kw[16 * hi], kw[16 * hi + 1], kw[16 * hi + 2], kw[16 * hi + 3] = g0, g1, g2, g3
                else:
                    qo = (head - Int32(NQ)) * Int32(4 * D) + col * Int32(8)
                    for j in cutlass.range_constexpr(4):
                        g0, g1, g2, g3 = Z.ld_global_u32x4(rowp + Int64((qo + Int32(j * D)) * Int32(2)))
                        kw[16 * hi + 4 * j], kw[16 * hi + 4 * j + 1] = g0, g1
                        kw[16 * hi + 4 * j + 2], kw[16 * hi + 4 * j + 3] = g2, g3
        for hi in cutlass.range_constexpr(2):       # last: may depend on a position load
            c = tile * Int32(4) + wg * Int32(2) + Int32(hi)
            n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
            if c < total_chunks and req < nact:
                if row8 < Int32(2):
                    # rows - 2 and - 1: in the pass, or (verify, first canvas chunk) the ring / verify row 0
                    hp = p_ptr + (Int64(row - Int32(2) + row8) * Int64(PS) + Int64(chb)) * Int64(2)
                    if hf == Int32(0):
                        if n == Int32(0) or row8 == Int32(0):
                            pp = Int32(0)
                            sl = Int32(0)
                            if first:
                                pp = Z.ld_global_i32(pos_ptr + Int64(req) * Int64(4))
                                sl = Z.ld_global_i32(slot_ptr + Int64(req) * Int64(4))
                            else:
                                pp = Z.ld_shared_i32(ps + req * Int32(4))
                                sl = Z.ld_shared_i32(ps + Int32(1024) + req * Int32(4))
                            rg = (pp - Int32(2) + row8 - n) & Int32(15)
                            hp = xring_ptr + (Int64(sl) * Int64(16 * QK) + Int64(rg * Int32(QK) + chb)) * Int64(2)
                        else:
                            hp = p_ptr + (Int64(req * Int32(self.vr)) * Int64(PS) + Int64(chb)) * Int64(2)
                    h0, h1, h2, h3 = Z.ld_global_u32x4(hp)
                    hw[4 * hi], hw[4 * hi + 1], hw[4 * hi + 2], hw[4 * hi + 3] = h0, h1, h2, h3

    @cute.jit
    def _v_chunk(self, c: Int32, col: Int32, row8: Int32, nb: Int32, nact: Int32, base: Int32, ps: Int32, p_ptr: Int64,
                 vring_ptr: Int64, vcache_ptr: Int64, vc_ptr: Int64, PS: Int32, S: Int32) -> None:
        """V of both kv heads for one 8-row chunk (128 threads), and the verify rows' delayed V into its ring"""
        n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
        cr = hf * Int32(8) + row8
        if req < nact and cr < ((Int32(self.cc) & n) | (Int32(self.vr) & (n ^ Int32(-1)))):
            e = Int64(col * Int32(8))
            rowp = p_ptr + Int64(row + row8) * Int64(PS) * Int64(2)
            pp = Z.ld_shared_i32(ps + req * Int32(4))
            sl = Z.ld_shared_i32(ps + Int32(1024) + req * Int32(4))
            vring = vring_ptr + Int64(sl) * Int64(16 * HALF_V * 2)
            # V of head 1 is the row before's: ring (verify row 0), verify row 0 (canvas row 0), else in the pass
            prow = row + row8 - Int32(1)
            if n != Int32(0) and cr == Int32(0):
                prow = req * Int32(self.vr)
            vpp = p_ptr + (Int64(prow) * Int64(PS) + Int64(DOFF) + e) * Int64(2)
            if n == Int32(0) and row8 == Int32(0):
                vpp = vring + (Int64(((pp - Int32(1)) & Int32(15)) * Int32(HALF_V)) + e) * Int64(2)
            a0, a1, a2, a3 = Z.ld_global_u32x4(rowp + (Int64(QK) + e) * Int64(2))
            b0, b1, b2, b3 = Z.ld_global_u32x4(vpp)
            if n == Int32(0):
                d0, d1, d2, d3 = Z.ld_global_u32x4(rowp + (Int64(DOFF) + e) * Int64(2))
                dst = vcache_ptr + ((Int64(sl) * Int64(S) + Int64(pp + row8)) * Int64(256) + e) * Int64(2)
                Z.st_global_u32x4(dst, a0, a1, a2, a3)
                Z.st_global_u32x4(dst + Int64(256), b0, b1, b2, b3)
                Z.st_global_u32x4(vring + (Int64(((pp + row8) & Int32(15)) * Int32(HALF_V)) + e) * Int64(2),
                                  d0, d1, d2, d3)
            else:
                if cutlass.const_expr(self.trained):
                    v = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                    v[0], v[1], v[2], v[3] = a0, a1, a2, a3
                    v[4], v[5], v[6], v[7] = b0, b1, b2, b3
                    for kv in cutlass.range_constexpr(2):
                        gp = base + Int32(self.off_gv + 512 * kv) + cr * Int32(1024) + col * Int32(32)
                        for j in cutlass.range_constexpr(2):
                            f0, f1, f2, f3 = Z.ld_shared_f32x4_nc(gp + Int32(16 * j))
                            u0, u1 = Z.unpack_bf16x2(v[4 * kv + 2 * j])
                            u2, u3 = Z.unpack_bf16x2(v[4 * kv + 2 * j + 1])
                            v[4 * kv + 2 * j] = Z.pack_bf16x2(u0 + f0, u1 + f1)
                            v[4 * kv + 2 * j + 1] = Z.pack_bf16x2(u2 + f2, u3 + f3)
                    a0, a1, a2, a3 = v[0], v[1], v[2], v[3]
                    b0, b1, b2, b3 = v[4], v[5], v[6], v[7]
                dst = vc_ptr + (Int64(req * Int32(self.cc) + cr) * Int64(256) + e) * Int64(2)
                Z.st_global_u32x4(dst, a0, a1, a2, a3)
                Z.st_global_u32x4(dst + Int64(256), b0, b1, b2, b3)

    @cute.jit
    def __call__(self, p_ptr: Int64, q_ptr: Int64, kcache_ptr: Int64, vcache_ptr: Int64, kc_ptr: Int64, vc_ptr: Int64,
                 pos_ptr: Int64, slot_ptr: Int64, nact_ptr: Int64, cs_ptr: Int64, st_ptr: Int64, sc_ptr: Int64,
                 wg_ptr: Int64, xring_ptr: Int64, vring_ptr: Int64, gv_ptr: Int64, dbg_ptr: Int64,
                 PS: Int32, S: Int32, nb: Int32, q_cph: Int32, k_cph: Int32, stream) -> None:
        self.kernel(p_ptr, q_ptr, kcache_ptr, vcache_ptr, kc_ptr, vc_ptr, pos_ptr, slot_ptr, nact_ptr, cs_ptr, st_ptr,
                    sc_ptr, wg_ptr, xring_ptr, vring_ptr, gv_ptr, dbg_ptr, PS, S, nb, q_cph, k_cph,
                    ).launch(grid=(Int32(NQ) * q_cph + Int32(NKV) * k_cph, 1, 1), block=(THREADS, 1, 1),
                             smem=self.smem_bytes, use_pdl=self.pdl, stream=stream)

    @cute.kernel
    def kernel(self, p_ptr: Int64, q_ptr: Int64, kcache_ptr: Int64, vcache_ptr: Int64, kc_ptr: Int64, vc_ptr: Int64,
               pos_ptr: Int64, slot_ptr: Int64, nact_ptr: Int64, cs_ptr: Int64, st_ptr: Int64, sc_ptr: Int64,
               wg_ptr: Int64, xring_ptr: Int64, vring_ptr: Int64, gv_ptr: Int64, dbg_ptr: Int64,
               PS: Int32, S: Int32, nb: Int32, q_cph: Int32, k_cph: Int32) -> None:
        cta, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        self._ts(dbg_ptr, Int32(0))
        smem = cutlass.memory.SmemAllocator()
        buf = smem.allocate_array(Uint32, self.buf_bytes // 4)
        mb_mma0 = smem.allocate(Int64, 8)
        mb_mma1 = smem.allocate(Int64, 8)
        mb_emp0 = smem.allocate(Int64, 8)
        mb_emp1 = smem.allocate(Int64, 8)
        taddr = smem.allocate(Int32, 4)
        base = Int32(buf.toint())

        q_total = Int32(NQ) * q_cph
        head = Int32(0)
        worker = Int32(0)
        cph = Int32(0)
        if cta < q_total:
            head = cta // q_cph
            worker = cta - head * q_cph
            cph = q_cph
        else:
            ki = cta - q_total
            head = Int32(NQ) + (ki // k_cph)
            worker = ki - (ki // k_cph) * k_cph
            cph = k_cph
        total_chunks = nb * Int32(1 + self.ch)
        total_tiles = (total_chunks + Int32(3)) >> Int32(2)

        if warp == Int32(0):
            Z.tmem_alloc_64(Int32(taddr.toint()))
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(mb_mma0, 1)
                cute.arch.mbarrier_init(mb_mma1, 1)
                cute.arch.mbarrier_init(mb_emp0, 1)
                cute.arch.mbarrier_init(mb_emp1, 1)
                cute.arch.mbarrier_init_fence()

        # ---- before the PDL wait, nothing blocking: static rows, positions, slots, V offsets; grouped weights; cos / sin
        st = base + Int32(OFF_ST)
        ps = base + Int32(OFF_PS)
        w_base = base
        st_head = st_ptr + Int64(head) * Int64(self.st_rows * 512)
        for ci in cutlass.range_constexpr((self.st_rows * 32 + 511) // 512):
            idx = Int32(ci * 512) + tid
            if idx < Int32(self.st_rows * 32):
                Z.cp_async_16(st + idx * Int32(16), st_head + Int64(idx * Int32(16)))
        if (tid & Int32(255)) * Int32(4) < nb:
            pi = (tid & Int32(255)) * Int32(16)
            if tid < Int32(256):
                Z.cp_async_16(ps + pi, pos_ptr + Int64(pi))
            else:
                Z.cp_async_16(ps + Int32(1024) + pi, slot_ptr + Int64(pi))
        if cutlass.const_expr(self.trained):
            for ci in cutlass.range_constexpr((self.cc * 64 + 511) // 512):
                idx = Int32(ci * 512) + tid
                if idx < Int32(self.cc * 64):
                    Z.cp_async_16(base + Int32(self.off_gv) + idx * Int32(16), gv_ptr + Int64(idx * Int32(16)))
        Z.cp_async_commit()
        wg_head = wg_ptr + Int64(head) * Int64(2 * D * D * 2)
        for ci in cutlass.range_constexpr(8):
            idx = Int32(ci * 512) + tid
            k_row = idx >> Int32(4)
            cd = Z._perm_chunk(idx & Int32(15))
            kb = k_row >> Int32(6)
            ki_ = k_row & Int32(63)
            sw = (cd & Int32(7)) ^ (ki_ & Int32(7))
            so = (kb * Int32(1024) + (cd >> Int32(3)) * Int32(512) + ki_ * Int32(8) + sw) * Int32(16)
            Z.cp_async_16(w_base + so, wg_head + Int64(idx * Int32(16)))
        Z.cp_async_commit()
        nact = Z.ld_global_i32(nact_ptr)
        cs_root = base + Int32(OFF_CS)
        d_root = base + Int32(OFF_D)
        res_root = base + Int32(OFF_RES)
        if tid >= Int32(256):
            te = tid - Int32(256)
            self._prefetch_cs(cs_root, cs_ptr, pos_ptr, worker, nb, total_chunks, te >> Int32(3), te & Int32(7))

        self._ts(dbg_ptr, Int32(1))
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        self._ts(dbg_ptr, Int32(2))

        if warp < Int32(8):
            # ---- warps 0-7: projections -> depthwise rows + residual, then the MMA
            wg = warp >> Int32(2)
            et = tid & Int32(127)
            col = et & Int32(15)
            row8 = et >> Int32(4)
            chb = head * Int32(D) + col * Int32(8)
            col_p = Z._perm_chunk(col)
            x_wg = base + Int32(OFF_X) + wg * Int32(2 * X_CHUNK)
            kb0 = col >> Int32(3)
            kb1 = Int32(2) + kb0
            csub = col & Int32(7)
            idesc = _tcgen05.make_bf16_idesc(128, 32, transpose_A=True)
            xw = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)      # x of both chunks
            hw = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)      # history rows (row8 < 2)
            kw = cute.make_rmem_tensor(cute.make_layout((32,)), Uint32)     # q heads: k column; k heads: 4 q columns
            if worker < total_tiles:
                self._load(worker, wg, row8, col, head, nb, total_chunks, nact, ps, pos_ptr, slot_ptr, Boolean(True), p_ptr,
                           xring_ptr, PS, xw, hw, kw)
            _cp_wait(1)
            cute.arch.sync_threads()        # static rows, positions, slots are there
            self._ts(dbg_ptr, Int32(3))
            tmem = Z.ld_shared_i32(Int32(taddr.toint()))
            wp = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
            wc = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
            bd = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
            for j in cutlass.range_constexpr(2):
                sp = st + col * Int32(32) + Int32(16 * j)
                a0, a1, a2, a3 = Z.ld_shared_f32x4_nc(sp)
                b0, b1, b2, b3 = Z.ld_shared_f32x4_nc(sp + Int32(512))
                c0, c1, c2, c3 = Z.ld_shared_f32x4_nc(sp + Int32(1024))
                wp[4 * j], wp[4 * j + 1], wp[4 * j + 2], wp[4 * j + 3] = a0, a1, a2, a3
                wc[4 * j], wc[4 * j + 1], wc[4 * j + 2], wc[4 * j + 3] = b0, b1, b2, b3
                bd[4 * j], bd[4 * j + 1], bd[4 * j + 2], bd[4 * j + 3] = c0, c1, c2, c3

            tile = worker
            it = Int32(0)
            while tile < total_tiles:
                stage = it & Int32(1)
                if it >= Int32(2):
                    if tid == Int32(0):
                        pph = ((it - Int32(2)) >> Int32(1)) & Int32(1)
                        if stage == Int32(0):
                            cute.arch.mbarrier_wait(mb_emp0, pph)
                        else:
                            cute.arch.mbarrier_wait(mb_emp1, pph)
                    Z.bar_sync(1, 256)
                d_base = d_root + stage * Int32(16384)
                res_base = res_root + stage * Int32(16384)

                for hi in cutlass.range_constexpr(2):
                    c = tile * Int32(4) + wg * Int32(2) + Int32(hi)
                    n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
                    if c < total_chunks and req < nact:
                        xc = x_wg + Int32(hi * X_CHUNK)
                        Z.st_shared_u32x4(xc + ((row8 + Int32(2)) * Int32(16) + col) * Int32(16),
                                          xw[4 * hi], xw[4 * hi + 1], xw[4 * hi + 2], xw[4 * hi + 3])
                        if row8 < Int32(2):
                            Z.st_shared_u32x4(xc + (row8 * Int32(16) + col) * Int32(16),
                                              hw[4 * hi], hw[4 * hi + 1], hw[4 * hi + 2], hw[4 * hi + 3])
                        rs = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
                        for j in cutlass.range_constexpr(4):
                            f0, f1 = Z.unpack_bf16x2(xw[4 * hi + j])
                            rs[2 * j], rs[2 * j + 1] = f0, f1
                        # 0.5 (own + kr) + bias (+ the drafter's offset of the canvas row)
                        bi = Int32(3)
                        if cutlass.const_expr(self.trained):
                            bi = Int32(3) + ((hf * Int32(8) + row8 + Int32(1)) & n)
                            if cutlass.const_expr(not self.full):
                                bi = bi if bi < Int32(self.st_rows) else Int32(3)
                        bp = st + (bi * Int32(16) + col) * Int32(32)
                        bs = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
                        for j in cutlass.range_constexpr(2):
                            a0, a1, a2, a3 = Z.ld_shared_f32x4_nc(bp + Int32(16 * j))
                            bs[4 * j], bs[4 * j + 1], bs[4 * j + 2], bs[4 * j + 3] = a0, a1, a2, a3
                        if head < Int32(NQ):
                            for j in cutlass.range_constexpr(4):
                                f0, f1 = Z.unpack_bf16x2(kw[16 * hi + j])
                                rs[2 * j] = Z.fma_f32(rs[2 * j] + f0, Float32(0.5), bs[2 * j])
                                rs[2 * j + 1] = Z.fma_f32(rs[2 * j + 1] + f1, Float32(0.5), bs[2 * j + 1])
                        else:
                            for j in cutlass.range_constexpr(4):
                                a0, a1 = Z.unpack_bf16x2(kw[16 * hi + j])
                                b0, b1 = Z.unpack_bf16x2(kw[16 * hi + 4 + j])
                                c0, c1 = Z.unpack_bf16x2(kw[16 * hi + 8 + j])
                                e0, e1 = Z.unpack_bf16x2(kw[16 * hi + 12 + j])
                                rs[2 * j] = Z.fma_f32(Z.fma_f32(a0 + b0 + c0 + e0, Float32(0.25), rs[2 * j]), Float32(0.5),
                                                      bs[2 * j])
                                rs[2 * j + 1] = Z.fma_f32(Z.fma_f32(a1 + b1 + c1 + e1, Float32(0.25), rs[2 * j + 1]),
                                                          Float32(0.5), bs[2 * j + 1])
                        rp = res_base + ((wg * Int32(16) + Int32(8 * hi) + row8) * Int32(128) + col_p * Int32(8)) * Int32(4)
                        Z.st_shared_f32x4(rp, rs[0], rs[1], rs[2], rs[3])
                        Z.st_shared_f32x4(rp + Int32(16), rs[4], rs[5], rs[6], rs[7])

                if wg == Int32(0):
                    Z.bar_sync(3, 128)
                else:
                    Z.bar_sync(4, 128)
                self._ts(dbg_ptr, Int32(4) + it * Int32(2))

                for hi in cutlass.range_constexpr(2):
                    c = tile * Int32(4) + wg * Int32(2) + Int32(hi)
                    n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
                    if c < total_chunks and req < nact:
                        if n == Int32(0):           # verify rows into the ring (positions P .. P + 7; P - 2, P - 1 are read)
                            pp = Z.ld_shared_i32(ps + req * Int32(4))
                            sl = Z.ld_shared_i32(ps + Int32(1024) + req * Int32(4))
                            Z.st_global_u32x4(
                                xring_ptr + (Int64(sl) * Int64(16 * QK)
                                             + Int64(((pp + row8) & Int32(15)) * Int32(QK) + chb)) * Int64(2),
                                xw[4 * hi], xw[4 * hi + 1], xw[4 * hi + 2], xw[4 * hi + 3])
                if tile + cph < total_tiles:            # the next tile's loads run while this one is convolved
                    self._load(tile + cph, wg, row8, col, head, nb, total_chunks, nact, ps, pos_ptr, slot_ptr,
                               Boolean(False), p_ptr, xring_ptr, PS, xw, hw, kw)

                for hi in cutlass.range_constexpr(2):
                    c = tile * Int32(4) + wg * Int32(2) + Int32(hi)
                    n, req, hf, row = _chunk(c, nb, self.ch, self.cc, self.vr)
                    if c < total_chunks and req < nact:
                        xc = x_wg + Int32(hi * X_CHUNK)
                        t0 = wg * Int32(16) + Int32(hi * 8) + row8
                        # depthwise row i (0 .. 8) is tap 0 of row i and tap 1 of row i - 1; row 8 on the last row's threads
                        w0, w1, w2, w3 = _depthwise(xc, row8, col, wp, wc, bd)
                        Z.st_shared_u32x4(d_base + (kb0 * Int32(256) + t0 * Int32(8) + (csub ^ (t0 & Int32(7)))) * Int32(16),
                                          w0, w1, w2, w3)
                        if row8 >= Int32(1):
                            t1 = t0 - Int32(1)
                            Z.st_shared_u32x4(
                                d_base + (kb1 * Int32(256) + t1 * Int32(8) + (csub ^ (t1 & Int32(7)))) * Int32(16),
                                w0, w1, w2, w3)
                        if row8 == Int32(7):
                            u0, u1, u2, u3 = _depthwise(xc, Int32(8), col, wp, wc, bd)
                            Z.st_shared_u32x4(
                                d_base + (kb1 * Int32(256) + t0 * Int32(8) + (csub ^ (t0 & Int32(7)))) * Int32(16),
                                u0, u1, u2, u3)

                if it == Int32(0):          # with every thread's part of the weights
                    Z.cp_async_wait_all()
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_threads()
                else:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    Z.bar_sync(1, 256)
                if warp == Int32(0):
                    _tcgen05.fence_after_thread_sync()
                    ts = tmem + stage * Int32(32)
                    for kb in cutlass.range_constexpr(4):
                        ad = Z._make_sdesc_mn_sw128(w_base + Int32(kb * 16384), 512)
                        bdsc = Z._make_sdesc_k_sw128(d_base + Int32(kb * 4096))
                        for ks in cutlass.range_constexpr(4):
                            _tcgen05.mma_f16(ts, ad + Uint64(ks * 128), bdsc + Uint64(ks * 2), idesc, (kb > 0) or (ks > 0))
                    if stage == Int32(0):
                        _tcgen05.commit(mb_mma0)
                    else:
                        _tcgen05.commit(mb_mma1)
                self._ts(dbg_ptr, Int32(5) + it * Int32(2))
                tile = tile + cph
                it = it + Int32(1)
        else:
            # ---- warps 8-15: accumulator + bias + residual, norm, RoPE, stores
            te = tid - Int32(256)
            wg = te >> Int32(7)
            wl = (te >> Int32(5)) & Int32(3)
            et = te & Int32(127)
            col = et & Int32(15)
            row8 = et >> Int32(4)
            c_orig = Z._perm_chunk(et >> Int32(3)) * Int32(8) + (et & Int32(7))
            scale = Z.ld_global_nc_f32(sc_ptr + Int64(head) * Int64(4))
            norm = base + Int32(OFF_NORM)
            out = base + Int32(OFF_OUT) + wg * Int32(4096)
            t_cs = te >> Int32(3)
            k_cs = te & Int32(7)
            c_rope = wl * Int32(16) + (lane & Int32(15))
            hi_rope = lane >= Int32(16)
            _cp_wait(2)
            cute.arch.sync_threads()
            self._ts(dbg_ptr, Int32(3))
            tmem = Z.ld_shared_i32(Int32(taddr.toint()))
            # V of both kv heads, spread over every program, while the first MMA is on its way
            c = cta * Int32(2) + wg
            while c < total_chunks:
                self._v_chunk(c, col, row8, nb, nact, base, ps, p_ptr, vring_ptr, vcache_ptr, vc_ptr, PS, S)
                c = c + Int32(2) * (q_total + Int32(NKV) * k_cph)
            if worker < total_tiles:
                _cp_wait(1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
            tile = worker
            it = Int32(0)
            while tile < total_tiles:
                stage = it & Int32(1)
                nxt = tile + cph
                cs_base = cs_root + stage * Int32(8192)
                cb = tile * Int32(4) + wg * Int32(2)
                if nxt < total_tiles:
                    self._prefetch_cs(cs_root + (stage ^ Int32(1)) * Int32(8192), cs_ptr, pos_ptr, nxt, nb, total_chunks,
                                      t_cs, k_cs)
                    Z.cp_async_wait_1()
                else:
                    Z.cp_async_wait_all()
                if te == Int32(0):
                    ph = (it >> Int32(1)) & Int32(1)
                    if stage == Int32(0):
                        cute.arch.mbarrier_wait(mb_mma0, ph)
                    else:
                        cute.arch.mbarrier_wait(mb_mma1, ph)
                Z.bar_sync(2, 256)
                self._ts(dbg_ptr, Int32(4) + it * Int32(2))
                _tcgen05.fence_after_thread_sync()
                res_base = res_root + stage * Int32(16384)
                ts = tmem + stage * Int32(32)
                y = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                if cb < total_chunks:
                    vals = _tcgen05.ld(wl * Int32(32), ts + wg * Int32(16), "32x32b", 16)
                    _tcgen05.wait_ld()
                    sq = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
                    for k in cutlass.range_constexpr(16):
                        rv = Z.ld_shared_f32_nc(res_base + ((wg * Int32(16) + Int32(k)) * Int32(128) + et) * Int32(4))
                        yv = vals[k] + rv
                        y[k] = yv
                        sq[k] = yv * yv
                    rsum = _row_sums(sq, lane)
                    if (lane & Int32(1)) == Int32(0):
                        Z.st_shared_f32(norm + ((wg * Int32(16) + (lane >> Int32(1))) * Int32(4) + wl) * Int32(4), rsum)
                _tcgen05.fence_before_thread_sync()
                Z.bar_sync(2, 256)
                if te == Int32(0):
                    if stage == Int32(0):
                        cute.arch.mbarrier_arrive(mb_emp0)
                    else:
                        cute.arch.mbarrier_arrive(mb_emp1)
                if cb < total_chunks:
                    inv = Float32(0.0)
                    if lane < Int32(16):
                        s0, s1, s2, s3 = Z.ld_shared_f32x4_nc(norm + (wg * Int32(16) + lane) * Int32(16))
                        inv = Z.div_rn_f32(scale, Z.sqrt_rn_f32(Z.max_f32(s0 + s1 + s2 + s3, Float32(1e-24))))
                    for j0 in cutlass.range_constexpr(0, 16, 4):
                        yr = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                        for k in cutlass.range_constexpr(4):
                            yr[k] = y[j0 + k] * Z.shfl_idx_f32(inv, Int32(j0 + k))
                        if wl < Int32(2):
                            yp = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
                            for k in cutlass.range_constexpr(4):
                                yp[k] = cute.arch.shuffle_sync_bfly(yr[k], 16)
                            for k in cutlass.range_constexpr(4):
                                cr = cs_base + ((wg * Int32(16) + Int32(j0 + k)) * Int32(64) + c_rope) * Int32(4)
                                cv = Z.ld_shared_f32_nc(cr)
                                sn = Z.ld_shared_f32_nc(cr + Int32(128))
                                if hi_rope:
                                    yr[k] = Z.fma_f32(yr[k], cv, yp[k] * sn)
                                else:
                                    yr[k] = Z.fma_f32(yr[k], cv, -(yp[k] * sn))
                        for k in cutlass.range_constexpr(4):
                            Z.st_shared_bf16(out + Int32((j0 + k) * 256) + c_orig * Int32(2), yr[k])
                    if wg == Int32(0):
                        Z.bar_sync(5, 128)
                    else:
                        Z.bar_sync(6, 128)
                    for hi in cutlass.range_constexpr(2):
                        w0, w1, w2, w3 = Z.ld_shared_u32x4_nc(out + (row8 + Int32(8 * hi)) * Int32(256) + col * Int32(16))
                        self._store_row(cb + Int32(hi), nb, total_chunks, nact, row8, head, col, w0, w1, w2, w3, ps, q_ptr,
                                        kcache_ptr, kc_ptr, S)
                self._ts(dbg_ptr, Int32(5) + it * Int32(2))
                tile = nxt
                it = it + Int32(1)

        cute.arch.sync_threads()
        if warp == Int32(0):
            Z.tmem_dealloc_64(Z.ld_shared_i32(Int32(taddr.toint())))
        self._ts(dbg_ptr, Int32(30))


@functools.cache
def _compile(cc: int, off: int, trained: bool, pdl: bool, dbg: bool = False, vr: int = 8):
    k = PassCcaKernel(cc=cc, off=off, trained=trained, pdl=pdl, dbg=dbg, vr=vr)
    return cute.compile(k, *(Int64(0),) * 17, *(Int32(1),) * 5, make_fake_stream(), options="--enable-tvm-ffi")


class PassCca:
    """kernels/batched.py::bcca's call without inv_freq (cos / sin table of max_pos positions made here)"""

    def __init__(self, inv_freq: torch.Tensor, max_pos: int, nc: int = 16, off: int = 0, pdl: bool = True, nv: int = 8):
        pos = torch.arange(max_pos, device=inv_freq.device, dtype=torch.float32)
        ang = pos[:, None] * inv_freq.float()[None, :]
        self.cs = torch.cat([ang.cos(), ang.sin()], 1).contiguous()         # [positions, 64]
        self.nc, self.off, self.pdl, self.nv = nc, off, pdl, nv
        self.sms = Z._get_sm_count(inv_freq.device.index)
        self.dbg = None             # int64 [programs, 2, 32]: phase times of a measurement build
        self.tables: dict = {}
        self.grid = None            # (programs per query head, per key head): forced split (measurements)
        assert Z._is_sm100(inv_freq.device.index), "tcgen05 needs a Blackwell GPU"

    def split(self, NB: int) -> tuple[int, int]:
        tiles = (NB * (1 + (self.nc + 7) // 8) + 3) // 4
        return self.grid or Z._select_tcgen05_grid(tiles, self.sms)

    def compile(self, trained: bool):
        """the kernel (compiled on the first call: before any graph capture)"""
        return _compile(self.nc, self.off, trained, self.pdl, self.dbg is not None, self.nv)

    def static(self, dw, db, gb, temp, gy):
        """per head [tap 0, tap 1, depthwise bias, grouped bias, grouped bias + gy per canvas row] fp32, norm scales"""
        key = (dw.data_ptr(), gy.data_ptr() if gy is not None else 0)
        if key not in self.tables:
            f = lambda t: t.float().view(1, 10, 128)                    # noqa: E731
            dwf, bias = dw.float().view(10, 128, 2), f(gb)
            rows = [dwf[None, ..., 0], dwf[None, ..., 1], f(db), bias] + ([bias + gy.float()] if gy is not None else [])
            sc = torch.full((10,), Z.SQRT_HEAD_DIM, device=dw.device)
            sc[8:] *= temp.float().view(2)
            self.tables[key] = (torch.cat(rows).transpose(0, 1).contiguous(), sc)
        return self.tables[key]

    def __call__(self, p, x_ring, vd_ring, pos, slots, nact, dw, db, gw, gb, temp, q, k_cache, v_cache, kc, vc, NB: int,
                 S: int, gy=None, gv=None):
        assert NB <= MAX_NB
        fn = self.compile(gy is not None)
        a = (p, q, k_cache, v_cache, kc, vc, pos, slots, nact, self.cs, *self.static(dw, db, gb, temp, gy), gw, x_ring, vd_ring,
             gv, self.dbg)
        fn(*(t.data_ptr() if t is not None else 0 for t in a), p.stride(0), S, NB, *self.split(NB),
           torch._C._cuda_getCurrentRawStream(p.device.index))
