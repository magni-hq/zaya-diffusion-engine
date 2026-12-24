"""GEMM on CTA pairs for the wide output layers at 49+ requests: 256 rows x 256 vocab columns per tcgen05 MMA
(cta_group::2). Each CTA of a pair loads its half of either operand and the tensor cores read the other half from the
peer's shared memory, so a K step moves half the bytes per multiply of the 128 x 256 one-CTA tile (kernels/bhead.py).

FP8:  out[r, n] = bf16((sum_k x[r, k] w[n, k]) * sw[n] * sx[r]), the scale order of torch._scaled_mm for M > 64
BF16: out[r, n] = bf16(sum_k x[r, k] w[n, k])
fp32 accumulation in K order from zero: bitwise the CUTLASS / cuBLAS kernels they replace.

One CTA per SM, warp-specialized: loader (1 warp, TMA into a ring of K steps), mma (1 warp, two tensor-memory accumulators),
epilogue (4 warps, bf16 chunks of 64 columns stored by TMA).
"""

from __future__ import annotations

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.nvidia.blackwell import (TensorMemoryLayout, allocate_tensor_memory,
                                                                 fence_async_shared, mbarrier, tcgen05_mma, tma)

_NEG = ttgl.constexpr(-3.0e38)
_SPLIT = {2: [[1, 0]], 4: [[1, 0], [2, 0]]}         # rows over the CTAs of a cluster
_WSPLIT = {2: [[1, 0]], 4: [[1, 0], [0, 0]]}        # vocab halves over a pair, the same for both pairs (multicast)
_ACC = {n: TensorMemoryLayout([128, 256], col_stride=1, cga_layout=c, two_ctas=True) for n, c in _SPLIT.items()}


@gluon.jit
def _g2_load(x_desc, w_desc, NT, NRB, x_s, w_s, ready, free, BK: ttgl.constexpr, NK: ttgl.constexpr,
             NBUF: ttgl.constexpr, TILED: ttgl.constexpr, RB: ttgl.constexpr):
    MC: ttgl.constexpr = RB > 256
    n = NT * NRB
    c = 0
    for p in range(ttgl.program_id(0), n, ttgl.num_programs(0)):
        rb = p % NRB
        t = p // NRB
        for k in range(NK):
            s = c % NBUF
            mbarrier.wait(free.index(s), ((c // NBUF) & 1) ^ 1)
            mbarrier.expect(ready.index(s), x_desc.nbytes_per_cta + w_desc.nbytes_per_cta)
            if TILED:
                tma.async_load(w_desc, [(t * NK + k) * 256, 0], ready.index(s), w_s.index(s), multicast=MC)
            else:
                tma.async_load(w_desc, [t * 256, k * BK], ready.index(s), w_s.index(s), multicast=MC)
            tma.async_load(x_desc, [rb * RB, k * BK], ready.index(s), x_s.index(s))
            c += 1


@gluon.jit
def _g2_mma(NT, NRB, x_s, w_s, acc_t, ready, free, accr, accf, NK: ttgl.constexpr, NBUF: ttgl.constexpr):
    n = NT * NRB
    c = 0
    u = 0
    for p in range(ttgl.program_id(0), n, ttgl.num_programs(0)):
        a = u & 1
        mbarrier.wait(accf.index(a), ((u >> 1) & 1) ^ 1)
        for k in range(NK):
            s = c % NBUF
            mbarrier.wait(ready.index(s), (c // NBUF) & 1)
            if k == NK - 1:
                tcgen05_mma(x_s.index(s), w_s.index(s).permute((1, 0)), acc_t.index(a), use_acc=k > 0,
                            mbarriers=[free.index(s), accr.index(a)])
            else:
                tcgen05_mma(x_s.index(s), w_s.index(s).permute((1, 0)), acc_t.index(a), use_acc=k > 0,
                            mbarriers=[free.index(s)])
            c += 1
        u += 1


@gluon.jit
def _g2_chunk(o_desc, sx_ptr, sw_ptr, M, V, rb, v0, e, sub, o_s, accf_b, LAST: ttgl.constexpr, SCALED: ttgl.constexpr,
              OBUF: ttgl.constexpr, RB: ttgl.constexpr):
    L: ttgl.constexpr = sub.get_reg_layout()
    y = sub.load(L)
    if LAST:
        ttgl.barrier()
        mbarrier.arrive(accf_b, count=1)
    if SCALED:
        r = rb * RB + ttgl.arange(0, RB, layout=ttgl.SliceLayout(1, L))
        v = v0 + ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, L))
        sx = ttgl.load(sx_ptr + r, mask=r < M, other=0.0)
        sw = ttgl.load(sw_ptr + v, mask=v < V, other=0.0)
        y = y * sw[None, :] * sx[:, None]
    q = y.to(ttgl.bfloat16)
    b = e % OBUF
    tma.store_wait(OBUF - 1)
    ttgl.barrier()
    o_s.index(b).store(q)
    fence_async_shared()
    ttgl.barrier()
    tma.async_store(o_desc, [rb * RB, v0], o_s.index(b))
    return q


@gluon.jit
def _g2_lse(q, m0, s0, temp_ptr, nact_ptr, M, V, rb, v0, FIRST: ttgl.constexpr, RB: ttgl.constexpr, VR: ttgl.constexpr = 8):
    """running (max, sum exp(x - max)) of every row over the vocab tile, x = the stored bf16 logit / T"""
    L: ttgl.constexpr = q.type.layout
    r = rb * RB + ttgl.arange(0, RB, layout=ttgl.SliceLayout(1, L))
    v = v0 + ttgl.arange(0, 64, layout=ttgl.SliceLayout(0, L))
    if nact_ptr is None:
        inv = ttgl.load(temp_ptr + r, mask=r < M, other=1.0)
    else:
        T = ttgl.load(temp_ptr + r // VR, mask=r // VR < ttgl.load(nact_ptr), other=1.0)
        inv = ttgl.where(T > 0, 1.0 / T, 1.0)
    x = ttgl.where(v[None, :] < V, q.to(ttgl.float32) * inv[:, None], _NEG)
    m = ttgl.max(x, 1)
    if not FIRST:
        m = ttgl.maximum(m, m0)
    s = ttgl.sum(ttgl.exp(x - m[:, None]), 1)
    if not FIRST:
        s = s + s0 * ttgl.exp(m0 - m)
    return m, s


@gluon.jit
def _g2_epi(o_desc, sx_ptr, sw_ptr, M, V, NT, NRB, o_s, acc_t, accr, accf, temp_ptr, nact_ptr, mx_ptr, se_ptr,
            SCALED: ttgl.constexpr, OBUF: ttgl.constexpr, STATS: ttgl.constexpr, RB: ttgl.constexpr, VR: ttgl.constexpr = 8):
    n = NT * NRB
    u = 0
    for p in range(ttgl.program_id(0), n, ttgl.num_programs(0)):
        a = u & 1
        rb = p % NRB
        t = p // NRB
        mbarrier.wait(accr.index(a), (u >> 1) & 1)
        q = _g2_chunk(o_desc, sx_ptr, sw_ptr, M, V, rb, t * 256, u * 4, acc_t.index(a).slice(0, 64), o_s, accf.index(a),
                      False, SCALED, OBUF, RB)
        if STATS:
            m, s = _g2_lse(q, None, None, temp_ptr, nact_ptr, M, V, rb, t * 256, True, RB, VR)
        for ch in ttgl.static_range(1, 4):
            q = _g2_chunk(o_desc, sx_ptr, sw_ptr, M, V, rb, t * 256 + ch * 64, u * 4 + ch,
                          acc_t.index(a).slice(ch * 64, 64), o_s, accf.index(a), ch == 3, SCALED, OBUF, RB)
            if STATS:
                m, s = _g2_lse(q, m, s, temp_ptr, nact_ptr, M, V, rb, t * 256 + ch * 64, False, RB, VR)
        if STATS:
            r = rb * RB + ttgl.arange(0, RB, layout=m.type.layout)
            ttgl.store(mx_ptr + r * NT + t, m, mask=r < M)
            ttgl.store(se_ptr + r * NT + t, s, mask=r < M)
        u += 1
    tma.store_wait(0)


@gluon.jit
def _g2_kernel(x_desc, w_desc, o_desc, sx_ptr, sw_ptr, temp_ptr, nact_ptr, mx_ptr, se_ptr, cnt_ptr, M, V, NT, NRB, DT: ttgl.constexpr, K: ttgl.constexpr,
               BK: ttgl.constexpr, NBUF: ttgl.constexpr, OBUF: ttgl.constexpr, SCALED: ttgl.constexpr,
               TILED: ttgl.constexpr, WR: ttgl.constexpr, STATS: ttgl.constexpr, RB: ttgl.constexpr,
               ACC: ttgl.constexpr, VR: ttgl.constexpr = 8):
    NK: ttgl.constexpr = K // BK
    if cnt_ptr is not None:
        M = ttgl.load(cnt_ptr)
        NRB = (M + RB - 1) // RB
    x_s = ttgl.allocate_shared_memory(DT, [NBUF, RB, BK], x_desc.layout)
    w_s = ttgl.allocate_shared_memory(DT, [NBUF, 256, BK], w_desc.layout)
    o_s = ttgl.allocate_shared_memory(ttgl.bfloat16, [OBUF, RB, 64], o_desc.layout)
    ready = mbarrier.allocate_mbarrier(batch=NBUF, two_ctas=True)
    free = mbarrier.allocate_mbarrier(batch=NBUF)
    accr = mbarrier.allocate_mbarrier(batch=2)
    accf = mbarrier.allocate_mbarrier(batch=2, two_ctas=True)
    for i in ttgl.static_range(NBUF):
        mbarrier.init(ready.index(i), count=1)
        mbarrier.init(free.index(i), count=1)
    for i in ttgl.static_range(2):
        mbarrier.init(accr.index(i), count=1)
        mbarrier.init(accf.index(i), count=1)
    fence_async_shared()
    acc_t = allocate_tensor_memory(ttgl.float32, [2, RB, 256], ACC)
    ttgl.warp_specialize([(_g2_epi, (o_desc, sx_ptr, sw_ptr, M, V, NT, NRB, o_s, acc_t, accr, accf, temp_ptr,
                                    nact_ptr, mx_ptr, se_ptr, SCALED, OBUF, STATS, RB, VR)),
                          (_g2_load, (x_desc, w_desc, NT, NRB, x_s, w_s, ready, free, BK, NK, NBUF, TILED, RB)),
                          (_g2_mma, (NT, NRB, x_s, w_s, acc_t, ready, free, accr, accf, NK, NBUF))], [1, 1], [WR, WR])


class PairGemm:
    """x [rows, K] (fp8 with row scales sx, or bf16) times w [V, K] (fp8 with scales sw, or bf16) -> out [rows, V] bf16"""

    def __init__(self, w: torch.Tensor, sw: torch.Tensor | None = None, nbuf: int = 4, obuf: int = 2, tiled: bool = True,
                 wr: int = 64, maxnreg: int | None = None, cl: int = 2,
                 grid: int | None = None):
        self.w, self.sw = w, None if sw is None else sw.reshape(-1).float().contiguous()
        self.V, self.K = w.shape
        self.fp8 = w.dtype == torch.float8_e4m3fn
        self.dt = ttgl.float8e4nv if self.fp8 else ttgl.bfloat16
        self.bk = 128 if self.fp8 else 64
        self.nbuf, self.obuf, self.tiled, self.wr, self.maxnreg = nbuf, obuf, tiled, wr, maxnreg
        self.cl, self.nt, self.grid = cl, triton.cdiv(self.V, 256), grid
        self._d: dict = {}

    def _desc(self, t, block, dt, cga):
        from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
        return TensorDescriptor.from_tensor(t, block, ttgl.NVMMASharedLayout.get_default_for(block, dt, cga_layout=cga))

    def __call__(self, x, sx, out, rows: int, stats=None, cnt=None, nv: int = 8):
        """stats = (temp, nact, mx, se): also per row and 256-wide vocab tile the max and sum exp(x - max) of the row's
        logits / temp[row // nv] into mx, se [rows, nt]; nact None: temp is 1 / T per row.
        cnt: int32 on the device, the actual row count (<= rows) at run time"""
        rb = 128 * self.cl
        key = (x.data_ptr(), out.data_ptr(), rows)
        if key not in self._d:
            w = self.w
            if self.tiled:
                from .bhead import pretile
                w = pretile(w, 256, self.bk)
            c = _SPLIT[self.cl]
            self._d[key] = (self._desc(x[:rows], [rb, self.bk], self.dt, c),
                            self._desc(w, [256, self.bk], self.dt, _WSPLIT[self.cl]),
                            self._desc(out[:rows], [rb, 64], ttgl.bfloat16, c))
        nsm = torch.cuda.get_device_properties(x.device).multi_processor_count
        kw = {} if self.maxnreg is None else dict(maxnreg=self.maxnreg)
        if nv != 8:
            kw["VR"] = nv
        _g2_kernel[(self.grid or nsm // self.cl,)](*self._d[key], sx, self.sw, *(stats or (None,) * 4), cnt, rows, self.V, self.nt,
                                      triton.cdiv(rows, rb), DT=self.dt, K=self.K, BK=self.bk, NBUF=self.nbuf,
                                      OBUF=self.obuf, SCALED=self.sw is not None, TILED=self.tiled, WR=self.wr,
                                      STATS=stats is not None, RB=rb, ACC=_ACC[self.cl], num_warps=4, num_ctas=self.cl,
                                      **kw)
