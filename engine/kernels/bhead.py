"""Heads of the batched pass (engine/batched.py): the FP8 draft head that co-runs with the verifier, the low-row
lm_head.

_bdh3_kernel: a persistent tcgen05 GEMM, out[r, n] = bf16((sum_k x[r, k] w[n, k]) * sw[n] * sx[r]), acc[BM canvas rows,
BN vocab] per row block and vocab tile, pre-tiled weight = one TMA box per tile and K block, warp-specialized pipeline,
TMA-store epilogue; fp32 accumulation in K order from zero and torch._scaled_mm's scale order -> bit-identical to its
CUTLASS kernel. The 256-wide vocab tile is two 128-column accumulators under maxnreg 128, which leaves about half of an
SM's registers and two thirds of its shared memory to the verifier's Gumbel / commit kernels beside it.

Triton's automatic warp specialization gives the epilogue partition (4 warps: tensor-memory loads, scaling, bf16
convert) 88 registers whatever maxnreg is, and it spilled ~150 values (1.4M local loads + 1.3M local stores per call at
24 requests). Triton has no knob for the per-partition budget, so the kernel is compiled once with a stages hook that
rewrites the warp_specialize op's requestedRegisters (first partition -> _EPI_REGS) in its TTGIR and the result
replaces the JIT cache entry of that specialization (a constexpr EPR keeps it apart from the unpatched kernel). Only
ptxas register allocation changes: same instructions, bitwise the same output; 24 / 32 / 40 / 48 requests -0.017 /
-0.020 / -0.051 / -0.024 ms per pass.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_EPI_REGS = 152


@triton.jit
def _bdh3_kernel(w_desc, x_desc, o_desc, sw_ptr, sx_ptr, V, NT, NRB, K: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr, WS: tl.constexpr, EPR: tl.constexpr = 0,
                 SXF: tl.constexpr = False):
    """acc[BM canvas rows, BN vocab] per (row block, vocab tile); programs pid = p * NRB + rb walk the vocab tiles in
    the same order for every row block (the weight tile's second read hits L2). The BN-wide vocab tile is two
    BN/2-column accumulators (two MMAs per K block on the halves of the pre-tiled weight block; the epilogue handles
    one half at a time, so a 4-warp epilogue needs ~BN/2 registers per row).
    SXF: the epilogue scales by scale_a (rows) first, then scale_b: torch._scaled_mm's CUTLASS kernel for M <= 64 (its
    only difference from the M > 64 one)."""
    pid = tl.program_id(0)
    rb = pid % NRB
    p = pid // NRB
    npp = tl.num_programs(0) // NRB
    NKB: tl.constexpr = K // BK
    H: tl.constexpr = BN // 2
    rows = rb * BM + tl.arange(0, BM)
    for t in tl.range(p, NT, npp, num_stages=NS, flatten=not WS, warp_specialize=WS):
        acc0 = tl.zeros([BM, H], tl.float32)
        acc1 = tl.zeros([BM, H], tl.float32)
        for kb in range(NKB):
            x = x_desc.load([rb * BM, kb * BK])
            w0 = w_desc.load([(t * NKB + kb) * BN, 0])
            w1 = w_desc.load([(t * NKB + kb) * BN + H, 0])
            acc0 = tl.dot(x, tl.trans(w0), acc0)
            acc1 = tl.dot(x, tl.trans(w1), acc1)
        sx = tl.load(sx_ptr + rows)
        n0 = t * BN + tl.arange(0, H)
        sw0 = tl.load(sw_ptr + n0, mask=n0 < V, other=0.0)
        if SXF:
            o_desc.store([rb * BM, t * BN], (acc0 * sx[:, None] * sw0[None, :]).to(tl.bfloat16))
        else:
            o_desc.store([rb * BM, t * BN], (acc0 * sw0[None, :] * sx[:, None]).to(tl.bfloat16))
        n1 = n0 + H
        sw1 = tl.load(sw_ptr + n1, mask=n1 < V, other=0.0)
        if SXF:
            o_desc.store([rb * BM, t * BN + H], (acc1 * sx[:, None] * sw1[None, :]).to(tl.bfloat16))
        else:
            o_desc.store([rb * BM, t * BN + H], (acc1 * sw1[None, :] * sx[:, None]).to(tl.bfloat16))


def _ws_regs_hook(regs: int):
    """Triton stages-inspection hook: in the module compiled while it is installed, the FIRST warp-specialize
    partition's requestedRegisters becomes regs (TTGIR text rewrite + re-parse; everything else unchanged)"""
    import os
    import re
    import tempfile

    from triton._C.libtriton import ir

    def hook(self=None, stages=None, options=None, language=None, capability=None):
        if self is None:      # cache key / hash contribution
            return (f"zaya_wsregs{regs}", f"zaya_wsregs{regs}")
        orig = stages["ttgir"]

        def ttgir(src, metadata):
            mod = orig(src, metadata)
            txt = mod.str_nodebug()
            m = re.search(r"requestedRegisters = array<i32: (\d+)((?:, \d+)*)>", txt)
            if m is None:
                raise RuntimeError("no warp_specialize requestedRegisters in the TTGIR")
            txt = txt.replace(m.group(0), f"requestedRegisters = array<i32: {regs}{m.group(2)}>", 1)
            with tempfile.NamedTemporaryFile("w", suffix=".ttgir", delete=False) as f:
                f.write(txt)
            ctx = mod.context
            try:
                mod = ir.parse_mlir_module(f.name, ctx)
            finally:
                os.unlink(f.name)
            mod.context = ctx
            return mod
        stages["ttgir"] = ttgir
    return hook


def _patch_ws_regs(kernel, regs: int, grid, args, kwargs):
    """compile kernel for this call's specialization with the first warp-specialize partition at regs registers and
    make it the JIT cache entry of that specialization (later launches, fastlaunch included, use it); idempotent"""
    from triton import knobs
    k0 = kernel.warmup(*args, grid=grid, **kwargs)          # the specialization's cache entry (unpatched or done)
    if getattr(k0, "_zaya_wsregs", None) == regs:
        return
    dev = torch.cuda.current_device()
    kc = kernel.device_caches[dev][0]
    keys = [k for k, v in kc.items() if v is k0]
    assert len(keys) == 1, "JIT cache entry not found"
    prev = knobs.runtime.add_stages_inspection_hook
    knobs.runtime.add_stages_inspection_hook = _ws_regs_hook(regs)
    try:
        k1 = kernel.warmup(*args, grid=grid, **kwargs)
    finally:
        knobs.runtime.add_stages_inspection_hook = prev
    k1._zaya_wsregs = regs
    kc[keys[0]] = k1


_PRET: dict = {}


def pretile(w: torch.Tensor, bn: int, bk: int) -> torch.Tensor:
    """[V, K] -> [NT * K/BK * BN, BK]: tile (t, kb) is one contiguous BN x BK block (shared per weight and shape)"""
    key = (w.data_ptr(), bn, bk)
    if key not in _PRET:
        V, K = w.shape
        nt, nk = triton.cdiv(V, bn), K // bk
        wp = torch.zeros(nt * bn, K, dtype=w.dtype, device=w.device)
        wp[:V] = w
        _PRET[key] = wp.view(nt, bn, nk, bk).permute(0, 2, 1, 3).contiguous().view(nt * nk * bn, bk)
        del wp
    return _PRET[key]


class BatchedFP8Head:
    """x [rows, K] fp8 (+ sx [rows] fp32) times w [V, K] fp8 (+ sw [V] fp32) -> out [rows, V] bf16"""

    def __init__(self, w: torch.Tensor, sw: torch.Tensor):
        self.V, self.K = w.shape
        self.sw = sw.reshape(-1).float().contiguous()
        self.w_raw = w
        self._xd: dict = {}
        self._patched: set = set()

    def __call__(self, xq: torch.Tensor, sx: torch.Tensor, out: torch.Tensor, rows: int, small: bool = False):
        """small: bitwise torch._scaled_mm's small-M kernel (M <= 64 rows) instead of its big-M one"""
        from triton.tools.tensor_descriptor import TensorDescriptor
        bm, bn, bk = 64 if rows <= 64 else 128, 256, 128
        key = (xq.data_ptr(), out.data_ptr(), rows)
        if key not in self._xd:
            w = pretile(self.w_raw, bn, bk)
            self._xd[key] = (TensorDescriptor.from_tensor(w, [bn // 2, bk]),
                             TensorDescriptor.from_tensor(xq[:rows], [bm, bk]),
                             TensorDescriptor.from_tensor(out[:rows], [bm, bn // 2]))
        wd, xd, od = self._xd[key]
        nrb = triton.cdiv(rows, bm)
        nsm = torch.cuda.get_device_properties(xq.device).multi_processor_count
        grid = (max(1, nsm // nrb) * nrb,)
        args = (wd, xd, od, self.sw, sx, self.V, triton.cdiv(self.V, bn), nrb)
        kw = dict(K=self.K, BN=bn, BK=bk, BM=bm, NS=3, WS=True, num_warps=4, maxnreg=128, EPR=_EPI_REGS, SXF=small)
        pk = (*key, small, sx.data_ptr() % 16)
        if pk not in self._patched:
            _patch_ws_regs(_bdh3_kernel, _EPI_REGS, grid, args, kw)
            self._patched.add(pk)
        _bdh3_kernel[grid](*args, **kw)


# ------------------------------------------------------------------------------------------ lm_head
@triton.jit
def _blm4_kernel(w_desc, x_desc, o_desc, NT, K: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, NS: tl.constexpr):
    """BF16 lm_head logits[r, n] = bf16(sum_k x[r, k] w[n, k]) with the accumulation of FlashInfer's CuTe-DSL low-M
    GEMM (dense_bf16_gemm_warp_splitk, the lm_head at M <= 32 rows): its four compute warps each accumulate one 64-wide
    quarter of every 256-wide K tile, the four fp32 partials are then summed in warp order. Here: four tensor-memory
    accumulators, 64-wide K block kb into accumulator kb % 4, same final sum -> bitwise the same logits. Persistent
    programs over the pre-tiled weight, swapped operands (vocab tile = MMA rows)."""
    for t in tl.range(tl.program_id(0), NT, tl.num_programs(0), num_stages=NS, flatten=False, warp_specialize=True):
        a0 = tl.zeros([BN, BM], tl.float32)
        a1 = tl.zeros([BN, BM], tl.float32)
        a2 = tl.zeros([BN, BM], tl.float32)
        a3 = tl.zeros([BN, BM], tl.float32)
        for kt in range(K // 256):
            r0 = (t * (K // 64) + kt * 4) * BN
            a0 = tl.dot(w_desc.load([r0, 0]), tl.trans(x_desc.load([0, kt * 256])), a0)
            a1 = tl.dot(w_desc.load([r0 + BN, 0]), tl.trans(x_desc.load([0, kt * 256 + 64])), a1)
            a2 = tl.dot(w_desc.load([r0 + 2 * BN, 0]), tl.trans(x_desc.load([0, kt * 256 + 128])), a2)
            a3 = tl.dot(w_desc.load([r0 + 3 * BN, 0]), tl.trans(x_desc.load([0, kt * 256 + 192])), a3)
        y = ((a0 + a1) + a2) + a3
        o_desc.store([0, t * BN], tl.trans(y).to(tl.bfloat16))


class BatchedLmHead:
    """x [rows <= 32, K] bf16 times w [V, K] bf16 -> out [rows, V] bf16 (_blm4_kernel), bitwise FlashInfer's
    mm_bf16(backend="cute-dsl"); 165-174 us vs its 190-278 at 16-32 rows"""

    def __init__(self, w: torch.Tensor):
        self.V, self.K = w.shape
        self.w_raw = w
        self._xd: dict = {}

    def __call__(self, x: torch.Tensor, out: torch.Tensor, rows: int):
        from triton.tools.tensor_descriptor import TensorDescriptor
        assert rows <= 32
        bn = 64
        key = (x.data_ptr(), out.data_ptr(), rows)
        if key not in self._xd:
            w = pretile(self.w_raw, bn, 64)
            self._xd[key] = (TensorDescriptor.from_tensor(w, [bn, 64]), TensorDescriptor.from_tensor(x[:rows], [32, 64]),
                             TensorDescriptor.from_tensor(out[:rows], [32, bn]))
        wd, xd, od = self._xd[key]
        nt = triton.cdiv(self.V, bn)
        nsm = torch.cuda.get_device_properties(x.device).multi_processor_count
        _blm4_kernel[(min(nt, nsm * 2),)](wd, xd, od, nt, K=self.K, BN=bn, BM=32, NS=3, num_warps=4)
