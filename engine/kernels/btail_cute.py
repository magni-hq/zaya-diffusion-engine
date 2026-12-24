# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's flipped Markov step kernel (Apache-2.0, vllm.models.zaya...cutedsl_fp8_markov) reading its base logits through
a row table: row tab[step][request] of the base tensor instead of request * stride + step * stride. The draft head can then
run on all canvas rows before the acceptance walk has fixed which 7 of them a request's chain reads.

The table is int32 [7][tb], tab_off uint16 elements into the base tensor; base strides are passed as (V, 2 * tb)."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint16
from vllm.models.zaya.nvidia.specialized_decode.sampling import cutedsl_fp8_markov as cm


@cm.asm(Int32, pure=False)
def _load_i32(ptr):
    return "ld.global.ca.s32 $0, [$1];", "=r,l", (ptr.toint(),)


def table_kernel(tab_off: int):
    class TableKernel(cm.Fp8MarkovTcgen05FlippedExactGridKernel):
        @cute.jit
        def stage_base_swizzled(self, base_iter, base_smem_ptr, req_base: Int32, blk_reqs: Int32, base_stride0: Int64,
                                step_base_off: Int64, first: Int32, vocab: Int32, full_aligned, tid: Int32):
            NC = self.n_chunks
            c = tid & Int32(NC - 1)
            r0 = tid >> Int32(3 if NC == 8 else 4)
            r_stride = self.threads // NC
            n_r = max(1, self.m_tile // r_stride)
            for s in cutlass.range_constexpr(n_r):
                r = Int32(s * r_stride) + r0
                if r < blk_reqs:
                    sw_c = c ^ (r & Int32(7))
                    row = _load_i32(base_iter + Int64(tab_off) + step_base_off + Int64(Int32(2) * (req_base + r)))
                    b_row = base_iter + Int64(row) * base_stride0
                    dst = base_smem_ptr + (r * Int32(NC) + sw_c) * Int32(8)
                    if full_aligned:
                        cm.copy_g2s_evict_first(dst, b_row + Int64(first + c * Int32(8)))
                    else:
                        for e in cutlass.range_constexpr(8):
                            v = first + c * Int32(8) + Int32(e)
                            val = Uint16(0)
                            if v < vocab:
                                val = cm.load_u16_evict_first(b_row + Int64(v))
                            cm.st_shared_u16(dst + Int32(e), val)

    return TableKernel
