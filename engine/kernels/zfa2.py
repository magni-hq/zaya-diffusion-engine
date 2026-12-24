"""FlashInfer's FA2 single prefill (causal, bf16, head dim 128, GQA) with a different CTA schedule, same per-row math.

The Prefiller's causal attention for small chunks (n * kv < 33.5M, prefill.py: up to ~5.8k tokens, plus
short tail chunks of long prompts) runs flashinfer.single_prefill_with_kv_cache's FA2 kernel: CTA_TILE_Q = 128 packed
(token, head) rows, NUM_MMA_KV = 4 (64-key tiles), 4 warps along q, grid (ceil(4 n / 128), 1, 2 kv heads), dispatched
in blockIdx.x order. Under the causal mask tile x costs ~(x + 1) key tiles, so the longest CTAs are dispatched last:
above one wave (2 CTAs per SM: ~4.7k tokens) the last ones start late, below it the makespan is the longest CTA.

This module compiles flashinfer's own device function (SinglePrefillWithKVCacheDevice, same headers, same nvcc flags
as the FA2 JIT module) under a different __global__ wrapper:
  rev       the q tile index reversed (bx = gridDim.x - 1 - blockIdx.x): longest tiles dispatched first
  cta 64    CTA_TILE_Q = 64 (16 rows per warp, NUM_MMA_Q = 1) with the SAME NUM_MMA_KV = 4 (flashinfer would pick 8
            for 64-row tiles, which changes the online-softmax tile and so the rounding): twice the CTAs, half the
            work per CTA per key tile
Per row the work is unchanged: the same 64-key tiles from key 0 in the same order, the same m16n8k16 MMA chains over
the head dim and the keys of a tile, the same per-thread row-sum columns, the same mask expression; a CTA only covers
fewer / other rows (extra fully masked key tiles of a shorter CTA are exact no-ops: m unchanged, p = 0). Used only
where flashinfer would not split the keys (num_chunks <= 1, decided from the original kernel's occupancy).
"""

from __future__ import annotations


import os

import torch

_SRC = r"""
#include <flashinfer/attention/prefill.cuh>
#include "single_prefill_config.inc"
#include "tvm_ffi_utils.h"

using namespace flashinfer;

namespace zfa2 {

using ZVariant = DefaultAttention</*use_custom_mask=*/false, USE_SLIDING_WINDOW, USE_LOGITS_SOFT_CAP,
                                  POS_ENCODING_MODE == PosEncodingMode::kALiBi>;

template <MaskMode MASK_MODE, uint32_t CTA_TILE_Q, uint32_t NUM_MMA_KV>
using ZTraits = KernelTraits<MASK_MODE, CTA_TILE_Q, (CTA_TILE_Q > 64 ? 2u : 1u), NUM_MMA_KV, HEAD_DIM_QK / 16,
                             HEAD_DIM_VO / 16, 4, 1, POS_ENCODING_MODE, DTypeQ, DTypeKV, DTypeO, float, int32_t,
                             ZVariant, kPrefillLauncherRepacksFp4, USE_TOKEN_HEAD_SF>;

template <typename KTraits, bool REV>
__global__ __launch_bounds__(KTraits::NUM_THREADS) void ZSinglePrefillKernel(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  using SmemStorage =
      std::conditional_t<KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT, typename KTraits::SharedStoragePaged,
                         typename KTraits::SharedStorage>;
  auto& smem_storage = reinterpret_cast<SmemStorage&>(smem);
  const uint32_t bx = REV ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
  SinglePrefillWithKVCacheDevice<KTraits>(params, smem_storage, threadIdx, bx, blockIdx.y, blockIdx.z, gridDim.y,
                                          gridDim.z);
}

template <typename KTraits, bool REV>
size_t smem_bytes() {
  using SmemStorage =
      std::conditional_t<KTraits::USE_SINGLE_PREFILL_SOFTMAX_VO_SPLIT, typename KTraits::SharedStoragePaged,
                         typename KTraits::SharedStorage>;
  return sizeof(SmemStorage);
}

template <MaskMode MM, uint32_t CTQ, uint32_t NKV, bool REV>
cudaError_t launch(Params params, uint32_t nch, DTypeO* tmp, cudaStream_t stream) {
  using KTraits = ZTraits<MM, CTQ, NKV>;
  if constexpr (KTraits::IsInvalid()) {
    return cudaErrorInvalidConfiguration;
  } else {
    auto kernel = ZSinglePrefillKernel<KTraits, REV>;
    const size_t smem = smem_bytes<KTraits, REV>();
    static bool attr = false;
    if (!attr) {
      cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (e != cudaSuccess) return e;
      attr = true;
    }
    const uint32_t group = params.num_qo_heads / params.num_kv_heads;
    dim3 nthrs(32, KTraits::NUM_WARPS_Q, KTraits::NUM_WARPS_KV);
    if (nch <= 1) {
      params.partition_kv = false;
      void* args[] = {(void*)&params};
      dim3 nblks(ceil_div(params.qo_len * group, CTQ), 1, params.num_kv_heads);
      return cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem, stream);
    }
    // flashinfer's key split (SinglePrefillWithKVCacheDispatched): partial O / lse per chunk in tmp, then MergeStates
    params.partition_kv = true;
    float* tmp_lse = (float*)(tmp + nch * params.qo_len * params.num_qo_heads * HEAD_DIM_VO);
    DTypeO* o = params.o;
    params.o = tmp;
    params.lse = tmp_lse;
    void* args[] = {(void*)&params};
    dim3 nblks(ceil_div(params.qo_len * group, CTQ), nch, params.num_kv_heads);
    cudaError_t e = cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem, stream);
    if (e != cudaSuccess) return e;
    return MergeStates(tmp, tmp_lse, o, (float*)nullptr, nch, params.qo_len, params.num_qo_heads, HEAD_DIM_VO,
                       stream);
  }
}

}  // namespace zfa2

// q [n, Hq, D], k / v [kv, Hkv, D] (NHD), o [n, Hq, D]; cfg: 0 = 128 rows (flashinfer's kernel), 1 = 128 reversed,
// 2 = 64 rows, 3 = 64 rows reversed. Causal (bottom-right aligned), no lse. nch: flashinfer's key chunk count for this
// shape (<= 1: no split; else partial states in tmp + MergeStates, as flashinfer).
void zrun(ffi::TensorView q, ffi::TensorView k, ffi::TensorView v, ffi::TensorView tmp, ffi::TensorView o,
          double sm_scale, int64_t cfg, int64_t nch) {
  Params params;
  memset((void*)&params, 0, sizeof(params));
  params.q = static_cast<DTypeQ*>(q.data_ptr());
  params.k = static_cast<DTypeKV*>(k.data_ptr());
  params.v = static_cast<DTypeKV*>(v.data_ptr());
  params.o = static_cast<DTypeO*>(o.data_ptr());
  params.lse = nullptr;
  params.num_qo_heads = q.size(1);
  params.num_kv_heads = k.size(1);
  params.group_size = uint_fastdiv(params.num_qo_heads / params.num_kv_heads);
  params.qo_len = q.size(0);
  params.kv_len = k.size(0);
  params.q_stride_n = q.stride(0);
  params.q_stride_h = q.stride(1);
  params.k_stride_n = k.stride(0);
  params.k_stride_h = k.stride(1);
  params.v_stride_n = v.stride(0);
  params.v_stride_h = v.stride(1);
  params.window_left = -1;
  params.partition_kv = false;
  params.maybe_custom_mask = nullptr;
  params.maybe_alibi_slopes = nullptr;
  params.logits_soft_cap = 0.0;
  params.sm_scale = sm_scale;
  params.rope_rcp_scale = 1.0;
  params.rope_rcp_theta = 1e-4;
  ffi::CUDADeviceGuard device_guard(q.device().device_id);
  const cudaStream_t stream = get_stream(q.device());
  cudaError_t st;
  DTypeO* tp = static_cast<DTypeO*>(tmp.data_ptr());
  const uint32_t nc = static_cast<uint32_t>(nch);
  switch (cfg) {
    case 0: st = zfa2::launch<MaskMode::kCausal, 128, 4, false>(params, nc, tp, stream); break;
    case 1: st = zfa2::launch<MaskMode::kCausal, 128, 4, true>(params, nc, tp, stream); break;
    case 2: st = zfa2::launch<MaskMode::kCausal, 64, 4, false>(params, nc, tp, stream); break;
    default: st = zfa2::launch<MaskMode::kCausal, 64, 4, true>(params, nc, tp, stream); break;
  }
  TVM_FFI_ICHECK(st == cudaSuccess) << "zfa2 launch failed: " << cudaGetErrorString(st);
}

// CTAs per SM of flashinfer's causal 128-row kernel (decides its key split: SinglePrefillWithKVCacheDispatched)
int64_t orig_blocks_per_sm() {
  using KTraits = zfa2::ZTraits<MaskMode::kCausal, 128, 4>;
  auto kernel = zfa2::ZSinglePrefillKernel<KTraits, false>;
  const size_t smem = zfa2::smem_bytes<KTraits, false>();
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  int nb = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, KTraits::NUM_THREADS, smem);
  return nb;
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run, zrun);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(orig_blocks_per_sm, orig_blocks_per_sm);
"""

_CFG = {"128": 0, "rev": 1, "64": 2, "64rev": 3}


def build(fi_args: tuple):
    """Compile (JIT, cached by flashinfer) next to the FA2 module generated for fi_args (the arguments of
    flashinfer.prefill.get_single_prefill_module, backend first): same config header, same nvcc flags."""
    import shutil

    import flashinfer.jit.attention.modules as M
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import gen_jit_spec
    spec0 = M.gen_single_prefill_module(*fi_args)        # writes the FA2 module's generated sources
    src_dir = jit_env.FLASHINFER_GEN_SRC_DIR / spec0.name
    name = "zaya_zfa2_" + spec0.name
    gdir = jit_env.FLASHINFER_GEN_SRC_DIR / name
    os.makedirs(gdir, exist_ok=True)
    shutil.copyfile(src_dir / "single_prefill_config.inc", gdir / "single_prefill_config.inc")
    cu = gdir / "zfa2.cu"
    if not cu.exists() or cu.read_text() != _SRC:
        cu.write_text(_SRC)
    dt_kv = fi_args[2]
    spec = gen_jit_spec(name, [cu], extra_cuda_cflags=M._fa2_prefill_head_dim_nvcc_flags(fi_args[4], fi_args[5], dt_kv))
    return spec.build_and_load()


class ZFA2:
    """Causal FA2 prefill with the CTA schedule `cfg` ("rev", "64", "64rev"; "128" = flashinfer's own kernel)."""

    def __init__(self, fi_args: tuple, cfg: str, device):
        self.mod = build(fi_args)
        self.split = cfg.endswith("+s")         # also flashinfer's key-split shapes (partial states + MergeStates)
        self.cfg = _CFG[cfg.removesuffix("+s")]
        self.nsm = torch.cuda.get_device_properties(device).multi_processor_count
        self.bps = int(self.mod.orig_blocks_per_sm())
        self._plans: dict = {}

    def chunks(self, n: int, kv: int, heads_q: int, heads_kv: int) -> int:
        """flashinfer's own dispatch for this shape: -1 if it is not the 128-row tile, else its key chunk count
        (SinglePrefillWithKVCacheDispatched; <= 1: no split)"""
        g = heads_q // heads_kv
        if n * g <= 64:                     # FA2DetermineCtaTileQ: 128 rows only above 64 packed rows
            return -1
        ntq = -(-(n * g) // 128)
        mkc = (self.bps * self.nsm) // (heads_kv * ntq)
        if mkc > 0:
            chunk = max(-(-kv // mkc), 256)
            return -(-kv // chunk)
        return 0

    def usable(self, n: int, kv: int, heads_q: int, heads_kv: int) -> bool:
        nc = self.chunks(n, kv, heads_q, heads_kv)
        # split shapes only for whole prompts (kv <= 2 n): 300-2.4k tokens -5..-25%; a short tail chunk over many
        # keys (1240 x 17624) is 6% slower with 64-row tiles
        return nc >= 0 and (nc <= 1 or (self.split and kv <= 2 * n))

    def plan(self, n: int, kv: int, heads_q: int, heads_kv: int):
        """key chunk count to pass to run() for this shape (memoized: host time per call), None = not usable"""
        key = (n, kv, heads_q, heads_kv)
        r = self._plans.get(key, -1)
        if r == -1:
            r = max(self.chunks(*key), 0) if self.usable(*key) else None
            if len(self._plans) >= 4096:
                self._plans.clear()
            self._plans[key] = r
        return r

    def __call__(self, q, k, v, out, sm_scale: float, tmp=None):
        nc = self.plan(q.shape[0], k.shape[0], q.shape[1], k.shape[1])
        assert nc is not None and (nc <= 1 or tmp is not None)
        self.mod.run(q, k, v, tmp if tmp is not None else out, out, float(sm_scale), self.cfg, nc)
        return out


def fa2_args(q, k, v):
    """get_single_prefill_module arguments of flashinfer.single_prefill_with_kv_cache for these tensors"""
    import flashinfer.prefill as FP
    backend = FP.determine_attention_backend(q.device, FP.PosEncodingMode.NONE.value, False, False, q.dtype, k.dtype,
                                             head_dim_qk=q.shape[-1], head_dim_vo=v.shape[-1])
    return (backend, q.dtype, k.dtype, q.dtype, q.shape[-1], v.shape[-1], FP.PosEncodingMode.NONE.value, False, False,
            False, False)
