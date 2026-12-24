"""Joint verify+canvas attention in ONE launch, optionally with the o_proj GEMM fused in.

Same semantics as attention.joint_attention_ref / attention.JointAttentionV2 (rows 0..7 causal over cache keys 0..P+j,
rows 8..23 over keys 0..P plus the 16 canvas keys; GQA q head h -> kv head h // 4).

Grid (CS = 16, 8): one thread-block cluster of 16 CTAs per q head (128 CTAs). CTA `rank` owns a contiguous range of
BN-key tiles of keys 0..P+7; rank 0 also takes the 16 canvas keys.
4 warps: warp (mt, kh) = rows [16 mt, +16) x one key half of every tile; mma.sync m16n8k16
bf16 -> fp32, online softmax in the log2 domain (scores * scale * log2 e, P rounded to bf16 for P V, row sums
of the fp32 P). K/V tiles, q and the canvas K/V arrive by TMA (128B-swizzled boxes) into an NST-stage ring; tiles of
keys < P were written by earlier passes and are requested BEFORE griddepcontrol.wait (overlapping the CCA kernel).

Reduction: the two key-half warps merge through smem; CTA o owns output columns [8 o, 8 o + 8): every CTA stages its
unnormalised (acc, m, l) owner-major and sends one bulk DSMEM copy per owner (cp.async.bulk shared::cta ->
shared::cluster, completion counted in bytes on the owner's mbarrier); owners merge the 16 partials in rank order
(deterministic) and normalise. Without OP the owner stores bf16 attention rows.

OP (fused o_proj, W = [o_proj; router-fold hi; lo] [2560, 1024]): owners all-gather their bf16 slices to every CTA of
the cluster (one bulk copy each), then each CTA computes C^T[160, 24] = W[160 rows of its slice, head columns] . attn^T
(swap-AB mma.sync, weight slice TMA'd into the idle tile ring, L2-prefetched before the PDL wait) and writes the fp32
head's partial opart[head][24][2560] straight from registers. The post-attention norm sums the 8 partials in order and
rounds to bf16 like the GEMM output (glue._fold_fc1_split_kernel).

One 16-CTA cluster per head at ~97 KB smem keeps 2 CTAs/SM possible, which the cluster scheduler uses (16-CTA clusters
at 1 CTA/SM fit only 7 at a time). Same-GPU A/B against a split + combine kernel pair: -0.07..-0.09 ms/pass with the
fused o_proj.
"""

from __future__ import annotations

import os

import torch

from . import PDL

_SRC = r"""
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <string.h>
#include <stdint.h>
#include <stdexcept>
#include <string>

#define DEVI __device__ __forceinline__
typedef __nv_bfloat16 bf16;

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void gdc_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEVI void gdc_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEVI void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
DEVI void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEVI void st_async_v2(uint32_t local_addr, uint32_t local_bar, uint32_t rank, float a, float b) {
  uint32_t ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(local_addr), "r"(rank));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(local_bar), "r"(rank));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               :: "r"(ra), "f"(a), "f"(b), "r"(rb) : "memory");
}
DEVI float ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEVI uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}

DEVI void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

// smem tiles are TMA boxes of [rows][64 bf16] (128-byte rows, 128B swizzle: 16-byte chunk c of row r sits at c ^ (r & 7);
// every box starts 1024-byte aligned). A 128-wide row is two boxes ("halves"), each `rows * 128` bytes.
// R = 8 verify + NC canvas query rows of one q head in MT m16 tiles, 2 MT warps (row tile x key half).
template <int CS, int BN, int NST, int OP, int NC>
struct Lay {
  static constexpr int R = 8 + NC, MT = (R + 15) / 16, NW = 2 * MT, NTH = 32 * NW, QROWS = 16 * MT;
  static constexpr int DS = 128 / CS;                               // output columns owned by each CTA
  static constexpr int CH = R * DS + 2 * R;                         // floats per partial message: acc [R][DS], (m, l) [R]
  static constexpr int NO = 2560 / CS;                              // OP: o_proj output columns per CTA
  static constexpr uint32_t HALF = BN * 128;                        // one 64-column half of a K or V tile
  static constexpr uint32_t STAGE = 4 * HALF;                       // K h0, K h1, V h0, V h1
  static constexpr uint32_t RING = NST * STAGE;
  static constexpr uint32_t OFF_Q = RING;                           // q: 2 halves x QROWS rows
  static constexpr uint32_t OFF_C = OFF_Q + 2 * QROWS * 128;        // canvas: K h0, K h1, V h0, V h1 x 16 rows
  static constexpr uint32_t OFF_R = OFF_C + 4 * 16 * 128;           // received partials [CS][CH]
  static constexpr uint32_t OFF_MLX = OFF_R + CS * CH * 4;          // (m, l) of the two key-half warps [2][QROWS][2]
  static constexpr uint32_t OFF_A = OFF_MLX + 2 * QROWS * 2 * 4;    // OP: gathered attention rows, owner-major [CS][R][DS]
  static constexpr uint32_t OFF_BAR = OFF_A + (OP ? CS * R * DS * 2 + 256 : 0);
  static constexpr uint32_t BYTES = OFF_BAR + (NST + 5) * 8 + 1024;  // + alignment slack
  static constexpr uint32_t RX = CS * CH * 4;                       // bytes each CTA receives in the reduction
  // ring after the key tiles: [0, CS CH 4) outgoing partials; OP: weights at OFF_W, all-gather slice at OFF_AG
  static constexpr uint32_t OFF_W = 16384;
  static constexpr uint32_t OFF_AG = OFF_W + 2 * NO * 128;
  static_assert(CS * CH * 4 <= RING && (CH * 4) % 16 == 0 && OFF_R % 1024 == 0, "layout");
  static_assert(!OP || (DS == 8 && OFF_AG + R * DS * 2 <= RING && CS * CH * 4 <= OFF_W), "OP layout");
  static_assert(BYTES <= 232448, "smem");
  static_assert(NC == 8 || NC == 16, "canvas rows");
};

// NKW keys of one tile for this warp (K rows from sK, V rows from sV; the 64-column halves `hs` bytes apart), online-
// softmax update of the warp's 16 rows over all 128 output columns. lim0/lim1: last visible key of rows g / g + 8;
// cv0/cv1 (canvas tile): rows g / g + 8 are canvas rows. The QK^T k-loop runs as two chains (one per d half).
template <int NKW, bool CANVAS, int NCK = NKW>
DEVI void tile_step(uint32_t sK, uint32_t sV, uint32_t hs, int kbase, const uint32_t (&qf)[8][4], float& m0, float& m1,
                    float& l0, float& l1, float (&acc)[16][4], int lim0, int lim1, bool cv0, bool cv1, float qk_scale,
                    int lane) {
  constexpr int NT8 = NKW / 8;
  const float NINF = -INFINITY;
  const int t = lane & 3, x7 = lane & 7;
  float s[NT8][4], s2[NT8][4];
#pragma unroll
  for (int n = 0; n < NT8; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) { s[n][e] = 0.f; s2[n][e] = 0.f; }
  // K as the col-major B operand: lane -> key row (lane & 7) + 8 ((lane >> 4) & 1), chunk +((lane >> 3) & 1)
  const uint32_t kRow = sK + ((lane & 7) + ((lane >> 4) & 1) * 8) * 128;
  const int kCh = (lane >> 3) & 1;
#pragma unroll
  for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
    for (int np = 0; np < NKW / 16; ++np) {
      uint32_t f[8];
      const uint32_t off = np * 16 * 128 + (((k4 * 2 + kCh) ^ x7) << 4);
      ldsm_x4(kRow + off, f[0], f[1], f[2], f[3]);
      ldsm_x4(kRow + hs + off, f[4], f[5], f[6], f[7]);
      mma16816(s[2 * np], qf[k4], f[0], f[1]);
      mma16816(s2[2 * np], qf[4 + k4], f[4], f[5]);
      mma16816(s[2 * np + 1], qf[k4], f[2], f[3]);
      mma16816(s2[2 * np + 1], qf[4 + k4], f[6], f[7]);
    }
  float mx0 = NINF, mx1 = NINF;
#pragma unroll
  for (int n = 0; n < NT8; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int key = kbase + n * 8 + 2 * t + (e & 1);
      bool vis;
      if (CANVAS) vis = ((e < 2) ? cv0 : cv1) && (NCK == NKW || n * 8 < NCK);      // NCK canvas keys
      else vis = key <= ((e < 2) ? lim0 : lim1);
      const float v = vis ? (s[n][e] + s2[n][e]) * qk_scale : NINF;
      s[n][e] = v;
      if (e < 2) mx0 = fmaxf(mx0, v); else mx1 = fmaxf(mx1, v);
    }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
  const float ms0 = (mn0 == NINF) ? 0.f : mn0, ms1 = (mn1 == NINF) ? 0.f : mn1;
  const float al0 = ex2(m0 - ms0), al1 = ex2(m1 - ms1);
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
  for (int n = 0; n < NT8; ++n) {
    s[n][0] = ex2(s[n][0] - ms0); s[n][1] = ex2(s[n][1] - ms0);
    s[n][2] = ex2(s[n][2] - ms1); s[n][3] = ex2(s[n][3] - ms1);
    sum0 += s[n][0] + s[n][1];
    sum1 += s[n][2] + s[n][3];
  }
  sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
  sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
  sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
  sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
  l0 = l0 * al0 + sum0;
  l1 = l1 * al1 + sum1;
#pragma unroll
  for (int j = 0; j < 16; ++j) { acc[j][0] *= al0; acc[j][1] *= al0; acc[j][2] *= al1; acc[j][3] *= al1; }
  m0 = mn0; m1 = mn1;
  // V as the row-major B operand (ldmatrix.trans): lane -> key row (lane & 7) + 8 ((lane >> 3) & 1), chunk +(lane >> 4)
  const uint32_t vRow = sV + ((lane & 7) + ((lane >> 3) & 1) * 8) * 128;
  const int vCh = lane >> 4;
#pragma unroll
  for (int j = 0; j < NKW / 16; ++j) {
    const uint32_t a[4] = {pack_bf16(s[2 * j][0], s[2 * j][1]), pack_bf16(s[2 * j][2], s[2 * j][3]),
                           pack_bf16(s[2 * j + 1][0], s[2 * j + 1][1]), pack_bf16(s[2 * j + 1][2], s[2 * j + 1][3])};
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      uint32_t f[4];
      ldsm_x4_t(vRow + (dp >> 2) * hs + j * 16 * 128 + ((((dp & 3) * 2 + vCh) ^ x7) << 4), f[0], f[1], f[2], f[3]);
      mma16816(acc[2 * dp], a, f[0], f[1]);
      mma16816(acc[2 * dp + 1], a, f[2], f[3]);
    }
  }
}

DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEVI void bulk_s2cluster(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
}
DEVI void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Grid (CS, 8): cluster = the CS split CTAs of one q head.
// early: 1 = trigger dependents before griddepcontrol.wait, 2 = after the key tiles, 3 = before the o_proj MMA (OP),
// 0 = at the end. out may be null (OP without the attention rows).
// OP: also the head's o_proj partial: opart[head][24][2560] (fp32) = attn[:, head] @ W[:, its 128 columns]^T
// (summed over the 8 heads by the consumer)
template <int CS, int BN, int NST, int OP, int NC>
__global__ void __launch_bounds__(Lay<CS, BN, NST, OP, NC>::NTH, 1)
attn_cl_kernel(const __grid_constant__ CUtensorMap tmQ, const __grid_constant__ CUtensorMap tmK,
               const __grid_constant__ CUtensorMap tmV, const __grid_constant__ CUtensorMap tmKc,
               const __grid_constant__ CUtensorMap tmVc, const __grid_constant__ CUtensorMap tmW,
               const int* __restrict__ pos, bf16* __restrict__ out,
               float qk_scale, int pre, int early, float* __restrict__ opart) {
  using L = Lay<CS, BN, NST, OP, NC>;
  constexpr int DS = L::DS, CH = L::CH, R = L::R, MT = L::MT, NTH = L::NTH, QROWS = L::QROWS;
  const float NINF = -INFINITY;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t base = (raw + 1023u) & ~1023u;
  unsigned char* smem = smem_raw + (base - raw);
  float* stg = reinterpret_cast<float*>(smem);                     // staging of outgoing partials (tile ring, after use)
  float* rbuf = reinterpret_cast<float*>(smem + L::OFF_R);
  float* mlx = reinterpret_cast<float*>(smem + L::OFF_MLX);
  const uint32_t sQ = base + L::OFF_Q, sC = base + L::OFF_C;
  const uint32_t bar0 = base + L::OFF_BAR;
  const uint32_t barQ = bar0 + NST * 8, barC = barQ + 8, barR = barC + 8, barW = barR + 8, barA = barW + 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int rank = (int)cluster_rank();
  const int h0 = blockIdx.y, kvh = h0 >> 2;      // q head, its kv head
  const int P = __ldcg(pos);                       // written by the previous pass's verifier (graph boundary)
  const int T = P + 8;
  const int nblk = (T + BN - 1) / BN;
  const int b0 = (int)((long long)rank * nblk / CS), b1 = (int)((long long)(rank + 1) * nblk / CS);
  const int nt = b1 - b0;
  if (tid == 0) {
    for (int s = 0; s < NST; ++s) mbar_init(bar0 + s * 8, 1);
    mbar_init(barQ, 1);
    mbar_init(barC, 1);
    mbar_init(barR, 1);
    if (OP) { mbar_init(barW, 1); mbar_init(barA, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(barR, L::RX);
    if (OP) {
      mbar_expect_tx(barA, CS * R * DS * 2);
      for (int b = 0; b < 2; ++b)                  // o_proj weight slice -> L2 now; -> smem once the tile ring is free
        asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global [%0, {%1, %2}];"
                     :: "l"(reinterpret_cast<uint64_t>(&tmW)), "r"(h0 * 128 + (b & 1) * 64),
                        "r"(rank * L::NO) : "memory");
    }
  }
  __syncthreads();
  auto issue = [&](int i) {                        // one thread: tile i of this CTA -> stage i % NST
    const int s = i % NST;
    const uint32_t bar = bar0 + s * 8, d = base + s * L::STAGE;
    const int key0 = (b0 + i) * BN;
    mbar_expect_tx(bar, L::STAGE);
    tma2d(d, &tmK, kvh * 128, key0, bar);
    tma2d(d + L::HALF, &tmK, kvh * 128 + 64, key0, bar);
    tma2d(d + 2 * L::HALF, &tmV, kvh * 128, key0, bar);
    tma2d(d + 3 * L::HALF, &tmV, kvh * 128 + 64, key0, bar);
  };
  const int nwin = min(nt, NST);
  int issued = 0;
  if (pre)
    while (issued < nwin && (b0 + issued + 1) * BN <= P) ++issued;   // tiles of keys < P only
  if (tid == 0)
    for (int i = 0; i < issued; ++i) issue(i);
  cluster_sync();                                  // every CTA's reduction barrier is armed before anyone pushes
  if (early == 1) gdc_launch();
  gdc_wait();
  if (tid == 0) {
    mbar_expect_tx(barQ, 2 * QROWS * 128);         // rows R .. QROWS - 1 are out of bounds: zero-filled, still counted
    tma2d(sQ, &tmQ, h0 * 128, 0, barQ);
    tma2d(sQ + QROWS * 128, &tmQ, h0 * 128 + 64, 0, barQ);
    for (int i = issued; i < nwin; ++i) issue(i);
    if (rank == 0) {
      mbar_expect_tx(barC, 4 * 16 * 128);
      tma2d(sC, &tmKc, kvh * 128, 0, barC);
      tma2d(sC + 16 * 128, &tmKc, kvh * 128 + 64, 0, barC);
      tma2d(sC + 2 * 16 * 128, &tmVc, kvh * 128, 0, barC);
      tma2d(sC + 3 * 16 * 128, &tmVc, kvh * 128 + 64, 0, barC);
    }
  }
  const int mt = warp % MT, kh = warp / MT;        // warp: rows [16 mt, +16) x keys [kh BN/2, +BN/2) of every tile
  const int g = lane >> 2, t = lane & 3;
  const int r0 = mt * 16 + g, r1 = r0 + 8;
  const int q0 = r0 % R, q1 = r1 % R;              // row within its head: 0..7 verify, then canvas
  const int lim0 = q0 < 8 ? P + q0 : P, lim1 = q1 < 8 ? P + q1 : P;
  float m0 = NINF, m1 = NINF, l0 = 0.f, l1 = 0.f;
  float acc[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;
  mbar_wait(barQ, 0);
  uint32_t qf[8][4];
  {
    const uint32_t qRow = sQ + (mt * 16 + (lane & 15)) * 128;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
      ldsm_x4(qRow + (ks >> 2) * (QROWS * 128) + ((((ks & 3) * 2 + (lane >> 4)) ^ (lane & 7)) << 4), qf[ks][0],
              qf[ks][1], qf[ks][2], qf[ks][3]);
  }
  for (int i = 0; i < nt; ++i) {
    const int s = i % NST;
    mbar_wait(bar0 + s * 8, (i / NST) & 1);
    const uint32_t sK = base + s * L::STAGE + kh * (BN / 2) * 128;
    tile_step<BN / 2, false>(sK, sK + 2 * L::HALF, L::HALF, (b0 + i) * BN + kh * (BN / 2), qf, m0, m1, l0, l1, acc,
                             lim0, lim1, false, false, qk_scale, lane);
    if (i + NST < nt) {
      __syncthreads();                             // stage s fully consumed
      if (tid == 0) issue(i + NST);
    }
  }
  if (rank == 0 && kh == 0) {
    mbar_wait(barC, 0);
    tile_step<16, true, NC>(sC, sC + 2 * 16 * 128, 16 * 128, 0, qf, m0, m1, l0, l1, acc, lim0, lim1, q0 >= 8, q1 >= 8,
                        qk_scale, lane);
  }
  if (early == 2) gdc_launch();
  // ---- merge the two key-half warps of each row tile, stage the partial owner-major in the (now idle) tile ring
  if (t == 0) {
    mlx[(kh * QROWS + r0) * 2] = m0; mlx[(kh * QROWS + r0) * 2 + 1] = l0;
    mlx[(kh * QROWS + r1) * 2] = m1; mlx[(kh * QROWS + r1) * 2 + 1] = l1;
  }
  __syncthreads();
  if (OP && tid == 0) {                // tile ring idle: o_proj weight slice into it (behind the staging)
    mbar_expect_tx(barW, 2 * L::NO * 128);
    tma2d(base + L::OFF_W, &tmW, h0 * 128, rank * L::NO, barW);
    tma2d(base + L::OFF_W + L::NO * 128, &tmW, h0 * 128 + 64, rank * L::NO, barW);
  }
  float w0, w1, L0, L1;
  {
    const float mo0 = mlx[((kh ^ 1) * QROWS + r0) * 2], lo0 = mlx[((kh ^ 1) * QROWS + r0) * 2 + 1];
    const float mo1 = mlx[((kh ^ 1) * QROWS + r1) * 2], lo1 = mlx[((kh ^ 1) * QROWS + r1) * 2 + 1];
    const float mn0 = fmaxf(m0, mo0), mn1 = fmaxf(m1, mo1);
    w0 = (m0 == NINF) ? 0.f : ex2(m0 - mn0);
    w1 = (m1 == NINF) ? 0.f : ex2(m1 - mn1);
    L0 = l0 * w0 + ((mo0 == NINF) ? 0.f : lo0 * ex2(mo0 - mn0));
    L1 = l1 * w1 + ((mo1 == NINF) ? 0.f : lo1 * ex2(mo1 - mn1));
    m0 = mn0; m1 = mn1;
  }
  {
    const bool v0 = r0 < R, v1 = r1 < R;
    if (kh == 1) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c = j * 8 + 2 * t, o = c / DS, oc = c % DS;
        if (v0) *reinterpret_cast<float2*>(stg + o * CH + r0 * DS + oc) = make_float2(acc[j][0] * w0, acc[j][1] * w0);
        if (v1) *reinterpret_cast<float2*>(stg + o * CH + r1 * DS + oc) = make_float2(acc[j][2] * w1, acc[j][3] * w1);
      }
    }
    __syncthreads();
    if (kh == 0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int c = j * 8 + 2 * t, o = c / DS, oc = c % DS;
        if (v0) {
          float2* p0 = reinterpret_cast<float2*>(stg + o * CH + r0 * DS + oc);
          const float2 v = *p0;
          *p0 = make_float2(v.x + acc[j][0] * w0, v.y + acc[j][1] * w0);
        }
        if (v1) {
          float2* p1 = reinterpret_cast<float2*>(stg + o * CH + r1 * DS + oc);
          const float2 v = *p1;
          *p1 = make_float2(v.x + acc[j][2] * w1, v.y + acc[j][3] * w1);
        }
      }
      for (int o = t; o < CS; o += 4) {
        if (v0) *reinterpret_cast<float2*>(stg + o * CH + R * DS + 2 * r0) = make_float2(m0, L0);
        if (v1) *reinterpret_cast<float2*>(stg + o * CH + R * DS + 2 * r1) = make_float2(m1, L1);
      }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");     // generic smem writes -> bulk-copy reads
  __syncthreads();
  if (tid < CS)                                    // one bulk DSMEM copy per owner: my partial -> its slot `rank`
    bulk_s2cluster(mapa(smem_u32(rbuf + rank * CH), tid), smem_u32(stg + tid * CH), CH * 4, mapa(barR, tid));
  mbar_wait_cluster(barR, 0);
  if (!OP) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // copies into me are done
  // ---- merge the CS partials of the owned columns (rank order), normalise, store bf16 (4 columns per thread)
  {
    for (int i = tid; i < R * (DS / 2); i += NTH) {
      const int r = i / (DS / 2), c2 = (i % (DS / 2)) * 2;
      float mt_ = NINF;
#pragma unroll
      for (int s = 0; s < CS; ++s) mt_ = fmaxf(mt_, rbuf[s * CH + R * DS + 2 * r]);
      float Ls = 0.f, A0 = 0.f, A1 = 0.f;
#pragma unroll
      for (int s = 0; s < CS; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(rbuf + s * CH + R * DS + 2 * r);
        const float w = (ml.x == NINF) ? 0.f : ex2(ml.x - mt_);
        Ls += ml.y * w;
        const float2 v = *reinterpret_cast<const float2*>(rbuf + s * CH + r * DS + c2);
        A0 += v.x * w;
        A1 += v.y * w;
      }
      const uint32_t ov = pack_bf16(A0 / Ls, A1 / Ls);
      if (out) *reinterpret_cast<uint32_t*>(out + ((size_t)(r % R) * 8 + h0 + r / R) * 128 + rank * DS + c2) = ov;
      if (OP) *reinterpret_cast<uint32_t*>(smem + L::OFF_AG + (r * DS + c2) * 2) = ov;
    }
  }
  if (OP) {
    // ---- all-gather the bf16 attention rows of this head (each owner -> every CTA's slot `rank`), then the
    // o_proj slice: C[24, NO] = A[24, 128] W_slice^T, A owner-major [o][R][8] (8x8 blocks = 8 consecutive 16-B rows)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (tid < CS)
      bulk_s2cluster(mapa(base + L::OFF_A + rank * R * DS * 2, tid), base + L::OFF_AG, R * DS * 2, mapa(barA, tid));
    mbar_wait_cluster(barA, 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");          // copies into me are done
    mbar_wait(barW, 0);
    if (early == 3) gdc_launch();
    // swap-AB: C^T[NO, 24] = W_slice[NO, 128] . A^T; W rows are the MMA's M (NO / 16 m16 tiles split over the
    // warps), the R attention rows are N8 n8 tiles. Fragments one k-step ahead, two accumulator chains (k parity).
    constexpr int NMT = L::NO / 16, NW = L::NW, MW = (NMT + NW - 1) / NW;
    const int m_lo = warp * NMT / NW, m_hi = (warp + 1) * NMT / NW;
    const uint32_t aW = base + L::OFF_W + (m_lo * 16 + (lane & 15)) * 128;
    const int aCh = lane >> 4, x7 = lane & 7;
    const uint32_t bA = base + L::OFF_A + ((lane & 7) + ((lane >> 4) & 1) * 8) * 16 + ((lane >> 3) & 1) * R * DS * 2;
    const uint32_t bA2 = base + L::OFF_A + (16 + (lane & 7)) * 16 + ((lane >> 3) & 1) * R * DS * 2;
    constexpr int N8 = R / 8;
    float cc[2][MW][N8][4];
#pragma unroll
    for (int a_ = 0; a_ < 2; ++a_)
#pragma unroll
      for (int mi = 0; mi < MW; ++mi)
#pragma unroll
        for (int n = 0; n < N8; ++n)
#pragma unroll
          for (int e = 0; e < 4; ++e) cc[a_][mi][n][e] = 0.f;
    uint32_t fb[2][6], fa[2][MW][4];
    auto ldf = [&](int ks, uint32_t (&b)[6], uint32_t (&a)[MW][4]) {
      const uint32_t ob = (2 * ks) * R * DS * 2;
      ldsm_x4(bA + ob, b[0], b[1], b[2], b[3]);
      if (N8 > 2) ldsm_x2(bA2 + ob, b[4], b[5]);
      const uint32_t oa = (ks >> 2) * (L::NO * 128) + ((((ks & 3) * 2 + aCh) ^ x7) << 4);
#pragma unroll
      for (int mi = 0; mi < MW; ++mi)
        if (m_lo + mi < m_hi) ldsm_x4(aW + mi * 16 * 128 + oa, a[mi][0], a[mi][1], a[mi][2], a[mi][3]);
    };
    ldf(0, fb[0], fa[0]);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      if (ks + 1 < 8) ldf(ks + 1, fb[(ks + 1) & 1], fa[(ks + 1) & 1]);
      const uint32_t (&b)[6] = fb[ks & 1];
#pragma unroll
      for (int mi = 0; mi < MW; ++mi)
        if (m_lo + mi < m_hi) {
          mma16816(cc[ks & 1][mi][0], fa[ks & 1][mi], b[0], b[1]);
          mma16816(cc[ks & 1][mi][1], fa[ks & 1][mi], b[2], b[3]);
          if constexpr (N8 > 2) mma16816(cc[ks & 1][mi][2], fa[ks & 1][mi], b[4], b[5]);
        }
    }
    // the fp32 sums stored straight from registers: no smem staging, proxy fence, CTA barrier or TMA store +
    // completion wait before the CTA can retire (the dependent waits for grid completion either way)
    float* og = opart + (size_t)h0 * R * 2560 + rank * L::NO;
#pragma unroll
    for (int mi = 0; mi < MW; ++mi)
      if (m_lo + mi < m_hi) {
        const int col = (m_lo + mi) * 16 + g;
#pragma unroll
        for (int n = 0; n < N8; ++n) {
          const int row = n * 8 + 2 * t;
          og[row * 2560 + col] = cc[0][mi][n][0] + cc[1][mi][n][0];
          og[(row + 1) * 2560 + col] = cc[0][mi][n][1] + cc[1][mi][n][1];
          og[row * 2560 + col + 8] = cc[0][mi][n][2] + cc[1][mi][n][2];
          og[(row + 1) * 2560 + col + 8] = cc[0][mi][n][3] + cc[1][mi][n][3];
        }
      }
  }
  if (early == 0 || (early == 3 && !OP)) gdc_launch();
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");     // all copies out of my smem are done
}

// ---- host
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

// 2D bf16 tensor [rows, cols] (row stride `ld` elements) -> TMA map with box [box_rows, 64], 128B swizzle; the 128-byte
// CUtensorMap is written to host memory at `dst`
void make_tmap(int64_t dst, int64_t ptr, int64_t rows, int64_t cols, int64_t ld, int64_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", reinterpret_cast<void**>(&g_encode), cudaEnableDefault, &q)
        != cudaSuccess || q != cudaDriverEntryPointSuccess)
      throw std::runtime_error("attn_cl: cuTensorMapEncodeTiled not found");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)ld * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, reinterpret_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("attn_cl: cuTensorMapEncodeTiled failed " + std::to_string((int)r));
  memcpy(reinterpret_cast<void*>(dst), &m, sizeof(m));
}

template <int CS, int BN, int NST, int OP, int NC>
static cudaLaunchConfig_t make_cfg(cudaLaunchAttribute* attrs, bool pdl, int64_t stream) {
  using L = Lay<CS, BN, NST, OP, NC>;
  auto kern = attn_cl_kernel<CS, BN, NST, OP, NC>;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::BYTES) != cudaSuccess)
      throw std::runtime_error("attn_cl: smem attribute");
    if (CS > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess)
      throw std::runtime_error("attn_cl: non-portable cluster attribute");
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, 8, 1);
  cfg.blockDim = dim3(L::NTH, 1, 1);
  cfg.dynamicSmemBytes = L::BYTES;
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = CS; attrs[1].val.clusterDim.y = 1; attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  return cfg;
}

template <int CS, int BN, int NST, int OP, int NC>
static void launch_t(const CUtensorMap& mq, const CUtensorMap& mk, const CUtensorMap& mv, const CUtensorMap& mkc,
                     const CUtensorMap& mvc, const CUtensorMap& mw, int64_t pos, int64_t out,
                     double scale, bool pre, int64_t early, bool pdl, int64_t stream, int64_t opart) {
  cudaLaunchAttribute attrs[2];
  cudaLaunchConfig_t cfg = make_cfg<CS, BN, NST, OP, NC>(attrs, pdl, stream);
  cudaError_t e = cudaLaunchKernelEx(&cfg, attn_cl_kernel<CS, BN, NST, OP, NC>, mq, mk, mv, mkc, mvc, mw,
                                     reinterpret_cast<const int*>(pos), reinterpret_cast<bf16*>(out),
                                     (float)scale, (int)pre, (int)early,
                                     reinterpret_cast<float*>(opart));
  if (e != cudaSuccess) throw std::runtime_error(std::string("attn_cl launch: ") + cudaGetErrorString(e));
}

#define CFG(CS, BN, NST, OP, NC) \
  if (cs == CS && bn == BN && nst == NST && (tw != 0) == OP) { \
    launch_t<CS, BN, NST, OP, NC>(mq, mk, mv, mkc, mvc, mw, pos, out, scale, pre, early, pdl, stream, opart); \
    return; }

// tq..tw: host addresses of 128-byte tensor maps from make_tmap (tw = 0: no o_proj)
void attn_cl(int64_t tq, int64_t tk, int64_t tv, int64_t tkc, int64_t tvc, int64_t tw, int64_t pos,
             int64_t out, double scale, int64_t cs, int64_t bn, int64_t nst, bool pre, int64_t early,
             bool pdl, int64_t stream, int64_t opart) {
  CUtensorMap mq, mk, mv, mkc, mvc, mw;
  memcpy(&mw, reinterpret_cast<const void*>(tw ? tw : tq), sizeof(CUtensorMap));
  memcpy(&mq, reinterpret_cast<const void*>(tq), sizeof(CUtensorMap));
  memcpy(&mk, reinterpret_cast<const void*>(tk), sizeof(CUtensorMap));
  memcpy(&mv, reinterpret_cast<const void*>(tv), sizeof(CUtensorMap));
  memcpy(&mkc, reinterpret_cast<const void*>(tkc), sizeof(CUtensorMap));
  memcpy(&mvc, reinterpret_cast<const void*>(tvc), sizeof(CUtensorMap));
  CONFIGS
  throw std::runtime_error("attn_cl: config not compiled");
}
"""

# (CS, BN, NST, OP); OP = with the fused o_proj. (BN = 32 with 4 stages measured: -0.02 at 2k, +0.05..0.10 ms/pass
# at 4k-8k vs BN = 64; dropped to keep the build short)
CONFIGS = [(16, 64, 2, 0), (16, 64, 2, 1)]

_mods: dict = {}


def _load(nc: int = 16):
    """Build (once per canvas length) and return the extension"""
    _mod = _mods.get(nc)
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        src = _SRC.replace("CONFIGS", "\n  ".join("CFG(%d, %d, %d, %d, %d)" % (*c, nc) for c in CONFIGS))
        decl = ("void attn_cl(int64_t q, int64_t k, int64_t v, int64_t kc, int64_t vc, int64_t w, int64_t pos, "
                "int64_t out, double scale, int64_t cs, int64_t bn, int64_t nst, bool pre, int64_t early, bool pdl, "
                "int64_t stream, int64_t opart);\n"
                "void make_tmap(int64_t dst, int64_t ptr, int64_t rows, int64_t cols, int64_t ld, int64_t box_rows);")
        old = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0"
        try:
            _mod = _mods[nc] = load_inline("zaya_attn_cluster" + (f"_c{nc}" if nc != 16 else ""), cpp_sources=decl, cuda_sources=src,
                               functions=["attn_cl", "make_tmap"], extra_cuda_cflags=["-O3", "-lineinfo"])
        finally:
            if old is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = old
    return _mod


class JointAttentionCL:
    """Cluster split-K joint attention, one launch. Same interface as attention.JointAttention, one q head per CTA. TMA
    maps are cached per tensor address (the engine's q / kc / vc / per-layer caches are static)."""
    cs, bn, nst = 16, 64, 2       # CTAs per head, keys per tile, tile ring stages
    ngroups = 8                   # o_proj partials (one per q head)

    def __init__(self, nc: int = 16):
        self.nc, self.nr = nc, 8 + nc         # canvas rows, rows of a pass
        self.qk_scale = 128 ** -0.5 * 1.4426950408889634
        self._maps: dict = {}
        self._m = _load(nc)

    def _tmap(self, t, rows, cols, box_rows):
        key = (t.data_ptr(), rows, cols, box_rows)
        m = self._maps.get(key)
        if m is None:
            m = torch.empty(128, dtype=torch.uint8)
            self._m.make_tmap(m.data_ptr(), t.data_ptr(), rows, cols, cols, box_rows)
            self._maps[key] = m
        return m.data_ptr()

    def __call__(self, q, k_cache, v_cache, kc, vc, pos, out, w=None, opart=None):
        """w [2560, 1024] bf16 (o_proj + fold rows) and opart [8, rows, 2560] fp32: also write the o_proj partial of each
        head (opart.sum(0) = attn @ w^T up to fp32 summation order). out may then be None (no attention rows)."""
        for t in (q, k_cache, v_cache, kc, vc) + (() if out is None else (out,)):
            assert t.is_contiguous() and t.dtype == torch.bfloat16
        nr, nc = self.nr, self.nc
        assert q.shape == (nr, 8, 128) and k_cache.shape[1:] == (2, 128) and kc.shape == (nc, 2, 128)
        S = k_cache.shape[0]
        tw = 0
        if w is not None:
            assert w.shape == (2560, 1024) and w.is_contiguous() and w.dtype == torch.bfloat16
            assert opart.shape == (8, nr, 2560) and opart.dtype == torch.float32 and opart.is_contiguous()
            tw = self._tmap(w, 2560, 1024, 2560 // self.cs)
        # pre = True: P and the K/V tiles of keys < P are read before the PDL wait (written by earlier passes; only safe
        # while a graph replay boundary separates passes); early = 2: dependents released after the key tiles
        self._m.attn_cl(self._tmap(q, nr, 1024, (nr + 15) // 16 * 16), self._tmap(k_cache, S, 256, self.bn),
                        self._tmap(v_cache, S, 256, self.bn), self._tmap(kc, nc, 256, 16), self._tmap(vc, nc, 256, 16),
                        tw, pos.data_ptr(), 0 if out is None else out.data_ptr(), self.qk_scale, self.cs, self.bn,
                        self.nst, True, 2, PDL, torch.cuda.current_stream().cuda_stream,
                        0 if w is None else opart.data_ptr())
