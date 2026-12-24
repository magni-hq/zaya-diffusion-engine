"""Noise of the Markov draft chain's Gumbel-max, shared by the single-request chains (draft.py) and the batched
chain (batched.py), switch ZAYA_DRAFT_NOISE:

  philox  (old) ln E with E = -ln(u), u = max(tl.rand(seed, step * V + v), 1e-20) (10-round Philox per entry)
  murmur  (default) ln E with E = -ln(1 - w), w = (h + 1/2) 2^-32, h = MurmurHash3_x86_32 of the 16-byte message
          (seed lo, seed hi, step, v) (little-endian 32-bit words) with hash seed _DOMAIN. The same hash vLLM uses
          for its draft noise (vllm/v1/worker/gpu/sample/gumbel.py: murmur3_hash32 / murmur3_uniform32 with
          log1p for the winning tail); here the per-(request, step) prefix (3 of the 4 block rounds) is computed
          once per row, so an entry costs one block round + the finalizer (~15 integer ops instead of Philox's ~60).

The draft token is argmax_v(l_v / T - ln E_v) (exponential race = Gumbel-max with g = -ln E). The draft noise is
only the proposal's randomness: the verifier draws its own noise from Philox key domains seed + 2^40 / 2^41
(verify.py _KEY_RESID / _KEY_ETA; draft seeds stay < 2^40), so the two are never coupled and the verifier's
sampling is unchanged. E's winning tail (E -> 0, w -> 0) keeps 2^-32 resolution (log1p series below 2^-6), the
philox variant's winning tail (u -> 1) has fp32's 2^-24, which measurably under-samples tokens with p < ~1e-6.
"""

from __future__ import annotations

import os

import numpy as np
import triton
import triton.language as tl

NOISE_IDS = {"philox": 0, "murmur": 1}
_DOMAIN = tl.constexpr(0x5A3D7C11)      # murmur3 seed of the draft noise (any constant: its own key domain)
DOMAIN = 0x5A3D7C11


def noise_id() -> int:
    """ZAYA_DRAFT_NOISE (default murmur) -> constexpr NOISE id of the kernels."""
    return NOISE_IDS[os.environ.get("ZAYA_DRAFT_NOISE", "murmur").strip().lower()]


@triton.jit
def _rotl32(x, s: tl.constexpr):
    return (x << s) | (x >> (32 - s))


@triton.jit
def _mm3_round(h, k):
    k = k * 0xCC9E2D51
    k = _rotl32(k, 15)
    k = k * 0x1B873593
    h = h ^ k
    h = _rotl32(h, 13)
    return h * 5 + 0xE6546B64


@triton.jit
def _mm3_fmix(h):
    h = h ^ (h >> 16)
    h = h * 0x85EBCA6B
    h = h ^ (h >> 13)
    h = h * 0xC2B2AE35
    return h ^ (h >> 16)


@triton.jit
def draft_key(seed, step):
    """Per-(request, step) murmur3 prefix (uint32, shape of seed): rounds over seed lo, seed hi, step."""
    s = seed.to(tl.int64)
    h = (s ^ s).to(tl.uint32) ^ _DOMAIN
    h = _mm3_round(h, (s & 0xFFFFFFFF).to(tl.uint32))
    h = _mm3_round(h, ((s >> 32) & 0xFFFFFFFF).to(tl.uint32))
    h = _mm3_round(h, (s * 0 + step).to(tl.uint32))
    return h


@triton.jit
def draft_hash(key, idx):
    """MurmurHash3_x86_32 of (seed lo, seed hi, step, idx) given key = draft_key(seed, step)."""
    return _mm3_fmix(_mm3_round(key, idx.to(tl.uint32)) ^ 16)


@triton.jit
def _lg2(x):
    """MUFU log2 (lg2.approx.ftz: abs error ~2^-22; tl.log compiles to a ~20-instruction accurate logf)"""
    return tl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True,
                                     pack=1)


@triton.jit
def draft_lnexp_h(h):
    """ln E, E = -ln(1 - w) ~ Exp(1), w = (h + 1/2) 2^-32 in (0, 1)."""
    w = h.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    # 1 - w from the integer (~h + 1/2) 2^-32: full relative precision also in the losing tail (w -> 1)
    w1 = (h ^ 0xFFFFFFFF).to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    # E2 = E / ln 2 = -log2(1 - w): series for w < 2^-6 (relative error < 2e-8: the winning tail keeps w's 2^-32
    # resolution), else -lg2(1 - w) (lg2.approx, relative error in E < 1e-5 at w = 2^-6, smaller above).
    # ln E = ln 2 * log2(E2) + ln(ln 2).
    ser = w * (1.4426950408889634 + w * (0.7213475204444817 + w * (0.48089834696298783 + w * 0.36067376022224085)))
    return _lg2(tl.where(w < 0.015625, ser, -_lg2(w1))) * 0.6931471805599453 - 0.36651292058166435


@triton.jit
def draft_lnexp(key, seed, step, V, idx, NOISE: tl.constexpr):
    """ln E of entry idx of the chain step `step` (natural units; Gumbel term g = -ln E). key = draft_key(seed, step)
    (murmur; unused for philox), seed int64 (philox; unused for murmur)."""
    if NOISE == 1:
        r = draft_lnexp_h(draft_hash(key, idx))
    else:
        u = tl.maximum(tl.rand(seed, step * V + idx), 1e-20)
        r = tl.log(-tl.log(u))
    return r


# ------------------------------------------------------------------------------- test kernels (noise_check.py)
@triton.jit
def _noise_test_hash_kernel(h_ptr, w_ptr, e_ptr, seed_ptr, step, V, BV: tl.constexpr):
    idx = tl.program_id(0) * BV + tl.arange(0, BV)
    m = idx < V
    h = draft_hash(draft_key(tl.load(seed_ptr), step), idx)
    tl.store(h_ptr + idx, h.to(tl.int64), mask=m)
    tl.store(e_ptr + idx, draft_lnexp_h(h), mask=m)
    tl.store(w_ptr + idx, h.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10, mask=m)


@triton.jit
def _noise_test_gmax_kernel(l_ptr, out_ptr, V, seed0, step, NOISE: tl.constexpr, BV: tl.constexpr):
    """one Gumbel-max draw argmax_v(l_v - ln E_v) per program, seed = seed0 + program id"""
    pid = tl.program_id(0)
    seed = (seed0 + pid).to(tl.int64)
    hk = draft_key(seed, step)
    best = tl.full([], float("-inf"), tl.float32)
    bi = tl.full([], 0, tl.int32)
    for t in range(0, V, BV):
        idx = t + tl.arange(0, BV)
        m = idx < V
        lv = tl.load(l_ptr + idx, mask=m, other=float("-inf"))
        sc = tl.where(m, lv - draft_lnexp(hk, seed, step, V, idx, NOISE), float("-inf"))
        tm = tl.max(sc, 0)
        ti = tl.min(tl.where(sc == tm, idx, 2147483647), 0)
        upd = tm > best
        bi = tl.where(upd, ti, bi)
        best = tl.where(upd, tm, best)
    tl.store(out_ptr + pid, bi)


# ------------------------------------------------------------------------------------------- host reference
_M32 = 0xFFFFFFFF


def _np_rotl(x, s):
    return ((x << np.uint64(s)) | (x >> np.uint64(32 - s))) & np.uint64(_M32)


def _np_round(h, k):
    k = (k * np.uint64(0xCC9E2D51)) & np.uint64(_M32)
    k = _np_rotl(k, 15)
    k = (k * np.uint64(0x1B873593)) & np.uint64(_M32)
    h = h ^ k
    h = _np_rotl(h, 13)
    return (h * np.uint64(5) + np.uint64(0xE6546B64)) & np.uint64(_M32)


def _np_fmix(h):
    h = h ^ (h >> np.uint64(16))
    h = (h * np.uint64(0x85EBCA6B)) & np.uint64(_M32)
    h = h ^ (h >> np.uint64(13))
    h = (h * np.uint64(0xC2B2AE35)) & np.uint64(_M32)
    return h ^ (h >> np.uint64(16))


def draft_hash_np(seed: int, step: int, idx) -> np.ndarray:
    """numpy reference of draft_hash(draft_key(seed, step), idx) (uint32 values as uint64)."""
    s = int(seed) & 0xFFFFFFFFFFFFFFFF
    h = np.uint64(DOMAIN)
    h = _np_round(h, np.uint64(s & _M32))
    h = _np_round(h, np.uint64((s >> 32) & _M32))
    h = _np_round(h, np.uint64(int(step) & _M32))
    k = np.asarray(idx, dtype=np.uint64) & np.uint64(_M32)
    return _np_fmix(_np_round(np.broadcast_to(h, k.shape), k) ^ np.uint64(16))


def murmur3_32(data: bytes, seed: int = 0) -> int:
    """Plain MurmurHash3_x86_32 (any length; test vectors / cross-check of the 16-byte specialisation)."""
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed & _M32
    n = len(data) // 4
    for i in range(n):
        k = int.from_bytes(data[4 * i:4 * i + 4], "little")
        k = (k * c1) & _M32
        k = ((k << 15) | (k >> 17)) & _M32
        k = (k * c2) & _M32
        h ^= k
        h = ((h << 13) | (h >> 19)) & _M32
        h = (h * 5 + 0xE6546B64) & _M32
    tail = data[4 * n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & _M32
        k = ((k << 15) | (k >> 17)) & _M32
        k = (k * c2) & _M32
        h ^= k
    h ^= len(data)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & _M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


# ------------------------------------------------------------------------------------- statistics (tests)
def chi2_pval(stat, dof):
    import math
    if dof <= 0:
        return None
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))   # Wilson-Hilferty
    return 0.5 * math.erfc(z / math.sqrt(2))


def chi2_pooled(cnt, p, n, emin=20.0, pool=50.0):
    """chi2 of counts vs n * p: tokens with expected >= emin alone, the rest pooled (by decreasing p) into bins of
    expected >= pool; plus observed/expected of the tail groups p < 1e-6 / 1e-7 / 1e-8."""
    import numpy as np
    cnt = np.asarray(cnt, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    e = n * p
    order = np.argsort(-p)
    stat, dof, acc_o, acc_e = 0.0, -1, 0.0, 0.0
    for i in order:
        if e[i] >= emin:
            stat += (cnt[i] - e[i]) ** 2 / e[i]
            dof += 1
            continue
        acc_o += cnt[i]
        acc_e += e[i]
        if acc_e >= pool:
            stat += (acc_o - acc_e) ** 2 / acc_e
            dof += 1
            acc_o = acc_e = 0.0
    if acc_e > 0:
        stat += (acc_o - acc_e) ** 2 / acc_e
        dof += 1
    tails = {f"p<{t:g}": [float(cnt[p < t].sum()), float(e[p < t].sum())] for t in (1e-6, 1e-7, 1e-8)}
    return {"chi2": stat, "dof": dof, "p": chi2_pval(stat, dof), "tail_obs_exp": tails}
