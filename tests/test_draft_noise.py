"""Host-side checks of the draft-noise hash reference (engine/kernels/noise.py): MurmurHash3_x86_32 test vectors and
the 16-byte specialisation the kernels use. The GPU kernels are compared against draft_hash_np in fast_check."""

import importlib.util
import struct
import sys
import types
from pathlib import Path

import numpy as np


def _load():
    try:
        import triton  # noqa: F401
    except ImportError:      # laptop: no Triton; the jit functions are never called here
        tl = types.ModuleType("triton.language")
        tl.constexpr = lambda x=None: x
        tr = types.ModuleType("triton")
        tr.jit = lambda f=None, **k: f if f is not None else (lambda g: g)
        tr.language = tl
        sys.modules.setdefault("triton", tr)
        sys.modules.setdefault("triton.language", tl)
    p = Path(__file__).resolve().parent.parent / "engine" / "kernels" / "noise.py"
    spec = importlib.util.spec_from_file_location("draft_noise", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N = _load()


def test_murmur3_vectors():
    assert N.murmur3_32(b"", 0) == 0
    assert N.murmur3_32(b"", 1) == 0x514E28B7
    assert N.murmur3_32(b"", 0xFFFFFFFF) == 0x81F16F39
    assert N.murmur3_32(b"\x00\x00\x00\x00", 0) == 0x2362F9DE
    assert N.murmur3_32(b"aaaa", 0x9747B28C) == 0x5A97808A
    assert N.murmur3_32(b"Hello, world!", 0x9747B28C) == 0x24884CBA
    assert N.murmur3_32(b"The quick brown fox jumps over the lazy dog", 0x9747B28C) == 0x2FA826CD


def test_specialisation_matches_murmur3():
    rng = np.random.default_rng(0)
    for seed in [0, 17, 1_000_003 * 999_999 + 17, (1 << 40) - 1, 123456789012]:
        for step in range(7):
            idx = rng.integers(0, 262272, 64)
            got = N.draft_hash_np(seed, step, idx)
            for v, h in zip(idx.tolist(), got.tolist()):
                msg = struct.pack("<IIII", seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF, step, v)
                assert h == N.murmur3_32(msg, N.DOMAIN)


def test_uniform_bits():
    h = N.draft_hash_np(1_000_020, 3, np.arange(262272))
    w = (h.astype(np.float64) + 0.5) / 2 ** 32
    hist = np.histogram(w, bins=64, range=(0, 1))[0]
    e = len(w) / 64
    chi2 = float(((hist - e) ** 2 / e).sum())
    assert chi2 < 130, chi2        # dof 63: p ~ 1e-6
    for b in range(32):            # every output bit ~ fair
        assert abs(float(((h >> np.uint64(b)) & np.uint64(1)).mean()) - 0.5) < 0.01


if __name__ == "__main__":
    test_murmur3_vectors()
    test_specialisation_matches_murmur3()
    test_uniform_bits()
    print("ok")
