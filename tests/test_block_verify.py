"""Lossless check of the verification rule on a synthetic model (CPU, seconds).

A context-dependent target p(x | prefix) and a different draft q(x | prefix) over a tiny vocabulary. We run the full
self-speculative loop (sequential drafts from q, block verification against p, commit tau drafts + Y) many times and
compare the empirical joint distribution of the first K output tokens with the exact autoregressive joint under p
(chi-square). Also checks greedy (temperature 0) equals AR argmax decoding exactly.

  python -m pytest -q tests/test_block_verify.py      (or: python tests/test_block_verify.py)
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.sampling import block_verify  # noqa: E402
from engine import ref as R  # noqa: E402

VOC, G, K = 4, 7, 3


def _logits(prefix: tuple, salt: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(hash((prefix[-3:], salt)) % (2 ** 31))
    return torch.randn(VOC, generator=g) * 1.5


def p_logits(prefix):
    return _logits(prefix, 1)


def q_logits(prefix):
    return _logits(prefix, 2) * 0.7 + p_logits(prefix) * 0.5     # correlated but different draft


def exact_joint(temperature: float) -> dict:
    out = {}
    for seq in itertools.product(range(VOC), repeat=K):
        pr, prefix = 1.0, (0,)
        for x in seq:
            pr *= float(torch.softmax(p_logits(prefix) / temperature, -1)[x])
            prefix = prefix + (x,)
        out[seq] = pr
    return out


def run_spec(n: int, temperature: float, verify, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    counts = {}
    for _ in range(n):
        prefix, outt = (0,), []
        while len(outt) < K:
            drafts, dl = [], []
            pre = prefix
            for _i in range(G):
                lq = q_logits(pre)
                dl.append(lq)
                d = int(torch.argmax(lq)) if temperature == 0 else int(
                    torch.multinomial(torch.softmax(lq / temperature, -1), 1))
                drafts.append(d)
                pre = pre + (d,)
            tl = torch.stack([p_logits(prefix + tuple(drafts[:j])) for j in range(G + 1)])
            tau, Y = verify(tl, torch.stack(dl), torch.tensor(drafts), temperature)
            new = drafts[:tau] + [Y]
            outt += new
            prefix = prefix + tuple(new)
        key = tuple(outt[:K])
        counts[key] = counts.get(key, 0) + 1
    return counts


def _engine_verify(tl, dl, drafts, T):
    tau, Y = block_verify(tl, dl, drafts, T)
    return int(tau), int(Y)


def _ref_verify(tl, dl, drafts, T):
    P = torch.softmax(tl.double() / T, -1)
    Q = torch.softmax(dl.double() / T, -1)
    gen = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 31, (1,))))
    return R.block_verify(P, Q, drafts.tolist(), gen)


def chi2_pvalue(counts: dict, probs: dict, n: int) -> float:
    from scipy.stats import chi2
    stat, dof = 0.0, -1
    for k, pr in probs.items():
        e = pr * n
        if e < 5:
            continue
        stat += (counts.get(k, 0) - e) ** 2 / e
        dof += 1
    return float(chi2.sf(stat, dof))


def test_engine_block_verify_is_lossless():
    n = 20000
    probs = exact_joint(1.0)
    pv = chi2_pvalue(run_spec(n, 1.0, _engine_verify), probs, n)
    assert pv > 1e-3, pv


def test_reference_block_verify_is_lossless():
    n = 20000
    probs = exact_joint(1.0)
    pv = chi2_pvalue(run_spec(n, 1.0, _ref_verify, seed=1), probs, n)
    assert pv > 1e-3, pv


def test_engine_block_verify_lossless_at_temperature_0_7():
    n = 20000
    probs = exact_joint(0.7)
    pv = chi2_pvalue(run_spec(n, 0.7, _engine_verify, seed=2), probs, n)
    assert pv > 1e-3, pv


def test_greedy_equals_ar_argmax():
    prefix, ar = (0,), []
    for _ in range(K):
        x = int(torch.argmax(p_logits(prefix)))
        ar.append(x)
        prefix = prefix + (x,)
    counts = run_spec(3, 0.0, _engine_verify)
    assert list(counts) == [tuple(ar)]


def test_detects_a_broken_rule():
    """Sanity: a wrong rule (accept every draft) must fail the same test."""
    def broken(tl, dl, drafts, T):
        return G, int(torch.argmax(tl[G]))
    n = 20000
    pv = chi2_pvalue(run_spec(n, 1.0, broken, seed=3), exact_joint(1.0), n)
    assert pv < 1e-6, pv


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
