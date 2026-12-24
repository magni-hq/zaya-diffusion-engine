"""Token-for-token comparison of two temperature-0 runs (result JSONs of modal_apps/run_bench.py --temperature 0).

  python scripts/compare_greedy.py results/A.json results/B.json [--out results/greedy_A_vs_B.json]

Reports per prompt: identical?, first divergence index, lengths. Use it for ours-vs-vLLM and for vLLM's own
noise floor (vLLM AR vs vLLM single_forward), since neither engine is bit-batch-invariant.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def match_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    args = ap.parse_args()
    A, B = (json.loads(Path(p).read_text()) for p in (args.a, args.b))
    ra = {r["id"]: r for r in A["requests"]}
    rows = []
    for rb in B["requests"]:
        r = ra.get(rb["id"])
        if not r or r.get("token_ids") is None or rb.get("token_ids") is None:
            continue
        ta, tb = r["token_ids"], rb["token_ids"]
        ml = match_len(ta, tb)
        rows.append({"id": rb["id"], "len_a": len(ta), "len_b": len(tb), "match_len": ml,
                     "identical": ta == tb})
    n = len(rows)
    summary = {
        "a": Path(args.a).name, "b": Path(args.b).name, "n_prompts": n,
        "n_identical": sum(r["identical"] for r in rows),
        "median_match_len": statistics.median(r["match_len"] for r in rows) if rows else None,
        "mean_match_frac": statistics.mean(r["match_len"] / max(1, min(r["len_a"], r["len_b"])) for r in rows)
        if rows else None,
        "prompts": rows,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "prompts"}, indent=1))
    for r in rows:
        print(f"{r['match_len']:5d} / {min(r['len_a'], r['len_b']):5d} {'=' if r['identical'] else ' '} {r['id'][:70]}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
