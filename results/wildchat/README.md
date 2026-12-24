478 real conversations from WildChat-1M, chosen by `modal run modal_apps/run_bench.py::prepare_wildchat` (seed and filters are in that function), answered at 32 and 128 requests at once.

| files | engine |
|---|---|
| `ours_*_wild3_a`, `ours_*_wild3_b` | this engine with the model's own weights |
| `ours_*_wild_a_s1`, `ours_*_wild_b_s0` | this engine with the trained drafter |
| `vllm_*_wild_a`, `vllm_*_wild_b` | Zyphra's vLLM recipe |

The git field of these files says HEAD because the runs started from an exported copy of the code.
