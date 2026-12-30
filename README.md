# zaya-diffusion-engine

**Measurement scope**

The tests below measure the local implementation and published references. A customer result requires an eligible native Zyphra runtime with matching diffusion settings and output accounting. Record the optional trained drafter separately.

An inference engine for [Zyphra/ZAYA1.5-8B-Diffusion](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion) on one NVIDIA
B200, for one request at a time or up to 128 at once.

The model drafts and checks its own tokens: each forward pass verifies up to 7 drafted tokens and drafts the next ones. The engine
verifies them with block verification, the same lossless rule as Zyphra's vLLM build, so the output follows the model's
autoregressive distribution, up to rounding, as in that build.

## Results

Decode speed on one NVIDIA B200, in tokens per second. Every figure of ours and of the vLLM recipe is the median of three runs in
separate containers, with the same client, prompts and settings.

| Requests at once | This engine | With our [trained drafter](#the-trained-drafter) | Zyphra's vLLM recipe, our runs | Zyphra's published figure |
|---:|---:|---:|---:|---:|
| 1 | **1,486** (1,481 to 1,487) | not used | 1,156 (1,125 to 1,160) | 1,215 |
| 8 | **6,180** (6,169 to 6,232) | **6,220** (6,181 to 6,301) | 5,107 (5,000 to 5,266) | |
| 32 | **16,254** (16,219 to 16,406) | **17,284** (17,244 to 17,321) | 13,404 (13,032 to 13,614) | |
| 128 | **26,145** (26,093 to 26,187) | **28,517** (28,425 to 28,957) | 22,499 (22,313 to 22,539) | 25,468 |

* **Against Zyphra's published figures** on its [model card](https://huggingface.co/Zyphra/ZAYA1.5-8B-Diffusion): 22% faster for one
  request, and 12% faster for 128 with the trained drafter. Even without the drafter, on the model's own weights alone, this engine is 3% faster at
  128, in each of the three runs. The published figures come from Zyphra's own setup; at 128 its recipe reaches 22,499 in ours.
* **Against Zyphra's recipe on the same kind of machine:** 1.29x at one request, 1.21x at 8, 1.21x at 32 and 1.16x at 128, and with
  the drafter 1.22x at 8, 1.29x at 32 and 1.27x at 128.
* **Against autoregressive decoding** of the same weights in vLLM (546 tok/s, one run), one request is 2.7 times as fast.
* **First token: vLLM is faster under load.** Median wait in ms at 1 / 8 / 32 / 128 requests: 20 / 51 / 57 / 151 here, 154 at 128 with
  the drafter, against 17 / 37 / 37 / 129 for vLLM. At one request the longest wait in a run was 100 to 112 ms here and 985 to
  1,263 ms for vLLM; at 128 it was 3.7 to 3.9 s here and 2.0 to 2.1 s for vLLM. Counting the wait for the
  first token, one request runs at 1,447 tok/s here and 1,121 in vLLM.
* **By kind of prompt** at 128 requests, a single request is 22% to 51% faster with the drafter than in Zyphra's recipe, and 10% to 40%
  faster without it (means of three runs, for the 15 kinds of prompt in the packet).
* **On 478 real conversations** from [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M), at 128 requests: 28,003 tok/s, 30,973 with the
  drafter and 21,787 for Zyphra's recipe; at 32: 15,322, 16,323 and 12,686 (means of two runs, [`results/wildchat/`](results/wildchat)).
* **Over two hours** the speed holds. One request at a time: 6,144 requests, none failed, 1,483 tok/s in the median round of the 48
  prompts (1,451 to 1,520), with the same memory use at the end as at the start. 128 at once with the drafter:
  111,852 requests, none failed, 202 million tokens at 28,010 tok/s (27,322 to 28,379 per round of the 478 prompts), also without
  GPU memory growth. 128 at once without the drafter: 104,682 requests, none failed, 26,213 tok/s, and the slowest of the 219 rounds ran at
  25,530, still above Zyphra's published number.

How it was measured:

* **Prompts:** the first 48 of [Zyphra's packet](https://huggingface.co/datasets/Zyphra/prompt-packet) at 1 and 8 requests, all
  478 at 32 and 128. Temperature 1, top_p 1, at most 4,096 new tokens, prefix caching off.
* **Speed:** at one request, decoded tokens over the time from each request's first token to its last. At 8 and more, all decoded
  tokens over the time from the first token of the run to the last, so reading prompts that join later and the run-down at the
  end both count.
* **First token:** the median over the requests of a run, then the median of the three runs.
* **Commits:** the runs of one request and those with the drafter were made before the last change, the shorter passes for the model's own
  weights. It does not touch the code for one request and leaves the output with the drafter bitwise the same; a run with the drafter after it gave
  28,334 tok/s at 128 and 17,091 at 32. The vLLM runs are from December 20, 2026, ours from December 24.
* **Machine:** NVIDIA B200, driver 620.70.10, torch 2.14.0 with CUDA 13.0. The same commit differs by up to about 10% between
  containers.

Each run is a file in [`results/`](results), with the time of every request. The commits named there are from the
development repository.

## Run the server

You need one NVIDIA B200 and the Docker image of Zyphra's vLLM build, which has every dependency (torch, Triton, FlashInfer,
transformers). From the root of this repository:

```bash
docker run --rm -it --gpus '"device=0"' --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$PWD":/repo -v "$HOME/.cache/huggingface":/hf -e HF_HOME=/hf -w /repo \
  -v "$HOME/.cache/flashinfer":/root/.cache/flashinfer \
  --entrypoint bash vllm/vllm-openai:zaya
```

Inside the container:

```bash
MODEL=$(python3 -c "from huggingface_hub import snapshot_download as d; print(d('Zyphra/ZAYA1.5-8B-Diffusion'))")
python3 -m engine.server --model-dir "$MODEL"              # one request at a time, fastest for a single stream
python3 -m engine.server --model-dir "$MODEL" --batched    # or: continuous batching, up to 128 requests at once
```

The first start compiles the kernels, which takes a minute or two. With `--batched` the first one takes 8 to 12 minutes in all,
because its largest passes use vLLM's expert routing and FlashInfer compiles its module for it; the
`~/.cache/flashinfer` mount keeps the result for later starts. `curl localhost:8000/health` answers once the server
is ready. Then, from another shell:

```bash
curl -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 512, "temperature": 1, "seed": 1, "stream": true}'
```

The server has no authentication, so the port above is published on this machine only.

### The trained drafter

The weights are at [Cynoder/ZAYA1.5-8B-Diffusion-drafter](https://huggingface.co/Cynoder/ZAYA1.5-8B-Diffusion-drafter). Everything else in this README works without them.

By default the engine drafts with the model's own weights. `--drafter FILE`, together with `--batched`, replaces the drafting part with
constants we trained. The 8 canvas rows of a pass then only go through the second half of the model's 40 layers, which
makes it cheaper, and they guess 7 tokens instead of 5. The model still verifies every token with the same lossless rule, so the drafter changes the speed and not
the output distribution. No benchmark prompt was used to train it, though we did compare versions of it on them. Zyphra's recipe drafts with the
model's own weights.

```bash
DRAFTER=$(python3 -c "from huggingface_hub import hf_hub_download as d; print(d('Cynoder/ZAYA1.5-8B-Diffusion-drafter', 'drafter_cv_d1_l20.pt'))")
python3 -m engine.server --model-dir "$MODEL" --batched --drafter "$DRAFTER"
```

It pays off with many requests at once: 28,517 tok/s against 26,145 at 128, and 17,284 against 16,254 at 32. At 8 requests it makes
no difference beyond the spread of the runs, and the server for one request does not take it. The file (376 MB, SHA-256 `ca9596f053b4218c07733269eb39058bb925a806399b683a8c5dfcc297b7649b`) holds changes to the drafting part
only, so it needs the model's own weights as well.

### What it does not do

* `top_p` below 1, `top_k`, `stop`, penalties and `logprobs` are refused with a 400. Zyphra recommends `top_p` 0.95, so a
  request copied from the model card needs that field removed.
* It runs on the B200 only. The kernels are tuned for that GPU and have not been run on other Blackwell cards.

## Server behaviour

Both servers (default and `--batched`) share the HTTP layer (`engine/server.py`):

* `POST /v1/chat/completions` streams server-sent events with `"stream": true`, else returns one JSON object. Every chunk
  carries `token_ids` and `usage`; the terminating EOS token is counted and listed there, but its text is not part of
  `content`.
* `max_tokens` (or `max_completion_tokens`), `temperature`, `seed`, `tools` and `chat_template_kwargs` are honoured. Sampling
  and output options that are not implemented (`top_p` < 1, `top_k`, `stop`, `n` > 1, penalties, `logprobs`, ...), malformed
  bodies, and requests that do not fit are refused with a 400 before any work starts. Temperatures
  between 0 and 0.01 are served as 0.01 (as vLLM does); text parts in `content` are joined by newlines.
* Limits: the default server takes 8,192 new tokens and 40,704 prompt + new tokens per request; `--batched` takes 4,096
  new tokens and prompts of up to 36,776 tokens. Requests beyond `--bmax` (128), or that do not fit the KV pool
  (`--kv-positions`) yet, queue.
* A request without a `seed` uses seed 0. The default server gives identical tokens for the same seed and prompt; with
  `--batched` that holds for a given join/leave schedule (see below).
* A client that disconnects stops its request: queued ones are dropped, running ones leave at the next pass.
* If the engine fails for good (a kernel timeout, a CUDA error, a stall of 1-2 minutes, a dead engine process), every waiting
  client gets an error, `/health` turns 503 and later requests are refused with a 503: restart the server.
* The default server keeps one decoder per temperature, the last 4 used; the first request at a new temperature waits for
  its graph capture. `--batched` mixes temperatures freely.

## How the batched path works

`python -m engine.server --model-dir ... --batched` serves concurrent requests with continuous batching
(`engine/batched.py`). Each decode pass runs every active request's rows (8 verify + 16 canvas) through the 40 layers
in one CUDA graph, captured per batch-size bucket (1, 2, 3, 4, 5, 6, 8, ..., 128). Rows are laid out as all verify rows,
then all canvas rows, so the lm_head and the FP8 draft head each read one contiguous block.

* From 22 requests a pass has 6 verify and 8 canvas rows per request instead, and guesses 5 tokens. It keeps fewer (2.9 per pass against 3.1 on
  Zyphra's prompts at 128) but takes less time. The canvas rows that are left out no longer take part in attention, so copies of the
  last remaining row stand in for them. Below 19 requests the engine goes back to 24 rows, through one pass that makes all 7 guesses.
  `ZAYA_WIDE=0` keeps 24 rows at every size. A trained drafter brings its own shape.

* Dense GEMMs, norms and the router take any number of rows. Per-request kernels index their request's position, KV
  slot and CCA ring: CCA, joint verify+canvas attention (split-K over the cache, with the canvas block merged into
  split 0), block verification and the Markov draft chain. The chain sweeps W2 once per step for all requests.
* The MoE is a grouped MXFP8 GEMM. Rows are sorted into per-expert tiles; in passes of up to about 1,000 rows both stages run in one launch
  of this engine's own kernel, above that in FlashInfer's TensorRT-LLM kernels with vLLM's routing in front of them
  (`engine/kernels/fi_moe.py`; without vLLM's ZAYA code it falls back to FlashInfer's own routing).
* Above 48 requests the step before the attention (CCA) and the draft chain run on kernels derived from vLLM's ZAYA code, and the
  lm_head computes the first two verify rows of every request, then only the rows its acceptance walk can still reach. That is
  exact: the draft side alone bounds how far a request can get. Without vLLM's ZAYA code the engine falls back to its own kernels.
* The attention splits every request's keys into work units of similar size. Above 48 requests one kernel lays the units
  out once per pass, longest first, for all layers.
* All per-request state lives on the GPU: position, tokens, cached draft logits, draft-head logits, RNG counter,
  temperature and output buffer. Every request takes the KV memory it needs from one pool. The host replays graphs and drains a
  pinned ring of per-pass records a few passes behind the GPU.
* Requests join between passes. The chunked prefill (`engine/prefill.py`) writes KV straight into the request's memory,
  then the request takes its first draft and joins at the end of the batch. Requests leave between passes: the last
  position's state moves into the hole.
* With 24 rows, verification and drafting per request follow the single-request engine exactly, including the RNG key domains.
  Only accumulation order differs where a GEMM is tiled differently, so (as in any batched server, vLLM included) a
  request's tokens depend on which requests share its passes: batched output is deterministic for a given join/leave
  schedule (`modal_apps/batched_check.py --stages replay` re-runs a server schedule and compares every request), not identical to
  serving the request alone. `modal_apps/batched_check.py` checks kernel units
  against the single-request kernels and PyTorch references, compares one pass on identical state with the reference
  and the single engine, compares the chunked prefill with the reference prefill, runs greedy decoding with requests
  joining and leaving, and compares temperature-1 statistics.

At concurrency 1, use the default server (`engine/fast.py`). It is faster for a single stream, and the batched engine
does not change it.

## Correctness

The engine must not change the math. These are the checks, each a command on [Modal](https://modal.com):

1. **Reference implementation.** `engine/ref.py` is a plain PyTorch version of the decoding algorithm in
   [`docs/reference_algorithm.md`](docs/reference_algorithm.md), which cites the source of Zyphra's vLLM build by file and
   line. `modal run modal_apps/ref_check.py` compares it with Hugging Face Transformers.
2. **Kernels and passes.** `modal run modal_apps/fast_check.py` compares the single-request engine with that reference, and
   `modal run modal_apps/batched_check.py` compares the batched engine with the single-request one.
3. **Changes of the pass shape.** `modal run modal_apps/shape_check.py` tests that the drafts are samples of the logits stored for them and that the
   tokens are exact samples of the engine's own logits while requests live through changes between 24 and 14 rows.
4. **Block verification.** `modal run modal_apps/verify_test.py` and `tests/test_block_verify.py` test the rule against the
   exact target distribution.
5. **Greedy tokens against vLLM.** Run `modal_apps/run_bench.py --temperature 0` for both engines and compare the two files
   with `scripts/compare_greedy.py`. vLLM does not match itself token for token between its own decoding modes, so compare that
   pair too.

**How far rounding takes it.** The engine computes in FP8 and BF16 and adds in another order than the reference, so its probabilities are not bit for bit
the same. On a mixed set of test prompts they differ from the reference's by 2.6% per token on average (total variation, 2.6 million sampled tokens). On the same
prompts Zyphra's vLLM build, decoding one token at a time, differs from it by 2.9%, and the reference differs from itself by 2.8% if its first layer's input is
moved by one rounding step. On the prompts of Zyphra's packet, which `shape_check.py` uses, ours is 2.8% to 2.9%. We did not measure the other two there.

## Reproduce the benchmark

Needs a Modal account and a Hugging Face token stored as the Modal secret `huggingface`.

```bash
modal run modal_apps/run_bench.py::prepare                                       # weights and prompts
modal run modal_apps/run_bench.py::main --engine ours                            # one request
modal run modal_apps/run_bench.py::main --engine vllm                            # Zyphra's vLLM recipe
modal run modal_apps/run_bench.py::main --engine vllm-ar                         # the same weights without drafting
modal run modal_apps/run_bench.py::main --engine ours --server "--batched" --levels 8
modal run modal_apps/run_bench.py::main --engine vllm --levels 8
modal run modal_apps/run_bench.py::main --engine ours --server "--batched" --levels 32,128 --first 478
modal run modal_apps/run_bench.py::main --engine vllm --levels 32,128 --first 478
modal run modal_apps/run_bench.py::main --engine ours --levels 1 --minutes 120    # two hours, one request
modal run modal_apps/run_bench.py::main --engine ours --server "--batched --drafter FILE" --levels 128 --first 478 --minutes 120
modal run modal_apps/run_bench.py::prepare_wildchat                              # the 478 real conversations
modal run modal_apps/run_bench.py::main --engine ours --server "--batched" --levels 32,128 --first 478 --prompts wildchat
```

The prompts are [Zyphra's packet](https://huggingface.co/datasets/Zyphra/prompt-packet). Its GPQA rows need the terms of that
dataset accepted on Hugging Face. Without them `prepare` still works and the runs leave those rows out.

## Layout

| path | what |
|---|---|
| `engine/fast.py` | single-request decoding: one CUDA graph per pass, all state on the GPU |
| `engine/batched.py`, `engine/prefill.py` | continuous batching and chunked prefill |
| `engine/drafter.py` | loads the trained drafter |
| `engine/kernels/` | the kernels: Triton, Gluon and CUDA C++ |
| `engine/server.py` | OpenAI-compatible streaming server |
| `engine/ref.py` | the PyTorch reference |
| `bench/`, `modal_apps/run_bench.py` | the benchmark client and runner, the same for both engines |
| `modal_apps/*_check.py`, `modal_apps/verify_test.py`, `tests/` | correctness checks |
| `results/` | one JSON per benchmark run |

## License

[Apache-2.0](LICENSE). `engine/kernels/bcca_sf.py` and `engine/kernels/btail_cute.py` are derived from vLLM's ZAYA kernels, also under
Apache-2.0. The model is Zyphra's, also under Apache-2.0. Not affiliated with Zyphra or NVIDIA.

## CPU verification

In a Python 3.12 environment, run `python -m pip install -r requirements-test.txt` and `python -m pytest -q tests`. The statistical checks include a deliberately incorrect acceptance rule as a negative control. These tests do not measure deployment throughput.
