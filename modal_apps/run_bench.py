"""One benchmark for this engine and for Zyphra's vLLM recipe: same GPU type, client, prompts and settings.

  modal run modal_apps/run_bench.py::prepare                              # weights and prompts -> Modal volumes (CPU)
  modal run modal_apps/run_bench.py::prepare_wildchat                     # 478 real conversations, for --prompts wildchat
  modal run modal_apps/run_bench.py --engine ours --levels 1              # default server, one request at a time
  modal run modal_apps/run_bench.py --engine ours --server "--batched" --levels 8,32
  modal run modal_apps/run_bench.py --engine vllm --levels 1,8,32,128     # Zyphra's recipe; --engine vllm-ar: no drafting
  modal run modal_apps/run_bench.py --engine ours --levels 1 --minutes 120    # the same prompts over and over for 2 hours

--first N takes the first N prompts of Zyphra's packet (478 = all of it). --server "A|B" starts one server after the
other in the same container, so both run on the same GPU. --stream-file FILE.json ([{"id", "prompt"}]) also records
every streamed chunk of those prompts with its time, at one request and --stream-temp. --minutes M repeats every level's prompts with new seeds for M minutes
and stores one line per round (speed, first token, failures, memory) instead of one per request. --temperature 0 stores the token ids too, for scripts/compare_greedy.py. One JSON per level
in results/.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
MODEL_ID = "Zyphra/ZAYA1.5-8B-Diffusion"
IMAGE = "vllm/vllm-openai:zaya"
VOLUMES = {"/hf": modal.Volume.from_name("zaya-hf-cache", create_if_missing=True),
           "/data": modal.Volume.from_name("zaya-data", create_if_missing=True)}
PACKET, PACKET_RAW = "/data/packet_full.jsonl", "/data/packet_raw.jsonl"
WILDCHAT = "/data/packet_wildchat.jsonl"

app = modal.App("zaya-bench")
# vLLM's ZAYA image has every dependency of both engines; it ships python3 only and Modal needs `python`
base = (modal.Image.from_registry(IMAGE).entrypoint([])
        .run_commands("ln -sf $(readlink -f $(command -v python3)) /usr/bin/python")
        .env({"HF_HOME": "/hf", "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTHONUNBUFFERED": "1"}))
# This engine's expert layers use vLLM's direct-access routing at 49+ requests, whose FlashInfer op compiles on first use
# (~5 min). Built once into the image, on a GPU because the build checks the device.
image = (base.run_commands(
    "python -c \"from vllm.models.zaya.nvidia.cutedsl_moe_routing import get_mxfp8_da_moe_op as g; "
    "assert g() is not None, 'no DA op'\"", gpu="B200")
    .add_local_dir(REPO / "bench", "/root/repo/bench").add_local_dir(REPO / "engine", "/root/repo/engine"))
secrets = [modal.Secret.from_name("huggingface")]


@app.function(image=base.add_local_dir(REPO / "bench", "/root/repo/bench"), cpu=4, memory=16384, volumes=VOLUMES,
              secrets=secrets, timeout=3600)
def prepare_remote() -> dict:
    import shutil

    from huggingface_hub import hf_hub_download, snapshot_download

    sys.path.insert(0, "/root/repo")
    from bench.packet import PACKET_REPO, build_full_packet, sha256_file
    out = {"model": snapshot_download(MODEL_ID)}
    VOLUMES["/hf"].commit()
    shutil.copy(hf_hub_download(PACKET_REPO, "packet.jsonl", repo_type="dataset"), PACKET_RAW)
    out["packet_raw_sha256"] = sha256_file(Path(PACKET_RAW))
    try:        # needs the GPQA terms accepted on Hugging Face; without it the runs leave the GPQA prompts out
        out["packet_sha256"] = build_full_packet(Path(PACKET)) if not Path(PACKET).exists() else sha256_file(Path(PACKET))
    except Exception as e:  # noqa: BLE001
        out["packet_full_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    VOLUMES["/data"].commit()
    return out


def command(engine: str, server: str, model_dir: str) -> list[str]:
    if engine == "ours":
        return ["python", "-m", "engine.server", "--model-dir", model_dir, "--port", "8000", "--warm-temps", "1.0",
                *server.split()]
    spec = [] if engine == "vllm-ar" else ["--speculative-config", json.dumps({"method": "single_forward"})]
    return ["vllm", "serve", MODEL_ID, "--port", "8000", "--no-enable-prefix-caching", "--enable-auto-tool-choice",
            "--tool-call-parser", "zaya", "--reasoning-parser", "zaya", *spec, *server.split()]


def environment() -> dict:
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit",
                        "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    env = {"captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "nvidia_smi": q,
           "gpu_name": q.split(",")[0].strip(), "driver_version": q.split(",")[1].strip()}
    for mod in ("torch", "vllm", "triton", "flashinfer", "transformers"):
        try:
            m = __import__(mod)
            env[f"{mod}_version"] = getattr(m, "__version__", None)
            if mod == "torch":
                env["torch_cuda"] = m.version.cuda
        except Exception:  # noqa: BLE001
            pass
    return env


def one_server(engine: str, server: str, first: int, levels: list[int], seed0: int, stream: list[dict],
               stream_temp: float, stream_reps: int, temperature: float, minutes: float = 0,
               prompts: str = "packet") -> list[dict]:
    import asyncio
    import os
    import time
    import urllib.request

    from huggingface_hub import snapshot_download

    sys.path.insert(0, "/root/repo")
    from bench.client import run_benchmark
    from bench.packet import load_rows, sha256_file

    os.environ["HF_HUB_OFFLINE"] = "1"
    packet = Path(WILDCHAT if prompts == "wildchat" else PACKET if Path(PACKET).exists() else PACKET_RAW)
    rows = load_rows(packet, first, allow_missing_gpqa=packet == Path(PACKET_RAW))
    prompt_set = ("wildchat_" if prompts == "wildchat" else "") + f"first{first}" if len(rows) == first else f"first{first}_without_gpqa({len(rows)})"
    model_dir = snapshot_download(MODEL_ID)
    cmd = command(engine, server, model_dir)
    log, base, t0 = "/tmp/server.log", "http://127.0.0.1:8000", time.time()
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, cwd="/root/repo")
    while True:
        if proc.poll() is not None or time.time() - t0 > 2400:
            proc.kill()
            raise RuntimeError("the server did not start:\n" + open(log).read()[-6000:])
        try:
            urllib.request.urlopen(f"{base}/health", timeout=2)
            break
        except Exception:  # noqa: BLE001
            time.sleep(2)
    startup = time.time() - t0
    print(f"{engine} {server} up after {startup:.0f} s", flush=True)

    def run(rs, c, temp, seed, capture=False, quiet=False):
        return asyncio.run(asyncio.wait_for(
            run_benchmark(base, MODEL_ID, rs, c, max_tokens=4096, temperature=temp, top_p=1.0, seed0=seed,
                          capture_ids=capture, **({"log": lambda *_: None} if quiet else {})), timeout=1200))

    def row(i, text):
        return {"id": i, "messages": [{"role": "user", "content": text}]}

    outs = []

    def memory() -> dict:
        import psutil
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True).stdout.split()
        procs = [psutil.Process(proc.pid)]
        procs += procs[0].children(recursive=True)
        return {"gpu_mb": int(gpu[0]), "host_mb": round(sum(p.memory_info().rss for p in procs) / 2**20)}

    def sustained(c: int) -> dict:
        """rounds of the same prompts, one after the other, until the time is up"""
        rounds, t0 = [], time.time()
        while time.time() - t0 < minutes * 60:
            # distinct seeds: round k uses seed0 + k * len(rows) onwards
            res, a = run(rows, c, temperature, seed0 + len(rounds) * len(rows), quiet=True)
            waits = sorted(r.t_first - r.t_send for r in res if not r.error)
            rounds.append({"t_s": round(time.time() - t0, 1), "n_ok": a["n_ok"], "n_requests": a["n_requests"],
                           "tokens": a["total_decode_tokens"], "wall_s": round(a["wall_s"], 3),
                           "tok_s": a.get("decode_span_tok_s") or a["decode_tok_s"],
                           "first_token_median_s": waits[len(waits) // 2] if waits else None,
                           "first_token_max_s": waits[-1] if waits else None,
                           "errors": [str(r.error)[:300] for r in res if r.error][:5], **memory()})
            print(json.dumps(rounds[-1]), flush=True)
            if proc.poll() is not None:
                break
        rate = sorted(x["tok_s"] or 0 for x in rounds)
        return {"n_requests": sum(x["n_requests"] for x in rounds), "n_ok": sum(x["n_ok"] for x in rounds),
                "wall_s": time.time() - t0, "total_decode_tokens": sum(x["tokens"] for x in rounds),
                "decode_tok_s": rate[len(rate) // 2], "min_round_tok_s": rate[0], "max_round_tok_s": rate[-1],
                "server_alive": proc.poll() is None, "rounds": rounds}

    def record(kind, rs, c, temp, seed, results, agg, prompts):
        outs.append({"engine": engine.split("-")[0], "kind": kind,
                     "engine_mode": "autoregressive" if engine == "vllm-ar" else "single_forward",
                     "engine_flags": [MODEL_ID if x == model_dir else x for x in cmd],
                     "benchmark": {"packet_file": packet.name, "packet_sha256": sha256_file(packet),
                                   "prompt_set": prompts, "prompt_ids": [r["id"] for r in rs], "first_n": first,
                                   "concurrency": c, "temperature": temp, "top_p": 1.0, "max_tokens": 4096,
                                   "prefix_caching": False, "seed0": seed},
                     "server_startup_s": startup, "aggregate": agg, "requests": [r.as_dict() for r in results]})

    try:
        # short requests first, not measured, so lazy start-up work does not land in prompt 1
        run([row(f"warmup/{i}", f"Count from 1 to {50 + i}.") for i in range(3)], 1, 1.0, 0, quiet=True)
        if stream:
            rs = [row(s["id"], s["prompt"]) for s in stream]
            run(rs[:1], 1, stream_temp, 12345, quiet=True)
            for rep in range(stream_reps):
                res, agg = run(rs, 1, stream_temp, seed0 + 100 * rep, capture=True)
                record(f"stream{rep}", rs, 1, stream_temp, seed0 + 100 * rep, res, agg, "stream")
        for c in levels:
            if minutes:
                record("sustained", rows, c, temperature, seed0, [], sustained(c), prompt_set)
                continue
            res, agg = run(rows, c, temperature, seed0, capture=temperature == 0)
            record("bench", rows, c, temperature, seed0, res, agg, prompt_set)
    except Exception as e:  # noqa: BLE001      (keep the levels that finished)
        print(f"STOPPED {engine} {server}: {e!r}\n" + open(log).read()[-8000:], flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            proc.kill()
        time.sleep(5)
    env = environment()
    for o in outs:
        o["env"] = env
    return outs


@app.function(image=image, gpu="B200", volumes=VOLUMES, secrets=secrets, timeout=4 * 3600)
def bench_remote(engine: str, servers: list[str], *a) -> list[list[dict]]:
    outs = []
    for s in servers:
        try:
            outs.append(one_server(engine, s, *a))
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {engine} {s}: {str(e)[-6000:]}", flush=True)
            outs.append([])
    return outs


@app.local_entrypoint()
def prepare():
    print(prepare_remote.remote())


@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub", "pyarrow"), cpu=2, memory=12288,
              volumes=VOLUMES, secrets=secrets, timeout=1800)
def prepare_wildchat_remote() -> dict:
    """478 conversations of allenai/WildChat-1M (ODC-BY) chosen by a fixed seed, each cut after a random turn of its user"""
    import hashlib
    import random

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    repo = "allenai/WildChat-1M"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    rng, rows, seen = random.Random(20261224), [], set()
    for f in rng.sample(files, 4):
        t = pq.read_table(hf_hub_download(repo, f, repo_type="dataset", cache_dir="/tmp/h"),
                          columns=["conversation_hash", "conversation", "toxic", "redacted", "language"])
        for i in rng.sample(range(t.num_rows), 2500):
            r = t.slice(i, 1).to_pylist()[0]
            if r["toxic"] or r["redacted"]:
                continue
            m = [{"role": c["role"], "content": c["content"] or ""} for c in r["conversation"]]
            m = m[:rng.choice([k for k, c in enumerate(m) if c["role"] == "user"]) + 1]
            key = m[0]["content"][:80]
            if not m[-1]["content"].strip() or sum(len(c["content"]) for c in m) > 60000 or key in seen:
                continue
            seen.add(key)
            rows.append({"id": f"wild/{len(rows)}/{r['language']}", "messages": m})
    rng.shuffle(rows)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[:478]).encode()
    Path(WILDCHAT).write_bytes(data)
    VOLUMES["/data"].commit()
    return {"conversations": min(478, len(rows)), "sha256": hashlib.sha256(data).hexdigest()}


@app.local_entrypoint()
def prepare_wildchat():
    print(prepare_wildchat_remote.remote())


@app.local_entrypoint()
def main(engine: str = "ours", levels: str = "1", first: int = 48, server: str = "", tag: str = "", seed0: int = 0,
         stream_file: str = "", stream_temp: float = 0.6, stream_reps: int = 2, temperature: float = 1.0,
         minutes: float = 0, prompts: str = "packet"):
    stream = json.loads(Path(stream_file).read_text("utf-8")) if stream_file else []
    git = {"commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
           "dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                        capture_output=True, text=True).stdout.strip())}
    servers = [s.strip() for s in server.split("|")]
    outs = bench_remote.remote(engine, servers, first, [int(x) for x in levels.split(",") if x], seed0, stream,
                               stream_temp, stream_reps, temperature, minutes, prompts)
    (REPO / "results").mkdir(exist_ok=True)
    for i, (s, runs) in enumerate(zip(servers, outs)):
        for o in runs:
            b, a = o["benchmark"], o["aggregate"]
            o["git"], o["server_options"] = git, s
            name = "_".join(filter(None, [dt.datetime.now().strftime("%Y%m%d-%H%M%S"), engine,
                                          o["kind"] if o["kind"].startswith("stream") else b["prompt_set"].split("(")[0],
                                          "sustained" if o["kind"] == "sustained" else "",
                                          f"c{b['concurrency']}", "B200", tag, f"s{i}" if len(servers) > 1 else ""]))
            (REPO / "results" / f"{name}.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
            rate = a.get("decode_span_tok_s") or a["decode_tok_s"]
            print(f"RESULT {engine} [{s}] {o['kind']} c{b['concurrency']}: {rate:,.0f} tok/s, "
                  f"{a['n_ok']}/{a['n_requests']} ok, {a['wall_s']:.1f} s -> results/{name}.json")
