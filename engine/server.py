"""Minimal OpenAI-compatible streaming server for the engine (one request at a time; batch 1 is the target).

  python -m engine.server --model-dir <snapshot> --port 8000

Endpoints: /health, /metrics (Prometheus, same spec-decode counter names vLLM exposes so bench/client.py derives
tokens/pass and acceptance identically), /v1/chat/completions (SSE stream with usage and token_ids in every
chunk, or one JSON object without "stream": true; options that are not implemented are refused with a 400).
Prompt rendering = vLLM's: chat template -> text -> encode(add_special_tokens=False).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import heapq
import json
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from pathlib import Path

import torch
from aiohttp import web
from flashinfer import utils as FU

from . import fast as Fm
from .chat import Cancel, Detokenizer, fit_request, parse_request
from .chat import render as render_chat
from . import ref as R
from .kernels import moe_gluon as MG
from .render_worker import receive, send


class Engine:
    MAX_DECODERS = 4

    def __init__(self, model_dir: str, max_len: int = 40960):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        t = R.load_checkpoint(model_dir)
        self.m = R.ZayaRef(t, expert_mode="mxfp8", max_len=max_len)
        del t
        self.decoders: dict[float, Fm.FastDecoder] = {}
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        threading.Thread(target=self._serve, daemon=True).start()
        self.fatal: str | None = None       # why the engine cannot serve any more (/health: 503)
        self.counters = {"drafts": 0, "accepted": 0, "per_pos": [0] * R.NDRAFT, "gen_tokens": 0, "prompt_tokens": 0}

    def decoder(self, temperature: float) -> Fm.FastDecoder:
        """the decoder (buffers + CUDA graph, ~9 GB) of a temperature; the MAX_DECODERS last used are kept"""
        key = 0.0 if temperature == 0.0 else float(temperature)
        d = self.decoders.pop(key, None)
        if d is None:
            while len(self.decoders) >= self.MAX_DECODERS:
                self.decoders.pop(next(iter(self.decoders)))
                MG._desc_cache.clear()      # its TMA descriptors keep the decoder's weight copies alive
                gc.collect()
                torch.cuda.empty_cache()
            d = self._build(key)
        self.decoders[key] = d       # most recently used last
        return d

    def _build(self, temperature: float) -> Fm.FastDecoder:
        """FlashInfer keeps a 40 MiB GEMM workspace per CUDA stream, and their memory pool, for the life of the process,
        and every decoder has streams of its own. The decoder owns its workspaces (its graph uses them) and their pool
        instead: freed with it"""
        caches = [getattr(FU, n, {}) for n in ("_stream_cache_buf", "_stream_cache_mem_pools")]
        shared = [dict(c) for c in caches]
        for c in caches:
            c.clear()
        try:
            d = Fm.FastDecoder(self.m, temperature=temperature)
            d.capture()
            d.workspaces = [dict(c) for c in caches]
        finally:
            for c, s in zip(caches, shared):
                c.clear()
                c.update(s)
        return d

    def render(self, body: dict) -> list[int]:
        return render_chat(self.tok, body["messages"], body.get("tools"), **(body.get("chat_template_kwargs") or {}))

    @staticmethod
    def device_ok() -> bool:
        """False after a CUDA error that every later call of this process repeats (illegal address, assert)"""
        try:
            return torch.ones(1, device="cuda").item() == 1.0
        except Exception:  # noqa: BLE001
            return False

    def fit(self, n_prompt: int, max_tokens: int | None) -> int:
        """new tokens the request may use; ValueError if it does not fit. KV positions: prompt + new tokens + the
        passes in flight at the end, the canvas rows and one attention key tile (256)"""
        return fit_request(n_prompt, max_tokens, self.m.max_len, Fm.MAX_OUT, self.m.max_len - 256)

    def metrics_text(self) -> str:
        c = self.counters
        lines = [f"vllm:spec_decode_num_drafts_total {c['drafts']}",
                 f"vllm:spec_decode_num_draft_tokens_total {c['drafts'] * R.NDRAFT}",
                 f"vllm:spec_decode_num_accepted_tokens_total {c['accepted']}",
                 f"vllm:generation_tokens_total {c['gen_tokens']}",
                 f"vllm:prompt_tokens_total {c['prompt_tokens']}"]
        lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {v}'
                  for i, v in enumerate(c["per_pos"])]
        return "\n".join(lines) + "\n"

    def run(self, prompt: list[int], max_tokens: int, temperature: float, seed: int, push, cancel: Cancel):
        """one request at a time, all on one thread: cuDNN (the prefill's attention) keeps its graphs per thread and does
        not free them when the thread ends (3 MB of host memory and ~70 ms per request with a thread for each)"""
        f: Future = Future()
        self.jobs.put((f, (prompt, max_tokens, temperature, seed, push, cancel)))
        return f.result()

    def _serve(self):
        while True:
            f, args = self.jobs.get()
            try:
                f.set_result(self._run(*args))
            except Exception as e:  # noqa: BLE001
                f.set_exception(e)
            del f, args

    def _run(self, prompt: list[int], max_tokens: int, temperature: float, seed: int, push, cancel: Cancel):
        if cancel.is_set:           # the client left while the request waited for its turn
            return []
        if self.fatal:
            raise RuntimeError(self.fatal)
        try:
            dec = self.decoder(temperature)
            toks, taus = Fm.generate(dec, prompt, max_tokens, seed=seed, on_tokens=push,
                                     stop=lambda: cancel.is_set)
        except Exception as e:
            if isinstance(e, Fm.EngineStuck) or not self.device_ok():
                self.fatal = repr(e)
            raise
        c = self.counters
        c["prompt_tokens"] += len(prompt)
        c["gen_tokens"] += len(toks)
        c["drafts"] += len(taus)
        c["accepted"] += sum(taus)
        for tau in taus:
            for i in range(tau):
                c["per_pos"][i] += 1
        return toks


class RenderPool:
    """Prompt rendering (chat template + tokenization) in worker processes (engine/render_worker.py), smallest request
    body first. On the event loop, where it used to run, the renders of a burst of requests ran back to back in one loop
    iteration (45 prompts: 125-175 ms), and no token of any request left the server meanwhile. Processes, not threads:
    the template is Python code and would hold the interpreter lock the event loop needs.
    start the pool before the engine loads, wait() before serving; a worker that dies is replaced."""

    def __init__(self, tok_dir: str, n: int):
        self.tok_dir = tok_dir
        self.heap: list = []
        self.cv = threading.Condition()
        self.seq = 0
        self.procs = [self._spawn() for _ in range(n)]

    def _spawn(self) -> subprocess.Popen:
        return subprocess.Popen([sys.executable, "-m", "engine.render_worker", self.tok_dir], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, cwd=str(Path(__file__).resolve().parent.parent))

    def wait(self):
        """until every worker has rendered a prompt; then one dispatcher thread per worker: at most n renders are in
        flight, so the heap order holds"""
        for w in self.procs:
            self._call(w, {"messages": [{"role": "user", "content": "hi"}]})
            threading.Thread(target=self._dispatch, args=(w,), daemon=True).start()

    @staticmethod
    def _call(w, body: dict) -> list[int]:
        try:
            send(w.stdin, body)
            kind, res = receive(w.stdout)
        except (OSError, EOFError):
            raise RuntimeError("a prompt rendering process exited") from None
        if kind != "ok":
            raise ValueError(res)
        return res

    def _dispatch(self, w):
        while True:
            with self.cv:
                while not self.heap:
                    self.cv.wait()
                _, _, body, loop, fut = heapq.heappop(self.heap)
            if fut.cancelled():         # the client is gone
                continue
            try:
                res, err = self._call(w, body), None
            except Exception as e:  # noqa: BLE001
                res, err = None, e
                if isinstance(e, RuntimeError):
                    w.kill()
                    w = self._spawn()
            loop.call_soon_threadsafe(self._finish, fut, res, err)

    @staticmethod
    def _finish(fut, res, err):
        if not fut.done():
            fut.set_exception(err) if err is not None else fut.set_result(res)

    async def render(self, body: dict, size: int) -> list[int]:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self.cv:
            self.seq += 1
            heapq.heappush(self.heap, (size, self.seq, body, loop, fut))
            self.cv.notify()
        return await fut


def make_app(engine: Engine, model_name: str, pool: RenderPool | None = None) -> web.Application:
    app = web.Application()

    async def health(_):
        if engine.fatal:
            return web.Response(status=503, text=f"engine stopped: {engine.fatal}")
        return web.Response(text="ok")

    async def metrics(_):
        return web.Response(text=engine.metrics_text())

    def usage(n_prompt: int, n_out: int) -> dict:
        return {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}

    def error(status: int, msg: str, kind: str = "invalid_request_error") -> dict:
        return {"error": {"message": msg, "type": kind, "code": status}}

    async def chat(request: web.Request):
        t_recv = time.perf_counter()
        raw = await request.read()
        if engine.fatal:
            return web.json_response(error(503, f"engine stopped: {engine.fatal}", "server_error"), status=503)
        try:
            body = json.loads(raw)
            max_tokens, temperature, seed = parse_request(body)
        except (ValueError, RecursionError) as e:       # (JSON and UTF-8 decoding errors are ValueErrors)
            return web.json_response(error(400, f"{e}" or repr(e)), status=400)
        try:
            prompt = await pool.render(body, len(raw)) if pool is not None else engine.render(body)
        except RuntimeError as e:                       # a render worker died
            return web.json_response(error(500, str(e), "server_error"), status=500)
        except Exception as e:  # noqa: BLE001          # the chat template refused the messages
            return web.json_response(error(400, f"cannot render the messages: {e!r:.300}"), status=400)
        try:
            max_tokens = engine.fit(len(prompt), max_tokens)
        except ValueError as e:
            return web.json_response(error(400, str(e)), status=400)
        t_in = (t_recv, time.perf_counter())      # request received / prompt rendered (perf_counter: system-wide)
        stream = bool(body.get("stream"))
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cancel = Cancel()

        def push(tokens):
            loop.call_soon_threadsafe(q.put_nowait, list(tokens))

        def worker():
            try:
                if getattr(engine, "takes_t_in", False):
                    engine.run(prompt, max_tokens, temperature, seed, push, cancel, t_in=t_in)
                else:
                    engine.run(prompt, max_tokens, temperature, seed, push, cancel)
            except Exception as e:  # noqa: BLE001
                loop.call_soon_threadsafe(q.put_nowait, e)
            loop.call_soon_threadsafe(q.put_nowait, None)

        rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        resp = None
        if stream:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            try:
                await resp.prepare(request)
            except ConnectionResetError:    # the client left while its prompt was rendered
                return resp
        threading.Thread(target=worker, daemon=True).start()
        all_ids: list[int] = []
        detok = Detokenizer(engine.tok)
        text = ""
        finish = None
        done = False
        try:
            while True:
                item = await q.get()
                if item is None:
                    done = True
                    break
                if isinstance(item, Exception):      # the engine failed this request
                    done = True
                    err = error(500, f"engine error: {item}", "server_error")
                    if resp is None:
                        return web.json_response(err, status=500)
                    await resp.write(f"data: {json.dumps(err)}\n\n".encode())
                    break
                all_ids.extend(item)
                if all_ids[-1] in R.EOS_IDS:
                    finish = "stop"
                elif len(all_ids) >= max_tokens:
                    finish = "length"
                # the terminating EOS token stays in token_ids and usage, its text is not content. The chunk is sent
                # in any case, possibly with empty content
                delta = detok.add(item[:-1] if finish == "stop" else item, flush=finish is not None)
                if resp is None:
                    text += delta
                    continue
                ev = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model_name,
                      "choices": [{"index": 0, "delta": {"content": delta}, "token_ids": item, "finish_reason": finish}],
                      "usage": usage(len(prompt), len(all_ids))}
                await resp.write(f"data: {json.dumps(ev)}\n\n".encode())
        except ConnectionResetError:        # a write to a connection the client just closed
            return resp
        finally:      # the client closed the connection (handler cancelled, or a write failed): stop the request
            if not done:
                threading.Thread(target=cancel.set, daemon=True).start()
        if resp is None:
            return web.json_response({
                "id": rid, "object": "chat.completion", "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "token_ids": all_ids,
                             "finish_reason": finish}], "usage": usage(len(prompt), len(all_ids))})
        try:
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
        except ConnectionResetError:        # (the client left right after its last token)
            pass
        return resp

    async def trace(_):     # batched scheduler timeline since the last call (ZAYA_BTRACE=1), then reset
        sch = getattr(engine, "sched", None)
        tr = await asyncio.get_running_loop().run_in_executor(None, sch.take_trace) if sch is not None else {}
        return web.Response(text=json.dumps(tr), content_type="application/json")

    app.router.add_get("/health", health)
    app.router.add_get("/trace", trace)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", default="Zyphra/ZAYA1.5-8B-Diffusion")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-len", type=int, default=40960)
    ap.add_argument("--warm-temps", default="1.0,0.0")
    ap.add_argument("--batched", action="store_true", help="continuous batching (engine/batched.py)")
    ap.add_argument("--bmax", type=int, default=128, help="batched: most requests decoded at once (up to 128); more queue")
    ap.add_argument("--slot-len", type=int, default=0, help="batched: fixed KV slots of this many positions per request; "
                    "0 = every request takes what it needs from one pool")
    ap.add_argument("--kv-positions", type=int, default=0, help="batched: KV positions in the pool (40 KB each); "
                    "0 = 12,288 per request of --bmax, at least 1,277,952")
    ap.add_argument("--drafter", help="file of a trained drafter (engine/drafter.py); default: the model's own")
    a = ap.parse_args()
    if a.drafter:
        os.environ["ZAYA_DRAFTER"] = a.drafter      # read by the decoders, also in the engine process
    torch.backends.cuda.matmul.allow_tf32 = False
    # ZAYA_RENDER_PROCS=n: processes that render prompts; 0 = on the event loop (stalls every stream meanwhile)
    nproc = int(os.environ.get("ZAYA_RENDER_PROCS", "2"))
    pool = RenderPool(a.model_dir, nproc) if nproc > 0 else None
    kvp = 0 if a.slot_len else a.kv_positions or max(12288 * a.bmax, 1277952)
    if a.batched and os.environ.get("ZAYA_BPROC", "1") == "1":    # engine in a child process (engine/bproc.py)
        from .bproc import BatchedProcEngine
        eng = BatchedProcEngine(a.model_dir, bmax=a.bmax, slot_len=a.slot_len, max_len=a.max_len, kv_positions=kvp)
    elif a.batched:
        from .batched import BatchedServerEngine
        eng = BatchedServerEngine(a.model_dir, bmax=a.bmax, slot_len=a.slot_len, max_len=a.max_len, kv_positions=kvp)
    else:
        eng = Engine(a.model_dir, a.max_len)
        for t in a.warm_temps.split(","):
            if t:
                eng.decoder(float(t))
    if pool is not None:
        pool.wait()
    # handler_cancellation: a handler whose client disconnects is cancelled (it then stops its request)
    web.run_app(make_app(eng, a.model_name, pool), host="0.0.0.0", port=a.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
