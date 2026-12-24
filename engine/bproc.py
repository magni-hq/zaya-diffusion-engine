"""Batched serving with the engine in a child process (ZAYA_BPROC=1, `python -m engine.server --batched`).

The HTTP process (aiohttp event loop, chat-template rendering, incremental detokenization, SSE writes) and the engine
process (scheduler loop replaying the decode graphs + prefill thread launching ~400 kernels per prompt) no longer
share one GIL. In one process the streaming work of 30+ concurrent requests (one SSE chunk per request per pass)
competed with the host-bound prefill thread: short-prompt prefills took 30-55 ms instead of 13-17, which delayed
first tokens and the completions that release the next requests. vLLM runs its engine core in its own process too.

Protocol over one multiprocessing Pipe (pickled tuples):
  parent -> child  ("req", rid, prompt, max_new, temperature, seed) | ("cancel", rid) |
                   ("trace",) | ("stop",)
  child -> parent  ("ready", longest prompt) | ("tok", [(rid, tokens), ...], passes, pass_rows)   one message per drained pass
                   | ("done", rid, taus, error) | ("trace", dict) | ("fatal", error)   the engine stopped for good
Tokens of a request always arrive before its "done" (the loop flushes each drain's tokens before it retires).
"""

from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import threading
import time

from . import ref as R


def _child(conn, model_dir: str, bmax: int, slot_len: int, max_out: int, max_len: int, kv_positions: int):
    import faulthandler
    import signal

    import torch
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    from .batched import BatchedDecoder, Req, Scheduler
    t = R.load_checkpoint(model_dir)
    m = R.ZayaRef(t, expert_mode="mxfp8", max_len=max_len)
    del t
    torch.cuda.empty_cache()
    dec = BatchedDecoder(m, bmax=bmax, slot_len=slot_len, max_out=max_out, kv_positions=kv_positions)
    dec.capture()
    dec.warmup_prefill()
    sch = Scheduler(dec)
    send_lock = threading.Lock()
    buf_lock = threading.Lock()
    buf: list = []

    def send(msg):
        with send_lock:
            conn.send(msg)

    def flush():
        with send_lock:      # pop + send atomically: a request's tokens are on the wire before its "done"
            with buf_lock:
                if not buf:
                    return
                batch = list(buf)
                buf.clear()
            conn.send(("tok", batch, sch.passes, sch.pass_rows))

    sch.on_drain = flush
    sch.on_fatal = lambda e: send(("fatal", repr(e)))
    sch.start()

    live: dict = {}

    def waiter(rid, r):
        r.done.wait()
        live.pop(rid, None)
        flush()
        send(("done", rid, list(r.taus), repr(r.error) if r.error else None))

    send(("ready", dec.max_prompt))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg[0] == "req":
            _, rid, prompt, max_new, temperature, seed, *t_in = msg

            def push(toks, rid=rid):
                with buf_lock:
                    buf.append((rid, list(toks)))
            r = Req(prompt, max_new, temperature, seed, push)
            r.t_in = tuple(t_in[0]) if t_in and t_in[0] else None
            live[rid] = r
            threading.Thread(target=waiter, args=(rid, r), daemon=True).start()
            sch.submit(r)
        elif msg[0] == "cancel":
            r = live.get(msg[1])
            if r is not None:
                sch.cancel(r)
        elif msg[0] == "trace":
            send(("trace", sch.take_trace()))
        elif msg[0] == "stop":
            break
    sch.stop = True


class _Pending:
    __slots__ = ("push", "toks", "taus", "error", "ev")

    def __init__(self, push):
        self.push = push
        self.toks: list = []
        self.taus: list = []
        self.error = None
        self.ev = threading.Event()


class _SchedProxy:
    """engine.sched for the server's /trace and /metrics: trace fetched from the child, pass counters cached"""

    def __init__(self, eng):
        self.eng = eng
        self.passes = 0
        self.pass_rows = 0

    def take_trace(self) -> dict:
        return self.eng.request_trace()


class BatchedProcEngine:
    """engine/server.py's Engine interface (render, metrics_text, run); the batched engine runs in a child process"""

    takes_t_in = True      # run(..., t_in=(received, rendered)): request ingress times for the scheduler trace

    def __init__(self, model_dir: str, bmax: int = 48, slot_len: int = 26624, max_out: int = 4096,
                 max_len: int = 40960, kv_positions: int = 0):
        import faulthandler
        import signal
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.max_out = max_out
        self.fatal: str | None = None       # why the engine cannot serve any more (/health: 503)
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, model_dir, bmax, slot_len, max_out, max_len, kv_positions),
                                daemon=True)
        self.proc.start()
        child.close()       # so that recv() sees the end of a child that dies
        try:
            msg = self.conn.recv()
        except (EOFError, OSError):
            self.proc.join(timeout=30)
            raise RuntimeError(f"engine process exited during startup (exit code {self.proc.exitcode})") from None
        assert msg[0] == "ready", msg
        self.max_prompt = msg[1]
        self.sched = _SchedProxy(self)
        self.pending: dict = {}
        self.ids = itertools.count()
        self.send_lock = threading.Lock()
        self.lock = threading.Lock()
        self.trace_ev = threading.Event()
        self.trace_res = None
        self.counters = {"drafts": 0, "accepted": 0, "per_pos": [0] * R.NDRAFT, "gen_tokens": 0, "prompt_tokens": 0}
        self.verbose = os.environ.get("ZAYA_BATCHED_LOG", "1") == "1"
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while True:
            try:
                msg = self.conn.recv()
            except (EOFError, OSError):
                self.fatal = self.fatal or "engine process exited"
                self.log(f"fatal: {self.fatal}")
                for p in list(self.pending.values()):
                    p.error = RuntimeError("engine process exited")
                    p.ev.set()
                return
            kind = msg[0]
            if kind == "tok":
                for rid, toks in msg[1]:
                    p = self.pending.get(rid)
                    if p is not None:
                        p.toks.extend(toks)
                        if p.push:
                            p.push(toks)
                self.sched.passes, self.sched.pass_rows = msg[2], msg[3]
            elif kind == "done":
                p = self.pending.pop(msg[1], None)
                if p is not None:
                    p.taus = msg[2]
                    p.error = RuntimeError(msg[3]) if msg[3] else None
                    p.ev.set()
            elif kind == "fatal":
                self.fatal = msg[1]
                self.log(f"fatal: {self.fatal}")
            elif kind == "trace":
                self.trace_res = msg[1]
                self.trace_ev.set()

    def _send(self, msg):
        with self.send_lock:
            self.conn.send(msg)

    def request_trace(self) -> dict:
        self.trace_ev.clear()
        self._send(("trace",))
        self.trace_ev.wait(timeout=120)
        return self.trace_res or {}

    def render(self, body: dict) -> list[int]:
        from .chat import render as render_chat
        return render_chat(self.tok, body["messages"], body.get("tools"), **(body.get("chat_template_kwargs") or {}))

    def log(self, msg: str):
        if self.verbose:
            print(f"[bproc {time.time():.3f}] {msg}", flush=True)

    def metrics_text(self) -> str:
        c = self.counters
        lines = [f"vllm:spec_decode_num_drafts_total {c['drafts']}",
                 f"vllm:spec_decode_num_accepted_tokens_total {c['accepted']}",
                 f"vllm:generation_tokens_total {c['gen_tokens']}",
                 f"vllm:prompt_tokens_total {c['prompt_tokens']}",
                 f"zaya:batched_passes_total {self.sched.passes}",
                 f"zaya:batched_pass_requests_total {self.sched.pass_rows}"]
        lines += [f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="{i}"}} {v}'
                  for i, v in enumerate(c["per_pos"])]
        return "\n".join(lines) + "\n"

    def fit(self, n_prompt: int, max_tokens: int | None) -> int:
        from .chat import fit_request
        return fit_request(n_prompt, max_tokens, self.max_prompt, self.max_out)

    def run(self, prompt: list[int], max_tokens: int, temperature: float, seed: int, push, cancel,
            t_in=None):
        t0 = time.time()
        rid = next(self.ids)
        p = _Pending(push)
        self.pending[rid] = p
        t_in = (*t_in, time.perf_counter()) if t_in else None
        try:
            self._send(("req", rid, list(prompt), max_tokens, float(temperature), seed, t_in))
        except OSError:
            self.fatal = self.fatal or "engine process exited"
        if self.fatal:      # (checked after p is in pending: the reader thread fails what it finds there)
            self.pending.pop(rid, None)
            raise RuntimeError(self.fatal)
        cancel.attach(lambda: self.fatal or self._send(("cancel", rid)))
        p.ev.wait()
        self.log(f"req {len(prompt)} tok: total {time.time() - t0:.2f} s out {len(p.toks)}")
        if p.error:
            raise p.error
        toks, taus = p.toks[:max_tokens], p.taus
        with self.lock:
            c = self.counters
            c["prompt_tokens"] += len(prompt)
            c["gen_tokens"] += len(toks)
            c["drafts"] += len(taus)
            c["accepted"] += sum(taus)
            for tau in taus:
                for i in range(tau):
                    c["per_pos"][i] += 1
        return toks
