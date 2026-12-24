"""One benchmark client for every engine (vLLM recipe, vLLM AR, ours).

Talks to an OpenAI-compatible /v1/chat/completions endpoint with streaming, timestamps every chunk, and scrapes the
server's Prometheus /metrics around each request so speculative-decoding counters (drafts, accepted per position)
are attributed per prompt at concurrency 1.

Decode-time definition (identical for every engine):
  per request   decode_time   = t(last generated chunk) - t(first generated chunk)
                decode_tokens = completion_tokens - tokens carried by the first chunk
  run (conc=1)  decode_tok_s  = sum(decode_tokens) / sum(decode_time)
Prefill (and the token it emits) is excluded, matching "decode time only".
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field

import aiohttp

_METRIC_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)$")
_KEEP = ("spec_decode", "generation_tokens", "prompt_tokens", "request_decode_time", "num_preemptions",
         "zaya", "single_forward", "draft")


def parse_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _METRIC_RE.match(line.strip())
        if not m or not any(k in m.group(1) for k in _KEEP):
            continue
        labels = m.group(2) or ""
        labels = re.sub(r',?model_name="[^"]*"', "", labels).replace("{,", "{")
        labels = re.sub(r',?engine="[^"]*"', "", labels).replace("{,", "{")
        key = m.group(1) + ("" if labels in ("", "{}") else labels)
        try:
            out[key] = out.get(key, 0.0) + float(m.group(3))
        except ValueError:
            pass
    return out


def metrics_delta(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {k: b[k] - a.get(k, 0.0) for k in b if b[k] - a.get(k, 0.0) != 0.0}


def spec_summary(delta: dict[str, float]) -> dict:
    """Derive tokens/pass and per-position acceptance from vLLM spec-decode counters (if present)."""
    def get(name):
        return next((v for k, v in delta.items() if k.startswith(name) and "{" not in k), None)

    drafts = get("vllm:spec_decode_num_drafts")
    draft_toks = get("vllm:spec_decode_num_draft_tokens")
    acc = get("vllm:spec_decode_num_accepted_tokens")
    per_pos = {}
    for k, v in delta.items():
        if k.startswith("vllm:spec_decode_num_accepted_tokens_per_pos"):
            m = re.search(r'position="(\d+)"', k)
            if m:
                per_pos[int(m.group(1))] = v
    if not drafts:
        return {}
    return {
        "num_passes": drafts,
        "num_draft_tokens": draft_toks,
        "num_accepted": acc,
        "drafts_accepted_per_pass": acc / drafts if acc is not None else None,
        "tokens_per_pass": 1.0 + acc / drafts if acc is not None else None,
        "accept_rate_by_position": [per_pos[i] / drafts for i in sorted(per_pos)],
    }


@dataclass
class ReqResult:
    id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    first_chunk_tokens: int = 1
    t_send: float = 0.0
    t_first: float = 0.0
    t_last: float = 0.0
    n_chunks: int = 0
    finish_reason: str | None = None
    output_sha256: str = ""           # of the streamed text, chunk by chunk (depends on the chunk boundaries)
    token_ids_sha256: str = ""        # of the token id sequence only (4-byte little-endian each; "" = no ids sent)
    error: str | None = None
    server_metrics_delta: dict = field(default_factory=dict)
    spec: dict = field(default_factory=dict)
    token_ids: list | None = None
    chunk_token_counts: list | None = None
    chunks: list | None = None        # with capture_ids: [seconds after sending, tokens, text] per streamed chunk

    @property
    def decode_time(self) -> float:
        return max(self.t_last - self.t_first, 0.0)

    @property
    def decode_tokens(self) -> int:
        return max(self.completion_tokens - self.first_chunk_tokens, 0)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["decode_time_s"] = self.decode_time
        d["decode_tokens"] = self.decode_tokens
        d["ttft_s"] = self.t_first - self.t_send
        d["decode_tok_s"] = self.decode_tokens / self.decode_time if self.decode_time > 0 else None
        return d


async def _scrape(session: aiohttp.ClientSession, base: str) -> dict[str, float]:
    try:
        async with session.get(f"{base}/metrics") as r:
            return parse_metrics(await r.text())
    except Exception:
        return {}


async def run_one(session, base, model, row, max_tokens, temperature, top_p, seed, scrape,
                  capture_ids: bool = False) -> ReqResult:
    res = ReqResult(id=row["id"], token_ids=[] if capture_ids else None,
                    chunk_token_counts=[] if capture_ids else None, chunks=[] if capture_ids else None)
    body = {
        "model": model,
        "messages": row["messages"],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "return_token_ids": True,
    }
    if seed is not None:
        body["seed"] = seed
    if row.get("tools"):
        body["tools"] = row["tools"]
    before = await _scrape(session, base) if scrape else {}
    h, h_ids = hashlib.sha256(), hashlib.sha256()
    n_ids = 0
    prev_completion = 0
    res.t_send = time.perf_counter()
    try:
        async with session.post(f"{base}/v1/chat/completions", json=body) as resp:
            if resp.status != 200:
                res.error = f"HTTP {resp.status}: {(await resp.text())[:500]}"
                return res
            buf = b""
            async for raw in resp.content:
                buf += raw
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        continue
                    now = time.perf_counter()
                    ev = json.loads(payload)
                    if ev.get("error"):
                        res.error = json.dumps(ev["error"])[:500]
                    usage = ev.get("usage") or {}
                    generated = False
                    for ch in ev.get("choices") or []:
                        delta = ch.get("delta") or {}
                        tok_ids = ch.get("token_ids") or delta.get("token_ids")
                        piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "") + \
                                (delta.get("reasoning") or "") + json.dumps(delta.get("tool_calls") or "")
                        if tok_ids:
                            n_ids += len(tok_ids)
                            h_ids.update(b"".join(t.to_bytes(4, "little") for t in tok_ids))
                            if res.token_ids is not None:
                                res.token_ids.extend(tok_ids)
                                res.chunk_token_counts.append(len(tok_ids))
                                res.chunks.append([round(now - res.t_send, 6), len(tok_ids),
                                                   (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                                                   + (delta.get("reasoning") or "")])
                        if tok_ids or piece.strip('"'):
                            generated = True
                            h.update(piece.encode())
                        if ch.get("finish_reason"):
                            res.finish_reason = ch["finish_reason"]
                    ct = usage.get("completion_tokens")
                    if ct is not None and ct > prev_completion:
                        generated = True
                    if generated:
                        if res.n_chunks == 0:
                            res.t_first = now
                            if ct:
                                res.first_chunk_tokens = ct
                        res.t_last = now
                        res.n_chunks += 1
                    if ct is not None:
                        prev_completion = ct
                        res.completion_tokens = ct
                    if usage.get("prompt_tokens"):
                        res.prompt_tokens = usage["prompt_tokens"]
    except Exception as e:  # noqa: BLE001
        res.error = repr(e)
    res.output_sha256 = h.hexdigest()
    res.token_ids_sha256 = h_ids.hexdigest() if n_ids else ""
    if scrape:
        res.server_metrics_delta = metrics_delta(before, await _scrape(session, base))
        res.spec = spec_summary(res.server_metrics_delta)
    return res


async def run_benchmark(base: str, model: str, rows: list[dict], concurrency: int = 1, max_tokens: int = 4096,
                        temperature: float = 1.0, top_p: float = 1.0, seed0: int | None = 0,
                        log=print, capture_ids: bool = False) -> tuple[list[ReqResult], dict]:
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    # aiohttp's default connector allows 100 connections at once, which would cap the load
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        start_metrics = await _scrape(session, base)
        sem = asyncio.Semaphore(concurrency)
        scrape_each = concurrency == 1
        results: list[ReqResult] = []

        async def worker(i, row):
            async with sem:
                r = await run_one(session, base, model, row, max_tokens, temperature, top_p,
                                  None if seed0 is None else seed0 + i, scrape_each, capture_ids)
                results.append(r)
                tps = r.as_dict()["decode_tok_s"]
                log(f"[{len(results)}/{len(rows)}] {r.id[:60]:60s} in={r.prompt_tokens:6d} out={r.completion_tokens:5d} "
                    f"dec={r.decode_time:7.2f}s tok/s={tps if tps is None else round(tps, 1)} "
                    f"tpp={r.spec.get('tokens_per_pass')} err={r.error}")

        t0 = time.perf_counter()
        await asyncio.gather(*(worker(i, row) for i, row in enumerate(rows)))
        wall = time.perf_counter() - t0
        run_delta = metrics_delta(start_metrics, await _scrape(session, base))
    order = {row["id"]: i for i, row in enumerate(rows)}
    results.sort(key=lambda r: order.get(r.id, 0))
    ok = [r for r in results if not r.error]
    agg = {
        "n_requests": len(rows),
        "n_ok": len(ok),
        "wall_s": wall,
        "total_completion_tokens": sum(r.completion_tokens for r in ok),
        "total_decode_tokens": sum(r.decode_tokens for r in ok),
        "total_decode_time_s": sum(r.decode_time for r in ok),
        "decode_tok_s": (sum(r.decode_tokens for r in ok) / sum(r.decode_time for r in ok)) if ok else None,
        "mean_request_decode_tok_s": (sum(r.decode_tokens / r.decode_time for r in ok if r.decode_time > 0)
                                      / max(1, sum(1 for r in ok if r.decode_time > 0))),
        "spec": spec_summary(run_delta),
        "server_metrics_delta": run_delta,
    }
    if concurrency > 1 and ok:
        t_first = min(r.t_first for r in ok)
        t_last = max(r.t_last for r in ok)
        agg["output_tok_s_wall"] = agg["total_completion_tokens"] / wall
        agg["decode_span_tok_s"] = agg["total_decode_tokens"] / (t_last - t_first)
    return results, agg
