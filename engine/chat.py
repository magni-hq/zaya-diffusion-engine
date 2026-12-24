"""Prompt rendering identical to vLLM's chat path: tool-call arguments given as JSON strings are parsed to dicts,
the chat template renders text with the generation prompt, and the text is encoded without special tokens.
Also the request checks of engine/server.py (parse_request, fit_request)."""

from __future__ import annotations

import json
import math
import threading


class Detokenizer:
    """Incremental detokenization: add(token ids) -> the new text. A character whose UTF-8 bytes are spread over
    several tokens decodes to U+FFFD until its last byte arrives, so the (at most 3) tokens of an incomplete last
    character are held back until it is complete, or flush=True: the request's last tokens. Decoding starts at an
    earlier commit point at least 6 tokens back, never inside a character."""

    def __init__(self, tok):
        self.tok = tok
        self.ids: list[int] = []
        self.done = [0]          # commit points: the text of ids[:done[-1]] has been returned

    def add(self, ids: list[int], flush: bool = False) -> str:
        self.ids.extend(ids)
        start, n = self.done[-1], len(self.ids)
        while len(self.done) > 1 and self.done[1] <= start - 6:
            self.done.pop(0)
        base = self.done[0]
        for end in range(n, max(start, n - 3) - 1, -1):
            text = self.tok.decode(self.ids[base:end])
            if end == start or not text.endswith("\ufffd"):
                break
        else:                    # not an incomplete character: these tokens have no valid text
            end, text = n, self.tok.decode(self.ids[base:n])
        text = text[len(self.tok.decode(self.ids[base:start])):]
        if flush and end < n:
            text, end = text + self.tok.decode(self.ids[end:]), n
        if end > start:
            self.done.append(end)
        return text


class Cancel:
    """set() when the client of a request is gone; the engine serving it attaches what stops the request"""

    def __init__(self):
        self.lock = threading.Lock()
        self.is_set = False
        self.fn = None

    def set(self):
        with self.lock:
            self.is_set, fn = True, self.fn
        if fn is not None:
            fn()

    def attach(self, fn):
        with self.lock:
            self.fn, now = fn, self.is_set
        if now:
            fn()


def normalize(messages: list[dict]) -> list[dict]:
    out = []
    for msg in messages:
        msg = dict(msg)
        if isinstance(msg.get("content"), list):      # the template takes a string (it would print the list)
            msg["content"] = "\n".join(p if isinstance(p, str) else p["text"] for p in msg["content"])
        if msg.get("tool_calls"):
            calls = []
            for tc in msg["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except json.JSONDecodeError:
                        pass
                calls.append(tc)
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def render(tok, messages: list[dict], tools=None, **template_kwargs) -> list[int]:
    text = tok.apply_chat_template(normalize(messages), tools=tools, add_generation_prompt=True, tokenize=False,
                                   **template_kwargs)
    return tok.encode(text, add_special_tokens=False)


# sampling / output options that would change the output and are not implemented: field -> values that mean "off"
_UNSUPPORTED = {"top_p": (1,), "top_k": (0, -1), "min_p": (0,), "n": (1,), "best_of": (1,), "stop": ("", []),
                "stop_token_ids": ([],), "presence_penalty": (0,), "frequency_penalty": (0,), "repetition_penalty": (1,),
                "logit_bias": ({},), "logprobs": (False,), "top_logprobs": (0,), "ignore_eos": (False,),
                "min_tokens": (0,), "response_format": ({"type": "text"},), "tool_choice": ("auto", "none")}


def _number(body: dict, name: str, integer: bool = False):
    """body[name] as a finite number (None if absent / null); ValueError otherwise"""
    v = body.get(name)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (isinstance(v, float) and not math.isfinite(v)) \
            or (integer and v != int(v)):
        raise ValueError(f"{name} must be {'an integer' if integer else 'a finite number'}, got {v!r:.80}")
    return int(v) if integer else float(v)


def parse_request(body) -> tuple[int | None, float, int]:
    """(max_tokens or None, temperature, seed) of a chat request body; ValueError (-> HTTP 400) on anything malformed
    or not implemented, before any work starts"""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages must be a non-empty list")
    for m in msgs:
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise ValueError("every message must be an object with a role")
        if not isinstance(m.get("content"), (str, list, type(None))):
            raise ValueError("message content must be a string or a list of parts")
        for p in m["content"] if isinstance(m.get("content"), list) else ():
            if not isinstance(p, str) and not (isinstance(p, dict) and p.get("type") == "text"
                                               and isinstance(p.get("text"), str)):
                raise ValueError("only text parts are supported in message content")
    if not isinstance(body.get("chat_template_kwargs"), (dict, type(None))):
        raise ValueError("chat_template_kwargs must be an object")
    if not isinstance(body.get("tools"), (list, type(None))):
        raise ValueError("tools must be a list")
    for name, off in _UNSUPPORTED.items():
        if body.get(name) is not None and body[name] not in off:
            raise ValueError(f"{name}={body[name]!r:.80} is not supported by this server")
    max_tokens = _number(body, "max_tokens" if body.get("max_tokens") is not None else "max_completion_tokens", True)
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be at least 1, got {max_tokens}")
    temperature = _number(body, "temperature")
    temperature = 1.0 if temperature is None else temperature
    if not 0 <= temperature <= 100:
        raise ValueError(f"temperature must be between 0 and 100, got {temperature}")
    if 0 < temperature < 0.01:
        temperature = 0.01        # as vLLM: logits / T overflow below (garbage tokens at 1e-8)
    seed = _number(body, "seed", True) or 0
    if not -2**63 <= seed < 2**64:
        raise ValueError("seed must fit in 64 bits")
    return max_tokens, temperature, seed


def fit_request(n_prompt: int, max_tokens: int | None, max_prompt: int, max_new: int, total: int | None = None) -> int:
    """max new tokens of a request (default 4096, or what fits) against the engine's limits; ValueError (-> HTTP 400)
    if it cannot be served. total: limit on prompt + new tokens"""
    if n_prompt < 1:
        raise ValueError("the prompt is empty (0 tokens)")
    if total is not None:
        max_prompt, max_new = min(max_prompt, total - (max_tokens or 1)), min(max_new, max(total - n_prompt, 1))
    if n_prompt > max_prompt:
        raise ValueError(f"the prompt has {n_prompt} tokens; this server takes at most {max_prompt}"
                         + (f" with {max_tokens or 1} new tokens" if total is not None else ""))
    if max_tokens is not None and max_tokens > max_new:
        raise ValueError(f"max_tokens={max_tokens} is above this server's limit of {max_new}")
    return min(4096, max_new) if max_tokens is None else max_tokens
