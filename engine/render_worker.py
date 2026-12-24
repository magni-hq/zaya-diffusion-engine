"""Prompt-rendering worker process of engine/server.py (RenderPool): reads length-prefixed pickled request bodies on
stdin, writes length-prefixed pickled ("ok", token ids) / ("err", message) on stdout, and ends with its stdin. Imports
only the tokenizer (no torch / CUDA).

  python -m engine.render_worker <tokenizer dir>
"""

from __future__ import annotations

import pickle
import struct
import sys


def send(f, obj):
    b = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    f.write(struct.pack("<I", len(b)) + b)
    f.flush()


def receive(f):
    h = f.read(4)
    if len(h) < 4:
        raise EOFError
    return pickle.loads(f.read(struct.unpack("<I", h)[0]))


def main():
    sys.modules["torch"] = None       # transformers then imports only its tokenizer part (0.4 GB instead of 3.4, same ids)
    from transformers import AutoTokenizer

    from .chat import render
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    rin, wout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        try:
            body = receive(rin)
        except EOFError:
            return
        try:
            res = ("ok", render(tok, body["messages"], body.get("tools"), **(body.get("chat_template_kwargs") or {})))
        except Exception as e:  # noqa: BLE001
            res = ("err", repr(e))
        send(wout, res)


if __name__ == "__main__":
    main()
