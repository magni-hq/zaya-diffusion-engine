"""engine/chat.py without a model: incremental detokenization, request checks, cancellation.

  python tests/test_chat_requests.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.chat import Cancel, Detokenizer, fit_request, normalize, parse_request  # noqa: E402


class ByteTok:
    """byte-fallback decoding like the model's tokenizer: ids < 256 are bytes, an invalid run gives one U+FFFD per byte"""
    words = {300: " hi", 301: "x", 302: " \u65e5"}

    def decode(self, ids):
        out, run = "", b""

        def flush(r):
            try:
                return r.decode()
            except UnicodeDecodeError:
                return "\ufffd" * len(r)
        for i in ids:
            if i < 256:
                run += bytes([i])
            else:
                out, run = out + flush(run) + self.words[i], b""
        return out + flush(run)


def test_detokenizer():
    rng, tok = random.Random(0), ByteTok()
    for _ in range(20000):
        ids = []
        for _ in range(rng.randrange(1, 30)):
            ids += list(rng.choice("\U00012000\u16a0\U0001FAE8").encode()) if rng.random() < 0.5 \
                else [rng.choice((300, 301, 302))]
        ids = ids[:rng.randrange(1, len(ids) + 1)]       # (may end inside a character: max_tokens)
        d, i, text = Detokenizer(tok), 0, ""
        while i < len(ids):
            n = rng.randrange(1, 9)
            text += d.add(ids[i:i + n], flush=i + n >= len(ids))
            i += n
        k = len(ids)                # (an incomplete last character also spoils the whole byte run in decode())
        while k and tok.decode(ids[:k]).endswith("\ufffd"):
            k -= 1
        full = tok.decode(ids[:k])
        assert text.startswith(full) and not text[len(full):].strip("\ufffd") and (k < len(ids)) == (text != full)


def refused(fn, *a):
    try:
        fn(*a)
    except ValueError:
        return True
    return False


def test_requests():
    m = {"messages": [{"role": "user", "content": "x"}]}
    assert parse_request(m) == (None, 1.0, 0)
    assert parse_request({**m, "max_completion_tokens": 5, "temperature": 0, "seed": -1, "top_p": 1.0, "stop": None}) \
        == (5, 0.0, -1)
    for k, v in {"top_p": 0.5, "top_k": 20, "n": 2, "stop": ["x"], "logprobs": True, "seed": 2**70, "max_tokens": 0,
                 "temperature": float("nan"), "messages": []}.items():
        assert refused(parse_request, {**m, k: v}), k
    assert refused(parse_request, [m])
    assert parse_request({**m, "temperature": 1e-8})[1] == 0.01
    parts = [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
    parse_request({"messages": parts})
    assert normalize(parts)[0]["content"] == "a\nb"
    assert refused(parse_request, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})
    assert fit_request(22440, None, 22440, 4096) == 4096
    assert refused(fit_request, 22441, 1, 22440, 4096) and refused(fit_request, 5, 4097, 22440, 4096)
    assert refused(fit_request, 0, 1, 22440, 4096)
    assert fit_request(40000, None, 40960, 8192, 40704) == 704 and refused(fit_request, 40000, 705, 40960, 8192, 40704)


def test_cancel():
    for attach_first in (True, False):
        c, n = Cancel(), []
        for f in ((lambda: c.attach(lambda: n.append(1))), c.set)[::1 if attach_first else -1]:
            f()
        assert n == [1] and c.is_set


if __name__ == "__main__":
    test_detokenizer()
    test_requests()
    test_cancel()
    print("ok")
