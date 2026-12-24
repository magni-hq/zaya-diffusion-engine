"""Exactness of the batched engine's sampling, also while the pass shape changes (engine/batched.py, WIDE): from 22 requests a pass has 6
verify and 8 canvas rows per request instead of 8 and 16, and one wide pass that makes all 7 drafts lies between the two on the way down.

  modal run modal_apps/shape_check.py [--rounds 16] [--seed 0] [--no-controls] [--drafter FILE]

  equal      40 passes of one size: the default decoder makes the same tokens as one built with that size's shape only
  sampling   T = 1, 18 requests, the pass size goes up and down every one to three passes. Every token against the logits it was drawn
             from, the verify row its pass's lm_head wrote: its place in their CDF (likeliest first, equal logits by token id), spread
             uniformly inside its own mass, is uniform and independent of the tokens before it if sampling is exact, however the logits
             were rounded. Chi-squared over 20 bins and a z test of the mean, per shape and row. And: its place in the CDF of the eager
             reference's logits minus what a perfect sampler of the engine's logits would show there (over the whole vocabulary) is 0
             on average
  drafts     block verification needs every draft to be a sample of the logits stored for it: the same test on the drafts before every
             pass. modal_apps/verify_test.py tests the rule itself
  reference  no verdict, a size: how far the engine's distribution is from the eager reference's per token (total variation, KL), and
             the shift of the tokens' places that follows. The two add in other orders and round to BF16 at other points, so with
             enough tokens a test for equality always fails
  control    all drafts replaced by their most likely token before every pass: "sampling" and "drafts" must fail. Only drafts 6 and 7
             after a bridge pass: "drafts" must fail
  greedy     T = 0, requests join and leave so that the count crosses the switch (up to 128, down to 14): share of tokens that are not
             the reference's top choice
"sampling" and "drafts" must pass for every decoder: the shapes changing, 8 + 16 rows at every size, and a trained drafter if given. The
lowest p of each is multiplied by its number of tests (Bonferroni); below 0.01 fails. An exact engine still fails about one run in 20 with
three decoders: run another --seed then. A real fault fails there too, and gets clearer with more --rounds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ID, REPO, VOLUMES, Timer, engine_base, git_state, hf_secret, remote_env, write_result  # noqa: E402

app = modal.App("zaya-shape-check")
image = (engine_base.add_local_dir(REPO / "bench", "/root/repo/bench").add_local_dir(REPO / "engine", "/root/repo/engine")
         .add_local_file(REPO / "modal_apps" / "common.py", "/root/common.py"))


def body(ROUNDS: int, SEED: int, controls: bool, drafter: str = "") -> dict:
    import collections
    import gc
    import math
    import os

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root/repo")
    os.environ["HF_HUB_OFFLINE"] = "1"
    from bench.packet import load_rows
    from engine import batched as Bm
    from engine import ref as R
    from engine.chat import render

    path = snapshot_download(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(path)
    H = [p for p in (render(tok, r["messages"], r.get("tools")) for r in load_rows(Path("/data/packet_raw.jsonl"), allow_missing_gpqa=True)) if 40 < len(p) < 1200]
    m = R.ZayaRef(R.load_checkpoint(path), expert_mode="mxfp8", max_len=40960)
    fold = Bm.make_fold(m)
    KW = dict(bmax=128, max_out=1024, slot_len=3584, fold=fold)
    d = Bm.BatchedDecoder(m, **KW)
    d.capture()
    KEEP, WAVES = 14, (24, 14, 40, 20, 14, 128, 14, 26, 21, 19, 14, 64, 30, 14)
    res, ok = {"wide": d.WIDE, "keep": KEEP, "waves": WAVES}, True

    F64 = torch.float64

    def p_chi2(u, bins=20):
        c, e = torch.histc(u, bins, 0, 1), len(u) / bins
        return float(torch.special.gammaincc(torch.tensor((bins - 1) / 2, dtype=F64), ((c - e) ** 2 / e).sum().double().cpu() / 2))

    def p_mean(x, mean=0.5, sd=math.sqrt(1 / 12)):
        return math.erfc(abs(float(x.mean()) - mean) * math.sqrt(len(x)) / sd / math.sqrt(2))

    def table(us):
        return {k: dict(n=len(u), chi2=p_chi2(u), mean=p_mean(u)) for k, u in ((k, torch.cat(v)) for k, v in sorted(us.items())) if len(u) >= 200}

    def places(P):
        """for every token of every row: the mass above it plus half the mass equal to it (itself included), likeliest first"""
        v, ix = P.sort(-1, descending=True)
        cum = torch.cat([torch.zeros_like(v[:, :1]), v.cumsum(-1)], 1)
        n, new, last = torch.arange(v.shape[1], device=v.device).expand_as(v), torch.ones_like(v, dtype=torch.bool), torch.ones_like(v, dtype=torch.bool)
        new[:, 1:] = v[:, 1:] != v[:, :-1]
        last[:, :-1] = new[:, 1:]
        first = torch.where(new, n, 0).cummax(-1).values
        end = torch.where(last, n + 1, v.shape[1]).flip(-1).cummin(-1).values.flip(-1)
        return torch.empty_like(P).scatter_(1, ix, (cum.gather(1, first) + cum.gather(1, end)) / 2)

    @torch.no_grad()
    def sample(d, control="", n_rounds=ROUNDS, keep=18, cap=1000):
        """T = 1 through passes of changing size (one larger than the requests serves them as well): the three tests' numbers"""
        import random
        rng, kinds, col = random.Random(SEED), collections.Counter(), collections.defaultdict(list)
        us, own_u, g = collections.defaultdict(list), collections.defaultdict(list), torch.Generator(device="cuda").manual_seed(SEED)
        own, at, ids = torch.zeros(keep, cap + 16, R.V, dtype=torch.bfloat16, device="cuda"), torch.arange(keep, device="cuda"), torch.arange(R.V, device="cuda")
        rnd = lambda *n: torch.rand(*n, device="cuda", dtype=F64, generator=g)      # noqa: E731
        for rd in range(n_rounds):
            d.free_slots = list(range(128))
            P = [H[(rd * keep + i + SEED * 97) % len(H)] for i in range(keep)]
            for i, p in enumerate(P):
                d.admit(p, seed=SEED * 100000 + rd * keep + i, temperature=1.0)
            last, row = "narrow", torch.full((keep, cap + 16), -1, dtype=torch.long, device="cuda")
            while int(d.n_out[:keep].max()) < cap - 10:
                NB, n = (18, rng.choice((1, 2, 3))) if last == "wide" else (rng.choice((22, 24, 32)), rng.choice((1, 1, 2, 3)))
                for k in range(n):
                    NB = 20 if NB > 20 and k == 2 else NB       # a wide pass of a size that is only wide after another one
                    K = d.wide.nv - 1 if d.short else 7
                    if control == "drafts 6 and 7" and last == "bridge" or control == "all drafts":
                        a = 5 if control != "all drafts" else 0
                        d.tok_v[:keep, 1 + a:8] = d.dlog[:keep, a:7].argmax(-1).to(d.tok_v.dtype)
                        if control == "all drafts":
                            d.dl_ok = False
                    Q, X = torch.softmax(d.dlog[:keep, :K].double(), -1), d.tok_v[:keep, 1:1 + K].long()[..., None]
                    q = Q.gather(2, X)
                    w = (Q * (Q > q)).sum(2) + rnd(keep, K) * (Q * (Q == q)).sum(2)
                    for o in range(K):
                        us[f"draft {o + 1} of a {last} pass"].append(w[:, o])
                    s0, n0 = d.short, d.n_out[:keep].long().clone()
                    d.step(NB)
                    torch.cuda.synchronize()
                    last = "wide" if d.short else "bridge" if s0 else "narrow"
                    kinds[last] += 1
                    nv, n1 = d.nv if last == "narrow" else d.wide.nv, d.n_out[:keep].long()
                    for j in range(nv):         # token j of the pass comes from its verify row j
                        w = at[n0 + j < n1]
                        own[w, n0[w] + j], row[w, n0[w] + j] = d.logits[w * nv + j], j + 10 * (last != "narrow")
            for i, p in enumerate(P):
                t = d.out[i, :min(int(d.n_out[i]), cap)].long()
                m.reset_inplace()
                lg = m.forward(p + t[:-1].tolist(), 0, None, logits_rows="all")[0][len(p) - 1:]
                for a in range(1, len(t), 64):          # (token 0 comes from the prefill)
                    e = min(a + 64, len(t))
                    x, O, Q, r = t[a:e, None], own[i, a:e].double(), lg[a:e].double(), row[i, a:e]
                    assert bool((r >= 0).all())
                    lo, lq = torch.log_softmax(O, -1), torch.log_softmax(Q, -1)
                    po, pq, ox = lo.exp(), lq.exp(), O.gather(1, x)
                    u = (po * ((O > ox) | ((O == ox) & (ids < x)))).sum(1) + rnd(e - a) * po.gather(1, x)[:, 0]
                    for j in r.unique().tolist():
                        own_u[f"{'6-row' if j >= 10 else '8-row'} pass, row {j % 10}"].append(u[r == j])
                    mid = places(pq)
                    for k_, v_ in dict(place=mid.gather(1, x)[:, 0], expected=(po * mid).sum(1), tv=(po - pq).abs().sum(1) / 2, kl=(po * (lo - lq)).sum(1),
                                       top=(O.argmax(1) == Q.argmax(1)).double()).items():
                        col[k_].append(v_)
            while d.n_host:
                d.remove(d.n_host - 1)
        c = {k: torch.cat(v) for k, v in col.items()}
        diff, r = c["place"] - c["expected"], dict(passes=dict(kinds), tokens=len(c["place"]), sampling=table(own_u), drafts=table(us))
        r["sampling"]["reference place minus expected"] = dict(n=len(diff), shift=float(diff.mean()), mean=p_mean(diff, 0.0, float(diff.std())))
        for k in ("sampling", "drafts"):
            ps = [x[y] for x in r[k].values() for y in ("chi2", "mean") if y in x]
            r["p_" + k] = min(ps) * len(ps)          # (Bonferroni: below 0.01 = rejected)
        r["reference"] = dict(place_shift=float(c["place"].mean()) - .5, place_shift_expected=float(c["expected"].mean()) - .5, tv_mean=float(c["tv"].mean()),
                              tv_median=float(c["tv"].median()), kl_mean_nats=float(c["kl"].mean()), same_top_choice=float(c["top"].mean()))
        return r


    @torch.no_grad()
    def rounds(d, T, n_rounds):
        """[(prompt, tokens, [(first token of a pass, kind)])] of the requests that stay"""
        out, kinds = [], collections.Counter()
        for rd in range(n_rounds):
            d.free_slots = list(range(128))
            P = [H[(rd * KEEP + i + SEED * 97) % len(H)] for i in range(KEEP)]
            for i, p in enumerate(P):
                d.admit(p, seed=SEED * 1000 + rd * KEEP + i, temperature=T)
            ev, last, wave, f = [[] for _ in P], "narrow", 0, 0
            while int(d.n_out[:KEEP].max()) < 960:
                n = WAVES[wave % len(WAVES)]
                wave += 1
                while d.n_host > n:
                    d.remove(d.n_host - 1)
                while d.n_host < n:
                    f += 1
                    d.admit(H[(f * 7 + rd) % len(H)][:200], seed=9000 + f, temperature=T)
                for _ in range(3):
                    NB = d.bucket(d.n_host)
                    s0 = d.short
                    n0 = d.n_out[:KEEP].tolist()
                    d.step(NB)
                    torch.cuda.synchronize()
                    kind = "wide" if d.short else "bridge" if s0 else "narrow"
                    name = kind if kind == last or kind == "bridge" else f"first {kind} after {last}"
                    kinds[name] += 1
                    for i in range(KEEP):
                        ev[i].append((n0[i], name))
                    last = kind
            for i, p in enumerate(P):
                out.append((p, d.out[i, :int(d.n_out[i])].tolist()[:1000], ev[i]))
            while d.n_host:
                d.remove(d.n_host - 1)
        return out, kinds


    with torch.no_grad():
        # equal: same prompts and seeds, 40 passes of one size
        eq = {}
        for name, kw, nbs in (("6 + 8", dict(nv=6, canvas="8+1"), (22, 24, 32, 48, 56, 96, 128)), ("8 + 16", dict(nv=8), (1, 4, 8, 18, 19, 20))):
            e = Bm.BatchedDecoder(m, buckets=list(nbs), **{**KW, "slot_len": 2048}, **kw)
            e.capture()
            for nb in nbs:
                o = []
                for x in (d, e):
                    x.free_slots = list(range(128))
                    for i in range(nb):
                        x.admit(H[i][:600], seed=i, temperature=float(i % 4 != 3))
                    for _ in range(40):
                        x.step(nb)
                    torch.cuda.synchronize()
                    n = x.n_out[:nb].clone()        # (what follows a request's last token is an earlier request's)
                    o.append((x.out[:nb, :400].masked_fill(torch.arange(400, device="cuda") >= n[:, None], -1), n, x.tok_v[:nb, :6].clone()))
                    while x.n_host:
                        x.remove(x.n_host - 1)
                eq[f"{name} at {nb}"] = all(torch.equal(a, b) for a, b in zip(*o))
            del e, x
            gc.collect(); torch.cuda.empty_cache()
        res["equal"] = eq
        ok &= all(eq.values())
        print("EQUAL", eq, flush=True)

        def verdict(name, d):
            nonlocal ok
            x = res[name] = sample(d)
            x["ok"] = min(x["p_sampling"], x["p_drafts"]) > 0.01
            ok &= x["ok"]
            print(name, x["ok"], x["p_sampling"], x["p_drafts"], x["reference"], flush=True)

        verdict("changing shapes", d)
        for control in ("drafts 6 and 7", "all drafts") if controls else ():
            x = res["control: " + control] = sample(d, control, max(2, ROUNDS // 4))
            x["ok"] = x["p_drafts"] < 1e-6 and (control != "all drafts" or x["p_sampling"] < 1e-6)       # (a control that is caught)
            ok &= x["ok"]
            print("control", control, x["ok"], x["p_sampling"], x["p_drafts"], flush=True)

        def greedy(d):
            runs, kinds = rounds(d, 0.0, max(3, ROUNDS // 2))
            n, far, gaps = 0, [], []
            for i, (p, t, ev) in enumerate(runs):
                m.reset_inplace()
                lg, _ = m.forward(p + t[:-1], 0, None, logits_rows="all")
                lg = lg[len(p) - 1:]
                gap = lg.max(-1).values - lg.gather(1, torch.tensor(t, device="cuda")[:, None])[:, 0]
                n, gaps = n + len(t), gaps + gap[gap > 0].tolist()
                far += [(i, j, [k for a, k in ev if a <= j][-1:], round(float(gap[j]), 1)) for j in (gap > 7).nonzero()[:, 0].tolist()]
            return dict(requests=len(runs), tokens=n, share=round(len(gaps) / n, 5), gap_max=max(gaps, default=0), far_n=len(far), far=far, passes=dict(kinds))

        res["greedy"] = greedy(d)
        del d
        gc.collect(); torch.cuda.empty_cache()
        os.environ["ZAYA_WIDE"] = "0"
        d = Bm.BatchedDecoder(m, **KW)
        d.capture()
        res["greedy, 8 + 16 rows"] = greedy(d)
        verdict("8 + 16 rows", d)
        if drafter:
            del d
            gc.collect(); torch.cuda.empty_cache()
            d = Bm.BatchedDecoder(m, drafter=drafter, **KW)
            d.capture()
            verdict("trained drafter", d)
    res["ok"] = ok
    return res


@app.function(image=image, gpu="B200", volumes=VOLUMES, secrets=[hf_secret], timeout=3600)
def check_b200(rounds: int, seed: int, controls: bool, drafter: str) -> dict:
    return {"env": remote_env(), **body(rounds, seed, controls, drafter)}


@app.local_entrypoint()
def main(rounds: int = 16, seed: int = 0, controls: bool = True, drafter: str = ""):
    gs = git_state()
    with Timer() as t:
        out = check_b200.remote(rounds, seed, controls, drafter)
    out["git"], out["remote_wall_s"] = gs, t.s
    for k, v in out.items():
        if isinstance(v, dict) and "p_sampling" in v:
            print(f"{k}: {'ok' if v['ok'] else 'FAILED'}, sampling p = {v['p_sampling']:.3g}, drafts p = {v['p_drafts']:.3g}; "
                  f"{v['tokens']} tokens, per token {100 * v['reference']['tv_mean']:.2f}% total variation from the reference")
        elif k.startswith("greedy"):
            print(f"{k}: {100 * v['share']:.2f}% of {v['tokens']} tokens are not the reference's top choice")
    print("equal:", out["equal"])
    print("shape check", "OK" if out["ok"] else "FAILED")
    print(f"wrote {write_result('shapecheck_B200', out)}")
