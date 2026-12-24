"""High-power exactness test of block verification on GPU: fused Triton verifier vs torch implementation vs the exact
(tau, Y) joint distribution, on several synthetic cases with spread-out acceptance.

  modal run modal_apps/verify_test.py --trials 200000
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, Timer, git_state, remote_env, vllm_base, write_result  # noqa: E402

app = modal.App("zaya-verify-test")
image = (vllm_base.add_local_dir(REPO / "engine", "/root/repo/engine")
         .add_local_file(REPO / "modal_apps" / "common.py", "/root/common.py"))


def exact_joint(tl_, dl_, X, T):
    import torch
    P = torch.softmax(tl_.double() / T, -1)
    Q = torch.softmax(dl_.double() / T, -1)
    w = [1.0]
    for i in range(7):
        w.append(min(1.0, w[-1] * float(P[i, X[i]] / Q[i, X[i]])))
    h = []
    for i in range(1, 8):
        if i < 7:
            S = float(torch.clamp(w[i] * P[i] - Q[i], min=0).sum())
            den = S + 1 - w[i]
            h.append(S / den if den > 0 else 1.0)
        else:
            h.append(w[7])
    ptau = []
    for i in range(8):
        pr = h[i - 1] if i >= 1 else 1.0
        for j in range(i + 1, 8):
            pr *= 1 - h[j - 1]
        ptau.append(pr)
    V = P.shape[1]
    joint = torch.zeros(8, V, dtype=torch.float64)
    for i in range(8):
        res = P[7] if i == 7 else torch.clamp(w[i] * P[i] - Q[i], min=0)
        if float(res.sum()) <= 0:
            res = P[i]
        joint[i] = ptau[i] * res / res.sum()
    return joint, ptau


def chi2_p(counts, joint, n):
    stat, dof = 0.0, -1
    flat_c, flat_p = counts.flatten().tolist(), joint.flatten().tolist()
    for c, p in zip(flat_c, flat_p):
        e = p * n
        if e >= 5:
            stat += (c - e) ** 2 / e
            dof += 1
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return stat, dof, 0.5 * math.erfc(z / math.sqrt(2))


def body(trials: int) -> dict:
    import torch
    sys.path.insert(0, "/root/repo")
    from engine.kernels.verify import Verifier
    from engine.sampling import block_verify

    dev = "cuda"
    out = {"env": remote_env(), "cases": []}
    for case in range(3):
        g = torch.Generator(device=dev).manual_seed(100 + case)
        Vs = 48
        tl_ = (torch.randn(8, Vs, device=dev, generator=g) * 1.5).to(torch.bfloat16).float()   # bf16-exact values
        dl_ = tl_[:7] * (0.3 + 0.3 * case) + torch.randn(7, Vs, device=dev, generator=g) * 1.0
        Q = torch.softmax(dl_.double(), -1)
        tok = torch.zeros(24, dtype=torch.int64, device=dev)
        # drafts chosen with decent acceptance so that tau spreads over several values
        P = torch.softmax(tl_.double(), -1)
        tok[1:8] = torch.stack([torch.argmax(P[i] * Q[i]) for i in range(7)])
        X = tok[1:8].tolist()
        joint, ptau = exact_joint(tl_, dl_, X, 1.0)
        res = {"case": case, "ptau_exact": [round(p, 5) for p in ptau]}
        # fused kernel, with fp32 and with bf16 target logits (same values; the engine passes bf16 lm_head output)
        fused_counts = {}
        for tname, tgt in (("fused", tl_), ("fused_bf16", tl_.to(torch.bfloat16))):
            ver = Verifier(Vs, dev)
            outb = torch.zeros(64, dtype=torch.int64, device=dev)
            nout = torch.zeros(1, dtype=torch.int64, device=dev)
            posb = torch.zeros(1, dtype=torch.int32, device=dev)
            hist = torch.zeros(8, dtype=torch.int64, device=dev)
            rec = torch.zeros(10, dtype=torch.int64, device=dev)
            taub, yb = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev)
            seedb = torch.zeros(1, dtype=torch.int64, device=dev)
            cnt = torch.zeros(8 * Vs, dtype=torch.int64, device=dev)
            for t in range(trials):
                seedb.fill_(t * 13 + 5 + case * 10_000_019)
                nout.zero_()
                ver(tgt, dl_, tok, 1.0, seedb, outb, nout, posb, hist, rec, taub, yb)
                cnt[taub * Vs + yb] += 1
            fused_counts[tname] = cnt.view(8, Vs).cpu()
        # torch reference implementation
        torch.manual_seed(1234 + case)
        cnt2 = torch.zeros(8 * Vs, dtype=torch.int64, device=dev)
        for t in range(trials):
            tau, Y = block_verify(tl_, dl_, tok[1:8], 1.0)
            cnt2[tau * Vs + Y] += 1
        c_torch = cnt2.view(8, Vs).cpu()
        for name, c in (*fused_counts.items(), ("torch", c_torch)):
            stat, dof, p = chi2_p(c, joint, trials)
            res[name] = {"chi2": stat, "dof": dof, "p": p,
                         "ptau_emp": [round(float(x), 5) for x in (c.sum(1).double() / trials).tolist()]}
        print(json.dumps(res))
        out["cases"].append(res)
    return out


@app.function(image=image, gpu="H100", timeout=7200)
def run(trials: int) -> dict:
    return body(trials)


@app.local_entrypoint()
def main(trials: int = 200000):
    with Timer() as t:
        out = run.remote(trials)
    out["git"] = git_state()
    p = write_result("verifytest_H100", out)
    for c in out["cases"]:
        print(json.dumps(c))
    print(f"wrote {p}")
