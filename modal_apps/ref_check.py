"""Validate engine/ref.py against Hugging Face Transformers (AR, BF16) on a cheap GPU.

  modal run modal_apps/ref_check.py --n-prompts 3 --gen 64

1. Prefill logits: ZayaRef(expert_mode=bf16) vs HF ZayaForCausalLM on the same prompt (argmax agreement, KL).
2. Greedy AR continuation: HF generate vs ZayaRef AR vs ZayaRef single-forward (greedy) — token match length.
3. MXFP8 experts: ZayaRef AR greedy vs ZayaRef single-forward greedy (same numerics family as vLLM).
Compare the median KL between runs, not the mean: a near-tie in one router flips an expert and one position then
carries most of the mean. HF's own logits differ between containers for some prompts; ours do not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ID, REPO, VOLUMES, Timer, git_state, hf_secret, remote_env, vllm_base, write_result  # noqa: E402

GPU = "H100"
app = modal.App("zaya-ref-check")
image = (vllm_base.add_local_dir(REPO / "bench", "/root/repo/bench").add_local_dir(REPO / "engine", "/root/repo/engine")
         .add_local_file(REPO / "modal_apps" / "common.py", "/root/common.py"))


def _match_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@app.function(image=image, gpu=GPU, volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def check(n_prompts: int, gen: int) -> dict:
    import gc
    import os

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root/repo")
    from bench.packet import load_rows
    from engine import ref as R

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mdir = snapshot_download(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(mdir)
    rows = load_rows(Path("/data/packet_raw.jsonl"), 48, allow_missing_gpqa=True)[:n_prompts]
    texts = [tok.apply_chat_template(r["messages"], tools=r.get("tools"), add_generation_prompt=True, tokenize=False)
             for r in rows]
    prompts = [tok.encode(t, add_special_tokens=False) for t in texts]
    out: dict = {"env": remote_env(), "prompts": [{"id": r["id"], "len": len(p)} for r, p in zip(rows, prompts)]}

    # ---- HF reference
    hf = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    hf_logits, hf_gen = [], []
    for p in prompts:
        ids = torch.tensor([p], device="cuda")
        with torch.no_grad():
            lg = hf(ids).logits[0].float()
            hf_logits.append(lg.cpu())
            g = hf.generate(ids, max_new_tokens=gen, do_sample=False, eos_token_id=[1, 106])
        hf_gen.append(g[0, len(p):].tolist())
    del hf
    gc.collect()
    torch.cuda.empty_cache()

    res = []
    for mode in ("bf16", "mxfp8"):
        t = R.load_checkpoint(mdir)
        m = R.ZayaRef(t, expert_mode=mode, max_len=8192)
        del t
        for i, p in enumerate(prompts):
            r = {"prompt": i, "expert_mode": mode}
            # prefill logits on every row (no canvas) vs HF
            m.reset()
            lg, _ = m.forward(p, 0, None)
            h = hf_logits[i].cuda()
            r["prefill_argmax_agree"] = float((lg.argmax(-1) == h.argmax(-1)).float().mean())
            lp, lq = torch.log_softmax(h, -1), torch.log_softmax(lg, -1)
            kl = (lp.exp() * (lp - lq)).sum(-1)
            r["prefill_kl_hf_ref_mean"], r["prefill_kl_hf_ref_max"] = float(kl.mean()), float(kl.max())
            r["prefill_kl_hf_ref_median"] = float(kl.median())
            ar = R.generate_ar(m, p, gen, temperature=0.0)
            sf = R.generate_sf(m, p, gen, temperature=0.0)
            r["ar_vs_hf_match"] = _match_len(ar, hf_gen[i])
            r["sf_vs_ar_match"] = _match_len(sf.tokens, ar)
            r["sf_vs_hf_match"] = _match_len(sf.tokens, hf_gen[i])
            r["len_hf"], r["len_ar"], r["len_sf"] = len(hf_gen[i]), len(ar), len(sf.tokens)
            r["sf_tokens_per_pass_greedy"] = (len(sf.tokens) - 1) / max(1, len(sf.taus))
            r["sf_taus"] = sf.taus
            # temperature-1 sample, for a first look at acceptance
            st = R.generate_sf(m, p, gen, temperature=1.0, seed=i)
            r["sf_t1_tokens_per_pass"] = (len(st.tokens) - 1) / max(1, len(st.taus))
            if i == 0:
                r["text_sf_greedy"] = tok.decode(sf.tokens)
                r["text_hf_greedy"] = tok.decode(hf_gen[i])
            print(json.dumps({k: v for k, v in r.items() if not k.startswith("text") and k != "sf_taus"}))
            res.append(r)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    out["results"] = res
    return out


@app.local_entrypoint()
def main(n_prompts: int = 3, gen: int = 64):
    gs = git_state()
    with Timer() as t:
        out = check.remote(n_prompts, gen)
    out["git"] = gs
    p = write_result(f"refcheck_{GPU}", out)
    for r in out["results"]:
        print({k: v for k, v in r.items() if k not in ("sf_taus",) and not k.startswith("text")})
    print(out["results"][0].get("text_sf_greedy", "")[:500])
    print(f"wrote {p}")
