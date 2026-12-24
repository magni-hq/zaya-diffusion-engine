"""Correctness + rough speed of the device-resident engine (engine/fast.py) against the eager reference.

  modal run modal_apps/fast_check.py --n-prompts 4 --gen 128

1. Kernel unit tests on real weights: CCA, joint attention, MoE vs reference pieces.
2. One-pass equivalence after prefill: fast forward logits vs ref.forward on the same state.
3. Greedy: fast (CUDA graph) vs reference single-forward greedy, token match length.
4. Temperature 1: tokens/pass (fast vs reference) on the same prompts.
5. Rough timing of a graph replay (ms/pass) on this GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ID, REPO, VOLUMES, Timer, git_state, hf_secret, remote_env, vllm_base, write_result  # noqa: E402

app = modal.App("zaya-fast-check")
image = (vllm_base.add_local_dir(REPO / "bench", "/root/repo/bench").add_local_dir(REPO / "engine", "/root/repo/engine")
         .add_local_file(REPO / "modal_apps" / "common.py", "/root/common.py"))


def _ml(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def body(n_prompts: int, gen: int, do_ref_gen: bool, env: str = "") -> dict:
    import os
    import time

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root/repo")
    from bench.packet import load_rows
    from engine import fast as Fm
    from engine import ref as R
    from engine.kernels.attention import JointAttention, joint_attention_ref

    os.environ["HF_HUB_OFFLINE"] = "1"
    for kv in filter(None, env.split(",")):
        k_, v_ = kv.split("=", 1)
        os.environ[k_] = v_
    torch.backends.cuda.matmul.allow_tf32 = False
    out: dict = {"env": remote_env()}
    mdir = snapshot_download(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(mdir)
    rows = load_rows(Path("/data/packet_raw.jsonl"), 48, allow_missing_gpqa=True)[:n_prompts]
    for r in rows:      # like vLLM: tool_call arguments given as JSON strings are parsed before templating
        for msg in r["messages"]:
            for tc in msg.get("tool_calls") or []:
                fn_ = tc.get("function", {})
                if isinstance(fn_.get("arguments"), str):
                    try:
                        fn_["arguments"] = json.loads(fn_["arguments"])
                    except ValueError:
                        pass
    prompts = [tok.encode(tok.apply_chat_template(r["messages"], tools=r.get("tools"), add_generation_prompt=True,
                                                  tokenize=False), add_special_tokens=False) for r in rows]
    t = R.load_checkpoint(mdir)
    m = R.ZayaRef(t, expert_mode="mxfp8", max_len=40960)
    del t
    dec = Fm.FastDecoder(m, temperature=0.0)
    dev = "cuda"

    # ---------------- 1. kernel unit tests
    unit = {}
    torch.manual_seed(0)
    ja = JointAttention(dev)
    for P in (5, 63, 64, 1000, 20000):
        q = torch.randn(24, 8, 128, device=dev, dtype=torch.bfloat16)
        kc_ = torch.randn(P + 8, 2, 128, device=dev, dtype=torch.bfloat16) * 3
        vc_ = torch.randn_like(kc_)
        kcan, vcan = torch.randn(16, 2, 128, device=dev, dtype=torch.bfloat16) * 3, torch.randn(16, 2, 128, device=dev, dtype=torch.bfloat16)
        o = torch.empty_like(q)
        ja(q, kc_, vc_, kcan, vcan, torch.tensor([P], dtype=torch.int32, device=dev), o)
        r = joint_attention_ref(q, kc_, vc_, kcan, vcan, P)
        unit[f"attn_v1_P{P}_maxabs"] = float((o.float() - r.float()).abs().max())
        o2 = torch.empty_like(q)   # the attention the engine actually runs
        dec.attn_k(q, kc_, vc_, kcan, vcan, torch.tensor([P], dtype=torch.int32, device=dev), o2)
        unit[f"attn_P{P}_maxabs"] = float((o2.float() - r.float()).abs().max())
        # the fused o_proj partials (summed in the fold norm's order) vs fp64
        W_ = dec.fold[0]["o"]
        op_ = torch.empty_like(dec.o_part)
        dec.attn_k(q, kc_, vc_, kcan, vcan, torch.tensor([P], dtype=torch.int32, device=dev), o2, w=W_, opart=op_)
        s_ = op_[0].clone()
        for h_ in range(1, op_.shape[0]):
            s_ += op_[h_]
        yb_ = o2.double().reshape(24, 1024) @ W_.double().t()
        r64 = joint_attention_ref(q.double(), kc_.double(), vc_.double(), kcan.double(), vcan.double(), P)
        y64_ = r64.reshape(24, 1024) @ W_.double().t()
        unit[f"attn_oproj_P{P}_relerr"] = float((s_.double() - yb_).norm() / yb_.norm())
        unit[f"attn_oproj_P{P}_relerr_fp64"] = float((s_.double() - y64_).norm() / y64_.norm())
        unit[f"attn_P{P}_relerr_fp64"] = float((o2.double() - r64).norm() / r64.norm())
    # MoE on real layer 0 weights vs reference experts
    lw = m.layers[0]
    x = (torch.randn(24, 2048, device=dev) * 0.5).to(torch.bfloat16)
    k = torch.tensor([0, 3, 3, 16, 5, 5, 5, 1, 2, 2, 7, 15, 15, 0, 9, 9, 16, 4, 4, 4, 11, 12, 13, 14], device=dev)
    w = torch.rand(24, device=dev)
    ref_o = m._experts(lw, x, k, w)
    xq_, xs_ = R.mxfp8_quantize(x)
    dec.moe(xq_, xs_, k.to(torch.int32), dec.gu_pair[0], dec.dn_w[0], dec.dn_sb[0])
    # the split-K MoE leaves fp32 partials: finish them like the next norm does
    acc_ = dec.moe.o_part[:, :24].sum(0)
    x_ = (acc_.to(torch.bfloat16).float() * w.to(torch.bfloat16).float()[:, None]).to(torch.bfloat16)
    mo = torch.where((k == 16)[:, None], torch.zeros_like(x_), x_)
    unit["moe_maxabs"] = float((mo.float() - ref_o.float()).abs().max())
    unit["moe_relerr"] = float((mo.float() - ref_o.float()).norm() / ref_o.float().norm())
    # tensor-core CCA vs validated v1 kernel (real layer 3 weights, random inputs, several positions)
    from engine.kernels.cca import cca_decode, cca_decode_v1
    lw3 = m.layers[3]
    for Pc in (1, 2, 37, 5000):
        pin = (torch.randn(24, 1536, device=dev) * 0.5).to(torch.bfloat16)
        xr = (torch.randn(16, 1280, device=dev) * 0.5).to(torch.bfloat16)
        vr = (torch.randn(16, 128, device=dev) * 0.5).to(torch.bfloat16)
        outs = []
        for fn in (cca_decode_v1, cca_decode):
            xr_, vr_ = xr.clone(), vr.clone()
            q_ = torch.zeros(24, 8, 128, dtype=torch.bfloat16, device=dev)
            kcache = torch.zeros(Pc + 16, 2, 128, dtype=torch.bfloat16, device=dev)
            vcache = torch.zeros_like(kcache)
            kc_, vc_ = torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev), torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev)
            fn(pin, xr_, vr_, torch.tensor([Pc], dtype=torch.int32, device=dev), lw3.dw_w, lw3.dw_b, dec.gw[3], lw3.g_b,
               lw3.temp, dec.inv_freq, q_, kcache, vcache, kc_, vc_)
            outs.append((q_, kcache, vcache, kc_, vc_, xr_, vr_))
        unit[f"cca_tc_vs_v1_P{Pc}_maxabs"] = max(float((a_.float() - b_.float()).abs().max()) for a_, b_ in zip(*outs))
    # fused CCA + attention vs cca_decode + JointAttentionV2 (real layer 3 weights, random cache)
    from engine.kernels.cca_attn import CCAAttention
    from engine.kernels.attention import JointAttentionV2
    fz, a2 = CCAAttention(dev), JointAttentionV2(dev)
    for Pc in (1, 37, 300, 5000):
        pin = (torch.randn(24, 2048, device=dev) * 0.5).to(torch.bfloat16)
        xr = (torch.randn(16, 1280, device=dev) * 0.5).to(torch.bfloat16)
        vr = (torch.randn(16, 128, device=dev) * 0.5).to(torch.bfloat16)
        kc0 = (torch.randn(Pc + 16, 2, 128, device=dev) * 3).to(torch.bfloat16)
        vc0 = torch.randn_like(kc0)
        outs = []
        for fused in (False, True):
            xr_, vr_, kcache, vcache = xr.clone(), vr.clone(), kc0.clone(), vc0.clone()
            q_ = torch.zeros(24, 8, 128, dtype=torch.bfloat16, device=dev)
            kc_, vc_ = torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev), torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev)
            at = torch.zeros(24, 8, 128, dtype=torch.bfloat16, device=dev)
            pos_ = torch.tensor([Pc], dtype=torch.int32, device=dev)
            args = (pin, xr_, vr_, pos_, lw3.dw_w, lw3.dw_b, dec.gw[3], lw3.g_b, lw3.temp, dec.inv_freq, q_, kcache,
                    vcache, kc_, vc_)
            if fused:
                fz(*args, at)
            else:
                cca_decode(*args)
                a2(q_, kcache, vcache, kc_, vc_, pos_, at)
            torch.cuda.synchronize()
            outs.append((at, q_, kcache[:Pc + 8], vcache[:Pc + 8], kc_, vc_, xr_, vr_))
        unit[f"cca_fused_P{Pc}_maxabs"] = [round(float((a_.float() - b_.float()).abs().max()), 5) for a_, b_ in zip(*outs)]
    # fused verifier: exact (tau, Y) joint distribution on a small vocab (chi-square), greedy equality
    from engine.kernels.verify import Verifier
    from engine.sampling import block_verify as bv_torch
    Vs, T_ = 64, 1.0
    g_ = torch.Generator(device=dev).manual_seed(5)
    tl_ = torch.randn(8, Vs, device=dev, generator=g_) * 1.5
    dl_ = tl_[:7] * 0.5 + torch.randn(7, Vs, device=dev, generator=g_) * 1.2
    tok_ = torch.zeros(24, dtype=torch.int64, device=dev)
    Pq = torch.softmax(tl_.double() / T_, -1)
    Qq = torch.softmax(dl_.double() / T_, -1)
    tok_[1:8] = torch.multinomial(Qq.float(), 1, generator=g_)[:, 0]              # drafts sampled from Q
    X = tok_[1:8]
    w_ = [1.0]
    for i in range(7):
        w_.append(min(1.0, w_[-1] * float(Pq[i, X[i]] / Qq[i, X[i]])))
    h_ = []
    for i in range(1, 8):
        if i < 7:
            S_ = float(torch.clamp(w_[i] * Pq[i] - Qq[i], min=0).sum())
            den = S_ + 1 - w_[i]
            h_.append(S_ / den if den > 0 else 1.0)
        else:
            h_.append(w_[7])
    ptau = []
    for i in range(8):
        pr = (h_[i - 1] if i >= 1 else 1.0)
        for j in range(max(i, 0) + 1, 8):
            pr *= (1 - h_[j - 1])
        ptau.append(pr)
    exact = {}
    for i in range(8):
        res = Pq[7] if i == 7 else torch.clamp(w_[i] * Pq[i] - Qq[i], min=0)
        if float(res.sum()) <= 0:
            res = Pq[i]
        res = res / res.sum()
        for y in range(Vs):
            exact[(i, y)] = ptau[i] * float(res[y])
    ver = Verifier(Vs, dev)
    outb = torch.zeros(64, dtype=torch.int64, device=dev)
    nout = torch.zeros(1, dtype=torch.int64, device=dev)
    posb = torch.zeros(1, dtype=torch.int32, device=dev)
    hist = torch.zeros(8, dtype=torch.int64, device=dev)
    rec = torch.zeros(10, dtype=torch.int64, device=dev)
    taub, yb = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev)
    seedb = torch.zeros(1, dtype=torch.int64, device=dev)
    NTR = 40000
    taus_, ys_ = torch.zeros(NTR, dtype=torch.int64, device=dev), torch.zeros(NTR, dtype=torch.int64, device=dev)
    for trial in range(NTR):
        seedb.fill_(trial * 7 + 3)
        nout.zero_()
        ver(tl_, dl_, tok_, T_, seedb, outb, nout, posb, hist, rec, taub, yb)
        taus_[trial] = taub[0]
        ys_[trial] = yb[0]
    cnt = torch.bincount(taus_ * Vs + ys_, minlength=8 * Vs).tolist()
    stat, dof = 0.0, -1
    for (i, y), pr in exact.items():
        e = pr * NTR
        if e >= 5:
            stat += (cnt[i * Vs + y] - e) ** 2 / e
            dof += 1
    import math as _m
    zz = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / _m.sqrt(2 / (9 * dof))   # Wilson-Hilferty
    pv = 0.5 * _m.erfc(zz / _m.sqrt(2))
    unit["verify_chi2_stat"], unit["verify_chi2_dof"], unit["verify_chi2_p"] = stat, dof, pv
    unit["verify_tau_hist_vs_exact"] = [[int((taus_ == i).sum()) / NTR, round(ptau[i], 4)] for i in range(8)]
    gmatch = 0
    for trial in range(20):
        tl2 = torch.randn(8, Vs, device=dev)
        tok2 = torch.zeros(24, dtype=torch.int64, device=dev)
        tok2[1:8] = tl2[:7].argmax(-1)
        if trial % 2:
            tok2[1 + trial % 7] = (tok2[1 + trial % 7] + 1) % Vs
        nout.zero_()
        ver(tl2, dl_, tok2, 0.0, seedb, outb, nout, posb, hist, rec, taub, yb)
        t_ref, y_ref = bv_torch(tl2, dl_, tok2[1:8], 0.0)
        gmatch += int(int(taub) == int(t_ref) and int(yb) == int(y_ref))
    unit["verify_greedy_exact_20"] = gmatch
    # skinny GEMM vs torch.mm (qkv and o_proj shapes)
    from engine.kernels.gemm import skinny_gemm
    for (N_, K_) in ((1536, 2048), (2048, 1024)):
        xg = (torch.randn(24, K_, device=dev)).to(torch.bfloat16)
        wg = (torch.randn(N_, K_, device=dev) * 0.02).to(torch.bfloat16)
        og = torch.empty(24, N_, dtype=torch.bfloat16, device=dev)
        skinny_gemm(xg, wg, og)
        rg = torch.mm(xg, wg.t())
        unit[f"gemm_{N_}x{K_}_maxabs"] = float((og.float() - rg.float()).abs().max())
    # FlashInfer CuTeDSL low-M GEMM vs torch.mm
    try:
        from flashinfer import mm_bf16
        for (N_, K_) in ((1536, 2048), (2048, 1024)):
            xg = (torch.randn(24, K_, device=dev)).to(torch.bfloat16)
            wg = (torch.randn(N_, K_, device=dev) * 0.02).to(torch.bfloat16)
            og = torch.empty(24, N_, dtype=torch.bfloat16, device=dev)
            mm_bf16(xg, wg.t(), pdl=True, out=og, out_dtype=torch.bfloat16, backend="cute-dsl")
            unit[f"fi_gemm_{N_}x{K_}_maxabs"] = float((og.float() - torch.mm(xg, wg.t()).float()).abs().max())
    except Exception as e:  # noqa: BLE001
        unit["fi_gemm_error"] = repr(e)[:300]
    # fused router vs reference router (layers 0 and 5: no-EDA and EDA paths)
    rs_prev = None
    for li in (0, 5):
        lw_ = m.layers[li]
        xm = (torch.randn(24, 2048, device=dev) * 1.0).to(torch.bfloat16)
        if li == 5:
            rs_prev = (torch.randn(24, 256, device=dev)).to(torch.bfloat16)
            dec.glue.rs[(li + 1) % 2].copy_(rs_prev)
        kr, wr, _ = m._router(lw_, xm, rs_prev)
        rt = torch.empty(24, dtype=torch.int32, device=dev)
        rw_ = torch.empty(24, dtype=torch.float32, device=dev)
        dec.glue.router(li, lw_, xm, rt, rw_)
        unit[f"router_L{li}_route_agree"] = float((rt.long() == kr).float().mean())
        unit[f"router_L{li}_w_maxabs"] = float((rw_ - wr).abs().max())
    out["unit"] = unit
    print(json.dumps(unit))

    # ---------------- 2/3/4. per prompt
    dec.capture()
    res = []
    for i, p in enumerate(prompts):
        r = {"id": rows[i]["id"], "prompt_len": len(p)}
        # one-pass equivalence after prefill
        dec.start(p, seed=i)
        state = (dec.pos.clone(), dec.tok_in.clone())
        tf, tr = [], []
        lf, cf = dec._forward(trace=tf)
        Pp = int(state[0])
        m.reset_inplace()
        lr_pre, _ = m.forward(p, 0, len(p) - 1, logits_rows="last")        # rebuild state like start()
        lr, cr = m.forward(state[1][:8].tolist(), Pp, Pp, trace=tr)
        layers = []
        for li, (a_, b_) in enumerate(zip(tf, tr)):
            d_ = {k_: float((a_[k_].float() - b_[k_].float()).abs().max()) for k_ in ("p", "q", "attn", "m_in", "moe")}
            d_["route_mismatch"] = int((a_["route"].long() != b_["route"].long()).sum())
            layers.append(d_)
        r["first_route_mismatch_layer"] = next((li for li, d_ in enumerate(layers) if d_["route_mismatch"]), None)
        r["layer_diffs_0_3"] = layers[:4]
        r["route_mismatch_total"] = sum(d_["route_mismatch"] for d_ in layers)
        r["max_q_diff_by_layer"] = [round(d_["q"], 4) for d_ in layers]
        r["distinct_experts_per_layer"] = [len(set(x for x in a_["route"].tolist() if x != 16)) for a_ in tf]
        lpf, lpr = torch.log_softmax(lf, -1), torch.log_softmax(lr, -1)
        r["pass_kl_ref_fast_max"] = float((lpr.exp() * (lpr - lpf)).sum(-1).max())
        r["pass_argmax_agree"] = float((lf.argmax(-1) == lr.argmax(-1)).float().mean())
        r["canvas_maxabs"] = float((cf.float() - cr.float()).abs().max())
        # greedy generation: fast graph vs reference
        dec.T, dec.greedy = 0.0, True
        toks_f, taus_f = Fm.generate(dec, p, gen, seed=i)
        r["fast_greedy_len"] = len(toks_f)
        r["fast_greedy_tpp"] = (len(toks_f) - 1) / max(1, len(taus_f))
        if do_ref_gen:
            g = R.generate_sf(m, p, gen, temperature=0.0)
            r["ref_greedy_tpp"] = (len(g.tokens) - 1) / max(1, len(g.taus))
            r["fast_vs_ref_greedy_match"] = _ml(toks_f, g.tokens)
        r["text"] = tok.decode(toks_f)[:300]
        res.append(r)
        print(json.dumps({k_: v for k_, v in r.items() if k_ != "text"}))
    out["greedy"] = res

    # ---------------- 4/5. temperature 1 with a fresh capture + timing
    dec1 = Fm.FastDecoder(m, temperature=1.0)
    dec1.capture()
    t1 = []
    for i, p in enumerate(prompts):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        toks, taus = Fm.generate(dec1, p, gen, seed=100 + i)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        t1.append({"id": rows[i]["id"], "tokens": len(toks), "passes": len(taus),
                   "tpp": (len(toks) - 1) / max(1, len(taus)), "wall_s_incl_prefill": dt})
    # steady-state replay timing
    dec1.start(prompts[0], seed=7)
    for _ in range(5):
        dec1.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n = 50
    for _ in range(n):
        dec1.step()
    torch.cuda.synchronize()
    out["ms_per_pass_replay"] = (time.perf_counter() - t0) / n * 1e3
    out["t1"] = t1
    tot_tok = sum(x["tokens"] - 1 for x in t1)
    tot_pass = sum(x["passes"] for x in t1)
    out["t1_tokens_per_pass"] = tot_tok / max(1, tot_pass)
    print(json.dumps({"ms_per_pass_replay": out["ms_per_pass_replay"], "t1_tpp": out["t1_tokens_per_pass"]}))
    # lazy exact Markov chain vs full-sweep chain on real draft-head logits (B_all of the last pass)
    try:
        from engine.kernels.draft import LazyMarkovChain, MarkovChain
        V_ = R.V
        full_, lazy_ = MarkovChain(V_, dev), LazyMarkovChain(V_, m.mk_w2t_q, m.mk_w2t_s, dev)
        Ball = dec1.B_all.clone()
        mk = {"n": 0, "draft_mismatch": 0, "dlog_maxabs": 0.0, "cand_per_step": []}
        gq = torch.Generator(device=dev).manual_seed(11)
        for temp_ in (1.0, 0.0):
            for trial in range(24):
                Yq = torch.randint(0, V_, (1,), device=dev, generator=gq)
                tq = torch.tensor([trial % 8], dtype=torch.int64, device=dev)
                sd = torch.tensor([1000 + trial], dtype=torch.int64, device=dev)
                outs_ = []
                for ch_ in (full_, lazy_):
                    dl_, dr_ = torch.zeros(7, V_, device=dev), torch.zeros(7, dtype=torch.int64, device=dev)
                    lazy_.cnt.zero_()
                    ch_.run(Yq, Ball, m.mk_w1_q, m.mk_w1_s, m.mk_w2t_q, m.mk_w2t_s, dl_, dr_, sd.clone(),
                            1.0 / m.draft_temp_scale, temp_, tau=tq)
                    torch.cuda.synchronize()
                    outs_.append((dr_.clone(), dl_.clone()))
                mk["n"] += 1
                mk["draft_mismatch"] += int((outs_[0][0] != outs_[1][0]).sum())
                mk["dlog_maxabs"] = max(mk["dlog_maxabs"], float((outs_[0][1] - outs_[1][1]).abs().max()))
                mk["cand_per_step"].append(float(lazy_.cnt[:7].float().mean()))
        mk["cand_mean"] = sum(mk["cand_per_step"]) / len(mk["cand_per_step"])
        mk["cand_max"] = max(mk["cand_per_step"])
        del mk["cand_per_step"]
        out["markov_lazy"] = mk
        print("MARKOV_LAZY", json.dumps(mk))
    except Exception as e:  # noqa: BLE001
        import traceback
        out["markov_lazy_error"] = traceback.format_exc()[-2000:]
        print("MARKOV_LAZY_ERROR", out["markov_lazy_error"])
    # draft noise (engine/kernels/noise.py): Triton hash == numpy reference; the batched chain's step-0 drafts on real
    # weights and real draft-head logits (16 rows of the last T=1 pass) over many seeds vs softmax of the draft logits
    # it caches for the verifier (pooled chi2), for the configured noise and the old philox noise
    try:
        import numpy as np
        from engine.kernels import batched as KB
        from engine.kernels import noise as NZ
        V_ = R.V
        dn = {"noise": os.environ.get("ZAYA_DRAFT_NOISE", "murmur")}
        hb = torch.empty(V_, dtype=torch.int64, device=dev)
        wb, eb = torch.empty(V_, device=dev), torch.empty(V_, device=dev)
        bad = 0
        for sd_ in (17, 1_000_020, (1 << 40) - 3):
            for st_ in range(7):
                NZ._noise_test_hash_kernel[(triton_cdiv(V_, 1024),)](
                    hb, wb, eb, torch.tensor([sd_], dtype=torch.int64, device=dev), st_, V_, BV=1024)
                bad += int((hb.cpu().numpy() != NZ.draft_hash_np(sd_, st_, np.arange(V_)).astype(np.int64)).sum())
        dn["hash_mismatch"] = bad
        NBn, K_ = 32, int(os.environ.get("FCHK_NOISE_K", "2000"))
        Ball = dec1.B_all.clone().repeat(NBn, 1).contiguous()
        dlg = torch.zeros(NBn, 7, V_, dtype=torch.bfloat16, device=dev)
        tokn = torch.zeros(NBn, 8, dtype=torch.int64, device=dev)
        tokn[:, 0] = int(dec1.tok_in[0])
        # canvas row with the flattest draft-head distribution (an informative test; step 0 reads row tau + 1)
        ents = []
        for r_ in range(1, 15):
            lp_ = torch.log_softmax(dec1.B_all[r_].float() / m.draft_temp_scale, -1)
            ents.append(float(-(lp_.exp() * lp_).sum()))
        r_best = 1 + max(range(len(ents)), key=lambda i: ents[i])
        dn["canvas_row"], dn["row_entropy_nats"] = r_best, ents[r_best - 1]
        taun = torch.full((NBn,), r_best - 1, dtype=torch.int64, device=dev)
        tmp1 = torch.ones(NBn, device=dev)
        nactn = torch.tensor([NBn], dtype=torch.int32, device=dev)
        old_env = os.environ.get("ZAYA_DRAFT_NOISE")
        for nm_ in ("murmur", "philox"):
            os.environ["ZAYA_DRAFT_NOISE"] = nm_
            mkn = KB.BatchedMarkov(V_, NBn, dev)
            draws = torch.empty(K_, NBn, dtype=torch.int64, device=dev)
            for k_ in range(K_):
                t_ = tokn.clone()
                sdn = (torch.arange(NBn, device=dev, dtype=torch.int64) + k_ * NBn) * 3 + 1_000_003 * 11 + 17
                mkn(NBn, t_, taun, tmp1, sdn, nactn, m.mk_w1_q, m.mk_w1_s, m.mk_w2t_q, m.mk_w2t_s, Ball, dlg,
                    1.0 / m.draft_temp_scale)
                draws[k_] = t_[:, 1]
            torch.cuda.synchronize()
            pq = torch.softmax(dlg[0, 0].double(), 0).cpu().numpy()
            rr = NZ.chi2_pooled(torch.bincount(draws.flatten(), minlength=V_).cpu().numpy(), pq, K_ * NBn)
            rr["top_p"] = float(pq.max())
            rr["rows_identical"] = bool(torch.equal(dlg[:, 0], dlg[:1, 0].expand(NBn, V_)))
            dn[f"step0_{nm_}"] = rr
        if old_env is None:
            os.environ.pop("ZAYA_DRAFT_NOISE", None)
        else:
            os.environ["ZAYA_DRAFT_NOISE"] = old_env
        out["draft_noise"] = dn
        print("DRAFT_NOISE", json.dumps(dn))
    except Exception:  # noqa: BLE001
        import traceback
        out["draft_noise_error"] = traceback.format_exc()[-2000:]
        print("DRAFT_NOISE_ERROR", out["draft_noise_error"])
    return out


def triton_cdiv(a, b):
    return (a + b - 1) // b


@app.function(image=image, gpu="B200", volumes=VOLUMES, secrets=[hf_secret], timeout=3 * 3600)
def check_b200(n_prompts: int, gen: int, do_ref_gen: bool, env: str = "") -> dict:
    return body(n_prompts, gen, do_ref_gen, env)


@app.local_entrypoint()
def main(n_prompts: int = 4, gen: int = 128, ref_gen: bool = True, env: str = ""):
    gs = git_state()
    with Timer() as t:
        out = check_b200.remote(n_prompts, gen, ref_gen, env)
    out["env_overrides"] = env
    out["git"] = gs
    p = write_result("fastcheck_B200", out)
    print(json.dumps(out["unit"]))
    for r in out["greedy"]:
        print({k: v for k, v in r.items() if k != "text"})
    print({k: out[k] for k in ("ms_per_pass_replay", "t1_tokens_per_pass")})
    print("markov_lazy", out.get("markov_lazy"), "draft_noise", json.dumps(out.get("draft_noise") or out.get("draft_noise_error")))
    print(f"wrote {p}")
