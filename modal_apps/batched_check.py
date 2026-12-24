"""Correctness and speed of the batched decode path (engine/batched.py) against the single-request engine.

  modal run modal_apps/batched_check.py --n-prompts 6 --gen 256 --bmax 4 [--timing 1,8,16,32,48]

1. Kernel unit tests on real weights: batched CCA vs kernels/cca.py per request, batched attention vs a PyTorch
   reference, grouped MoE vs the reference experts, batched verifier vs kernels/verify.py (identical inputs/seeds).
2. Greedy: single-request FastDecoder vs batched scheduler (all prompts concurrently, more prompts than positions so
   requests join and leave mid-run, different lengths) -> token match length per prompt.
3. Temperature 1: tokens/pass and acceptance by position, single vs batched, same prompts.
4. Timing: ms/pass per batch bucket (graph replay) with NB live requests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MODEL_ID, REPO, VOLUMES, Timer, engine_base, git_state, hf_secret, remote_env, write_result  # noqa: E402

app = modal.App("zaya-batched-check")
image = (engine_base.add_local_dir(REPO / "bench", "/root/repo/bench").add_local_dir(REPO / "engine", "/root/repo/engine")
         .add_local_file(REPO / "modal_apps" / "common.py", "/root/common.py"))


def _ml(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def body(n_prompts: int, gen: int, bmax: int, timing: str, env: str, stages: str) -> dict:
    import os
    import time

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/root/repo")
    os.environ["HF_HUB_OFFLINE"] = "1"
    for kv in filter(None, env.split(",")):
        k_, v_ = kv.split("=", 1)
        os.environ[k_] = v_
    from bench.packet import load_rows
    from engine import batched as Bm
    from engine import fast as Fm
    from engine import ref as R
    from engine.chat import render
    from engine.kernels import batched as KB

    torch.backends.cuda.matmul.allow_tf32 = False
    out: dict = {"env": remote_env(), "stages": stages}
    out["l2_bytes"] = torch.cuda.get_device_properties(0).L2_cache_size
    mdir = snapshot_download(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(mdir)
    rows = load_rows(Path("/data/packet_raw.jsonl"), 48, allow_missing_gpqa=True)
    prompts_all = [render(tok, r["messages"], r.get("tools")) for r in rows]
    # shortest prompts first (fast reference prefill), but keep a couple of long ones
    order = sorted(range(len(prompts_all)), key=lambda i: len(prompts_all[i]))
    pick = order[:max(1, n_prompts - 2)] + order[-2:] if n_prompts > 2 else order[:n_prompts]
    prompts = [prompts_all[i] for i in pick]
    out["prompt_lens"] = [len(p) for p in prompts]
    t = R.load_checkpoint(mdir)
    m = R.ZayaRef(t, expert_mode="mxfp8", max_len=40960)
    del t
    dev = "cuda"
    fd0 = Fm.FastDecoder(m, temperature=0.0)
    slot_len = max(len(p) for p in prompts) + gen + 512
    slot_len = (slot_len + 255) // 256 * 256
    bd = Bm.BatchedDecoder(m, bmax=bmax, slot_len=slot_len, max_out=gen, fold=fd0.fold)
    unit: dict = {}
    out["unit"] = unit

    def many(ps, seeds, T):
        """generate_many on an empty decoder (its scheduler stops without handing back the slots of the last passes)"""
        while bd.n_host:
            bd.remove(bd.n_host - 1)
        torch.cuda.synchronize()
        bd.free_slots = list(range(bd.bmax))
        return Bm.generate_many(bd, ps, gen, seeds=seeds, temperature=T)

    # ---------------- 1. unit tests
    if "unit" in stages:
        torch.manual_seed(0)
        from engine.kernels.cca import cca_decode
        from engine.kernels.verify import Verifier
        NB = 3
        lw3 = m.layers[3]
        Ps = [1, 37, 5000]
        S = bd.S
        p_b = (torch.randn(NB * 24, 2048, device=dev) * 0.5).to(torch.bfloat16)
        xr0 = (torch.randn(NB, 16, 1280, device=dev) * 0.5).to(torch.bfloat16)
        vr0 = (torch.randn(NB, 16, 128, device=dev) * 0.5).to(torch.bfloat16)
        K0 = (torch.randn(NB, S, 2, 128, device=dev) * 2).to(torch.bfloat16)
        V0 = torch.randn_like(K0)
        slots = torch.tensor([2, 0, 1], dtype=torch.int32, device=dev)
        pos = torch.tensor(Ps, dtype=torch.int32, device=dev)
        nact = torch.tensor([NB], dtype=torch.int32, device=dev)
        xr, vr, Kb, Vb = xr0.clone(), vr0.clone(), K0.clone(), V0.clone()
        xr[slots.long()] = xr0
        vr[slots.long()] = vr0
        Kb[slots.long()] = K0
        Vb[slots.long()] = V0
        qb = torch.zeros(NB * 24, 8, 128, dtype=torch.bfloat16, device=dev)
        kcb = torch.zeros(NB, 16, 2, 128, dtype=torch.bfloat16, device=dev)
        vcb = torch.zeros_like(kcb)
        KB.bcca(p_b, xr, vr, pos, slots, nact, lw3.dw_w, lw3.dw_b, bd.gw[3], lw3.g_b, lw3.temp, bd.inv_freq, qb, Kb,
                Vb, kcb, vcb, NB, S)
        errs = []
        for b in range(NB):
            rws = list(range(b * 8, b * 8 + 8)) + list(range(NB * 8 + b * 16, NB * 8 + b * 16 + 16))
            pin = p_b[rws].contiguous()
            q1 = torch.zeros(24, 8, 128, dtype=torch.bfloat16, device=dev)
            kc1, vc1 = torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev), torch.zeros(16, 2, 128, dtype=torch.bfloat16, device=dev)
            x1, v1, k1, vv1 = xr0[b].clone(), vr0[b].clone(), K0[b].clone(), V0[b].clone()
            cca_decode(pin, x1, v1, pos[b:b + 1].clone(), lw3.dw_w, lw3.dw_b, bd.gw[3], lw3.g_b, lw3.temp, bd.inv_freq,
                       q1, k1, vv1, kc1, vc1)
            s = int(slots[b])
            P = Ps[b]
            errs.append(max(float((q1.float() - qb[rws].float()).abs().max()),
                            float((k1[:P + 8].float() - Kb[s, :P + 8].float()).abs().max()),
                            float((vv1[:P + 8].float() - Vb[s, :P + 8].float()).abs().max()),
                            float((kc1.float() - kcb[b].float()).abs().max()),
                            float((vc1.float() - vcb[b].float()).abs().max()),
                            float((x1.float() - xr[s].float()).abs().max()),
                            float((v1.float() - vr[s].float()).abs().max())))
        unit["bcca_vs_cca_maxabs"] = errs
        # attention (also a padding request: nact = 2 of NB = 3)
        q = (torch.randn(NB * 24, 8, 128, device=dev)).to(torch.bfloat16)
        Kr = (torch.randn(NB, S, 2, 128, device=dev) * 3).to(torch.bfloat16)
        Vr = torch.randn_like(Kr)
        kcr = (torch.randn(NB, 16, 2, 128, device=dev) * 3).to(torch.bfloat16)
        vcr = torch.randn_like(kcr)
        pos2 = torch.tensor([5, 20000 if S > 20100 else S - 100, 1000], dtype=torch.int32, device=dev)
        from engine.kernels.battn import BalancedAttention
        att = BalancedAttention(NB, dev)
        for na in (3, 2):
            nact2 = torch.tensor([na], dtype=torch.int32, device=dev)
            o = torch.full_like(q, float("nan"))
            att(q, Kr, Vr, kcr, vcr, pos2, slots, nact2, o, NB, S)
            r_ = KB.battn_ref(q, Kr, Vr, kcr, vcr, pos2, slots, na, NB)
            unit[f"battn_v4_nact{na}_maxabs"] = float((o.float() - r_.float()).abs().max())
        # grouped MoE on real layer 0 weights vs reference experts
        lw = m.layers[0]
        for Mr in (24, 72, 192, 600):
            x = (torch.randn(Mr, 2048, device=dev) * 0.5).to(torch.bfloat16)
            k = torch.randint(0, 17, (Mr,), device=dev)
            w = torch.rand(Mr, device=dev)
            ref_o = m._experts(lw, x, k, w)
            xq_, xs_ = R.mxfp8_quantize(x)
            gm = KB.GroupedMoE(Mr, dev)
            acc = gm(xq_, xs_, k.to(torch.int32), lw.gate_up, lw.gate_up_s, lw.down, lw.down_s, Mr)
            x_ = (acc.to(torch.bfloat16).float() * w.to(torch.bfloat16).float()[:, None]).to(torch.bfloat16)
            mo = torch.where((k == 16)[:, None], torch.zeros_like(x_), x_)
            unit[f"gmoe_M{Mr}_relerr"] = float((mo.float() - ref_o.float()).norm() / ref_o.float().norm())
            unit[f"gmoe_M{Mr}_maxabs"] = float((mo.float() - ref_o.float()).abs().max())
            from engine.kernels.bmoe_gluon import GluonGroupedMoE
            gg = GluonGroupedMoE(Mr, dev)
            acc2 = gg(xq_, xs_, k.to(torch.int32), lw.gate_up, lw.gate_up_s, lw.down, lw.down_s, Mr)[:Mr]
            okr = k < 16
            unit[f"glmoe_M{Mr}_bitwise_vs_triton"] = bool(torch.equal(acc2[okr], acc[:Mr][okr]))
            x2 = (acc2.to(torch.bfloat16).float() * w.to(torch.bfloat16).float()[:, None]).to(torch.bfloat16)
            mo2 = torch.where((k == 16)[:, None], torch.zeros_like(x2), x2)
            unit[f"glmoe_M{Mr}_relerr"] = float((mo2.float() - ref_o.float()).norm() / ref_o.float().norm())
        # router MLP after fc1: the one-launch Gluon fc2 + out kernel vs the two Triton kernels (what long prefills
        # run), on 16- and on 32-row blocks
        from engine.kernels.brouter_gluon import brmlp_gl
        Mr = 200
        u = (torch.randn(Mr, 256, device=dev) * 2).to(torch.bfloat16)
        h1_, h2_ = torch.zeros_like(u), torch.zeros_like(u)
        for br in (16, 32):
            KB.router_fc1(u, lw, h1_, Mr, br=br)
            rt1, rw1 = torch.zeros(Mr, dtype=torch.int32, device=dev), torch.zeros(Mr, device=dev)
            rt2, rw2 = torch.zeros_like(rt1), torch.zeros_like(rw1)
            KB.router_fc2_out(h1_, lw, rt1, rw1, h2_, Mr, br=br)
            brmlp_gl(h1_, lw, rt2, rw2, Mr, pdl=False, sm32=br == 32)
            unit[f"router_gl_br{br}_bitwise"] = bool(torch.equal(rt1, rt2) and torch.equal(rw1, rw2))
        # verifier: batched vs single on identical inputs (bf16-representable draft logits), T = 1 and greedy
        Vv = R.V
        bv = KB.BatchedVerifier(Vv, 2, dev)
        sv = Verifier(Vv, dev)
        vres = []
        for T in (1.0, 0.0):
            for trial in range(3):
                g_ = torch.Generator(device=dev).manual_seed(100 + trial)
                tgt = (torch.randn(16, Vv, device=dev, generator=g_) * 3).to(torch.bfloat16)
                dl = (tgt.view(2, 8, Vv)[:, :7].float() * 0.7
                      + torch.randn(2, 7, Vv, device=dev, generator=g_)).to(torch.bfloat16)
                tv = torch.randint(0, Vv, (2, 8), device=dev, generator=g_)
                tv[:, 1:] = tgt.view(2, 8, Vv)[:, :7].float().argmax(-1)    # drafts = target argmax (some accepted)
                tv[1, 4] = 7
                seeds = torch.tensor([1234 + trial, 99 + trial], dtype=torch.int64, device=dev)
                temp = torch.tensor([T, T], dtype=torch.float32, device=dev)
                outb = torch.zeros(2, 64, dtype=torch.int64, device=dev)
                nout, posb = torch.zeros(2, dtype=torch.int64, device=dev), torch.zeros(2, dtype=torch.int32, device=dev)
                hist, rec, taub = (torch.zeros(2, 8, dtype=torch.int64, device=dev),
                                   torch.zeros(2, 10, dtype=torch.int64, device=dev),
                                   torch.zeros(2, dtype=torch.int64, device=dev))
                tvb = tv.clone()
                n2 = torch.tensor([2], dtype=torch.int32, device=dev)
                bv.pre(2, tgt, dl, tvb, temp, n2, seeds)
                bv.post(2, tgt, dl, tvb, temp, n2, seeds, outb, nout, posb, hist, rec, taub)
                for b in range(2):
                    tok_in = torch.full((24,), R.MASK_ID, dtype=torch.int64, device=dev)
                    tok_in[:8] = tv[b]
                    o1 = torch.zeros(64, dtype=torch.int64, device=dev)
                    n1, p1 = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
                    h1, r1 = torch.zeros(8, dtype=torch.int64, device=dev), torch.zeros(10, dtype=torch.int64, device=dev)
                    ta1, y1 = torch.zeros(1, dtype=torch.int64, device=dev), torch.zeros(1, dtype=torch.int64, device=dev)
                    sv(tgt[b * 8:b * 8 + 8].contiguous(), dl[b].float().contiguous(), tok_in, T, seeds[b:b + 1].clone(),
                       o1, n1, p1, h1, r1, ta1, y1)
                    vres.append({"T": T, "single": r1.tolist(), "batched": rec[b].tolist(),
                                 "equal": r1.tolist() == rec[b].tolist()})
        unit["verifier_equal"] = all(v["equal"] for v in vres)
        # the engine's two arrangements (rows 1..6 sums, tau walk, Gumbel on row tau) vs the all-rows residual kernel:
        # 8 requests
        NBv = 8
        bvs = KB.BatchedVerifier(Vv, NBv, dev)
        nsame = ntot = 0
        for trial in range(12):
            g_ = torch.Generator(device=dev).manual_seed(700 + trial)
            tgt = (torch.randn(NBv * 8, Vv, device=dev, generator=g_) * 3).to(torch.bfloat16)
            dl = (tgt.view(NBv, 8, Vv)[:, :7].float() * 0.8
                  + torch.randn(NBv, 7, Vv, device=dev, generator=g_) * 0.6).to(torch.bfloat16)
            tv = torch.randint(0, Vv, (NBv, 8), device=dev, generator=g_)
            tv[:, 1:] = tgt.view(NBv, 8, Vv)[:, :7].float().argmax(-1)
            tv[trial % NBv, 1 + trial % 7] = 5
            temp = torch.ones(NBv, device=dev)
            temp[1] = 0.0 if trial % 3 == 0 else 0.7
            outs = []
            for arr in ("all_rows", "one", "late"):
                seeds = torch.arange(NBv, dtype=torch.int64, device=dev) * 31 + trial
                o_ = torch.zeros(NBv, 64, dtype=torch.int64, device=dev)
                n_, p_ = torch.zeros(NBv, dtype=torch.int64, device=dev), torch.zeros(NBv, dtype=torch.int32, device=dev)
                h_, r_, ta_ = (torch.zeros(NBv, 8, dtype=torch.int64, device=dev),
                               torch.zeros(NBv, 10, dtype=torch.int64, device=dev),
                               torch.zeros(NBv, dtype=torch.int64, device=dev))
                tvb = tv.clone()
                a_ = (NBv, tgt, dl, tvb, temp, torch.tensor([NBv], dtype=torch.int32, device=dev), seeds)
                b_ = (o_, n_, p_, h_, r_, ta_)
                if arr == "late":
                    bvs.pre(*a_)
                    bvs.post(*a_, *b_)
                else:
                    (bvs.all_rows if arr == "all_rows" else bvs)(*a_, *b_)
                outs.append((r_.clone(), tvb.clone(), o_.clone()))
            ntot += 1
            nsame += int(all(torch.equal(a, b) for o2_ in outs[1:] for a, b in zip(outs[0], o2_)))
        unit["verifier_split_vs_old_equal"] = f"{nsame}/{ntot}"
        unit["verifier_cases"] = vres
        torch.cuda.synchronize()
        print(json.dumps(unit, default=str)[:3000], flush=True)

    # ---------------- 1a. chunked prefill vs reference prefill
    if "prefill" in stages:
        from engine.prefill import Prefiller
        pf = bd.prefiller or Prefiller(bd)
        pr = []
        for p0 in prompts[:2] + prompts[-2:]:
            m.reset_inplace()
            torch.cuda.synchronize()
            t0 = time.time()
            lref, cref = m.forward(p0, 0, len(p0) - 1, logits_rows="last")
            torch.cuda.synchronize()
            t_ref = time.time() - t0
            for rep in range(2):
                torch.cuda.synchronize()
                t0 = time.time()
                lf, cf = pf.run(p0, 0)
                torch.cuda.synchronize()
                t_fast = time.time() - t0
            Lp = len(p0)
            r = {"prompt_len": Lp, "t_ref_s": t_ref, "t_fast_s": t_fast,
                 "logits_maxabs": float((lf - lref).abs().max()), "argmax_equal": int(lf.argmax()) == int(lref.argmax()),
                 "logits_rel": float((lf - lref).norm() / lref.norm()),
                 "canvas_maxabs": float((cf.float() - cref.float()).abs().max()),
                 "k_maxabs": float((bd.K[:, 0, :Lp].float() - m.k_cache[:, :Lp].float()).abs().max()),
                 "v_maxabs": float((bd.Vc[:, 0, :Lp].float() - m.v_cache[:, :Lp].float()).abs().max()),
                 "xring_maxabs": float((bd.xr[:, 0].float() - m.x_ring.float()).abs().max()),
                 "vdring_maxabs": float((bd.vdr[:, 0].float() - m.vd_ring.float()).abs().max())}
            pr.append(r)
            print(json.dumps(r), flush=True)
        out["prefill"] = pr

    # ---------------- 1j. prefill time of prefixes of the longest prompt (BCHECK_PF_LENS) and its per-kernel profile with
    # PDL off (early-launched PDL kernels otherwise count their wait).
    if "pftime" in stages:
        from torch.profiler import ProfilerActivity, profile
        long_p = max(prompts_all, key=len)
        pf = bd.prefiller
        pt: dict = {"wall_ms": {}, "profile_nopdl": {}}
        for L in (int(x) for x in os.environ.get("BCHECK_PF_LENS", "1500:6000:13000:20000").split(":")):
            p0 = long_p[:L]
            pf.run(p0, 0)
            ws = []
            for _ in range(3):
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                pf.run(p0, 0)
                e1.record()
                torch.cuda.synchronize()
                ws.append(e0.elapsed_time(e1))
            pt["wall_ms"][L] = sorted(ws)
            pf.set_pdl(False)
            pf.run(p0, 0)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                pf.run(p0, 0)
                torch.cuda.synchronize()
            pf.set_pdl(True)
            ka = prof.key_averages()
            top = sorted(((e.key[:70], round(e.device_time_total / 1000, 3), e.count) for e in ka
                          if e.device_time_total > 0), key=lambda x: -x[1])[:24]
            pt["profile_nopdl"][L] = {"gpu_ms": sum(e.device_time_total for e in ka) / 1000, "top": top}
            print("pftime", L, round(min(ws), 3), json.dumps(pt["profile_nopdl"][L])[:1500], flush=True)
        out["pftime"] = pt

    # ---------------- 1f''. several short prompts in one prefill pass (Prefiller.run_many) vs each prompt's solo
    # prefill: KV (prompt + parked canvas keys), CCA rings, logits and canvas must be bitwise equal; + host/GPU time
    if "pfmany" in stages:
        bd.warmup_prefill()
        row_ = int(os.environ.get("BCHECK_PFMANY_ROW", "8192"))     # largest member (rows)
        shorts = sorted({len(p): p for p in prompts_all if len(p) + 16 <= min(8192, row_)}.values(), key=len)
        if os.environ.get("BCHECK_PFMANY_CLASS"):     # members of one router row-block class only (16 or 32)
            shorts = [p for p in shorts if bd.many_class(len(p)) == int(os.environ["BCHECK_PFMANY_CLASS"])]
        import random as _rnd
        rng = _rnd.Random(5)
        groups = []
        for _ in range(int(os.environ.get("BCHECK_PFMANY_GROUPS", "12"))):
            g_, rows_ = [], 0
            for p in rng.sample(shorts, len(shorts)):
                if rows_ + len(p) + 16 <= 8192:
                    g_.append(p)
                    rows_ += len(p) + 16
            groups.append(g_)
        res_pm = []
        for g_ in groups:
            slots = list(range(len(g_)))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            many = bd.prefill_many(g_, slots)
            torch.cuda.synchronize()
            t_many = time.perf_counter() - t0
            snap = [(bd.K[:, s, :len(p) + 16].clone(), bd.Vc[:, s, :len(p) + 16].clone(), bd.xr[:, s].clone(),
                     bd.vdr[:, s].clone(), lg.clone(), cv.clone()) for p, s, (lg, cv) in zip(g_, slots, many)]
            t_solo = 0.0
            eq = []
            for p, s, sn in zip(g_, slots, snap):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                lg, cv = bd.prefill(p, s)
                torch.cuda.synchronize()
                t_solo += time.perf_counter() - t0
                cur = (bd.K[:, s, :len(p) + 16], bd.Vc[:, s, :len(p) + 16], bd.xr[:, s], bd.vdr[:, s], lg, cv)
                eq.append([bool(torch.equal(a, b)) for a, b in zip(sn, cur)])
            res_pm.append({"lens": [len(p) for p in g_], "equal": eq, "all_equal": all(all(e) for e in eq),
                           "many_ms": round(1000 * t_many, 2), "solo_ms": round(1000 * t_solo, 2)})
            print("pfmany", res_pm[-1], flush=True)
        out["pfmany"] = {"groups": res_pm, "all_equal": all(r["all_equal"] for r in res_pm)}

    # ---------------- 1c. admission compile check (server path: warm-up, then admissions from another thread)
    if "admit" in stages:
        import glob as _glob
        import threading
        cache = os.path.expanduser("~/.triton/cache")

        def kernels_now():
            return set(_glob.glob(cache + "/*/*.json"))
        if not bd.graphs:
            bd.capture()
        bd.warmup_prefill()
        torch.cuda.synchronize()
        log = []

        def worker():
            for i, p0 in enumerate(prompts_all[:min(12, bd.bmax)]):
                before = kernels_now()
                t0 = time.time()
                b, _ = bd.admit(p0, seed=i, temperature=1.0)
                NBk = bd.bucket(bd.n_host)
                bd.step(NBk)
                torch.cuda.synchronize()
                new = sorted(os.path.basename(x) for x in kernels_now() - before)
                log.append({"i": i, "len": len(p0), "pos": b, "s": round(time.time() - t0, 3), "compiled": new})
            while bd.n_host:
                bd.remove(bd.n_host - 1)
        th = threading.Thread(target=worker)
        th.start()
        th.join()
        out["admit"] = log
        print(json.dumps(log), flush=True)

    # ---------------- 1h. prefill stress: every packet prompt, shortest first, back to back on a side stream (the
    # server's prefill thread pattern), R rounds; a stall > 90 s is reported as a hang (the GPU is then unusable)
    if "pfstress" in stages:
        import threading
        bd.warmup_prefill()
        order_ = sorted(prompts_all, key=len) if os.environ.get("BCHECK_PF_ORDER", "sjf") == "sjf" else prompts_all
        rounds = int(os.environ.get("BCHECK_PF_ROUNDS", "6"))
        st_ = {"done": 0, "cur": None}
        pfs = torch.cuda.Stream()

        def work():
            for rd in range(rounds):
                for i, p0 in enumerate(order_):
                    st_["cur"] = (rd, i, len(p0))
                    with torch.cuda.stream(pfs):
                        bd.prefill(p0, i % bd.bmax)
                    pfs.synchronize()
                    st_["done"] += 1
        th = threading.Thread(target=work, daemon=True)
        t0 = time.time()
        th.start()
        last, tl_ = -1, time.time()
        hung = None
        while th.is_alive():
            th.join(timeout=5)
            if st_["done"] != last:
                last, tl_ = st_["done"], time.time()
            elif time.time() - tl_ > 90:
                hung = st_["cur"]
                break
        out["pfstress"] = {"prefills": st_["done"], "wall_s": time.time() - t0, "hung_at": hung,
                           "order": os.environ.get("BCHECK_PF_ORDER", "sjf")}
        print("pfstress", json.dumps(out["pfstress"]), flush=True)
        if hung:
            return out

    # ---------------- 1b. one pass on identical state: reference vs single engine vs batched (2 requests)
    if "pass" in stages:
        pres = []
        for pi in range(min(3, len(prompts))):
            p0, p1 = prompts[pi], prompts[(pi + 1) % len(prompts)]
            while bd.n_host:
                bd.remove(bd.n_host - 1)
            bd.admit(p1, seed=7, temperature=0.0)                   # another request at position 0
            b, _ = bd.admit(p0, seed=3, temperature=0.0)            # the compared request at position 1
            bd_drafts0 = bd.tok_v[b].clone()
            bd_dlog0 = bd.dlog[b].float().clone()
            fd0.start(p0, seed=3)
            P = int(fd0.pos)
            tok8 = fd0.tok_in[:8].clone()
            r = {"prompt_len": len(p0), "init_drafts_equal": bool((bd_drafts0 == tok8).all()),
                 "init_dlog_maxabs": float((bd_dlog0 - fd0.dlog).abs().max())}
            bd.tok_v[b].copy_(tok8)
            bd.dlog[b].copy_(fd0.dlog.to(torch.bfloat16))
            lref, cref = m.forward(tok8.tolist(), P, P)               # oracle (writes ref KV P..P+7: same values)
            fd0._step()
            torch.cuda.synchronize()
            l_fd = fd0.logits_buf.float().clone()
            h_fd = fd0.hid[8:].float().clone()
            NB = 2
            bd._step(NB)
            torch.cuda.synchronize()
            l_bd = bd.logits[b * 8:b * 8 + 8].float()
            h_bd = bd.hid[NB * 8 + b * 16:NB * 8 + b * 16 + 16].float()
            r.update({"logits_fast_vs_ref_maxabs": float((l_fd - lref).abs().max()),
                      "logits_batched_vs_ref_maxabs": float((l_bd - lref).abs().max()),
                      "logits_batched_vs_fast_maxabs": float((l_bd - l_fd).abs().max()),
                      "canvas_h_fast_vs_ref_maxabs": float((h_fd - cref.float()).abs().max()),
                      "canvas_h_batched_vs_ref_maxabs": float((h_bd - cref.float()).abs().max()),
                      "argmax_ref": lref.argmax(-1).tolist(), "argmax_fast": l_fd.argmax(-1).tolist(),
                      "argmax_batched": l_bd.argmax(-1).tolist(),
                      "rec_fast": fd0.pass_rec.tolist(), "rec_batched": bd.rec[b].tolist(),
                      "drafts_after_fast": fd0.tok_in[:8].tolist(), "drafts_after_batched": bd.tok_v[b].tolist()})
            pres.append(r)
            print(json.dumps(r)[:1500], flush=True)
        out["pass"] = pres
        while bd.n_host:
            bd.remove(bd.n_host - 1)

    # ---------------- 1j. same-container A/B of switches read at capture: identical tokens at T=0 and T=1 (bitwise
    # check of a change that must not alter outputs; needs --env ZAYA_BPREFILL_ASYNC=0: tokens follow the join schedule).
    # BCHECK_AB_ENV = "k=v;k=v|k=v;..." (config 0 is the reference)
    if "envab" in stages:
        from engine import fastlaunch as _FL      # (applied at import: re-applied per config)
        cfgs = os.environ.get("BCHECK_AB_ENV", "|").split("|")
        res_ab = []
        for cfg in cfgs:
            for kv in filter(None, cfg.split(";")):
                k_, v_ = kv.split("=", 1)
                os.environ[k_] = v_
            _FL.install()
            bd.graphs = {}
            bd.capture()
            res_ab.append({T: many(prompts, [700 + i for i in range(len(prompts))], T) for T in (0.0, 1.0)})
        out["envab"] = {"cfgs": cfgs}
        for ci in range(1, len(cfgs)):
            out["envab"][f"cfg{ci}"] = {f"T{T}": {"equal": [a[0] == b[0] for a, b in zip(res_ab[0][T], res_ab[ci][T])],
                                                  "taus_equal": [a[1] == b[1] for a, b in zip(res_ab[0][T], res_ab[ci][T])]}
                                        for T in (0.0, 1.0)}
        out["envab"]["lens"] = [len(a[0]) for a in res_ab[0][1.0]]
        out["envab"]["tpp_T1"] = [1 + sum(t for _, ts in r[1.0] for t in ts) / max(1, sum(len(ts) for _, ts in r[1.0]))
                                  for r in res_ab]
        print("envab", json.dumps(out["envab"]), flush=True)

    # ---------------- 1j'. schedule replay: run the scheduler (current env: async prefill, pipelined joins/retires)
    # with its decode-stream operation log, then execute exactly that schedule synchronously (prefill on the main
    # stream, a full sync after every pass) -> every request's tokens must be identical. Proves the asynchronous
    # scheduler computes what its schedule defines (no stale state, slot reuse or ordering bug), whatever the
    # schedule is. BCHECK_REPLAY_BMAX caps concurrent requests (joins and leaves mid-run). BCHECK_REPLAY_CANCEL=1:
    # every second request is cancelled (queued, being prefilled, or after 1..200 tokens); what a cancelled request
    # had received must be a prefix of its replayed tokens, every other request identical.
    if "replay" in stages:
        os.environ["ZAYA_BOPLOG"] = "1"
        if not bd.graphs:
            bd.capture()
        rp = {}
        for ci, cfg in enumerate(os.environ.get("BCHECK_REPLAY_ENV", "").split("|")):
          for kv in filter(None, cfg.split(";")):
            k_, v_ = kv.split("=", 1)
            os.environ[k_] = v_
          for T in (0.0, 1.0):
              while bd.n_host:
                  bd.remove(bd.n_host - 1)
              bd.free_slots = list(range(bd.bmax))
              sch = Bm.Scheduler(bd)
              cap = int(os.environ.get("BCHECK_REPLAY_BMAX", "0"))
              reqs = [Bm.Req(p, gen - 8 * (i % 5), T, 900 + i) for i, p in enumerate(prompts)]
              for r in reqs:
                  sch.q.append(r)
              if cap:      # admission cap: only `cap` free slots, the rest released as requests leave
                  bd.free_slots = list(range(cap))
              sch.start()
              if os.environ.get("BCHECK_REPLAY_CANCEL", "0") == "1":
                  import threading

                  def canceller(i, r):
                      if i % 4 == 1:        # by time: in the queue, in the prefill or just joined
                          time.sleep(0.004 * i)
                      else:                 # after so many tokens
                          while len(r.toks) < 1 + (37 * i) % 200 and not r.done.is_set():
                              time.sleep(0.0005)
                      if not r.done.is_set():
                          r.was_cancelled = True
                          sch.cancel(r)
                  cth = [threading.Thread(target=canceller, args=(i, r)) for i, r in enumerate(reqs) if i % 2]
                  for th in cth:
                      th.start()
                  for th in cth:
                      th.join()
              for r in reqs:
                  r.done.wait()
              can = [getattr(r, "was_cancelled", False) for r in reqs]
              ncan = [sum(can), sum(1 for c, r in zip(can, reqs) if c and not r.toks)]
              t_idle = time.time()
              while (sch.slot_pend or sch.active or len(bd.free_slots) != (cap or bd.bmax)) and time.time() - t_idle < 5:
                  time.sleep(0.01)
              slots_back = sorted(bd.free_slots) == list(range(cap or bd.bmax))
              sch.stop = True
              sch.thread.join(timeout=10)
              if sch.async_pf:
                  sch.pf_thread.join(timeout=10)
              torch.cuda.synchronize()
              log = list(sch.oplog)
              # synchronous replay
              while bd.n_host:
                  bd.remove(bd.n_host - 1)
              bd.free_slots = list(range(bd.bmax))
              pos: list = []
              toks: dict = {}
              fin: dict = {}

              def emit(r, ts):
                  lst = toks.setdefault(id(r), [])
                  for t_ in ts:
                      if fin.get(id(r)):
                          return
                      lst.append(t_)
                      if t_ in R.EOS_IDS or len(lst) >= r.max_new:
                          fin[id(r)] = True
              n_pass = 0
              for op in log:
                  if op[0] == "join":
                      r, slot = op[1], op[2]
                      logits, canvas = bd.prefill(r.prompt, slot)
                      b, y = bd.join(slot, len(r.prompt), logits, canvas, r.seed, r.temperature)
                      assert b == len(pos)
                      pos.append(r)
                      emit(r, [y])
                      if r.max_new <= 1:
                          fin[id(r)] = True
                  elif op[0] == "remove":
                      b = op[1]
                      bd.remove(b)
                      pos[b] = pos[-1]
                      pos.pop()
                  else:
                      NB = op[1]
                      bd.step(NB)
                      torch.cuda.synchronize()
                      rec = bd.rec[:NB].tolist()
                      for b, r in enumerate(pos):
                          if not fin.get(id(r)):
                              tau = rec[b][1]
                              emit(r, rec[b][2:2 + tau + 1])
                      n_pass += 1
              eq = [(toks.get(id(r), [])[:len(r.toks)] if c else toks.get(id(r), [])) == r.toks
                    for r, c in zip(reqs, can)]
              rp[f"cfg{ci}_T{T}"] = {"cfg": cfg, "equal": eq, "n_equal": sum(eq), "n": len(eq), "passes": n_pass,
                             "cancelled": ncan[0], "cancelled_before_first_token": ncan[1], "slots_back": slots_back,
                             "joins": sum(1 for o in log if o[0] == "join"),
                             "removes": sum(1 for o in log if o[0] == "remove"),
                             "match_len": [_ml(r.toks, toks.get(id(r), [])) for r in reqs],
                             "lens": [len(r.toks) for r in reqs]}
              print("replay", ci, T, json.dumps(rp[f"cfg{ci}_T{T}"]), flush=True)
        out["replay"] = rp
        os.environ["ZAYA_BOPLOG"] = "0"
        bd.free_slots = list(range(bd.bmax))

    # ---------------- 1k. batch invariance: every prompt served alone (batched engine, one request) vs all prompts
    # together (current env's scheduler), T=0 and T=1, same seeds -> tokens equal?
    if "solo" in stages:
        if not bd.graphs:
            bd.capture()
        seeds = [700 + i for i in range(len(prompts))]
        so = {}
        for T in (0.0, 1.0):
            alone = [many([p], [seeds[i]], T)[0] for i, p in enumerate(prompts)]
            tog = many(prompts, seeds, T)
            so[f"T{T}"] = {"equal": [a[0] == b[0] for a, b in zip(alone, tog)],
                           "match_len": [_ml(a[0], b[0]) for a, b in zip(alone, tog)],
                           "lens": [len(a[0]) for a in alone]}
        out["solo"] = so
        print("solo", json.dumps(so), flush=True)

    # ---------------- 2/3. end-to-end: single vs batched
    def single_run(dec, T, seeds):
        res = []
        for i, p in enumerate(prompts):
            toks, taus = Fm.generate(dec, p, gen, seed=seeds[i])
            res.append((toks, taus))
        return res

    def stats(res):
        taus = [t for _, ts in res for t in ts]
        n = len(taus)
        return {"passes": n, "tokens_per_pass": 1 + sum(taus) / max(n, 1),
                "acc_by_pos": [sum(1 for t in taus if t > i) / max(n, 1) for i in range(7)]}

    if "greedy" in stages:
        fd0.capture()
        t0 = time.time()
        single = single_run(fd0, 0.0, list(range(len(prompts))))
        out["greedy_single_s"] = time.time() - t0
        bd.capture()
        t0 = time.time()
        # different lengths: request i stops at gen - 16 i (joins and leaves mid-run when n_prompts > bmax)
        sch = Bm.Scheduler(bd)
        reqs = [Bm.Req(p, gen - 16 * (i % 4), 0.0, i) for i, p in enumerate(prompts)]
        for r in reqs:
            sch.q.append(r)
        sch.start()
        for r in reqs:
            r.done.wait()
        sch.stop = True
        out["greedy_batched_s"] = time.time() - t0
        g = []
        for i, r in enumerate(reqs):
            if r.error:
                raise r.error
            s_t = single[i][0][:len(r.toks)]
            g.append({"len": len(r.toks), "match": _ml(s_t, r.toks), "single_tpp": stats([single[i]])["tokens_per_pass"],
                      "batched_tpp": stats([(r.toks, r.taus)])["tokens_per_pass"]})
        out["greedy"] = g
        out["greedy_passes"] = sch.passes
        out["greedy_mean_active"] = sch.pass_rows / max(sch.passes, 1)
        print(json.dumps(g), flush=True)
    if "temp1" in stages:
        fd1 = Fm.FastDecoder(m, temperature=1.0)
        fd1.fold = fd0.fold
        fd1.capture()
        single = single_run(fd1, 1.0, [1000 + i for i in range(len(prompts))])
        if not bd.graphs:
            bd.capture()
        bres = Bm.generate_many(bd, prompts, gen, seeds=[1000 + i for i in range(len(prompts))], temperature=1.0)
        out["temp1_single"] = stats(single)
        out["temp1_batched"] = stats(bres)
        out["temp1_same_tokens"] = [_ml(a[0], b[0]) for a, b in zip(single, bres)]
        print(json.dumps({k: out[k] for k in ("temp1_single", "temp1_batched", "temp1_same_tokens")}), flush=True)

    # ---------------- 4. timing per bucket. BCHECK_TIMING_ENV = "k=v;k=v|k=v;...": configs (switches read at capture)
    # timed in this order on the same GPU (default: the current one)
    for cfg in (os.environ.get("BCHECK_TIMING_ENV", "").split("|") if timing else []):
        while bd.n_host:
            bd.remove(bd.n_host - 1)
        for kv in filter(None, cfg.split(";")):
            k_, v_ = kv.split("=", 1)
            os.environ[k_] = v_
        tim = {}
        bd.graphs = {}
        bd.capture()
        # long-ish live contexts: the packet prompts cycled
        while bd.n_host:
            bd.remove(bd.n_host - 1)
        for NB in sorted(int(x) for x in timing.split(",") if x):
            if NB > bd.bmax:
                continue
            if os.environ.get("BCHECK_TIMING_CTX", "") == "real":   # real serving mixes (bench/ctxmix.py) per NB
                from bench.ctxmix import mix_for
                while bd.n_host:
                    bd.remove(bd.n_host - 1)
                torch.cuda.synchronize()
                long_p = max(prompts_all, key=len)
                for i, c in enumerate(mix_for(NB)):
                    bd.admit(long_p[:c], seed=i, temperature=1.0)
            while bd.n_host < NB:
                i = bd.n_host
                if os.environ.get("BCHECK_TIMING_CTX", "") == "tail":   # benchmark tail: contexts 1k-4.5k
                    long_p = max(prompts_all, key=len)
                    bd.admit(long_p[:1000 + (i * 397) % 3500], seed=i, temperature=1.0)
                else:
                    bd.admit(prompts[i % len(prompts)], seed=i, temperature=1.0)
            NBk = bd.bucket(NB)
            st = [t_.clone() for t_ in (bd.pos, bd.tok_v, bd.n_out, bd.seed, bd.tau, bd.dlog)]
            for _ in range(3):
                bd.step(NBk)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            n = 20
            e0.record()
            for _ in range(n):
                bd.step(NBk)
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / n
            tim[NB] = {"bucket": NBk, "ms_per_pass": ms, "req_passes_per_s": NB * 1000 / ms,
                       "mean_ctx": float(bd.pos[:NB].float().mean())}
            # last layer's routing: tiles of the grouped MoE, rows per expert
            tim[NB]["moe_tiles_last_layer"] = int(bd.moe.ntile[0])
            tim[NB]["route_hist_last_layer"] = torch.bincount(bd.route[:NBk * 24].long(), minlength=17).tolist()
            for t_, v_ in zip((bd.pos, bd.tok_v, bd.n_out, bd.seed, bd.tau, bd.dlog), st):
                t_.copy_(v_)
            print(NB, tim[NB], flush=True)
            if os.environ.get("BCHECK_PROFILE", "1") == "1":
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(3):
                        bd._step(NBk)
                    torch.cuda.synchronize()
                ka = prof.key_averages()
                rows_ = sorted(((e.key, e.device_time_total / 3) for e in ka if e.device_time_total > 0),
                               key=lambda x: -x[1])[:25]
                tim[f"profile_{NB}"] = [(k[:80], round(v, 1)) for k, v in rows_]
                for t_, v_ in zip((bd.pos, bd.tok_v, bd.n_out, bd.seed, bd.tau, bd.dlog), st):
                    t_.copy_(v_)
        out.setdefault("timing", []).append({"env": cfg, **tim})
    return out


@app.function(image=image, gpu="B200", volumes=VOLUMES, secrets=[hf_secret], timeout=2 * 3600)
def check_b200(n_prompts: int, gen: int, bmax: int, timing: str, env: str, stages: str) -> dict:
    return body(n_prompts, gen, bmax, timing, env, stages)


@app.local_entrypoint()
def main(n_prompts: int = 6, gen: int = 256, bmax: int = 4, timing: str = "", env: str = "",
         stages: str = "unit,greedy,temp1", tag: str = ""):
    gs = git_state()
    with Timer() as t:
        out = check_b200.remote(n_prompts, gen, bmax, timing, env, stages)
    out["git"] = gs
    out["remote_wall_s"] = t.s
    name = f"batchedcheck_B200{('_' + tag) if tag else ''}"
    path = write_result(name, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("env",)}, indent=1, default=str)[:6000])
    print(f"wrote {path}")
