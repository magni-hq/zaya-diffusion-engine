"""Fused per-layer glue for the 24-row decode pass (replaces ~70 small PyTorch kernels per layer).

Numerics follow engine/ref.py exactly (same roundings, fp32 residual stream):
  embed_norm:  h0 = bf(bf(e + b_in) * s_in); res = fp32(h0); out = RMSNorm(bf(res))
  post norms:  res = (x + hb) * hs + (res + rb) * rs  (fp32);  out = bf(bf(xn * rsqrt(mean xn^2 + eps)) * w),
               xn = fp32(bf(res)); MXFP8 quantization of the post-attention one (MoE input)
  router:      u = bf(m_in @ Wd^T + bd); if layer > 0: u = bf(u + rs_prev * scale); rs = u (with the fold: computed
               from extra rows of the qkv and o_proj GEMMs, FastDecoder._make_fold);
               z = RMSNorm256(u); z = bf(gelu(bf(fc1 z + b1))); z = bf(gelu(bf(fc2 z + b2)));
               logits = bf(out z); P = softmax(logits); k = argmax(P + bias); w = P[k]
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

from . import PDL as _PDL_DEFAULT

_EPS = tl.constexpr(1e-5)


@triton.jit
def _rms_out(res, w_ptr, offs, N: tl.constexpr):
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    y = (xn * inv).to(tl.bfloat16).to(tl.float32)
    return (y * tl.load(w_ptr + offs).to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _mx_store(out, xq_ptr, xs_ptr, r, N: tl.constexpr):
    xb = tl.reshape(out.to(tl.float32), [N // 32, 32])
    amax = tl.maximum(tl.max(tl.abs(xb), 1), 1.1754943508222875e-38)
    sb = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 0.0), 254.0)
    q = (xb / tl.exp2(sb - 127.0)[:, None]).to(tl.float8e4nv)
    tl.store(xq_ptr + r * N + tl.arange(0, N), tl.reshape(q, [N]))
    tl.store(xs_ptr + r * (N // 32) + tl.arange(0, N // 32), sb.to(tl.uint8))


@triton.jit
def _embed_norm_kernel(tok_ptr, emb_ptr, b_ptr, s_ptr, w_ptr, res_ptr, out_ptr, inv_ptr, N: tl.constexpr,
                       PDL: tl.constexpr, ge_ptr=None, CG: tl.constexpr = False):
    if PDL:
        gdc_wait()
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    t = tl.load(tok_ptr + r).to(tl.int64)
    e = tl.load(emb_ptr + t * N + offs).to(tl.float32)
    h = (e + tl.load(b_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    h = (h * tl.load(s_ptr + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if CG:      # trained canvas offsets (engine/drafter.py)
        h += tl.load(ge_ptr + (r - 8) * N + offs, mask=r >= 8, other=0.0)
    tl.store(res_ptr + r * N + offs, h)
    tl.store(out_ptr + r * N + offs, _rms_out(h, w_ptr, offs, N))
    xn = h.to(tl.bfloat16).to(tl.float32)
    tl.store(inv_ptr + r, 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS))
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _resnorm_moe_kernel(part_ptr, route_ptr, rw_ptr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, out_ptr, inv_ptr,
                        N: tl.constexpr, KS: tl.constexpr, PDL: tl.constexpr, gm_ptr=None, sm_ptr=None,
                        CG: tl.constexpr = False, SM: tl.constexpr = False):
    """Finishes the split-K MoE for row r (x = bf(bf(sum of partials) * bf(router weight)), skip class -> 0), then the
    scaled residual + RMSNorm. The norm weight is loaded before the PDL wait (after it, its HBM latency sat on the
    critical path: -0.023 / -0.027 ms/pass)."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    wn = tl.load(w_ptr + offs).to(tl.float32)
    if CG:
        gm = tl.load(gm_ptr + (r - 8) * N + offs, mask=r >= 8, other=0.0)
        if SM:
            sm = tl.load(sm_ptr + offs, mask=r >= 8, other=0.0)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    rt = tl.load(route_ptr + r)
    acc = tl.zeros([N], tl.float32)
    for ks in tl.static_range(KS):
        acc += tl.load(part_ptr + (ks * 32 + r) * N + offs)
    w = tl.load(rw_ptr + r).to(tl.bfloat16).to(tl.float32)
    x = acc.to(tl.bfloat16).to(tl.float32) * w
    x = tl.where(rt == 16, 0.0, x).to(tl.bfloat16)
    xf = x.to(tl.float32)
    if CG:
        if SM:
            xf = xf * (1.0 + sm)
        xf = (xf + gm).to(tl.bfloat16).to(tl.float32)
    res = tl.load(res_ptr + r * N + offs)
    res = (xf + hb) * hs + (res + rb) * rsc
    tl.store(res_ptr + r * N + offs, res)
    # same expressions as _rms_out, inv computed once
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    y = (xn * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * N + offs, (y * wn).to(tl.bfloat16))
    tl.store(inv_ptr + r, inv)


@triton.jit
def _resnorm_fold_kernel(o_ptr, OS: tl.constexpr, res_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, xq_ptr, xs_ptr, p_ptr,
                         PSR: tl.constexpr, invp_ptr, c_ptr, db_ptr, rsprev_ptr, sc_ptr, u_ptr, N: tl.constexpr,
                         HAS_EDA: tl.constexpr, PDL: tl.constexpr):
    """Post-attention scaled residual + RMSNorm + MXFP8 that also finishes the router fold:
       u = bf(inv * (f1 + f2 / inv' + c) + down.bias),  f1 = o[:, N:N+256] + o[:, N+256:N+512]   (D1 a, hi + lo)
                                                         f2 = p[:, 1536:1792] + p[:, 1792:2048]   (D2 qkv_in, hi + lo)
       then the EDA term u = bf(u + rs_prev * scale) -> router state of this layer (vLLM router_fold.py)."""
    r = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    k = tl.arange(0, 256)
    cv = tl.load(c_ptr + k)
    dbv = tl.load(db_ptr + k).to(tl.float32)
    if HAS_EDA:
        scv = tl.load(sc_ptr + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(o_ptr + r * OS + offs).to(tl.float32)
    res = tl.load(res_ptr + r * N + offs)
    res = (x + hb) * hs + (res + rb) * rsc
    tl.store(res_ptr + r * N + offs, res)
    out = _rms_out(res, w_ptr, offs, N)
    _mx_store(out, xq_ptr, xs_ptr, r, N)
    xn = res.to(tl.bfloat16).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
    f1 = tl.load(o_ptr + r * OS + N + k).to(tl.float32) + tl.load(o_ptr + r * OS + N + 256 + k).to(tl.float32)
    f2 = tl.load(p_ptr + r * PSR + 1536 + k).to(tl.float32) + tl.load(p_ptr + r * PSR + 1792 + k).to(tl.float32)
    invp = tl.load(invp_ptr + r)
    u = (inv * (f1 + f2 / invp + cv) + dbv).to(tl.bfloat16).to(tl.float32)
    if HAS_EDA:
        u = (u + tl.load(rsprev_ptr + r * 256 + k).to(tl.float32) * scv).to(tl.bfloat16).to(tl.float32)
    tl.store(u_ptr + r * 256 + k, u.to(tl.bfloat16))


@triton.jit
def _ldx8(o_ptr, r, OS: tl.constexpr, NR: tl.constexpr, offs):
    """Sum of the 8 per-head o_proj partials of row r over columns offs, in head order."""
    po = o_ptr + r * OS
    ps = NR * OS
    x = tl.load(po + offs)
    x += tl.load(po + ps + offs)
    x += tl.load(po + 2 * ps + offs)
    x += tl.load(po + 3 * ps + offs)
    x += tl.load(po + 4 * ps + offs)
    x += tl.load(po + 5 * ps + offs)
    x += tl.load(po + 6 * ps + offs)
    x += tl.load(po + 7 * ps + offs)
    return x


@triton.jit
def _fold_fc1_split_kernel(o_ptr, OS: tl.constexpr, res_ptr, resn_ptr, hs_ptr, hb_ptr, rs_ptr, rb_ptr, w_ptr, out_ptr,
                           xq_ptr, xs_ptr, p_ptr, PSR: tl.constexpr, invp_ptr, c_ptr, db_ptr, rsprev_ptr, sc_ptr, u_ptr,
                           rnw_ptr, w1_ptr, b1_ptr, h1_ptr, N: tl.constexpr, NR: tl.constexpr, HAS_EDA: tl.constexpr,
                           PDL: tl.constexpr, go_ptr=None, gc_ptr=None, CG: tl.constexpr = False):
    """Post-attention norm on the 8 per-head fp32 o_proj partials + router fc1, split over 2 * NR programs: programs
    r < NR run only the router chain of row r (partials + residual -> rsqrt -> folded router state u -> fc1, all inputs
    loaded in one round trip right after the PDL wait), programs NR + r the MoE-input half (residual update, RMSNorm,
    MXFP8), in parallel, so the MXFP8 work and its stores leave the router's critical path. The new residual goes to
    resn_ptr (the other buffer of a ping-pong pair: both halves read the old residual at res_ptr, so neither can
    overwrite it). The GELU runs on the real row only, not on the 16-row padded MMA tile."""
    pid = tl.program_id(0)
    offs = tl.arange(0, N)
    hb = tl.load(hb_ptr + offs).to(tl.float32)
    hs = tl.load(hs_ptr + offs).to(tl.float32)
    rb = tl.load(rb_ptr + offs).to(tl.float32)
    rsc = tl.load(rs_ptr + offs).to(tl.float32)
    if CG:      # offsets of the canvas rows: attention output, and what it adds to the folded router projection
        cr = pid % NR - 8
        go = tl.load(go_ptr + cr * N + offs, mask=cr >= 0, other=0.0)
    if pid < NR:
        r = pid
        k = tl.arange(0, 256)
        cv = tl.load(c_ptr + k)
        if CG:
            cv += tl.load(gc_ptr + cr * 256 + k, mask=cr >= 0, other=0.0)
        dbv = tl.load(db_ptr + k).to(tl.float32)
        if HAS_EDA:
            scv = tl.load(sc_ptr + k).to(tl.float32)
        w1 = tl.load(w1_ptr + k[:, None] * 256 + k[None, :])                  # [256 out, 256 in] weight prologue
        b1 = tl.load(b1_ptr + k).to(tl.float32)
        rnw = tl.load(rnw_ptr + k).to(tl.float32)
        if PDL:
            gdc_launch_dependents()
            gdc_wait()
        x = _ldx8(o_ptr, r, OS, NR, offs)
        res = tl.load(res_ptr + r * N + offs)
        fh = _ldx8(o_ptr, r, OS, NR, N + k)
        fl = _ldx8(o_ptr, r, OS, NR, N + 256 + k)
        f2 = tl.load(p_ptr + r * PSR + 1536 + k).to(tl.float32) + tl.load(p_ptr + r * PSR + 1792 + k).to(tl.float32)
        invp = tl.load(invp_ptr + r)
        if HAS_EDA:
            rsp = tl.load(rsprev_ptr + r * 256 + k).to(tl.float32)
        x = x.to(tl.bfloat16).to(tl.float32)
        if CG:
            x = (x + go).to(tl.bfloat16).to(tl.float32)
        res = (x + hb) * hs + (res + rb) * rsc
        xn = res.to(tl.bfloat16).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
        f1 = fh.to(tl.bfloat16).to(tl.float32) + fl.to(tl.bfloat16).to(tl.float32)
        u = (inv * (f1 + f2 / invp + cv) + dbv).to(tl.bfloat16).to(tl.float32)
        if HAS_EDA:
            u = (u + rsp * scv).to(tl.bfloat16).to(tl.float32)
        tl.store(u_ptr + r * 256 + k, u.to(tl.bfloat16))
        inv2 = 1.0 / tl.sqrt(tl.sum(u * u, 0) / 256 + _EPS)
        z = (u * inv2).to(tl.bfloat16).to(tl.float32) * rnw
        rid = tl.arange(0, 16)[:, None]
        za = tl.where(rid == 0, z[None, :], 0.0).to(tl.bfloat16)              # [16, 256], row 0 = z
        y = tl.dot(za, tl.trans(w1)) + b1[None, :]
        y0 = tl.max(tl.where(rid == 0, y, -float("inf")), 0)
        y0 = _gelu(y0.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(h1_ptr + r * 256 + k, y0)
    else:
        r = pid - NR
        wn = tl.load(w_ptr + offs).to(tl.float32)
        if PDL:
            gdc_launch_dependents()
            gdc_wait()
        x = _ldx8(o_ptr, r, OS, NR, offs).to(tl.bfloat16).to(tl.float32)
        if CG:
            x = (x + go).to(tl.bfloat16).to(tl.float32)
        res = tl.load(res_ptr + r * N + offs)
        res = (x + hb) * hs + (res + rb) * rsc
        tl.store(resn_ptr + r * N + offs, res)
        xn = res.to(tl.bfloat16).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(xn * xn, 0) / N + _EPS)
        out = ((xn * inv).to(tl.bfloat16).to(tl.float32) * wn).to(tl.bfloat16)
        tl.store(out_ptr + r * N + offs, out)
        _mx_store(out, xq_ptr, xs_ptr, r, N)


@triton.jit
def _router_fc2_out_row_kernel(h1_ptr, w2_ptr, b2_ptr, wo_ptr, bias_ptr, route_ptr, rw_ptr, PDL: tl.constexpr):
    """Row r of the router after fc1: fc2 + GELU (as _router_fc_kernel), out_proj, softmax, biased argmax (as
    _router_out_kernel). fc2 and out weights are loaded before the PDL wait; 16-row padded tensor-core tiles. The MoE
    may launch at this kernel's start (its stage 1 does nothing before its own wait)."""
    r = tl.program_id(0)
    k = tl.arange(0, 256)
    rid = tl.arange(0, 16)[:, None]
    w2 = tl.load(w2_ptr + k[:, None] * 256 + k[None, :])
    b2 = tl.load(b2_ptr + k).to(tl.float32)
    c = tl.arange(0, 32)
    cm = c < 17
    wo = tl.load(wo_ptr + c[:, None] * 256 + k[None, :], mask=cm[:, None], other=0.0)
    bias = tl.load(bias_ptr + c, mask=cm, other=0.0)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    h = tl.load(h1_ptr + r * 256 + rid * 0 + k[None, :], mask=rid == 0, other=0.0)       # [16, 256] bf16
    y = tl.dot(h, tl.trans(w2)) + b2[None, :]
    y = _gelu(y.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    y = tl.where(rid == 0, y, 0.0).to(tl.bfloat16)
    lg = tl.dot(y, tl.trans(wo)).to(tl.bfloat16).to(tl.float32)                           # [16, 32]
    lg = tl.where(cm[None, :], lg, -float("inf"))
    p = tl.exp(lg - tl.max(lg, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    biased = tl.where(cm[None, :], p + bias[None, :], -float("inf"))
    best = tl.max(biased, 1)
    kk = tl.min(tl.where(biased == best[:, None], c[None, :], 64), 1)
    w = tl.sum(tl.where(c[None, :] == kk[:, None], p, 0.0), 1)
    r16 = tl.arange(0, 16)
    tl.store(route_ptr + r + r16 * 0, kk, mask=r16 == 0)
    tl.store(rw_ptr + r + r16 * 0, w, mask=r16 == 0)
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _gelu(x):
    return 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))


@triton.jit
def _router_fc_kernel(in_ptr, nw_ptr, w_ptr, b_ptr, out_ptr, M, BO: tl.constexpr, PDL: tl.constexpr):
    """out[:, cols] = bf(gelu(bf(in @ W[cols]^T + b))) for all rows.
    Grid over 256 / BO output-column tiles, every CTA handles all (<= 32) rows."""
    t = tl.program_id(0)
    rows = tl.arange(0, 32)
    rm = rows < M
    k = tl.arange(0, 256)
    cols = t * BO + tl.arange(0, BO)
    w = tl.load(w_ptr + cols[:, None] * 256 + k[None, :])                      # [BO, 256] bf16 weight prologue
    bias = tl.load(b_ptr + cols).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(in_ptr + rows[:, None] * 256 + k[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    y = tl.dot(x.to(tl.bfloat16), tl.trans(w))                                 # [32, BO]
    y = (y + bias[None, :]).to(tl.bfloat16).to(tl.float32)
    y = _gelu(y).to(tl.bfloat16)
    tl.store(out_ptr + rows[:, None] * 256 + cols[None, :], y, mask=rm[:, None])
    if PDL:
        gdc_launch_dependents()


@triton.jit
def _router_down_sk_kernel(x_ptr, w_ptr, part_ptr, M, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           KS: tl.constexpr, PDL: tl.constexpr):
    """Router down projection, split-K: grid (256/BN, KS); fp32 partials part[ks, 32, 256] (epilogue in fc1)."""
    nt = tl.program_id(0)
    ks = tl.program_id(1)
    offs_m = tl.arange(0, 32)
    offs_n = nt * BN + tl.arange(0, BN)
    KR: tl.constexpr = K // KS
    kf = ks * KR + tl.arange(0, BK)
    w_first = tl.load(w_ptr + offs_n[:, None] * K + kf[None, :])
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    x = tl.load(x_ptr + offs_m[:, None] * K + kf[None, :], mask=offs_m[:, None] < M, other=0.0)
    acc = tl.dot(x, tl.trans(w_first))
    for k0 in tl.range(ks * KR + BK, ks * KR + KR, BK, num_stages=4):
        offs_k = k0 + tl.arange(0, BK)
        xx = tl.load(x_ptr + offs_m[:, None] * K + offs_k[None, :], mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * K + offs_k[None, :])
        acc += tl.dot(xx, tl.trans(w))
    tl.store(part_ptr + (ks * 32 + offs_m[:, None]) * 256 + offs_n[None, :], acc)


@triton.jit
def _router_fc1_sk_kernel(part_ptr, db_ptr, rsprev_ptr, sc_ptr, u_ptr, nw_ptr, w_ptr, b_ptr, out_ptr, M,
                          KS: tl.constexpr, HAS_EDA: tl.constexpr, BO: tl.constexpr, PDL: tl.constexpr):
    """Finishes the split-K router down (sum + bias -> bf16, + router state * scale -> bf16 = new router state,
    written by CTA 0), then fc1 exactly as _router_fc_kernel on z = RMSNorm256(u)."""
    t = tl.program_id(0)
    rows = tl.arange(0, 32)
    rm = rows < M
    k = tl.arange(0, 256)
    cols = t * BO + tl.arange(0, BO)
    w = tl.load(w_ptr + cols[:, None] * 256 + k[None, :])
    bias = tl.load(b_ptr + cols).to(tl.float32)
    nw = tl.load(nw_ptr + k).to(tl.float32)
    db = tl.load(db_ptr + k).to(tl.float32)
    if HAS_EDA:
        scl = tl.load(sc_ptr + k).to(tl.float32)
    if PDL:
        gdc_launch_dependents()
        gdc_wait()
    acc = tl.zeros([32, 256], tl.float32)
    for ks in tl.static_range(KS):
        acc += tl.load(part_ptr + (ks * 32 + rows[:, None]) * 256 + k[None, :])
    u = (acc + db[None, :]).to(tl.bfloat16).to(tl.float32)
    if HAS_EDA:
        rp = tl.load(rsprev_ptr + rows[:, None] * 256 + k[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        u = (u + rp * scl[None, :]).to(tl.bfloat16).to(tl.float32)
    if t == 0:
        tl.store(u_ptr + rows[:, None] * 256 + k[None, :], u.to(tl.bfloat16), mask=rm[:, None])
    u = tl.where(rm[:, None], u, 0.0)
    inv = 1.0 / tl.sqrt(tl.sum(u * u, 1) / 256 + _EPS)
    z = (u * inv[:, None]).to(tl.bfloat16).to(tl.float32) * nw[None, :]
    y = tl.dot(z.to(tl.bfloat16), tl.trans(w))
    y = _gelu((y + bias[None, :]).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    tl.store(out_ptr + rows[:, None] * 256 + cols[None, :], y, mask=rm[:, None])


@triton.jit
def _router_out_kernel(h_ptr, wo_ptr, bias_ptr, route_ptr, rw_ptr, M, PDL: tl.constexpr):
    rows = tl.arange(0, 32)
    rm = rows < M
    k = tl.arange(0, 256)
    c = tl.arange(0, 32)
    cm = c < 17
    wo = tl.load(wo_ptr + c[:, None] * 256 + k[None, :], mask=cm[:, None], other=0.0)   # weight prologue
    if PDL:
        gdc_wait()
    h = tl.load(h_ptr + rows[:, None] * 256 + k[None, :], mask=rm[:, None], other=0.0)
    lg = tl.dot(h, tl.trans(wo)).to(tl.bfloat16).to(tl.float32)                # [32 rows, 32 classes]
    lg = tl.where(cm[None, :], lg, -float("inf"))
    p = tl.exp(lg - tl.max(lg, 1)[:, None])
    p = p / tl.sum(p, 1)[:, None]
    biased = tl.where(cm[None, :], p + tl.load(bias_ptr + c, mask=cm, other=0.0)[None, :], -float("inf"))
    best = tl.max(biased, 1)
    kk = tl.min(tl.where(biased == best[:, None], c[None, :], 64), 1)
    w = tl.sum(tl.where(c[None, :] == kk[:, None], p, 0.0), 1)
    tl.store(route_ptr + rows, kk, mask=rm)
    tl.store(rw_ptr + rows, w, mask=rm)
    if PDL:
        gdc_launch_dependents()


class Glue:
    """Norm and router launches of the single-request engine (M = 24 rows) with their row buffers."""

    def __init__(self, M: int, device="cuda"):
        self.M = M
        self.h1 = torch.zeros(32, 256, dtype=torch.bfloat16, device=device)
        self.h2 = torch.zeros(32, 256, dtype=torch.bfloat16, device=device)
        self.dpart = torch.zeros(4, 32, 256, dtype=torch.float32, device=device)
        self.inv_in = torch.zeros(32, dtype=torch.float32, device=device)       # input-norm rsqrt per row
        self.rs = [torch.zeros(M, 256, dtype=torch.bfloat16, device=device) for _ in range(2)]
        self.cg = None            # trained canvas offsets (drafter.Offsets); None = the recipe's canvas rows

    def embed_norm(self, tok, emb, b_in, s_in, w, res, out):
        g = self.cg
        _embed_norm_kernel[(self.M,)](tok, emb, b_in, s_in, w, res, out, self.inv_in, N=2048, num_warps=8,
                                      PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT,
                                      **(dict(ge_ptr=g.ge, CG=True) if g else {}))

    def resnorm_moe(self, part, ks, route, rw, res, sc, w, out, l: int = 0):
        """residual += MoE output of layer l (fp32 partials [ks, 32, H] of the split-K stage 2), then the RMSNorm into out"""
        hs, hb, rs_, rb = sc
        g = self.cg
        _resnorm_moe_kernel[(self.M,)](part, route, rw, res, hs, hb, rs_, rb, w, out, self.inv_in, N=2048, KS=ks,
                                       num_warps=16, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT,
                                       **(g.moe_args(l) if g else {}))

    def resnorm_fold_router(self, l: int, lw, fold, o_part, p_full, res, res_out, xq, xs, route, rw, m_in):
        """Post-attention norm on the fused o_proj's fp32 partials o_part [8, M, 2560] (they include the folded router
        down projection), the new residual -> res_out, the MXFP8 MoE input -> xq / xs, then the per-row router."""
        rs_prev, rs_new = self.rs[(l + 1) % 2], self.rs[l % 2]
        eda = lw.r_states_scale is not None
        hs, hb, rs_, rb = lw.pa_scale
        g = self.cg
        # router chain and MoE-input half in separate programs
        _fold_fc1_split_kernel[(2 * self.M,)](o_part, o_part.stride(-2), res, res_out, hs, hb, rs_, rb, lw.pa_norm,
                                              m_in, xq, xs, p_full, p_full.stride(0), self.inv_in, fold["c"],
                                              lw.r_down_b, rs_prev, lw.r_states_scale if eda else lw.r_down_b, rs_new,
                                              lw.r_norm, lw.r_fc1_w, lw.r_fc1_b, self.h1, N=2048, NR=self.M,
                                              HAS_EDA=eda, num_warps=16, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT,
                                              **(dict(go_ptr=g.go[l], gc_ptr=g.gc[l], CG=True) if g and g.go is not None else {}))
        _router_fc2_out_row_kernel[(self.M,)](self.h1, lw.r_fc2_w, lw.r_fc2_b, lw.r_out_w, lw.r_bias, route, rw,
                                              num_warps=8, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)

    def router(self, l: int, lw, m_in, route, rw):
        """the router alone on the MoE input rows m_in (no fold; modal_apps/fast_check.py): writes route (int32) and rw
        (fp32), carries the router state between layers"""
        rs_prev, rs_new = self.rs[(l + 1) % 2], self.rs[l % 2]
        eda = lw.r_states_scale is not None
        kw = dict(num_warps=4, PDL=_PDL_DEFAULT, launch_pdl=_PDL_DEFAULT)
        _router_down_sk_kernel[(16, 4)](m_in, lw.r_down_w, self.dpart, self.M, K=2048, BN=16, BK=256, KS=4, **kw)
        _router_fc1_sk_kernel[(8,)](self.dpart, lw.r_down_b, rs_prev, lw.r_states_scale if eda else lw.r_down_b, rs_new,
                                    lw.r_norm, lw.r_fc1_w, lw.r_fc1_b, self.h1, self.M, KS=4, HAS_EDA=eda, BO=32, **kw)
        _router_fc_kernel[(8,)](self.h1, lw.r_norm, lw.r_fc2_w, lw.r_fc2_b, self.h2, self.M, BO=32, **kw)
        _router_out_kernel[(1,)](self.h2, lw.r_out_w, lw.r_bias, route, rw, self.M, **kw)
