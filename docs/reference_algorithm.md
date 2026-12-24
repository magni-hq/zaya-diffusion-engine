# ZAYA1.5-8B-Diffusion: reference decoding algorithm (from Zyphra's vLLM fork)

Purpose: enough detail to re-implement single-forward decoding and get the same
output distribution as the vLLM `zaya` image on B200.

Provenance. Every claim cites `path:line`. Paths are relative to the extracted
fork shipped in the `vllm/vllm-openai:zaya` image (written `vllm/` below; `models/zaya/nvidia/`
is shortened to `zn/`). HF files: `hf/config.json` and `hf/README.md` (model card), plus `hf/model.json` (Hub API
metadata). Items marked **[UNVERIFIED]** depend on files we did not read.

---

## 0. Constants (hf/config.json)

| name | value |
|---|---|
| hidden H | 2048 |
| layers L | 40, all `"hybrid"` (CCA + top-1 MoE); no sliding window |
| q heads / kv heads / head_dim D | 8 / 2 / 128 (GQA group 4) |
| rotary | partial 0.5 → rotary_dim 64, NeoX, theta 5,000,000 (`rope_parameters.hybrid`) |
| cca_time0 / cca_time1 | 2 / 2 (asserted, `zn/cca.py:139`) |
| experts / top-k / moe_intermediate I | 16 / 1 / 2048, act `silu` |
| router_hidden_size R | 256 |
| vocab V | 262272, `tie_word_embeddings: true` |
| rms_norm_eps | 1e-5 |
| attention_bias | false (no q/k/v/o biases) |
| single_forward | `block_size 16, draft_head_type "dspark_markov", markov_rank 256, mask_token_id 4` |
| bos / eos / pad | 2 / 106 / 0 |

`draft_head_type` is not read anywhere in the fork (grep: no hits outside DeepSeek's own
`dspark_markov_rank`); the ZAYA head is `ZayaSingleForwardHead` (`zn/canvas.py:424-470`). The
`v1/worker/gpu/spec_decode/dspark/*` speculator is a separate Qwen3/DeepSeek method and is **not**
used by ZAYA (`dspark/speculator.py:1-27`); `adaptive_verification.py` is dspark-only
(`config/speculative.py`, `enable_adaptive_verification` doc).

---

## 1. Checkpoint tensors → roles

Loader: `zn/model.py:795-877`. Names other than the special cases are looked up verbatim in
`named_parameters()` (`model.py:848-852`), so checkpoint key = vLLM parameter name.

Per layer `model.layers.{i}.` (i = 0..39):

| checkpoint key | shape (dtype BF16 unless noted) | role / cite |
|---|---|---|
| `input_layernorm.weight` | [2048] | RMSNorm before CCA (`model.py:98`) |
| `self_attn.qkv_proj.q_proj.weight` | [1024, 2048] | merged into `proj` shard 0 (`model.py:819-833`, `cca.py:120-129`) |
| `self_attn.qkv_proj.k_proj.weight` | [256, 2048] | shard 1 |
| `self_attn.qkv_proj.v_proj_current.weight` | [128, 2048] | shard 2 |
| `self_attn.qkv_proj.v_proj_delayed.weight` | [128, 2048] | shard 3 |
| `self_attn.qkv_proj.conv_qk_depthwise.{weight,bias}` | [1280,1,2], [1280] | depthwise causal conv over q‖k channels (`cca.py:130-132`) |
| `self_attn.qkv_proj.conv_qk_grouped.{weight,bias}` | [1280,128,2], [1280] | grouped conv, 10 groups of 128 (`cca.py:133-138`) |
| `self_attn.qk_norm.temp` | [2] | per-kv-head key temperature (`attention.py:31-36`) |
| `self_attn.o_proj.weight` | [2048, 1024] | (`attention.py:89-96`) |
| `post_attention_residual_scale.{hidden_states_scale,hidden_states_bias,residual_scale,residual_bias}` | 4×[2048] | residual mixing (`norm.py:386-392`) |
| `post_attention_layernorm.weight` | [2048] | RMSNorm before MoE |
| `mlp.gate.down_proj.{weight,bias}` | [256,2048], [256] | router input projection (`router.py:286-291`; bias present: ReplicatedLinear default) |
| `mlp.gate.router_states_scale` | [256] | layers 1..39 only (`router.py:292-296`) |
| `mlp.gate.router_mlp.norm.weight` | [256] | (`router.py:256`) |
| `mlp.gate.router_mlp.fc1.{weight,bias}`, `fc2.{weight,bias}` | [256,256], [256] each | (`router.py:257-262`) |
| `mlp.gate.router_mlp.out_proj.weight` | [17, 256] | 16 experts + 1 "skip" class, no bias (`router.py:263-269, 297-299`) |
| `mlp.gate.balancing_biases` | [17] **F32** | added to probs before argmax (`router.py:300-302`) |
| `mlp.experts.gate_up_proj` (no `.weight` suffix) | [16, 4096, 2048] | split `chunk(2, dim=1)` → gate (rows 0..2047) = w1, up = w3, each [E, I=2048(out), H=2048(in)] (`model.py:834-844`) |
| `mlp.experts.down_proj` | [16, 2048, 2048] | w2, loaded as [E, H(out), I(in)] (`model.py:845-847`, `trtllm_moe.py:304-312`). Square, so orientation is by loader convention only. |
| `post_mlp_residual_scale.{4 params}` | 4×[2048] | applied at the start of the next layer / final norm (`model.py:241-247`) |

Global: `model.embed_tokens.weight` [262272, 2048] (also lm_head, tied: `model.py:299-300`,
`lm_head.weight` skipped at `model.py:848`); `model.input_hidden_states_scale` [2048],
`model.input_hidden_states_bias` [2048] (`model.py:198-199`); `model.norm.weight` [2048].

Draft heads (`diffusion_*` keys, mapped at `model.py:789-793, 821-826`; ignored without
single/double_forward). Card + Hub file list put them in `draft-heads.safetensors` (`hf/model.json`
siblings). Contents of that file not inspected byte-wise.

| key | shape | role |
|---|---|---|
| `diffusion_output_layer.weight` | [262272, 2048] | draft vocab projection, **not tied** to lm_head (`canvas.py:431-433`) |
| `diffusion_markov_head.w1` | [262272, 256] | Markov embedding of previous token (`canvas.py:434-436`) |
| `diffusion_markov_head.w2` | [256, 262272] | Markov bias projection (`canvas.py:437-439`) |

Parameter counts (computed from the shapes above; total equals the Hub safetensors metadata
`BF16 9,511,905,104 + F32 680` exactly, F32 = 40×17 balancing biases):

| component | params |
|---|---|
| CCA+attn per layer (qkv 3,145,728 + convs 332,800 + temp 2 + o 2,097,152) | 5,575,682 |
| router per layer (down 524,544 + MLP 136,192) | 660,736 (+256 EDA scale, layers 1..39) |
| experts per layer (16 × 12,582,912) | 201,326,592 |
| norms + residual scales per layer | 20,480 |
| per layer total | 207,583,490 |
| 40 layers | 8,303,349,584 |
| embedding (= lm_head) | 537,133,056 |
| global scale/bias/final norm | 6,144 |
| **target model** | **8,840,488,784** (card "8.8B") |
| active/token (1 of 16 experts) | 1,290,741,584 incl. embedding; 753,608,528 excl. (card 1.3B / 0.75B) |
| draft heads | 671,416,320 (card 0.67B) |

---

## 2. Forward math (one token row; all rows of a pass are independent except in attention)

Notation: `bf(x)` = round to BF16. Residual stream is FP32 (`model.py:239`, `norm.py:128-130`).

### 2.1 Embedding (`model.py:234-240`)
```
e   = embed[tok]                                   # [2048] bf16
h0  = (e + input_hidden_states_bias) * input_hidden_states_scale   # bf16 arithmetic
res = fp32(h0)
```
No sqrt(H) scaling.

### 2.2 Scaled residual + RMSNorm (`norm.py:128-135`, `ZayaResidualScaling` `norm.py:394-421`)
Used before every sublayer except layer 0's input norm:
```
res' = (x + b_x) * s_x + (res + b_r) * s_r        # fp32; x = previous sublayer output (bf16)
xn   = fp32(bf(res'))
out  = bf( bf(xn * rsqrt(mean(xn^2) + 1e-5)) * w )
```
Layer 0 input: `out = RMSNorm(bf(res))` with no scaling (`model.py:157-160`).
Layer l input uses layer (l-1)'s `post_mlp_residual_scale` with x = MoE output (`model.py:241-245`).
Final: `post_mlp_residual_scale_39` then `model.norm` (`model.py:246-247`).

### 2.3 Layer l (`ZayaDecoderLayer.forward`, `model.py:135-187`)
```
a_in            = ResNorm(moe_out_{l-1}, res; post_mlp_scale_{l-1}, input_layernorm_l)
attn_out        = o_proj(Attention(CCA(proj(a_in))))          # [1024] -> [2048]
m_in, res       = ResNorm(attn_out, res; post_attention_residual_scale_l, post_attention_layernorm_l)
moe_out, rs_l   = MoE_l(m_in, rs_{l-1})                        # rs = router state, see 2.6
```

### 2.4 CCA: projections, convs, QK-norm, RoPE, delayed V (reference: Triton `_cca_qkv_kernel`, `cca_ops.py:200-504`)
`p = proj(a_in)` = `[q 1024 | k 256 | v_cur 128 | v_del 128]` (bf16, 1536 cols) (`cca.py:116-129`).
Let `x(t) = p(t)[0:1280]` (raw q‖k, 10 "heads" of 128: q heads 0..7, k heads 8,9).

1. Depthwise conv, kernel 2, per channel c (`cca_ops.py:443-447`):
   `d(t) = bf( Wd[c,0]*x(t-1) + Wd[c,1]*x(t) + bd[c] )`, computed for `d(t)` and `d(t-1)`
   (`d(t-1)` uses `x(t-2), x(t-1)`). `Wd = conv_qk_depthwise.weight.view(1280,2)`, tap 0 = earlier (`cca.py:162`).
   Missing history (`t-1 < 0` with no state) reads `x = 0` (`cca_ops.py:119-131`), so at sequence start `d(-1) = bf(bd)`, **not 0**.
2. Grouped conv, kernel 2, per head h in 0..9 (`cca_ops.py:449-456`, layout `cca.py:158-161`):
   `y_h(t) = d_h(t-1) @ Wg[h,0] + d_h(t) @ Wg[h,1] + bg_h` (fp32 accumulate),
   `Wg[h,tap,in,out] = conv_qk_grouped.weight[h*128+out, in, tap]`.
3. Residual from raw projections, fp32 (`cca_ops.py:134-160, 457`):
   q head h: `y += 0.5*(q_h(t) + k_{h//4}(t))`; k head j: `y += 0.5*(mean_{g<4} q_{4j+g}(t) + k_j(t))`.
4. L2 QK-norm (`cca_ops.py:459-464`, `scale = sqrt(128)` passed at `cca_ops.py:821`):
   `y *= sqrt(128) / max(||y||_2, 1e-12)`; k heads additionally `*= temp[j]` (raw checkpoint value, multiplicative).
5. Partial NeoX RoPE on dims 0..63 (`cca_ops.py:466-477`), position = token position:
   for c<32: `y'[c] = y[c]cos - y[c+32]sin`, `y'[c+32] = y[c+32]cos + y[c]sin`, angle `pos * theta^(-2c/64)`, theta 5e6; dims 64..127 unrotated. Then `bf(y')`.
6. Delayed value (`cca_ops.py:341-367`): `v(t) = [v_cur(t) | v_del(t-1)]`, 256 cols = kv head 0 ← `v_cur(t)` (128), kv head 1 ← `v_del(t-1)` (128). `v_del(-1) = delayed_init = 0` (no bias; `cca.py:163-170`). V is not convolved, normed or rotated.
7. Attention: GQA, q head h → kv head h//4, `softmax_scale = 128^-0.5` (`attention.py:98-109`). Effective logit = `sqrt(128)*temp_j*cos(q,k)` (after RoPE).

Output per token: q [8,128], k [2,128], v [2,128] bf16. Same semantics in the default B200 CuTeDSL kernel
(`cutedsl_cca.py:1-25`, eps `1e-12` at e.g. `:2258`, K residual `:1609`).

### 2.5 Router (`router.py:276-328` reference; fused `_router_tail_kernel` `router.py:95-249`)
```
u      = down_proj(m_in) + b_down                  # [256]
if l>0: u = u + rs_{l-1} * router_states_scale_l   # "EDA", router.py:203-205, 318-319
rs_l   = bf(u)                                     # passed to layer l+1 (router.py:206, 328)
z      = RMSNorm_256(u) ; z = gelu(fc1 z + b1) ; z = gelu(fc2 z + b2)   # exact erf GELU (router.py:53-55, 208-214)
P      = softmax(out_proj z)                       # 17 classes
k      = argmax(P + balancing_biases)              # router.py:219-222
w      = P[k]  (unbiased prob, no renorm)          # router.py:223, moe.py:348
if k == 16: skip experts (w=0)                     # router.py:224-227
```
Router state `rs` is carried **only across layers within one forward pass** (per row); nothing persists across steps.
Router GEMMs stay BF16. On Blackwell the down_proj is folded into the QKV/o_proj GEMMs (`router_fold.py:198-220`, math identical, rounding differs; ~22 route flips / 10^4 vs FP64, either way).

### 2.6 Expert MLP (top-1 SwiGLU)
`moe_out = w * W2_k( silu(W1_k m_in) ⊙ (W3_k m_in) )`, W1/W3 [2048→2048], W2 [2048→2048]
(`trtllm_moe.py:224-225, 285, 366-372`: `ActivationType.Swiglu`, W31=[up,gate]). With fused finalize, the next norm
computes `bf(w * expert_out)` with `w` in BF16 (`norm.py:112-125`, `trtllm_moe.py:154-155`).

### 2.7 Head
`logits = bf(final_norm_out) @ embed^T` (BF16 lm_head, no scale/softcap; `model.py:782-787`). Optional
`zaya_fp8_lm_head` changes the target distribution (default off, `model.py:302-309`).

---

## 3. Persistent state per request

### 3.1 KV cache (paged, BF16 by default)
Per layer per token: K [2,128] (post-norm, post-RoPE) and V [2,128] (`[v_cur(t) | v_del(t-1)]`).
40 × 2 × 2 × 128 × 2 B = **40,960 B = 40 KiB/token** (card). Written for scheduled rows only; canvas rows use slot -1 → never
stored (`cca_ops.py:336-339, 185`).

### 3.2 CCA conv state (Mamba-style slot, BF16) (`cca.py:73-93`, `cca_ops.py:15-23`)
Per layer: `conv_state [2+S, 1280]`, `delayed_state [1+S, 128]`, S = num_speculative_tokens = 7 → [9,1280], [8,128].
= 25,088 B/layer, **1,003,520 B/request**. Rings indexed by absolute position:
raw `x(p)` at row `p % 9`; `v_del(p)` at row `p % 8`.
A step starting at position P reads `x(P-2), x(P-1)` and `v_del(P-1)`.
Decode (verify) rows write every row's `x` and `v_del` (`cca_ops.py:326-329, 395-405, 438-442`; or `cca_update_state`,
`cca_ops.py:583-607`); prefill writes its last two `x` and last `v_del`. Canvas rows never write.
**No rollback needed**: after accepting a prefix, the next step's start P' ≤ P+8 finds `x(P'-1), x(P'-2), v_del(P'-1)`
from accepted rows; rejected rows are overwritten later (`cca_ops.py:19-23`, `model.py:261-263`).

### 3.3 KV rollback
None explicit. Rejected drafts' KV slots are rewritten when those positions are scheduled again (standard vLLM; the
scheduler-side code is not in the extract).

---

## 4. Quantization in the default B200 path (BF16 checkpoint, TP=1)

Decision chain: `model_executor/models/config.py:2003-2031` sets `quantization="online"`, config
`{"moe": {"weight": "fp8_per_block_static"}}` (only MoE). `:2052-2068`: SM100 + TP1 + no EP + not
`VLLM_BATCH_INVARIANT` → `moe_backend="flashinfer_trtllm"`. `:2108-2110`: dense linears on FlashInfer CuTeDSL **BF16** GEMM.

| tensor | format | cite |
|---|---|---|
| embed / lm_head | BF16 | `model.py:294-301`, `:782-787` |
| qkv proj, o_proj, router down_proj/fc1/fc2/out_proj | BF16 (router fold requires `UnquantizedLinearMethod`, on by default on SM100) | `router_fold.py:255-268`, `model.py:200-215` |
| CCA convs, temps, norms, residual scales | BF16; balancing_biases F32 | |
| routed experts, 1..4096 rows | **MXFP8**: weights E4M3 + E8M0 scale per 32 along K (w31 scale [16,4096,64], w2 scale [16,2048,64]), quantized at load from BF16 checkpoint; activations MXFP8 per 32 cols (E8M0) produced by the post-attention norm kernel; GEMM2 input quantization internal to TRT-LLM kernel | `trtllm_moe.py:131-132, 204-220, 284-321, 344-373`; `norm.py:167-178` |
| routed experts, >4096 rows | FusedMoE fallback (DeepGEMM): E4M3 weights, 128×128 block scales (online from BF16); activations per-token-group-128 FP8 (UE8M0 on SM100) | `moe.py:343-358`, `norm.py:152-166`, `trtllm_moe.py:655-658` |
| draft vocab head `diffusion_output_layer` | FP8 E4M3, one FP32 scale per vocab row (amax/448), dynamic per-token FP8 activations | `canvas.py:366-421`, `sf/config.py:123-132, 173-174` |
| Markov w2^T [V,256] | same per-row FP8 | `canvas.py:449` |
| Markov w1 [V,256] | per-row FP8 (= per-token dynamic quant of the gathered row) | `fp8_markov.py:745-758` |
| KV cache | BF16 (`kv_cache_dtype auto`) | card "40 KiB BF16" |

E8M0 rounding for the 128-group path is `2^ceil(log2(amax/448))` (`norm.py:154-158`); the MXFP8 32-group helper
`_quantize_fp8_groups` is not in the extract **[UNVERIFIED: assumed same ceil-pow2 rule]**.
Consequence: expert numerics depend on batch rows (MXFP8 ≤4096 vs block-128 above; `moe.py:36-40`). vLLM's own
target distribution is therefore not bit-batch-invariant. The FP8 draft heads cannot change the output distribution, only
acceptance (`model.py:322-323`).

---

## 5. Single-forward decode step

### 5.1 Row layout of one pass (decode-only step, per request)
Scheduled (verify) rows: 8 = `[t_P, d_1..d_7]` at positions `P..P+7`, where `t_P` = last committed token (sampled last pass,
not yet in KV) and `P` = **anchor** = position of the request's first scheduled row (`model.py:539-541`, `canvas.py:212-217`).
Canvas rows: 16 tokens `mask_token_id=4` at positions `P+1..P+16` (RoPE ids = those positions)
(`model.py:565-572`, `canvas.py:237-243`). Logical order in the batch: all scheduled rows, then all canvases
(`model.py:564-572`); the joint kernel packs `[canvas(16), scheduled(8)]` per request (`model.py:663-690`).
24 rows per request go through every layer (MoE/router/norms are per-row).

### 5.2 Attention mask
* Verify rows: ordinary causal attention over the cache `0..P+j` (their K/V written this pass first) (`single_forward_attention.py:1811-1812`, `attention_ops.py:221-239`). They never see canvas keys.
* Canvas row i: keys = cache positions `0..P` (context_len = P+1, includes `t_P` written this pass) **plus all 16 canvas rows bidirectionally**; merged by LSE (`canvas.py:108-117`, `single_forward_attention.py:258-266, 345-375`, `:1346-1348`).
* Canvas CCA history continues from the anchor: canvas row 0 uses `x(P)`, `x(P-1)`; row 1 uses canvas row 0 and `x(P)`; `v_del` of row 0 is the anchor's (`cca_ops.py:306-312, 345-365`). Canvas never mutates CCA state or KV.
So verify-row logits are mathematically the AR logits.

### 5.3 Outputs
* Target logits: lm_head on the 8 verify rows → `p_j` = target distribution for position `P+1+j`, j=0..7.
* Canvas hidden: final-normed hidden of the 16 canvas rows saved in `canvas_hidden [max_reqs,16,2048]` (`model.py:391-394, 775-779`). Canvas row r predicts the token **at its own position** `P+1+r`.

### 5.4 Verification (acceptance) — CONFIRMED against the fork's sampler

Confirmed from `v1/worker/gpu/spec_decode/rejection_sampler.py:185-186` (`"block"` → `use_block_verification`) and
`rejection_sampler_utils.py`: `_compute_cumulative_log_p_kernel` (338-420: `log w_i = min(log w_{i-1} + log P - log Q, 0)`),
`_compute_local_residual_mass_kernel` (423-525: `S = Σ max(w_{i-1}·P_i − Q_i, 0)`), `_rejection_kernel` (527-797:
`h = S/(S + 1 − w)`, last step `h = w`, `τ = last i with u_i ≤ h_i`, `u_i = rand(spec_step_seed(seed, i), pos)`),
`_resample_kernel` (836-1071: residual logits `log(w_τ·P_τ) + log1p(−Q/(w_τ P_τ))`, Gumbel-argmax; bonus row uses
target logits). Draft logits are cached pre-temperature and divided by the request temperature inside the sampler
(`_compute_global_logprobs_and_logsumexp`, 129-207); target logits are the processed logits (temperature/top-p applied).
The algorithm below is exactly what that code computes.
Defaults forced by `sf/config.py:167-180`: `num_speculative_tokens=7`, `draft_sample_method="probabilistic"`
(draft logits cached), `rejection_sample_method="block"` (block verification, Sun et al.; `config/speculative.py:608-614`).
"greedy requests (temperature 0) still verify greedily" (`sf/config.py:175-176`).

Distributions: `p_j` = target at row j after the request's temperature/top-k/top-p; `q_j = softmax(c_j / T)` with
`c_j` the cached, calibrated draft logits (cache holds logits before temperature, `fp8_markov.py:31-33`;
`calibrate_draft_logits` invariant `single_forward_speculator.py:57-68`). Draft sampling applies temperature only, no
top-p (`fp8_markov.py:118-130`).

Block verification as published (Algorithm "block verification", arXiv 2403.10444):
```
γ = 7; drafts X_1..X_7 (X_{j+1} = d_{j+1}); P_j = target dist at verify row j (j=0..7);
Q_j = draft dist X_{j+1} was sampled from (j=0..6); η_1..η_γ ~ U(0,1) iid
w_0 := 1, τ := 0
for i = 1..γ:
    w_i = min(1, w_{i-1} * P_{i-1}(X_i) / Q_{i-1}(X_i))
    if i < γ: S_i = Σ_x max(w_i * P_i(x) - Q_i(x), 0);  h_i = S_i / (S_i + 1 - w_i)
    else:     h_γ = w_γ
    if η_i <= h_i: τ = i            # NOT stop-at-first-failure: τ = the last i that passes
commit X_1..X_τ, then
    Y ~ P_γ                               if τ = γ   (bonus from row 7)
    Y ~ normalize(max(w_τ * P_τ - Q_τ, 0))   otherwise (residual at row τ; τ=0 → standard residual)
```
Commits `τ+1 ∈ [1,8]` tokens per pass. Token-wise standard rejection (`min(1,p/q)`, stop at first reject, residual
`norm(max(p-q,0))`) is also lossless but accepts less; any correct lossless rule yields the AR distribution.
Greedy (T=0): accept while `X_i == argmax p_{i-1}`, then emit `argmax p_τ`.

### 5.5 Drafting for the next pass (`single_forward_speculator.py:299-476, 526-576`)
Inputs per request: `num_sampled = τ+1`, `last_sampled = Y` (`:662-680`).
```
a        = max(num_sampled - 1, 0)                     # accepted drafts
bonus_pos= P + a + 1                                   # position of Y   (:442-444)
rows_i   = min(a + 1 + i, 15),  i = 0..6               # canvas rows of next drafts (:456-458)
B_i      = DraftHead(canvas_hidden[rows_i])            # [7, V] bf16 (FP8 GEMM)  (:459-461, canvas.py:459-462)
prev     = Y
for i in 0..6 (sequential):
    l   = bf(B_i + bf(Markov(prev)))                   # Markov(prev) = W1[prev] @ W2 (FP8), canvas.py:464-470
    l   = bf(fp32(l) * (1/τ_draft))                    # τ_draft = 0.6 default (sf/config.py:79), :560-562
    cache l as draft logits for step i                 # what verification uses as q_i
    d_{i+1} = argmax(l/T + Gumbel) if T>0 else argmax(l)   # noise key (seed, step, pos=bonus_pos+i, token) fp8_markov.py:118-130
    prev = d_{i+1}
```
Draft `d_{i+1}` sits at position `bonus_pos+1+i` = position of canvas row `rows_i` (unclamped), consistent with 5.3. Rows 0..a of the canvas are
unused; row 15 is never used (max a=7 → row 14). The Markov head is the only dependence of draft i on `Y` and earlier drafts.
`draft_temperature_scale_table` gives τ per (previous accepted count a, step i) (`sf/config.py:28-73`; index `:464`).
On B200 the chain runs as the fused FP8 Markov kernel, "draw for draw" equal to the loop (`canvas.py:472-545`, `fp8_markov.py:3-38`).

### 5.6 First pass after prefill
The final prefill chunk also carries a 16-row canvas anchored at the chunk's **last** row (position L-1), canvas positions
`L..L+15` (`model.py:539-541`, `cca_ops.py:66-97`). The prefill samples `Y` at position L; `num_sampled=1 → a=0`, so drafts come
from canvas rows 1..7 (positions L+1..L+7) with `prev=Y`. The next pass verifies `[Y, d_1..d_7]` at `L..L+7`.

Fallback (steps run without a canvas: PIECEWISE graph mode, mixed steps above the FULL-mixed-graph limit, double_forward):
drafts come from a separate forward `double_forward_draft` over `[Y, 16 masks]` at positions `bonus_pos+0..16`, Y row causal,
masks bidirectional, attending to cache `0..bonus_pos-1`, reading CCA state without changing it; canvas row i predicts
`bonus_pos+1+i` (`model.py:474-477, 556-559, 692-747`; `single_forward_speculator.py:445-453, 627`). Only acceptance differs.

### 5.7 Per-pass summary (B requests)
rows = 24B through 40 layers; lm_head on 8B rows; draft head on 7B rows (14B when prefetched, ≤2 requests,
`single_forward_speculator.py:75, 202-206`); 7 sequential Markov steps; one verification. Card: 2.2 drafts accepted/pass
→ 3.2 tokens/pass on the prompt packet; max 8.

---

## 6. Greedy (T = 0)
Verify rows are mathematically the AR forward (5.2) and greedy verification emits target argmaxes, so output = AR greedy
**up to floating-point**: batch shape changes kernel choice and rounding (MXFP8 per-32 vs block-128 experts `moe.py:36-40`;
router fold rounding `router_fold.py:217-219`; CCA tiles `cca_ops.py:756-779`; router kernel choice `router.py:373-378`).
Not bit-exact against a 1-row AR step; ties/near-ties can flip.

---

## 7. Metrics for benchmarking **[UNVERIFIED: stats/logging code not in extract]**
Upstream vLLM v1 exposes Prometheus counters (check the live `/metrics`):
`vllm:spec_decode_num_drafts_total`, `vllm:spec_decode_num_draft_tokens_total`,
`vllm:spec_decode_num_accepted_tokens_total`, `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0..6"}`.
Per verify step per request: drafts += 1, draft_tokens += 7, accepted += τ, per_pos[i] += 1 for i < τ.
Mean acceptance length (tokens/pass) = 1 + accepted/drafts (card: 3.2). Scrape deltas around a run; compute
per-position conditional rates as per_pos[i]/per_pos[i-1]. Decode tok/s should be measured from token counts, not these.

---

## 8. Knobs affecting the B200 path (defaults)

speculative-config: `method single_forward`; `num_speculative_tokens` 7 (≤15) (`sf/config.py:151`, `model.py:335-338`);
`draft_lm_head_quantization` "fp8" on CUDA; `rejection_sample_method` standard→"block"; `draft_sample_method`→"probabilistic";
`speculator_options.draft_temperature_scale` 0.6 (or `_table`), range [0.05,20] (`sf/config.py:13-15, 79-105`).

additional_config: `zaya_router_fold` (on, SM100) `model.py:200-215`; `zaya_fp8_lm_head` false (lossy) `model.py:302-309`;
`zaya_fa4_plan_once` true, `zaya_fa4_split_policy` true `model.py:359-367`; `zaya_sf_trtllm_bf16` true,
`zaya_sf_trtllm_bf16_max_reqs` 32 `single_forward_attention.py:975-996`; `zaya_trtllm_mxfp8_min_tokens` 1,
`_max_tokens` 4096, `_fuse_finalize` true `trtllm_moe.py:204-220, 273-280`; `zaya_lowrow_moe_rows` 24 (inactive when TRTLLM
covers from 1 row, `moe.py:385-394`).

env (default): `ZAYA_CUTEDSL_CCA`=on `cca.py:43-49`; `ZAYA_CUTEDSL_ROUTER`=on `router.py:44-50`;
`ZAYA_CUTEDSL_MARKOV`=on, `ZAYA_PERSISTENT_MARKOV`=on `fp8_markov.py:84-101`; `ZAYA_SF_FULL_MIXED`=1 (FULL graphs for mixed
steps ≤8192 rows) `mixed_graphs.py:39-44`; `ZAYA_SF_TRTLLM_ATTN`=1, `ZAYA_SF_FA4_DECODE_MIN_REQS`=32,
`ZAYA_SF_CANVAS_OVERLAP`=1, `ZAYA_SF_CANVAS_OVERLAP_MAX_REQS`=8 `single_forward_attention.py:686-735`;
`ZAYA_SF_TRTLLM_BF16(_MAX_REQS)`; `ZAYA_TRTLLM_MXFP8_{MIN,MAX}_TOKENS`, `ZAYA_TRTLLM_MXFP8_FUSE_FINALIZE`=1;
`VLLM_BATCH_INVARIANT` disables TRTLLM/lowrow (→ `deep_gemm_mega_moe`) `config.py:2060-2068`.

Serving defaults set by `ZayaForCausalLMConfig` (`model_executor/models/config.py:2033-2110`): attention backend FLASH_ATTN
(FA4 on SM100); `max_prefill_cudagraph_capture_tokens = max_num_batched_tokens`,
`max_decode_cudagraph_capture_requests = max_num_seqs` (graphs for every step size); `fast_moe_cold_start=False`.
Compile range extends by `max_num_seqs*16` canvas rows (`config/vllm.py:3010-3016`).
CuTeDSL short-joint attention: B ≤ 4, page size 64 only (`cutedsl_short_joint_attn.py:5-10, 2031`).

---

## 9. Performance techniques already in the baseline (to beat)
1. One fused CCA kernel (convs, residual, L2-norm, RoPE, delayed-V, state ring write, paged-KV store, packed-Q write), CuTeDSL, weights staged before PDL wait — `cutedsl_cca.py:1-25`, `cca.py:252-356`.
2. Router fold: down_proj as extra columns of QKV/o_proj GEMMs (FP64-formed hi/lo BF16 rows), ≤3072 rows — `router_fold.py:35-39, 198-220`.
3. Fused router tail (norm, 2×MLP, softmax, bias, argmax, MoE input staging, L2 prefetch) — `router.py:95-249`, `cutedsl_router.py`.
4. Fused scaled-residual RMSNorm + MXFP8 quantize + MoE finalize (un-permute × weight) — `norm.py:52-178`, `cutedsl_norm.py`, `trtllm_moe.py:33-35, 135-142`.
5. FlashInfer TRT-LLM-Gen MXFP8 top-1 MoE with CuTeDSL routing metadata, `do_finalize=False` — `trtllm_moe.py:48-128, 424-648`.
6. Joint verify+canvas attention in one pass + LSE merge (FA4 / trtllm-gen BF16 / CuTeDSL short-joint for B≤4), FA4 plan once per forward, split policy, canvas self-attn on an aux stream — `single_forward_attention.py:686-735, 1339-1606`, `cutedsl_short_joint_attn.py:1-25`.
7. Single-launch canvas staging — `canvas.py:167-357`.
8. FP8 draft head (FlashInfer PrimsTS fp8_linear for M≥129) and fused/persistent FP8 Markov chain (k+1 launches) — `canvas.py:27-84, 366-421, 472-545`, `fp8_markov.py:3-38`.
9. Draft-head prefetch on an aux stream overlapping rejection sampling (B≤2) — `single_forward_speculator.py:71-75, 202-244`, `model_state.py:15-35`.
10. FULL CUDA graphs: decode, proposal per batch size, mixed prefill+decode ≤8192 rows — `single_forward_speculator.py:246-297`, `mixed_graphs.py:1-44`.
11. PDL chaining throughout — `common.py:7-10`, `cca_ops.py:32-35`.
12. CuTeDSL BF16 dense GEMMs — `model_executor/models/config.py:2108-2110`.

Published baseline (card): B200, FP8 experts, 1 request ≈ 1,215 decode tok/s; 128 concurrent ≈ 25,468 tok/s; temp 1, top-p 1,
≤4096 output tokens, prefix caching off.

---

## 10. Open points
1. CCA at position 0: vLLM uses `d(-1)=bf(bd)` (zero-padded *input*); whether training zero-pads the depthwise *output* instead is not checked (affects only the first token's q/k). We match vLLM.
2. `down_proj` [16,2048,2048] orientation: loader convention [E,out,in]; square, so a transposed checkpoint would load silently.
