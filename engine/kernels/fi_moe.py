"""The decode MoE for many rows on FlashInfer's TensorRT-LLM kernels (trtllm_fp8_block_scale_routed_moe, MXFP8): same
math as bmoe_gluon.py (gate / up GEMM, silu(gate) * up -> MXFP8, down GEMM) in other tile shapes. Bitwise the engine's
own output wherever it was compared: one layer on random weights, rows and routes (the library's
default kernel variants at 1,536-8,208 rows, the tuned ones of fi_moe_b200.json at 1,344-3,072), and 8 passes of the model
at 48 and 64 requests (default variants). The library does not promise it. The output stays in expert order; the post-MoE norm reads row r at perm[r] (batched.py::_brnm_kernel, PERM)."""

from __future__ import annotations

import json
import os
import re
from contextlib import nullcontext

import torch


TUNED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fi_moe_b200.json")


def _weights(w: torch.Tensor, s: torch.Tensor, gated: bool):
    """expert weights [E, rows, K] fp8 + scales [E, rows, K / 32] uint8 in the kernels' row and scale order (the fixed row
    permutations of flashinfer.fused_moe's helpers, applied to all experts at once)"""
    from flashinfer.fused_moe.core import get_reorder_rows_for_gated_act_gemm_row_indices
    from flashinfer.quantization.fp4_quantization import block_scale_interleave
    from flashinfer.utils import get_shuffle_matrix_a_row_indices
    E, n, K = w.shape
    w, s = w.view(torch.uint8), s.view(torch.uint8).reshape(E, n, K // 32)
    if gated:       # rows gate | up -> up | gate -> interleaved
        sw = torch.cat([torch.arange(n // 2, n), torch.arange(0, n // 2)]).to(w.device)
        sw = sw[get_reorder_rows_for_gated_act_gemm_row_indices(w[0]).to(w.device)]
        w, s = w[:, sw], s[:, sw]
    w = w[:, get_shuffle_matrix_a_row_indices(w[0], 128).to(w.device)].view(torch.float8_e4m3fn).contiguous()
    s = s[:, get_shuffle_matrix_a_row_indices(s[0], 128).to(s.device)]
    return w, block_scale_interleave(s).reshape(s.shape).contiguous()


class FlashInferMoE:
    """Same call as GluonGroupedMoE (route is not read: ids); out: the output rows in expert order (bf16), perm: int32 row -> its place there"""

    def __init__(self, mmax: int, device="cuda", pdl: bool = True, cache=TUNED):
        self.mmax, self.pdl, self.cache = mmax, pdl, cache
        self.w: dict = {}
        self.ones = torch.ones(mmax, 1, dtype=torch.bfloat16, device=device)
        # expert ids of the next call, written by the router (brouter_gluon.py): the library has no id for rows without an
        # expert (route 16), they go to expert 0 and the norm drops their output
        self.ids = torch.zeros(mmax, 1, dtype=torch.int32, device=device)
        self.out = self.perm = None
        self.warm = False

    def weights(self, gu_q, gu_s, dn_q, dn_s):
        key = gu_q.data_ptr()
        if key not in self.w:
            E = 16
            self.w[key] = (*_weights(gu_q.reshape(E, -1, 2048), gu_s, True), *_weights(dn_q.reshape(E, -1, 2048), dn_s, False))
        return self.w[key]

    def __call__(self, xq, xs, route, gu_q, gu_s, dn_q, dn_s, M: int):
        from flashinfer.fused_moe import Fp8QuantizationType, WeightLayout, trtllm_fp8_block_scale_routed_moe
        if not self.warm:
            # once, before any graph capture: load the library's choice of kernel variant per row count (TUNED, made by
            # tuned on a B200 in 107 s; for another library version or GPU the library's defaults, -0 / +14 /
            # +13% time at 1536 / 2304 / 3072 rows) and allocate its largest workspace
            from flashinfer.autotuner import autotune
            self.warm = True
            with autotune(False, cache=self.cache) if self.cache and os.path.exists(self.cache) else nullcontext():
                ids = self.ids.clone()
                self.ids.copy_((torch.arange(self.mmax, device=xq.device) % 16)[:, None])
                self(xq, xs, route, gu_q, gu_s, dn_q, dn_s, self.mmax)
                self.ids.copy_(ids)
        w1, s1, w2, s2 = self.weights(gu_q, gu_s, dn_q, dn_s)
        r = trtllm_fp8_block_scale_routed_moe(
            topk_ids=(self.ids[:M], self.ones[:M]), routing_bias=None, hidden_states=xq[:M],
            hidden_states_scale=xs[:M], gemm1_weights=w1, gemm1_weights_scale=s1, gemm2_weights=w2, gemm2_weights_scale=s2,
            num_experts=16, top_k=1, n_group=None, topk_group=None, intermediate_size=2048, local_expert_offset=0,
            local_num_experts=16, routed_scaling_factor=None, routing_method_type=1, use_shuffled_weight=True,
            weight_layout=WeightLayout.MajorK, enable_pdl=self.pdl, tune_max_num_tokens=max(self.mmax, 3072),
            fp8_quantization_type=Fp8QuantizationType.MxFp8, do_finalize=False)
        self.raw = r
        self.out = next(t for t in r if t.dim() == 2 and t.shape[1] == 2048)
        self.perm = next(t for t in r if t.dtype == torch.int32).view(-1)
        return self.out


DA_TUNED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fi_moe_da_b200.json")


class FlashInferDaMoE(FlashInferMoE):
    """FlashInferMoE through FlashInfer's prepared-body ("DA") entry with the routing metadata built by vLLM's CuTeDSL
    kernel (vllm/model_executor/models/zaya/nvidia/cutedsl_moe_routing.py, the arrangement of vLLM's ZAYA recipe):
    no routing kernel of the library, and the kernel variant per row count tuned on this path (DA_TUNED). Falls back to
    FlashInferMoE where vLLM's pieces are missing or the rows are outside 16..4096. Every row count used inside a CUDA
    graph must have run once outside it first (tactic choice, body workspace)."""

    def __init__(self, mmax: int, device="cuda", pdl: bool = True, cache=TUNED, da_cache=DA_TUNED, tune: bool = False):
        super().__init__(mmax, device, pdl, cache)
        self.da_cache, self.tune = da_cache, tune
        self.override: dict = {}        # rows -> [tile_n, config]: forced kernel variant (measurements)
        self.state: dict = {}           # rows -> (tactic, routing metadata, body workspace, output placeholder)
        self.pool = None
        try:
            from vllm.models.zaya.nvidia.trtllm_moe import _get_custom_routing_pool
            self.pool = _get_custom_routing_pool(torch.device(device), 16, 2048, 2048)
        except Exception as e:  # noqa: BLE001
            print(f"[fi_moe] DA path unavailable ({type(e).__name__}: {str(e)[:200]}), stock routing", flush=True)

    def _kwargs(self, w1, s1, w2, s2):
        from flashinfer.tllm_enums import RoutingInputMode, WeightLayout
        return {"workspace_buffer": None, "routing_input_mode": int(RoutingInputMode.UnpackedPrecomputed),
                "routing_bias": None, "gemm1_weights": w1, "gemm1_weights_scale": s1, "gemm1_bias": None,
                "gemm1_alpha": None, "gemm1_beta": None, "gemm1_clamp_limit": None, "gemm2_weights": w2,
                "gemm2_weights_scale": s2, "gemm2_bias": None, "num_experts": 16, "n_group": None, "topk_group": None,
                "local_expert_offset": 0, "local_num_experts": 16, "routed_scaling_factor": None,
                "routing_method_type": 1, "use_shuffled_weight": True, "weight_layout": WeightLayout.MajorK,
                "do_finalize": False, "enable_pdl": self.pdl, "num_fused_shared_experts": 0, "norm_topk_prob": True,
                "routing_replay_out": None, "valid_hidden_size": None, "valid_intermediate_size": None}

    def _next_tuned(self, M: int):
        """a row count per request the tuning did not see (13 or 15 of 128 requests, 11 ...) else runs the library's
        default variant. ZAYA_FI_NEXT=0: that"""
        if self.tune or os.environ.get("ZAYA_FI_NEXT", "1") == "0" or not (self.da_cache and os.path.exists(self.da_cache)):
            return -1
        with open(self.da_cache) as f:
            t = {int(re.search(r"\(\((\d+), 0\)", k)[1]): v[1] for k, v in json.load(f).items() if k.startswith("('flashinfer")}
        n = [r for r in t if r >= M]
        return t[min(n)] if n else -1

    def __call__(self, xq, xs, route, gu_q, gu_s, dn_q, dn_s, M: int):
        if self.pool is None or not 16 <= M <= 4096:
            return super().__call__(xq, xs, route, gu_q, gu_s, dn_q, dn_s, M)
        from flashinfer.autotuner import AutoTuner, autotune
        from flashinfer.fused_moe import core
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
        from flashinfer.tllm_enums import RoutingInputMode
        from vllm.models.zaya.nvidia.cutedsl_moe_routing import (build_da_routing_metadata,
                                                                                 cutedsl_build_moe_routing_meta)
        pool = self.pool
        w1, s1, w2, s2 = self.weights(gu_q, gu_s, dn_q, dn_s)
        kw = self._kwargs(w1, s1, w2, s2)
        ids, wts = self.ids[:M], self.ones[:M]
        st = self.state.get(M)
        if st is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"fi_moe DA: {M} rows were not run before the CUDA graph capture")
            out_ph = core._alloc_trtllm_moe_output(M, 2048, False, xq.device)
            mi = MoeRunnerInputs(output=out_ph, routing_logits=None, topk_ids=ids, expert_weights=wts,
                                 hidden_states=xq[:M], hidden_states_scale=xs[:M], gemm1_lora_delta=None,
                                 per_token_scale=None)
            tc = pool.stock_runner._make_tuning_config(mi, tune_max_num_tokens=self.mmax,
                                                       routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                                                       use_cuda_graph=True, use_cold_l2_cache=True)
            if M in self.override:
                best = self.override[M]
            else:
                with autotune(self.tune, cache=self.da_cache):
                    _, best = AutoTuner.get().choose_one("flashinfer::trtllm_fp8_block_scale_moe", [pool.stock_runner],
                                                         tc, mi.to_list(), **kw)
            if best == -1:      # a row count between two tuned ones: the variant of the next larger one
                best = self._next_tuned(M)
            if best == -1:
                self.state[M] = False
                return super().__call__(xq, xs, route, gu_q, gu_s, dn_q, dn_s, M)
            tac = [int(best[0]), int(best[1])]
            meta = build_da_routing_metadata(pool.meta_bufs, M, tac[0], wts)
            ws = pool.runner.forward(mi.to_list(), tactic=tac, do_preparation=True, da_routing_metadata=meta, **kw)
            st = self.state[M] = (tac, meta, [core._torch_view_of_ffi_tensor(f) for f in ws], out_ph)
        if st is False:
            return super().__call__(xq, xs, route, gu_q, gu_s, dn_q, dn_s, M)
        tac, meta, ws, out_ph = st
        mi = MoeRunnerInputs(output=out_ph, routing_logits=None, topk_ids=ids, expert_weights=wts, hidden_states=xq[:M],
                             hidden_states_scale=xs[:M], gemm1_lora_delta=None, per_token_scale=None)
        cutedsl_build_moe_routing_meta(ids.reshape(-1), pool.meta_bufs.meta, M, tac[0], use_pdl=self.pdl)
        r = pool.runner.forward(mi.to_list(), tactic=tac, da_routing_metadata=meta, da_body_workspace=ws, **kw)
        out, _, perm = (core._torch_view_of_ffi_tensor(t) for t in r)
        self.raw, self.out, self.perm = r, out, perm.view(-1)
        return out

    def valid(self, xq, xs, M: int) -> list:
        """the kernel variants ([tile_n, config]) FlashInfer offers for M rows"""
        from flashinfer.fused_moe import core
        from flashinfer.fused_moe.shared.inputs import MoeRunnerInputs
        out_ph = core._alloc_trtllm_moe_output(M, 2048, False, xq.device)
        mi = MoeRunnerInputs(output=out_ph, routing_logits=None, topk_ids=self.ids[:M], expert_weights=self.ones[:M],
                             hidden_states=xq[:M], hidden_states_scale=xs[:M], gemm1_lora_delta=None, per_token_scale=None)
        return [list(map(int, t)) for t in self.pool.stock_runner.get_valid_tactics(mi.to_list(), None)]
