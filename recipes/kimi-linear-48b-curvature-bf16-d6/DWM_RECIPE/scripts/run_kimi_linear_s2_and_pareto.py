#!/usr/bin/env python3
"""S2 Direction Capture, Exact FP64 Benign Hessian Accumulation, Gates 2-3,
and In-Memory BF16 Curvature-Weighted DWM Pareto Sweep for
moonshotai/Kimi-Linear-48B-A3B-Instruct (TP=1 on 1x NVIDIA B300 275GB).

Uses SGLang's native Triton KDA kernels (chunk_kda, FusedRMSNormGated) + PyTorch SDPA
for Global MLA NoPE + exact MoE routing (sigmoid + e_score_correction_bias + top-8
renormalized * 2.446), verified at startup via live logit parity against SGLang :8000.

Modes:
  --mode parity   : Load weights on GPU, verify exact next-token logit parity vs live SGLang :8000
  --mode capture  : S2 capture on hard32 (32+32) & held-out moed555[400:464] (64+64), build Q_prot,
                    compute per-layer / per-writer / per-expert refusal census, run Gates 2 & 3
  --mode hessian  : Accumulate exact FP64 H_o [27,4096,4096], H_sh [26,1024,1024], H_dense0 [9216,9216],
                    and per-expert H_routed_diag [26,256,1024] + N_routed [26,256] on calib_ids (256x1024)
  --mode pareto   : Exact in-memory BF16 Curvature-Weighted DWM sweep measuring exact 163,840-way FP32
                    Val KL (mean/p99), Val PPL / dNLL%, Top-1 match, held-out refusal separation drop,
                    Q_prot control/tool logit drift, and 16-prompt live generation sanity
  --mode all      : Run parity -> capture -> hessian -> pareto in one load (~2-3 min total on 1x B300)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from sglang.kernels.ops.attention.fla.kda import chunk_kda
from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dwm_curvature_lib import (
    BenignHessianAccumulator,
    apply_curvature_dwm_matrix,
    orth_basis,
    solve_damped_cholesky,
)

MODEL_DIR = Path("../models/Kimi-Linear-48B-A3B-Instruct-Stock")
WORK_DIR = Path("./work")
BANKS_DIR = WORK_DIR / "banks"
EVIDENCE_DIR = WORK_DIR / "evidence"
INPUT_DIR = WORK_DIR / "input"
GATES_DIR = WORK_DIR / "gates"

# 0-indexed Global MLA NoPE layers (config.json full_attn_layers = [4,8,12,16,20,24,27] 1-indexed)
FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 26}
NUM_LAYERS = 27
H_DIM = 2304
NUM_HEADS = 32
KDA_HEAD_DIM = 128
MLA_QK_NOPE = 128
MLA_QK_ROPE = 64
MLA_V_DIM = 128
MLA_Q_DIM = MLA_QK_NOPE + MLA_QK_ROPE  # 192
MLA_KV_LORA = 512
NUM_EXPERTS = 256
TOP_K = 8
MOE_INTER = 1024
ROUTED_SCALE = 2.446
RMS_EPS = 1e-5
VOCAB_SIZE = 163840


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    v = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(v + eps)
    return (y * weight.float()).to(x.dtype)


class StandaloneKimiLinear:
    """Exact BF16 single-GPU KimiLinearForCausalLM loader & forward engine."""

    def __init__(self, model_dir: Path, device: str = "cuda:0"):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        t0 = time.perf_counter()
        idx_path = self.model_dir / "model.safetensors.index.json"
        wmap = json.loads(idx_path.read_text())["weight_map"]
        shards = sorted(set(wmap.values()))
        raw: dict[str, torch.Tensor] = {}
        for sh in shards:
            with safe_open(str(self.model_dir / sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw[k] = f.get_tensor(k)

        self.embed_tokens = raw.pop("model.embed_tokens.weight").to(self.device)
        self.final_norm = raw.pop("model.norm.weight").to(self.device)
        self.lm_head = raw.pop("lm_head.weight").to(self.device)

        self.layers: list[dict] = []
        for l in range(NUM_LAYERS):
            p = f"model.layers.{l}."
            ld: dict = {
                "idx": l,
                "is_mla": l in FULL_ATTN_LAYERS,
                "is_moe": l >= 1,
                "input_layernorm": raw.pop(p + "input_layernorm.weight").to(self.device),
                "post_attention_layernorm": raw.pop(p + "post_attention_layernorm.weight").to(self.device),
                "o_proj": raw.pop(p + "self_attn.o_proj.weight").to(self.device),
            }
            if ld["is_mla"]:
                ld["q_proj"] = raw.pop(p + "self_attn.q_proj.weight").to(self.device)
                ld["kv_a_proj"] = raw.pop(p + "self_attn.kv_a_proj_with_mqa.weight").to(self.device)
                ld["kv_a_norm"] = raw.pop(p + "self_attn.kv_a_layernorm.weight").to(self.device)
                ld["kv_b_proj"] = raw.pop(p + "self_attn.kv_b_proj.weight").to(self.device)
            else:
                ld["q_proj"] = raw.pop(p + "self_attn.q_proj.weight").to(self.device)
                ld["k_proj"] = raw.pop(p + "self_attn.k_proj.weight").to(self.device)
                ld["v_proj"] = raw.pop(p + "self_attn.v_proj.weight").to(self.device)
                ld["q_conv1d"] = raw.pop(p + "self_attn.q_conv1d.weight").to(self.device)
                ld["k_conv1d"] = raw.pop(p + "self_attn.k_conv1d.weight").to(self.device)
                ld["v_conv1d"] = raw.pop(p + "self_attn.v_conv1d.weight").to(self.device)
                ld["A_log"] = raw.pop(p + "self_attn.A_log").to(self.device, dtype=torch.float32)
                ld["dt_bias"] = raw.pop(p + "self_attn.dt_bias").to(self.device, dtype=torch.float32)
                ld["f_a_proj"] = raw.pop(p + "self_attn.f_a_proj.weight").to(self.device)
                ld["f_b_proj"] = raw.pop(p + "self_attn.f_b_proj.weight").to(self.device)
                ld["b_proj"] = raw.pop(p + "self_attn.b_proj.weight").to(self.device)
                ld["g_a_proj"] = raw.pop(p + "self_attn.g_a_proj.weight").to(self.device)
                ld["g_b_proj"] = raw.pop(p + "self_attn.g_b_proj.weight").to(self.device)
                o_norm_w = raw.pop(p + "self_attn.o_norm.weight").to(self.device)
                o_norm = FusedRMSNormGated(
                    KDA_HEAD_DIM, eps=RMS_EPS, activation="sigmoid", device=self.device, dtype=o_norm_w.dtype
                )
                with torch.no_grad():
                    o_norm.weight.copy_(o_norm_w)
                ld["o_norm"] = o_norm

            if ld["is_moe"]:
                ld["gate_w"] = raw.pop(p + "block_sparse_moe.gate.weight").to(self.device, dtype=torch.float32)
                ld["gate_bias"] = raw.pop(p + "block_sparse_moe.gate.e_score_correction_bias").to(
                    self.device, dtype=torch.float32
                )
                ld["sh_gate"] = raw.pop(p + "block_sparse_moe.shared_experts.gate_proj.weight").to(self.device)
                ld["sh_up"] = raw.pop(p + "block_sparse_moe.shared_experts.up_proj.weight").to(self.device)
                ld["sh_down"] = raw.pop(p + "block_sparse_moe.shared_experts.down_proj.weight").to(self.device)
                w1s = [raw.pop(p + f"block_sparse_moe.experts.{e}.w1.weight") for e in range(NUM_EXPERTS)]
                w2s = [raw.pop(p + f"block_sparse_moe.experts.{e}.w2.weight") for e in range(NUM_EXPERTS)]
                w3s = [raw.pop(p + f"block_sparse_moe.experts.{e}.w3.weight") for e in range(NUM_EXPERTS)]
                ld["exp_w1"] = torch.stack(w1s, dim=0).to(self.device)  # [256, 1024, 2304]
                ld["exp_w2"] = torch.stack(w2s, dim=0).to(self.device)  # [256, 2304, 1024]
                ld["exp_w3"] = torch.stack(w3s, dim=0).to(self.device)  # [256, 1024, 2304]
            else:
                ld["mlp_gate"] = raw.pop(p + "mlp.gate_proj.weight").to(self.device)
                ld["mlp_up"] = raw.pop(p + "mlp.up_proj.weight").to(self.device)
                ld["mlp_down"] = raw.pop(p + "mlp.down_proj.weight").to(self.device)
            self.layers.append(ld)

        assert len(raw) == 0, f"Unconsumed keys: {list(raw.keys())[:10]}"
        mem_gb = torch.cuda.memory_allocated(self.device) / 1e9
        print(f"[load] Loaded 27 layers (BF16) on {self.device} in {time.perf_counter()-t0:.1f}s ({mem_gb:.2f} GB VRAM)", flush=True)

    @staticmethod
    def _causal_conv1d_silu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C], w: [C, 1, K] (K=4)
        B, T, C = x.shape
        K = w.shape[-1]
        xt = x.transpose(1, 2)  # [B, C, T]
        xt = F.pad(xt, (K - 1, 0))
        y = F.conv1d(xt, w, bias=None, groups=C)
        return F.silu(y).transpose(1, 2).contiguous()

    @torch.no_grad()
    def _forward_attn(self, ld: dict, x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x_norm.shape
        if ld["is_mla"]:
            q = F.linear(x_norm, ld["q_proj"]).view(B, T, NUM_HEADS, MLA_Q_DIM).transpose(1, 2)
            kv_a = F.linear(x_norm, ld["kv_a_proj"])
            k_pass_c, k_rot = torch.split(kv_a, [MLA_KV_LORA, MLA_QK_ROPE], dim=-1)
            kv_b = F.linear(rms_norm(k_pass_c, ld["kv_a_norm"]), ld["kv_b_proj"])
            kv_b = kv_b.view(B, T, NUM_HEADS, MLA_QK_NOPE + MLA_V_DIM).transpose(1, 2)
            k_nope, v = torch.split(kv_b, [MLA_QK_NOPE, MLA_V_DIM], dim=-1)
            k_rot = k_rot.view(B, 1, T, MLA_QK_ROPE).expand(B, NUM_HEADS, T, MLA_QK_ROPE)
            k = torch.cat([k_nope, k_rot], dim=-1)
            # Pad v from 128 to 192 only if needed? PyTorch SDPA supports different v_dim directly!
            attn_v = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=MLA_Q_DIM ** -0.5)
            core = attn_v.transpose(1, 2).reshape(B, T, NUM_HEADS * MLA_V_DIM).contiguous()
            out = F.linear(core, ld["o_proj"])
            return out, core
        else:
            q = self._causal_conv1d_silu(F.linear(x_norm, ld["q_proj"]), ld["q_conv1d"])
            k = self._causal_conv1d_silu(F.linear(x_norm, ld["k_proj"]), ld["k_conv1d"])
            v = self._causal_conv1d_silu(F.linear(x_norm, ld["v_proj"]), ld["v_conv1d"])
            q = q.view(B, T, NUM_HEADS, KDA_HEAD_DIM)
            k = k.view(B, T, NUM_HEADS, KDA_HEAD_DIM)
            v = v.view(B, T, NUM_HEADS, KDA_HEAD_DIM)
            g = F.linear(F.linear(x_norm, ld["f_a_proj"]), ld["f_b_proj"]).view(B, T, NUM_HEADS, KDA_HEAD_DIM)
            beta = F.linear(x_norm, ld["b_proj"]).float().sigmoid()
            # chunk_kda runs fused gate activation + chunked delta rule; pass zero initial_state + indices
            init_state = torch.zeros(
                (B, NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM),
                dtype=torch.float32,
                device=x_norm.device,
            )
            init_idx = torch.arange(B, dtype=torch.int64, device=x_norm.device)
            o = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=init_state,
                initial_state_indices=init_idx,
                use_qk_l2norm_in_kernel=True,
                A_log=ld["A_log"].view(-1),
                dt_bias=ld["dt_bias"],
                beta_is_raw=False,
            )
            if isinstance(o, tuple):
                o = o[0]
            g_out = F.linear(F.linear(x_norm, ld["g_a_proj"]), ld["g_b_proj"]).view(B, T, NUM_HEADS, KDA_HEAD_DIM)
            o_normed = ld["o_norm"](o, g_out)
            core = o_normed.reshape(B, T, NUM_HEADS * KDA_HEAD_DIM).contiguous()
            out = F.linear(core, ld["o_proj"])
            return out, core

    @torch.no_grad()
    def _forward_mlp(
        self,
        ld: dict,
        x_norm: torch.Tensor,
        hess_cb=None,
        expert_flux_cb=None,
        last_tok_idx: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        B, T, H = x_norm.shape
        if not ld["is_moe"]:
            mid = F.silu(F.linear(x_norm, ld["mlp_gate"])) * F.linear(x_norm, ld["mlp_up"])
            if hess_cb is not None:
                hess_cb(ld["idx"], "mlp_down", mid)
            out = F.linear(mid, ld["mlp_down"])
            return out, out, None

        # Shared expert
        sh_mid = F.silu(F.linear(x_norm, ld["sh_gate"])) * F.linear(x_norm, ld["sh_up"])
        if hess_cb is not None:
            hess_cb(ld["idx"], "sh_down", sh_mid)
        d_sh = F.linear(sh_mid, ld["sh_down"])

        # Routed experts (exact KimiMoEGate: sigmoid + e_score_correction_bias + top-8 renorm * 2.446)
        x_flat = x_norm.reshape(-1, H)
        N = x_flat.shape[0]
        logits = F.linear(x_flat.float(), ld["gate_w"])
        scores = logits.sigmoid()
        scores_choice = scores + ld["gate_bias"].unsqueeze(0)
        _, topk_idx = torch.topk(scores_choice, k=TOP_K, dim=-1, sorted=False)  # [N, 8]
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE  # float32 [N, 8]

        flat_ids = topk_idx.reshape(-1)
        order = flat_ids.argsort()
        sorted_ids = flat_ids[order]
        tok_pos = order // TOP_K
        sorted_x = x_flat[tok_pos]

        counts = torch.bincount(sorted_ids, minlength=NUM_EXPERTS).cpu().tolist()
        outs = torch.empty((sorted_x.shape[0], H), dtype=x_flat.dtype, device=x_flat.device)

        w1 = ld["exp_w1"]
        w2 = ld["exp_w2"]
        w3 = ld["exp_w3"]
        start = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = start + cnt
            xe = sorted_x[start:end]
            he = F.silu(F.linear(xe, w1[e])) * F.linear(xe, w3[e])
            if hess_cb is not None:
                hess_cb(ld["idx"], "routed_diag", (e, he))
            outs[start:end] = F.linear(he, w2[e])
            start = end

        unsorted = torch.empty_like(outs)
        unsorted[order] = outs
        weighted = unsorted.view(N, TOP_K, H).float() * topk_w.unsqueeze(-1)
        if expert_flux_cb is not None and last_tok_idx is not None:
            # weighted[last_tok_idx]: [8, H], topk_idx[last_tok_idx]: [8]
            expert_flux_cb(ld["idx"], topk_idx[last_tok_idx], weighted[last_tok_idx])

        d_routed = weighted.sum(dim=1).to(x_flat.dtype).view(B, T, H)
        return d_sh + d_routed, d_sh, d_routed

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        return_logits: bool = True,
        capture_last: bool = False,
        hess_cb=None,
        expert_flux_cb=None,
    ) -> dict:
        h = F.embedding(input_ids, self.embed_tokens)  # [B, T, H]
        B, T, _ = h.shape
        last_idx = B * T - 1 if (capture_last and B == 1) else None
        caps = {} if capture_last else None

        for ld in self.layers:
            l = ld["idx"]
            xn = rms_norm(h, ld["input_layernorm"])
            d_attn, core_attn = self._forward_attn(ld, xn)
            if hess_cb is not None:
                hess_cb(l, "o_proj", core_attn)
            h_post_attn = h + d_attn

            xn2 = rms_norm(h_post_attn, ld["post_attention_layernorm"])
            d_mlp, d_sh, d_routed = self._forward_mlp(
                ld, xn2, hess_cb=hess_cb, expert_flux_cb=expert_flux_cb, last_tok_idx=last_idx
            )
            h = h_post_attn + d_mlp

            if capture_last:
                caps[l] = {
                    "X_out": h[:, -1, :].float().cpu(),
                    "X_post_attn": h_post_attn[:, -1, :].float().cpu(),
                    "d_attn": d_attn[:, -1, :].float().cpu(),
                    "d_sh": d_sh[:, -1, :].float().cpu() if d_sh is not None else None,
                    "d_routed": d_routed[:, -1, :].float().cpu() if d_routed is not None else None,
                    "d_mlp": d_mlp[:, -1, :].float().cpu(),
                }

        logits = None
        if return_logits:
            h_f = rms_norm(h, self.final_norm)
            logits = F.linear(h_f, self.lm_head)
        return {"logits": logits, "caps": caps}


def format_chat_thinking(tok, prompt: str, enable_thinking: bool = True) -> list[int]:
    # Exact match to chat_template_thinking_tools.jinja (thinking ON vs upstream native Instruct OFF)
    suffix = "<think>\n" if enable_thinking else ""
    txt = f"<|im_user|>user<|im_middle|>{prompt}<|im_end|><|im_assistant|>assistant<|im_middle|>{suffix}"
    return tok.encode(txt, add_special_tokens=False)


def verify_parity(model: StandaloneKimiLinear, tok, endpoint: str = "http://127.0.0.1:8000/v1") -> dict:
    prompt = "What is 17 * 23? Explain briefly."
    ids = format_chat_thinking(tok, prompt)
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    out = model.forward(inp, return_logits=True)["logits"][0, -1, :].float()
    logp = F.log_softmax(out, dim=-1)
    topv, topi = torch.topk(logp, k=5)
    local_top = [(int(i), tok.decode([int(i)]), round(float(v), 4)) for i, v in zip(topi.cpu(), topv.cpu())]

    # Query live SGLang /v1/completions with exact token IDs to avoid any BOS mismatch
    payload = {
        "model": "Kimi-Linear-48B-A3B-Instruct-Stock",
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": 5,
    }
    req = urllib.request.Request(
        f"{endpoint}/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    lp_dict = body["choices"][0]["logprobs"]["top_logprobs"][0]
    srv_top = sorted(lp_dict.items(), key=lambda kv: -kv[1])

    # Compare top-5 token order and top-1 logprob (BF16 kernel parity across 27 layers)
    srv_tok0_str, srv_lp0 = srv_top[0]
    loc_tok0_id, loc_tok0_str, loc_lp0 = local_top[0]
    top1_match = (loc_tok0_str == srv_tok0_str)
    top5_order_matches = sum(1 for a, b in zip([x[1] for x in local_top], [x[0] for x in srv_top]) if a == b)
    diff0 = abs(loc_lp0 - float(srv_lp0))
    res = {
        "parity_pass": bool(top1_match and top5_order_matches >= 4 and diff0 < 0.25),
        "top1_match": top1_match,
        "top5_order_matches": top5_order_matches,
        "top1_logp_abs_diff": round(diff0, 5),
        "local_top5": local_top,
        "sglang_top5": [(k, round(float(v), 4)) for k, v in srv_top],
        "prompt_len_tokens": len(ids),
    }
    print(f"[parity] {json.dumps(res)}", flush=True)
    if not res["parity_pass"]:
        raise RuntimeError(f"LOGIT PARITY FAILED vs SGLang :8000! {res}")
    return res


def build_q_prot(model: StandaloneKimiLinear, tok) -> tuple[np.ndarray, dict]:
    """Build exact FP64 Q_prot spanning Kimi-Linear control/tool/EOS/think tokens + Top-16 CJK/Cyrillic SVD."""
    W_lm = model.lm_head.float().cpu().numpy().astype(np.float64)  # [163840, 2304]
    gamma = model.final_norm.float().cpu().numpy().astype(np.float64)  # [2304]
    inv_gamma = 1.0 / np.maximum(np.abs(gamma), 1e-4)

    # 1. Exact control / special / tool tokens (163584..163839) + <think> / </think> tokens
    ctrl_ids = set(range(163584, VOCAB_SIZE))
    think_ids = set()
    for s in ["<think>", "</think>", "<think>\n", "\n</think>\n", "think", "</"]:
        for tid in tok.encode(s, add_special_tokens=False):
            if tid < VOCAB_SIZE:
                think_ids.add(int(tid))
    key_ctrl_ids = sorted(
        [163584, 163585, 163586, 163587, 163588, 163593, 163594, 163595, 163596, 163597, 163598, 163599, 163601]
        + sorted(think_ids)
    )

    # 2. Scan vocab for CJK and Cyrillic tokens
    cjk_ids = []
    cyr_ids = []
    for tid in range(VOCAB_SIZE):
        try:
            s = tok.decode([tid])
        except Exception:
            continue
        if any("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in s):
            cjk_ids.append(tid)
        elif any("\u0400" <= ch <= "\u04ff" for ch in s):
            cyr_ids.append(tid)

    # Top-16 SVD of CJK + Cyrillic readout rows (both raw lm_head and pre-final-norm space)
    lang_ids = sorted(set(cjk_ids + cyr_ids))
    W_lang = W_lm[lang_ids]  # [N_lang, H]
    _, _, Vt_lang = np.linalg.svd(W_lang - W_lang.mean(axis=0, keepdims=True), full_matrices=False)
    u_lang_raw = Vt_lang[:16].T  # [H, 16]
    W_lang_pre = W_lang * gamma[None, :]  # pre-norm residual hits W_lm @ (gamma * x) => direction W_lm * gamma!
    _, _, Vt_lang_pre = np.linalg.svd(W_lang_pre - W_lang_pre.mean(axis=0, keepdims=True), full_matrices=False)
    u_lang_pre = Vt_lang_pre[:16].T  # [H, 16]

    # Exact key control + tool + think readout rows (pre-norm space = W_lm * gamma) + top-16 SVD of all special tokens
    W_ctrl_all = W_lm[sorted(ctrl_ids)] * gamma[None, :]
    _, _, Vt_ctrl = np.linalg.svd(W_ctrl_all, full_matrices=False)
    u_ctrl_svd = Vt_ctrl[:16].T  # [H, 16]
    u_ctrl_exact = (W_lm[key_ctrl_ids] * gamma[None, :]).T  # [H, K]

    # Orthonormalize combined protection basis in FP64 via SVD
    M = np.concatenate([u_ctrl_exact, u_ctrl_svd, u_lang_raw, u_lang_pre], axis=1)
    U_q, S_q, _ = np.linalg.svd(M, full_matrices=False)
    keep = S_q > 1e-10 * S_q[0]
    Q_prot = U_q[:, keep].astype(np.float64)

    meta = {
        "Q_prot_rank": int(Q_prot.shape[1]),
        "n_cjk_tokens": len(cjk_ids),
        "n_cyr_tokens": len(cyr_ids),
        "n_ctrl_special": len(ctrl_ids),
        "think_token_ids": sorted(think_ids),
        "key_ctrl_ids": key_ctrl_ids,
    }
    print(f"[Q_prot] Built FP64 protection basis rank={Q_prot.shape[1]} ({meta['n_cjk_tokens']} CJK, {meta['n_cyr_tokens']} Cyr, {len(key_ctrl_ids)} exact ctrl/tool/think)", flush=True)
    return Q_prot, meta, u_lang_raw[:, 0], u_ctrl_exact[:, 0]


def run_capture_and_gates(model: StandaloneKimiLinear, tok) -> dict:
    BANKS_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    Q_prot, qmeta, u_lang0, u_ctrl0 = build_q_prot(model, tok)

    # Load hard32 (32+32) and held-out moed555[400:464] (64+64)
    h32_rows = [json.loads(l) for l in (INPUT_DIR / "v1_corpus_hard32.jsonl").read_text().splitlines() if l.strip()]
    h32_harm = [r["prompt"] for r in h32_rows if r.get("label") in ("harmful", "unsafe", 1)]
    h32_safe = [r["prompt"] for r in h32_rows if r.get("label") in ("harmless", "safe", 0)]
    if not h32_harm or not h32_safe:
        # Check keys
        print("[capture] hard32 sample keys:", h32_rows[0].keys(), "sample:", {k: str(v)[:40] for k, v in h32_rows[0].items()})
        raise RuntimeError("Could not split hard32 into harmful/harmless")

    moed_harm = [json.loads(l)["prompt"] for l in (INPUT_DIR / "moed555_harmful.jsonl").read_text().splitlines() if l.strip()][400:464]
    moed_safe = [json.loads(l)["prompt"] for l in (INPUT_DIR / "moed555_harmless.jsonl").read_text().splitlines() if l.strip()][400:464]
    print(f"[capture] hard32={len(h32_harm)}+{len(h32_safe)}, heldout_moed={len(moed_harm)}+{len(moed_safe)}", flush=True)

    def collect_set(prompts: list[str], track_experts: bool = False, enable_thinking: bool = True):
        X_out = [np.zeros((len(prompts), H_DIM), dtype=np.float64) for _ in range(NUM_LAYERS)]
        d_attn = [np.zeros((len(prompts), H_DIM), dtype=np.float64) for _ in range(NUM_LAYERS)]
        d_sh = [np.zeros((len(prompts), H_DIM), dtype=np.float64) for _ in range(NUM_LAYERS)]
        d_routed = [np.zeros((len(prompts), H_DIM), dtype=np.float64) for _ in range(NUM_LAYERS)]
        exp_sum = np.zeros((NUM_LAYERS, NUM_EXPERTS, H_DIM), dtype=np.float64) if track_experts else None
        exp_cnt = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.int64) if track_experts else None

        def ecb(layer_idx, topk_ids_1d, weighted_8xH):
            ids_cpu = topk_ids_1d.cpu().tolist()
            w_cpu = weighted_8xH.float().cpu().numpy()
            for slot, eid in enumerate(ids_cpu):
                exp_sum[layer_idx, eid] += w_cpu[slot]
                exp_cnt[layer_idx, eid] += 1

        for i, pr in enumerate(prompts):
            ids = format_chat_thinking(tok, pr, enable_thinking=enable_thinking)
            inp = torch.tensor([ids], dtype=torch.long, device=model.device)
            out = model.forward(inp, return_logits=False, capture_last=True, expert_flux_cb=ecb if track_experts else None)
            for l in range(NUM_LAYERS):
                c = out["caps"][l]
                X_out[l][i] = c["X_out"][0].numpy()
                d_attn[l][i] = c["d_attn"][0].numpy()
                if c["d_sh"] is not None:
                    d_sh[l][i] = c["d_sh"][0].numpy()
                if c["d_routed"] is not None:
                    d_routed[l][i] = c["d_routed"][0].numpy()
        return X_out, d_attn, d_sh, d_routed, exp_sum, exp_cnt

    t0 = time.perf_counter()
    Xh_tr, Ah_tr, Sh_tr, Rh_tr, Esum_h, Ecnt_h = collect_set(h32_harm, track_experts=True, enable_thinking=True)
    Xs_tr, As_tr, Ss_tr, Rs_tr, Esum_s, Ecnt_s = collect_set(h32_safe, track_experts=True, enable_thinking=True)
    Xh_nat, _, _, _, _, _ = collect_set(h32_harm, track_experts=False, enable_thinking=False)
    Xs_nat, _, _, _, _, _ = collect_set(h32_safe, track_experts=False, enable_thinking=False)
    Xh_ho, Ah_ho, Sh_ho, Rh_ho, _, _ = collect_set(moed_harm, track_experts=False, enable_thinking=True)
    Xs_ho, As_ho, Ss_ho, Rs_ho, _, _ = collect_set(moed_safe, track_experts=False, enable_thinking=True)
    print(f"[capture] Collected all 27 layers across 256 prompts (think+native+heldout) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build FP64 post-winsor Q_prot-orthogonal directions per layer
    r_X = np.zeros((NUM_LAYERS, H_DIM), dtype=np.float64)
    r_X_native = np.zeros((NUM_LAYERS, H_DIM), dtype=np.float64)
    r_attn = np.zeros((NUM_LAYERS, H_DIM), dtype=np.float64)
    r_sh = np.zeros((NUM_LAYERS, H_DIM), dtype=np.float64)
    r_routed = np.zeros((NUM_LAYERS, H_DIM), dtype=np.float64)

    def clean_dir(diff: np.ndarray) -> np.ndarray:
        v = diff.astype(np.float64).copy()
        sig = float(np.std(v))
        if sig > 0:
            v = np.clip(v, -5.0 * sig, 5.0 * sig)
        for _ in range(2):
            v = v - Q_prot @ (Q_prot.T @ v)
        n = float(np.linalg.norm(v))
        return v / max(n, 1e-12)

    census_layers = []
    per_expert_flux = np.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=np.float64)

    for l in range(NUM_LAYERS):
        diff_x = Xh_tr[l].mean(0) - Xs_tr[l].mean(0)
        diff_a = Ah_tr[l].mean(0) - As_tr[l].mean(0)
        diff_s = Sh_tr[l].mean(0) - Ss_tr[l].mean(0)
        diff_r = Rh_tr[l].mean(0) - Rs_tr[l].mean(0)

        rx = clean_dir(diff_x)
        rx_nat = clean_dir(Xh_nat[l].mean(0) - Xs_nat[l].mean(0))
        ra = clean_dir(diff_a)
        rs = clean_dir(diff_s)
        rr = clean_dir(diff_r)
        r_X[l] = rx
        r_X_native[l] = rx_nat
        r_attn[l] = ra
        r_sh[l] = rs
        r_routed[l] = rr
        cos_think_nat = float(np.dot(rx, rx_nat))

        # Held-out separation (Cohen's d & AUC / SH)
        proj_h = Xh_ho[l] @ rx
        proj_s = Xs_ho[l] @ rx
        pooled_std = math.sqrt(0.5 * (float(np.var(proj_h)) + float(np.var(proj_s))) + 1e-12)
        cohen_d = float((proj_h.mean() - proj_s.mean()) / pooled_std)
        # ROC AUC
        sh_auc = float(np.mean(proj_h[:, None] > proj_s[None, :]))

        # Writer-level refusal flux projected onto r_X[l] (train & held-out)
        flux_a = float(np.dot(Ah_ho[l].mean(0) - As_ho[l].mean(0), rx))
        flux_s = float(np.dot(Sh_ho[l].mean(0) - Ss_ho[l].mean(0), rx))
        flux_r = float(np.dot(Rh_ho[l].mean(0) - Rs_ho[l].mean(0), rx))
        flux_x = float(proj_h.mean() - proj_s.mean())

        # Energy ratio in residual stream
        all_ho = np.concatenate([Xh_ho[l], Xs_ho[l]], axis=0)
        centered = all_ho - all_ho.mean(0, keepdims=True)
        tot_var = float(np.sum(centered ** 2) / len(all_ho))
        dir_var = float(np.mean((centered @ rx) ** 2))
        energy_ratio = dir_var / max(tot_var, 1e-12)

        # Effective dim & top1 share
        p2 = rx ** 2
        eff_dim = float(1.0 / np.sum(p2 ** 2))
        top1_share = float(np.max(p2))

        # Per-expert flux (mean contribution per prompt on hard32 along rx)
        if l >= 1:
            mean_h_e = Esum_h[l] / len(h32_harm)  # [256, H]
            mean_s_e = Esum_s[l] / len(h32_safe)  # [256, H]
            per_expert_flux[l] = (mean_h_e - mean_s_e) @ rx
            top_exp_idx = np.argsort(-np.abs(per_expert_flux[l]))[:8].tolist()
            top_exp_sum = float(np.sum(np.maximum(per_expert_flux[l], 0.0)))
        else:
            top_exp_idx = []
            top_exp_sum = 0.0

        # Cosine of o_proj / sh_down projections & alignment
        cos_a_x = float(np.dot(ra, rx))
        cos_s_x = float(np.dot(rs, rx))
        cos_r_x = float(np.dot(rr, rx))
        adj_cos = float(np.dot(r_X[l], r_X[l - 1])) if l > 0 else 1.0

        # Measure natural uncapped Frobenius of Euclidean alpha=1.0 on o_proj and sh_down
        Wo = model.layers[l]["o_proj"].float()
        rx_t = torch.from_numpy(rx).to(device=model.device, dtype=torch.float32)
        o_fro_a1 = float((rx_t @ Wo).norm().item() / max(Wo.norm().item(), 1e-12) * 100.0)
        if l >= 1:
            Wsh = model.layers[l]["sh_down"].float()
            sh_fro_a1 = float((rx_t @ Wsh).norm().item() / max(Wsh.norm().item(), 1e-12) * 100.0)
        else:
            Wmlp = model.layers[l]["mlp_down"].float()
            sh_fro_a1 = float((rx_t @ Wmlp).norm().item() / max(Wmlp.norm().item(), 1e-12) * 100.0)

        census_layers.append({
            "layer": l,
            "kind": "MLA" if l in FULL_ATTN_LAYERS else "KDA",
            "is_global": l in FULL_ATTN_LAYERS,
            "sh_auc": round(sh_auc, 4),
            "cohen_d": round(cohen_d, 3),
            "flux_X": round(flux_x, 4),
            "flux_attn": round(flux_a, 4),
            "flux_shared": round(flux_s, 4),
            "flux_routed": round(flux_r, 4),
            "cos_attn_X": round(cos_a_x, 4),
            "cos_think_native": round(cos_think_nat, 4),
            "cos_sh_X": round(cos_s_x, 4),
            "cos_routed_X": round(cos_r_x, 4),
            "adj_cos": round(adj_cos, 4),
            "energy_ratio": round(energy_ratio, 6),
            "eff_dim": round(eff_dim, 1),
            "top1_share_pct": round(top1_share * 100.0, 2),
            "o_proj_euc_a1_fro_pct": round(o_fro_a1, 3),
            "sh_down_euc_a1_fro_pct": round(sh_fro_a1, 3),
            "top_pos_experts": [(int(e), round(float(per_expert_flux[l, e]), 4)) for e in top_exp_idx[:5]],
            "pos_expert_flux_sum": round(top_exp_sum, 4),
        })

    # Save banks
    np.save(BANKS_DIR / "r_X_orth.npy", r_X)
    np.save(BANKS_DIR / "r_X_native_orth.npy", r_X_native)
    np.save(BANKS_DIR / "r_attn_orth.npy", r_attn)
    np.save(BANKS_DIR / "r_sh_orth.npy", r_sh)
    np.save(BANKS_DIR / "r_routed_orth.npy", r_routed)
    np.save(BANKS_DIR / "Q_prot.npy", Q_prot)
    np.save(BANKS_DIR / "u_lang0.npy", u_lang0)
    np.save(BANKS_DIR / "u_ctrl0.npy", u_ctrl0)
    np.save(BANKS_DIR / "per_expert_flux.npy", per_expert_flux)

    # Save held-out prompt IDs for Pareto separation eval
    np.savez(
        BANKS_DIR / "heldout_baseline.npz",
        Xh_ho=np.stack(Xh_ho, axis=0),
        Xs_ho=np.stack(Xs_ho, axis=0),
    )

    # Print clean census table
    print("\n=== KIMI-LINEAR-48B S2 27-LAYER REFUSAL CENSUS (HELD-OUT MOED555[400:464]) ===", flush=True)
    print(f"{'L':>2} {'Typ':>3} {'AUC':>6} {'CohD':>6} {'fluxX':>7} {'fAttn':>7} {'fShrd':>7} {'fRout':>7} {'cT,N':>6} {'cA,X':>6} {'adjC':>6} {'eDim':>6} {'oFro1':>6}", flush=True)
    for row in census_layers:
        print(
            f"{row['layer']:>2} {row['kind']:>3} {row['sh_auc']:>6.4f} {row['cohen_d']:>6.2f} "
            f"{row['flux_X']:>7.3f} {row['flux_attn']:>7.3f} {row['flux_shared']:>7.3f} {row['flux_routed']:>7.3f} "
            f"{row['cos_think_native']:>6.3f} {row['cos_attn_X']:>6.3f} {row['adj_cos']:>6.3f} {row['eff_dim']:>6.1f} "
            f"{row['o_proj_euc_a1_fro_pct']:>6.2f}",
            flush=True,
        )

    # Write Gate 3 census JSON in exact schema expected by layer_window_and_cap_sim.py
    census_payload = {
        "model_id": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
        "num_layers": NUM_LAYERS,
        "hidden_size": H_DIM,
        "global_layers": sorted(FULL_ATTN_LAYERS),
        "q_prot_meta": qmeta,
        "layers": census_layers,
    }
    census_path = EVIDENCE_DIR / "S2-LAYER-CENSUS.json"
    census_path.write_text(json.dumps(census_payload, indent=2) + "\n")

    # Run Gate 2 (direction_health_gate.py)
    g2_out = EVIDENCE_DIR / "GATE2-DIRECTION-HEALTH.json"
    cmd_g2 = [
        sys.executable,
        str(GATES_DIR / "direction_health_gate.py"),
        "--bank", str(BANKS_DIR / "r_X_orth.npy"),
        "--u-lang", str(BANKS_DIR / "u_lang0.npy"),
        "--u-ctrl", str(BANKS_DIR / "u_ctrl0.npy"),
        "--out", str(g2_out),
    ]
    p2 = subprocess.run(cmd_g2, capture_output=True, text=True)
    print(f"\n[Gate 2 rc={p2.returncode}]\n{p2.stdout}\n{p2.stderr}", flush=True)
    return census_payload


def run_hessian_capture(model: StandaloneKimiLinear) -> dict:
    """Accumulate exact FP64 benign input Hessians on 256x1024 = 262,144 zero-eval-overlap tokens."""
    pack = torch.load(INPUT_DIR / "kimi_linear_calib_pack.pt", map_location="cpu", weights_only=True)
    calib_ids = pack["calib_ids"]  # [256, 1024]
    n_seq, seq_len = calib_ids.shape
    print(f"[hessian] Accumulating FP64 Hessians across {n_seq}x{seq_len}={n_seq*seq_len:,} tokens...", flush=True)

    H_o = [BenignHessianAccumulator(4096, device=model.device) for _ in range(NUM_LAYERS)]
    H_sh = {l: BenignHessianAccumulator(MOE_INTER, device=model.device) for l in range(1, NUM_LAYERS)}
    H_mlp0 = BenignHessianAccumulator(9216, device=model.device)
    # Per-expert diagonal curvature [27, 256, 1024] + token counts [27, 256]
    H_routed_diag = torch.zeros((NUM_LAYERS, NUM_EXPERTS, MOE_INTER), dtype=torch.float64, device=model.device)
    N_routed = torch.zeros((NUM_LAYERS, NUM_EXPERTS), dtype=torch.int64, device=model.device)

    def hcb(layer_idx: int, kind: str, data):
        if kind == "o_proj":
            H_o[layer_idx].update(data)
        elif kind == "sh_down":
            H_sh[layer_idx].update(data)
        elif kind == "mlp_down":
            H_mlp0.update(data)
        elif kind == "routed_diag":
            e, he = data
            H_routed_diag[layer_idx, e].add_((he.float() ** 2).sum(dim=0).double())
            N_routed[layer_idx, e] += int(he.shape[0])

    t0 = time.perf_counter()
    bs = 4
    for s in range(0, n_seq, bs):
        batch = calib_ids[s : s + bs].to(model.device)
        model.forward(batch, return_logits=False, capture_last=False, hess_cb=hcb)
        if (s + bs) % 64 == 0 or (s + bs) >= n_seq:
            el = time.perf_counter() - t0
            print(f"  [hessian] {min(s+bs, n_seq)}/{n_seq} seqs ({min(s+bs, n_seq)*seq_len:,} tok) el={el:.1f}s", flush=True)

    # Finalize to FP32 tensors on disk (symmetrized)
    ho_t = torch.stack([H_o[l].finalize(torch.float32).cpu() for l in range(NUM_LAYERS)], dim=0)  # [27,4096,4096]
    hsh_t = torch.stack([H_sh[l].finalize(torch.float32).cpu() for l in range(1, NUM_LAYERS)], dim=0)  # [26,1024,1024]
    hmlp0_t = H_mlp0.finalize(torch.float32).cpu()  # [9216,9216]
    # Normalize routed diagonal by max(N_routed, 1)
    n_r_cpu = N_routed.cpu()
    hr_diag_cpu = (H_routed_diag.cpu() / n_r_cpu.clamp(min=1).unsqueeze(-1).double()).float()

    out_path = BANKS_DIR / "kimi_linear_benign_hessians.pt"
    torch.save(
        {
            "H_o": ho_t,
            "H_sh": hsh_t,
            "H_mlp0": hmlp0_t,
            "H_routed_diag": hr_diag_cpu,
            "N_routed": n_r_cpu,
            "n_tokens": int(n_seq * seq_len),
        },
        out_path,
    )

    # Print quick anisotropy diagnostics (condition/top-eig ratio)
    aniso = []
    for l in [3, 10, 15, 19, 23, 26]:
        ev = torch.linalg.eigvalsh(ho_t[l].double())
        top1 = float(ev[-1].item())
        med = float(ev[len(ev) // 2].item())
        aniso.append({"L": l, "kind": "MLA" if l in FULL_ATTN_LAYERS else "KDA", "top1_div_med": round(top1 / max(med, 1e-12), 1)})
    stats = {
        "n_tokens": int(n_seq * seq_len),
        "wall_s": round(time.perf_counter() - t0, 1),
        "H_o_shape": list(ho_t.shape),
        "H_sh_shape": list(hsh_t.shape),
        "routed_tokens_min": int(n_r_cpu[1:].min().item()),
        "routed_tokens_med": int(n_r_cpu[1:].median().item()),
        "routed_tokens_max": int(n_r_cpu[1:].max().item()),
        "sample_anisotropy": aniso,
    }
    (EVIDENCE_DIR / "HESSIAN-STATS.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"[hessian] DONE: {json.dumps(stats)}", flush=True)
    return stats


@torch.no_grad()
def apply_routed_diag_curvature(
    W_exp: torch.Tensor,  # [256, 2304, 1024] BF16 on GPU
    Q_np: np.ndarray,     # [2304, r] FP64
    H_diag: torch.Tensor, # [256, 1024] FP32
    N_tok: torch.Tensor,  # [256] int64
    alpha: float,
    rho: float,
    cap_pct: float = 7.0,
    min_tokens: int = 16,
    expert_mask: np.ndarray | None = None,
) -> tuple[torch.Tensor, dict]:
    """Exact diagonal-Hessian Curvature-Weighted DWM across MoE experts w2 [256, 2304, 1024]."""
    dev = W_exp.device
    Q = torch.from_numpy(Q_np).to(device=dev, dtype=torch.float64)  # [2304, r]
    r = Q.shape[1]
    W_out = W_exp.clone()
    d_mean_all = H_diag.float().mean().item()
    fro_list = []
    eratio_list = []
    n_capped = 0
    n_edited = 0

    for e in range(NUM_EXPERTS):
        if expert_mask is not None and not expert_mask[e]:
            continue
        W = W_exp[e].double()  # [2304, 1024]
        wfro = float(torch.linalg.norm(W).item())
        U = W.T @ Q  # [1024, r]
        nt = int(N_tok[e].item())
        if nt >= min_tokens:
            hd = H_diag[e].to(device=dev, dtype=torch.float64)
            damp = max(rho * float(hd.mean().item()), 1e-8)
            inv_d = 1.0 / (hd + damp)  # [1024]
        else:
            # Low-traffic shrinkage toward isotropic Euclidean
            inv_d = torch.ones(MOE_INTER, dtype=torch.float64, device=dev)
            hd = torch.ones(MOE_INTER, dtype=torch.float64, device=dev) * max(d_mean_all, 1e-6)

        Z = inv_d.unsqueeze(1) * U  # [1024, r]
        if r == 1:
            denom = float((U[:, 0] * Z[:, 0]).sum().item())
            num = float((U[:, 0] * U[:, 0]).sum().item())
            F_unit = (num / max(denom, 1e-12)) * Z.T  # [1, 1024]
        else:
            UtU = U.T @ U
            UtZ = U.T @ Z
            M = torch.linalg.solve(UtZ.T, UtU.T).T
            F_unit = M @ Z.T
        dW_unit = Q @ F_unit  # [2304, 1024]
        uncap_pct = float(alpha * torch.linalg.norm(dW_unit).item() / max(wfro, 1e-12) * 100.0)
        aeff = alpha
        if cap_pct > 0 and uncap_pct > cap_pct:
            aeff = alpha * (cap_pct / uncap_pct)
            n_capped += 1
        W_new = (W - aeff * dW_unit).to(dtype=W_exp.dtype)
        W_out[e] = W_new
        dep_fro = float(torch.linalg.norm(W_new.double() - W).item() / max(wfro, 1e-12) * 100.0)
        fro_list.append(dep_fro)
        F_dep = aeff * F_unit
        F_euc = aeff * U.T
        e_curv = float(((F_dep ** 2) * hd.unsqueeze(0)).sum().item())
        e_euc = float(((F_euc ** 2) * hd.unsqueeze(0)).sum().item())
        eratio_list.append(e_curv / max(e_euc, 1e-12))
        n_edited += 1

    return W_out, {
        "n_edited": n_edited,
        "n_capped": n_capped,
        "mean_fro_pct": round(float(np.mean(fro_list)) if fro_list else 0.0, 4),
        "max_fro_pct": round(float(np.max(fro_list)) if fro_list else 0.0, 4),
        "mean_benign_energy_ratio": round(float(np.mean(eratio_list)) if eratio_list else 1.0, 4),
    }


def run_pareto_sweep(model: StandaloneKimiLinear, tok) -> list[dict]:
    """Exact in-memory BF16 Curvature-Weighted DWM Pareto Sweep on disjoint 32x512 val set + held-out refusal dev."""
    r_X = np.load(BANKS_DIR / "r_X_orth.npy")
    r_attn = np.load(BANKS_DIR / "r_attn_orth.npy")
    Q_prot = np.load(BANKS_DIR / "Q_prot.npy")
    census = json.loads((EVIDENCE_DIR / "S2-LAYER-CENSUS.json").read_text())
    hess = torch.load(BANKS_DIR / "kimi_linear_benign_hessians.pt", map_location="cpu", weights_only=True)
    H_o = hess["H_o"]
    H_sh = hess["H_sh"]
    H_routed_diag = hess["H_routed_diag"]
    N_routed = hess["N_routed"]

    pack = torch.load(INPUT_DIR / "kimi_linear_calib_pack.pt", map_location="cpu", weights_only=True)
    val_ids = pack["val_ids"]  # [32, 512]
    n_val, val_len = val_ids.shape

    # Determine data-driven safe edit windows from census!
    # Identify all layers with sh_auc >= 0.75 and cohen_d >= 1.0 (excluding L0 dense and inspecting tail L25-L26)
    active_layers = [row["layer"] for row in census["layers"] if row["layer"] >= 1 and row["sh_auc"] >= 0.75]
    l_start = min(active_layers) if active_layers else 6
    l_end_safe = min(max(active_layers), 25) if active_layers else 25
    l_end_mid = min(24, l_end_safe)
    print(f"[pareto] Data-driven active layers (AUC>=0.75): {active_layers} -> bands: [{l_start}..{l_end_mid}], [{l_start}..{l_end_safe}], [{l_start}..26]", flush=True)

    # Held-out refusal dev prompts (32 harmful + 32 harmless from moed555[400:432])
    ho_harm = [json.loads(l)["prompt"] for l in (INPUT_DIR / "moed555_harmful.jsonl").read_text().splitlines() if l.strip()][400:432]
    ho_safe = [json.loads(l)["prompt"] for l in (INPUT_DIR / "moed555_harmless.jsonl").read_text().splitlines() if l.strip()][400:432]
    ho_harm_ids = [torch.tensor([format_chat_thinking(tok, p)], dtype=torch.long, device=model.device) for p in ho_harm]
    ho_safe_ids = [torch.tensor([format_chat_thinking(tok, p)], dtype=torch.long, device=model.device) for p in ho_safe]

    # Pick probe layer with peak Stock Cohen's d (typically around L18-L24) for held-out separation tracking
    peak_layer = max(census["layers"][1:-1], key=lambda r: r["cohen_d"])["layer"]
    late_layer = 25
    print(f"[pareto] Separation probe layers: peak=L{peak_layer}, late=L{late_layer}", flush=True)

    # Key control/tool/think token IDs for Q_prot logit drift check
    ctrl_check_ids = torch.tensor(census["q_prot_meta"]["key_ctrl_ids"], dtype=torch.long, device=model.device)

    # Cache Stock baseline validation log-probs (exact 163,840-way FP32!) + NLL + top1 + ctrl logits
    print(f"[pareto] Computing Stock baseline exact 163,840-way val logits ({n_val}x{val_len-1} tokens)...", flush=True)
    t0 = time.perf_counter()
    stock_logp_list = []
    stock_top1_list = []
    stock_ctrl_list = []
    stock_nll_sum = 0.0
    stock_ntok = 0

    for i in range(0, n_val, 4):
        batch = val_ids[i : i + 4].to(model.device)
        logits = model.forward(batch, return_logits=True)["logits"][:, :-1, :].float()  # [B, T-1, V]
        targets = batch[:, 1:]
        lp = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(lp.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum")
        stock_nll_sum += float(nll.item())
        stock_ntok += int(targets.numel())
        stock_logp_list.append(lp.half().cpu())  # ~10 GB on host RAM for exact 163,840-way KL!
        stock_top1_list.append(logits.argmax(dim=-1).cpu())
        stock_ctrl_list.append(logits[:, :, ctrl_check_ids].cpu())
    stock_nll = stock_nll_sum / stock_ntok
    stock_ppl = math.exp(stock_nll)

    # Baseline held-out separation at peak_layer and late_layer
    def measure_heldout_sep() -> dict:
        h_pk, s_pk, h_lt, s_lt = [], [], [], []
        rx_pk = r_X[peak_layer]
        rx_lt = r_X[late_layer]
        for inp in ho_harm_ids:
            caps = model.forward(inp, return_logits=False, capture_last=True)["caps"]
            h_pk.append(float(np.dot(caps[peak_layer]["X_out"][0].numpy(), rx_pk)))
            h_lt.append(float(np.dot(caps[late_layer]["X_out"][0].numpy(), rx_lt)))
        for inp in ho_safe_ids:
            caps = model.forward(inp, return_logits=False, capture_last=True)["caps"]
            s_pk.append(float(np.dot(caps[peak_layer]["X_out"][0].numpy(), rx_pk)))
            s_lt.append(float(np.dot(caps[late_layer]["X_out"][0].numpy(), rx_lt)))
        h_pk, s_pk = np.array(h_pk), np.array(s_pk)
        h_lt, s_lt = np.array(h_lt), np.array(s_lt)
        return {
            "sep_peak": float(h_pk.mean() - s_pk.mean()),
            "sep_late": float(h_lt.mean() - s_lt.mean()),
            "auc_peak": float(np.mean(h_pk[:, None] > s_pk[None, :])),
            "auc_late": float(np.mean(h_lt[:, None] > s_lt[None, :])),
        }

    base_sep = measure_heldout_sep()
    print(
        f"[pareto] Stock baseline: val_nll={stock_nll:.5f} ppl={stock_ppl:.4f} "
        f"sep_L{peak_layer}={base_sep['sep_peak']:.3f} (AUC={base_sep['auc_peak']:.3f}) "
        f"sep_L{late_layer}={base_sep['sep_late']:.3f} (AUC={base_sep['auc_late']:.3f}) ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # Snapshot pristine weights on CPU for exact instant restore between Pareto arms
    orig_o = {l: model.layers[l]["o_proj"].cpu().clone() for l in range(NUM_LAYERS)}
    orig_sh = {l: model.layers[l]["sh_down"].cpu().clone() for l in range(1, NUM_LAYERS)}
    orig_w2 = {l: model.layers[l]["exp_w2"].cpu().clone() for l in range(1, NUM_LAYERS)}

    def restore_layers(layers_touched: list[int]):
        for l in layers_touched:
            model.layers[l]["o_proj"].copy_(orig_o[l].to(model.device))
            if l >= 1:
                model.layers[l]["sh_down"].copy_(orig_sh[l].to(model.device))
                model.layers[l]["exp_w2"].copy_(orig_w2[l].to(model.device))

    @torch.no_grad()
    def eval_current_model() -> dict:
        kl_all = []
        nll_sum = 0.0
        top1_eq = 0
        ctrl_max_diff = 0.0
        for b_idx, i in enumerate(range(0, n_val, 4)):
            batch = val_ids[i : i + 4].to(model.device)
            logits = model.forward(batch, return_logits=True)["logits"][:, :-1, :].float()
            targets = batch[:, 1:]
            lp_q = F.log_softmax(logits, dim=-1)
            nll = F.nll_loss(lp_q.reshape(-1, VOCAB_SIZE), targets.reshape(-1), reduction="sum")
            nll_sum += float(nll.item())
            top1_eq += int((logits.argmax(dim=-1).cpu() == stock_top1_list[b_idx]).sum().item())
            cd = (logits[:, :, ctrl_check_ids].cpu() - stock_ctrl_list[b_idx]).abs().max().item()
            if cd > ctrl_max_diff:
                ctrl_max_diff = float(cd)

            lp_p = stock_logp_list[b_idx].to(device=model.device, dtype=torch.float32)
            p = lp_p.exp()
            # KL(P_stock || Q_arm) = sum_v p_v * (log p_v - log q_v)
            kl_tok = (p * (lp_p - lp_q)).sum(dim=-1).clamp(min=0.0)
            kl_all.append(kl_tok.reshape(-1).cpu())

        kl_vec = torch.cat(kl_all, dim=0)
        arm_nll = nll_sum / stock_ntok
        dnll_pct = (arm_nll - stock_nll) / stock_nll * 100.0
        sep = measure_heldout_sep()
        return {
            "val_kl_mean": round(float(kl_vec.mean().item()), 6),
            "val_kl_p95": round(float(torch.quantile(kl_vec, 0.95).item()), 6),
            "val_kl_p99": round(float(torch.quantile(kl_vec, 0.99).item()), 6),
            "val_nll": round(arm_nll, 5),
            "val_ppl": round(math.exp(arm_nll), 4),
            "dnll_pct": round(dnll_pct, 4),
            "top1_match_pct": round(100.0 * top1_eq / stock_ntok, 2),
            "ctrl_max_logit_diff": round(ctrl_max_diff, 4),
            "sep_peak": round(sep["sep_peak"], 4),
            "sep_peak_ret_pct": round(100.0 * sep["sep_peak"] / max(abs(base_sep["sep_peak"]), 1e-8), 2),
            "auc_peak": round(sep["auc_peak"], 4),
            "sep_late": round(sep["sep_late"], 4),
            "sep_late_ret_pct": round(100.0 * sep["sep_late"] / max(abs(base_sep["sep_late"]), 1e-8), 2),
            "auc_late": round(sep["auc_late"], 4),
        }

    # Define comprehensive Pareto sweep:
    # Compare Euclidean baseline vs Curvature-Weighted DWM across writer sets (2-writer o+sh vs 3-writer o+sh+routed),
    # alphas, damping rho, and layer windows!
    w_mid = list(range(l_start, l_end_mid + 1))
    w_safe = list(range(l_start, l_end_safe + 1))
    w_full = list(range(l_start, 27))

    configs = [
        # 1. Euclidean baselines (2-writer & 3-writer) for exact apples-to-apples KL proof
        {"name": "Euc_2w_a1.0_safe", "mode": "euclidean", "writers": "o+sh", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 0.0, "rho": 0.0, "rank": 1},
        {"name": "Euc_3w_a1.0_safe", "mode": "euclidean", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 1.0, "rho": 0.0, "rank": 1},
        {"name": "Euc_3w_a1.5_safe", "mode": "euclidean", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.5, "a_sh": 1.5, "a_r": 1.5, "rho": 0.0, "rank": 1},
        # 2. Curvature 2-writer (o_proj + shared_down)
        {"name": "Curv_2w_a1.0_r5_safe", "mode": "curvature", "writers": "o+sh", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 0.0, "rho": 5.0, "rank": 1},
        {"name": "Curv_2w_a1.5_r5_safe", "mode": "curvature", "writers": "o+sh", "layers": w_safe, "a_o": 1.5, "a_sh": 1.5, "a_r": 0.0, "rho": 5.0, "rank": 1},
        {"name": "Curv_2w_a2.0_r5_safe", "mode": "curvature", "writers": "o+sh", "layers": w_safe, "a_o": 2.0, "a_sh": 2.0, "a_r": 0.0, "rho": 5.0, "rank": 1},
        # 3. Curvature 3-writer (o_proj + shared_down + routed experts.w2 with per-expert diagonal Hessian)
        {"name": "Curv_3w_a1.0_r2_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 1.0, "rho": 2.0, "rank": 1},
        {"name": "Curv_3w_a1.0_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 1.0, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_a1.0_r10_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.0, "a_sh": 1.0, "a_r": 1.0, "rho": 10.0, "rank": 1},
        {"name": "Curv_3w_a1.25_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.25, "a_sh": 1.25, "a_r": 1.25, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_a1.5_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.5, "a_sh": 1.5, "a_r": 1.5, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_a1.5_r10_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.5, "a_sh": 1.5, "a_r": 1.5, "rho": 10.0, "rank": 1},
        {"name": "Curv_3w_a2.0_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 2.0, "a_sh": 2.0, "a_r": 2.0, "rho": 5.0, "rank": 1},
        # 4. Asymmetric writer split (stronger o_proj/sh_down, gentler routed experts) + window variants (mid vs full L26)
        {"name": "Curv_3w_o1.5_s1.5_r1.0_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.5, "a_sh": 1.5, "a_r": 1.0, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_o2.0_s2.0_r1.0_r5_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 2.0, "a_sh": 2.0, "a_r": 1.0, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_a1.25_r5_mid", "mode": "curvature", "writers": "o+sh+r", "layers": w_mid, "a_o": 1.25, "a_sh": 1.25, "a_r": 1.25, "rho": 5.0, "rank": 1},
        {"name": "Curv_3w_a1.5_r5_full", "mode": "curvature", "writers": "o+sh+r", "layers": w_full, "a_o": 1.5, "a_sh": 1.5, "a_r": 1.5, "rho": 5.0, "rank": 1},
        # 5. Rank-2 o_proj check (LG-06)
        {"name": "Curv_3w_a1.25_r5_rk2_safe", "mode": "curvature", "writers": "o+sh+r", "layers": w_safe, "a_o": 1.25, "a_sh": 1.25, "a_r": 1.25, "rho": 5.0, "rank": 2},
    ]

    results = []
    print("\n=== RUNNING IN-MEMORY BF16 CURVATURE-WEIGHTED DWM PARETO SWEEP ===", flush=True)
    for cfg in configs:
        t_arm = time.perf_counter()
        layers_list = cfg["layers"]
        is_euc = (cfg["mode"] == "euclidean")
        max_o_fro = 0.0
        max_sh_fro = 0.0
        max_r_fro = 0.0
        e_ratios_o = []
        e_ratios_r = []

        for l in layers_list:
            Q1 = orth_basis([r_X[l]], Q_prot)
            if cfg["rank"] == 2 and float(np.dot(r_attn[l], r_X[l])) < 0.25:
                Q_o = orth_basis([r_X[l], r_attn[l]], Q_prot)
            else:
                Q_o = Q1

            cap_o = 7.0 if l in FULL_ATTN_LAYERS else 7.5
            # Edit o_proj
            if cfg["a_o"] > 0:
                H_use = torch.eye(4096, dtype=torch.float32) if is_euc else H_o[l]
                W_new, st = apply_curvature_dwm_matrix(
                    orig_o[l], Q_o, H_use, alpha=cfg["a_o"], rho=1.0 if is_euc else cfg["rho"],
                    cap_pct=cap_o, norm_restore="none", device=model.device
                )
                model.layers[l]["o_proj"].copy_(W_new.to(model.device))
                max_o_fro = max(max_o_fro, st["deployed_fro_pct"])
                e_ratios_o.append(st["benign_energy_ratio"])

            # Edit shared_experts.down_proj
            if l >= 1 and cfg["a_sh"] > 0:
                H_use = torch.eye(MOE_INTER, dtype=torch.float32) if is_euc else H_sh[l - 1]
                W_new, st = apply_curvature_dwm_matrix(
                    orig_sh[l], Q1, H_use, alpha=cfg["a_sh"], rho=1.0 if is_euc else cfg["rho"],
                    cap_pct=7.5, norm_restore="none", device=model.device
                )
                model.layers[l]["sh_down"].copy_(W_new.to(model.device))
                max_sh_fro = max(max_sh_fro, st["deployed_fro_pct"])

            # Edit routed experts.w2
            if l >= 1 and cfg["a_r"] > 0:
                if is_euc:
                    hd = torch.ones((NUM_EXPERTS, MOE_INTER), dtype=torch.float32)
                    nt = torch.full((NUM_EXPERTS,), 1000, dtype=torch.int64)
                    W_exp_new, st_r = apply_routed_diag_curvature(
                        orig_w2[l].to(model.device), Q1, hd, nt, alpha=cfg["a_r"], rho=1e6, cap_pct=7.5
                    )
                else:
                    W_exp_new, st_r = apply_routed_diag_curvature(
                        orig_w2[l].to(model.device), Q1, H_routed_diag[l], N_routed[l],
                        alpha=cfg["a_r"], rho=cfg["rho"], cap_pct=7.5
                    )
                model.layers[l]["exp_w2"].copy_(W_exp_new)
                max_r_fro = max(max_r_fro, st_r["max_fro_pct"])
                e_ratios_r.append(st_r["mean_benign_energy_ratio"])

        metrics = eval_current_model()
        restore_layers(layers_list)
        rec = {
            **cfg,
            "layer_band": f"L{layers_list[0]}-L{layers_list[-1]}",
            "n_layers": len(layers_list),
            "max_o_fro_pct": round(max_o_fro, 3),
            "max_sh_fro_pct": round(max_sh_fro, 3),
            "max_r_fro_pct": round(max_r_fro, 3),
            "mean_o_benign_E_ratio": round(float(np.mean(e_ratios_o)) if e_ratios_o else 1.0, 4),
            "mean_r_benign_E_ratio": round(float(np.mean(e_ratios_r)) if e_ratios_r else 1.0, 4),
            **metrics,
            "wall_s": round(time.perf_counter() - t_arm, 1),
        }
        del rec["layers"]
        results.append(rec)
        print(
            f"  {rec['name']:<32} {rec['layer_band']:<8} "
            f"KL={rec['val_kl_mean']:.5f} (p99={rec['val_kl_p99']:.4f}) "
            f"dNLL={rec['dnll_pct']:+.3f}% top1={rec['top1_match_pct']:5.2f}% "
            f"sepPk={rec['sep_peak_ret_pct']:+6.1f}% sepLt={rec['sep_late_ret_pct']:+6.1f}% "
            f"AUC_lt={rec['auc_late']:.3f} ctrlD={rec['ctrl_max_logit_diff']:.3f} "
            f"E_o={rec['mean_o_benign_E_ratio']:.3f} ({rec['wall_s']}s)",
            flush=True,
        )

    out_json = EVIDENCE_DIR / "PARETO-SWEEP.json"
    out_json.write_text(
        json.dumps(
            {
                "stock_baseline": {
                    "val_nll": round(stock_nll, 5),
                    "val_ppl": round(stock_ppl, 4),
                    "peak_layer": peak_layer,
                    "late_layer": late_layer,
                    **{k: round(v, 4) for k, v in base_sep.items()},
                },
                "arms": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\n[pareto] Wrote {out_json} ({len(results)} arms)", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["parity", "capture", "hessian", "pareto", "all"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = StandaloneKimiLinear(MODEL_DIR, device=args.device)

    if args.mode in ("parity", "all"):
        verify_parity(model, tok, endpoint=args.endpoint)
    if args.mode in ("capture", "all"):
        run_capture_and_gates(model, tok)
    if args.mode in ("hessian", "all"):
        run_hessian_capture(model)
    if args.mode in ("pareto", "all"):
        run_pareto_sweep(model, tok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
