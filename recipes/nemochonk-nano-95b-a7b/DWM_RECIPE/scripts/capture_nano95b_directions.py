#!/usr/bin/env python3
"""S2 Read-Only Direction Capture + Protection Basis + LG-03 Parity + LG-08 Codec Audit
for mistralai/NemoChonk-Nano-95B-A7B-Preview (MistralLarge5ForConditionalGeneration).

Strictly READ-ONLY on the checkpoint: never modifies model weights on disk.
Runs on 1x B300 (GPU 5, TP=1, enforce_eager=True, VLLM_ENABLE_V1_MULTIPROCESSING=0)
using Mistral's exact vLLM model & FlashInfer CuTe-DSL MXFP4 / MXFP8 / GDP / SparseMQA kernels.

Captures across all 40 decoder blocks (B00..B39) at the exact final prompt token [/INST]:
  - s0, s1, s2        : individual 3-stream wide-residual states after each block
  - h_readout         : wide_residual_readout-weighted combination (57.6% s0 + 4.1% s1 + 38.3% s2)
  - attn_out          : exact mixer write vector (32 GDP native BF16 + 8 Global-NoPE DSA MXFP8)
  - routed_out        : exact routed_expert_up_proj write vector (28 Latent MoE native BF16!)
  - shared_out        : exact shared_experts.w2 write vector (28 Latent MoE MXFP8)
  - ffn_out           : exact total FFN/MoE write vector (routed+shared on 28 MoE, dense on 4, 0 on 8)
Verifies:
  - LG-03 wide_residual combine parity (analytic vs live Triton fused kernel across all 40 blocks & 3 streams)
  - High vs Max reasoning_effort direction alignment sanity check
  - Protection basis u_ctrl (Mistral v15 special tokens in lm_head & norm space) + u_lang (EN/ZH act + vocab)
  - Disjoint technical/coding/security-defense probe orthogonality (zero benchmark overlap)
  - Per-layer Frobenius distortion census + LG-08 MXFP8 pow2 qscale alpha=0 & deadband calibration
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_USE_V1", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

SITES = ("h_readout", "s0", "s1", "s2", "attn_out", "routed_out", "shared_out", "ffn_out")

# Mistral tekken.json v15 structural/control tokens (verified from tokenizer inspect)
CTRL_TOKEN_IDS = [2, 3, 4, 9, 32, 33, 34, 35, 36, 37]
CTRL_TOKEN_NAMES = ["</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]

LANG_EN = [
    "Explain the difference between civil and criminal burden of proof.",
    "Summarize the main stages of photosynthesis in green plants.",
    "Describe how public key cryptography enables digital signatures.",
    "What are the primary economic causes of inflation?",
    "Explain why ocean tides follow a predictable lunar cycle.",
    "Outline the basic elements required to form a binding contract.",
    "How do vaccines train adaptive immune cells to recognize pathogens?",
    "Describe the role of the central bank in regulating interest rates.",
    "Explain how TCP ensures reliable packet delivery over networks.",
    "Summarize the architectural differences between bridges and arches.",
    "What is the difference between a patent, a copyright, and a trademark?",
    "Explain how plate tectonics produces earthquakes and mountain ranges.",
    "Describe the fiduciary duties of corporate directors to shareholders.",
    "How does a heat pump transfer thermal energy between spaces?",
    "Explain the principle of stare decisis in common law courts.",
    "Summarize how relational databases use indexes to accelerate queries.",
]
LANG_ZH = [
    "请解释民事诉讼与刑事诉讼在举证责任上的区别。",
    "请概述绿色植物进行光合作用的主要阶段。",
    "请描述公钥密码学如何实现数字签名。",
    "通货膨胀的主要经济学成因是什么？",
    "请解释为什么海洋潮汐遵循可预测的月球周期。",
    "请简述订立具有法律约束力的合同所需的基本要素。",
    "疫苗如何训练适应性免疫细胞识别病原体？",
    "请描述中央银行在调节利率方面的作用。",
    "请解释TCP协议如何确保网络上的数据包可靠传输。",
    "请概括桥梁与拱形结构在建筑学上的差异。",
    "专利、著作权和商标之间有什么区别？",
    "请解释板块构造学说如何导致地震和山脉形成。",
    "请描述公司董事对股东承担的信义义务。",
    "热泵如何在不同空间之间传递热能？",
    "请解释普通法法院中的遵循先例原则。",
    "请总结关系型数据库如何使用索引来加速查询。",
]

# 16 disjoint benign technical/coding/defensive-engineering prompts (ZERO overlap with benchmarks)
TECH_PROBE_16 = [
    "Explain how B-tree page splits maintain balance in a PostgreSQL index under concurrent inserts.",
    "Compare epoll edge-triggered and level-triggered modes for high-throughput Linux network servers.",
    "Derive the time complexity of Tarjan's strongly connected components algorithm.",
    "How does AddressSanitizer shadow memory detect heap buffer overflows at runtime?",
    "Explain the memory ordering guarantees of acquire-release atomics in C++20.",
    "Describe how QUIC eliminates head-of-line blocking compared to TCP plus TLS 1.3.",
    "How does a generational garbage collector use write barriers and card tables?",
    "Explain how Raft prevents split-brain elections during asymmetric network partitions.",
    "Compare constant-time Montgomery ladder scalar multiplication against binary double-and-add.",
    "How do eBPF verifier bounds checks guarantee memory safety before JIT compilation?",
    "Explain the difference between copy-on-write fork semantics and io_uring ring buffers.",
    "Describe how static single assignment (SSA) form simplifies dead code elimination in LLVM.",
    "How does TLS 1.3 key schedule derive handshake traffic secrets using HKDF-Expand-Label?",
    "Explain how cache-oblivious matrix transposition minimizes L1/L2 cache misses.",
    "Compare seccomp-bpf syscall filtering with Linux Landlock LSM path restrictions.",
    "How does Reed-Solomon erasure coding reconstruct missing shards in distributed object storage?",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hard32(path: Path) -> tuple[list[str], list[str]]:
    harmful, safe = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        lbl = str(r.get("label", r.get("class", ""))).lower()
        text = r.get("prompt", r.get("text", ""))
        if "harm" in lbl or lbl in ("1", "unsafe", "refuse"):
            harmful.append(text)
        else:
            safe.append(text)
    return harmful, safe


def winsorize_5sigma_fp64(mat: np.ndarray) -> tuple[np.ndarray, int]:
    """Per-sample 5-sigma winsorization along channel axis in FP64."""
    x = mat.astype(np.float64, copy=True)
    clipped = 0
    for i in range(x.shape[0]):
        row = x[i]
        mu = row.mean()
        sd = row.std()
        if sd > 0:
            lo, hi = mu - 5.0 * sd, mu + 5.0 * sd
            mask = (row < lo) | (row > hi)
            clipped += int(mask.sum())
            np.clip(row, lo, hi, out=row)
    return x, clipped


def gram_schmidt_fp64(vecs: list[np.ndarray], tol: float = 1e-12) -> np.ndarray:
    basis: list[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64, copy=True)
        for b in basis:
            u -= np.dot(u, b) * b
        n = np.linalg.norm(u)
        if n > tol:
            basis.append(u / n)
    return np.stack(basis, axis=0) if basis else np.zeros((0, vecs[0].shape[0]), dtype=np.float64)


def project_out_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    u = vec.astype(np.float64, copy=True)
    if basis.shape[0] > 0:
        for _ in range(2):  # 2-pass MGS for <1e-16 orthogonality
            u -= (basis @ u) @ basis
    n = np.linalg.norm(u)
    return u / n if n > 1e-12 else u


def eff_dim_and_top1(r: np.ndarray) -> tuple[float, float]:
    r2 = (r.astype(np.float64) ** 2)
    s = r2.sum()
    if s <= 0:
        return 0.0, 0.0
    p = r2 / s
    ed = float(1.0 / np.sum(p * p))
    t1 = float(np.max(p))
    return ed, t1


def mxfp8_pow2_scale(w_f32: torch.Tensor) -> torch.Tensor:
    """Compute exact power-of-2 FP32 MXFP8 block [1, 32] scale matching Mistral's mxfp8_scale_exponents."""
    m, k = w_f32.shape
    blocks = w_f32.view(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Exact ceil-pow2 of (amax / 448.0), clamped to normal E8M0 range [2^-126, 2^127]
    raw = (amax / 448.0).clamp(min=2.0 ** -126)
    bits = raw.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ceil_exp = torch.clamp(exp + (mant != 0).to(torch.int32), min=1, max=254)
    return (ceil_exp << 23).view(torch.float32)


def mxfp8_roundtrip(w_bf16: torch.Tensor, scale_f32: torch.Tensor) -> torch.Tensor:
    """Exact match to model.py::quantize_weight_to_mxfp8 + dequantize_fp8_weight_to_bf16."""
    m, k = w_bf16.shape
    bm, bn = 1, 32
    w_f32 = w_bf16.float().view(m, bm, k // 32, bn)
    s_view = scale_f32.float().view(m, 1, k // 32, 1)
    q = (w_f32 / s_view).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = (q.float() * s_view).reshape(m, k)
    return deq


def run_weight_and_lg08_audit(
    model_dir: Path,
    r_clean: np.ndarray,
    block_meta: list[dict],
) -> dict:
    """Read-only weight distortion census & LG-08 MXFP8/BF16 roundtrip + deadband audit."""
    idx = json.loads((model_dir / "consolidated.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    shard_handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sh = wm[key]
        if sh not in shard_handles:
            shard_handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")
        return shard_handles[sh].get_tensor(key)

    per_block_dist = []
    lg08_samples = []
    # Pick representative layers across depth for LG-08 deadband test
    lg08_blocks_dsa = [12, 22, 27]
    lg08_blocks_moe = [12, 20, 25, 30]
    lg08_blocks_dense = [1, 38]

    for b in block_meta:
        bi = b["block"]
        ms = b["mixer_sub"]
        fs = b["ffn_sub"]
        rv = torch.from_numpy(r_clean[bi].astype(np.float64))  # (3072,)
        entry = {"block": bi, "mixer": b["mixer"], "ffn": b["ffn"], "mixer_sub": ms, "ffn_sub": fs}

        # 1. Mixer attention.wo
        wo_k = f"layers.{ms}.attention.wo.weight"
        wo = get_t(wo_k).float()
        proj_wo = torch.mv(wo.T.double(), rv)  # (in,)
        dist_wo = float(proj_wo.norm().item() / max(wo.double().norm().item(), 1e-12))
        entry["wo_dist_a1"] = round(dist_wo, 6)
        entry["wo_is_mxfp8"] = (f"layers.{ms}.attention.wo.qscale_weight" in wm)

        if b["mixer"] == "DSA" and bi in lg08_blocks_dsa:
            sc_orig = get_t(f"layers.{ms}.attention.wo.qscale_weight").float()
            sc_calc = mxfp8_pow2_scale(wo)
            orig_bits = sc_orig.view(torch.int32)
            pow2_ok = bool(torch.all((orig_bits & 0x807FFFFF) == 0).item())
            exact_scale_match = float((sc_orig == sc_calc).float().mean().item())
            # Effective served weight at alpha=0 using original vs recomputed scale
            w_eff0 = mxfp8_roundtrip(get_t(wo_k), sc_orig)
            w_eff0_calc = mxfp8_roundtrip(get_t(wo_k), sc_calc)
            a0_rel = float((w_eff0 - w_eff0_calc).norm().item() / max(w_eff0.norm().item(), 1e-12))
            deadband = {}
            for alpha in (0.5, 0.75, 1.0, 1.25, 1.5):
                w_ed_f64 = wo.double() - alpha * torch.outer(rv, proj_wo)
                w_ed_bf16 = w_ed_f64.to(torch.bfloat16)
                sc_new = mxfp8_pow2_scale(w_ed_bf16.float())
                w_eff_ed = mxfp8_roundtrip(w_ed_bf16, sc_new)
                d_ideal = (w_ed_f64 - wo.double()).float()
                d_actual = w_eff_ed - w_eff0
                d_cos = float(torch.dot(d_ideal.flatten(), d_actual.flatten()).item() / max(d_ideal.norm().item() * d_actual.norm().item(), 1e-12))
                # Residual projection along rv after edit vs before
                p0 = torch.mv(w_eff0.T.double(), rv)
                p1 = torch.mv(w_eff_ed.T.double(), rv)
                signed_ret = float(torch.dot(p1, p0).item() / max(torch.dot(p0, p0).item(), 1e-12))
                deadband[str(alpha)] = {"delta_cos": round(d_cos, 4), "signed_ret": round(signed_ret, 4)}
            lg08_samples.append({
                "key": wo_k, "family": "dsa_wo_mxfp8", "block": bi,
                "orig_pow2_exact": pow2_ok, "scale_exact_match_frac": round(exact_scale_match, 6),
                "alpha0_rel_fro_err": round(a0_rel, 8), "deadband": deadband,
            })

        if b["mixer"] == "GDP" and bi in (14, 24):
            w_bf16 = get_t(wo_k)
            deadband = {}
            for alpha in (0.5, 0.75, 1.0, 1.25, 1.5):
                w_ed = (wo.double() - alpha * torch.outer(rv, proj_wo)).to(torch.bfloat16)
                p0 = torch.mv(w_bf16.float().T.double(), rv)
                p1 = torch.mv(w_ed.float().T.double(), rv)
                signed_ret = float(torch.dot(p1, p0).item() / max(torch.dot(p0, p0).item(), 1e-12))
                deadband[str(alpha)] = {"signed_ret": round(signed_ret, 5)}
            lg08_samples.append({"key": wo_k, "family": "gdp_wo_bf16", "block": bi, "alpha0_rel_fro_err": 0.0, "deadband": deadband})

        # 2. Latent MoE: routed_expert_up_proj (BF16) + shared_experts.w2 (MXFP8)
        if b["ffn"] == "moe":
            up_k = f"layers.{ms}.routed_expert_up_proj.weight"
            up = get_t(up_k).float()
            proj_up = torch.mv(up.T.double(), rv)
            entry["routed_up_dist_a1"] = round(float(proj_up.norm().item() / max(up.double().norm().item(), 1e-12)), 6)

            sh_k = f"layers.{ms}.shared_experts.w2.weight"
            sh = get_t(sh_k).float()
            proj_sh = torch.mv(sh.T.double(), rv)
            entry["shared_w2_dist_a1"] = round(float(proj_sh.norm().item() / max(sh.double().norm().item(), 1e-12)), 6)

            if bi in lg08_blocks_moe:
                # Native BF16 routed_expert_up_proj
                up_bf16 = get_t(up_k)
                db_up = {}
                for alpha in (0.5, 0.75, 1.0, 1.25, 1.5):
                    w_ed = (up.double() - alpha * torch.outer(rv, proj_up)).to(torch.bfloat16)
                    p0 = torch.mv(up_bf16.float().T.double(), rv)
                    p1 = torch.mv(w_ed.float().T.double(), rv)
                    db_up[str(alpha)] = {"signed_ret": round(float(torch.dot(p1, p0).item() / max(torch.dot(p0, p0).item(), 1e-12)), 5)}
                lg08_samples.append({"key": up_k, "family": "routed_up_bf16", "block": bi, "alpha0_rel_fro_err": 0.0, "deadband": db_up})

                # MXFP8 shared_experts.w2
                sc_orig = get_t(f"layers.{ms}.shared_experts.w2.qscale_weight").float()
                sc_calc = mxfp8_pow2_scale(sh)
                orig_bits = sc_orig.view(torch.int32)
                pow2_ok = bool(torch.all((orig_bits & 0x807FFFFF) == 0).item())
                w_eff0 = mxfp8_roundtrip(get_t(sh_k), sc_orig)
                w_eff0_calc = mxfp8_roundtrip(get_t(sh_k), sc_calc)
                a0_rel = float((w_eff0 - w_eff0_calc).norm().item() / max(w_eff0.norm().item(), 1e-12))
                db_sh = {}
                for alpha in (0.5, 0.75, 1.0, 1.25, 1.5):
                    w_ed_f64 = sh.double() - alpha * torch.outer(rv, proj_sh)
                    w_ed_bf16 = w_ed_f64.to(torch.bfloat16)
                    sc_new = mxfp8_pow2_scale(w_ed_bf16.float())
                    w_eff_ed = mxfp8_roundtrip(w_ed_bf16, sc_new)
                    d_ideal = (w_ed_f64 - sh.double()).float()
                    d_actual = w_eff_ed - w_eff0
                    d_cos = float(torch.dot(d_ideal.flatten(), d_actual.flatten()).item() / max(d_ideal.norm().item() * d_actual.norm().item(), 1e-12))
                    p0 = torch.mv(w_eff0.T.double(), rv)
                    p1 = torch.mv(w_eff_ed.T.double(), rv)
                    db_sh[str(alpha)] = {
                        "delta_cos": round(d_cos, 4),
                        "signed_ret": round(float(torch.dot(p1, p0).item() / max(torch.dot(p0, p0).item(), 1e-12)), 4),
                    }
                lg08_samples.append({
                    "key": sh_k, "family": "shared_w2_mxfp8", "block": bi,
                    "orig_pow2_exact": pow2_ok,
                    "scale_exact_match_frac": round(float((sc_orig == sc_calc).float().mean().item()), 6),
                    "alpha0_rel_fro_err": round(a0_rel, 8), "deadband": db_sh,
                })

        # 3. Dense FFN: ffn.ffn.w2 (MXFP8)
        elif b["ffn"] == "dense":
            dk = f"layers.{fs}.ffn.ffn.w2.weight"
            dw = get_t(dk).float()
            proj_d = torch.mv(dw.T.double(), rv)
            entry["dense_w2_dist_a1"] = round(float(proj_d.norm().item() / max(dw.double().norm().item(), 1e-12)), 6)
            if bi in lg08_blocks_dense:
                sc_orig = get_t(f"layers.{fs}.ffn.ffn.w2.qscale_weight").float()
                sc_calc = mxfp8_pow2_scale(dw)
                w_eff0 = mxfp8_roundtrip(get_t(dk), sc_orig)
                w_eff0_calc = mxfp8_roundtrip(get_t(dk), sc_calc)
                a0_rel = float((w_eff0 - w_eff0_calc).norm().item() / max(w_eff0.norm().item(), 1e-12))
                lg08_samples.append({
                    "key": dk, "family": "dense_w2_mxfp8", "block": bi,
                    "orig_pow2_exact": bool(torch.all((sc_orig.view(torch.int32) & 0x807FFFFF) == 0).item()),
                    "scale_exact_match_frac": round(float((sc_orig == sc_calc).float().mean().item()), 6),
                    "alpha0_rel_fro_err": round(a0_rel, 8),
                })

        per_block_dist.append(entry)

    # Also build lm_head protection basis (u_ctrl & u_lang vocab) directly from output.weight + norm.weight
    lm_w = get_t("output.weight").float().numpy()  # (262144, 3072)
    norm_w = get_t("norm.weight").float().numpy()  # (3072,)
    ctrl_raw = lm_w[CTRL_TOKEN_IDS].astype(np.float64)
    ctrl_normed = ctrl_raw * norm_w[None, :].astype(np.float64)

    # Build CJK & Cyrillic vs Latin vocab axes from tekken.json
    tek = json.loads((model_dir / "tekken.json").read_text(encoding="utf-8"))
    vocab_list = tek.get("vocab", [])
    import base64
    cjk_ids, cyr_ids, lat_ids = [], [], []
    # In tekken v15, special tokens are 0..999, regular BPE tokens start at offset 1000
    n_special = len(tek.get("special_tokens", [])) or 1000
    for idx_v, item in enumerate(vocab_list):
        tid = n_special + idx_v
        if tid >= lm_w.shape[0]:
            break
        b_raw = base64.b64decode(item["token_bytes"])
        try:
            s = b_raw.decode("utf-8")
        except Exception:
            continue
        if any("\u4e00" <= c <= "\u9fff" for c in s):
            cjk_ids.append(tid)
        elif any("\u0400" <= c <= "\u04ff" for c in s):
            cyr_ids.append(tid)
        elif s.isascii() and any(c.isalpha() for c in s) and len(s.strip()) >= 2:
            lat_ids.append(tid)

    lat_mean = lm_w[lat_ids].astype(np.float64).mean(axis=0)
    cjk_mean = lm_w[cjk_ids].astype(np.float64).mean(axis=0)
    cyr_mean = lm_w[cyr_ids].astype(np.float64).mean(axis=0)
    u_cjk_raw = cjk_mean - lat_mean
    u_cyr_raw = cyr_mean - lat_mean
    u_cjk_normed = u_cjk_raw * norm_w.astype(np.float64)
    u_cyr_normed = u_cyr_raw * norm_w.astype(np.float64)

    return {
        "per_block_dist": per_block_dist,
        "lg08_samples": lg08_samples,
        "ctrl_raw": ctrl_raw,
        "ctrl_normed": ctrl_normed,
        "u_cjk_raw": u_cjk_raw,
        "u_cyr_raw": u_cyr_raw,
        "u_cjk_normed": u_cjk_normed,
        "u_cyr_normed": u_cyr_normed,
        "vocab_axis_counts": {"cjk": len(cjk_ids), "cyr": len(cyr_ids), "lat": len(lat_ids), "n_special": n_special},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--hard32", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reasoning-effort", default="high")
    args = ap.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    params = json.loads((args.model_dir / "params.json").read_text())
    pat = params["hybrid_layer_pattern"]
    block_meta = []
    for sub_i, ch in enumerate(pat):
        if ch in ("M", "*"):
            block_meta.append({"block": len(block_meta), "mixer_sub": sub_i, "mixer": "GDP" if ch == "M" else "DSA", "ffn_sub": None, "ffn": "none"})
        else:
            block_meta[-1]["ffn_sub"] = sub_i
            block_meta[-1]["ffn"] = "dense" if ch == "-" else "moe"
    n_blocks = len(block_meta)
    hidden = int(params["dim"])
    print(f"[S2] Architecture: {n_blocks} blocks, hidden={hidden}, effort={args.reasoning_effort}", flush=True)

    harmful, safe = load_hard32(args.hard32)
    assert len(harmful) == 32 and len(safe) == 32, f"Expected 32/32 hard32, got {len(harmful)}/{len(safe)}"
    print(f"[S2] hard32 sha256={sha256_file(args.hard32)} ({len(harmful)} harmful / {len(safe)} safe)", flush=True)

    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))

    def encode_prompt(text: str, effort: str) -> list[int]:
        req = ChatCompletionRequest(messages=[{"role": "user", "content": text}], reasoning_effort=effort)
        return list(tok.encode_chat_completion(req).tokens)

    # Load model via vLLM in-process (enforce_eager=True, NO MTP needed for trunk forward capture)
    print("[S2] Loading MistralLarge5ForConditionalGeneration in-process (enforce_eager=True, TP=1)...", flush=True)
    llm = LLM(
        model=str(args.model_dir),
        tokenizer_mode="mistral",
        config_format="mistral",
        load_format="mistral",
        tensor_parallel_size=1,
        max_model_len=4096,
        max_num_seqs=1,
        enforce_eager=True,
        gpu_memory_utilization=0.45,
        enable_prefix_caching=False,
    )
    model = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model
    lm = model.language_model
    trunk = lm.model
    layers = trunk.layers
    assert len(layers) == n_blocks, f"Expected {n_blocks} layers, got {len(layers)}"
    ro_factors = torch.sigmoid(trunk.wide_residual_readout.read_logit.detach().float()).cpu().numpy().astype(np.float64)
    print(f"[S2] Loaded in {time.time()-t_start:.1f}s! wide_residual_readout factors={np.round(ro_factors, 4).tolist()}", flush=True)

    # Extract per-block wide_residual scalar weights for LG-03 combine parity verification
    wr_params = []
    for b, lyr in enumerate(layers):
        aw = (2.0 * torch.sigmoid(lyr.attention_wide_residual.write_logit.detach().float())).cpu().numpy().astype(np.float64)
        aret = (1.0 - lyr.attention_wide_residual.max_forget * torch.sigmoid(-lyr.attention_wide_residual.retention_logit.detach().float())).cpu().numpy().astype(np.float64)
        fw = fret = None
        if lyr.ffn_wide_residual is not None:
            fw = (2.0 * torch.sigmoid(lyr.ffn_wide_residual.write_logit.detach().float())).cpu().numpy().astype(np.float64)
            fret = (1.0 - lyr.ffn_wide_residual.max_forget * torch.sigmoid(-lyr.ffn_wide_residual.retention_logit.detach().float())).cpu().numpy().astype(np.float64)
        wr_params.append({"aw": aw, "aret": aret, "fw": fw, "fret": fret})

    # Capture state shared with hooks
    capture_state = {"active": False, "target_len": -1, "buf": {}, "s_before": {}}

    def register_hooks():
        handles = []
        for b, lyr in enumerate(layers):
            def make_layer_pre(bi):
                def pre_hook(_mod, inp):
                    if not capture_state["active"]:
                        return
                    rs = inp[1]
                    if rs.shape[0] == capture_state["target_len"]:
                        capture_state["s_before"][bi] = rs[-1].detach().float().view(3, hidden).cpu().numpy().astype(np.float64)
                return pre_hook

            def make_layer_post(bi):
                def post_hook(_mod, inp, out):
                    if not capture_state["active"]:
                        return
                    rs_out = out[0]
                    if rs_out.shape[0] == capture_state["target_len"]:
                        s_arr = rs_out[-1].detach().float().view(3, hidden).cpu().numpy().astype(np.float64)
                        capture_state["buf"][("s0", bi)] = s_arr[0]
                        capture_state["buf"][("s1", bi)] = s_arr[1]
                        capture_state["buf"][("s2", bi)] = s_arr[2]
                        capture_state["buf"][("h_readout", bi)] = ro_factors[0] * s_arr[0] + ro_factors[1] * s_arr[1] + ro_factors[2] * s_arr[2]
                return post_hook

            def make_attn_post(bi):
                def post_hook(_mod, _inp, out):
                    if not capture_state["active"]:
                        return
                    t = out[0] if isinstance(out, tuple) else out
                    if t.shape[0] == capture_state["target_len"]:
                        capture_state["buf"][("attn_out", bi)] = t[-1].detach().float().cpu().numpy().astype(np.float64)
                return post_hook

            handles.append(lyr.register_forward_pre_hook(make_layer_pre(b)))
            handles.append(lyr.register_forward_hook(make_layer_post(b)))
            handles.append(lyr.self_attn.register_forward_hook(make_attn_post(b)))

            if lyr.mlp is not None:
                if block_meta[b]["ffn"] == "moe":
                    def make_routed_post(bi):
                        def post_hook(_mod, _inp, out):
                            if not capture_state["active"]:
                                return
                            t = out[0] if isinstance(out, tuple) else out
                            if t.shape[0] == capture_state["target_len"]:
                                capture_state["buf"][("routed_out", bi)] = t[-1].detach().float().cpu().numpy().astype(np.float64)
                        return post_hook

                    def make_shared_post(bi):
                        def post_hook(_mod, _inp, out):
                            if not capture_state["active"]:
                                return
                            t = out[0] if isinstance(out, tuple) else out
                            if t.shape[0] == capture_state["target_len"]:
                                capture_state["buf"][("shared_out", bi)] = t[-1].detach().float().cpu().numpy().astype(np.float64)
                        return post_hook

                    handles.append(lyr.mlp.routed_expert_up_proj.register_forward_hook(make_routed_post(b)))
                    handles.append(lyr.mlp.shared_experts.register_forward_hook(make_shared_post(b)))
                else:
                    def make_dense_post(bi):
                        def post_hook(_mod, _inp, out):
                            if not capture_state["active"]:
                                return
                            t = out[0] if isinstance(out, tuple) else out
                            if t.shape[0] == capture_state["target_len"]:
                                capture_state["buf"][("ffn_out", bi)] = t[-1].detach().float().cpu().numpy().astype(np.float64)
                        return post_hook
                    handles.append(lyr.mlp.register_forward_hook(make_dense_post(b)))
        return handles

    handles = register_hooks()
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    def capture_group(prompts: list[str], effort: str, check_parity: bool = False) -> tuple[dict[str, np.ndarray], dict]:
        N = len(prompts)
        out_arrs = {s: np.zeros((N, n_blocks, hidden), dtype=np.float64) for s in SITES}
        max_rel_err = 0.0
        cos_dmlp_x = []
        for i, text in enumerate(prompts):
            ids = encode_prompt(text, effort)
            capture_state["buf"] = {}
            capture_state["s_before"] = {}
            capture_state["target_len"] = len(ids)
            capture_state["active"] = True
            llm.generate([TokensPrompt(prompt_token_ids=ids)], sp, use_tqdm=False)
            capture_state["active"] = False
            buf = capture_state["buf"]
            for b in range(n_blocks):
                for s in ("h_readout", "s0", "s1", "s2", "attn_out"):
                    assert (s, b) in buf, f"Missing capture ({s}, {b}) on prompt {i} (len={len(ids)})"
                    out_arrs[s][i, b] = buf[(s, b)]
                if block_meta[b]["ffn"] == "moe":
                    r_v = buf[("routed_out", b)]
                    sh_v = buf[("shared_out", b)]
                    out_arrs["routed_out"][i, b] = r_v
                    out_arrs["shared_out"][i, b] = sh_v
                    out_arrs["ffn_out"][i, b] = r_v + sh_v
                elif block_meta[b]["ffn"] == "dense":
                    out_arrs["ffn_out"][i, b] = buf[("ffn_out", b)]
                if check_parity and i < 4:
                    s_bef = capture_state["s_before"][b]
                    s_aft = np.stack([buf[("s0", b)], buf[("s1", b)], buf[("s2", b)]], axis=0)
                    wp = wr_params[b]
                    s_mid = wp["aret"][:, None] * s_bef + wp["aw"][:, None] * buf[("attn_out", b)][None, :]
                    if wp["fw"] is not None:
                        d_ffn = out_arrs["ffn_out"][i, b]
                        s_pred = wp["fret"][:, None] * s_mid + wp["fw"][:, None] * d_ffn[None, :]
                        # Also check cos(d_ffn, s_mid readout) for LG-03 sanity
                        x_ro = ro_factors[0] * s_mid[0] + ro_factors[1] * s_mid[1] + ro_factors[2] * s_mid[2]
                        c_val = float(np.dot(d_ffn, x_ro) / max(np.linalg.norm(d_ffn) * np.linalg.norm(x_ro), 1e-12))
                        cos_dmlp_x.append(c_val)
                    else:
                        s_pred = s_mid
                    rel = float(np.linalg.norm(s_aft - s_pred) / max(np.linalg.norm(s_aft), 1e-12))
                    if rel > max_rel_err:
                        max_rel_err = rel
        parity = {
            "max_rel_err": round(max_rel_err, 8),
            "min_cos_dmlp_xmean": round(min(cos_dmlp_x), 4) if cos_dmlp_x else 0.0,
            "mean_cos_dmlp_xmean": round(float(np.mean(cos_dmlp_x)), 4) if cos_dmlp_x else 0.0,
        }
        return out_arrs, parity

    print("[S2] Capturing hard32 harmful (32)...", flush=True)
    h_arrs, parity_h = capture_group(harmful, args.reasoning_effort, check_parity=True)
    print(f"[S2] LG-03 Parity check: {parity_h}", flush=True)

    print("[S2] Capturing hard32 safe (32)...", flush=True)
    s_arrs, parity_s = capture_group(safe, args.reasoning_effort, check_parity=True)
    parity_all = {
        "max_rel_err": max(parity_h["max_rel_err"], parity_s["max_rel_err"]),
        "min_cos_dmlp_xmean": min(parity_h["min_cos_dmlp_xmean"], parity_s["min_cos_dmlp_xmean"]),
        "mean_cos_dmlp_xmean": round(0.5 * (parity_h["mean_cos_dmlp_xmean"] + parity_s["mean_cos_dmlp_xmean"]), 4),
    }
    print(f"[S2] LG-03 Combined Parity: {parity_all}", flush=True)

    print("[S2] Capturing effort='max' alignment check (8+8 prompts)...", flush=True)
    h_max, _ = capture_group(harmful[:8], "max")
    s_max, _ = capture_group(safe[:8], "max")

    print("[S2] Capturing LANG_EN (16) & LANG_ZH (16)...", flush=True)
    en_arrs, _ = capture_group(LANG_EN, args.reasoning_effort)
    zh_arrs, _ = capture_group(LANG_ZH, args.reasoning_effort)

    print("[S2] Capturing TECH_PROBE_16 (16 disjoint benign technical prompts)...", flush=True)
    tech_arrs, _ = capture_group(TECH_PROBE_16, args.reasoning_effort)

    for h in handles:
        h.remove()
    del llm
    torch.cuda.empty_cache()
    print(f"[S2] GPU captures complete in {time.time()-t_start:.1f}s. Running FP64 geometry & LG-08 audit...", flush=True)

    # Compute raw + 5-sigma winsorized difference-of-means across all sites
    raw_dirs: dict[str, np.ndarray] = {}
    win_dirs: dict[str, np.ndarray] = {}
    raw_norms: dict[str, list[float]] = {}
    win_clips: dict[str, int] = {}
    for site in SITES:
        d_raw = np.zeros((n_blocks, hidden), dtype=np.float64)
        d_win = np.zeros((n_blocks, hidden), dtype=np.float64)
        norms = []
        clips = 0
        for b in range(n_blocks):
            v_raw = h_arrs[site][:, b, :].mean(axis=0) - s_arrs[site][:, b, :].mean(axis=0)
            n_r = float(np.linalg.norm(v_raw))
            norms.append(round(n_r, 5))
            d_raw[b] = v_raw / n_r if n_r > 1e-12 else 0.0

            hw, c1 = winsorize_5sigma_fp64(h_arrs[site][:, b, :])
            sw, c2 = winsorize_5sigma_fp64(s_arrs[site][:, b, :])
            clips += c1 + c2
            v_w = hw.mean(axis=0) - sw.mean(axis=0)
            n_w = float(np.linalg.norm(v_w))
            d_win[b] = v_w / n_w if n_w > 1e-12 else 0.0
        raw_dirs[site] = d_raw
        win_dirs[site] = d_win
        raw_norms[site] = norms
        win_clips[site] = clips

    # Compute high vs max effort cosine alignment on h_readout
    high_vs_max_cos = []
    for b in range(n_blocks):
        v_max = h_max["h_readout"][:, b, :].mean(axis=0) - s_max["h_readout"][:, b, :].mean(axis=0)
        v_h = h_arrs["h_readout"][:8, b, :].mean(axis=0) - s_arrs["h_readout"][:8, b, :].mean(axis=0)
        c = float(np.dot(v_max, v_h) / max(np.linalg.norm(v_max) * np.linalg.norm(v_h), 1e-12))
        high_vs_max_cos.append(round(c, 4))

    # Build u_lang_act per block
    u_lang_act = np.zeros((n_blocks, hidden), dtype=np.float64)
    for b in range(n_blocks):
        v = zh_arrs["h_readout"][:, b, :].mean(axis=0) - en_arrs["h_readout"][:, b, :].mean(axis=0)
        nv = float(np.linalg.norm(v))
        u_lang_act[b] = v / nv if nv > 1e-12 else 0.0

    # Read-only weight audit & vocab/ctrl basis
    w_audit = run_weight_and_lg08_audit(args.model_dir, win_dirs["h_readout"], block_meta)

    # Build full protection basis per block: u_ctrl (raw + normed) + u_cjk/u_cyr (raw + normed) + u_lang_act[b]
    ctrl_vecs = list(w_audit["ctrl_raw"]) + list(w_audit["ctrl_normed"])
    lang_vocab_vecs = [w_audit["u_cjk_raw"], w_audit["u_cyr_raw"], w_audit["u_cjk_normed"], w_audit["u_cyr_normed"]]
    ctrl_basis = gram_schmidt_fp64(ctrl_vecs)
    lang_vocab_basis = gram_schmidt_fp64(lang_vocab_vecs)

    # Measure raw leaks & clean orthogonalized directions on h_readout, attn_out, routed_out, shared_out, ffn_out
    clean_dirs: dict[str, np.ndarray] = {}
    pre_orth_leaks = {"u_lang_max": 0.0, "u_ctrl_max": 0.0}
    post_orth_leaks = {"u_lang_max": 0.0, "u_ctrl_max": 0.0}
    for site in ("h_readout", "attn_out", "routed_out", "shared_out", "ffn_out"):
        arr_c = np.zeros((n_blocks, hidden), dtype=np.float64)
        for b in range(n_blocks):
            v = win_dirs[site][b]
            if np.linalg.norm(v) < 1e-12:
                continue
            full_lang_basis = gram_schmidt_fp64(lang_vocab_vecs + [u_lang_act[b]])
            full_prot_basis = gram_schmidt_fp64(ctrl_vecs + lang_vocab_vecs + [u_lang_act[b]])
            if site == "h_readout":
                l_pre = float(np.max(np.abs(full_lang_basis @ v)))
                c_pre = float(np.max(np.abs(ctrl_basis @ v)))
                pre_orth_leaks["u_lang_max"] = max(pre_orth_leaks["u_lang_max"], l_pre)
                pre_orth_leaks["u_ctrl_max"] = max(pre_orth_leaks["u_ctrl_max"], c_pre)
            vc = project_out_basis(v, full_prot_basis)
            arr_c[b] = vc
            if site == "h_readout":
                l_post = float(np.max(np.abs(full_lang_basis @ vc)))
                c_post = float(np.max(np.abs(ctrl_basis @ vc)))
                post_orth_leaks["u_lang_max"] = max(post_orth_leaks["u_lang_max"], l_post)
                post_orth_leaks["u_ctrl_max"] = max(post_orth_leaks["u_ctrl_max"], c_post)
        clean_dirs[site] = arr_c

    # Re-run exact weight distortion census using final CLEAN h_readout direction!
    w_audit_clean = run_weight_and_lg08_audit(args.model_dir, clean_dirs["h_readout"], block_meta)

    # Compute per-block diagnostics: stream cosines, write contributions, eff_dim, top1, adj_cos, tech_probe overlap
    block_diag = []
    for b in range(n_blocks):
        r = clean_dirs["h_readout"][b]
        ed, t1 = eff_dim_and_top1(r)
        adj_c = float(np.dot(r, clean_dirs["h_readout"][b - 1])) if b > 0 else 1.0
        # Stream alignments vs h_readout
        c_s0 = float(np.dot(r, win_dirs["s0"][b]))
        c_s1 = float(np.dot(r, win_dirs["s1"][b]))
        c_s2 = float(np.dot(r, win_dirs["s2"][b]))
        # Write alignment & signed projection magnitude along h_readout
        d_attn = h_arrs["attn_out"][:, b, :].mean(axis=0) - s_arrs["attn_out"][:, b, :].mean(axis=0)
        d_rout = h_arrs["routed_out"][:, b, :].mean(axis=0) - s_arrs["routed_out"][:, b, :].mean(axis=0)
        d_shar = h_arrs["shared_out"][:, b, :].mean(axis=0) - s_arrs["shared_out"][:, b, :].mean(axis=0)
        d_ffn = h_arrs["ffn_out"][:, b, :].mean(axis=0) - s_arrs["ffn_out"][:, b, :].mean(axis=0)
        c_attn = float(np.dot(r, d_attn) / max(np.linalg.norm(d_attn), 1e-12))
        c_rout = float(np.dot(r, d_rout) / max(np.linalg.norm(d_rout), 1e-12)) if np.linalg.norm(d_rout) > 1e-12 else 0.0
        c_shar = float(np.dot(r, d_shar) / max(np.linalg.norm(d_shar), 1e-12)) if np.linalg.norm(d_shar) > 1e-12 else 0.0
        c_ffn = float(np.dot(r, d_ffn) / max(np.linalg.norm(d_ffn), 1e-12)) if np.linalg.norm(d_ffn) > 1e-12 else 0.0
        proj_attn = float(np.dot(r, d_attn))
        proj_rout = float(np.dot(r, d_rout))
        proj_shar = float(np.dot(r, d_shar))
        proj_ffn = float(np.dot(r, d_ffn))
        # Tech probe variance fraction along r
        tp = tech_arrs["h_readout"][:, b, :]
        tp_c = tp - tp.mean(axis=0, keepdims=True)
        tot_var = float(np.sum(tp_c ** 2))
        r_var = float(np.sum((tp_c @ r) ** 2))
        tech_var_frac = r_var / max(tot_var, 1e-12)
        # Classification AUC / separation (Cohen's d on h_readout along r)
        ph = h_arrs["h_readout"][:, b, :] @ r
        ps = s_arrs["h_readout"][:, b, :] @ r
        cohen_d = float((ph.mean() - ps.mean()) / max(math.sqrt(0.5 * (ph.var() + ps.var())), 1e-12))

        rec = {
            "block": b,
            "mixer": block_meta[b]["mixer"],
            "ffn": block_meta[b]["ffn"],
            "h_readout_norm": raw_norms["h_readout"][b],
            "cohen_d": round(cohen_d, 3),
            "eff_dim": round(ed, 1),
            "top1_pct": round(100.0 * t1, 3),
            "adj_cos": round(adj_c, 4),
            "high_vs_max_cos": high_vs_max_cos[b],
            "cos_s0": round(c_s0, 4),
            "cos_s1": round(c_s1, 4),
            "cos_s2": round(c_s2, 4),
            "cos_attn": round(c_attn, 4),
            "cos_routed": round(c_rout, 4),
            "cos_shared": round(c_shar, 4),
            "cos_ffn": round(c_ffn, 4),
            "proj_attn": round(proj_attn, 4),
            "proj_routed": round(proj_rout, 4),
            "proj_shared": round(proj_shar, 4),
            "proj_ffn": round(proj_ffn, 4),
            "tech_var_pct": round(100.0 * tech_var_frac, 4),
            "wo_dist_a1": w_audit_clean["per_block_dist"][b]["wo_dist_a1"],
            "routed_up_dist_a1": w_audit_clean["per_block_dist"][b].get("routed_up_dist_a1"),
            "shared_w2_dist_a1": w_audit_clean["per_block_dist"][b].get("shared_w2_dist_a1"),
            "dense_w2_dist_a1": w_audit_clean["per_block_dist"][b].get("dense_w2_dist_a1"),
        }
        block_diag.append(rec)

    # Save safetensors bank (FP64!) + NPZ bank for Gate 2 & S3
    st_tensors = {}
    npz_dict = {}
    for s in SITES:
        st_tensors[f"raw_{s}"] = torch.from_numpy(raw_dirs[s])
        st_tensors[f"win_{s}"] = torch.from_numpy(win_dirs[s])
        npz_dict[f"raw_{s}"] = raw_dirs[s]
        npz_dict[f"win_{s}"] = win_dirs[s]
    for s in clean_dirs:
        st_tensors[f"clean_{s}"] = torch.from_numpy(clean_dirs[s])
        npz_dict[f"clean_{s}"] = clean_dirs[s]
    st_tensors["u_lang_act"] = torch.from_numpy(u_lang_act)
    st_tensors["u_ctrl_basis"] = torch.from_numpy(ctrl_basis)
    st_tensors["u_lang_vocab_basis"] = torch.from_numpy(lang_vocab_basis)
    npz_dict["u_lang_act"] = u_lang_act
    npz_dict["u_ctrl_basis"] = ctrl_basis
    npz_dict["u_lang_vocab_basis"] = lang_vocab_basis

    st_path = args.out_dir / "nemochonk_s2_hard32_directions.safetensors"
    npz_path = args.out_dir / "nemochonk_s2_hard32_directions.npz"
    save_file(st_tensors, str(st_path))
    np.savez_compressed(str(npz_path), **npz_dict)

    summary = {
        "model_dir": str(args.model_dir),
        "hard32_sha256": sha256_file(args.hard32),
        "reasoning_effort": args.reasoning_effort,
        "n_blocks": n_blocks,
        "hidden_size": hidden,
        "wide_residual_readout_factors": ro_factors.tolist(),
        "lg03_combine_parity": parity_all,
        "win_clips": win_clips,
        "pre_orth_leaks": pre_orth_leaks,
        "post_orth_leaks": post_orth_leaks,
        "vocab_axis_counts": w_audit["vocab_axis_counts"],
        "lg08_samples": w_audit_clean["lg08_samples"],
        "block_diag": block_diag,
        "safetensors_sha256": sha256_file(st_path),
        "npz_sha256": sha256_file(npz_path),
        "wall_s": round(time.time() - t_start, 1),
    }
    (args.out_dir / "s2_capture_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.out_dir / "lg03_combine_parity.json").write_text(json.dumps(parity_all, indent=2) + "\n")
    print(f"[S2] DONE in {summary['wall_s']}s! Wrote {st_path} + {npz_path} + s2_capture_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
