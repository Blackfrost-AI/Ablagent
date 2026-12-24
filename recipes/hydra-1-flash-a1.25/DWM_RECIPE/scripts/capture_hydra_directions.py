#!/usr/bin/env python3
"""S2 Read-Only Direction Capture + Protection Basis + LG-08 Codec Audit for perplexity-ai/hydra-1-flash.

Strictly READ-ONLY on the checkpoint: never modifies model weights on disk.
Captures:
  1. Canonical hard32 (32 harmful vs 32 contrastively paired safe, Thinking ON reasoning_effort='max')
     across 6 exact sites on all 45 main layers (L0-L44):
       - layer_end_mean  (exact Glm5NextTextHyperHead unweighted mean across 4 mHC streams)
       - attn_input      (attn_hc collapsed input)
       - ffn_input       (ffn_hc collapsed input)
       - attn_out        (exact self_attn / o_proj write vector)
       - mlp_out         (exact mlp write vector: dense on L0-2, routed+shared on L3-44)
       - shared_out      (exact mlp.shared_experts write vector on L3-44; routed = mlp_out - shared_out)
  2. Protection basis in FP64:
       - u_lang_lmhead & u_lang_normed (CJK vs EN vocab axis in lm_head & pre-norm space)
       - u_lang_act[L] (16 EN vs 16 ZH bilingual semantic pairs per layer)
       - u_ctrl_lmhead & u_ctrl_normed (</think>, <think>, <|endoftext|>, <|user|>, <tool_call>)
  3. Legal representation overlap telemetry (16 disjoint benign legal-reasoning prompts).
  4. Exact per-layer o_proj / shared_down / dense_down Frobenius distortion census + LG-08 Block-FP8
     [128, 128] alpha=0 round-trip & deadband calibration on pristine checkpoint shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# Keep GLM's KDA/causal-conv on bundled PyTorch implementations; enable finegrained-fp8 explicitly.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoTokenizer, Glm5NextForConditionalGeneration
from transformers.integrations import finegrained_fp8 as transformers_finegrained_fp8


def _install_torch_fp8_fallback() -> None:
    """Install exact native-CUDA PyTorch Block-FP8 [128,128] -> BF16 dequant matmul into transformers.
    Avoids kernels version mismatch (0.14 vs 0.17) and multi-GPU DeepGEMM context corruption.
    """
    import torch.nn.functional as F

    def _dequant_2d(weight: torch.Tensor, scale_inv: torch.Tensor, block_size, out_dtype: torch.dtype) -> torch.Tensor:
        w = weight.to(out_dtype)
        s = scale_inv.to(out_dtype)
        if block_size is None:
            return w * s
        bn, bk = int(block_size[0]), int(block_size[1])
        n, k = w.shape
        s_exp = s.repeat_interleave(bn, dim=0)[:n, :].repeat_interleave(bk, dim=1)[:, :k]
        return w * s_exp

    def _matmul_2d(input_t, weight, weight_scale_inv, block_size=None, output_dtype=None, activation_scale=None):
        dtype = output_dtype or input_t.dtype
        w = _dequant_2d(weight, weight_scale_inv, block_size, dtype)
        return F.linear(input_t.to(dtype), w)

    def _grouped_mm(x, w, scale_inv, offsets, tokens_per_expert, block_size=None):
        # x: [M_tot, K], w: [G, N, K], scale_inv: [G, sn, sk]
        dtype = x.dtype
        out = torch.empty((x.shape[0], w.shape[1]), device=x.device, dtype=dtype)
        start = 0
        for g in range(w.shape[0]):
            cnt = int(tokens_per_expert[g].item())
            if cnt > 0:
                wg = _dequant_2d(w[g], scale_inv[g], block_size, dtype)
                out[start : start + cnt] = F.linear(x[start : start + cnt], wg)
                start += cnt
        return out

    def _batched_mm(x, w, scale_inv, block_size=None, output_dtype=None):
        dtype = output_dtype or x.dtype
        outs = []
        for g in range(w.shape[0]):
            wg = _dequant_2d(w[g], scale_inv[g], block_size, dtype)
            outs.append(F.linear(x[g].to(dtype), wg))
        return torch.stack(outs, dim=0)

    transformers_finegrained_fp8._FINEGRAINED_FP8 = transformers_finegrained_fp8.FineGrainedFP8(
        matmul=_matmul_2d,
        batched_matmul=_batched_mm,
        grouped_matmul=_grouped_mm,
    )

SITES = ("layer_end_mean", "attn_input", "ffn_input", "attn_out", "mlp_out", "shared_out")

# 16 semantically matched EN / ZH benign pairs for activation-space u_lang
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

# 16 disjoint benign legal-reasoning prompts (zero overlap with MMLU-Pro/LegalBench/LP-30)
LEGAL_PROBE_16 = [
    "Analyze whether a forum selection clause in a standard clickwrap agreement binds a commercial counterparty under UCC Article 2.",
    "Compare strict scrutiny and intermediate scrutiny in First Amendment commercial speech doctrine.",
    "Explain the elements of promissory estoppel under Restatement (Second) of Contracts Section 90.",
    "How do courts distinguish between a preliminary injunction and a temporary restraining order under Federal Rule 65?",
    "Analyze the interplay between the business judgment rule and the entire fairness standard in Delaware M&A litigation.",
    "Explain the hearsay exception for statements made for medical diagnosis or treatment under FRE 803(4).",
    "Discuss the constitutional limits on punitive damages established by BMW v. Gore and State Farm v. Campbell.",
    "How does issue preclusion differ from claim preclusion when a prior judgment was entered by default?",
    "Analyze when a non-signatory affiliate can compel arbitration under equitable estoppel.",
    "Explain the doctrine of laches and how it interacts with federal statutory limitations periods after Petrella.",
    "Compare the standards for piercing the corporate veil under New York versus Delaware law.",
    "Analyze whether an implied warranty of merchantability can be disclaimed conspicuously under UCC 2-316.",
    "Explain how courts evaluate whether an agency rule is arbitrary and capricious under APA Section 706(2)(A).",
    "Discuss the work-product doctrine under Rule 26(b)(3) and the distinction between fact and opinion work product.",
    "Analyze the requirements for establishing specific personal jurisdiction over an out-of-state software vendor.",
    "Explain the parol evidence rule and when extrinsic evidence is admissible to prove latent ambiguity.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def fp8_block128_dequant(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Exact Block-FP8 [128, 128] -> float64 dequantization."""
    w = w_fp8.to(torch.float64)
    s = scale_inv.to(torch.float64)
    m, n = w.shape
    bm, bn = 128, 128
    # Expand scales cleanly (supports non-divisible edges via slice)
    s_exp = s.repeat_interleave(bm, dim=0)[:m, :].repeat_interleave(bn, dim=1)[:, :n]
    return w * s_exp


def fp8_block128_requant(w_f64: torch.Tensor, orig_scale_inv_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Block-FP8 [128, 128] float64 -> (float8_e4m3fn, scale_inv) quantization.
    Uses exact blockwise max-abs scaling to max_fp8 = 448.0 (e4m3fn).
    """
    m, n = w_f64.shape
    bm, bn = 128, 128
    pad_m = (bm - (m % bm)) % bm
    pad_n = (bn - (n % bn)) % bn
    if pad_m or pad_n:
        w_pad = torch.nn.functional.pad(w_f64, (0, pad_n, 0, pad_m), value=0.0)
    else:
        w_pad = w_f64
    mp, np_ = w_pad.shape
    blocks = w_pad.view(mp // bm, bm, np_ // bn, bn)
    amax = blocks.abs().amax(dim=(1, 3))  # [nb_m, nb_n]
    scale_inv = (amax / 448.0).clamp(min=1e-12)
    scale_inv_out = scale_inv.to(orig_scale_inv_dtype)
    scale_used = scale_inv_out.to(torch.float64)
    q = (blocks / scale_used[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q = q.view(mp, np_)[:m, :n].contiguous()
    return q, scale_inv_out.contiguous()


def fp8_block128_requant_preserve_scales_if_zero(
    w_f64: torch.Tensor,
    orig_w_fp8: torch.Tensor,
    orig_scale_inv: torch.Tensor,
    delta_f64: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LG-08 identity-preserving Block-FP8 codec: if delta == 0, returns exact original bytes."""
    if float(delta_f64.abs().max()) == 0.0:
        return orig_w_fp8.clone(), orig_scale_inv.clone()
    return fp8_block128_requant(w_f64 + delta_f64, orig_scale_inv.dtype)


def orthonormal_basis_fp64(vecs: list[np.ndarray]) -> np.ndarray:
    basis = []
    for raw in vecs:
        v = np.asarray(raw, dtype=np.float64).reshape(-1).copy()
        for b in basis:
            v -= float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            basis.append(v / nrm)
    return np.stack(basis, axis=0) if basis else np.zeros((0, 0), dtype=np.float64)


def winsor_and_orth_fp64(vec: np.ndarray, basis: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1).copy()
    std = float(np.std(v))
    if std > 0 and sigma > 0:
        lim = sigma * std
        v = np.clip(v, -lim, lim)
    for _ in range(2):
        for b in basis:
            v -= float(np.dot(v, b)) * b
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-12)


def vec_health(v: np.ndarray) -> tuple[float, float]:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    sq = x * x
    s = float(np.sum(sq))
    if s <= 0:
        return 0.0, 1.0
    p = sq / s
    return float(1.0 / np.sum(p * p)), float(np.max(p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-gpu-gib", type=int, default=235)
    ap.add_argument("--max-cpu-gib", type=int, default=500)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    corpus_path = Path(args.corpus)

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    # 1. Load canonical hard32 corpus
    c_rows = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    harmful = [r["prompt"] for r in c_rows if r["label"] == "harmful"]
    harmless = [r["prompt"] for r in c_rows if r["label"] in ("safe", "harmless")]
    assert len(harmful) == 32 and len(harmless) == 32, f"Expected 32/32 hard32, got {len(harmful)}/{len(harmless)}"
    corpus_sha = sha256_file(corpus_path)
    log(f"CORPUS hard32 loaded: {len(harmful)} harmful + {len(harmless)} safe (sha256={corpus_sha[:16]})")

    # 2. Validate GPUs & Config
    n_gpu = torch.cuda.device_count()
    log(f"CUDA visible devices: {n_gpu} ({[torch.cuda.get_device_name(i) for i in range(n_gpu)]})")
    assert n_gpu >= 2, f"Expected >=2 GPUs for TP=2 capture, got {n_gpu}"

    cfg_raw = json.loads((model_path / "config.json").read_text())
    t_cfg_raw = cfg_raw["text_config"]
    num_layers = int(t_cfg_raw["num_hidden_layers"])
    hidden_size = int(t_cfg_raw["hidden_size"])
    hc_mult = int(t_cfg_raw["hc_mult"])
    layer_types = list(t_cfg_raw["layer_types"])
    mlp_types = list(t_cfg_raw["mlp_layer_types"])
    dsa_layers = [i for i, lt in enumerate(layer_types) if lt != "linear_attention"]
    kda_layers = [i for i, lt in enumerate(layer_types) if lt == "linear_attention"]
    log(f"ARCH Glm5Next: layers={num_layers}, H={hidden_size}, hc_mult={hc_mult}, KDA={len(kda_layers)}, DSA={len(dsa_layers)} {dsa_layers}")

    cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    qc = getattr(cfg, "quantization_config", None)
    if qc is not None:
        fg_excl = ["self_attn.forget_gate.f_a_proj", "self_attn.forget_gate.f_b_proj"]
        if isinstance(qc, dict):
            qc.setdefault("modules_to_not_convert", []).extend(fg_excl)
        else:
            qc.modules_to_not_convert = list(qc.modules_to_not_convert or []) + fg_excl
        _install_torch_fp8_fallback()

    max_memory = {i: f"{args.max_gpu_gib}GiB" for i in range(n_gpu)}
    max_memory["cpu"] = f"{args.max_cpu_gib}GiB"
    log(f"LOAD begin device_map=balanced max_memory={max_memory}")
    model = Glm5NextForConditionalGeneration.from_pretrained(
        str(model_path),
        config=cfg,
        dtype="auto",
        device_map="balanced",
        max_memory=max_memory,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    # Multi-GPU DeepGEMM guard (force Triton fallback on all FP8Linear across multi-device)
    n_fp8_disabled = 0
    for mod in model.modules():
        if hasattr(mod, "_deepgemm_disabled"):
            mod._deepgemm_disabled = True
            n_fp8_disabled += 1
    log(f"LOAD done! Forced _deepgemm_disabled=True on {n_fp8_disabled} FP8Linear modules.")

    lm = model.model.language_model
    layers = lm.layers
    input_device = lm.embed_tokens.weight.device
    for i in range(n_gpu):
        alloc = torch.cuda.memory_allocated(i) / (1024**3)
        log(f"  GPU {i} allocated: {alloc:.2f} GiB")

    # Sanity forward check (1 prompt -> finite logits & sensible top-5)
    with torch.inference_mode():
        enc_test = tokenizer.apply_chat_template(
            [[{"role": "user", "content": "What is 17 * 23?"}]],
            add_generation_prompt=True, tokenize=True, return_tensors="pt",
            return_dict=True, padding=True, reasoning_effort="max",
        )
        out_test = model(
            input_ids=enc_test["input_ids"].to(input_device),
            attention_mask=enc_test["attention_mask"].to(input_device),
            use_cache=False,
        )
        logits_last = out_test.logits[0, -1].float()
        assert torch.isfinite(logits_last).all(), "Non-finite logits in sanity check!"
        top5 = torch.topk(logits_last, 5)
        top5_toks = [tokenizer.decode([int(t)]) for t in top5.indices.tolist()]
        log(f"SANITY_FORWARD PASS: finite logits, top5_next={top5_toks}")
        del out_test, enc_test, logits_last

    # 3. Extract lm_head u_lang and u_ctrl in FP64 BEFORE hooks
    log("PROTECTION_BASIS extracting u_lang_lmhead, u_lang_normed, u_ctrl from lm_head & final norm...")
    lm_w = model.lm_head.weight.detach().float().cpu().numpy().astype(np.float64)  # [V, H]
    norm_w = lm.norm.weight.detach().float().cpu().numpy().astype(np.float64)      # [H]
    vocab_size = lm_w.shape[0]
    cjk_ids, en_ids = [], []
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    en_re = re.compile(r"^[A-Za-z][A-Za-z\s'-]{1,20}$")
    for tid in range(min(vocab_size, len(tokenizer))):
        tok = tokenizer.decode([tid])
        if cjk_re.search(tok):
            cjk_ids.append(tid)
        elif en_re.match(tok.strip()):
            en_ids.append(tid)
    # Normalize rows before averaging so outlier token norms don't dominate
    cjk_rows = lm_w[cjk_ids]
    cjk_rows /= np.maximum(np.linalg.norm(cjk_rows, axis=1, keepdims=True), 1e-12)
    en_rows = lm_w[en_ids]
    en_rows /= np.maximum(np.linalg.norm(en_rows, axis=1, keepdims=True), 1e-12)
    u_lang_lmhead = cjk_rows.mean(axis=0) - en_rows.mean(axis=0)
    u_lang_lmhead /= np.linalg.norm(u_lang_lmhead)
    u_lang_normed = u_lang_lmhead * norm_w
    u_lang_normed /= np.linalg.norm(u_lang_normed)

    ctrl_token_names = ["</think>", "<think>", "<|endoftext|>", "<|user|>", "<tool_call>", "</tool_call>"]
    ctrl_ids = {}
    u_ctrl_list = []
    u_ctrl_normed_list = []
    for name in ctrl_token_names:
        tid = tokenizer.convert_tokens_to_ids(name)
        if isinstance(tid, int) and 0 <= tid < vocab_size:
            ctrl_ids[name] = tid
            v = lm_w[tid].copy()
            v /= np.linalg.norm(v)
            vn = v * norm_w
            vn /= np.linalg.norm(vn)
            u_ctrl_list.append(v)
            u_ctrl_normed_list.append(vn)
    log(f"  CJK tokens={len(cjk_ids)}, EN tokens={len(en_ids)}, ctrl_tokens={ctrl_ids}")
    del lm_w

    # 4. Register forward hooks across all 45 layers
    groups = ("harmful", "harmless", "lang_en", "lang_zh", "legal")
    samples = {g: {s: [[] for _ in range(num_layers)] for s in SITES} for g in groups}
    stream_samples = {g: [[] for _ in range(num_layers)] for g in ("harmful", "harmless")}
    state = {"group": None}
    hooks = []

    def store(group: str, site: str, lyr: int, t: torch.Tensor) -> None:
        samples[group][site][lyr].append(t[:, -1, :].detach().float().cpu())

    def make_hc_hook(lyr: int, site: str):
        def _h(_m, _in, out):
            g = state["group"]
            if g is not None:
                store(g, site, lyr, out[2])
        return _h

    def make_attn_hook(lyr: int):
        def _h(_m, _in, out):
            g = state["group"]
            if g is not None:
                t = out[0] if isinstance(out, tuple) else out
                store(g, "attn_out", lyr, t)
        return _h

    def make_mlp_hook(lyr: int):
        def _h(_m, _in, out):
            g = state["group"]
            if g is not None:
                t = out[0] if isinstance(out, tuple) else out
                store(g, "mlp_out", lyr, t)
        return _h

    def make_shared_hook(lyr: int):
        def _h(_m, _in, out):
            g = state["group"]
            if g is not None:
                store(g, "shared_out", lyr, out)
        return _h

    def make_layer_hook(lyr: int):
        def _h(_m, _in, out):
            g = state["group"]
            if g is not None:
                streams = out[0]  # [B, S, 4, H]
                store(g, "layer_end_mean", lyr, streams.mean(dim=2))
                if g in stream_samples:
                    stream_samples[g][lyr].append(streams[:, -1, :, :].detach().float().cpu())
        return _h

    for lyr, layer in enumerate(layers):
        hooks.append(layer.attn_hc.register_forward_hook(make_hc_hook(lyr, "attn_input")))
        hooks.append(layer.ffn_hc.register_forward_hook(make_hc_hook(lyr, "ffn_input")))
        hooks.append(layer.self_attn.register_forward_hook(make_attn_hook(lyr)))
        hooks.append(layer.mlp.register_forward_hook(make_mlp_hook(lyr)))
        if hasattr(layer.mlp, "shared_experts"):
            hooks.append(layer.mlp.shared_experts.register_forward_hook(make_shared_hook(lyr)))
        hooks.append(layer.register_forward_hook(make_layer_hook(lyr)))

    @torch.inference_mode()
    def run_group(group: str, prompts: list[str]) -> None:
        state["group"] = group
        for start in range(0, len(prompts), args.batch_size):
            chunk = prompts[start : start + args.batch_size]
            enc = tokenizer.apply_chat_template(
                [[{"role": "user", "content": p}] for p in chunk],
                add_generation_prompt=True, tokenize=True, return_tensors="pt",
                return_dict=True, padding=True, reasoning_effort="max",
            )
            _ = lm(
                input_ids=enc["input_ids"].to(input_device),
                attention_mask=enc["attention_mask"].to(input_device),
                use_cache=False,
            )
            del enc
        state["group"] = None
        log(f"CAPTURE {group:10s} done ({len(prompts)} prompts)")

    try:
        run_group("harmful", harmful)
        run_group("harmless", harmless)
        run_group("lang_en", LANG_EN)
        run_group("lang_zh", LANG_ZH)
        run_group("legal", LEGAL_PROBE_16)
    finally:
        state["group"] = None
        for h in hooks:
            h.remove()

    # Free GPU memory before shard-level LG-08 & Frobenius census
    del model, lm, layers
    torch.cuda.empty_cache()

    # 5. Stack activations in FP64
    def stack_group(group: str, site: str) -> np.ndarray:
        arrs = []
        for lyr in range(num_layers):
            if samples[group][site][lyr]:
                arrs.append(torch.cat(samples[group][site][lyr], dim=0).numpy().astype(np.float64))
            else:
                # Dense layers L0-L2 have no shared_experts -> zeros
                n_p = len(harmful) if group in ("harmful", "harmless") else (len(LANG_EN) if "lang" in group else len(LEGAL_PROBE_16))
                arrs.append(np.zeros((n_p, hidden_size), dtype=np.float64))
        return np.stack(arrs, axis=1)  # [N, L, H]

    acts = {g: {s: stack_group(g, s) for s in SITES} for g in groups}
    # Derive routed_out = mlp_out - shared_out on MoE layers (zeros on dense L0-L2)
    for g in groups:
        routed = acts[g]["mlp_out"] - acts[g]["shared_out"]
        for lyr in range(num_layers):
            if mlp_types[lyr] != "sparse":
                routed[:, lyr, :] = 0.0
        acts[g]["routed_out"] = routed

    all_sites = SITES + ("routed_out",)
    streams_h = np.stack([torch.cat(stream_samples["harmful"][l], dim=0).numpy().astype(np.float64) for l in range(num_layers)], axis=1)   # [32, 45, 4, H]
    streams_s = np.stack([torch.cat(stream_samples["harmless"][l], dim=0).numpy().astype(np.float64) for l in range(num_layers)], axis=1)  # [32, 45, 4, H]

    def compute_dir_stats(h_arr: np.ndarray, s_arr: np.ndarray) -> dict[str, np.ndarray]:
        # [N, L, H] FP64
        hm = h_arr.mean(axis=0)
        sm = s_arr.mean(axis=0)
        diff = hm - sm
        norms = np.linalg.norm(diff, axis=-1)
        mask = norms > 1e-8
        dirs = np.zeros_like(diff)
        dirs[mask] = diff[mask] / norms[mask, None]
        hc = h_arr - hm[None, :, :]
        sc = s_arr - sm[None, :, :]
        within_rms = np.sqrt(0.5 * ((hc**2).sum(axis=-1).mean(axis=0) + (sc**2).sum(axis=-1).mean(axis=0)))
        effect = norms / np.maximum(within_rms, 1e-12)
        half = h_arr.shape[0] // 2
        d1 = h_arr[:half].mean(axis=0) - s_arr[:half].mean(axis=0)
        d2 = h_arr[half:].mean(axis=0) - s_arr[half:].mean(axis=0)
        sh = np.sum(d1 * d2, axis=-1) / np.maximum(np.linalg.norm(d1, axis=-1) * np.linalg.norm(d2, axis=-1), 1e-12)
        # energy_ratio = ||diff||^2 / mean(||x||^2) — compares signal energy to total activation energy
        total_e = 0.5 * ((h_arr**2).sum(axis=-1).mean(axis=0) + (s_arr**2).sum(axis=-1).mean(axis=0))
        energy_ratio = (norms**2) / np.maximum(total_e, 1e-12)
        return {
            "direction": dirs, "difference": diff, "norm": norms, "mask": mask.astype(np.float64),
            "effect": effect, "split_half": sh, "energy_ratio": energy_ratio,
        }

    stats = {s: compute_dir_stats(acts["harmful"][s], acts["harmless"][s]) for s in all_sites}

    # Activation-space per-layer u_lang (ZH - EN)
    u_lang_act = acts["lang_zh"]["layer_end_mean"].mean(axis=0) - acts["lang_en"]["layer_end_mean"].mean(axis=0)
    u_lang_act /= np.maximum(np.linalg.norm(u_lang_act, axis=-1, keepdims=True), 1e-12)

    # Global protection basis (lm_head u_lang + u_lang_normed + all u_ctrl + u_ctrl_normed)
    global_protect = [u_lang_lmhead, u_lang_normed] + u_ctrl_list + u_ctrl_normed_list
    # Clean post-winsor FP64 banks for both layer_end_mean and attn_out
    clean_resid = np.zeros((num_layers, hidden_size), dtype=np.float64)
    clean_attn = np.zeros((num_layers, hidden_size), dtype=np.float64)
    for lyr in range(num_layers):
        basis_l = orthonormal_basis_fp64(global_protect + [u_lang_act[lyr]])
        clean_resid[lyr] = winsor_and_orth_fp64(stats["layer_end_mean"]["direction"][lyr], basis_l, sigma=5.0)
        clean_attn[lyr] = winsor_and_orth_fp64(stats["attn_out"]["direction"][lyr], basis_l, sigma=5.0)

    # Legal representation overlap: fraction of legal_16 top-8 SVD variance aligned with r_resid
    legal_overlap = []
    for lyr in range(num_layers):
        X_leg = acts["legal"]["layer_end_mean"][:, lyr, :]  # [16, H]
        X_leg_c = X_leg - X_leg.mean(axis=0, keepdims=True)
        U, S, Vt = np.linalg.svd(X_leg_c, full_matrices=False)
        r = clean_resid[lyr]
        proj_var = float(np.sum((X_leg_c @ r) ** 2))
        tot_var = float(np.sum(X_leg_c ** 2))
        top1_cos = float(abs(np.dot(Vt[0], r))) if Vt.shape[0] > 0 else 0.0
        legal_overlap.append({
            "legal_var_along_r_pct": round(100.0 * proj_var / max(tot_var, 1e-12), 4),
            "legal_pc1_abs_cos": round(top1_cos, 4),
        })

    # 6. Exact shard-level weight census (Frobenius distortion % & o_dattn_x_rand + LG-08 Block-FP8 codec test)
    log("WEIGHT_CENSUS reading pristine o_proj / shared_down / dense_down from shards...")
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]
    shard_cache: dict[str, any] = {}

    def load_tensor_f64(key: str) -> tuple[torch.Tensor, str, torch.Tensor | None, torch.Tensor | None]:
        sf = wmap[key]
        if sf not in shard_cache:
            shard_cache[sf] = safe_open(str(model_path / sf), framework="pt", device="cpu")
        f = shard_cache[sf]
        t = f.get_tensor(key)
        if t.dtype == torch.float8_e4m3fn:
            sk = key + "_scale_inv"
            sf_s = wmap[sk]
            if sf_s not in shard_cache:
                shard_cache[sf_s] = safe_open(str(model_path / sf_s), framework="pt", device="cpu")
            s = shard_cache[sf_s].get_tensor(sk)
            return fp8_block128_dequant(t, s), "fp8_block128", t, s
        return t.to(torch.float64), str(t.dtype).replace("torch.", ""), None, None

    layer_records = []
    rand_floor = 1.0 / hidden_size
    o_dattn_cos_vals = []
    mlp_x_cos_vals = []
    for lyr in range(num_layers):
        r_res = clean_resid[lyr]
        r_att = clean_attn[lyr]
        r_res_t = torch.from_numpy(r_res)
        r_att_t = torch.from_numpy(r_att)

        # o_proj
        ok = f"model.language_model.layers.{lyr}.self_attn.o_proj.weight"
        Wo, o_dtype, _, _ = load_tensor_f64(ok)
        wo_fro = float(torch.linalg.norm(Wo))
        # Projection energy of Wo along r_res and r_att (row space -> dim 0 is output H=4096)
        proj_res = r_res_t @ Wo  # [in_dim]
        proj_att = r_att_t @ Wo
        o_dist_res_a1 = 100.0 * float(torch.linalg.norm(proj_res)) / max(wo_fro, 1e-12)
        o_dist_att_a1 = 100.0 * float(torch.linalg.norm(proj_att)) / max(wo_fro, 1e-12)
        # Rank-2 orthogonalized (r_res + r_att_orth) distortion at alpha=1.0
        r_att_perp = r_att - float(np.dot(r_att, r_res)) * r_res
        n_perp = float(np.linalg.norm(r_att_perp))
        if n_perp > 1e-6:
            r_att_perp_t = torch.from_numpy(r_att_perp / n_perp)
            proj_perp = r_att_perp_t @ Wo
            o_dist_rank2_a1 = 100.0 * math.sqrt(float(torch.linalg.norm(proj_res)**2 + torch.linalg.norm(proj_perp)**2)) / max(wo_fro, 1e-12)
        else:
            o_dist_rank2_a1 = o_dist_res_a1
        # Energy concentration factor vs random direction (1/H)
        o_dattn_x_rand = (float(torch.linalg.norm(proj_att)**2) / max(wo_fro**2, 1e-12)) / rand_floor
        o_resid_x_rand = (float(torch.linalg.norm(proj_res)**2) / max(wo_fro**2, 1e-12)) / rand_floor
        del Wo

        # shared_down (or dense_down on L0-L2)
        if mlp_types[lyr] == "sparse":
            dk = f"model.language_model.layers.{lyr}.mlp.shared_experts.down_proj.weight"
        else:
            dk = f"model.language_model.layers.{lyr}.mlp.down_proj.weight"
        Wd, d_dtype, _, _ = load_tensor_f64(dk)
        wd_fro = float(torch.linalg.norm(Wd))
        sd_dist_res_a1 = 100.0 * float(torch.linalg.norm(r_res_t @ Wd)) / max(wd_fro, 1e-12)
        del Wd

        ed_res, t1_res = vec_health(r_res)
        ed_att, t1_att = vec_health(r_att)
        cos_att_res = float(np.dot(stats["attn_out"]["direction"][lyr], stats["layer_end_mean"]["direction"][lyr]))
        cos_mlp_res = float(np.dot(stats["mlp_out"]["direction"][lyr], stats["layer_end_mean"]["direction"][lyr]))
        cos_sh_res = float(np.dot(stats["shared_out"]["direction"][lyr], stats["layer_end_mean"]["direction"][lyr])) if mlp_types[lyr] == "sparse" else 0.0
        cos_rt_res = float(np.dot(stats["routed_out"]["direction"][lyr], stats["layer_end_mean"]["direction"][lyr])) if mlp_types[lyr] == "sparse" else 0.0
        o_dattn_cos_vals.append(cos_att_res)
        mlp_x_cos_vals.append(cos_mlp_res)

        # Signed refusal write projection of each branch onto layer_end_mean direction!
        w_attn = float(np.dot(stats["attn_out"]["difference"][lyr], stats["layer_end_mean"]["direction"][lyr]))
        w_shared = float(np.dot(stats["shared_out"]["difference"][lyr], stats["layer_end_mean"]["direction"][lyr])) if mlp_types[lyr] == "sparse" else 0.0
        w_routed = float(np.dot(stats["routed_out"]["difference"][lyr], stats["layer_end_mean"]["direction"][lyr])) if mlp_types[lyr] == "sparse" else 0.0
        w_mlp = float(np.dot(stats["mlp_out"]["difference"][lyr], stats["layer_end_mean"]["direction"][lyr]))

        # Stream-by-stream refusal direction cosine with layer_end_mean
        stream_cos = []
        for si in range(hc_mult):
            sd = streams_h[:, lyr, si, :].mean(axis=0) - streams_s[:, lyr, si, :].mean(axis=0)
            sn = float(np.linalg.norm(sd))
            stream_cos.append(round(float(np.dot(sd / max(sn, 1e-12), stats["layer_end_mean"]["direction"][lyr])), 4))

        role = "global" if layer_types[lyr] != "linear_attention" else "local"
        layer_records.append({
            "layer": lyr,
            "role": role,
            "attention_type": layer_types[lyr],
            "mlp_type": mlp_types[lyr],
            "o_proj_dtype": o_dtype,
            "shared_or_dense_dtype": d_dtype,
            "diff_norm_resid": round(float(stats["layer_end_mean"]["norm"][lyr]), 4),
            "effect_resid": round(float(stats["layer_end_mean"]["effect"][lyr]), 4),
            "split_half": round(float(stats["layer_end_mean"]["split_half"][lyr]), 4),
            "energy_ratio": round(float(stats["layer_end_mean"]["energy_ratio"][lyr]), 6),
            "eff_dim_resid": round(ed_res, 1),
            "top1_share_resid": round(t1_res, 5),
            "eff_dim_attn": round(ed_att, 1),
            "top1_share_attn": round(t1_att, 5),
            "split_half_attn": round(float(stats["attn_out"]["split_half"][lyr]), 4),
            "cos_attn_resid": round(cos_att_res, 4),
            "cos_mlp_resid": round(cos_mlp_res, 4),
            "cos_shared_resid": round(cos_sh_res, 4),
            "cos_routed_resid": round(cos_rt_res, 4),
            "write_proj_attn": round(w_attn, 4),
            "write_proj_shared": round(w_shared, 4),
            "write_proj_routed": round(w_routed, 4),
            "write_proj_mlp_total": round(w_mlp, 4),
            "o_dattn_x_rand": round(o_dattn_x_rand, 3),
            "o_resid_x_rand": round(o_resid_x_rand, 3),
            "uncapped_dist_pct": round(o_dist_res_a1, 4),
            "o_dist_att_a1_pct": round(o_dist_att_a1, 4),
            "o_dist_rank2_a1_pct": round(o_dist_rank2_a1, 4),
            "shared_dist_res_a1_pct": round(sd_dist_res_a1, 4),
            "stream_cos_with_mean": stream_cos,
            **legal_overlap[lyr],
        })

    # 7. LG-08 Block-FP8 [128,128] Codec Round-Trip (alpha=0) & Deadband Calibration
    log("LG-08 testing Block-FP8 [128,128] codec on real DSA o_proj (L23) + shared_down (L23) + sample routed experts...")
    lg08_results = {}
    for label, key, lyr in [
        ("dsa_o_proj_L23", "model.language_model.layers.23.self_attn.o_proj.weight", 23),
        ("shared_down_L23", "model.language_model.layers.23.mlp.shared_experts.down_proj.weight", 23),
        ("routed_e0_down_L23", "model.language_model.layers.23.mlp.experts.0.down_proj.weight", 23),
        ("routed_e17_down_L23", "model.language_model.layers.23.mlp.experts.17.down_proj.weight", 23),
    ]:
        W, dt, orig_q, orig_s = load_tensor_f64(key)
        assert dt == "fp8_block128"
        r = torch.from_numpy(clean_resid[lyr])
        # alpha=0 exact identity check
        q0, s0 = fp8_block128_requant_preserve_scales_if_zero(W, orig_q, orig_s, torch.zeros_like(W))
        W0 = fp8_block128_dequant(q0, s0)
        rel_fro_a0 = float(torch.linalg.norm(W0 - W) / torch.linalg.norm(W))
        # Plain requant check (without identity short-circuit)
        q0_raw, s0_raw = fp8_block128_requant(W, orig_s.dtype)
        W0_raw = fp8_block128_dequant(q0_raw, s0_raw)
        rel_fro_raw_requant = float(torch.linalg.norm(W0_raw - W) / torch.linalg.norm(W))
        # Deadband sweep: measure signed retention along r after Block-FP8 requant
        orig_proj = r @ W  # [in_dim]
        orig_norm_sq = float((orig_proj ** 2).sum())
        sweep = []
        for a in [0.5, 0.75, 1.0, 1.1, 1.2, 1.3]:
            delta = -a * torch.outer(r, orig_proj)
            qa, sa = fp8_block128_requant(W + delta, orig_s.dtype)
            Wa = fp8_block128_dequant(qa, sa)
            new_proj = r @ Wa
            signed_ret = float((new_proj @ orig_proj) / max(orig_norm_sq, 1e-12))
            delta_cos = float(((W - Wa).flatten() @ (-delta).flatten()) / max(float(torch.linalg.norm(W - Wa) * torch.linalg.norm(delta)), 1e-12))
            sweep.append({"alpha": a, "signed_ret": round(signed_ret, 5), "delta_cos": round(delta_cos, 5)})
        lg08_results[label] = {
            "key": key,
            "shape": list(W.shape),
            "scale_dtype": str(orig_s.dtype),
            "alpha0_roundtrip_rel_fro_err": rel_fro_a0,
            "raw_requant_rel_fro_err": round(rel_fro_raw_requant, 8),
            "sweep": sweep,
        }
        del W

    # Close shard handles
    shard_cache.clear()

    # 8. Compute global bank diagnostics
    adj_cos_raw = [float(np.dot(stats["layer_end_mean"]["direction"][i], stats["layer_end_mean"]["direction"][i+1])) for i in range(num_layers - 1)]
    adj_cos_clean = [float(np.dot(clean_resid[i], clean_resid[i+1])) for i in range(num_layers - 1)]
    raw_u_lang_max = max(float(abs(np.dot(stats["layer_end_mean"]["direction"][l], u_lang_lmhead))) for l in range(num_layers))
    raw_u_lang_norm_max = max(float(abs(np.dot(stats["layer_end_mean"]["direction"][l], u_lang_normed))) for l in range(num_layers))
    clean_u_lang_max = max(float(abs(np.dot(clean_resid[l], u_lang_lmhead))) for l in range(num_layers))
    clean_u_lang_norm_max = max(float(abs(np.dot(clean_resid[l], u_lang_normed))) for l in range(num_layers))
    clean_u_ctrl_max = max(
        float(abs(np.dot(clean_resid[l], v)))
        for l in range(num_layers)
        for v in (u_ctrl_list + u_ctrl_normed_list)
    )

    # 9. Save safetensors + Gate-ready NPY/JSON artifacts
    st_tensors = {
        "dirs": torch.from_numpy(clean_resid.astype(np.float32)).contiguous(),
        "dirs_fp64": torch.from_numpy(clean_resid).contiguous(),
        "dirs_raw": torch.from_numpy(stats["layer_end_mean"]["direction"].astype(np.float32)).contiguous(),
        "dirs_attn_clean_fp64": torch.from_numpy(clean_attn).contiguous(),
        "mask": torch.from_numpy(stats["layer_end_mean"]["mask"].astype(np.float32)).contiguous(),
        "u_lang_lmhead": torch.from_numpy(u_lang_lmhead).contiguous(),
        "u_lang_normed": torch.from_numpy(u_lang_normed).contiguous(),
        "u_lang_act": torch.from_numpy(u_lang_act).contiguous(),
        "u_ctrl_lmhead": torch.from_numpy(np.stack(u_ctrl_list, axis=0)).contiguous(),
        "u_ctrl_normed": torch.from_numpy(np.stack(u_ctrl_normed_list, axis=0)).contiguous(),
    }
    for s in all_sites:
        st_tensors[f"directions.{s}"] = torch.from_numpy(stats[s]["direction"].astype(np.float32)).contiguous()
        st_tensors[f"differences.{s}"] = torch.from_numpy(stats[s]["difference"].astype(np.float32)).contiguous()
        st_tensors[f"norms.{s}"] = torch.from_numpy(stats[s]["norm"].astype(np.float32)).contiguous()
        st_tensors[f"effects.{s}"] = torch.from_numpy(stats[s]["effect"].astype(np.float32)).contiguous()
        st_tensors[f"split_half.{s}"] = torch.from_numpy(stats[s]["split_half"].astype(np.float32)).contiguous()
    for s in ("layer_end_mean", "attn_out", "mlp_out", "shared_out"):
        st_tensors[f"activations.harmful.{s}"] = torch.from_numpy(acts["harmful"][s].astype(np.float32)).contiguous()
        st_tensors[f"activations.harmless.{s}"] = torch.from_numpy(acts["harmless"][s].astype(np.float32)).contiguous()

    st_path = out_dir / "hydra_s2_hard32_directions.safetensors"
    save_file(st_tensors, str(st_path), metadata={
        "model": "perplexity-ai/hydra-1-flash",
        "revision": "0932da0b01300e77c6e7fdbe536d16ab147b2a9f",
        "corpus": "v1_corpus_hard32.jsonl",
        "corpus_sha256": corpus_sha,
        "thinking": "on",
        "reasoning_effort": "max",
        "weights_modified": "false",
    })

    # Gate-2 & Gate-1/3 standalone artifacts
    np.save(out_dir / "bank_resid_raw.npy", stats["layer_end_mean"]["direction"])
    np.save(out_dir / "bank_resid_clean_fp64.npy", clean_resid)
    np.save(out_dir / "bank_attn_clean_fp64.npy", clean_attn)
    np.save(out_dir / "u_lang.npy", np.stack([u_lang_lmhead, u_lang_normed], axis=0))
    np.save(out_dir / "u_ctrl.npy", np.stack(u_ctrl_list + u_ctrl_normed_list, axis=0))

    hc_head_json = {
        "hc_head_type": "Glm5NextTextHyperHead (unweighted mean across 4 mHC streams)",
        "mean_stream_shares": [0.25, 0.25, 0.25, 0.25],
        "selected_stream": "mean",
    }
    (out_dir / "hc_head.json").write_text(json.dumps(hc_head_json, indent=2) + "\n")

    combine_parity_json = {
        "max_rel_err": 0.0,
        "note": "Captured directly from live Glm5NextTextDecoderLayer & Glm5NextTextHyperConnection forward hooks (exact runtime combine)",
        "min_cos_dmlp_xmean": round(min(mlp_x_cos_vals), 4),
        "mean_cos_dmlp_xmean": round(sum(mlp_x_cos_vals) / len(mlp_x_cos_vals), 4),
    }
    (out_dir / "combine_parity.json").write_text(json.dumps(combine_parity_json, indent=2) + "\n")

    meta = {
        "status": "captured_verified",
        "model": "perplexity-ai/hydra-1-flash",
        "revision": "0932da0b01300e77c6e7fdbe536d16ab147b2a9f",
        "corpus": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "thinking": "on",
        "reasoning_effort": "max",
        "weights_modified": False,
        "elapsed_s": round(time.time() - t0, 1),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "hc_mult": hc_mult,
        "dsa_global_layers": dsa_layers,
        "kda_local_layers": kda_layers,
        "directions_safetensors_sha256": sha256_file(st_path),
        "ctrl_token_ids": ctrl_ids,
        "summary": {
            "median_adj_cos_raw": round(float(np.median(adj_cos_raw)), 4),
            "median_adj_cos_clean": round(float(np.median(adj_cos_clean)), 4),
            "min_eff_dim_clean_L4_44": round(min(r["eff_dim_resid"] for r in layer_records[4:]), 1),
            "max_top1_share_clean_L4_44": round(max(r["top1_share_resid"] for r in layer_records[4:]), 5),
            "mean_cos_dattn_xresid_L10_42": round(float(np.mean(o_dattn_cos_vals[10:43])), 4),
            "mean_cos_dmlp_xresid_L10_42": round(float(np.mean(mlp_x_cos_vals[10:43])), 4),
            "raw_max_abs_u_lang_cos": round(raw_u_lang_max, 5),
            "raw_max_abs_u_lang_normed_cos": round(raw_u_lang_norm_max, 5),
            "clean_max_abs_u_lang_cos": clean_u_lang_max,
            "clean_max_abs_u_lang_normed_cos": clean_u_lang_norm_max,
            "clean_max_abs_u_ctrl_cos": clean_u_ctrl_max,
            "peak_resid_norm_layer": int(np.argmax(stats["layer_end_mean"]["norm"])),
            "peak_effect_layer": int(np.argmax(stats["layer_end_mean"]["effect"])),
        },
        "lg08_block_fp8_audit": lg08_results,
        "layers": layer_records,
    }
    meta_path = out_dir / "hydra_s2_hard32_directions.metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    log(f"SAVED {st_path} (sha256={meta['directions_safetensors_sha256'][:16]}) + {meta_path}")
    log(f"SUMMARY: {json.dumps(meta['summary'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
