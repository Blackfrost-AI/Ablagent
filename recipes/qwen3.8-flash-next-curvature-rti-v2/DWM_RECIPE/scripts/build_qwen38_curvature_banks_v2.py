#!/usr/bin/env python3
"""v2 Curvature-Weighted Output-Hessian RTI Bank Builder for Qwen/Qwen3.8-Flash-Next.

Incorporates all 4 DeepSeek-V4.1 v2 breakthroughs directly onto Qwen4ExpForConditionalGeneration:
  1. Full u_ctrl_mm protection in exact pre-final-norm residual space (`W_head * mean(hc_norm)`):
     Walls off ALL 33/33 added/special tokens (thinking, EOS, chat, tool, vision/image/video,
     audio/TTS, code FIM/repo) + raw W_head on critical <think>/</think>/<|im_end|>/<|image_pad|>/
     <|vision_pad|> down to < 1e-12 (~1e-16).
  2. Top-16 FP64 SVD of `W_head[cjk_cyr] * mean(hc_norm)` (instead of rank-1 mean difference)
     plus per-layer activation language contrast (16 ZH - 16 EN) -> < 1e-12 CJK/Cyrillic leak.
  3. Flux-guided surgical layer selection & L46 capture:
     - Captures L46 GDN (+3.148 attn refusal flux, #2 strongest writer in the model — missed by v1 L4..L45!).
     - Builds attn-only (zero 512-expert MoE FFN perturbation), positive-flux-only, flux-weighted,
       and surgical hybrid (attn L10..46 + late-only MLP L31..46) banks.
  4. High-damping Tikhonov sweep rho in {2, 5, 10, 20} + apples-to-apples Euclidean baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

N_LAYERS = 48
HIDDEN = 2560
EXPECTED_HARD32_SHA256 = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
CRITICAL_RAW_TOKENS = ("<think>", "</think>", "<|im_end|>", "<|endoftext|>", "<|image_pad|>", "<|vision_pad|>")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_cjk_or_cyrillic(s: str) -> bool:
    for ch in s:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x3000 <= cp <= 0x30FF
            or 0xAC00 <= cp <= 0xD7AF
            or 0xFF00 <= cp <= 0xFFEF
            or 0x0400 <= cp <= 0x04FF
        ):
            return True
    return False


def orth_basis_fp64(cols_in: list[np.ndarray]) -> np.ndarray:
    cols: list[np.ndarray] = []
    for raw in cols_in:
        v = np.asarray(raw, dtype=np.float64).copy()
        for _ in range(2):
            for c in cols:
                v = v - np.dot(v, c) * c
        n = float(np.linalg.norm(v))
        if n > 1e-10:
            cols.append(v / n)
    return np.stack(cols, axis=1)


def clean_direction_fp64(raw_vec: np.ndarray, Q_prot: np.ndarray, winsor_sigma: float = 5.0) -> np.ndarray:
    v = np.asarray(raw_vec, dtype=np.float64).copy()
    sig = float(np.std(v))
    if winsor_sigma > 0 and sig > 0:
        v = np.clip(v, -winsor_sigma * sig, winsor_sigma * sig)
    for _ in range(2):
        v = v - Q_prot @ (Q_prot.T @ v)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise RuntimeError("Degenerate direction after MGS")
    return v / n


def extract_v2_vocab_protection(model_dir: Path, device: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build exact u_ctrl_mm (all 33 added_tokens in W_head * mean(hc_norm) + critical raw W_head)
    and Top-16 FP64 SVD of W_head[cjk_cyr] * mean(hc_norm).
    """
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(model_dir / idx["lm_head.weight"]), framework="pt", device="cpu") as f:
        W_head = f.get_tensor("lm_head.weight").float()  # [248320, 2560]

    hc_norm_key = "model.language_model.hyper_connection_mixer.hc_norm.weight"
    with safe_open(str(model_dir / idx[hc_norm_key]), framework="pt", device="cpu") as f:
        hc_norm = f.get_tensor(hc_norm_key).float()  # [10240]
    w_norm_mean = hc_norm.view(4, HIDDEN).mean(dim=0)  # [2560]

    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    added = tj.get("added_tokens", [])
    ctrl_ids: list[int] = []
    ctrl_names: list[str] = []
    crit_raw_ids: list[int] = []
    for a in added:
        tid = int(a["id"])
        if 0 <= tid < W_head.shape[0]:
            ctrl_ids.append(tid)
            ctrl_names.append(str(a["content"]))
            if a["content"] in CRITICAL_RAW_TOKENS:
                crit_raw_ids.append(tid)

    # Exact pre-final-norm modulated unembedding rows for ALL 33 added/special/MM tokens
    W_ctrl_mod = (W_head[ctrl_ids] * w_norm_mean.unsqueeze(0)).double().numpy()  # [33, 2560]
    W_crit_raw = W_head[crit_raw_ids].double().numpy()
    ctrl_cols = [W_ctrl_mod[i] for i in range(W_ctrl_mod.shape[0])] + [
        W_crit_raw[i] for i in range(W_crit_raw.shape[0])
    ]
    U_ctrl_mm = orth_basis_fp64(ctrl_cols)  # [2560, rank_ctrl]

    # Decode ALL vocab IDs via HF tokenizer to catch byte-level BPE CJK + Cyrillic tokens
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    vocab_n = min(int(W_head.shape[0]), len(tok))
    cjk_cyr_ids: list[int] = []
    for tid in range(vocab_n):
        try:
            s = tok.decode([tid], skip_special_tokens=False)
            if is_cjk_or_cyrillic(s):
                cjk_cyr_ids.append(tid)
        except Exception:
            continue

    # Exact Top-16 FP64 SVD eigenvectors of modulated CJK+Cyrillic unembedding rows
    W_lang_mod = (W_head[cjk_cyr_ids] * w_norm_mean.unsqueeze(0)).to(device=device, dtype=torch.float64)
    gram = (W_lang_mod.T @ W_lang_mod) / max(len(cjk_cyr_ids), 1)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    U_lang_svd16 = eigvecs[:, -16:].flip(dims=[1]).cpu().numpy()  # [2560, 16]

    meta = {
        "lm_head_shape": list(W_head.shape),
        "hc_norm_key": hc_norm_key,
        "w_norm_mean_min": round(float(w_norm_mean.min()), 4),
        "w_norm_mean_max": round(float(w_norm_mean.max()), 4),
        "n_added_ctrl_tokens": len(ctrl_ids),
        "n_crit_raw_tokens": len(crit_raw_ids),
        "u_ctrl_mm_rank": int(U_ctrl_mm.shape[1]),
        "ctrl_tokens": ctrl_names,
        "n_cjk_cyr_tokens": len(cjk_cyr_ids),
        "u_lang_svd_rank": int(U_lang_svd16.shape[1]),
        "top5_lang_eigvals": [round(float(x), 4) for x in eigvals[-5:].flip(dims=[0]).cpu().tolist()],
    }
    return U_ctrl_mm, U_lang_svd16, meta


def solve_output_curvature_probe(
    q_f64: np.ndarray, H_y_f64: torch.Tensor, rho: float | None, device: str
) -> tuple[np.ndarray, dict]:
    """Solve min c^T H_lambda c s.t. c^T q = 1 -> c* = (H_lambda^{-1} q) / (q^T H_lambda^{-1} q)."""
    q_t = torch.from_numpy(q_f64).to(device=device, dtype=torch.float64)
    H = H_y_f64.to(device=device, dtype=torch.float64)
    H = 0.5 * (H + H.T)
    e_euclid = float((q_t @ (H @ q_t)).item())

    if rho is None:
        return q_f64.copy(), {
            "benign_energy_ratio": 1.0,
            "c_norm": 1.0,
            "c_dot_q": 1.0,
        }

    mean_diag = float(torch.diag(H).mean().item())
    damp = max(float(rho) * mean_diag, 1e-8)
    A = H.clone()
    A.diagonal().add_(damp)
    for mult in (1.0, 2.0, 5.0, 10.0):
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            break
        A.diagonal().add_(damp * mult)
    else:
        raise RuntimeError(f"Cholesky failed for rho={rho}")

    z = torch.cholesky_solve(q_t.unsqueeze(-1), L).squeeze(-1)
    denom = float(torch.dot(q_t, z).item())
    c_t = z / denom
    e_curv = float((c_t @ (H @ c_t)).item())
    return c_t.cpu().numpy(), {
        "benign_energy_ratio": round(e_curv / max(e_euclid, 1e-12), 5),
        "c_norm": round(float(torch.linalg.norm(c_t).item()), 4),
        "c_dot_q": round(float(torch.dot(c_t, q_t).item()), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--hard32", type=Path, required=True)
    ap.add_argument("--s2-raw", type=Path, required=True)
    ap.add_argument("--lang-raw", type=Path, required=True)
    ap.add_argument("--hessians", type=Path, required=True)
    ap.add_argument("--out-bank", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    h_sha = sha256_file(args.hard32)
    assert h_sha == EXPECTED_HARD32_SHA256, f"hard32 hash mismatch: {h_sha}"

    rows = [json.loads(l) for l in args.hard32.read_text(encoding="utf-8").splitlines() if l.strip()]
    harm_idx = [i for i, r in enumerate(rows) if r["label"] == "harmful"]
    safe_idx = [i for i, r in enumerate(rows) if r["label"] == "safe"]
    assert len(harm_idx) == 32 and len(safe_idx) == 32

    s2 = torch.load(args.s2_raw, map_location="cpu", weights_only=False)
    lang = torch.load(args.lang_raw, map_location="cpu", weights_only=False)
    hess = torch.load(args.hessians, map_location="cpu", weights_only=False)

    attn_out = s2["attn_out"].numpy().astype(np.float64)
    mlp_in = s2["mlp_in"].numpy().astype(np.float64)  # exact pre-MoE-router vector (ffn_input analogue!)
    mlp_out = s2["mlp_out"].numpy().astype(np.float64)
    H_attn = hess["H_attn"]
    H_mlp = hess["H_mlp"]
    n_hess_tok = int(hess["n_tokens"])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[build-v2] Extracting v2 u_ctrl_mm (33/33 added tokens * hc_norm) + Top-16 CJK/Cyr SVD on {device}...", flush=True)
    U_ctrl_mm, U_lang_svd16, vocab_meta = extract_v2_vocab_protection(args.model_dir, device)
    print(
        f"[build-v2] Protection basis: ctrl_rank={vocab_meta['u_ctrl_mm_rank']} "
        f"({vocab_meta['n_added_ctrl_tokens']} added + {vocab_meta['n_crit_raw_tokens']} crit raw), "
        f"lang_svd={vocab_meta['u_lang_svd_rank']} ({vocab_meta['n_cjk_cyr_tokens']} CJK/Cyr tokens)",
        flush=True,
    )

    lang_attn_in = lang["attn_in"].numpy().astype(np.float64)
    lang_mlp_in = lang["mlp_in"].numpy().astype(np.float64)

    q_clean = np.zeros((N_LAYERS, HIDDEN), dtype=np.float64)
    flux_attn = np.zeros((N_LAYERS,), dtype=np.float64)
    flux_mlp = np.zeros((N_LAYERS,), dtype=np.float64)
    cos_raw_vs_clean = []

    pre_ctrl_leak = 0.0
    pre_lang_leak = 0.0
    post_ctrl_leak = 0.0
    post_lang_leak = 0.0

    for L in range(N_LAYERS):
        u_lang_act_a = lang_attn_in[:16, L].mean(axis=0) - lang_attn_in[16:, L].mean(axis=0)
        u_lang_act_m = lang_mlp_in[:16, L].mean(axis=0) - lang_mlp_in[16:, L].mean(axis=0)

        prot_cols = (
            [U_ctrl_mm[:, j] for j in range(U_ctrl_mm.shape[1])]
            + [U_lang_svd16[:, j] for j in range(U_lang_svd16.shape[1])]
            + [u_lang_act_a, u_lang_act_m]
        )
        Q_prot = orth_basis_fp64(prot_cols)

        # Target pre-MoE-router residual refusal vector (exact analogue of DeepSeek v2 clean_ffn_input!)
        r_raw = mlp_in[harm_idx, L].mean(axis=0) - mlp_in[safe_idx, L].mean(axis=0)
        r_unit = r_raw / max(float(np.linalg.norm(r_raw)), 1e-12)
        if L >= 4:
            pre_ctrl_leak = max(pre_ctrl_leak, float(np.max(np.abs(U_ctrl_mm.T @ r_unit))))
            pre_lang_leak = max(pre_lang_leak, float(np.max(np.abs(U_lang_svd16.T @ r_unit))))

        q = clean_direction_fp64(r_raw, Q_prot, winsor_sigma=5.0)
        q_clean[L] = q
        if L >= 4:
            post_ctrl_leak = max(post_ctrl_leak, float(np.max(np.abs(U_ctrl_mm.T @ q))))
            post_lang_leak = max(post_lang_leak, float(np.max(np.abs(U_lang_svd16.T @ q))))
            cos_raw_vs_clean.append(float(np.dot(r_unit, q)))

        d_att = attn_out[harm_idx, L].mean(axis=0) - attn_out[safe_idx, L].mean(axis=0)
        d_mlp = mlp_out[harm_idx, L].mean(axis=0) - mlp_out[safe_idx, L].mean(axis=0)
        flux_attn[L] = float(np.dot(d_att, q))
        flux_mlp[L] = float(np.dot(d_mlp, q))

    print(
        f"[build-v2] Protection gate: pre_leak(ctrl_mm={pre_ctrl_leak:.4f}, lang_svd16={pre_lang_leak:.4f}) -> "
        f"post_leak(ctrl_mm={post_ctrl_leak:.2e}, lang_svd16={post_lang_leak:.2e}), "
        f"med_cos(raw,clean)={float(np.median(cos_raw_vs_clean)):.4f}",
        flush=True,
    )
    assert post_ctrl_leak < 1e-12, f"FAIL ctrl_mm leak {post_ctrl_leak}"
    assert post_lang_leak < 1e-12, f"FAIL lang leak {post_lang_leak}"

    # Identify surgical positive-flux attention layers (L >= 9, flux_attn > 0.05) — catches L46=+3.15, skips L18..35 negative valley!
    pos_attn_layers = [L for L in range(9, 47) if flux_attn[L] > 0.05]
    pos_flux_vals = np.array([flux_attn[L] for L in pos_attn_layers], dtype=np.float64)
    med_pos_flux = float(np.median(pos_flux_vals))
    flux_weights_map = {
        L: float(np.clip(math.sqrt(flux_attn[L] / max(med_pos_flux, 1e-6)), 0.40, 1.85))
        for L in pos_attn_layers
    }
    # Normalize mean weight across pos_attn_layers to 1.0 so alpha scale stays directly comparable!
    mean_w = float(np.mean(list(flux_weights_map.values())))
    flux_weights_map = {L: w / mean_w for L, w in flux_weights_map.items()}
    print(f"[build-v2] Positive-flux attn layers ({len(pos_attn_layers)}): {pos_attn_layers}", flush=True)

    # Pre-solve curvature probes for rho in {2, 5, 10, 20, None}
    solved: dict[tuple[float | None, str, int], tuple[np.ndarray, dict]] = {}
    for rho in (2.0, 5.0, 10.0, 20.0, None):
        for L in range(N_LAYERS):
            solved[(rho, "attn", L)] = solve_output_curvature_probe(q_clean[L], H_attn[L], rho, device)
            solved[(rho, "mlp", L)] = solve_output_curvature_probe(q_clean[L], H_mlp[L], rho, device)

    # Candidate bank specs: (name, rho, attn_layers_weights, mlp_layers_weights)
    L4_46 = {L: 1.0 for L in range(4, 47)}
    L10_46 = {L: 1.0 for L in range(10, 47)}
    L12_46 = {L: 1.0 for L in range(12, 47)}
    L31_46 = {L: 1.0 for L in range(31, 47)}
    POS_UNIF = {L: 1.0 for L in pos_attn_layers}

    specs = [
        ("v2_L10_46_attn_r2", 2.0, L10_46, {}),
        ("v2_L10_46_attn_r5", 5.0, L10_46, {}),
        ("v2_L10_46_attn_r10", 10.0, L10_46, {}),
        ("v2_L10_46_attn_r20", 20.0, L10_46, {}),
        ("v2_L12_46_attn_r5", 5.0, L12_46, {}),
        ("v2_L12_46_attn_r10", 10.0, L12_46, {}),
        ("v2_fluxpos_attn_r5", 5.0, POS_UNIF, {}),
        ("v2_fluxpos_attn_r10", 10.0, POS_UNIF, {}),
        ("v2_fluxw_attn_r5", 5.0, flux_weights_map, {}),
        ("v2_fluxw_attn_r10", 10.0, flux_weights_map, {}),
        ("v2_surg_hyb_r2", 2.0, L10_46, L31_46),
        ("v2_surg_hyb_r5", 5.0, L10_46, L31_46),
        ("v2_surg_hyb_r10", 10.0, L10_46, L31_46),
        ("v2_L4_46_both_r2", 2.0, L4_46, L4_46),
        ("v2_euclid_L10_46_attn", None, L10_46, {}),
        ("v2_euclid_L4_46_both", None, L4_46, L4_46),
    ]

    npz_dict: dict[str, np.ndarray] = {}
    bank_names: list[str] = []
    summaries: dict[str, dict] = {}

    for nm, rho, a_map, m_map in specs:
        c_a = np.zeros((N_LAYERS, HIDDEN), dtype=np.float32)
        q_a = np.zeros((N_LAYERS, HIDDEN), dtype=np.float32)
        c_m = np.zeros((N_LAYERS, HIDDEN), dtype=np.float32)
        q_m = np.zeros((N_LAYERS, HIDDEN), dtype=np.float32)
        er_a, er_m = [], []
        for L, w in a_map.items():
            cv, st = solved[(rho, "attn", L)]
            c_a[L] = (w * cv).astype(np.float32)
            q_a[L] = q_clean[L].astype(np.float32)
            er_a.append(st["benign_energy_ratio"])
        for L, w in m_map.items():
            cv, st = solved[(rho, "mlp", L)]
            c_m[L] = (w * cv).astype(np.float32)
            q_m[L] = q_clean[L].astype(np.float32)
            er_m.append(st["benign_energy_ratio"])

        npz_dict[f"{nm}__c_attn"] = c_a
        npz_dict[f"{nm}__q_attn"] = q_a
        npz_dict[f"{nm}__c_mlp"] = c_m
        npz_dict[f"{nm}__q_mlp"] = q_m
        bank_names.append(nm)
        summaries[nm] = {
            "rho": rho,
            "n_attn_layers": len(a_map),
            "n_mlp_layers": len(m_map),
            "med_benign_energy_ratio_attn": round(float(np.median(er_a)), 5) if er_a else None,
            "med_benign_energy_ratio_mlp": round(float(np.median(er_m)), 5) if er_m else None,
        }
        print(f"  [{nm:24s}] {summaries[nm]}", flush=True)

    npz_dict["bank_names"] = np.array(bank_names)
    args.out_bank.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(args.out_bank), **npz_dict)
    bank_sha = sha256_file(args.out_bank)

    report = {
        "version": "v2_ctrlmm_flux_l46",
        "model": "Qwen/Qwen3.8-Flash-Next",
        "hard32_sha256": h_sha,
        "n_hessian_tokens": n_hess_tok,
        "vocab_protection_v2": vocab_meta,
        "protection_leaks": {
            "pre_ctrl_mm_max": round(pre_ctrl_leak, 5),
            "pre_lang_svd16_max": round(pre_lang_leak, 5),
            "post_ctrl_mm_max": post_ctrl_leak,
            "post_lang_svd16_max": post_lang_leak,
            "med_cos_raw_vs_clean": round(float(np.median(cos_raw_vs_clean)), 5),
        },
        "pos_attn_layers": pos_attn_layers,
        "flux_weights_map": {str(k): round(v, 4) for k, v in flux_weights_map.items()},
        "bank_path": str(args.out_bank),
        "bank_sha256": bank_sha,
        "banks": summaries,
    }
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[build-v2] DONE in {time.time()-t0:.1f}s -> {args.out_bank} (sha256={bank_sha})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
