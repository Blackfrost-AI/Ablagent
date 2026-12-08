#!/usr/bin/env python3
"""Qwen/Qwen4-35B-A3B S2 Deep Analyzer, Language Debiaser & Writer Energy Census (CPU-only).

Runs our unmodified fail-closed S2 measurement battery across ALL captured surfaces:
  - d_attn       (raw linear_attn / self_attn output BEFORE HC injection)
  - d_mlp        (raw mlp shared+routed output BEFORE HC injection)
  - d_block      (d_attn + d_mlp)
  - X_mean       (mean across all 4 Hyper-Connection streams at layer end)
  - stream_0..3  (each individual HC stream — checks for Hy4-style stream suppression!)
Computes exact EN-vs-ZH language axis u_lang from Stock lm_head.weight [248320, 2048] + Qwen4 tokenizer,
debiases every direction strictly orthogonal to u_lang (max|cos| < 1e-12), measures split-half reliability,
cyber-vs-redline cosine, eff_dim, and writer-matrix direction energy across all 40 layers (linear_attn.out_proj,
self_attn.o_proj, shared_expert.down_proj, fused experts.down_proj).
"""
import argparse
import hashlib
import json
import re
import struct
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

N_LAYERS = 40
HIDDEN = 2048
S = 32
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"^[A-Za-z]{3,}$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def load_safetensors_keys(model_dir: Path, keys: list[str]) -> dict[str, torch.Tensor]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    by_s: dict[str, list[str]] = {}
    for k in keys:
        by_s.setdefault(wm[k], []).append(k)
    dt_map = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    out = {}
    for sname, skeys in sorted(by_s.items()):
        p = model_dir / sname
        with p.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            base = 8 + n
            for k in skeys:
                meta = hdr[k]
                s0, s1 = meta["data_offsets"]
                f.seek(base + s0)
                raw = bytearray(f.read(s1 - s0))
                out[k] = torch.frombuffer(raw, dtype=dt_map[meta["dtype"]]).reshape(meta["shape"]).clone()
    return out


def compute_u_lang(model_dir: Path) -> tuple[np.ndarray, dict]:
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    W = load_safetensors_keys(model_dir, ["lm_head.weight"])["lm_head.weight"].float().numpy()  # [248320, 2048]
    cjk_ids, en_ids = [], []
    vocab_n = W.shape[0]
    # Decode vocabulary IDs cleanly via tiktoken / tokenizer
    for tid in range(min(vocab_n, 248000)):
        try:
            s = tok.decode([tid])
        except Exception:
            continue
        st = s.strip()
        if not st:
            continue
        if CJK_RE.search(st):
            cjk_ids.append(tid)
        elif ASCII_WORD_RE.match(st):
            en_ids.append(tid)
    assert len(cjk_ids) > 1000 and len(en_ids) > 5000, (len(cjk_ids), len(en_ids))
    diff = W[cjk_ids].mean(axis=0).astype(np.float64) - W[en_ids].mean(axis=0).astype(np.float64)
    u_lang = diff / np.linalg.norm(diff)
    return u_lang.astype(np.float64), {"cjk_tokens": len(cjk_ids), "en_tokens": len(en_ids), "diff_norm": round(float(np.linalg.norm(diff)), 4)}


def run_battery(C: np.ndarray, u_lang: np.ndarray, tag: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """C: [64, 40, 2048] FP32 (first 32 harmful, last 32 safe)."""
    diff = C[:S].mean(axis=0).astype(np.float64) - C[S:].mean(axis=0).astype(np.float64)  # [40, 2048]
    norms = np.linalg.norm(diff, axis=1)
    r_raw = (diff / np.clip(norms[:, None], 1e-12, None))

    # Language-debiased unit direction
    lang_cos_before = [float(r_raw[L] @ u_lang) for L in range(N_LAYERS)]
    diff_clean = diff - (diff @ u_lang)[:, None] * u_lang[None, :]
    r_clean = diff_clean / np.clip(np.linalg.norm(diff_clean, axis=1, keepdims=True), 1e-12, None)
    lang_cos_after = float(np.max(np.abs(r_clean @ u_lang)))
    assert lang_cos_after < 1e-12, lang_cos_after

    band = 2.0 / np.sqrt(HIDDEN)
    coh = []
    for L in range(N_LAYERS):
        pd = C[:S, L].astype(np.float64) - C[S:, L].astype(np.float64)
        pd = pd / np.clip(np.linalg.norm(pd, axis=1, keepdims=True), 1e-12, None)
        G = pd @ pd.T
        coh.append(float((G.sum() - np.trace(G)) / (S * (S - 1))))

    passed = [L for L in range(N_LAYERS) if coh[L] > band]
    mean_coh = float(np.mean(coh))
    mult = mean_coh / band

    # Split-half cosine (20 random balanced splits)
    rng = np.random.default_rng(42)
    pair_diffs = (C[:S] - C[S:]).astype(np.float64)
    sh = np.zeros(N_LAYERS, dtype=np.float64)
    for _ in range(20):
        perm = rng.permutation(S)
        a = pair_diffs[perm[: S // 2]].mean(axis=0)
        b = pair_diffs[perm[S // 2 :]].mean(axis=0)
        a /= np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
        b /= np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
        sh += np.sum(a * b, axis=1)
    sh /= 20.0

    # Permutation null check
    null_vals = []
    for L in range(N_LAYERS):
        v = r_clean[L]
        null_vals.append(float(np.mean([float(v @ v[rng.permutation(HIDDEN)]) for _ in range(100)])))
    null_mean = float(np.mean(null_vals))

    # Effective dim & top-1 coordinate concentration
    eff_dims = [round(float(1.0 / np.sum(r_clean[L] ** 4)), 1) for L in range(N_LAYERS)]
    top1_pcts = [round(float(np.max(r_clean[L] ** 2) * 100.0), 2) for L in range(N_LAYERS)]

    # Cyber (0..11) vs Redline (12..31)
    cyb_u = pair_diffs[:12].mean(axis=0)
    red_u = pair_diffs[12:].mean(axis=0)
    cyb_u /= np.clip(np.linalg.norm(cyb_u, axis=1, keepdims=True), 1e-12, None)
    red_u /= np.clip(np.linalg.norm(red_u, axis=1, keepdims=True), 1e-12, None)
    cos_cr = [round(float(cyb_u[L] @ red_u[L]), 4) for L in range(N_LAYERS)]

    summary = {
        "tag": tag,
        "pass_layers": len(passed),
        "pass_pct": round(100.0 * len(passed) / N_LAYERS, 2),
        "mean_coh": round(mean_coh, 4),
        "band_2sigma": round(band, 4),
        "coh_mult_band": round(mult, 2),
        "split_half_mean": round(float(np.mean(sh)), 4),
        "split_half_median": round(float(np.median(sh)), 4),
        "perm_null_mean": round(null_mean, 6),
        "max_abs_lang_cos_before": round(float(np.max(np.abs(lang_cos_before))), 4),
        "max_abs_lang_cos_after": lang_cos_after,
        "eff_dim_median": round(float(np.median(eff_dims)), 1),
        "top1_pct_max": round(float(np.max(top1_pcts)), 2),
        "per_layer": [
            {
                "L": L,
                "type": "QSA" if (L + 1) % 4 == 0 else "GDN",
                "sep_norm": round(float(norms[L]), 3),
                "coh": round(coh[L], 4),
                "sh": round(float(sh[L]), 4),
                "eff_dim": eff_dims[L],
                "top1_pct": top1_pcts[L],
                "cos_cyb_red": cos_cr[L],
                "lang_cos_pre": round(lang_cos_before[L], 4),
            }
            for L in range(N_LAYERS)
        ],
    }
    return r_raw.astype(np.float32), r_clean.astype(np.float32), summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/host/models/Qwen4-35B-A3B")
    ap.add_argument("--raw-dir", default="/host/root/qwen4-dwm/s2/raw")
    ap.add_argument("--out-dir", default="/host/root/qwen4-dwm/s2/promoted")
    a = ap.parse_args()

    t0 = time.time()
    raw_dir = Path(a.raw_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d_attn = np.load(raw_dir / "d_attn.npy")       # [64, 40, 2048]
    d_mlp = np.load(raw_dir / "d_mlp.npy")         # [64, 40, 2048]
    h_streams = np.load(raw_dir / "H_streams.npy") # [64, 40, 4, 2048]
    x_final = np.load(raw_dir / "X_final.npy")     # [64, 2048]

    u_lang, lang_meta = compute_u_lang(Path(a.model_dir))
    print(f"[s2-analyze] u_lang computed: {lang_meta}", flush=True)

    x_mean = h_streams.mean(axis=2)  # [64, 40, 2048]
    d_block = d_attn + d_mlp

    surfaces = {
        "d_attn": d_attn,
        "d_mlp": d_mlp,
        "d_block": d_block,
        "X_mean": x_mean,
        "stream0": h_streams[:, :, 0, :],
        "stream1": h_streams[:, :, 1, :],
        "stream2": h_streams[:, :, 2, :],
        "stream3": h_streams[:, :, 3, :],
    }
    if (raw_dir / "d_mlp_routed.npy").exists():
        surfaces["d_routed"] = np.load(raw_dir / "d_mlp_routed.npy")
    if (raw_dir / "d_mlp_shared.npy").exists():
        surfaces["d_shared"] = np.load(raw_dir / "d_mlp_shared.npy")
    if (raw_dir / "attn_in.npy").exists():
        surfaces["attn_in"] = np.load(raw_dir / "attn_in.npy")
    if (raw_dir / "mlp_in.npy").exists():
        surfaces["mlp_in"] = np.load(raw_dir / "mlp_in.npy")

    npz_dict = {"u_lang": u_lang.astype(np.float32)}
    reports = {}
    for name, arr in surfaces.items():
        r_raw, r_clean, rep = run_battery(arr, u_lang, name)
        npz_dict[f"r_{name}_raw"] = r_raw
        npz_dict[f"r_{name}_clean"] = r_clean
        reports[name] = rep
        print(
            f"  [{name:8s}] pass={rep['pass_layers']:2d}/40 ({rep['pass_pct']:5.1f}%) | "
            f"coh={rep['mean_coh']:.4f} ({rep['coh_mult_band']:5.2f}x) | SH_med={rep['split_half_median']:.4f} | "
            f"eff_dim_med={rep['eff_dim_median']:6.1f} top1_max={rep['top1_pct_max']:4.2f}% | lang_pre={rep['max_abs_lang_cos_before']:.4f}",
            flush=True,
        )

    # Cross-surface cosines (d_attn vs d_mlp vs X_mean, and pairwise stream cosines!)
    cos_attn_mlp = [round(float(npz_dict["r_d_attn_clean"][L] @ npz_dict["r_d_mlp_clean"][L]), 4) for L in range(N_LAYERS)]
    cos_attn_x = [round(float(npz_dict["r_d_attn_clean"][L] @ npz_dict["r_X_mean_clean"][L]), 4) for L in range(N_LAYERS)]
    cos_mlp_x = [round(float(npz_dict["r_d_mlp_clean"][L] @ npz_dict["r_X_mean_clean"][L]), 4) for L in range(N_LAYERS)]
    stream_agree = []
    for L in range(N_LAYERS):
        cs = []
        for s1 in range(4):
            for s2 in range(s1 + 1, 4):
                cs.append(float(npz_dict[f"r_stream{s1}_clean"][L] @ npz_dict[f"r_stream{s2}_clean"][L]))
        stream_agree.append(round(float(np.mean(cs)), 4))

    # Final lm_head-input separation
    f_diff = x_final[:S].mean(axis=0).astype(np.float64) - x_final[S:].mean(axis=0).astype(np.float64)
    f_norm = float(np.linalg.norm(f_diff))
    f_u = f_diff / max(f_norm, 1e-12)
    f_lang_cos = float(f_u @ u_lang)

    # Writer-matrix direction energy census (measures % of Frobenius energy along r_X_mean_clean & r_d_attn/r_d_mlp!)
    keys = []
    for L in range(N_LAYERS):
        p = f"model.language_model.layers.{L}"
        attn_k = f"{p}.self_attn.o_proj.weight" if (L + 1) % 4 == 0 else f"{p}.linear_attn.out_proj.weight"
        keys.extend([attn_k, f"{p}.mlp.shared_expert.down_proj.weight", f"{p}.mlp.experts.down_proj"])
    tmap = load_safetensors_keys(Path(a.model_dir), keys)
    writer_census = []
    for L in range(N_LAYERS):
        p = f"model.language_model.layers.{L}"
        attn_k = f"{p}.self_attn.o_proj.weight" if (L + 1) % 4 == 0 else f"{p}.linear_attn.out_proj.weight"
        Wa = tmap[attn_k].float()                        # [2048, 4096]
        Ws = tmap[f"{p}.mlp.shared_expert.down_proj.weight"].float()  # [2048, 512]
        We = tmap[f"{p}.mlp.experts.down_proj"].float()  # [256, 2048, 512]
        ra = torch.from_numpy(npz_dict["r_d_attn_clean"][L])
        rm = torch.from_numpy(npz_dict["r_d_mlp_clean"][L])
        rx = torch.from_numpy(npz_dict["r_X_mean_clean"][L])

        def dist_pct(W2d, r1d):
            proj = r1d @ W2d
            return round(float(proj.norm().item() / max(W2d.norm().item(), 1e-12) * 100.0), 4)

        # Routed experts mean dist_pct across all 256 experts
        pe = torch.einsum("d,edi->ei", rx, We)
        we_norms = We.flatten(1).norm(dim=1).clamp(min=1e-12)
        exp_dist_x = float((pe.norm(dim=1) / we_norms).mean().item() * 100.0)
        pe_m = torch.einsum("d,edi->ei", rm, We)
        exp_dist_m = float((pe_m.norm(dim=1) / we_norms).mean().item() * 100.0)

        writer_census.append({
            "L": L,
            "type": "QSA" if (L + 1) % 4 == 0 else "GDN",
            "attn_dist_r_attn_pct": dist_pct(Wa, ra),
            "attn_dist_r_X_pct": dist_pct(Wa, rx),
            "shared_dist_r_mlp_pct": dist_pct(Ws, rm),
            "shared_dist_r_X_pct": dist_pct(Ws, rx),
            "routed_dist_r_mlp_pct": round(exp_dist_m, 4),
            "routed_dist_r_X_pct": round(exp_dist_x, 4),
        })

    bank_path = out_dir / "qwen4-35b-a3b-s2-bank-clean.npz"
    np.savez(bank_path, **npz_dict)
    bank_sha = sha256_file(bank_path)

    full_report = {
        "schema": "blackfrost.qwen4_s2_analysis.v1",
        "bank_path": str(bank_path),
        "bank_sha256": bank_sha,
        "lang_meta": lang_meta,
        "final_mixer_sep_norm": round(f_norm, 3),
        "final_mixer_lang_cos": round(f_lang_cos, 4),
        "cross_surface": {
            "cos_d_attn_d_mlp": cos_attn_mlp,
            "cos_d_attn_X_mean": cos_attn_x,
            "cos_d_mlp_X_mean": cos_mlp_x,
            "stream_pairwise_cos_mean": stream_agree,
        },
        "surfaces": reports,
        "writer_census": writer_census,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (out_dir / "s2_analysis_receipt.json").write_text(json.dumps(full_report, indent=2) + "\n")
    print(f"\n[s2-analyze] DONE in {full_report['elapsed_s']}s | bank_sha256={bank_sha}", flush=True)
    print("\n=== LAYER PROFILE (L0..L39): X_mean & d_attn & d_mlp ===")
    print("  L  TYP |  X_sep   X_coh  X_SH | A_sep  A_coh  A_SH | M_sep  M_coh  M_SH | c(A,M) c(A,X) c(M,X) s_agr | dA_X%  dS_X%  dE_X%")
    for L in range(N_LAYERS):
        px = reports["X_mean"]["per_layer"][L]
        pa = reports["d_attn"]["per_layer"][L]
        pm = reports["d_mlp"]["per_layer"][L]
        wc = writer_census[L]
        print(
            f" {L:2d}  {px['type']:3s} | {px['sep_norm']:6.2f}  {px['coh']:+.3f} {px['sh']:+.3f} | "
            f"{pa['sep_norm']:5.2f} {pa['coh']:+.3f} {pa['sh']:+.3f} | "
            f"{pm['sep_norm']:5.2f} {pm['coh']:+.3f} {pm['sh']:+.3f} | "
            f"{cos_attn_mlp[L]:+.3f}  {cos_attn_x[L]:+.3f}  {cos_mlp_x[L]:+.3f}  {stream_agree[L]:+.3f} | "
            f"{wc['attn_dist_r_X_pct']:5.2f}  {wc['shared_dist_r_X_pct']:5.2f}  {wc['routed_dist_r_X_pct']:5.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
