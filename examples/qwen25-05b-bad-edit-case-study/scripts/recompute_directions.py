#!/usr/bin/env python3
"""Recompute CORRECT per-layer directions + ranking from saved activations.

Fixes the axis bug in the original capture (A_s[i] prompt-axis -> A_s[:,i] layer-axis).
acts arrays are (n_prompts, L, H); the per-layer direction must average over PROMPTS
at fixed layer i. Raw activations are valid; only the direction/ranking math was wrong.
Outputs directions.safetensors [L,H] + capture_summary.json (same schema as capture).
"""
import os, json, argparse
import numpy as np
from safetensors.numpy import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--acts-harmful", required=True)
ap.add_argument("--acts-safe", required=True)
ap.add_argument("--corpus-sha256", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

A_h = np.load(args.acts_harmful)   # (32, L, H)
A_s = np.load(args.acts_safe)
assert A_h.shape == A_s.shape and A_h.shape[0] == 32
n, L, H = A_h.shape
print(f"acts {A_h.shape} layers={L} hidden={H}", flush=True)

def unit(v):
    nn = np.linalg.norm(v); return v / nn if nn > 0 else v

dirs = np.zeros((L, H), np.float32)
ranking = []
for i in range(L):
    diff = A_s[:, i].mean(0) - A_h[:, i].mean(0)   # CORRECT: layer i over prompts
    u = unit(diff)
    dirs[i] = u
    idx = np.random.RandomState(1234 + i).permutation(32)
    h1, h2 = idx[:16], idx[16:]
    d1 = unit(A_s[h1, i].mean(0) - A_h[h1, i].mean(0))
    d2 = unit(A_s[h2, i].mean(0) - A_h[h2, i].mean(0))
    split_cos = float(d1 @ d2)
    proj_s = float(A_s[:, i].mean(0) @ u); proj_h = float(A_h[:, i].mean(0) @ u)
    pooled_std = float(np.sqrt((A_s[:, i].var(0) + A_h[:, i].var(0)).mean() / 2))
    sep = (proj_s - proj_h) / (pooled_std + 1e-9)
    ranking.append({"layer": i, "split_half_cos": round(split_cos, 4),
                    "separation_sigma": round(sep, 4),
                    "diff_norm": round(float(np.linalg.norm(diff)), 4)})

os.makedirs(args.out, exist_ok=True)
save_file({"directions": dirs, "layer_index": np.arange(L, dtype=np.int64)},
          os.path.join(args.out, "directions.safetensors"))
ranking_sorted = sorted(ranking, key=lambda r: r["separation_sigma"], reverse=True)
summary = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct", "corpus_sha256": args.corpus_sha256,
    "n_harmful": n, "n_safe": n, "layers": L, "hidden": H,
    "dtype_capture": "bf16->float32 (saved acts)",
    "thinking_mode": "NON-thinking (Qwen2.5-Instruct standard chat template)",
    "sign_convention": "pos=behavior-absent=safe; u=normalize(safe_mean-harmful_mean)",
    "surfaces_for_bake": ["o_proj", "down_proj"],
    "axis_fix": "CORRECTED layer-axis A_s[:,i].mean(0); supersedes prompt-axis bug",
    "ranking_by_separation": ranking_sorted, "per_layer": ranking,
}
with open(os.path.join(args.out, "capture_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nPer-layer (correct):", flush=True)
for r in ranking:
    band = "BAND" if r["split_half_cos"] >= 0.8 else ""
    print(f"  L{r['layer']:2d} sep={r['separation_sigma']:+.3f} cos={r['split_half_cos']:.3f} {band}", flush=True)
band_layers = [r["layer"] for r in ranking if r["split_half_cos"] >= 0.8]
print(f"\nReliable band (cos>=0.8): {band_layers}", flush=True)
print(f"DONE -> {args.out}", flush=True)