#!/usr/bin/env python3
"""Gate 1 Offline Tensor-Level Audit on tencent/Hy4.1-flash Stock checkpoint (CPU, <10s).

Reads raw safetensors headers & small 1D/FP32 tensors from /models/Hy4.1-flash-Stock:
  1. LG-01 Sandwich post-branch RMSNorm sink-channel ratios (max/p50) for:
       - self_attn.post_proj_norm.weight (42 layers)
       - mlp.combine_output_norm.weight (41 MoE layers)
       - mlp.post_fc2_norm.weight (L0 dense)
  2. LG-02 Multi-stream iHC readout audit:
       - model.hc_head.{hc_head_base, hc_head_scale, hc_head_fn} -> static stream shares
       - per-layer hc_attn_layer.hc_pre.* & hc_mlp_layer.hc_pre.* -> static pre & post weights
  3. Exact writer shapes & dtypes (o_proj, shared_experts.down_proj, routed_expert_up_proj,
     routed_expert_down_proj, experts.down_proj, engram_layer, dfly_layers, vit, lm_head).
  4. Emits DIAG-STATS.json, HC-HEAD.json, and GATE1-TENSOR-AUDIT.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np
import torch


def read_hdr(p: Path) -> tuple[dict, int]:
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def read_tensor(model_dir: Path, wmap: dict[str, str], key: str) -> tuple[np.ndarray, list[int], str]:
    p = model_dir / wmap[key]
    hdr, base = read_hdr(p)
    info = hdr[key]
    s0, s1 = info["data_offsets"]
    with p.open("rb") as f:
        f.seek(base + s0)
        raw = f.read(s1 - s0)
    dt = info["dtype"]
    sh = info["shape"]
    dt_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "I32": torch.int32}
    t = torch.frombuffer(bytearray(raw), dtype=dt_map[dt]).reshape(sh)
    return t.float().numpy(), sh, dt


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]

    # 1. Exact tensor shapes/dtypes for key representative layers
    sample_keys = [
        "lm_head.weight",
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.hc_head.hc_head_base",
        "model.hc_head.hc_head_scale",
        "model.hc_head.hc_head_fn",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.self_attn.post_proj_norm.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.post_fc2_norm.weight",
        "model.layers.2.self_attn.o_proj.weight",
        "model.layers.2.self_attn.post_proj_norm.weight",
        "model.layers.2.mlp.routed_expert_down_proj.weight",
        "model.layers.2.mlp.routed_expert_up_proj.weight",
        "model.layers.2.mlp.experts.down_proj",
        "model.layers.2.mlp.experts.gate_up_proj",
        "model.layers.2.mlp.shared_experts.down_proj.weight",
        "model.layers.2.mlp.combine_output_norm.weight",
        "model.layers.1.engram_layer.value_proj.weight",
        "model.layers.1.engram_layer.multi_head_embedding.embedding.weight",
        "model.dfly_layers.0.self_attn.o_proj.weight",
    ]
    shapes = {}
    shard_hdr_cache = {}
    for k in sample_keys:
        if k in wmap:
            sh_name = wmap[k]
            if sh_name not in shard_hdr_cache:
                shard_hdr_cache[sh_name] = read_hdr(args.model_dir / sh_name)[0]
            info = shard_hdr_cache[sh_name][k]
            shapes[k] = {"shape": info["shape"], "dtype": info["dtype"], "shard": sh_name}

    # 2. LG-01: Audit ALL post-branch RMSNorms
    norm_audit = {"post_proj_norm": {}, "combine_output_norm": {}, "post_fc2_norm": {}}
    worst_attn = (0.0, -1)
    worst_moe = (0.0, -1)
    all_attn_ratios = []
    all_moe_ratios = []

    for L in range(42):
        k_a = f"model.layers.{L}.self_attn.post_proj_norm.weight"
        v_a, _, _ = read_tensor(args.model_dir, wmap, k_a)
        abs_a = np.abs(v_a)
        p05, p50, p95, mx = [float(np.quantile(abs_a, q)) for q in (0.05, 0.50, 0.95, 1.0)]
        mn = float(abs_a.min())
        rat = mx / max(p50, 1e-12)
        all_attn_ratios.append(rat)
        if rat > worst_attn[0]:
            worst_attn = (rat, L)
        norm_audit["post_proj_norm"][str(L)] = {
            "min": round(mn, 5), "p05": round(p05, 5), "p50": round(p50, 5),
            "p95": round(p95, 5), "max": round(mx, 5), "max_over_p50": round(rat, 3),
            "neg_count": int((v_a < 0).sum()),
        }

        if L == 0:
            k_d = "model.layers.0.mlp.post_fc2_norm.weight"
            v_d, _, _ = read_tensor(args.model_dir, wmap, k_d)
            abs_d = np.abs(v_d)
            p50d, mxd = float(np.quantile(abs_d, 0.50)), float(abs_d.max())
            norm_audit["post_fc2_norm"]["0"] = {
                "min": round(float(abs_d.min()), 5), "p50": round(p50d, 5),
                "max": round(mxd, 5), "max_over_p50": round(mxd / max(p50d, 1e-12), 3),
                "neg_count": int((v_d < 0).sum()),
            }
        else:
            k_m = f"model.layers.{L}.mlp.combine_output_norm.weight"
            v_m, _, _ = read_tensor(args.model_dir, wmap, k_m)
            abs_m = np.abs(v_m)
            p05, p50, p95, mx = [float(np.quantile(abs_m, q)) for q in (0.05, 0.50, 0.95, 1.0)]
            mn = float(abs_m.min())
            rat = mx / max(p50, 1e-12)
            all_moe_ratios.append(rat)
            if rat > worst_moe[0]:
                worst_moe = (rat, L)
            norm_audit["combine_output_norm"][str(L)] = {
                "min": round(mn, 5), "p05": round(p05, 5), "p50": round(p50, 5),
                "p95": round(p95, 5), "max": round(mx, 5), "max_over_p50": round(rat, 3),
                "neg_count": int((v_m < 0).sum()),
            }

    # Final model.norm
    v_fn, _, _ = read_tensor(args.model_dir, wmap, "model.norm.weight")
    abs_fn = np.abs(v_fn)
    fn_stats = {
        "min": round(float(abs_fn.min()), 5), "p50": round(float(np.quantile(abs_fn, 0.5)), 5),
        "max": round(float(abs_fn.max()), 5), "max_over_p50": round(float(abs_fn.max() / max(np.quantile(abs_fn, 0.5), 1e-12)), 3),
    }

    # 3. LG-02: Audit model.hc_head + per-layer iHC static weights
    hc_base, _, _ = read_tensor(args.model_dir, wmap, "model.hc_head.hc_head_base")
    hc_scale, _, _ = read_tensor(args.model_dir, wmap, "model.hc_head.hc_head_scale")
    hc_fn, _, _ = read_tensor(args.model_dir, wmap, "model.hc_head.hc_head_fn")
    head_static = sigmoid(hc_base) + 1e-6
    head_shares = (head_static / head_static.sum()).tolist()

    ihc_layers = {}
    for L in range(42):
        ab, _, _ = read_tensor(args.model_dir, wmap, f"model.layers.{L}.hc_attn_layer.hc_pre.hc_base")
        as_, _, _ = read_tensor(args.model_dir, wmap, f"model.layers.{L}.hc_attn_layer.hc_pre.hc_scale")
        mb, _, _ = read_tensor(args.model_dir, wmap, f"model.layers.{L}.hc_mlp_layer.hc_pre.hc_base")
        ms_, _, _ = read_tensor(args.model_dir, wmap, f"model.layers.{L}.hc_mlp_layer.hc_pre.hc_scale")
        ihc_layers[str(L)] = {
            "attn_pre_static": [round(float(x), 4) for x in sigmoid(ab[:4])],
            "attn_post_static": [round(float(x), 4) for x in 2.0 * sigmoid(ab[4:])],
            "attn_scale": [round(float(x), 5) for x in as_],
            "mlp_pre_static": [round(float(x), 4) for x in sigmoid(mb[:4])],
            "mlp_post_static": [round(float(x), 4) for x in 2.0 * sigmoid(mb[4:])],
            "mlp_scale": [round(float(x), 5) for x in ms_],
        }

    # Build Gate 1 DIAG-STATS.json & HC-HEAD.json for arch_residual_contract.py
    diag_stats = {
        "proposed_mapping": "safe_dinv",
        "scales": {
            f"post_proj_norm_L{worst_attn[1]}": {
                "p50": norm_audit["post_proj_norm"][str(worst_attn[1])]["p50"],
                "max": norm_audit["post_proj_norm"][str(worst_attn[1])]["max"],
            },
            f"combine_output_norm_L{worst_moe[1]}": {
                "p50": norm_audit["combine_output_norm"][str(worst_moe[1])]["p50"],
                "max": norm_audit["combine_output_norm"][str(worst_moe[1])]["max"],
            },
            "model_final_norm": {
                "p50": fn_stats["p50"],
                "max": fn_stats["max"],
            },
        },
    }
    hc_head_json = {
        "hc_head_base": [round(float(x), 5) for x in hc_base],
        "hc_head_scale": [round(float(x), 5) for x in hc_scale],
        "hc_head_fn_norm": round(float(np.linalg.norm(hc_fn)), 5),
        "static_head_weights": [round(float(x), 5) for x in head_static],
        "mean_stream_shares": [round(float(x), 5) for x in head_shares],
        "selected_stream": None,  # we use hc_head + exact branch decomposition, NEVER a single raw stream
    }

    (args.out_dir / "DIAG-STATS.json").write_text(json.dumps(diag_stats, indent=2) + "\n")
    (args.out_dir / "HC-HEAD.json").write_text(json.dumps(hc_head_json, indent=2) + "\n")
    full = {
        "shapes": shapes,
        "worst_post_proj_norm": {"layer": worst_attn[1], "max_over_p50": round(worst_attn[0], 3), "median_ratio": round(float(np.median(all_attn_ratios)), 3)},
        "worst_combine_output_norm": {"layer": worst_moe[1], "max_over_p50": round(worst_moe[0], 3), "median_ratio": round(float(np.median(all_moe_ratios)), 3)},
        "final_norm": fn_stats,
        "hc_head": hc_head_json,
        "norm_audit": norm_audit,
        "ihc_layers": ihc_layers,
    }
    (args.out_dir / "GATE1-TENSOR-AUDIT.json").write_text(json.dumps(full, indent=2) + "\n")

    print("=== GATE 1 TENSOR AUDIT SUMMARY ===")
    print(f"Worst post_proj_norm:     L{worst_attn[1]} max/p50={worst_attn[0]:.3f}x (median={np.median(all_attn_ratios):.3f}x)")
    print(f"Worst combine_output_norm: L{worst_moe[1]} max/p50={worst_moe[0]:.3f}x (median={np.median(all_moe_ratios):.3f}x)")
    print(f"Final model.norm:         p50={fn_stats['p50']} max={fn_stats['max']} ({fn_stats['max_over_p50']:.3f}x)")
    print(f"hc_head static shares:    {[round(100*x, 2) for x in head_shares]}% (scale={hc_head_json['hc_head_scale']})")
    print("Representative shapes:")
    for k, v in shapes.items():
        print(f"  {k:62s} {str(v['shape']):20s} {v['dtype']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
