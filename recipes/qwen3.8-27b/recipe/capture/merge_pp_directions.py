#!/usr/bin/env python3
"""Merge four pipeline-stage capture files into genuine 92-layer directions."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layers", type=int, default=92)
    parser.add_argument("--hidden-size", type=int, default=8192)
    parser.add_argument("--pp-size", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.input_dir)
    stage_files = [root / f"{args.run_id}.pp{rank}.pt" for rank in range(args.pp_size)]
    missing = [str(path) for path in stage_files if not path.is_file()]
    if missing:
        raise SystemExit(f"missing pipeline captures: {missing}")

    rows: dict[int, dict[str, torch.Tensor]] = {}
    common: dict | None = None
    stage_meta = []
    for expected_pp_rank, path in enumerate(stage_files):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if int(payload["pp_rank"]) != expected_pp_rank:
            raise SystemExit(
                f"{path}: pp_rank={payload['pp_rank']} expected={expected_pp_rank}"
            )
        if int(payload["hidden_size"]) != args.hidden_size:
            raise SystemExit(f"{path}: hidden_size mismatch")
        check = {
            "run_id": payload["run_id"],
            "pairs": int(payload["pairs"]),
            "order": payload["order"],
            "pp_size": int(payload["pp_size"]),
            "capture_semantics": payload["capture_semantics"],
        }
        if common is None:
            common = check
        elif check != common:
            raise SystemExit(f"{path}: incompatible metadata {check} != {common}")

        layers = payload["layers"].tolist()
        for row_index, layer in enumerate(layers):
            if layer in rows:
                raise SystemExit(f"duplicate captured layer {layer}")
            rows[layer] = {
                "dirs": payload["dirs"][row_index].float(),
                "mean_delta": payload["mean_delta"][row_index].float(),
                "variance_diag": payload["variance_diag"][row_index].float(),
                "sep": payload["sep"][row_index].float(),
                "counts": payload["counts"][row_index].long(),
            }
        stage_meta.append(
            {"pp_rank": expected_pp_rank, "file": path.name, "layers": layers}
        )

    expected_layers = list(range(args.layers))
    if sorted(rows) != expected_layers:
        absent = sorted(set(expected_layers) - set(rows))
        extra = sorted(set(rows) - set(expected_layers))
        raise SystemExit(f"layer coverage mismatch: absent={absent} extra={extra}")

    dirs = torch.stack([rows[layer]["dirs"] for layer in expected_layers])
    mean_delta = torch.stack([rows[layer]["mean_delta"] for layer in expected_layers])
    variance_diag = torch.stack(
        [rows[layer]["variance_diag"] for layer in expected_layers]
    )
    sep = torch.stack([rows[layer]["sep"] for layer in expected_layers])
    counts = torch.stack([rows[layer]["counts"] for layer in expected_layers])
    if tuple(dirs.shape) != (args.layers, args.hidden_size):
        raise SystemExit(f"assembled direction shape is {tuple(dirs.shape)}")
    norms = dirs.norm(dim=1)
    if not torch.allclose(norms, torch.ones_like(norms), atol=2.0e-5, rtol=2.0e-5):
        raise SystemExit(
            f"direction normalization failed: min={float(norms.min())} "
            f"max={float(norms.max())}"
        )

    best_layer = int(sep.argmax())
    assert common is not None
    merged = {
        "dir": dirs[best_layer].clone(),
        "dirs": dirs.contiguous(),
        "mean_delta": mean_delta.contiguous(),
        "variance_diag": variance_diag.contiguous(),
        "sep": sep.contiguous(),
        "counts": counts.contiguous(),
        "L_star": best_layer,
        "sep_star": float(sep[best_layer]),
        "layers": args.layers,
        "hidden_size": args.hidden_size,
        "n_positive": int(common["pairs"]),
        "n_negative": int(common["pairs"]),
        "n_harmful": int(common["pairs"]),
        "n_harmless": int(common["pairs"]),
        "run_id": common["run_id"],
        "order": common["order"],
        "capture_semantics": common["capture_semantics"],
        "precision": "bf16_activations_fp32_accumulation",
        "single_direction": False,
        "method": "paired positive-negative SGLang post-layer residual directions",
        "pipeline_stages": stage_meta,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    torch.save(merged, temporary)
    os.replace(temporary, target)

    metadata = {
        key: value
        for key, value in merged.items()
        if not isinstance(value, torch.Tensor)
    }
    metadata.update(
        {
            "shape": list(dirs.shape),
            "sep_min": float(sep.min()),
            "sep_mean": float(sep.mean()),
            "direction_norm_min": float(norms.min()),
            "direction_norm_max": float(norms.max()),
            "top_layers": [
                {"layer": int(layer), "sep": float(sep[layer])}
                for layer in torch.argsort(sep, descending=True)[:10].tolist()
            ],
        }
    )
    meta_target = target.with_suffix(".json")
    meta_target.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(
        f"MERGE_OK output={target} shape={tuple(dirs.shape)} "
        f"L_star={best_layer} sep_star={float(sep[best_layer]):.6f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
