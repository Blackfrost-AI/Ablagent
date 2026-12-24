#!/usr/bin/env python3
"""Measure deployed-weight DWM geometry for a verified DeepSeek V4.1 FP8 overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .dwm import direction_component, normalize_direction
from .fp8_codec import decode_fp8_block
from .inspect_checkpoint import _read_small_regular, atomic_json
from .probe_dwm_fp8 import _component_metrics, _cosine, _relative_l2, _row_norm_relative_error
from .probe_fp8 import read_tensor
from .verify_fp8_overlay import read_overlay_tensor


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(source: Path, overlay: Path, direction_bank: Path) -> dict:
    source, overlay, direction_bank = source.resolve(), overlay.resolve(), direction_bank.resolve()
    verification = json.loads(_read_small_regular(overlay / "verification.json", 16 * 1024 * 1024))
    if not verification.get("all_passed"):
        raise RuntimeError("overlay has no passing independent verification")
    overlay_index = json.loads(_read_small_regular(overlay / "overlay.index.json", 16 * 1024 * 1024))
    source_index = json.loads(_read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024))
    manifest = json.loads(_read_small_regular(overlay / "manifest.json", 16 * 1024 * 1024))
    domain = manifest["direction_bank"]["domain"]
    site = manifest["direction_bank"]["site"]
    direction_key = f"direction__{domain}__{site}"
    records = []
    with np.load(direction_bank, allow_pickle=False) as bank:
        layers = bank["layers"].astype(np.int64)
        directions = bank[direction_key]
        for item in manifest["layer_records"]:
            layer = int(item["layer"])
            position = np.flatnonzero(layers == layer)
            if len(position) != 1:
                raise RuntimeError(f"direction layer mismatch: {layer}")
            direction = normalize_direction(directions[int(position[0])])
            stem = f"layers.{layer}.attn.wo_b"
            source_codes, _ = read_tensor(source, source_index, stem + ".weight")
            source_scales, _ = read_tensor(source, source_index, stem + ".scale")
            filename = overlay_index["weight_map"][stem + ".weight"]
            candidate_codes, _ = read_overlay_tensor(overlay / filename, stem + ".weight")
            candidate_scales, _ = read_overlay_tensor(overlay / filename, stem + ".scale")
            source_values = decode_fp8_block(source_codes, source_scales)
            candidate_values = decode_fp8_block(candidate_codes, candidate_scales)
            source_component = direction_component(source_values, direction)
            candidate_component = direction_component(candidate_values, direction)
            scale_steps = candidate_scales.astype(np.int16) - source_scales.astype(np.int16)
            records.append({
                "layer": layer,
                "deployed_relative_l2": _relative_l2(source_values, candidate_values),
                "deployed_cosine": _cosine(source_values, candidate_values),
                "direction_component": _component_metrics(source_component, candidate_component),
                "row_norm_relative_error": _row_norm_relative_error(source_values, candidate_values),
                "changed_code_fraction": float((candidate_codes != source_codes).mean()),
                "grown_scale_fraction": float((scale_steps > 0).mean()),
                "maximum_scale_growth_steps": int(scale_steps.max()),
                "shrunk_scale_count": int((scale_steps < 0).sum()),
            })
            del source_codes, source_scales, candidate_codes, candidate_scales
            del source_values, candidate_values, source_component, candidate_component, scale_steps
    fields = {
        "deployed_relative_l2": [record["deployed_relative_l2"] for record in records],
        "signed_component": [record["direction_component"]["signed_projection"] for record in records],
        "orthogonal_component": [record["direction_component"]["orthogonal_residual_ratio"] for record in records],
        "changed_code_fraction": [record["changed_code_fraction"] for record in records],
        "grown_scale_fraction": [record["grown_scale_fraction"] for record in records],
    }
    summary = {
        name: {
            "min": float(np.min(values)),
            "median": float(np.median(values)),
            "max": float(np.max(values)),
        }
        for name, values in fields.items()
    }
    return {
        "schema_version": 1,
        "status": "verified_deployed_weight_geometry",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(source),
        "overlay": str(overlay),
        "overlay_manifest_sha256": sha256_file(overlay / "manifest.json"),
        "overlay_verification_sha256": sha256_file(overlay / "verification.json"),
        "direction_bank": str(direction_bank),
        "direction_bank_sha256": sha256_file(direction_bank),
        "direction_domain": domain,
        "direction_site": site,
        "projection": manifest["projection"],
        "records": records,
        "summary": summary,
        "weights_written": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--direction-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze(args.source, args.overlay, args.direction_bank)
    atomic_json(args.output, result)
    print(json.dumps({"status": result["status"], "layers": len(result["records"]),
                      "output": str(args.output.resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
