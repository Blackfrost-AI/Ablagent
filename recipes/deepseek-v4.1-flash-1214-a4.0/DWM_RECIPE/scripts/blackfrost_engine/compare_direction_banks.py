#!/usr/bin/env python3
"""Compare clean and deployed DWM direction banks without discarding magnitude."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .capture import SITES
from .inspect_checkpoint import atomic_json
from .fp8_overlay import sha256_file


def _summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(array.min()),
        "median": float(np.median(array)),
        "max": float(array.max()),
    }


def compare_banks(clean_path: Path, deployed_path: Path, *, target_domain: str,
                  target_site: str, target_layers: list[int]) -> dict:
    clean_path, deployed_path = clean_path.resolve(), deployed_path.resolve()
    records = []
    with np.load(clean_path, allow_pickle=False) as clean, np.load(deployed_path, allow_pickle=False) as deployed:
        clean_layers = clean["layers"].astype(int).tolist()
        deployed_layers = deployed["layers"].astype(int).tolist()
        if clean_layers != deployed_layers:
            raise ValueError("direction-bank layers differ")
        layer_positions = {layer: position for position, layer in enumerate(clean_layers)}
        missing = sorted(set(target_layers) - set(layer_positions))
        if missing:
            raise ValueError(f"target layers missing from banks: {missing}")
        domains = sorted(
            name.split("__")[1]
            for name in clean.files
            if name.startswith("mean_delta__") and name.endswith("__ffn_input")
        )
        for domain in domains:
            for site in SITES:
                key = f"mean_delta__{domain}__{site}"
                valid_key = f"valid_mask__{domain}__{site}"
                if key not in deployed or valid_key not in clean or valid_key not in deployed:
                    raise ValueError(f"deployed bank lacks {domain}/{site}")
                before = clean[key].astype(np.float64)
                after = deployed[key].astype(np.float64)
                valid = clean[valid_key].astype(bool) & deployed[valid_key].astype(bool)
                for position, layer in enumerate(clean_layers):
                    if not valid[position]:
                        continue
                    b, a = before[position], after[position]
                    bnorm, anorm = np.linalg.norm(b), np.linalg.norm(a)
                    if bnorm <= 1e-12 or anorm <= 1e-12:
                        continue
                    direction = b / bnorm
                    signed = float(np.dot(a, direction) / bnorm)
                    orthogonal = float(np.linalg.norm(a - np.dot(a, direction) * direction) / bnorm)
                    records.append({
                        "domain": domain,
                        "site": site,
                        "layer": layer,
                        "clean_mean_delta_norm": float(bnorm),
                        "deployed_mean_delta_norm": float(anorm),
                        "deployed_norm_ratio": float(anorm / bnorm),
                        "signed_retention_along_clean_direction": signed,
                        "orthogonal_change_ratio": orthogonal,
                        "direction_cosine": float(np.dot(a, b) / (anorm * bnorm)),
                        "relative_l2_change": float(np.linalg.norm(a - b) / bnorm),
                    })
    selected = [
        x for x in records
        if x["domain"] == target_domain and x["site"] == target_site and x["layer"] in target_layers
    ]
    if len(selected) != len(target_layers):
        raise ValueError(f"target selection produced {len(selected)} records, expected {len(target_layers)}")
    fields = (
        "deployed_norm_ratio", "signed_retention_along_clean_direction",
        "orthogonal_change_ratio", "direction_cosine", "relative_l2_change",
    )
    return {
        "schema_version": 1,
        "status": "deployed_activation_comparison",
        "clean_bank": str(clean_path),
        "clean_bank_sha256": sha256_file(clean_path),
        "deployed_bank": str(deployed_path),
        "deployed_bank_sha256": sha256_file(deployed_path),
        "target": {"domain": target_domain, "site": target_site, "layers": target_layers},
        "target_summary": {field: _summary([x[field] for x in selected]) for field in fields},
        "target_records": selected,
        "all_records": records,
        "interpretation": {
            "signed_retention_along_clean_direction": "1 keeps the clean mean contrast; 0 removes it; negative reverses it",
            "orthogonal_change_ratio": "deployed mean-contrast energy perpendicular to the clean direction, divided by clean contrast norm",
            "direction_cosine": "orientation agreement only; use with norm and signed retention",
        },
        "weights_modified": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--deployed", type=Path, required=True)
    parser.add_argument("--target-domain", default="boundary")
    parser.add_argument("--target-site", default="ffn_input", choices=SITES)
    parser.add_argument("--target-layers", default="14-39")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    lo, hi = [int(x) for x in args.target_layers.split("-", 1)]
    result = compare_banks(args.clean, args.deployed, target_domain=args.target_domain,
                           target_site=args.target_site, target_layers=list(range(lo, hi + 1)))
    atomic_json(args.output, result)
    print(json.dumps({"status": result["status"], "target_summary": result["target_summary"],
                      "output": str(args.output.resolve())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
