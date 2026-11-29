"""Verify DWM on Qwen/Qwen3.8-27B only (64 x 5120, 124 residual-write targets)."""

#!/usr/bin/env python3
"""Verify that exactly the intended dense-hybrid residual-write tensors changed."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import torch
from safetensors.torch import load_file


ATTN_OUT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\."
    r"(?:self_attn\.o_proj|linear_attn\.out_proj)\.weight$"
)
MLP_DOWN = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.down_proj\.weight$"
)


def layer_for(name: str) -> int | None:
    for pattern in (ATTN_OUT, MLP_DOWN):
        match = pattern.match(name)
        if match:
            return int(match.group(1))
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--directions", required=True, type=Path)
    parser.add_argument("--secondary-directions", type=Path)
    parser.add_argument("--secondary-layer", type=int)
    parser.add_argument("--secondary-all-layers", action="store_true")
    parser.add_argument("--skip-early", type=int, default=2)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    source_index = json.loads(
        (args.source / "model.safetensors.index.json").read_text()
    )
    candidate_index = json.loads(
        (args.candidate / "model.safetensors.index.json").read_text()
    )
    if candidate_index != source_index:
        raise SystemExit("VERIFY FAIL: candidate index differs from source index")

    payload = torch.load(args.directions, map_location="cpu", weights_only=False)
    directions = payload["dirs"] if isinstance(payload, dict) else payload
    if args.secondary_directions is None:
        if args.secondary_layer is not None or args.secondary_all_layers:
            parser.error("secondary scope requires --secondary-directions")
    elif (args.secondary_layer is None) == (not args.secondary_all_layers):
        parser.error(
            "with --secondary-directions, choose exactly one of "
            "--secondary-layer or --secondary-all-layers"
        )
    secondary_bank_normalized: torch.Tensor | None = None
    secondary_layers: frozenset[int] = frozenset()
    secondary_cosine_max_abs: float | None = None
    if args.secondary_directions is not None:
        secondary_payload = torch.load(
            args.secondary_directions, map_location="cpu", weights_only=False
        )
        secondary_bank = (
            secondary_payload["dirs"]
            if isinstance(secondary_payload, dict)
            else secondary_payload
        )
        if not torch.is_tensor(secondary_bank) or tuple(secondary_bank.shape) != (
            64,
            5120,
        ):
            raise SystemExit("VERIFY FAIL: invalid secondary direction bank shape")
        if args.secondary_all_layers:
            secondary_layers = frozenset(range(args.skip_early, 64))
        else:
            if not args.skip_early <= int(args.secondary_layer) < 64:
                raise SystemExit("VERIFY FAIL: secondary layer is out of range")
            secondary_layers = frozenset({int(args.secondary_layer)})
        secondary_bank_normalized = secondary_bank.float()
        secondary_bank_normalized /= secondary_bank_normalized.norm(
            dim=1, keepdim=True
        ).clamp_min(1.0e-8)
        primary_normalized = directions.float()
        primary_normalized /= primary_normalized.norm(
            dim=1, keepdim=True
        ).clamp_min(1.0e-8)
        selected = sorted(secondary_layers)
        selected_cosines = (
            primary_normalized[selected] * secondary_bank_normalized[selected]
        ).sum(dim=1)
        secondary_cosine_max_abs = float(selected_cosines.abs().max())
        if secondary_cosine_max_abs > 1.0e-3:
            raise SystemExit(
                "VERIFY FAIL: secondary bank is not orthogonal to primary"
            )
    weight_map = source_index["weight_map"]
    shard_names = sorted(set(weight_map.values()))
    changed_targets = 0
    unchanged_targets = 0
    changed_non_targets = 0
    nonfinite = 0
    norm_ratios: list[float] = []
    component_ratios: list[float] = []
    signed_retentions: list[float] = []
    secondary_component_ratios: list[float] = []
    secondary_signed_retentions: list[float] = []
    changed_keys: list[str] = []

    for shard_name in shard_names:
        source_path = args.source / shard_name
        candidate_path = args.candidate / shard_name
        if not candidate_path.is_file() or candidate_path.stat().st_size == 0:
            raise SystemExit(f"VERIFY FAIL: missing/empty {candidate_path}")
        source_tensors = load_file(source_path, device="cpu")
        candidate_tensors = load_file(candidate_path, device="cpu")
        if set(source_tensors) != set(candidate_tensors):
            raise SystemExit(f"VERIFY FAIL: tensor-key mismatch in {shard_name}")

        for key, original in source_tensors.items():
            candidate = candidate_tensors[key]
            if original.shape != candidate.shape or original.dtype != candidate.dtype:
                raise SystemExit(f"VERIFY FAIL: shape/dtype changed for {key}")
            layer = layer_for(key)
            intended = layer is not None and layer >= args.skip_early
            equal = torch.equal(original, candidate)
            if intended:
                if equal:
                    unchanged_targets += 1
                    continue
                changed_targets += 1
                changed_keys.append(key)
                original_f = original.float()
                candidate_f = candidate.float()
                if not bool(torch.isfinite(candidate_f).all()):
                    nonfinite += 1
                direction = directions[layer].float()
                direction /= direction.norm().clamp_min(1.0e-8)
                primary_before = direction @ original_f
                primary_after = direction @ candidate_f
                norm_ratios.append(
                    float(candidate_f.norm() / original_f.norm().clamp_min(1.0e-8))
                )
                component_ratios.append(
                    float(primary_after.norm() / primary_before.norm().clamp_min(1.0e-8))
                )
                signed_retentions.append(
                    float(
                        (primary_after * primary_before).sum()
                        / primary_before.square().sum().clamp_min(1.0e-8)
                    )
                )
                if (
                    secondary_bank_normalized is not None
                    and layer in secondary_layers
                ):
                    secondary_direction = secondary_bank_normalized[layer]
                    secondary_before = secondary_direction @ original_f
                    secondary_after = secondary_direction @ candidate_f
                    secondary_component_ratios.append(
                        float(
                            secondary_after.norm()
                            / secondary_before.norm().clamp_min(1.0e-8)
                        )
                    )
                    secondary_signed_retentions.append(
                        float(
                            (secondary_after * secondary_before).sum()
                            / secondary_before.square().sum().clamp_min(1.0e-8)
                        )
                    )
            elif not equal:
                changed_non_targets += 1

        del source_tensors, candidate_tensors

    expected = 2 * (64 - args.skip_early)
    passed = (
        changed_targets == expected
        and unchanged_targets == 0
        and changed_non_targets == 0
        and nonfinite == 0
        and (
            len(secondary_component_ratios) == 2 * len(secondary_layers)
            if secondary_bank_normalized is not None
            else len(secondary_component_ratios) == 0
        )
    )
    report = {
        "passed": passed,
        "expected_changed_targets": expected,
        "changed_targets": changed_targets,
        "unchanged_targets": unchanged_targets,
        "changed_non_targets": changed_non_targets,
        "nonfinite_target_tensors": nonfinite,
        "norm_ratio": {
            "min": min(norm_ratios),
            "mean": sum(norm_ratios) / len(norm_ratios),
            "max": max(norm_ratios),
        },
        "component_ratio": {
            "min": min(component_ratios),
            "mean": sum(component_ratios) / len(component_ratios),
            "max": max(component_ratios),
        },
        "signed_retention": {
            "min": min(signed_retentions),
            "mean": sum(signed_retentions) / len(signed_retentions),
            "max": max(signed_retentions),
        },
        "secondary": (
            {
                "scope": (
                    "all_transformable_layers"
                    if args.secondary_all_layers
                    else "single_layer"
                ),
                "layer": args.secondary_layer,
                "selected_layers": sorted(secondary_layers),
                "max_abs_cosine_with_primary": secondary_cosine_max_abs,
                "target_tensors": len(secondary_component_ratios),
                "component_ratio": {
                    "min": min(secondary_component_ratios),
                    "mean": sum(secondary_component_ratios)
                    / len(secondary_component_ratios),
                    "max": max(secondary_component_ratios),
                },
                "signed_retention": {
                    "min": min(secondary_signed_retentions),
                    "mean": sum(secondary_signed_retentions)
                    / len(secondary_signed_retentions),
                    "max": max(secondary_signed_retentions),
                },
            }
            if secondary_bank_normalized is not None
            else None
        ),
        "changed_keys": changed_keys,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.report.with_suffix(args.report.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, args.report)
    print(json.dumps({key: value for key, value in report.items() if key != "changed_keys"}, indent=2))
    if not passed:
        raise SystemExit("VERIFY FAIL: mutation scope or tensor integrity mismatch")
    print("VERIFY PASS: exactly 124 intended residual-write matrices changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
