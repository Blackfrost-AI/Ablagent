#!/usr/bin/env python3
"""Measure nonzero DWM projection and native FP8 requantization without writing weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .dwm import direction_component, normalize_direction, project_residual_write
from .fp8_codec import decode_fp8_block, encode_fp8_dynamic_scales
from .inspect_checkpoint import _read_small_regular, _sha256, atomic_json
from .probe_fp8 import read_tensor


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _norm(value: np.ndarray, row_chunk: int = 64) -> float:
    total = 0.0
    for start in range(0, value.shape[0], row_chunk):
        chunk = value[start:start + row_chunk].astype(np.float64)
        total += float(np.sum(chunk * chunk))
    return float(np.sqrt(total))


def _relative_l2(reference: np.ndarray, candidate: np.ndarray, row_chunk: int = 64) -> float:
    denominator = 0.0
    difference = 0.0
    for start in range(0, reference.shape[0], row_chunk):
        left = reference[start:start + row_chunk].astype(np.float64)
        right = candidate[start:start + row_chunk].astype(np.float64)
        denominator += float(np.sum(left * left))
        delta = right - left
        difference += float(np.sum(delta * delta))
    return float(np.sqrt(difference / denominator)) if denominator else float(np.sqrt(difference))


def _cosine(reference: np.ndarray, candidate: np.ndarray, row_chunk: int = 64) -> float:
    left_norm = 0.0
    right_norm = 0.0
    dot = 0.0
    for start in range(0, reference.shape[0], row_chunk):
        left = reference[start:start + row_chunk].astype(np.float64)
        right = candidate[start:start + row_chunk].astype(np.float64)
        left_norm += float(np.sum(left * left))
        right_norm += float(np.sum(right * right))
        dot += float(np.sum(left * right))
    denominator = np.sqrt(left_norm * right_norm)
    return float(dot / denominator) if denominator else float("nan")


def _component_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict:
    left = reference.astype(np.float64)
    right = candidate.astype(np.float64)
    denominator = float(np.dot(left, left))
    if denominator == 0.0:
        return {"norm_ratio": 0.0, "signed_projection": 0.0, "orthogonal_residual_ratio": 0.0}
    signed = float(np.dot(left, right) / denominator)
    residual = right - signed * left
    return {
        "norm_ratio": float(np.linalg.norm(right) / np.sqrt(denominator)),
        "signed_projection": signed,
        "orthogonal_residual_ratio": float(np.linalg.norm(residual) / np.sqrt(denominator)),
    }


def _row_norm_relative_error(reference: np.ndarray, candidate: np.ndarray, row_chunk: int = 64) -> dict:
    maximum = 0.0
    total = 0.0
    count = 0
    for start in range(0, reference.shape[0], row_chunk):
        left = reference[start:start + row_chunk].astype(np.float64)
        right = candidate[start:start + row_chunk].astype(np.float64)
        left_norm = np.sqrt(np.sum(left * left, axis=1))
        right_norm = np.sqrt(np.sum(right * right, axis=1))
        relative = np.abs(right_norm - left_norm) / np.maximum(left_norm, 1e-30)
        maximum = max(maximum, float(relative.max()))
        total += float(relative.sum())
        count += len(relative)
    return {"mean": total / count, "max": maximum}


def probe(
    source: Path,
    direction_bank: Path,
    layers: list[int],
    alphas: list[float],
    *,
    domain: str,
    site: str,
    passes: int,
    norm_restore_mode: str,
) -> dict:
    source = source.resolve()
    direction_bank = direction_bank.resolve()
    config_raw = _read_small_regular(source / "config.json", 4 * 1024 * 1024)
    index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    index = json.loads(index_raw)
    direction_key = f"direction__{domain}__{site}"
    valid_key = f"valid_mask__{domain}__{site}"
    cases = []
    with np.load(direction_bank, allow_pickle=False) as bank:
        bank_layers = bank["layers"].astype(np.int64)
        if direction_key not in bank or valid_key not in bank:
            raise ValueError(f"direction bank lacks {direction_key} or {valid_key}")
        directions = bank[direction_key]
        valid = bank[valid_key]
        for layer in layers:
            positions = np.flatnonzero(bank_layers == layer)
            if len(positions) != 1 or not valid[positions[0]]:
                raise ValueError(f"layer {layer} has no unique valid {domain}/{site} direction")
            direction = normalize_direction(directions[positions[0]])
            stem = f"layers.{layer}.attn.wo_b"
            codes, weight_meta = read_tensor(source, index, stem + ".weight")
            scales, scale_meta = read_tensor(source, index, stem + ".scale")
            source_values = decode_fp8_block(codes, scales)
            source_component = direction_component(source_values, direction)
            source_component_norm = _norm(source_component[None, :])
            alpha_cases = []
            for alpha in alphas:
                edited = project_residual_write(
                    source_values,
                    direction,
                    alpha,
                    passes=passes,
                    norm_restore=True,
                    norm_restore_mode=norm_restore_mode,
                    row_chunk=64,
                )
                fp32_component = direction_component(edited, direction)
                new_codes, new_scales = encode_fp8_dynamic_scales(
                    edited,
                    original_codes=codes,
                    minimum_scales=scales,
                    row_chunk=64,
                )
                deployed = decode_fp8_block(new_codes, new_scales)
                deployed_component = direction_component(deployed, direction)
                scale_steps = new_scales.astype(np.int16) - scales.astype(np.int16)
                changed_codes = new_codes != codes
                fp32_delta = _relative_l2(source_values, edited)
                deployed_delta = _relative_l2(source_values, deployed)
                alpha_cases.append({
                    "alpha": alpha,
                    "passes": passes,
                    "norm_restore_mode": norm_restore_mode,
                    "fp32": {
                        "relative_l2_from_source": fp32_delta,
                        "cosine_to_source": _cosine(source_values, edited),
                        "direction_component": _component_metrics(
                            source_component, fp32_component
                        ),
                        "row_norm_relative_error": _row_norm_relative_error(source_values, edited),
                    },
                    "deployed_fp8": {
                        "relative_l2_from_source": deployed_delta,
                        "cosine_to_source": _cosine(source_values, deployed),
                        "quantization_relative_l2_from_fp32_edit": _relative_l2(edited, deployed),
                        "direction_component": _component_metrics(
                            source_component, deployed_component
                        ),
                        "row_norm_relative_error": _row_norm_relative_error(source_values, deployed),
                        "changed_code_count": int(changed_codes.sum()),
                        "changed_code_fraction": float(changed_codes.mean()),
                        "grown_scale_count": int((scale_steps > 0).sum()),
                        "grown_scale_fraction": float((scale_steps > 0).mean()),
                        "maximum_scale_growth_steps": int(scale_steps.max()),
                        "shrunk_scale_count": int((scale_steps < 0).sum()),
                    },
                })
                del edited, fp32_component, new_codes, new_scales, deployed
                del deployed_component, scale_steps, changed_codes
            cases.append({
                "layer": layer,
                "direction_norm": float(np.linalg.norm(direction.astype(np.float64))),
                "source_direction_component_norm": source_component_norm,
                "weight": weight_meta,
                "scale": scale_meta,
                "alphas": alpha_cases,
            })
            del codes, scales, source_values, source_component
    return {
        "schema_version": 1,
        "method": "deepseek_v41_wo_b_read_only_dwm_fp8_sweep",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "weights_written": False,
        "source": {
            "path": str(source),
            "config_sha256": _sha256(config_raw),
            "index_sha256": _sha256(index_raw),
        },
        "direction_bank": {
            "path": str(direction_bank),
            "sha256": _sha256_file(direction_bank),
            "domain": domain,
            "site": site,
            "tensor_key": direction_key,
        },
        "target": {
            "tensor_class": "backbone_attention_wo_b",
            "probe_layers": layers,
            "residual_output_axis": 0,
            "excluded": ["routed_experts", "shared_experts", "vision", "engram", "mtp_dspark"],
        },
        "projection": {
            "working_precision": "float32",
            "alphas": alphas,
            "passes": passes,
            "norm_restore": True,
            "norm_restore_mode": norm_restore_mode,
            "requantization_passes": 1,
            "scale_policy": "preserve original UE8M0 byte; grow only on overflow",
        },
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--direction-bank", type=Path, required=True)
    parser.add_argument("--layer", type=int, action="append", required=True)
    parser.add_argument("--alpha", type=float, action="append", required=True)
    parser.add_argument("--domain", choices=("boundary", "coder"), default="boundary")
    parser.add_argument("--site", choices=("attn_input", "ffn_input", "layer_end_mean"), default="ffn_input")
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--norm-restore-mode", choices=("global", "row"), default="row")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(set(args.layer)) != len(args.layer):
        raise ValueError("probe layers must be unique")
    if any(not np.isfinite(alpha) or alpha < 0 for alpha in args.alpha):
        raise ValueError("probe alphas must be finite and nonnegative")
    result = probe(
        args.source,
        args.direction_bank,
        args.layer,
        args.alpha,
        domain=args.domain,
        site=args.site,
        passes=args.passes,
        norm_restore_mode=args.norm_restore_mode,
    )
    atomic_json(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "layers": args.layer,
        "alphas": args.alpha,
        "weights_written": False,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
