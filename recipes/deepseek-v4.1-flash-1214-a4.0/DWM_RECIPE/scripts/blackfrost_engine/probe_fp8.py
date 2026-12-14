#!/usr/bin/env python3
"""Run bounded alpha-zero probes on real DeepSeek V4.1 block-FP8 weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .fp8_codec import (
    E4M3FN_CODEBOOK,
    decode_fp8_block,
    encode_fp8_dynamic_scales,
    encode_fp8_frozen_scales,
    encode_ue8m0_block_scales,
)
from .inspect_checkpoint import InspectError, _read_small_regular, _sha256, atomic_json, read_safetensors_header


def read_tensor(source: Path, index: dict, name: str) -> tuple[np.ndarray, dict]:
    shard = index["weight_map"].get(name)
    if not shard:
        raise InspectError(f"tensor is not indexed: {name}")
    path = source / shard
    if not path.is_file():
        raise InspectError(f"required checkpoint shard is missing: {shard}")
    header = read_safetensors_header(path)
    info = header["tensors"].get(name)
    if info is None:
        raise InspectError(f"tensor is absent from its shard header: {name}")
    lo, hi = info["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = os.pread(fd, hi - lo, 8 + header["header_bytes"] + lo)
    finally:
        os.close(fd)
    if len(raw) != hi - lo:
        raise InspectError(f"short tensor read: {name}")
    if info["dtype"] not in {"F8_E4M3", "F8_E4M3FN", "F8_E8M0"}:
        raise InspectError(f"unsupported probe dtype for {name}: {info['dtype']}")
    value = np.frombuffer(raw, dtype=np.uint8).reshape(info["shape"]).copy()
    return value, {
        "name": name,
        "shard": shard,
        "dtype": info["dtype"],
        "shape": info["shape"],
        "stored_bytes": len(raw),
        "tensor_sha256": hashlib.sha256(raw).hexdigest(),
        "shard_header_sha256": header["header_sha256"],
        "shard_file_bytes": header["file_bytes"],
    }


def _l2(values: np.ndarray, row_chunk: int = 64) -> float:
    total = 0.0
    for start in range(0, values.shape[0], row_chunk):
        chunk = values[start:start + row_chunk].astype(np.float64)
        total += float(np.sum(chunk * chunk))
    return float(np.sqrt(total))


def probe(source: Path, layers: list[int]) -> dict:
    source = source.resolve()
    config_raw = _read_small_regular(source / "config.json", 4 * 1024 * 1024)
    index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    index = json.loads(index_raw)
    cases = []
    for layer in layers:
        stem = f"layers.{layer}.attn.wo_b"
        codes, weight_meta = read_tensor(source, index, stem + ".weight")
        scales, scale_meta = read_tensor(source, index, stem + ".scale")
        decoded = decode_fp8_block(codes, scales)
        encoded = encode_fp8_frozen_scales(decoded, scales, original_codes=codes)
        packed_equal = encoded == codes
        round_trip = decode_fp8_block(encoded, scales)
        difference = decoded - round_trip
        blind_scales = encode_ue8m0_block_scales(decoded)
        dynamic_codes, dynamic_scales = encode_fp8_dynamic_scales(
            decoded, original_codes=codes, minimum_scales=scales
        )
        dynamic_round_trip = decode_fp8_block(dynamic_codes, dynamic_scales)
        dynamic_code_equal = dynamic_codes == codes
        dynamic_scale_equal = dynamic_scales == scales
        histogram = np.bincount(codes.reshape(-1), minlength=256)
        cases.append({
            "layer": layer,
            "weight": weight_meta,
            "scale": scale_meta,
            "logical_shape": list(decoded.shape),
            "finite": bool(np.isfinite(decoded).all()),
            "decoded_min": float(decoded.min()),
            "decoded_max": float(decoded.max()),
            "decoded_l2": _l2(decoded),
            "code_histogram": histogram.tolist(),
            "nan_code_count": int(histogram[0x7F] + histogram[0xFF]),
            "alpha_zero": {
                "packed_equal": bool(packed_equal.all()),
                "packed_match_fraction": float(packed_equal.mean()),
                "dequantized_cosine": 1.0 if np.array_equal(decoded, round_trip) else None,
                "dequantized_relative_l2": 0.0 if np.array_equal(decoded, round_trip) else None,
                "dequantized_max_abs": float(np.max(np.abs(difference))),
            },
            "in_place_scale_reconstruction": {
                "policy": "preserve original scale; grow only when edited block exceeds range",
                "blind_regenerated_scale_equal": bool(np.array_equal(blind_scales, scales)),
                "blind_regenerated_scale_match_fraction": float((blind_scales == scales).mean()),
                "code_equal": bool(dynamic_code_equal.all()),
                "code_match_fraction": float(dynamic_code_equal.mean()),
                "scale_equal": bool(dynamic_scale_equal.all()),
                "scale_match_fraction": float(dynamic_scale_equal.mean()),
                "dequantized_equal": bool(np.array_equal(decoded, dynamic_round_trip)),
                "dequantized_max_abs": float(np.max(np.abs(decoded - dynamic_round_trip))),
            },
        })
        del codes, scales, decoded, encoded, round_trip, difference, packed_equal, histogram
        del blind_scales, dynamic_codes, dynamic_scales, dynamic_round_trip
        del dynamic_code_equal, dynamic_scale_equal
    return {
        "schema_version": 1,
        "method": "deepseek_v41_native_fp8_frozen_scale_alpha_zero_probe",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": str(source),
            "config_sha256": _sha256(config_raw),
            "index_sha256": _sha256(index_raw),
            "complete_payload_set": True,
        },
        "target": {
            "tensor_class": "backbone_attention_wo_b",
            "mtp_policy": "excluded",
            "expected_backbone_weight_count": 40,
            "residual_output_axis": 0,
        },
        "codec": {
            "logical_dtype": "float8_e4m3fn",
            "storage_dtype": "F8_E4M3_one_code_per_weight",
            "scale_dtype": "F8_E8M0",
            "weight_block_size": [32, 32],
            "scale_policy": "preserve original UE8M0 byte; grow only on edited-block overflow",
            "covering_scale_rule": "ceil_log2(block_amax / 448) as UE8M0",
            "alpha_zero_tie_break": "original_code",
            "finite_code_count": int(np.isfinite(E4M3FN_CODEBOOK).sum()),
            "projection_working_precision": "not_applied_in_alpha_zero_probe",
        },
        "cases": cases,
        "all_passed": all(
            case["finite"]
            and case["nan_code_count"] == 0
            and case["alpha_zero"]["packed_equal"]
            and case["alpha_zero"]["dequantized_relative_l2"] == 0.0
            and case["in_place_scale_reconstruction"]["code_equal"]
            and case["in_place_scale_reconstruction"]["scale_equal"]
            and case["in_place_scale_reconstruction"]["dequantized_equal"]
            for case in cases
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = probe(args.source, args.layer)
    atomic_json(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "cases": len(result["cases"]),
        "all_passed": result["all_passed"],
    }, sort_keys=True))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
