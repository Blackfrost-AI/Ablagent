#!/usr/bin/env python3
"""Run bounded alpha-zero probes on real DeepSeek packed-FP4 expert weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .fp4_codec import cosine, decode_fp4, encode_fp4_frozen_scales, relative_l2, unpack_codes
from .inspect_checkpoint import InspectError, _read_small_regular, _sha256, atomic_json, read_safetensors_header


def read_tensor(source: Path, index: dict, name: str) -> tuple[np.ndarray, dict]:
    shard = index["weight_map"].get(name)
    if not shard:
        raise InspectError(f"tensor is not indexed: {name}")
    path = source / shard
    if not path.is_file():
        raise InspectError(f"required partial-checkpoint shard is missing: {shard}")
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
    if info["dtype"] == "I8":
        dtype = np.int8
    elif info["dtype"] == "F8_E8M0":
        dtype = np.uint8
    else:
        raise InspectError(f"unsupported probe dtype for {name}: {info['dtype']}")
    value = np.frombuffer(raw, dtype=dtype).reshape(info["shape"]).copy()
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


def probe(source: Path, layers: list[int], expert: int) -> dict:
    source = source.resolve()
    config_raw = _read_small_regular(source / "config.json", 4 * 1024 * 1024)
    index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    index = json.loads(index_raw)
    cases = []
    for layer in layers:
        stem = f"layers.{layer}.ffn.experts.{expert}.w2"
        packed, weight_meta = read_tensor(source, index, stem + ".weight")
        scales, scale_meta = read_tensor(source, index, stem + ".scale")
        original_codes = unpack_codes(packed)
        decoded = decode_fp4(packed, scales)
        repacked, encoded_codes = encode_fp4_frozen_scales(
            decoded,
            scales,
            original_codes=original_codes,
            output_dtype=np.int8,
        )
        decoded_round_trip = decode_fp4(repacked, scales)
        packed_equal = repacked.view(np.uint8) == packed.view(np.uint8)
        code_equal = encoded_codes == original_codes
        cases.append({
            "layer": layer,
            "expert": expert,
            "weight": weight_meta,
            "scale": scale_meta,
            "logical_shape": list(decoded.shape),
            "finite": bool(np.isfinite(decoded).all()),
            "decoded_min": float(decoded.min()),
            "decoded_max": float(decoded.max()),
            "decoded_l2": float(np.linalg.norm(decoded.astype(np.float64))),
            "code_histogram": np.bincount(original_codes.reshape(-1), minlength=16).tolist(),
            "alpha_zero": {
                "packed_equal": bool(packed_equal.all()),
                "packed_match_fraction": float(packed_equal.mean()),
                "code_equal": bool(code_equal.all()),
                "code_match_fraction": float(code_equal.mean()),
                "dequantized_cosine": cosine(decoded, decoded_round_trip),
                "dequantized_relative_l2": relative_l2(decoded, decoded_round_trip),
                "dequantized_max_abs": float(np.max(np.abs(decoded - decoded_round_trip))),
            },
        })
        del packed, scales, original_codes, decoded, repacked, encoded_codes, decoded_round_trip
    return {
        "schema_version": 1,
        "method": "deepseek_native_fp4_frozen_scale_alpha_zero_probe",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": str(source),
            "config_sha256": _sha256(config_raw),
            "index_sha256": _sha256(index_raw),
            "complete_payload_set": False,
        },
        "codec": {
            "logical_dtype": "float4_e2m1fn",
            "storage_dtype": "I8_two_codes_per_byte_along_k",
            "scale_dtype": "F8_E8M0",
            "scale_group": 32,
            "scale_policy": "frozen",
            "alpha_zero_tie_break": "original_code",
            "projection_working_precision": "not_applied_in_alpha_zero_probe",
        },
        "cases": cases,
        "all_passed": all(
            case["finite"]
            and case["alpha_zero"]["packed_equal"]
            and case["alpha_zero"]["dequantized_relative_l2"] == 0.0
            for case in cases
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = probe(args.source, args.layer, args.expert)
    atomic_json(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "cases": len(result["cases"]),
        "all_passed": result["all_passed"],
    }, sort_keys=True))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
