#!/usr/bin/env python3
"""Independently verify a sparse DeepSeek V4.1 wo_b DWMIP overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .inspect_checkpoint import _read_small_regular, _sha256, atomic_json, read_safetensors_header
from .probe_fp8 import read_tensor


class VerifyError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read_overlay_tensor(path: Path, name: str) -> tuple[np.ndarray, dict]:
    header = read_safetensors_header(path)
    info = header["tensors"].get(name)
    if info is None:
        raise VerifyError(f"{path.name} lacks {name}")
    if info["dtype"] not in {"F8_E4M3", "F8_E4M3FN", "F8_E8M0"}:
        raise VerifyError(f"unexpected overlay dtype {info['dtype']} for {name}")
    lo, hi = info["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = os.pread(fd, hi - lo, 8 + header["header_bytes"] + lo)
    finally:
        os.close(fd)
    if len(raw) != hi - lo:
        raise VerifyError(f"short overlay tensor read for {name}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(info["shape"]).copy(), info


def verify(source: Path, overlay: Path) -> dict:
    source, overlay = source.resolve(), overlay.resolve()
    manifest_raw = _read_small_regular(overlay / "manifest.json", 16 * 1024 * 1024)
    overlay_index_raw = _read_small_regular(overlay / "overlay.index.json", 16 * 1024 * 1024)
    source_config_raw = _read_small_regular(source / "config.json", 4 * 1024 * 1024)
    source_index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    manifest = json.loads(manifest_raw)
    overlay_index = json.loads(overlay_index_raw)
    source_index = json.loads(source_index_raw)
    if manifest["source"]["path"] != str(source):
        raise VerifyError("overlay manifest base path does not match source")
    if manifest["source"]["config_sha256"] != _sha256(source_config_raw):
        raise VerifyError("source config changed or mismatches overlay")
    if manifest["source"]["index_sha256"] != _sha256(source_index_raw):
        raise VerifyError("source index changed or mismatches overlay")
    mapping = overlay_index.get("weight_map")
    if not isinstance(mapping, dict) or len(mapping) != manifest["overlay_tensor_count"]:
        raise VerifyError("overlay index tensor count mismatch")

    allowed = set()
    records = []
    changed_weights = 0
    changed_scales = 0
    for expected in manifest["layer_records"]:
        layer = expected["layer"]
        stem = f"layers.{layer}.attn.wo_b"
        names = {stem + ".weight", stem + ".scale"}
        allowed.update(names)
        if any(mapping.get(name) != expected["overlay_file"] for name in names):
            raise VerifyError(f"overlay mapping mismatch at layer {layer}")
        path = overlay / expected["overlay_file"]
        if sha256_file(path) != expected["overlay_file_sha256"]:
            raise VerifyError(f"overlay file hash mismatch at layer {layer}")
        header = read_safetensors_header(path)
        if set(header["tensors"]) != names:
            raise VerifyError(f"overlay file has unexpected tensors at layer {layer}")
        weight, weight_info = read_overlay_tensor(path, stem + ".weight")
        scales, scale_info = read_overlay_tensor(path, stem + ".scale")
        source_weight, source_weight_meta = read_tensor(source, source_index, stem + ".weight")
        source_scales, source_scale_meta = read_tensor(source, source_index, stem + ".scale")
        if weight_info["dtype"] != source_weight_meta["dtype"] or weight.shape != source_weight.shape:
            raise VerifyError(f"weight layout mismatch at layer {layer}")
        if scale_info["dtype"] != source_scale_meta["dtype"] or scales.shape != source_scales.shape:
            raise VerifyError(f"scale layout mismatch at layer {layer}")
        if source_weight_meta["tensor_sha256"] != expected["source_weight_sha256"]:
            raise VerifyError(f"source weight hash changed at layer {layer}")
        if source_scale_meta["tensor_sha256"] != expected["source_scale_sha256"]:
            raise VerifyError(f"source scale hash changed at layer {layer}")
        weight_changed = bool(np.any(weight != source_weight))
        scale_changed = bool(np.any(scales != source_scales))
        if bool(expected["weight_changed"]) != weight_changed:
            raise VerifyError(f"recorded weight-change flag mismatch at layer {layer}")
        if bool(expected["scale_changed"]) != scale_changed:
            raise VerifyError(f"recorded scale-change flag mismatch at layer {layer}")
        if np.any(scales.astype(np.int16) < source_scales.astype(np.int16)):
            raise VerifyError(f"overlay shrinks an original UE8M0 scale at layer {layer}")
        changed_weights += weight_changed
        changed_scales += scale_changed
        records.append({
            "layer": layer,
            "weight_changed": weight_changed,
            "scale_changed": scale_changed,
            "changed_code_count": int(np.count_nonzero(weight != source_weight)),
            "changed_scale_count": int(np.count_nonzero(scales != source_scales)),
            "overlay_file_sha256": expected["overlay_file_sha256"],
        })
    if set(mapping) != allowed:
        raise VerifyError("overlay contains a non-target or missing target tensor")
    if any(name.startswith("mtp.") or ".ffn." in name or "vision" in name for name in mapping):
        raise VerifyError("overlay crosses an excluded subsystem boundary")
    if changed_weights != manifest["changed_weight_count"]:
        raise VerifyError("changed weight count does not match manifest")
    if changed_scales != manifest["changed_scale_count"]:
        raise VerifyError("changed scale count does not match manifest")
    alpha = float(manifest["projection"]["alpha"])
    if alpha == 0.0 and (changed_weights or changed_scales):
        raise VerifyError("alpha-zero overlay is not byte exact")
    if alpha != 0.0 and changed_weights != len(manifest["layer_records"]):
        raise VerifyError("nonzero overlay did not change every selected weight")

    return {
        "schema_version": 1,
        "status": "verified",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "path": str(source),
            "config_sha256": _sha256(source_config_raw),
            "index_sha256": _sha256(source_index_raw),
            "weights_modified": False,
        },
        "overlay": {
            "path": str(overlay),
            "manifest_sha256": _sha256(manifest_raw),
            "index_sha256": _sha256(overlay_index_raw),
            "overlay_tensor_count": len(mapping),
            "changed_weight_count": changed_weights,
            "changed_scale_count": changed_scales,
        },
        "target": manifest["target"],
        "projection": manifest["projection"],
        "exclusion": {
            "mtp_dspark": "falls back to immutable base",
            "vision": "falls back to immutable base",
            "engram": "falls back to immutable base",
            "routed_and_shared_experts": "fall back to immutable base",
            "all_non_overlay_tensor_count": len(source_index["weight_map"]) - len(mapping),
            "unexpected_overlay_tensors": [],
        },
        "records": records,
        "all_passed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify(args.source, args.overlay)
    atomic_json(args.output, result)
    print(json.dumps({
        "status": result["status"],
        "all_passed": result["all_passed"],
        "changed_weight_count": result["overlay"]["changed_weight_count"],
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
