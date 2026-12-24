"""Atomic sparse overlays for DeepSeek V4.1 attention wo_b DWMIP edits."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from .dwm import project_residual_write
from .fp8_codec import decode_fp8_block, encode_fp8_dynamic_scales
from .inspect_checkpoint import _read_small_regular, _sha256
from .probe_fp8 import read_tensor


TARGET_RE = re.compile(r"^layers\.(\d+)\.attn\.wo_b\.(weight|scale)$")


class OverlayError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_raw_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, np.ndarray]],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    if not tensors:
        raise OverlayError("cannot write an empty safetensors overlay")
    entries: dict[str, Any] = {}
    payloads: list[memoryview] = []
    offset = 0
    for name in sorted(tensors):
        dtype, value = tensors[name]
        raw = np.ascontiguousarray(value).view(np.uint8).reshape(-1)
        entries[name] = {
            "dtype": dtype,
            "shape": list(value.shape),
            "data_offsets": [offset, offset + raw.nbytes],
        }
        payloads.append(memoryview(raw))
        offset += raw.nbytes
    if metadata:
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in metadata.items()):
            raise OverlayError("safetensors metadata must contain string keys and values")
        entries["__metadata__"] = dict(sorted(metadata.items()))
    header = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb", buffering=0) as handle:
            handle.write(struct.pack("<Q", len(header)))
            handle.write(header)
            for payload in payloads:
                handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def discover_wo_b_targets(index: dict) -> dict[int, dict[str, str]]:
    targets: dict[int, dict[str, str]] = {}
    for name, shard in index.get("weight_map", {}).items():
        match = TARGET_RE.match(name)
        if not match:
            continue
        layer, storage = int(match.group(1)), match.group(2)
        targets.setdefault(layer, {})[storage] = shard
    if sorted(targets) != list(range(40)):
        raise OverlayError(f"expected backbone wo_b layers 0..39, found {sorted(targets)}")
    for layer, storage in targets.items():
        if set(storage) != {"weight", "scale"}:
            raise OverlayError(f"layer {layer} lacks a wo_b weight/scale pair")
        if storage["weight"] != storage["scale"]:
            raise OverlayError(f"layer {layer} wo_b weight and scale are in different shards")
    return targets


def _direction_for_layer(bank: Any, layer: int, domain: str, site: str) -> np.ndarray:
    layers = bank["layers"].astype(np.int64)
    positions = np.flatnonzero(layers == layer)
    direction_key = f"direction__{domain}__{site}"
    valid_key = f"valid_mask__{domain}__{site}"
    if direction_key not in bank or valid_key not in bank or len(positions) != 1:
        raise OverlayError(f"direction bank lacks a unique {domain}/{site} layer {layer}")
    position = int(positions[0])
    if not bank[valid_key][position]:
        raise OverlayError(f"direction is invalid for layer {layer}")
    direction = np.asarray(bank[direction_key][position], dtype=np.float32)
    if direction.shape != (5120,) or not np.isfinite(direction).all():
        raise OverlayError(f"invalid direction shape/value at layer {layer}: {direction.shape}")
    return direction


def _validate_config(config: dict, config_path: Path) -> dict:
    required = {
        "schema_version", "run_id", "source", "direction_bank", "projection",
        "target", "output", "validation", "acceptance_owner",
    }
    missing = sorted(required - set(config))
    if missing:
        raise OverlayError(f"run config lacks required fields: {missing}")
    if config["schema_version"] != 1:
        raise OverlayError("unsupported overlay run-config schema")
    source = Path(config["source"]["path"]).resolve()
    output = Path(config["output"]["path"]).resolve()
    bank = Path(config["direction_bank"]["path"]).resolve()
    if source == output or source in output.parents:
        raise OverlayError("output must be separate from and not nested inside the source")
    if config_path.resolve() == output:
        raise OverlayError("run config cannot be the output directory")
    if output.exists():
        raise OverlayError(f"output already exists: {output}")
    layers = config["target"].get("layers")
    if not isinstance(layers, list) or not layers or len(layers) != len(set(layers)):
        raise OverlayError("target.layers must be one nonempty unique list")
    if any(isinstance(layer, bool) or not isinstance(layer, int) or layer < 0 or layer > 39
           for layer in layers):
        raise OverlayError("target layers must be integers in 0..39")
    if config["target"].get("tensor_class") != "backbone_attention_wo_b":
        raise OverlayError("only backbone_attention_wo_b overlays are supported")
    if config["target"].get("mtp_policy") != "excluded":
        raise OverlayError("MTP/DSpark must be explicitly excluded")
    projection = config["projection"]
    if projection.get("working_precision") != "float32":
        raise OverlayError("DWM projection working precision must be float32")
    if projection.get("requantization_passes") != 1:
        raise OverlayError("exactly one requantization pass is required")
    alpha = projection.get("alpha")
    passes = projection.get("passes")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not np.isfinite(alpha):
        raise OverlayError("projection alpha must be finite")
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
        raise OverlayError("projection passes must be a positive integer")
    if projection.get("norm_restore_mode") not in {"row", "global"}:
        raise OverlayError("norm_restore_mode must be row or global")
    return {"source": source, "output": output, "bank": bank, "layers": layers}


def build_overlay(config_path: Path) -> dict:
    config_path = config_path.resolve()
    config_raw = _read_small_regular(config_path, 4 * 1024 * 1024)
    config = json.loads(config_raw)
    paths = _validate_config(config, config_path)
    source, output, bank_path = paths["source"], paths["output"], paths["bank"]
    config_source = _read_small_regular(source / "config.json", 4 * 1024 * 1024)
    index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    index = json.loads(index_raw)
    if _sha256(config_source) != config["source"].get("config_sha256"):
        raise OverlayError("source config hash does not match run config")
    if _sha256(index_raw) != config["source"].get("index_sha256"):
        raise OverlayError("source index hash does not match run config")
    if sha256_file(bank_path) != config["direction_bank"].get("sha256"):
        raise OverlayError("direction-bank hash does not match run config")
    all_targets = discover_wo_b_targets(index)
    layers = paths["layers"]
    if config["target"].get("expected_weight_count") != len(layers):
        raise OverlayError("expected target count does not match target layer list")

    estimated = sum(5120 * 8192 + 160 * 256 + 64 * 1024 for _ in layers)
    free = shutil.disk_usage(output.parent).free
    if free < estimated * 1.25:
        raise OverlayError(f"insufficient output capacity: need {estimated}, free {free}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent))
    layer_records = []
    overlay_index: dict[str, str] = {}
    try:
        with np.load(bank_path, allow_pickle=False) as bank:
            domain = config["direction_bank"]["domain"]
            site = config["direction_bank"]["site"]
            for layer in layers:
                direction = _direction_for_layer(bank, layer, domain, site)
                stem = f"layers.{layer}.attn.wo_b"
                codes, weight_meta = read_tensor(source, index, stem + ".weight")
                scales, scale_meta = read_tensor(source, index, stem + ".scale")
                decoded = decode_fp8_block(codes, scales)
                edited = project_residual_write(
                    decoded,
                    direction,
                    float(config["projection"]["alpha"]),
                    passes=int(config["projection"]["passes"]),
                    norm_restore=bool(config["projection"].get("norm_restore", True)),
                    norm_restore_mode=config["projection"]["norm_restore_mode"],
                    row_chunk=64,
                )
                new_codes, new_scales = encode_fp8_dynamic_scales(
                    edited,
                    original_codes=codes,
                    minimum_scales=scales,
                    row_chunk=64,
                )
                filename = f"layer-{layer:05d}-wo-b.safetensors"
                path = temporary / filename
                atomic_raw_safetensors(
                    path,
                    {
                        stem + ".weight": (weight_meta["dtype"], new_codes),
                        stem + ".scale": (scale_meta["dtype"], new_scales),
                    },
                    metadata={
                        "format": "blackfrost-dwmip-v41-wo-b-overlay-v1",
                        "run_id": config["run_id"],
                        "source_revision": config["source"]["revision"],
                    },
                )
                weight_changed = bool(np.any(new_codes != codes))
                scale_changed = bool(np.any(new_scales != scales))
                layer_records.append({
                    "layer": layer,
                    "weight_name": stem + ".weight",
                    "scale_name": stem + ".scale",
                    "source_shard": weight_meta["shard"],
                    "overlay_file": filename,
                    "overlay_file_sha256": sha256_file(path),
                    "source_weight_sha256": weight_meta["tensor_sha256"],
                    "source_scale_sha256": scale_meta["tensor_sha256"],
                    "overlay_weight_sha256": hashlib.sha256(new_codes.tobytes()).hexdigest(),
                    "overlay_scale_sha256": hashlib.sha256(new_scales.tobytes()).hexdigest(),
                    "weight_changed": weight_changed,
                    "scale_changed": scale_changed,
                    "changed_code_count": int(np.count_nonzero(new_codes != codes)),
                    "changed_scale_count": int(np.count_nonzero(new_scales != scales)),
                })
                overlay_index[stem + ".weight"] = filename
                overlay_index[stem + ".scale"] = filename
                print(json.dumps({
                    "layer": layer,
                    "weight_changed": weight_changed,
                    "scale_changed": scale_changed,
                    "file": filename,
                }, sort_keys=True), flush=True)
                del codes, scales, decoded, edited, new_codes, new_scales

        index_payload = {
            "schema_version": 1,
            "format": "blackfrost-dwmip-v41-wo-b-overlay",
            "base_model": str(source),
            "weight_map": dict(sorted(overlay_index.items())),
        }
        (temporary / "overlay.index.json").write_text(
            json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = {
            "schema_version": 1,
            "status": "built_unverified",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "run_config_path": str(config_path),
            "run_config_sha256": _sha256(config_raw),
            "run_id": config["run_id"],
            "source": {
                "path": str(source),
                "config_sha256": _sha256(config_source),
                "index_sha256": _sha256(index_raw),
                "revision": config["source"]["revision"],
            },
            "direction_bank": {
                "path": str(bank_path),
                "sha256": sha256_file(bank_path),
                "domain": config["direction_bank"]["domain"],
                "site": config["direction_bank"]["site"],
            },
            "projection": config["projection"],
            "target": config["target"],
            "overlay_policy": "overlay tensors take precedence; every absent tensor falls back to immutable base",
            "layer_records": layer_records,
            "overlay_tensor_count": len(overlay_index),
            "changed_weight_count": sum(record["weight_changed"] for record in layer_records),
            "changed_scale_count": sum(record["scale_changed"] for record in layer_records),
            "weights_written_to_source": False,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return manifest
