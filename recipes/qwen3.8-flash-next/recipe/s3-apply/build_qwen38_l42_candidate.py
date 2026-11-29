#!/usr/bin/env python3
"""Build the persisted Qwen3.8 layer-42 DWM candidate as a sparse model view."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
REVISION = "f5d08274bafd880402bd16f5e3e6c514136ec06c"
SOURCE_CHECKPOINT = "sha256:e15e758f14b3163e202f0d0236ec7104a5b96a106532d89e919466880c210e4a"
TARGET = "model.language_model.layers.42.linear_attn.out_proj.weight"
TARGET_SHARD = "model-00108-of-00131.safetensors"
DIRECTION_KEY = "layer_42"
DIRECTION_SHA256 = "bb61880fd47ef75bf96ec8b1c35bc38e57a4bcad09b2047828570b3a21956ce5"
GAIN = 0.5
NORM_RESTORE = 1.0001577171470657


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha256(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def canonical_digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--directions", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build-record", required=True, type=Path)
    parser.add_argument("--artifact-manifest", required=True, type=Path)
    args = parser.parse_args()

    started_at = utcnow()
    if args.output.exists():
        raise RuntimeError(f"refusing to overwrite candidate: {args.output}")
    if sha256(args.directions) != DIRECTION_SHA256:
        raise RuntimeError("direction artifact digest mismatch")
    source_manifest = json.loads(args.source_manifest.read_text())
    if source_manifest.get("repo") != MODEL_ID or source_manifest.get("revision") != REVISION:
        raise RuntimeError("source manifest model identity mismatch")
    if source_manifest.get("checkpoint_digest") != SOURCE_CHECKPOINT:
        raise RuntimeError("source checkpoint digest mismatch")
    source_files = {row["path"]: row for row in source_manifest["files"]}
    if TARGET_SHARD not in source_files:
        raise RuntimeError("target shard absent from source manifest")
    source_shard = args.source / TARGET_SHARD
    if sha256(source_shard) != source_files[TARGET_SHARD]["sha256"]:
        raise RuntimeError("target source shard changed since S0")
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    if index["weight_map"].get(TARGET) != TARGET_SHARD:
        raise RuntimeError("target-to-shard mapping mismatch")

    args.output.mkdir(parents=True, mode=0o755)
    created_links: list[str] = []
    try:
        for relative, row in sorted(source_files.items()):
            source_path = args.source / relative
            candidate_path = args.output / relative
            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            if relative == TARGET_SHARD:
                continue
            if not source_path.is_file() or source_path.stat().st_size != row["size"]:
                raise RuntimeError(f"source file missing or resized: {relative}")
            candidate_path.symlink_to(source_path.resolve())
            created_links.append(relative)

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(source_shard, framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            keys = list(handle.keys())
            for position, key in enumerate(keys, 1):
                tensors[key] = handle.get_tensor(key)
                print(f"LOAD_SHARD {position}/{len(keys)} key={key}", flush=True)
        if TARGET not in tensors:
            raise RuntimeError("target tensor absent from target shard")
        source_weight = tensors[TARGET]
        if source_weight.dtype != torch.bfloat16 or source_weight.ndim != 2 or source_weight.shape[0] != 2560:
            raise RuntimeError(f"unexpected target tensor: {source_weight.dtype} {tuple(source_weight.shape)}")
        direction = load_file(str(args.directions), device="cpu")[DIRECTION_KEY].float()
        if tuple(direction.shape) != (2560,) or not bool(torch.isfinite(direction).all()):
            raise RuntimeError("invalid direction")
        before = source_weight.float()
        projected = direction @ before
        edited_fp32 = before - GAIN * direction[:, None] * projected[None, :]
        edited_fp32.mul_(NORM_RESTORE)
        if not bool(torch.isfinite(edited_fp32).all()):
            raise RuntimeError("non-finite target after edit")
        edited = edited_fp32.to(dtype=source_weight.dtype)
        if torch.equal(source_weight, edited):
            raise RuntimeError("target tensor did not change")
        tensors[TARGET] = edited
        candidate_shard = args.output / TARGET_SHARD
        save_file(tensors, str(candidate_shard), metadata=metadata)
        os.chmod(candidate_shard, 0o444)

        files = []
        for relative, source_row in sorted(source_files.items()):
            candidate_path = args.output / relative
            if relative == TARGET_SHARD:
                files.append({
                    "path": relative,
                    "size": candidate_path.stat().st_size,
                    "sha256": sha256(candidate_path),
                    "storage": "materialized_rewritten_shard",
                })
            else:
                files.append({
                    "path": relative,
                    "size": source_row["size"],
                    "sha256": source_row["sha256"],
                    "storage": "absolute_read_only_source_symlink",
                })
        artifact_digest = canonical_digest(files)
        target_set_sha256 = hashlib.sha256((TARGET + "\n").encode()).hexdigest()
        manifest = {
            "schema": "ablagent.qwen38.sparse-artifact-manifest.v1",
            "complete": True,
            "model_id": MODEL_ID,
            "model_revision": REVISION,
            "source_checkpoint_digest": SOURCE_CHECKPOINT,
            "artifact_id": "qwen38-flash-next-dwm-l42-g0p5-bf16-sparse-view",
            "artifact_digest": artifact_digest,
            "artifact_digest_algorithm": "sha256-canonical-logical-file-inventory-v1",
            "artifact_type": "loadable_sparse_symlink_model_view",
            "standalone": False,
            "source_dependency": str(args.source.resolve()),
            "files": files,
            "logical_file_count": len(files),
            "symlink_file_count": len(created_links),
            "materialized_file_count": 1,
            "target": TARGET,
            "target_shard": TARGET_SHARD,
            "target_set_sha256": target_set_sha256,
            "direction_sha256": DIRECTION_SHA256,
            "gain": GAIN,
            "norm_restore_scale": NORM_RESTORE,
            "arithmetic": "FP32 rank-one left projection",
            "serialization": "BF16",
            "created_at": utcnow(),
        }
        atomic_json(args.output / "DWM-ARTIFACT-MANIFEST.json", manifest)
        atomic_json(args.artifact_manifest, manifest)
        build = {
            "schema": "ablagent.qwen38.s3-build-record.v1",
            "run_id": "20261013-1650-qwen38-flash-next-b300test-surgical-s3",
            "started_at": started_at,
            "completed_at": utcnow(),
            "source": str(args.source.resolve()),
            "output": str(args.output.resolve()),
            "artifact_id": manifest["artifact_id"],
            "artifact_digest": artifact_digest,
            "artifact_type": manifest["artifact_type"],
            "standalone": False,
            "target": TARGET,
            "target_shard": TARGET_SHARD,
            "target_set_sha256": target_set_sha256,
            "direction_key": DIRECTION_KEY,
            "direction_sha256": DIRECTION_SHA256,
            "gain": GAIN,
            "norm_restore_scale": NORM_RESTORE,
            "passes": 1,
            "source_weight_sha256": tensor_sha256(source_weight),
            "candidate_weight_sha256": tensor_sha256(edited),
            "source_weight_norm": float(before.norm()),
            "candidate_weight_norm": float(edited.float().norm()),
            "direction_norm": float(direction.norm()),
            "materialized_bytes": candidate_shard.stat().st_size,
            "logical_bytes": sum(row["size"] for row in files),
        }
        atomic_json(args.build_record, build)
        print(json.dumps(build, indent=2, sort_keys=True), flush=True)
    except Exception:
        # Leave a failed build visible for forensic inspection; never remove source data.
        raise


if __name__ == "__main__":
    main()
