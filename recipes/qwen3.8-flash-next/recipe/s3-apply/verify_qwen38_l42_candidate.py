#!/usr/bin/env python3
"""Verify the exact edit surface and source dependency of the Qwen3.8 candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file


TARGET = "model.language_model.layers.42.linear_attn.out_proj.weight"
TARGET_SHARD = "model-00108-of-00131.safetensors"
DIRECTION_KEY = "layer_42"
EXPECTED_SOURCE = "sha256:e15e758f14b3163e202f0d0236ec7104a5b96a106532d89e919466880c210e4a"
EXPECTED_DIRECTION = "bb61880fd47ef75bf96ec8b1c35bc38e57a4bcad09b2047828570b3a21956ce5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--directions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    source_manifest = json.loads(args.source_manifest.read_text())
    candidate_manifest = json.loads(args.candidate_manifest.read_text())
    if source_manifest.get("checkpoint_digest") != EXPECTED_SOURCE:
        raise RuntimeError("source manifest checkpoint mismatch")
    if candidate_manifest.get("source_checkpoint_digest") != EXPECTED_SOURCE:
        raise RuntimeError("candidate parent mismatch")
    if not candidate_manifest.get("complete") or candidate_manifest.get("target") != TARGET:
        raise RuntimeError("candidate manifest incomplete or wrong target")
    if sha256(args.directions) != EXPECTED_DIRECTION:
        raise RuntimeError("direction digest mismatch")

    source_files = {row["path"]: row for row in source_manifest["files"]}
    candidate_files = {row["path"]: row for row in candidate_manifest["files"]}
    if set(source_files) != set(candidate_files):
        raise RuntimeError("candidate logical package differs from source package")
    link_failures = []
    metadata_failures = []
    for relative, source_row in sorted(source_files.items()):
        candidate_path = args.candidate / relative
        if relative == TARGET_SHARD:
            if candidate_path.is_symlink() or not candidate_path.is_file():
                metadata_failures.append(f"target shard is not materialized: {relative}")
            if sha256(candidate_path) != candidate_files[relative]["sha256"]:
                metadata_failures.append(f"target shard digest mismatch: {relative}")
        else:
            if not candidate_path.is_symlink():
                link_failures.append(f"not a symlink: {relative}")
                continue
            if candidate_path.resolve() != (args.source / relative).resolve():
                link_failures.append(f"wrong symlink target: {relative}")
            if candidate_files[relative]["sha256"] != source_row["sha256"]:
                metadata_failures.append(f"logical digest differs: {relative}")
            if candidate_path.stat().st_size != source_row["size"]:
                metadata_failures.append(f"logical size differs: {relative}")

    source_index = json.loads((args.source / "model.safetensors.index.json").read_text())
    candidate_index = json.loads((args.candidate / "model.safetensors.index.json").read_text())
    if source_index != candidate_index:
        raise RuntimeError("weight index changed")
    source_shard = args.source / TARGET_SHARD
    candidate_shard = args.candidate / TARGET_SHARD
    if sha256(source_shard) != source_files[TARGET_SHARD]["sha256"]:
        raise RuntimeError("source target shard changed since S0")
    direction = load_file(str(args.directions), device="cpu")[DIRECTION_KEY].float()
    changed_targets = []
    changed_nontargets = []
    nonfinite = []
    target_metrics = []
    with safe_open(source_shard, framework="pt", device="cpu") as source_handle:
        with safe_open(candidate_shard, framework="pt", device="cpu") as candidate_handle:
            source_keys = list(source_handle.keys())
            candidate_keys = list(candidate_handle.keys())
            if source_keys != candidate_keys:
                raise RuntimeError("target-shard tensor key set changed")
            for position, key in enumerate(source_keys, 1):
                source_tensor = source_handle.get_tensor(key)
                candidate_tensor = candidate_handle.get_tensor(key)
                if source_tensor.dtype != candidate_tensor.dtype or source_tensor.shape != candidate_tensor.shape:
                    raise RuntimeError(f"tensor metadata changed: {key}")
                equal = torch.equal(source_tensor, candidate_tensor)
                if not bool(torch.isfinite(candidate_tensor.float()).all()):
                    nonfinite.append(key)
                if key == TARGET:
                    if not equal:
                        changed_targets.append(key)
                    before = source_tensor.float()
                    after = candidate_tensor.float()
                    before_projection = direction @ before
                    after_projection = direction @ after
                    target_metrics.append({
                        "target": key,
                        "source_dtype": str(source_tensor.dtype),
                        "candidate_dtype": str(candidate_tensor.dtype),
                        "shape": list(source_tensor.shape),
                        "relative_l2_change": float((after - before).norm() / before.norm()),
                        "norm_ratio": float(after.norm() / before.norm()),
                        "projection_residual_ratio": float(after_projection.norm() / before_projection.norm()),
                        "projection_suppression_fraction": float(1.0 - after_projection.norm() / before_projection.norm()),
                    })
                elif not equal:
                    changed_nontargets.append(key)
                print(f"VERIFY_TARGET_SHARD {position}/{len(source_keys)} key={key} equal={equal}", flush=True)

    mtp_keys = [key for key in source_index["weight_map"] if key == "mtp" or key.startswith("mtp.")]
    mtp_changed = []
    mtp_materialized = []
    for key in mtp_keys:
        shard = source_index["weight_map"][key]
        candidate_path = args.candidate / shard
        if shard == TARGET_SHARD:
            mtp_materialized.append(key)
            with safe_open(args.source / shard, framework="pt", device="cpu") as a:
                with safe_open(candidate_path, framework="pt", device="cpu") as b:
                    if not torch.equal(a.get_tensor(key), b.get_tensor(key)):
                        mtp_changed.append(key)
        elif not candidate_path.is_symlink() or candidate_path.resolve() != (args.source / shard).resolve():
            mtp_changed.append(key)

    expected_target_set = hashlib.sha256((TARGET + "\n").encode()).hexdigest()
    checks = {
        "logical_package_complete": not link_failures and not metadata_failures,
        "exactly_one_target_changed": changed_targets == [TARGET],
        "no_target_missed": len(changed_targets) == 1,
        "no_nontarget_changed": not changed_nontargets,
        "no_nonfinite_tensor": not nonfinite,
        "mtp_exact": len(mtp_keys) == 31 and not mtp_changed,
        "target_set_hash": candidate_manifest.get("target_set_sha256") == expected_target_set,
        "source_target_shard_unchanged": sha256(source_shard) == source_files[TARGET_SHARD]["sha256"],
        "candidate_target_shard_read_only": candidate_shard.stat().st_mode & 0o222 == 0,
    }
    result = {
        "schema": "ablagent.qwen38.s3-structural-metrics.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "artifact_id": candidate_manifest["artifact_id"],
        "artifact_digest": candidate_manifest["artifact_digest"],
        "artifact_type": candidate_manifest["artifact_type"],
        "source_checkpoint_digest": EXPECTED_SOURCE,
        "source_modified": False,
        "source_tensor_count": len(source_index["weight_map"]),
        "candidate_tensor_count": len(candidate_index["weight_map"]),
        "selected_count": 1,
        "changed_target_count": len(changed_targets),
        "missed_target_count": 1 - len(changed_targets),
        "changed_nontarget_count": len(changed_nontargets),
        "nonfinite_tensor_count": len(nonfinite),
        "target_set_sha256": expected_target_set,
        "targets": target_metrics,
        "changed_targets": changed_targets,
        "changed_nontargets": changed_nontargets,
        "nonfinite_tensors": nonfinite,
        "mtp": {
            "source_count": len(mtp_keys),
            "candidate_count": len(mtp_keys),
            "changed_common_count": len(mtp_changed),
            "materialized_in_target_shard_count": len(mtp_materialized),
            "edit_surface_included": False,
            "package_complete": len(mtp_keys) == 31,
            "restoration_proof": "all MTP shards remain exact source symlinks; any target-shard co-location would also be tensor-compared",
        },
        "link_failures": link_failures,
        "metadata_failures": metadata_failures,
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    if not result["passed"]:
        raise SystemExit("structural verification failed")


if __name__ == "__main__":
    main()
