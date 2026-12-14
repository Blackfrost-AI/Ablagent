#!/usr/bin/env python3
"""Materialize a verified sparse FP8 overlay into independent source shards."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import time
from pathlib import Path

from .fp8_overlay import sha256_file
from .inspect_checkpoint import _read_small_regular, _sha256, atomic_json, read_safetensors_header
from .verify_fp8_overlay import verify as verify_overlay


class MaterializeError(RuntimeError):
    pass


def _raw_tensor(path: Path, name: str) -> tuple[bytes, dict]:
    header = read_safetensors_header(path)
    info = header["tensors"].get(name)
    if info is None:
        raise MaterializeError(f"{path.name} lacks {name}")
    lo, hi = info["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = os.pread(fd, hi - lo, 8 + header["header_bytes"] + lo)
    finally:
        os.close(fd)
    if len(raw) != hi - lo:
        raise MaterializeError(f"short tensor read for {name}")
    return raw, info


def _source_audit(path: Path) -> dict:
    resolved = path.resolve(strict=True)
    stat = resolved.stat()
    header = read_safetensors_header(resolved)
    with resolved.open("rb") as handle:
        raw_header = handle.read(8 + header["header_bytes"])
    return {
        "resolved_path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
        "header_sha256": hashlib.sha256(raw_header).hexdigest(),
    }


def _write_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.pwrite(fd, view[written:], offset + written)
        if count <= 0:
            raise MaterializeError("short pwrite while patching shard")
        written += count


def copy_patch_shard(source: Path, destination: Path, replacements: dict[str, Path]) -> list[dict]:
    """Copy one shard and replace equal-layout tensor byte ranges."""
    if destination.exists():
        raise MaterializeError(f"destination already exists: {destination}")
    source_header = read_safetensors_header(source)
    shutil.copyfile(source, destination)
    os.chmod(destination, 0o600)
    if source.resolve().stat().st_ino == destination.stat().st_ino:
        raise MaterializeError("materialized shard must not share an inode with source")
    records = []
    fd = os.open(destination, os.O_RDWR)
    try:
        for name, overlay_file in sorted(replacements.items()):
            source_info = source_header["tensors"].get(name)
            if source_info is None:
                raise MaterializeError(f"source shard lacks {name}")
            raw, overlay_info = _raw_tensor(overlay_file, name)
            if source_info["dtype"] != overlay_info["dtype"]:
                raise MaterializeError(f"dtype mismatch for {name}")
            if source_info["shape"] != overlay_info["shape"]:
                raise MaterializeError(f"shape mismatch for {name}")
            lo, hi = source_info["data_offsets"]
            if len(raw) != hi - lo:
                raise MaterializeError(f"byte-length mismatch for {name}")
            absolute = 8 + source_header["header_bytes"] + lo
            _write_all(fd, raw, absolute)
            records.append({
                "name": name,
                "dtype": source_info["dtype"],
                "shape": source_info["shape"],
                "absolute_offsets": [absolute, absolute + len(raw)],
                "overlay_file": overlay_file.name,
                "tensor_sha256": hashlib.sha256(raw).hexdigest(),
            })
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(destination, 0o444)
    return records


def materialize(source: Path, overlay: Path, output: Path, *, base_repo: str, base_revision: str) -> dict:
    source, overlay, output = source.resolve(), overlay.resolve(), output.resolve()
    if output == source or source in output.parents or output == overlay or overlay in output.parents:
        raise MaterializeError("output must be separate from source and overlay")
    if output.exists():
        raise MaterializeError(f"output already exists: {output}")
    verification = verify_overlay(source, overlay)
    if not verification.get("all_passed"):
        raise MaterializeError("overlay independent verification did not pass")

    source_index_raw = _read_small_regular(source / "model.safetensors.index.json", 128 * 1024 * 1024)
    source_index = json.loads(source_index_raw)
    overlay_index_raw = _read_small_regular(overlay / "overlay.index.json", 16 * 1024 * 1024)
    overlay_index = json.loads(overlay_index_raw)
    groups: dict[str, dict[str, Path]] = {}
    for name, overlay_name in overlay_index["weight_map"].items():
        shard = source_index["weight_map"].get(name)
        if shard is None:
            raise MaterializeError(f"source index lacks overlay tensor {name}")
        groups.setdefault(shard, {})[name] = overlay / overlay_name
    if sum(len(names) for names in groups.values()) != verification["overlay"]["overlay_tensor_count"]:
        raise MaterializeError("overlay tensor count changed during materialization planning")

    required = sum((source / shard).resolve(strict=True).stat().st_size for shard in groups)
    free = shutil.disk_usage(output.parent).free
    if free < int(required * 1.10):
        raise MaterializeError(f"insufficient capacity: need at least {int(required * 1.10)}, free {free}")
    output.mkdir(parents=True)
    records = []
    try:
        for position, shard in enumerate(sorted(groups), start=1):
            source_path = (source / shard).resolve(strict=True)
            before = _source_audit(source_path)
            partial = output / f".{shard}.partial"
            destination = output / shard
            tensor_records = copy_patch_shard(source_path, partial, groups[shard])
            after = _source_audit(source_path)
            if before != after:
                raise MaterializeError(f"source audit changed while materializing {shard}")
            destination_sha256 = sha256_file(partial)
            os.replace(partial, destination)
            record = {
                "shard": shard,
                "source_audit": before,
                "destination_bytes": destination.stat().st_size,
                "destination_sha256": destination_sha256,
                "patched_tensors": tensor_records,
            }
            records.append(record)
            atomic_json(output / ".materialization-state.json", {
                "schema_version": 1,
                "status": "building",
                "base_repo": base_repo,
                "base_revision": base_revision,
                "source_index_sha256": _sha256(source_index_raw),
                "overlay_index_sha256": _sha256(overlay_index_raw),
                "completed": records,
            })
            print(json.dumps({
                "position": position,
                "total": len(groups),
                "shard": shard,
                "bytes": destination.stat().st_size,
                "patched_tensor_count": len(tensor_records),
                "sha256": destination_sha256,
            }, sort_keys=True), flush=True)
    except BaseException:
        for partial in output.glob(".*.partial"):
            partial.unlink(missing_ok=True)
        raise

    manifest = {
        "schema_version": 1,
        "status": "materialized_unverified",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_repo": base_repo,
        "base_revision": base_revision,
        "source": str(source),
        "source_config_sha256": _sha256(_read_small_regular(source / "config.json", 4 * 1024 * 1024)),
        "source_index_sha256": _sha256(source_index_raw),
        "overlay": str(overlay),
        "overlay_manifest_sha256": sha256_file(overlay / "manifest.json"),
        "overlay_verification_sha256": sha256_file(overlay / "verification.json"),
        "patched_shard_count": len(records),
        "patched_tensor_count": sum(len(record["patched_tensors"]) for record in records),
        "unchanged_shards_policy": "server-side duplicate of the pinned upstream repository",
        "source_weights_modified": False,
        "records": records,
    }
    atomic_json(output / "materialization-manifest.json", manifest)
    (output / ".materialization-state.json").unlink(missing_ok=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-repo", required=True)
    parser.add_argument("--base-revision", required=True)
    args = parser.parse_args(argv)
    result = materialize(
        args.source, args.overlay, args.output,
        base_repo=args.base_repo, base_revision=args.base_revision,
    )
    print(json.dumps({
        "status": result["status"],
        "patched_shard_count": result["patched_shard_count"],
        "patched_tensor_count": result["patched_tensor_count"],
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
