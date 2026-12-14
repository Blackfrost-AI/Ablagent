#!/usr/bin/env python3
"""Independently verify materialized FP8 shards against source and overlay bytes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from .inspect_checkpoint import _read_small_regular, atomic_json, read_safetensors_header
from .verify_fp8_overlay import verify as verify_overlay


class MaterializedVerifyError(RuntimeError):
    pass


def _raw_tensor(path: Path, name: str) -> tuple[bytes, dict]:
    header = read_safetensors_header(path)
    info = header["tensors"].get(name)
    if info is None:
        raise MaterializedVerifyError(f"{path.name} lacks {name}")
    lo, hi = info["data_offsets"]
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = os.pread(fd, hi - lo, 8 + header["header_bytes"] + lo)
    finally:
        os.close(fd)
    if len(raw) != hi - lo:
        raise MaterializedVerifyError(f"short tensor read for {name}")
    return raw, info


def _same_outside_ranges(source: Path, candidate: Path, allowed: list[tuple[int, int]]) -> str:
    size = source.stat().st_size
    if candidate.stat().st_size != size:
        raise MaterializedVerifyError(f"size mismatch for {candidate.name}")
    digest = hashlib.sha256()
    chunk_size = 16 * 1024 * 1024
    with source.open("rb", buffering=0) as left, candidate.open("rb", buffering=0) as right:
        position = 0
        while position < size:
            a = left.read(min(chunk_size, size - position))
            b = right.read(len(a))
            if len(b) != len(a):
                raise MaterializedVerifyError(f"short read for {candidate.name}")
            digest.update(b)
            cursor = 0
            for lo, hi in allowed:
                if hi <= position or lo >= position + len(a):
                    continue
                rel_lo = max(lo, position) - position
                rel_hi = min(hi, position + len(a)) - position
                if a[cursor:rel_lo] != b[cursor:rel_lo]:
                    raise MaterializedVerifyError(
                        f"non-target bytes differ in {candidate.name} near absolute offset {position + cursor}"
                    )
                cursor = max(cursor, rel_hi)
            if a[cursor:] != b[cursor:]:
                raise MaterializedVerifyError(
                    f"non-target bytes differ in {candidate.name} near absolute offset {position + cursor}"
                )
            position += len(a)
    return digest.hexdigest()


def verify(source: Path, overlay: Path, materialized: Path) -> dict:
    source, overlay, materialized = source.resolve(), overlay.resolve(), materialized.resolve()
    overlay_result = verify_overlay(source, overlay)
    if not overlay_result.get("all_passed"):
        raise MaterializedVerifyError("overlay verification failed")
    manifest = json.loads(_read_small_regular(
        materialized / "materialization-manifest.json", 64 * 1024 * 1024
    ))
    overlay_index = json.loads(_read_small_regular(overlay / "overlay.index.json", 16 * 1024 * 1024))
    source_index = json.loads(_read_small_regular(
        source / "model.safetensors.index.json", 128 * 1024 * 1024
    ))
    expected_shards = {record["shard"] for record in manifest["records"]}
    actual_shards = {path.name for path in materialized.glob("*.safetensors")}
    if actual_shards != expected_shards:
        raise MaterializedVerifyError("materialized shard set differs from manifest")

    by_shard: dict[str, list[tuple[str, Path]]] = {}
    for name, overlay_name in overlay_index["weight_map"].items():
        by_shard.setdefault(source_index["weight_map"][name], []).append((name, overlay / overlay_name))
    records = []
    for expected in manifest["records"]:
        shard = expected["shard"]
        source_path = (source / shard).resolve(strict=True)
        candidate = materialized / shard
        if source_path.stat().st_ino == candidate.stat().st_ino:
            raise MaterializedVerifyError(f"candidate shares source inode: {shard}")
        source_header = read_safetensors_header(source_path)
        candidate_header = read_safetensors_header(candidate)
        if source_header != candidate_header:
            raise MaterializedVerifyError(f"safetensors header changed: {shard}")
        allowed = []
        tensor_hashes = {}
        for name, overlay_file in sorted(by_shard[shard]):
            source_info = source_header["tensors"][name]
            overlay_raw, overlay_info = _raw_tensor(overlay_file, name)
            candidate_raw, candidate_info = _raw_tensor(candidate, name)
            if source_info != candidate_info:
                raise MaterializedVerifyError(f"candidate tensor layout changed: {name}")
            if source_info["dtype"] != overlay_info["dtype"] or source_info["shape"] != overlay_info["shape"]:
                raise MaterializedVerifyError(f"overlay tensor layout mismatch: {name}")
            if candidate_raw != overlay_raw:
                raise MaterializedVerifyError(f"candidate tensor bytes differ from overlay: {name}")
            lo, hi = source_info["data_offsets"]
            base = 8 + source_header["header_bytes"]
            allowed.append((base + lo, base + hi))
            tensor_hashes[name] = hashlib.sha256(candidate_raw).hexdigest()
        allowed.sort()
        destination_sha256 = _same_outside_ranges(source_path, candidate, allowed)
        if destination_sha256 != expected["destination_sha256"]:
            raise MaterializedVerifyError(f"materialized shard hash changed: {shard}")
        source_stat = source_path.stat()
        audit = expected["source_audit"]
        if (source_stat.st_size, source_stat.st_mtime_ns, source_stat.st_ino) != (
            audit["size"], audit["mtime_ns"], audit["inode"]
        ):
            raise MaterializedVerifyError(f"source audit changed: {shard}")
        records.append({
            "shard": shard,
            "destination_sha256": destination_sha256,
            "destination_bytes": candidate.stat().st_size,
            "patched_tensors": tensor_hashes,
            "non_target_bytes_equal": True,
        })
        print(json.dumps({
            "shard": shard,
            "verified": True,
            "patched_tensor_count": len(tensor_hashes),
            "non_target_bytes_equal": True,
        }, sort_keys=True), flush=True)
    return {
        "schema_version": 1,
        "status": "verified",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_repo": manifest["base_repo"],
        "base_revision": manifest["base_revision"],
        "materialization_manifest_sha256": hashlib.sha256(
            (materialized / "materialization-manifest.json").read_bytes()
        ).hexdigest(),
        "patched_shard_count": len(records),
        "patched_tensor_count": sum(len(record["patched_tensors"]) for record in records),
        "all_non_target_bytes_equal": True,
        "overlay_verification_passed": True,
        "source_weights_modified": False,
        "records": records,
        "all_passed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--materialized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = verify(args.source, args.overlay, args.materialized)
    atomic_json(args.output, result)
    print(json.dumps({
        "status": result["status"],
        "all_passed": result["all_passed"],
        "patched_shard_count": result["patched_shard_count"],
        "patched_tensor_count": result["patched_tensor_count"],
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
