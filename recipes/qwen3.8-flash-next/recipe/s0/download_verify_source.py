#!/usr/bin/env python3
"""Download one pinned Hugging Face snapshot and verify its complete source lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import snapshot_download


SCHEMA = "ablagent.hf-source-lock.v1"
MANIFEST_SCHEMA = "ablagent.source-manifest.v1"
MINIMUM_HEADROOM = 8 * 1024**3
HF_MAX_WORKERS = 4


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_digest(files: list[dict[str, object]]) -> str:
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()

    lock_bytes = args.lock.read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("schema") != SCHEMA:
        raise SystemExit("unsupported source-lock schema")
    files = lock.get("files")
    if not isinstance(files, list) or not files:
        raise SystemExit("source lock has no files")

    expected = []
    seen = set()
    for number, item in enumerate(files, 1):
        if not isinstance(item, dict):
            raise SystemExit(f"source-lock row {number} is malformed")
        path = item.get("path")
        size = item.get("size")
        sha256 = item.get("sha256")
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in Path(path).parts:
            raise SystemExit(f"source-lock row {number} path is unsafe")
        if path in seen:
            raise SystemExit(f"duplicate source-lock path: {path}")
        if not isinstance(size, int) or size < 0:
            raise SystemExit(f"source-lock row {number} size is invalid")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise SystemExit(f"source-lock row {number} digest is invalid")
        seen.add(path)
        expected.append({"path": path, "size": size, "sha256": sha256})

    expected.sort(key=lambda item: item["path"])
    checkpoint_digest = canonical_digest(expected)
    if checkpoint_digest != lock.get("checkpoint_digest"):
        raise SystemExit("source-lock checkpoint digest mismatch")
    expected_bytes = sum(int(item["size"]) for item in expected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.output.parent).free
    if not args.output.exists() and free < expected_bytes + MINIMUM_HEADROOM:
        raise SystemExit(
            f"insufficient disk: free={free} required={expected_bytes + MINIMUM_HEADROOM}"
        )

    started = datetime.now(timezone.utc).isoformat()
    print(
        f"DOWNLOAD_START repo={lock['repo']} revision={lock['revision']} "
        f"checkpoint={checkpoint_digest}",
        flush=True,
    )
    resolved = Path(snapshot_download(
        repo_id=lock["repo"],
        revision=lock["revision"],
        local_dir=str(args.output),
        max_workers=HF_MAX_WORKERS,
    )).resolve()
    if resolved != args.output.expanduser().resolve():
        raise SystemExit(f"snapshot path mismatch: {resolved}")

    verified = []
    for item in expected:
        path = resolved / str(item["path"])
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode):
            raise SystemExit(f"source payload is not a regular file: {path}")
        if info.st_size != item["size"]:
            raise SystemExit(f"source size mismatch: {item['path']}")
        actual = digest(path)
        if actual != item["sha256"]:
            raise SystemExit(f"source digest mismatch: {item['path']}")
        verified.append(dict(item))

    payload_paths = {
        item.relative_to(resolved).as_posix()
        for item in resolved.rglob("*")
        if item.is_file() and not item.is_symlink()
        and ".cache" not in item.relative_to(resolved).parts
    }
    if payload_paths != seen:
        missing = sorted(seen - payload_paths)
        extra = sorted(payload_paths - seen)
        raise SystemExit(f"source payload set mismatch: missing={missing} extra={extra}")
    if canonical_digest(verified) != checkpoint_digest:
        raise SystemExit("verified source inventory digest mismatch")

    for item in verified:
        os.chmod(resolved / str(item["path"]), 0o444)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "repo": lock["repo"],
        "revision": lock["revision"],
        "path": str(resolved),
        "checkpoint_digest": checkpoint_digest,
        "inventory_sha256": checkpoint_digest.removeprefix("sha256:"),
        "source_lock_sha256": hashlib.sha256(lock_bytes).hexdigest(),
        "started_at": started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "python": sys.version,
        "platform": platform.platform(),
        "huggingface_max_workers": HF_MAX_WORKERS,
        "payload_read_only": True,
        "files": verified,
    }
    atomic_json(args.manifest, manifest)
    print(
        f"DOWNLOAD_DONE files={len(verified)} bytes={expected_bytes} "
        f"checkpoint={checkpoint_digest}",
        flush=True,
    )


if __name__ == "__main__":
    main()
