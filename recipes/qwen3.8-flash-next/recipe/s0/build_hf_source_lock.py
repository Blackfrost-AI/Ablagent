#!/usr/bin/env python3
"""Build a canonical source lock from one immutable Hugging Face revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def canonical_digest(files: list[dict[str, object]]) -> str:
    payload = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    if info.sha != args.revision:
        raise SystemExit(f"resolved revision mismatch: {info.sha}")
    files: list[dict[str, object]] = []
    for sibling in sorted(info.siblings, key=lambda item: item.rfilename):
        path = sibling.rfilename
        if sibling.lfs is not None:
            digest = sibling.lfs.sha256
            size = int(sibling.lfs.size)
            source = "hf-lfs-metadata"
        else:
            local = Path(hf_hub_download(args.repo, path, revision=args.revision))
            digest = sha256(local)
            size = local.stat().st_size
            source = "hf-resolve-content"
        if len(digest) != 64 or size < 0:
            raise SystemExit(f"invalid metadata for {path}")
        files.append({"hash_source": source, "path": path, "sha256": digest, "size": size})

    identity_rows = [
        {"path": item["path"], "sha256": item["sha256"], "size": item["size"]}
        for item in files
    ]
    payload = {
        "schema": "ablagent.hf-source-lock.v1",
        "repo": args.repo,
        "revision": args.revision,
        "digest_algorithm": "sha256-canonical-file-inventory-v1",
        "checkpoint_digest": canonical_digest(identity_rows),
        "files": files,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.chmod(temporary, 0o600)
    os.replace(temporary, args.output)
    print(json.dumps({
        "checkpoint_digest": payload["checkpoint_digest"],
        "files": len(files),
        "bytes": sum(int(item["size"]) for item in files),
        "revision": args.revision,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
