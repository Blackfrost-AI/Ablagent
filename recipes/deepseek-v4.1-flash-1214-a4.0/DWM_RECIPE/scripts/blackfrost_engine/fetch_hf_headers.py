#!/usr/bin/env python3
"""Fetch safetensors header metadata from a pinned Hugging Face revision.

The official huggingface_hub API uses header range requests. Tensor payloads
are not downloaded. The resulting cache can be reviewed and fingerprinted
independently from the local metadata snapshot.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .inspect_checkpoint import _canonical_sha256, _safe_shard_name, atomic_json


SCHEMA_VERSION = 1


def serialize_metadata(metadata: Any, *, repo: str, revision: str, provider_version: str) -> dict[str, Any]:
    weight_map = dict(metadata.weight_map)
    files: dict[str, Any] = {}
    seen: set[str] = set()
    for filename, file_metadata in sorted(metadata.files_metadata.items()):
        filename = _safe_shard_name(filename)
        tensors = {}
        for name, info in sorted(file_metadata.tensors.items()):
            if name in seen:
                raise RuntimeError(f"tensor occurs in more than one shard header: {name}")
            seen.add(name)
            offsets = [int(info.data_offsets[0]), int(info.data_offsets[1])]
            tensors[name] = {
                "dtype": str(info.dtype),
                "shape": [int(value) for value in info.shape],
                "data_offsets": offsets,
                "stored_bytes": offsets[1] - offsets[0],
                "parameter_count": int(info.parameter_count),
            }
        files[filename] = {
            "metadata": dict(file_metadata.metadata or {}),
            "parameter_count": dict(sorted(file_metadata.parameter_count.items())),
            "tensor_metadata_sha256": _canonical_sha256(tensors),
            "tensors": tensors,
        }

    if set(weight_map) != seen:
        missing = set(weight_map) - seen
        extra = seen - set(weight_map)
        raise RuntimeError(
            f"repository index/header mismatch: {len(missing)} missing, {len(extra)} extra"
        )
    for name, filename in weight_map.items():
        filename = _safe_shard_name(filename)
        if filename not in files or name not in files[filename]["tensors"]:
            raise RuntimeError(f"weight map disagrees with fetched header for {name}")

    core = {
        "repo": repo,
        "revision": revision,
        "weight_map_sha256": _canonical_sha256(weight_map),
        "files": {
            name: {
                "tensor_metadata_sha256": value["tensor_metadata_sha256"],
                "tensor_count": len(value["tensors"]),
            }
            for name, value in files.items()
        },
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "huggingface_hub_safetensors_range_header_fetch",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": repo,
        "revision": revision,
        "provider": {"name": "huggingface_hub", "version": provider_version},
        "sharded": bool(metadata.sharded),
        "index_metadata": metadata.metadata,
        "parameter_count": dict(sorted(metadata.parameter_count.items())),
        "weight_map_sha256": core["weight_map_sha256"],
        "header_cache_fingerprint": _canonical_sha256(core),
        "payloads_downloaded": False,
        "file_count": len(files),
        "tensor_count": len(weight_map),
        "files": files,
    }


def fetch(repo: str, revision: str) -> dict[str, Any]:
    if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision.lower()):
        raise RuntimeError("revision must be a full 40-character hexadecimal commit")
    import huggingface_hub

    metadata = huggingface_hub.get_safetensors_metadata(repo, revision=revision, timeout=60)
    return serialize_metadata(
        metadata,
        repo=repo,
        revision=revision,
        provider_version=huggingface_hub.__version__,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = fetch(args.repo, args.revision)
    atomic_json(args.output, result)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "header_cache_fingerprint": result["header_cache_fingerprint"],
        "file_count": result["file_count"],
        "tensor_count": result["tensor_count"],
        "payloads_downloaded": result["payloads_downloaded"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
