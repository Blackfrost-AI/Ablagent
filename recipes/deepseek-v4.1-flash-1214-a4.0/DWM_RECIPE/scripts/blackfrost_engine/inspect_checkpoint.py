#!/usr/bin/env python3
"""Read-only checkpoint topology inspection without tensor allocation.

The inspector reads config/index bytes and the JSON header of each available
safetensors shard. It never reads tensor payloads. Missing shards are retained
in the manifest so the same command works against a metadata-only snapshot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import struct
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_INDEX_BYTES = 128 * 1024 * 1024
MAX_HEADER_BYTES = 512 * 1024 * 1024
MAX_HEADER_CACHE_BYTES = 256 * 1024 * 1024

DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "U16": 2,
    "I32": 4,
    "U32": 4,
    "I64": 8,
    "U64": 8,
    "F16": 2,
    "BF16": 2,
    "F32": 4,
    "F64": 8,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
}

EXPERT_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>w[123])\.(?P<storage>weight|scale)$"
)
SHARED_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.shared_experts\."
    r"(?P<projection>w[123])\.(?P<storage>weight|scale)$"
)
LAYER_RE = re.compile(r"^layers\.(?P<layer>\d+)\.(?P<tail>.+)$")
MTP_RE = re.compile(r"^mtp\.(?P<stage>\d+)\.(?P<tail>.+)$")


class InspectError(RuntimeError):
    """Checkpoint metadata is malformed or inconsistent."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return _sha256(raw)


def _read_small_regular(path: Path, limit: int) -> bytes:
    try:
        info = path.stat()
    except FileNotFoundError as exc:
        raise InspectError(f"required metadata file is missing: {path.name}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise InspectError(f"metadata path is not a regular file: {path}")
    if info.st_size <= 0 or info.st_size > limit:
        raise InspectError(f"metadata file size is outside 1..{limit} bytes: {path}")
    data = path.read_bytes()
    if len(data) != info.st_size:
        raise InspectError(f"metadata file changed while reading: {path}")
    return data


def _load_json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InspectError(f"invalid JSON in {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise InspectError(f"{label} must contain a JSON object")
    return value


def _safe_shard_name(name: Any) -> str:
    if not isinstance(name, str) or not name:
        raise InspectError("checkpoint index contains an invalid shard name")
    if Path(name).name != name or "\\" in name or not name.endswith(".safetensors"):
        raise InspectError(f"checkpoint shard must be a safetensors basename: {name!r}")
    return name


def _product(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def _validate_tensor_header(name: str, value: Any, payload_bytes: int) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise InspectError(f"safetensors entry {name!r} is not an object")
    dtype, shape, offsets = value.get("dtype"), value.get("shape"), value.get("data_offsets")
    if not isinstance(dtype, str) or not dtype:
        raise InspectError(f"safetensors entry {name!r} has no dtype")
    if not isinstance(shape, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in shape
    ):
        raise InspectError(f"safetensors entry {name!r} has an invalid shape")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or any(isinstance(item, bool) or not isinstance(item, int) for item in offsets)
    ):
        raise InspectError(f"safetensors entry {name!r} has invalid data offsets")
    lo, hi = offsets
    if lo < 0 or hi < lo or hi > payload_bytes:
        raise InspectError(f"safetensors entry {name!r} extends outside the shard")
    element_bytes = DTYPE_BYTES.get(dtype)
    expected = None if element_bytes is None else _product(shape) * element_bytes
    if expected is not None and hi - lo != expected:
        raise InspectError(
            f"safetensors entry {name!r} stores {hi - lo} bytes, expected {expected}"
        )
    return {
        "dtype": dtype,
        "shape": shape,
        "data_offsets": [lo, hi],
        "stored_bytes": hi - lo,
        "expected_bytes": expected,
    }


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and validate only the safetensors JSON header."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size < 10:
        raise InspectError(f"invalid safetensors shard: {path}")
    with path.open("rb", buffering=0) as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise InspectError(f"short safetensors length prefix: {path.name}")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len < 2 or header_len > MAX_HEADER_BYTES or 8 + header_len > info.st_size:
            raise InspectError(f"invalid safetensors header length in {path.name}: {header_len}")
        header_raw = handle.read(header_len)
    if len(header_raw) != header_len:
        raise InspectError(f"short safetensors header: {path.name}")
    header = _load_json(header_raw, path.name)
    metadata = header.pop("__metadata__", None)
    if metadata is not None and not isinstance(metadata, dict):
        raise InspectError(f"invalid __metadata__ in {path.name}")
    payload_bytes = info.st_size - 8 - header_len
    tensors = {
        name: _validate_tensor_header(name, value, payload_bytes)
        for name, value in sorted(header.items())
    }
    ranges = sorted((value["data_offsets"][0], value["data_offsets"][1], name)
                    for name, value in tensors.items())
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise InspectError(
                f"overlapping tensor payloads in {path.name}: {previous[2]} and {current[2]}"
            )
    return {
        "file_bytes": info.st_size,
        "header_bytes": header_len,
        "header_sha256": _sha256(header_raw),
        "payload_bytes": payload_bytes,
        "metadata": metadata,
        "tensors": tensors,
    }


def classify_tensor(name: str) -> dict[str, Any]:
    """Classify only roles established by the pinned DeepSeek implementation."""
    result: dict[str, Any] = {
        "role": "other",
        "layer": None,
        "expert": None,
        "projection": None,
        "storage": None,
        "mtp_stage": None,
        "dwm_surface": None,
    }

    lowered = name.lower()
    if any(part in lowered for part in ("visual", "vision", "image_encoder", "vision_tower")):
        result["role"] = "vision"
        return result
    if name.startswith("aligner.") or name in {"image_start", "image_end", "image_newline"}:
        result["role"] = "vision_adapter"
        return result

    mtp = MTP_RE.match(name)
    if mtp:
        result["role"] = "dspark_mtp"
        result["mtp_stage"] = int(mtp.group("stage"))
        return result

    expert = EXPERT_RE.match(name)
    if expert:
        projection = expert.group("projection")
        storage = expert.group("storage")
        result.update(
            role="routed_expert",
            layer=int(expert.group("layer")),
            expert=int(expert.group("expert")),
            projection=projection,
            storage=storage,
            dwm_surface="candidate" if projection == "w2" and storage == "weight" else None,
        )
        return result

    shared = SHARED_RE.match(name)
    if shared:
        projection = shared.group("projection")
        storage = shared.group("storage")
        result.update(
            role="shared_expert",
            layer=int(shared.group("layer")),
            projection=projection,
            storage=storage,
            dwm_surface="candidate" if projection == "w2" and storage == "weight" else None,
        )
        return result

    layer = LAYER_RE.match(name)
    if layer:
        result["layer"] = int(layer.group("layer"))
        tail = layer.group("tail")
        if tail.startswith("ffn.gate."):
            result["role"] = "router"
        elif tail.startswith("attn."):
            result["role"] = "attention"
            if tail == "attn.wo_b.weight":
                result["dwm_surface"] = "candidate"
                result["projection"] = "wo_b"
        elif tail.startswith("engram."):
            result["role"] = "engram"
        elif tail.startswith("ffn."):
            result["role"] = "ffn_other"
        else:
            result["role"] = "backbone_other"
        if name.endswith(".weight"):
            result["storage"] = "weight"
        elif name.endswith(".scale"):
            result["storage"] = "scale"
        return result

    if name == "embed.weight" or name.startswith("embed."):
        result["role"] = "embedding"
    elif name == "head.weight" or name.startswith("head."):
        result["role"] = "lm_head"
    elif name == "norm.weight" or name.startswith("norm."):
        result["role"] = "final_norm"
    return result


def _config_summary(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "architectures",
        "model_type",
        "torch_dtype",
        "dtype",
        "hidden_size",
        "num_hidden_layers",
        "num_experts",
        "n_routed_experts",
        "num_experts_per_tok",
        "quantization_config",
    )
    summary = {key: config[key] for key in keys if key in config}
    text = config.get("text_config")
    if isinstance(text, dict):
        summary["text_config"] = {key: text[key] for key in keys if key in text}
    return summary


def _stat_signature(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _load_header_cache(
    path: Path,
    normalized_map: dict[str, str],
    expected_by_shard: dict[str, set[str]],
    source_repo: str | None,
    source_revision: str | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], bytes]:
    raw = _read_small_regular(path, MAX_HEADER_CACHE_BYTES)
    cache = _load_json(raw, path.name)
    if cache.get("schema_version") != 1:
        raise InspectError("unsupported remote header-cache schema")
    if cache.get("payloads_downloaded") is not False:
        raise InspectError("remote header cache does not attest payload-free collection")
    if source_repo and cache.get("repo") != source_repo:
        raise InspectError("remote header-cache repository mismatch")
    if source_revision and cache.get("revision") != source_revision:
        raise InspectError("remote header-cache revision mismatch")
    if cache.get("weight_map_sha256") != _canonical_sha256(normalized_map):
        raise InspectError("remote header-cache weight map mismatch")
    files = cache.get("files")
    if not isinstance(files, dict) or set(files) != set(expected_by_shard):
        raise InspectError("remote header cache does not cover the indexed shard set")

    validated: dict[str, dict[str, Any]] = {}
    for shard, record in files.items():
        if not isinstance(record, dict) or not isinstance(record.get("tensors"), dict):
            raise InspectError(f"invalid remote header-cache record for {shard}")
        tensor_records = record["tensors"]
        if set(tensor_records) != expected_by_shard[shard]:
            missing = expected_by_shard[shard] - set(tensor_records)
            extra = set(tensor_records) - expected_by_shard[shard]
            raise InspectError(
                f"remote index/header mismatch for {shard}: {len(missing)} missing, {len(extra)} extra"
            )
        payload_bytes = max((value["data_offsets"][1] for value in tensor_records.values()), default=0)
        tensors = {
            name: _validate_tensor_header(name, value, payload_bytes)
            for name, value in sorted(tensor_records.items())
        }
        if record.get("tensor_metadata_sha256") != _canonical_sha256(tensor_records):
            raise InspectError(f"remote tensor metadata fingerprint mismatch for {shard}")
        validated[shard] = {
            "metadata": record.get("metadata"),
            "payload_bytes": payload_bytes,
            "tensor_metadata_sha256": record["tensor_metadata_sha256"],
            "tensors": tensors,
        }
    return validated, cache, raw


def inspect_checkpoint(
    source: Path,
    *,
    require_all_shards: bool = False,
    source_repo: str | None = None,
    source_revision: str | None = None,
    header_cache: Path | None = None,
) -> dict[str, Any]:
    source = source.resolve()
    if not source.is_dir():
        raise InspectError(f"source is not a directory: {source}")
    config_path = source / "config.json"
    index_path = source / "model.safetensors.index.json"
    metadata_before = {
        "config.json": _stat_signature(config_path),
        "model.safetensors.index.json": _stat_signature(index_path),
    }
    config_raw = _read_small_regular(config_path, MAX_CONFIG_BYTES)
    index_raw = _read_small_regular(index_path, MAX_INDEX_BYTES)
    config = _load_json(config_raw, "config.json")
    index = _load_json(index_raw, "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise InspectError("checkpoint index must contain a nonempty weight_map")
    if any(not isinstance(name, str) or not name for name in weight_map):
        raise InspectError("checkpoint index contains an invalid tensor name")
    normalized_map = {name: _safe_shard_name(shard) for name, shard in weight_map.items()}
    shard_names = sorted(set(normalized_map.values()))
    expected_by_shard: dict[str, set[str]] = defaultdict(set)
    for name, shard in normalized_map.items():
        expected_by_shard[shard].add(name)

    cached_headers: dict[str, dict[str, Any]] = {}
    cache_record = None
    cache_raw = None
    cache_signature = None
    if header_cache is not None:
        header_cache = header_cache.resolve()
        cache_signature = _stat_signature(header_cache)
        cached_headers, cache_record, cache_raw = _load_header_cache(
            header_cache, normalized_map, expected_by_shard, source_repo, source_revision
        )
        source_repo = source_repo or cache_record.get("repo")
        source_revision = source_revision or cache_record.get("revision")

    shard_headers: dict[str, dict[str, Any]] = {}
    shard_records = []
    shard_signatures: dict[str, tuple[int, int, int, int]] = {}
    for shard in shard_names:
        path = source / shard
        remote = cached_headers.get(shard)
        if not path.exists():
            record = {
                "name": shard,
                "present": False,
                "declared_tensors": len(expected_by_shard[shard]),
                "remote_header_present": remote is not None,
            }
            if remote is not None:
                record.update(
                    payload_bytes=remote["payload_bytes"],
                    remote_tensor_metadata_sha256=remote["tensor_metadata_sha256"],
                    metadata=remote["metadata"],
                )
            shard_records.append(record)
            continue
        shard_signatures[shard] = _stat_signature(path)
        header = read_safetensors_header(path)
        shard_headers[shard] = header
        actual = set(header["tensors"])
        missing = sorted(expected_by_shard[shard] - actual)
        extra = sorted(actual - expected_by_shard[shard])
        if missing or extra:
            raise InspectError(
                f"index/header mismatch for {shard}: {len(missing)} missing, {len(extra)} extra"
            )
        if remote is not None:
            for name in actual:
                local_meta = header["tensors"][name]
                remote_meta = remote["tensors"][name]
                for field in ("dtype", "shape", "data_offsets", "stored_bytes"):
                    if local_meta[field] != remote_meta[field]:
                        raise InspectError(f"local/remote header mismatch for {name}: {field}")
        shard_records.append({
            "name": shard,
            "present": True,
            "declared_tensors": len(expected_by_shard[shard]),
            "remote_header_present": remote is not None,
            "file_bytes": header["file_bytes"],
            "header_bytes": header["header_bytes"],
            "header_sha256": header["header_sha256"],
            "payload_bytes": header["payload_bytes"],
            "metadata": header["metadata"],
        })

    missing_shards = [record["name"] for record in shard_records if not record["present"]]
    if require_all_shards and missing_shards:
        raise InspectError(f"checkpoint is missing {len(missing_shards)} indexed shards")

    roles: Counter[str] = Counter()
    surfaces: Counter[str] = Counter()
    dtype_bytes: Counter[str] = Counter()
    role_bytes: Counter[str] = Counter()
    per_layer: dict[int, Counter[str]] = defaultdict(Counter)
    tensors = []
    for name, shard in sorted(normalized_map.items()):
        classification = classify_tensor(name)
        roles[classification["role"]] += 1
        if classification["dwm_surface"]:
            surfaces[classification["dwm_surface"]] += 1
        if classification["layer"] is not None:
            per_layer[classification["layer"]][classification["role"]] += 1
        tensor = {"name": name, "shard": shard, **classification}
        local = shard_headers.get(shard)
        remote = cached_headers.get(shard)
        if local is not None:
            tensor.update(local["tensors"][name])
            tensor["metadata_source"] = "local_header"
        elif remote is not None:
            tensor.update(remote["tensors"][name])
            tensor["metadata_source"] = "hf_range_header"
        else:
            tensor.update(dtype=None, shape=None, data_offsets=None, stored_bytes=None,
                          expected_bytes=None, metadata_source=None)
        if tensor["dtype"] is not None:
            dtype_bytes[tensor["dtype"]] += tensor["stored_bytes"]
            role_bytes[tensor["role"]] += tensor["stored_bytes"]
        tensors.append(tensor)

    metadata_after = {
        "config.json": _stat_signature(config_path),
        "model.safetensors.index.json": _stat_signature(index_path),
    }
    if metadata_before != metadata_after:
        raise InspectError("checkpoint metadata changed during inspection")
    if header_cache is not None and cache_signature != _stat_signature(header_cache):
        raise InspectError("remote header cache changed during inspection")
    for shard, signature in shard_signatures.items():
        if signature != _stat_signature(source / shard):
            raise InspectError(f"checkpoint shard changed during inspection: {shard}")

    topology_core = {
        "config_sha256": _sha256(config_raw),
        "index_sha256": _sha256(index_raw),
        "tensors": [
            {
                "name": tensor["name"],
                "shard": tensor["shard"],
                "role": tensor["role"],
                "layer": tensor["layer"],
                "expert": tensor["expert"],
                "projection": tensor["projection"],
                "storage": tensor["storage"],
                "mtp_stage": tensor["mtp_stage"],
                "dwm_surface": tensor["dwm_surface"],
                "dtype": tensor["dtype"],
                "shape": tensor["shape"],
            }
            for tensor in tensors
        ],
    }
    source_core = {
        "config_sha256": topology_core["config_sha256"],
        "index_sha256": topology_core["index_sha256"],
        "header_cache_fingerprint": None if cache_record is None else cache_record.get("header_cache_fingerprint"),
        "shards": [
            {key: record.get(key) for key in
             ("name", "present", "file_bytes", "header_sha256", "payload_bytes",
              "remote_tensor_metadata_sha256")}
            for record in shard_records
        ],
    }
    source_output = {
        "path": str(source),
        "repo": source_repo,
        "revision": source_revision,
        "config_sha256": topology_core["config_sha256"],
        "index_sha256": topology_core["index_sha256"],
        "source_fingerprint": _canonical_sha256(source_core),
        "fingerprint_scope": (
            "metadata_and_remote_shard_headers" if cache_record is not None
            else "metadata_and_available_shard_headers"
        ),
        "complete_payload_set": not missing_shards,
        "payloads_hashed": False,
        "source_modification_audit": "unchanged_during_inspection",
    }
    if cache_record is not None and cache_raw is not None and header_cache is not None:
        source_output["header_cache"] = {
            "path": str(header_cache),
            "sha256": _sha256(cache_raw),
            "fingerprint": cache_record.get("header_cache_fingerprint"),
            "provider": cache_record.get("provider"),
            "payloads_downloaded": cache_record.get("payloads_downloaded"),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "method": "blackfrost_read_only_safetensors_topology_inspection",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source_output,
        "config_summary": _config_summary(config),
        "index": {
            "tensor_count": len(tensors),
            "shard_count": len(shard_names),
            "present_shard_count": len(shard_names) - len(missing_shards),
            "remote_header_count": len(cached_headers),
            "missing_shards": missing_shards,
            "metadata": index.get("metadata"),
        },
        "topology": {
            "topology_fingerprint": _canonical_sha256(topology_core),
            "role_counts": dict(sorted(roles.items())),
            "dwm_surface_labels": dict(sorted(surfaces.items())),
            "dtype_stored_bytes": dict(sorted(dtype_bytes.items())),
            "role_stored_bytes": dict(sorted(role_bytes.items())),
            "per_layer_role_counts": {
                str(layer): dict(sorted(counts.items())) for layer, counts in sorted(per_layer.items())
            },
        },
        "shards": shard_records,
        "tensors": tensors,
    }


def atomic_json(path: Path, value: Any) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-all-shards", action="store_true")
    parser.add_argument("--source-repo")
    parser.add_argument("--source-revision")
    parser.add_argument("--header-cache", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = inspect_checkpoint(
            args.source,
            require_all_shards=args.require_all_shards,
            source_repo=args.source_repo,
            source_revision=args.source_revision,
            header_cache=args.header_cache,
        )
        if args.output:
            atomic_json(args.output, manifest)
            print(json.dumps({
                "output": str(args.output.resolve()),
                "source_fingerprint": manifest["source"]["source_fingerprint"],
                "topology_fingerprint": manifest["topology"]["topology_fingerprint"],
                "tensor_count": manifest["index"]["tensor_count"],
                "present_shards": manifest["index"]["present_shard_count"],
                "remote_headers": manifest["index"]["remote_header_count"],
                "shard_count": manifest["index"]["shard_count"],
            }, sort_keys=True))
        else:
            print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    except InspectError as exc:
        print(f"ERROR: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
