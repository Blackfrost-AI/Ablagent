#!/usr/bin/env python3
"""Build a typed tensor inventory from safetensors headers without loading weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_header(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        raw_size = handle.read(8)
        if len(raw_size) != 8:
            raise RuntimeError(f"truncated safetensors length: {path}")
        size = struct.unpack("<Q", raw_size)[0]
        if size <= 0 or size > 256 * 1024 * 1024:
            raise RuntimeError(f"unsafe safetensors header length {size}: {path}")
        raw_header = handle.read(size)
        if len(raw_header) != size:
            raise RuntimeError(f"truncated safetensors header: {path}")
    value = json.loads(raw_header)
    if not isinstance(value, dict):
        raise RuntimeError(f"invalid safetensors header: {path}")
    return value


def atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    config = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    inventory: list[dict[str, object]] = []
    observed: dict[str, str] = {}
    dtype_tensors: Counter[str] = Counter()
    dtype_parameters: Counter[str] = Counter()
    shard_tensors: Counter[str] = Counter()
    layer_tensors: Counter[str] = Counter()
    layer_parameters: Counter[str] = Counter()
    layer_pattern = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
    category_tensors: Counter[str] = Counter()
    category_parameters: Counter[str] = Counter()
    attention_outputs: list[str] = []

    for shard in shards:
        path = root / shard
        header = read_header(path)
        for name, metadata in header.items():
            if name == "__metadata__":
                continue
            if name in observed:
                raise RuntimeError(f"duplicate tensor in headers: {name}")
            if not isinstance(metadata, dict):
                raise RuntimeError(f"invalid tensor metadata: {name}")
            shape = metadata.get("shape")
            dtype = metadata.get("dtype")
            offsets = metadata.get("data_offsets")
            if not isinstance(shape, list) or not isinstance(dtype, str) or not isinstance(offsets, list):
                raise RuntimeError(f"incomplete tensor metadata: {name}")
            parameters = 1
            for dimension in shape:
                parameters *= int(dimension)
            observed[name] = shard
            dtype_tensors[dtype] += 1
            dtype_parameters[dtype] += parameters
            shard_tensors[shard] += 1
            layer_match = layer_pattern.search(name)
            if layer_match:
                layer = layer_match.group(1)
                layer_tensors[layer] += 1
                layer_parameters[layer] += parameters
            if name.startswith("mtp."):
                category = "mtp"
            elif name.startswith("model.visual."):
                category = "vision"
            elif ".ple." in name:
                category = "ple"
            elif name.startswith("model.language_model."):
                category = "language"
            else:
                category = "other"
            category_tensors[category] += 1
            category_parameters[category] += parameters
            if (
                layer_match
                and (name.endswith(".linear_attn.out_proj.weight")
                     or name.endswith(".self_attn.o_proj.weight"))
            ):
                attention_outputs.append(name)
            inventory.append(
                {
                    "name": name,
                    "shard": shard,
                    "dtype": dtype,
                    "shape": shape,
                    "parameters": parameters,
                    "data_offsets": offsets,
                }
            )

    missing_from_headers = sorted(set(weight_map) - set(observed))
    extra_in_headers = sorted(set(observed) - set(weight_map))
    wrong_shard = sorted(
        name for name in set(weight_map) & set(observed) if weight_map[name] != observed[name]
    )
    if missing_from_headers or extra_in_headers or wrong_shard:
        raise RuntimeError(
            "index/header mismatch: "
            f"missing={len(missing_from_headers)} extra={len(extra_in_headers)} "
            f"wrong_shard={len(wrong_shard)}"
        )
    if len(attention_outputs) != 48:
        raise RuntimeError(
            f"expected one language attention-output target per layer, found {len(attention_outputs)}"
        )

    inventory.sort(key=lambda item: str(item["name"]))
    text = config["text_config"]
    output = {
        "schema": "ablagent.safetensors-inventory.v1",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "root": str(root),
        "complete": True,
        "config_sha256": sha256(root / "config.json"),
        "index_sha256": sha256(root / "model.safetensors.index.json"),
        "chat_template_sha256": sha256(root / "chat_template.jinja"),
        "generation_config_sha256": sha256(root / "generation_config.json"),
        "architecture": config.get("architectures"),
        "model_type": config.get("model_type"),
        "declared_dtype": text.get("dtype"),
        "layers": text.get("num_hidden_layers"),
        "layer_types": text.get("layer_types"),
        "hidden_size": text.get("hidden_size"),
        "hyperconnection_streams": text.get("hc_count"),
        "hyperconnection_low_rank": text.get("hc_lowrank"),
        "attention_heads": text.get("num_attention_heads"),
        "key_value_heads": text.get("num_key_value_heads"),
        "experts": text.get("num_experts"),
        "experts_per_token": text.get("num_experts_per_tok"),
        "vocab_size": text.get("vocab_size"),
        "context_length": text.get("max_position_embeddings"),
        "tied_embeddings": config.get("tie_word_embeddings"),
        "vision_layers": config.get("vision_config", {}).get("depth"),
        "mtp_layers": text.get("mtp_num_hidden_layers"),
        "ple_layer_ids": text.get("ple_layer_ids"),
        "shard_count": len(shards),
        "tensor_count": len(inventory),
        "parameter_count_from_shapes": sum(int(item["parameters"]) for item in inventory),
        "index_total_parameters": index.get("metadata", {}).get("total_parameters"),
        "index_total_size": index.get("metadata", {}).get("total_size"),
        "dtype_tensor_counts": dict(sorted(dtype_tensors.items())),
        "dtype_parameter_counts": dict(sorted(dtype_parameters.items())),
        "shard_tensor_counts": dict(sorted(shard_tensors.items())),
        "layer_tensor_counts": dict(sorted(layer_tensors.items(), key=lambda item: int(item[0]))),
        "layer_parameter_counts": dict(sorted(layer_parameters.items(), key=lambda item: int(item[0]))),
        "category_tensor_counts": dict(sorted(category_tensors.items())),
        "category_parameter_counts": dict(sorted(category_parameters.items())),
        "attention_output_targets": sorted(attention_outputs),
        "attention_output_target_count": len(attention_outputs),
        "index_header_checks": {
            "missing_from_headers": missing_from_headers,
            "extra_in_headers": extra_in_headers,
            "wrong_shard": wrong_shard,
        },
        "tensors": inventory,
    }
    atomic_json(args.output, output)
    print(
        json.dumps(
            {
                "complete": True,
                "shards": len(shards),
                "tensors": len(inventory),
                "parameters": output["parameter_count_from_shapes"],
                "dtypes": output["dtype_tensor_counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
