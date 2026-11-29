#!/usr/bin/env python3
"""Qwen3.8 BF16-derisked → SGLang W4A4 ModelOpt NVFP4.

  routed experts NVFP4 W4A4 (packed uint8 + block scale + scale_2 + input_scale=1.0)
  attention / shared / router / embed / lm_head / MTP stay BF16
  KV metadata FP8

3.8 BF16 experts are FUSED 3D. We quantize per-expert (dim0) and write
unfused Linear keys so modelopt_fp4 can load them:
  model.layers.L.mlp.experts.{i}.down_proj.weight
  model.layers.L.mlp.experts.{i}.gate_up_proj.weight
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from modelopt.torch.quantization.qtensor import NVFP4QTensor
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FUSED_EXPERT = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(down_proj|gate_up_proj)$"
)
DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def quantize_2d(weight: torch.Tensor, device: torch.device):
    w = weight.to(device=device, dtype=torch.bfloat16, non_blocking=True)
    quantized, weight_scale, weight_scale_2 = NVFP4QTensor.quantize(w, 16)
    packed = quantized._quantized_data.cpu().contiguous()
    block_scale = weight_scale.cpu().contiguous()
    global_scale = weight_scale_2.cpu().contiguous()
    if packed.dtype != torch.uint8 or packed.shape[-1] * 2 != weight.shape[-1]:
        raise RuntimeError(f"bad packed shape {packed.shape} for {tuple(weight.shape)}")
    if block_scale.dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"bad scale dtype {block_scale.dtype}")
    if block_scale.shape[-1] * 16 != weight.shape[-1]:
        raise RuntimeError(f"bad scale shape {block_scale.shape}")
    return packed, block_scale, global_scale


def convert_worker(worker_id, gpu_id, shard_paths, output_dir, force):
    device = torch.device("cpu")
    if torch.cuda.is_available() and gpu_id >= 0:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
    output = Path(output_dir)
    converted_weights = 0
    started = time.monotonic()

    for position, shard_string in enumerate(shard_paths, 1):
        source_path = Path(shard_string)
        destination = output / source_path.name
        manifest_path = output / f".{source_path.name}.manifest.json"
        if destination.exists() and manifest_path.exists() and not force:
            log(f"worker={worker_id} skip {source_path.name}")
            continue

        tensors = load_file(source_path, device="cpu")
        converted: dict[str, torch.Tensor] = {}
        shard_q = 0
        for key, value in tensors.items():
            m = FUSED_EXPERT.match(key)
            if not m:
                converted[key] = value.contiguous()
                continue
            layer = int(m.group(1))
            proj = m.group(2)
            if value.dim() != 3:
                raise RuntimeError(f"{key} expected fused 3D, got {tuple(value.shape)}")
            E = value.shape[0]
            for e in range(E):
                packed, block_scale, global_scale = quantize_2d(value[e], device)
                uk = f"model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
                converted[uk] = packed
                converted[f"{uk}_scale"] = block_scale
                converted[f"{uk}_scale_2"] = global_scale
                converted[f"model.layers.{layer}.mlp.experts.{e}.{proj}.input_scale"] = torch.tensor(
                    1.0, dtype=torch.float32
                )
                shard_q += 1
                converted_weights += 1
            del value

        tmp = output / f".{source_path.name}.tmp"
        save_file(converted, tmp, metadata={"format": "pt"})
        os.replace(tmp, destination)
        weight_map = {k: destination.name for k in converted}
        total_size = 0
        for t in converted.values():
            total_size += t.numel() * t.element_size()
        manifest = {
            "weight_map": weight_map,
            "stored_elements": sum(t.numel() for t in converted.values()),
            "total_size": total_size,
            "quantized_weights": shard_q,
        }
        mtmp = output / f".{source_path.name}.manifest.json.tmp"
        mtmp.write_text(json.dumps(manifest, separators=(",", ":")))
        os.replace(mtmp, manifest_path)
        log(
            f"worker={worker_id} shard={position}/{len(shard_paths)} "
            f"{source_path.name} expert_weights={shard_q} elapsed={time.monotonic()-started:.0f}s"
        )
        del tensors, converted
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log(f"worker={worker_id} DONE expert_weights={converted_weights}")


def official_ignore_list(n_layers: int) -> list[str]:
    ignored = ["lm_head", "model.embed_tokens", "mtp*"]
    for layer in range(n_layers):
        ignored.extend(
            [
                f"model.layers.{layer}.self_attn*",
                f"model.layers.{layer}.linear_attn*",
                f"model.layers.{layer}.mlp.shared_expert*",
                f"model.layers.{layer}.mlp.gate*",
                f"model.layers.{layer}.input_layernorm*",
                f"model.layers.{layer}.post_attention_layernorm*",
            ]
        )
    return ignored


def write_metadata(source: Path, output: Path, n_layers: int) -> None:
    import modelopt

    ignored = official_ignore_list(n_layers)
    with (source / "config.json").open() as handle:
        config = json.load(handle)
    config["quantization_config"] = {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "weights": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "targets": ["Linear"],
            }
        },
        "ignore": ignored,
        "quant_algo": "NVFP4",
        "kv_cache_scheme": {
            "dynamic": False,
            "num_bits": 8,
            "type": "float",
        },
        "producer": {"name": "modelopt", "version": getattr(modelopt, "__version__", "unknown")},
        "quant_method": "modelopt",
    }
    with (output / "config.json").open("w") as handle:
        json.dump(config, handle, indent=2)
        handle.write("\n")
    hf_quant_config = {
        "producer": {"name": "modelopt", "version": getattr(modelopt, "__version__", "unknown")},
        "quantization": {
            "quant_algo": "NVFP4",
            "kv_cache_quant_algo": "FP8",
            "group_size": 16,
            "exclude_modules": ignored,
        },
    }
    (output / "hf_quant_config.json").write_text(json.dumps(hf_quant_config, indent=4) + "\n")
    for name in (
        "chat_template.jinja",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
        "LICENSE",
        "README.md",
    ):
        src = source / name
        if src.exists():
            shutil.copy2(src, output / name)


def finalize(source: Path, output: Path, shard_paths: list[Path], n_layers: int, n_experts: int) -> None:
    combined: dict[str, str] = {}
    total_size = 0
    quantized_weights = 0
    for src_shard in shard_paths:
        dest = output / src_shard.name
        man = output / f".{src_shard.name}.manifest.json"
        if not dest.exists():
            raise FileNotFoundError(dest)
        manifest = json.loads(man.read_text()) if man.exists() else {"weight_map": {}, "total_size": dest.stat().st_size}
        combined.update(manifest["weight_map"])
        total_size += int(manifest.get("total_size") or 0)
        quantized_weights += int(manifest.get("quantized_weights") or 0)

    expected = n_layers * n_experts * 2  # down + gate_up
    if quantized_weights and quantized_weights != expected:
        quantized_weights = sum(k.endswith(".input_scale") for k in combined)
    if quantized_weights != expected:
        raise RuntimeError(f"Expected {expected} W4A4 expert weights, found {quantized_weights}")

    index = {
        "metadata": {"total_size": total_size},
        "weight_map": combined,
    }
    tmp = output / ".model.safetensors.index.json.tmp"
    tmp.write_text(json.dumps(index, indent=2) + "\n")
    os.replace(tmp, output / "model.safetensors.index.json")
    write_metadata(source, output, n_layers)
    log(f"FINALIZED shards={len(shard_paths)} tensors={len(combined)} expert_weights={quantized_weights} bytes={total_size/1e9:.2f}GB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=max(1, torch.cuda.device_count() or 1))
    p.add_argument("--force", action="store_true")
    p.add_argument("--finalize-only", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--layers", type=int, default=92)
    p.add_argument("--experts", type=int, default=512)
    args = p.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if source == output:
        p.error("source and output must differ")
    output.mkdir(parents=True, exist_ok=True)
    shards = [Path(x) for x in sorted(glob.glob(str(source / "model-*.safetensors")))]
    shards += [Path(x) for x in sorted(glob.glob(str(source / "mtp-*.safetensors")))]
    if not shards:
        raise RuntimeError(f"no shards in {source}")
    if not args.finalize_only:
        n = args.workers
        assignments = [shards[i::n] for i in range(n)]
        ctx = mp.get_context("spawn")
        procs = []
        for i, asg in enumerate(assignments):
            gpu = -1 if args.cpu or not torch.cuda.is_available() else i % max(1, torch.cuda.device_count())
            pr = ctx.Process(target=convert_worker, args=(i, gpu, [str(s) for s in asg], str(output), args.force))
            pr.start()
            procs.append(pr)
        for pr in procs:
            pr.join()
            if pr.exitcode:
                raise RuntimeError(f"worker exit {pr.exitcode}")
    finalize(source, output, shards, args.layers, args.experts)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"FATAL: {error!r}")
        raise
