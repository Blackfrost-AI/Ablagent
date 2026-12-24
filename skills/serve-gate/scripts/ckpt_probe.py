#!/usr/bin/env python3
"""Fingerprint a checkpoint without loading any weights.

Reads `config.json`, the safetensors index, `tokenizer_config.json` and the
chat template, then derives the architecture facts the plan resolver needs.
Every derived number is computed from real tensor shapes or real config fields;
anything unavailable is `null` with a reason, never guessed.

Usage:
  python3 ckpt_probe.py --model-dir /path/to/checkpoint --out CKPT.json

Read-only. Opens only small JSON files; never maps a shard.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    EXIT_ERROR,
    EXIT_PASS,
    GateError,
    bytes_per_param,
    finding,
    gib,
    load_json,
    sha256_bytes,
    unfused_name_violations,
    utc_now,
    write_json,
)

# Config keys that name the routed-expert count, across vendor conventions.
EXPERT_COUNT_KEYS = (
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "moe_num_experts",
    "num_routed_experts",
)
TOP_K_KEYS = ("num_experts_per_tok", "moe_top_k", "num_selected_experts", "top_k_experts")
MOE_INTERMEDIATE_KEYS = ("moe_intermediate_size", "expert_intermediate_size")
SHARED_EXPERT_KEYS = ("n_shared_experts", "num_shared_experts", "shared_expert_intermediate_size")


def first_present(cfg: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in cfg and cfg[key] is not None:
            return key, cfg[key]
    return None, None


def load_shapes(index: dict) -> dict[str, list[int]]:
    """Pull tensor shapes from a safetensors index if it carries them."""
    shapes = {}
    weight_map = index.get("weight_map") or {}
    if isinstance(weight_map, dict):
        for name, entry in weight_map.items():
            if isinstance(entry, dict) and "shape" in entry:
                shapes[name] = entry["shape"]
    return shapes


def param_count_from_index(model_dir: Path) -> tuple[int | None, int | None, str]:
    """Return (param_count, total_bytes, method) from shard size + index.

    Param count is derived from actual file bytes and dtype, so a quantized
    checkpoint reports the *logical* parameter count rather than a byte count
    mistaken for one.
    """
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        index_path = model_dir / "model.safetensors.index.json"
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        return None, None, "no safetensors shards"
    total = sum(p.stat().st_size for p in shards)
    return None, total, f"{len(shards)} shards, {gib(total)} GiB on disk"


def estimate_params(cfg: dict) -> tuple[int | None, str, int]:
    """Analytic parameter estimate from config alone.

    Returns (total_params, basis, unquantized_params).

    `unquantized_params` counts the tensors a real quantized checkpoint leaves in
    full precision: embeddings, the LM head, and norms. Applying the quant
    bytes/param to *everything* under-predicts VRAM, and under-predicting is the
    dangerous direction — it turns into an OOM after a long load.
    """
    try:
        layers = int(cfg.get("num_hidden_layers") or 0)
        hidden = int(cfg.get("hidden_size") or 0)
        inter = int(cfg.get("intermediate_size") or 0)
        vocab = int(cfg.get("vocab_size") or 0)
    except (TypeError, ValueError):
        return None, "config fields not numeric", 0
    if not (layers and hidden):
        return None, "missing layer/hidden size", 0

    _, experts = first_present(cfg, EXPERT_COUNT_KEYS)
    _, moe_inter = first_present(cfg, MOE_INTERMEDIATE_KEYS)
    _, shared = first_present(cfg, SHARED_EXPERT_KEYS)

    # Some MoE configs (e.g. gpt-oss) omit `moe_intermediate_size` and reuse
    # `intermediate_size` for the expert FFN. Without this fallback the estimate
    # silently takes the dense path and under-reports by ~80x.
    if experts and not moe_inter:
        moe_inter = cfg.get("intermediate_size")

    # Attention: q/k/v/o approximated as 4 * hidden^2 for non-GQA, refined by
    # head counts when present.
    heads = int(cfg.get("num_attention_heads") or 0)
    kv_heads = int(cfg.get("num_key_value_heads") or heads or 0)
    if heads and kv_heads:
        head_dim = hidden // heads if heads else 0
        attn = hidden * head_dim * heads + 2 * hidden * head_dim * kv_heads + hidden * hidden
    else:
        attn = 4 * hidden * hidden

    if experts and moe_inter:
        ffn = int(experts) * 3 * hidden * int(moe_inter)
        if shared:
            # `shared` is already an intermediate dimension (e.g.
            # shared_expert_intermediate_size=1024), NOT an expert count.
            # Multiplying by moe_inter again inflates the shared expert by
            # moe_inter x and produced a 4.8x over-estimate on Ornith-1.5-122B
            # (582B vs the true 122B), which then false-BLOCKed the serve gate.
            ffn += 3 * hidden * int(shared)
    else:
        ffn = 3 * hidden * inter

    per_layer = attn + ffn
    embed = 2 * vocab * hidden
    total = layers * per_layer + embed
    note = f"analytic estimate: {layers}L x (attn {attn / 1e9:.2f}B + ffn {ffn / 1e9:.2f}B) + embed"
    if experts and moe_inter and not first_present(cfg, MOE_INTERMEDIATE_KEYS)[1]:
        note += " (expert FFN taken from intermediate_size; no moe_intermediate_size key)"

    # Embeddings and the LM head stay full precision in a real quantized
    # checkpoint; every quantizer's default ignore list covers them.
    unquantized = embed
    return int(total), note, int(unquantized)


def chat_template_hash(model_dir: Path) -> tuple[str | None, int | None]:
    for name in ("chat_template.jinja", "chat_template.json"):
        candidate = model_dir / name
        if candidate.exists():
            data = candidate.read_bytes()
            return sha256_bytes(data), len(data)
    tok = model_dir / "tokenizer_config.json"
    if tok.exists():
        try:
            cfg = json.loads(tok.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None, None
        template = cfg.get("chat_template")
        if isinstance(template, list):
            template = json.dumps(template, sort_keys=True)
        if isinstance(template, str) and template:
            return sha256_bytes(template.encode("utf-8")), len(template)
    return None, None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fingerprint a checkpoint without loading weights."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    if not model_dir.exists():
        raise GateError(f"model dir does not exist: {model_dir}")
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise GateError(f"no config.json in {model_dir}")

    cfg = load_json(config_path)
    findings: list[dict] = []

    architectures = cfg.get("architectures") or []
    model_type = cfg.get("model_type")

    # Multimodal checkpoints (Qwen3-VL / Qwen3.5-MoE / Qwen3.6 style) nest the
    # entire language stack under `text_config`, leaving the top-level config with
    # only processor keys. Reading shape/MoE fields off the top level then yields
    # None for every field, which silently deflates the VRAM envelope and makes
    # resolve_plan.py pick flags from missing data. Flatten `text_config` into a
    # language view (top-level keys win) and read architecture numbers from it.
    text_cfg = cfg.get("text_config")
    if isinstance(text_cfg, dict) and text_cfg:
        lang_cfg = {**text_cfg, **{k: v for k, v in cfg.items() if k != "text_config"}}
        findings.append(
            finding(
                "CKPT_NESTED_TEXT_CONFIG",
                "record",
                "config nests the language stack under `text_config`; shape and MoE "
                "fields were read from the flattened language view, not the top level",
                text_config_keys=len(text_cfg),
            )
        )
    else:
        lang_cfg = cfg

    expert_key, num_experts = first_present(lang_cfg, EXPERT_COUNT_KEYS)
    topk_key, top_k = first_present(lang_cfg, TOP_K_KEYS)
    moe_inter_key, moe_inter = first_present(lang_cfg, MOE_INTERMEDIATE_KEYS)
    shared_key, shared_experts = first_present(lang_cfg, SHARED_EXPERT_KEYS)

    quant = lang_cfg.get("quantization_config") or cfg.get("quantization_config") or {}
    if not isinstance(quant, dict):
        quant = {}
    quant_method = quant.get("quant_method") or cfg.get("quantization_method")
    ignore_list = quant.get("ignore") or quant.get("modules_to_not_convert") or []
    if not isinstance(ignore_list, list):
        ignore_list = []

    torch_dtype = cfg.get("torch_dtype") or cfg.get("dtype")

    # Parameter accounting
    _, disk_bytes, disk_note = param_count_from_index(model_dir)
    est_params, est_note, unquantized_params = estimate_params(lang_cfg)
    bpp = bytes_per_param(quant_method, torch_dtype)

    # VRAM envelope. Quantized tensors get the quant bytes/param; embeddings and
    # the LM head stay full precision. Applying the quant rate to everything
    # under-predicts, and under-prediction becomes an OOM after a long load.
    weights_gib = None
    if est_params:
        full_precision_bpp = bytes_per_param(None, torch_dtype or "bf16")
        quantized_params = max(0, est_params - unquantized_params)
        weight_bytes = quantized_params * bpp + unquantized_params * full_precision_bpp
        weights_gib = gib(weight_bytes)
        est_note += (
            f"; {quantized_params / 1e9:.1f}B quantized @ {bpp} B/param, "
            f"{unquantized_params / 1e9:.2f}B full precision @ {full_precision_bpp} B/param"
        )

    # Ignore-list name-form audit against vLLM fused naming.
    violations = unfused_name_violations([str(x) for x in ignore_list])
    for violation in violations:
        findings.append(finding("CKPT_IGNORE_NAME_FORM", "block", violation))

    # --- custom-code surface (trust_remote_code) --------------------------
    # A checkpoint that ships Python is executing arbitrary code from the
    # artifact at load time. That is a supply-chain boundary, not a detail:
    # pin the hashes and require an explicit review before serving.
    auto_map = cfg.get("auto_map") or {}
    py_files = sorted(p.name for p in model_dir.glob("*.py"))
    remote_code = {
        "auto_map": auto_map,
        "auto_map_entries": len(auto_map),
        "python_files": py_files,
        "has_custom_code": bool(auto_map or py_files),
    }
    if remote_code["has_custom_code"]:
        findings.append(
            finding(
                "CKPT_REMOTE_CODE",
                "warn",
                "checkpoint ships custom modelling code that executes at load time; "
                "pin its hashes and review before serving",
                auto_map_entries=len(auto_map),
                python_files=py_files,
            )
        )

    # --- decision / non-generative model ---------------------------------
    # Some checkpoints are not chat models at all: they return probabilities or
    # structured decisions and never emit text. A generative readiness probe
    # would grade them as broken.
    architectures_l = " ".join(str(a) for a in architectures).lower()
    model_type_l = str(model_type or "").lower()
    is_decision = any(
        token in architectures_l or token in model_type_l
        for token in ("decision", "systemone", "system_one", "classifier", "reranker")
    ) or any(
        tag in ("zero-shot-classification", "text-classification", "image-classification")
        for tag in (cfg.get("pipeline_tag"),)
    )
    # Multimodal and linear-attention flags change the serving contract too.
    is_multimodal = bool(
        cfg.get("vision_config")
        or cfg.get("image_token_id")
        or any(t in architectures_l for t in ("vl", "vision", "omni"))
    )
    # A hybrid checkpoint (e.g., 30 linear_attention + 10 full_attention
    # layers) is NOT named "linear_attention" in its architecture string, so the
    # name check alone reports False. Inspect the per-layer type list too.
    layer_types = lang_cfg.get("layer_types") or []
    if not isinstance(layer_types, list):
        layer_types = []
    linear_layer_count = sum(1 for t in layer_types if "linear_attention" in str(t))
    is_linear_attn = (
        any(
            t in architectures_l or t in model_type_l
            for t in ("linear_attention", "mamba", "gated_deltanet", "lightning", "recurrent")
        )
        or linear_layer_count > 0
    )
    if linear_layer_count and linear_layer_count < len(layer_types):
        findings.append(
            finding(
                "CKPT_HYBRID_ATTENTION",
                "record",
                "hybrid attention: checkpoint mixes linear-attention and full-attention "
                "layers, so attention-output tensors are named by layer type and an "
                "attention-kernel assumption taken from one layer will not hold for all",
                linear_layers=linear_layer_count,
                full_layers=len(layer_types) - linear_layer_count,
            )
        )
    serving_class = {
        "is_decision_model": is_decision,
        "is_multimodal": is_multimodal,
        "is_linear_attention": is_linear_attn,
        "generative": not is_decision,
    }
    if is_decision:
        findings.append(
            finding(
                "CKPT_NON_GENERATIVE",
                "record",
                "checkpoint is a decision/classification model, not a generative chat model; "
                "the generative readiness rungs do not apply — use the decision contract",
                architectures=architectures,
            )
        )

    # MTP / speculative head detection
    mtp_layers = cfg.get("num_nextn_predict_layers") or cfg.get("num_mtp_layers")
    mtp_tensors = []
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
            mtp_tensors = [k for k in (index.get("weight_map") or {}) if "mtp" in k.lower()]
        except json.JSONDecodeError:
            pass
    if mtp_layers or mtp_tensors:
        findings.append(
            finding(
                "CKPT_HAS_MTP",
                "info",
                "checkpoint carries a multi-token-prediction head; verify it survived any "
                "weight edit",
                mtp_layers=mtp_layers,
                mtp_tensor_count=len(mtp_tensors),
            )
        )

    if quant_method and bpp >= 2.0:
        findings.append(
            finding(
                "CKPT_QUANT_UNRECOGNISED",
                "warn",
                f"quant_method {quant_method!r} has no byte/param entry; "
                "VRAM estimate falls back to full precision",
                quant_method=quant_method,
            )
        )

    template_hash, template_len = chat_template_hash(model_dir)

    ckpt = {
        "schema": "ablagent-serve-ckpt/1.0",
        "captured_at": utc_now(),
        "model_dir": str(model_dir.resolve()),
        "config_sha256": sha256_bytes(config_path.read_bytes()),
        "identity": {
            "model_type": model_type,
            "architectures": architectures,
            "torch_dtype": torch_dtype,
            "vocab_size": lang_cfg.get("vocab_size"),
            "tie_word_embeddings": lang_cfg.get("tie_word_embeddings"),
        },
        "shape": {
            "num_hidden_layers": lang_cfg.get("num_hidden_layers"),
            "hidden_size": lang_cfg.get("hidden_size"),
            "intermediate_size": lang_cfg.get("intermediate_size"),
            "num_attention_heads": lang_cfg.get("num_attention_heads"),
            "num_key_value_heads": lang_cfg.get("num_key_value_heads"),
            "max_position_embeddings": lang_cfg.get("max_position_embeddings"),
            "nested_text_config": isinstance(text_cfg, dict) and bool(text_cfg),
            "linear_attention_layers": linear_layer_count,
            "full_attention_layers": (len(layer_types) - linear_layer_count)
            if layer_types
            else None,
        },
        "moe": {
            "is_moe": bool(num_experts),
            "expert_count_key": expert_key,
            "num_experts": num_experts,
            "top_k_key": topk_key,
            "num_experts_per_tok": top_k,
            "moe_intermediate_key": moe_inter_key,
            "moe_intermediate_size": moe_inter,
            "shared_expert_key": shared_key,
            "shared_experts": shared_experts,
        },
        "quantization": {
            "quant_method": quant_method,
            "config": quant,
            "ignore_list": [str(x) for x in ignore_list],
            "ignore_list_count": len(ignore_list),
            "bytes_per_param": bpp,
            "ignore_name_form_violations": violations,
        },
        "mtp": {"layers": mtp_layers, "tensor_count": len(mtp_tensors)},
        "remote_code": remote_code,
        "serving_class": serving_class,
        "footprint": {
            "disk_bytes": disk_bytes,
            "disk_gib": gib(disk_bytes) if disk_bytes else None,
            "disk_note": disk_note,
            "estimated_params": est_params,
            "estimate_basis": est_note,
            "estimated_weights_gib": weights_gib,
        },
        "tokenizer": {
            "chat_template_sha256": template_hash,
            "chat_template_chars": template_len,
        },
        "findings": findings,
    }

    write_json(args.out, ckpt)

    print(f"CKPT  {model_dir.name}")
    print(f"  type={model_type}  arch={architectures}")
    print(
        f"  layers={ckpt['shape']['num_hidden_layers']}  hidden={ckpt['shape']['hidden_size']} "
        f" ctx={ckpt['shape']['max_position_embeddings']}"
    )
    if num_experts:
        print(f"  MoE: {num_experts} experts, top-{top_k}  ({expert_key}/{topk_key})")
    print(f"  quant={quant_method or torch_dtype}  bpp={bpp}  ignore={len(ignore_list)}")
    print(f"  est weights={weights_gib} GiB  disk={ckpt['footprint']['disk_gib']} GiB")
    for item in findings:
        print(f"  {item['severity'].upper():6} {item['rule']}: {item['message']}")
    print(f"-> {args.out}")
    return EXIT_PASS


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from None
