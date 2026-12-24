"""Read-only S0 model reconnaissance for ANY checkpoint size (no weight downloads).

Inspects local directories offline (reading only config JSON and 8-byte
safetensors headers — never loading weight tensors) or remote Hugging Face
repositories via lightweight metadata/index JSON fetches (never downloading
`.safetensors` weight shards).

Outputs a structured JSON dossier classifying residual-write surfaces vs.
input-side projections, protected non-targets (MTP, vision, routers, norms),
precision/codec hints, v0 CPU-envelope fit vs. Mode-2 GPU research guidance,
and closest reference recipes (never copying hyperparameters).
"""

from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .adapters.hf_intake import _MAX_SURFACE_BYTES, parse_model_ref
from .errors import ValidationError

INSPECT_SCHEMA = "ablagent.inspect.v1"
_MAX_HEADER_BYTES = 64 * 1024 * 1024
_CONV1D_MODEL_TYPES = frozenset({"gpt2", "gpt_neo", "gptj"})
_QUANT_DTYPES = frozenset({"F8_E4M3", "F8_E5M2", "U8", "I8", "I4", "U4", "I32"})

_RESIDUAL_WRITE_TOKENS = frozenset(
    {
        "o_proj",
        "out_proj",
        "wo",
        "wo_ud",
        "down_proj",
        "shared_down_proj",
        "routed_expert_down_proj",
        "w2",
        "c_proj",
    }
)
_INPUT_SIDE_TOKENS = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "qkv",
        "wqkv",
        "qkg_proj",
        "up_proj",
        "shared_up_proj",
        "routed_expert_up_proj",
        "gate_proj",
        "gate_up_proj",
        "w1",
        "w3",
        "c_fc",
        "c_attn",
    }
)
_MHC_MARKERS = (
    "hc_combine",
    "mlp_hyper_connection",
    "attn_hyper_connection",
    "hyper_connection",
    "hc_head",
    "hc_scale",
)
_THINKING_MARKERS = ("<think>", "</think>", "<ctrl1>", "enable_thinking", "reasoning")


def classify_writer_role(tensor_name: str) -> str:
    """Classify a checkpoint tensor name by its role in the computation graph.

    This is an S0/S2 reconnaissance heuristic — always confirm against the
    serving engine's actual forward pass before baking on an uncharted model.
    """
    lowered = tensor_name.lower()
    parts = lowered.split(".")
    stem = parts[-2] if len(parts) >= 2 and parts[-1] in {"weight", "bias", "scale"} else parts[-1]
    if stem.endswith("_scale"):
        stem = stem[: -len("_scale")]

    if any(
        tok in lowered
        for tok in (
            "embed_tokens",
            "tok_embeddings",
            "word_embeddings",
            ".wte.",
            ".wpe.",
            "lm_head",
        )
    ) or lowered in {"output.weight", "wte.weight", "wpe.weight"}:
        return "embed_or_head"

    if (
        lowered.startswith("mtp.")
        or ".mtp." in lowered
        or "dfly_layers" in lowered
        or ".dfly_" in lowered
        or ".engram." in lowered
        or "engram_" in lowered
        or "visual." in lowered
        or "vision_tower" in lowered
        or "vision_model" in lowered
        or "audio_" in lowered
        or ".ple." in lowered
    ):
        return "protected_non_target"

    if (
        "norm" in lowered
        or "layernorm" in lowered
        or "rmsnorm" in lowered
        or "residual.scale" in lowered
        or "router" in lowered
        or "gate_kernel" in lowered
        or any(marker in lowered for marker in _MHC_MARKERS)
        or stem == "gate"
    ):
        return "protected_non_target"

    if stem in _RESIDUAL_WRITE_TOKENS:
        return "residual_write"
    if stem in _INPUT_SIDE_TOKENS:
        return "input_side"
    return "other"


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            raise ValidationError(f"truncated safetensors header: {path.name}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or header_len > _MAX_HEADER_BYTES:
            raise ValidationError(f"invalid safetensors header length ({header_len}): {path.name}")
        header = json.loads(handle.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValidationError(f"safetensors header must be a JSON object: {path.name}")
    return {k: v for k, v in header.items() if k != "__metadata__"}


def _fetch_json_optional(url: str, *, timeout: float = 15.0) -> dict[str, Any] | None:
    req = Request(url, headers={"User-Agent": "ablagent-inspect/1", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read(16 * 1024 * 1024).decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None


def _fetch_text_optional(url: str, *, timeout: float = 15.0) -> str | None:
    req = Request(url, headers={"User-Agent": "ablagent-inspect/1"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            return resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
    except (HTTPError, URLError, TimeoutError):
        return None


def _fetch_remote_safetensors_header(url: str, *, timeout: float = 15.0) -> dict[str, Any] | None:
    """Fetch only the JSON metadata header of a remote safetensors file via HTTP Range."""
    try:
        len_req = Request(
            url,
            headers={"User-Agent": "ablagent-inspect/1", "Range": "bytes=0-7"},
        )
        with urlopen(len_req, timeout=timeout) as resp:
            prefix = resp.read(8)
        if len(prefix) != 8:
            return None
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > _MAX_HEADER_BYTES:
            return None
        end = 8 + header_len - 1
        hdr_req = Request(
            url,
            headers={"User-Agent": "ablagent-inspect/1", "Range": f"bytes=8-{end}"},
        )
        with urlopen(hdr_req, timeout=timeout) as resp:
            raw_hdr = resp.read(header_len)
        if len(raw_hdr) != header_len:
            return None
        header = json.loads(raw_hdr.decode("utf-8"))
        if not isinstance(header, dict):
            return None
        return {k: v for k, v in header.items() if k != "__metadata__"}
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError):
        return None


def _detect_thinking(tok_cfg: dict[str, Any] | None, chat_template: str | None) -> bool:
    haystack = ""
    if tok_cfg:
        haystack += json.dumps(tok_cfg)
    if chat_template:
        haystack += "\n" + chat_template
    lowered = haystack.lower()
    return any(marker in lowered for marker in _THINKING_MARKERS)


def _extract_architecture(
    config: dict[str, Any] | None,
    tok_cfg: dict[str, Any] | None,
    chat_template: str | None,
) -> dict[str, Any]:
    cfg = config or {}
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}

    def pick(*keys: str) -> Any:
        for key in keys:
            if key in cfg and cfg[key] is not None:
                return cfg[key]
            if key in text_cfg and text_cfg[key] is not None:
                return text_cfg[key]
        return None

    num_experts = pick("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
    moe_inter = pick("moe_intermediate_size")
    num_experts_per_tok = pick("num_experts_per_tok")
    is_moe = bool(
        (isinstance(num_experts, int) and num_experts > 1)
        or (isinstance(moe_inter, int) and moe_inter > 0)
        or (isinstance(num_experts_per_tok, int) and num_experts_per_tok > 0)
    )
    loop_cycles = pick("loop_cycles")
    loop_start_layer = pick("loop_start_layer")
    loop_end_layer = pick("loop_end_layer")
    is_loop_lm = bool(
        (isinstance(loop_cycles, int) and loop_cycles > 1)
        or loop_start_layer is not None
        or loop_end_layer is not None
    )
    quant_cfg = pick("quantization_config")
    return {
        "model_type": pick("model_type"),
        "architectures": pick("architectures") or [],
        "num_hidden_layers": pick("num_hidden_layers", "n_layer", "num_layers"),
        "hidden_size": pick("hidden_size", "n_embd", "d_model"),
        "intermediate_size": pick("intermediate_size", "n_inner"),
        "moe_intermediate_size": moe_inter,
        "is_moe": is_moe,
        "num_experts": num_experts,
        "is_loop_lm": is_loop_lm,
        "loop_cycles": loop_cycles,
        "loop_start_layer": loop_start_layer,
        "loop_end_layer": loop_end_layer,
        "quantization_config": quant_cfg if isinstance(quant_cfg, dict) else None,
        "tie_word_embeddings": bool(pick("tie_word_embeddings")),
        "max_position_embeddings": pick("max_position_embeddings", "n_positions"),
        "vocab_size": pick("vocab_size"),
        "has_chat_template": bool(
            chat_template or (isinstance(tok_cfg, dict) and tok_cfg.get("chat_template"))
        ),
        "thinking_tokens_detected": _detect_thinking(tok_cfg, chat_template),
    }


def _summarize_surfaces(
    tensor_names: list[str],
    dtype_counts: dict[str, int],
) -> dict[str, Any]:
    by_role: dict[str, list[str]] = {
        "residual_write": [],
        "input_side": [],
        "embed_or_head": [],
        "protected_non_target": [],
        "other": [],
    }
    protected_buckets: Counter[str] = Counter()
    has_mhc = False
    has_latent_moe = False
    has_engram = False
    has_dfly = False
    for name in sorted(tensor_names):
        role = classify_writer_role(name)
        by_role[role].append(name)
        lowered = name.lower()
        if any(marker in lowered for marker in _MHC_MARKERS):
            protected_buckets["mhc"] += 1
            has_mhc = True
        elif lowered.startswith("mtp.") or ".mtp." in lowered:
            protected_buckets["mtp"] += 1
        elif "dfly_layers" in lowered or ".dfly_" in lowered:
            protected_buckets["dfly_spec"] += 1
            has_dfly = True
        elif ".engram." in lowered or "engram_" in lowered:
            protected_buckets["engram"] += 1
            has_engram = True
        elif "visual." in lowered or "vision_" in lowered:
            protected_buckets["vision"] += 1
        elif "router" in lowered or "gate_kernel" in lowered or lowered.endswith(".gate.weight"):
            protected_buckets["router_or_gate"] += 1
        elif "norm" in lowered or "residual.scale" in lowered:
            protected_buckets["norm_or_residual_scale"] += 1
        if "routed_expert_up_proj" in lowered or "routed_expert_down_proj" in lowered:
            has_latent_moe = True

    return {
        "tensor_count": len(tensor_names),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "residual_write_count": len(by_role["residual_write"]),
        "residual_write_sample": by_role["residual_write"][:12],
        "input_side_count": len(by_role["input_side"]),
        "input_side_sample": by_role["input_side"][:8],
        "embed_or_head_count": len(by_role["embed_or_head"]),
        "protected_non_target_count": len(by_role["protected_non_target"]),
        "protected_breakdown": dict(sorted(protected_buckets.items())),
        "has_mhc": has_mhc,
        "has_latent_moe": has_latent_moe,
        "has_engram": has_engram,
        "has_dfly": has_dfly,
        "other_count": len(by_role["other"]),
    }


def _find_reference_recipes(
    *,
    repo_id: str,
    arch: dict[str, Any],
    storage: dict[str, Any],
    recipes_dir: Path | None,
) -> list[dict[str, Any]]:
    if recipes_dir is None or not (recipes_dir / "catalog.json").is_file():
        return []
    try:
        catalog = json.loads((recipes_dir / "catalog.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []

    repo_label = Path(repo_id).name if repo_id.startswith("/") else repo_id
    tokens = set()
    for raw in (
        repo_label,
        str(arch.get("model_type") or ""),
        " ".join(str(a) for a in (arch.get("architectures") or [])),
    ):
        for piece in raw.lower().replace("/", " ").replace("_", " ").replace("-", " ").split():
            if len(piece) >= 3:
                tokens.add(piece)
    if arch.get("is_moe"):
        tokens.add("moe")
    dtype_keys = set(storage.get("dtype_counts", {}).keys())
    quant_blob = json.dumps(arch.get("quantization_config") or {}).lower()
    is_mxfp8 = (
        "mxfp8" in quant_blob
        or "ue8m0" in quant_blob
        or ("F8_E4M3" in dtype_keys and "U8" in dtype_keys)
    )
    if is_mxfp8:
        tokens.add("mxfp8")
    elif "F8_E4M3" in dtype_keys or "F8_E5M2" in dtype_keys:
        tokens.add("fp8")

    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in catalog.get("recipes", []):
        blob = " ".join(
            [
                str(entry.get("id", "")),
                str(entry.get("name", "")),
                str(entry.get("method_summary", "")),
            ]
        ).lower()
        score = sum(1 for tok in tokens if tok in blob)
        if score > 0:
            recipe_id = str(entry.get("id", ""))
            scored.append(
                (
                    score,
                    {
                        "recipe_id": recipe_id,
                        "path": entry.get("path") or f"recipes/{recipe_id}",
                        "start": entry.get("start") or f"recipes/{recipe_id}/README.md",
                        "match_score": score,
                        "reference_only_never_copy_hyperparams": True,
                    },
                )
            )
    scored.sort(key=lambda item: (-item[0], item[1]["recipe_id"]))
    return [item[1] for item in scored[:3]]


def _recommend_path(
    *,
    arch: dict[str, Any],
    storage: dict[str, Any],
    references: list[dict[str, Any]],
) -> dict[str, Any]:
    reasons: list[str] = []
    fmt = storage.get("format", "unknown")
    total_bytes = int(storage.get("total_shard_bytes") or 0)
    dtypes = set(storage.get("dtype_counts", {}).keys())
    model_type = str(arch.get("model_type") or "").lower()

    if fmt != "safetensors":
        reasons.append(f"format is {fmt!r} (v0 CPU CLI supports dense safetensors only)")
    if model_type in _CONV1D_MODEL_TYPES:
        reasons.append(f"model_type {model_type!r} uses Conv1D (in, out) layout")
    if arch.get("is_moe"):
        reasons.append(f"MoE architecture detected (experts={arch.get('num_experts')})")
    if arch.get("is_loop_lm"):
        reasons.append(f"LoopLM architecture detected (loop_cycles={arch.get('loop_cycles')})")
    if arch.get("quantization_config") or (dtypes & _QUANT_DTYPES):
        reasons.append("quantized weights/scales detected (FP8/MXFP8/NVFP4/INT)")
    if total_bytes > _MAX_SURFACE_BYTES:
        gib = total_bytes / (1024**3)
        reasons.append(f"total shard payload ({gib:.2f} GiB) exceeds 900 MiB v0 CPU CLI envelope")

    fits_v0 = len(reasons) == 0 and fmt == "safetensors"
    if fits_v0:
        recommended_mode = "v0_cpu_real_cli"
        capture_pattern = "v0_real_cli_stop_after_s2"
        next_steps = [
            "Run phase-gated S2 probe first: `ablagent run --pack derisk --executor real "
            "--model <model> --stop-after S2_DIRECTIONS`",
            "Inspect per-layer residual_write rankings (split_half_cos, eff_dim, top1_share_pct) "
            "before selecting --writer and --alpha for S3.",
            "Consult docs/diagnostic-cookbook.md before iterating.",
        ]
    else:
        recommended_mode = "mode_2_uncharted_gpu_research"
        if arch.get("is_moe") or bool(dtypes & _QUANT_DTYPES) or total_bytes > 40 * (1024**3):
            capture_pattern = "vllm_plugins_enforce_eager"
        else:
            capture_pattern = "hf_hooks_in_pinned_engine_image"
        next_steps = [
            "Do NOT stop because this model is outside the 900 MiB CPU CLI envelope — "
            "switch to Mode 2 (docs/uncharted-dwm-playbook.md).",
            "Read the checkpoint's Deployment/Quickstart card and the serving engine's "
            "actual model.py/ops.py to verify residual writers, transpose quirks, and norms.",
            "Pin the serving container digest, check GPU sm_XX kernel coverage, serve stock S1 "
            "first, then run S2 hard32 capture (thinking ON) and audit split-half/eff_dim/u_lang.",
            "Present S0 recon + S2 plan for operator greenlight before spending GPU hours.",
        ]
        if references:
            ref_ids = ", ".join(r["recipe_id"] for r in references)
            next_steps.append(
                f"Study sibling recipe(s) [{ref_ids}] for capture/diagnostic patterns only "
                "(never copy their hyperparameters)."
            )

    return {
        "fits_v0_cpu_cli": fits_v0,
        "recommended_mode": recommended_mode,
        "recommended_capture_pattern": capture_pattern,
        "v0_envelope_exclusions": reasons,
        "next_steps": next_steps,
    }


def _inspect_local(local_dir: Path) -> dict[str, Any]:
    config = None
    cfg_path = local_dir / "config.json"
    if cfg_path.is_file():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))

    tok_cfg = None
    tok_path = local_dir / "tokenizer_config.json"
    if tok_path.is_file():
        tok_cfg = json.loads(tok_path.read_text(encoding="utf-8"))

    chat_template = None
    tmpl_path = local_dir / "chat_template.jinja"
    if tmpl_path.is_file():
        chat_template = tmpl_path.read_text(encoding="utf-8", errors="replace")

    shards = sorted(local_dir.glob("*.safetensors"))
    ggufs = sorted(local_dir.glob("*.gguf"))
    index_path = local_dir / "model.safetensors.index.json"

    tensor_names: list[str] = []
    dtype_counts: Counter[str] = Counter()
    total_shard_bytes = 0
    shard_count = 0
    fmt = "unknown"

    if shards:
        fmt = "safetensors"
        shard_count = len(shards)
        total_shard_bytes = sum(p.stat().st_size for p in shards)
        for shard in shards:
            hdr = _read_safetensors_header(shard)
            for name, meta in hdr.items():
                tensor_names.append(name)
                dtype_counts[str(meta.get("dtype", "unknown"))] += 1
    elif index_path.is_file():
        fmt = "safetensors"
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map") or {}
        tensor_names = sorted(wmap.keys())
        shard_count = len(set(wmap.values()))
        total_shard_bytes = int((idx.get("metadata") or {}).get("total_size") or 0)
    elif ggufs:
        fmt = "gguf"
        shard_count = len(ggufs)
        total_shard_bytes = sum(p.stat().st_size for p in ggufs)

    return {
        "source_kind": "local_dir",
        "repo_id": str(local_dir.resolve()),
        "revision": "local-unpinned",
        "config": config,
        "tok_cfg": tok_cfg,
        "chat_template": chat_template,
        "storage": {
            "format": fmt,
            "shard_count": shard_count,
            "total_shard_bytes": total_shard_bytes,
            "dtype_counts": dict(sorted(dtype_counts.items())),
        },
        "tensor_names": tensor_names,
    }


def _inspect_huggingface(repo_id: str, revision: str | None) -> dict[str, Any]:
    encoded = quote(repo_id, safe="/")
    rev_path = f"/revision/{quote(revision, safe='')}" if revision else ""
    info = _fetch_json_optional(f"https://huggingface.co/api/models/{encoded}{rev_path}?blobs=true")
    if info is None:
        raise ValidationError(
            f"failed to fetch Hugging Face metadata for {repo_id!r} "
            "(check repo id, network connectivity, or pass a local directory)"
        )
    pinned = str(info.get("sha") or revision or "main")
    siblings = info.get("siblings") or []
    st_files = [s for s in siblings if str(s.get("rfilename", "")).endswith(".safetensors")]
    gguf_files = [s for s in siblings if str(s.get("rfilename", "")).endswith(".gguf")]
    names_set = {str(s.get("rfilename", "")) for s in siblings}

    base_resolve = f"https://huggingface.co/{encoded}/resolve/{quote(pinned, safe='')}"
    config = _fetch_json_optional(f"{base_resolve}/config.json")
    tok_cfg = _fetch_json_optional(f"{base_resolve}/tokenizer_config.json")
    chat_template = (
        _fetch_text_optional(f"{base_resolve}/chat_template.jinja")
        if "chat_template.jinja" in names_set
        else None
    )

    tensor_names: list[str] = []
    dtype_counts: Counter[str] = Counter()
    if "model.safetensors.index.json" in names_set:
        idx = _fetch_json_optional(f"{base_resolve}/model.safetensors.index.json")
        if isinstance(idx, dict) and isinstance(idx.get("weight_map"), dict):
            tensor_names = sorted(idx["weight_map"].keys())
    if not tensor_names:
        single_shard = (
            "model.safetensors"
            if "model.safetensors" in names_set
            else (str(st_files[0].get("rfilename", "")) if len(st_files) == 1 else "")
        )
        if single_shard:
            hdr = _fetch_remote_safetensors_header(
                f"{base_resolve}/{quote(single_shard, safe='/')}"
            )
            if isinstance(hdr, dict):
                for name, meta in sorted(hdr.items()):
                    tensor_names.append(name)
                    if isinstance(meta, dict):
                        dtype_counts[str(meta.get("dtype", "unknown"))] += 1

    if st_files:
        fmt = "safetensors"
        shard_count = len(st_files)
        total_shard_bytes = sum(int(s.get("size") or 0) for s in st_files)
    elif gguf_files:
        fmt = "gguf"
        shard_count = len(gguf_files)
        total_shard_bytes = sum(int(s.get("size") or 0) for s in gguf_files)
    else:
        fmt = "unknown"
        shard_count = 0
        total_shard_bytes = 0

    return {
        "source_kind": "huggingface",
        "repo_id": repo_id,
        "revision": pinned,
        "config": config,
        "tok_cfg": tok_cfg,
        "chat_template": chat_template,
        "storage": {
            "format": fmt,
            "shard_count": shard_count,
            "total_shard_bytes": total_shard_bytes,
            "dtype_counts": dict(sorted(dtype_counts.items())),
        },
        "tensor_names": tensor_names,
    }


def inspect_model(model: str, *, recipes_dir: Path | None = None) -> dict[str, Any]:
    """Run read-only S0 reconnaissance on any local or Hugging Face checkpoint."""
    repo_id, revision = parse_model_ref(model)
    local_candidate = Path(repo_id)
    if local_candidate.is_dir():
        raw = _inspect_local(local_candidate)
    else:
        raw = _inspect_huggingface(repo_id, revision)

    arch = _extract_architecture(raw["config"], raw["tok_cfg"], raw["chat_template"])
    surfaces = _summarize_surfaces(raw["tensor_names"], raw["storage"]["dtype_counts"])
    references = _find_reference_recipes(
        repo_id=raw["repo_id"],
        arch=arch,
        storage=raw["storage"],
        recipes_dir=recipes_dir,
    )
    envelope = _recommend_path(arch=arch, storage=raw["storage"], references=references)
    return {
        "schema": INSPECT_SCHEMA,
        "model_ref": model,
        "source_kind": raw["source_kind"],
        "repo_id": raw["repo_id"],
        "revision": raw["revision"],
        "architecture": arch,
        "storage": raw["storage"],
        "surfaces": surfaces,
        "execution_envelope": envelope,
        "reference_recipes": references,
    }
