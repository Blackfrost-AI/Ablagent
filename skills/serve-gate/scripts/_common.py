"""Shared helpers for the Ablagent serve gate.

No network. No GPU. Pure local computation so every probe is safe to run
before any accelerator is touched.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2

SEVERITY_RANK = {"info": 0, "warn": 1, "record": 2, "block": 3}

# Bytes per parameter by quant method, used for the pre-load VRAM envelope.
# Deliberately conservative: the estimate must never under-predict.
BYTES_PER_PARAM = {
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "fp32": 4.0,
    "float32": 4.0,
    "fp8": 1.0,
    "w8a8_fp8": 1.0,
    "w8a8_int8": 1.0,
    "blockwise_int8": 1.0,
    "int8": 1.0,
    "nvfp4": 0.5625,  # 4 bits + FP8 block scale per 16
    "modelopt_fp4": 0.5625,
    "mxfp4": 0.5625,
    "mxfp8": 1.0,
    "awq": 0.5625,  # 4 bit + group scales
    "gptq": 0.5625,
    "gptq_marlin": 0.5625,
    "awq_marlin": 0.5625,
    "compressed-tensors": 0.5625,
    "gguf": 0.5625,
    "q4_0": 0.5625,
    "q5_0": 0.6875,
    "q8_0": 1.0625,
}

# Compute caps where a given quant method has a *native* tensor-core path.
#
# Ground truth for this table: on sm_120 (RTX PRO 6000 Blackwell), NVFP4 runs as
# RTX PRO 6000 (sm_120) NVFP4 ran as *weight-only Marlin*, because sm_120 has
# no native FP4 tensor-core path. Native FP4 is SM100/SM103 (datacenter
# Blackwell). b12x is Spark-only (sm_121) and silently degrades elsewhere.
NATIVE_FP4_CAPS = {(10, 0), (10, 3)}
MARLIN_FP4_CAPS = {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)}
NATIVE_FP8_CAPS = {(8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)}


class GateError(Exception):
    """Fatal input or usage problem. Maps to EXIT_ERROR."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def obj_hash(obj: Any) -> str:
    """Stable hash of a JSON document, independent of key order."""
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def load_json(path: Path) -> dict:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise GateError(f"missing file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise GateError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise GateError(f"expected a JSON object in {path}")
    return parsed


def write_json(path: Path, obj: Any) -> None:
    """Atomic write: a partially written gate artifact is worse than none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_cap_tuple(value: Any) -> tuple[int, int] | None:
    """Parse '12.0', 'sm_120', 12.0, [12, 0] -> (12, 0)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (list, tuple)):
        # Hand-authored host files naturally write [12, 0]; accept it rather
        # than silently degrading to "compute capability unknown".
        if len(value) >= 2:
            try:
                return (int(value[0]), int(value[1]))
            except (TypeError, ValueError):
                return None
        if len(value) == 1:
            try:
                return (int(value[0]), 0)
            except (TypeError, ValueError):
                return None
        return None
    if isinstance(value, (int, float)):
        major = int(value)
        return (major, round((float(value) - major) * 10))
    text = str(value).strip()
    match = re.search(r"sm_(\d)(\d)", text, re.IGNORECASE)
    if match:
        return (int(match.group(1)), int(match.group(2)))
    match = re.match(r"^(\d+)(?:\.(\d+))?$", text)
    if match:
        return (int(match.group(1)), int(match.group(2) or 0))
    return None


def fmt_cap(cap: tuple[int, int] | None) -> str:
    return "unknown" if cap is None else f"sm_{cap[0]}{cap[1]}"


def bytes_per_param(quant_method: str | None, torch_dtype: str | None) -> float:
    if quant_method:
        key = str(quant_method).strip().lower()
        if key in BYTES_PER_PARAM:
            return BYTES_PER_PARAM[key]
        for name, value in BYTES_PER_PARAM.items():
            if name in key:
                return value
    return BYTES_PER_PARAM.get(str(torch_dtype or "bf16").lower(), 2.0)


def unfused_name_violations(ignore_entries: list[str]) -> list[str]:
    """Detect HF-unfused tensor names inside a vLLM ignore list.

    vLLM resolves ignore lists against *fused* module names. An entry naming
    `gate_proj` or `up_proj` silently matches nothing, so the tensor the
    operator meant to protect gets quantized anyway.
    """
    violations: list[str] = []
    for entry in ignore_entries:
        text = str(entry)
        if re.search(r"(?:^|\.)(?:gate_proj|up_proj)(?:\.|$)", text):
            violations.append(f"{text!r} uses the unfused MLP name; vLLM expects 'gate_up_proj'")
        if re.search(r"(?:^|\.)(?:q_proj|k_proj|v_proj)(?:\.|$)", text):
            violations.append(
                f"{text!r} uses unfused attention projection names; "
                "vLLM may expect 'fused_qkv_a_proj'"
            )
    return violations


def worst_severity(findings: list[dict]) -> str:
    if not findings:
        return "info"
    return max((f.get("severity", "info") for f in findings), key=lambda s: SEVERITY_RANK.get(s, 0))


def finding(rule_id: str, severity: str, message: str, **extra: Any) -> dict:
    if severity not in SEVERITY_RANK:
        raise GateError(f"unknown severity {severity!r} for rule {rule_id}")
    record = {"rule": rule_id, "severity": severity, "message": message}
    record.update({k: v for k, v in extra.items() if v is not None})
    return record


def gib(num_bytes: float) -> float:
    return round(num_bytes / (1024**3), 2)
