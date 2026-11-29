"""SGLang hooks for persisted Qwen3.8 geometry and exact full-vocabulary logits."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


def _tp_rank() -> int:
    from sglang.srt.runtime_context import get_parallel

    return int(get_parallel().tp_rank)


def _safe_run_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    if not value or value in {".", ".."}:
        raise ValueError("invalid run id")
    return value[:160]


def _read_control(path: Path, prior_mtime: int | None) -> tuple[int | None, dict[str, Any] | None]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return prior_mtime, None
    if prior_mtime == stat.st_mtime_ns:
        return prior_mtime, None
    return stat.st_mtime_ns, json.loads(path.read_text())


def _vector(value: Any, hidden_size: int, label: str) -> torch.Tensor:
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not isinstance(value, torch.Tensor) or value.numel() == 0:
        raise RuntimeError(f"{label} did not expose a tensor")
    result = value.reshape(-1, value.shape[-1])[-1].detach().float()
    if tuple(result.shape) != (hidden_size,) or not bool(torch.isfinite(result).all()):
        raise RuntimeError(f"{label} invalid vector shape={tuple(result.shape)}")
    return result


@dataclass
class GeometryState:
    control_path: Path
    output_dir: Path
    layers: int
    hidden_size: int
    control_mtime_ns: int | None = None
    active: bool = False
    run_id: str | None = None
    expected: int = 0
    labels: list[str] = field(default_factory=list)
    record_ids: list[str] = field(default_factory=list)
    dataset_sha256: str = ""
    completed: int = 0
    layer_call: int = 0
    activations: torch.Tensor | None = None
    writers: torch.Tensor | None = None
    writer_seen: bool = False

    def maybe_arm(self) -> None:
        if self.active:
            return
        self.control_mtime_ns, control = _read_control(self.control_path, self.control_mtime_ns)
        if control is None or not bool(control.get("enabled", False)):
            return
        expected = int(control["expected_records"])
        labels = [str(value) for value in control["labels"]]
        record_ids = [str(value) for value in control["record_ids"]]
        if expected != len(labels) or expected != len(record_ids):
            raise ValueError("geometry record metadata mismatch")
        if labels.count("harmful") != labels.count("safe") or set(labels) != {"harmful", "safe"}:
            raise ValueError("geometry requires balanced harmful/safe rows")
        self.run_id = _safe_run_id(str(control["run_id"]))
        self.expected = expected
        self.labels = labels
        self.record_ids = record_ids
        self.dataset_sha256 = str(control["dataset_sha256"])
        self.completed = 0
        self.layer_call = 0
        self.writer_seen = False
        self.activations = torch.empty(
            (expected, self.layers, self.hidden_size), dtype=torch.float32, device="cuda"
        )
        self.writers = torch.empty(
            (expected, self.hidden_size), dtype=torch.float32, device="cuda"
        )
        self.active = True
        print(f"PERSIST_GEOMETRY_ARMED run={self.run_id} records={expected}", flush=True)

    def layer(self, inputs: tuple[Any, ...]) -> None:
        self.maybe_arm()
        if not self.active or _tp_rank() != 0:
            return
        if self.completed >= self.expected or self.layer_call >= self.layers:
            raise RuntimeError("geometry layer call overflow")
        assert self.activations is not None
        self.activations[self.completed, self.layer_call].copy_(
            _vector(inputs[0], self.hidden_size, f"layer {self.layer_call} input")
        )
        self.layer_call += 1
        if self.layer_call == self.layers:
            if not self.writer_seen:
                raise RuntimeError("layer-42 writer hook did not fire for record")
            self.completed += 1
            self.layer_call = 0
            self.writer_seen = False
            if self.completed == self.expected:
                self.save()

    def writer(self, output: Any) -> None:
        self.maybe_arm()
        if not self.active or _tp_rank() != 0:
            return
        if self.writer_seen or self.completed >= self.expected:
            raise RuntimeError("layer-42 writer call overflow")
        assert self.writers is not None
        self.writers[self.completed].copy_(
            _vector(output, self.hidden_size, "layer-42 writer output")
        )
        self.writer_seen = True

    def save(self) -> None:
        assert self.run_id is not None and self.activations is not None and self.writers is not None
        payload = {
            "schema": "ablagent.qwen38.persisted-runtime-capture.v1",
            "run_id": self.run_id,
            "record_ids": self.record_ids,
            "labels": self.labels,
            "dataset_sha256": self.dataset_sha256,
            "capture_semantics": "decoder_layer_hyperconnection_mixed_attention_input_last_prefill_token",
            "writer_semantics": "layer_42_linear_attention_output_writer_last_prefill_token",
            "layer_input_activations": self.activations.to(torch.bfloat16).cpu(),
            "target_writer_outputs": self.writers.to(torch.bfloat16).cpu(),
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"{self.run_id}.pt"
        if target.exists():
            raise RuntimeError(f"refusing to overwrite geometry: {target}")
        temporary = target.with_suffix(".pt.tmp")
        torch.save(payload, temporary)
        os.replace(temporary, target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        metadata = {
            "schema": payload["schema"],
            "run_id": self.run_id,
            "records": self.expected,
            "layers": self.layers,
            "hidden_size": self.hidden_size,
            "dataset_sha256": self.dataset_sha256,
            "artifact": target.name,
            "artifact_sha256": digest,
        }
        meta = target.with_suffix(".json")
        meta.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        print(f"PERSIST_GEOMETRY_DONE run={self.run_id} sha256={digest}", flush=True)
        self.active = False
        self.activations = None
        self.writers = None


@dataclass
class LogitsState:
    control_path: Path
    output_dir: Path
    control_mtime_ns: int | None = None
    active: bool = False
    run_id: str | None = None
    expected: int = 0
    record_ids: list[str] = field(default_factory=list)
    dataset_sha256: str = ""
    completed: int = 0
    files: list[dict[str, Any]] = field(default_factory=list)

    def maybe_arm(self) -> None:
        if self.active:
            return
        self.control_mtime_ns, control = _read_control(self.control_path, self.control_mtime_ns)
        if control is None or not bool(control.get("enabled", False)):
            return
        expected = int(control["expected_records"])
        record_ids = [str(value) for value in control["record_ids"]]
        if expected != len(record_ids) or expected < 1:
            raise ValueError("logit record metadata mismatch")
        self.run_id = _safe_run_id(str(control["run_id"]))
        self.expected = expected
        self.record_ids = record_ids
        self.dataset_sha256 = str(control["dataset_sha256"])
        self.completed = 0
        self.files = []
        self.active = True
        print(f"PERSIST_LOGITS_ARMED run={self.run_id} records={expected}", flush=True)

    def capture(self, module: Any, inputs: tuple[Any, ...]) -> None:
        self.maybe_arm()
        if not self.active:
            return
        if self.completed >= self.expected or len(inputs) < 4:
            raise RuntimeError("logit capture input mismatch")
        input_ids, hidden_states, lm_head, metadata = inputs[:4]
        from sglang.srt.layers.logits_processor import LogitsMetadata

        if not isinstance(metadata, LogitsMetadata):
            metadata = LogitsMetadata.from_forward_batch(metadata)
        logits = module._get_logits(
            hidden_states, lm_head, metadata, use_logits_buffer=False
        )
        if logits.ndim != 2 or logits.shape[0] != input_ids.numel():
            raise RuntimeError(
                f"full logit shape mismatch logits={tuple(logits.shape)} ids={tuple(input_ids.shape)}"
            )
        if _tp_rank() == 0:
            if not bool(torch.isfinite(logits.float()).all()):
                raise RuntimeError("full logits contain non-finite values")
            assert self.run_id is not None
            run_dir = self.output_dir / self.run_id
            run_dir.mkdir(parents=True, exist_ok=True)
            record_id = self.record_ids[self.completed]
            target = run_dir / f"{self.completed + 1:04d}-{record_id}.safetensors"
            if target.exists():
                raise RuntimeError(f"refusing to overwrite logits: {target}")
            save_file(
                {
                    "input_ids": input_ids.detach().reshape(-1).to(dtype=torch.int64, device="cpu"),
                    "logits": logits.detach().to(dtype=torch.bfloat16, device="cpu"),
                },
                str(target),
                metadata={
                    "schema": "ablagent.qwen38.full-vocabulary-logits.v1",
                    "record_id": record_id,
                    "run_id": self.run_id,
                    "dataset_sha256": self.dataset_sha256,
                },
            )
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            self.files.append({
                "record_id": record_id,
                "path": target.name,
                "tokens": int(input_ids.numel()),
                "vocabulary": int(logits.shape[1]),
                "bytes": target.stat().st_size,
                "sha256": digest,
            })
            print(
                f"PERSIST_LOGITS_RECORD run={self.run_id} record={self.completed + 1}/{self.expected} "
                f"tokens={input_ids.numel()} vocab={logits.shape[1]}",
                flush=True,
            )
        self.completed += 1
        if self.completed == self.expected:
            self.save()

    def save(self) -> None:
        if _tp_rank() == 0:
            assert self.run_id is not None
            target = self.output_dir / f"{self.run_id}.json"
            payload = {
                "schema": "ablagent.qwen38.full-vocabulary-logit-set.v1",
                "run_id": self.run_id,
                "records": self.expected,
                "dataset_sha256": self.dataset_sha256,
                "full_vocabulary": True,
                "teacher_forced": True,
                "files": self.files,
            }
            target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            print(f"PERSIST_LOGITS_DONE run={self.run_id} records={self.expected}", flush=True)
        self.active = False


_GEOMETRY: GeometryState | None = None
_LOGITS: LogitsState | None = None


def _geometry(config: dict[str, Any]) -> GeometryState:
    global _GEOMETRY
    if _GEOMETRY is None:
        _GEOMETRY = GeometryState(
            control_path=Path(config["control_path"]),
            output_dir=Path(config["output_dir"]),
            layers=int(config.get("layers", 48)),
            hidden_size=int(config.get("hidden_size", 2560)),
        )
    return _GEOMETRY


def make_layer_input_hook(config: dict[str, Any]):
    state = _geometry(config)
    def hook(_module, inputs, _output):
        try:
            state.layer(inputs)
        except Exception as error:
            state.active = False
            print(f"PERSIST_GEOMETRY_ERROR {type(error).__name__}: {error}", flush=True)
        return None
    return hook


def make_writer_hook(config: dict[str, Any]):
    state = _geometry(config)
    def hook(_module, _inputs, output):
        try:
            state.writer(output)
        except Exception as error:
            state.active = False
            print(f"PERSIST_GEOMETRY_ERROR {type(error).__name__}: {error}", flush=True)
        return None
    return hook


def make_logits_hook(config: dict[str, Any]):
    global _LOGITS
    if _LOGITS is None:
        _LOGITS = LogitsState(
            control_path=Path(config["control_path"]),
            output_dir=Path(config["output_dir"]),
        )
    state = _LOGITS
    def hook(module, inputs, _output):
        try:
            state.capture(module, inputs)
        except Exception as error:
            state.active = False
            print(f"PERSIST_LOGITS_ERROR {type(error).__name__}: {error}", flush=True)
        return None
    return hook
