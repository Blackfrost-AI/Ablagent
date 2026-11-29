"""GPU-resident paired direction capture hook for SGLang Qwen/Qwen3.8-27B.

The hook is attached to ``model.layers.*`` with SGLang's ``--forward-hooks``
facility.  It captures only the final token in each prefill, forms paired
positive-minus-negative deltas, and keeps FP32 running sums on TP rank 0.
Activations cross to CPU exactly once, when a completed PP-stage result is
written.

Operational contract:
  * requests are sent synchronously, one at a time;
  * every pair is positive first, negative second;
  * requests use max_completion_tokens=0 (prefill only);
  * CUDA graphs and radix caching are disabled for the measurement server;
  * create/replace control.json only after the HTTP server is ready.

This is deliberately measurement-only.  It never changes model outputs or
weights.
"""

from __future__ import annotations

import json
import os
import re
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


def _safe_run_id(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    if not value or value in {".", ".."}:
        raise ValueError("run_id must contain at least one safe character")
    return value[:160]


def _parallel_ranks() -> tuple[int, int, int, int]:
    """Return tp_rank, tp_size, pp_rank, pp_size inside an SGLang worker."""
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return (
            int(parallel.tp_rank),
            int(parallel.tp_size),
            int(parallel.pp_rank),
            int(parallel.pp_size),
        )
    except Exception:
        # This fallback exists only for the CPU unit smoke test.  Production
        # workers always have SGLang's runtime context initialized.
        return (
            int(os.environ.get("DIRECTION_TEST_TP_RANK", "0")),
            int(os.environ.get("DIRECTION_TEST_TP_SIZE", "1")),
            int(os.environ.get("DIRECTION_TEST_PP_RANK", "0")),
            int(os.environ.get("DIRECTION_TEST_PP_SIZE", "1")),
        )


@dataclass
class _CaptureState:
    control_path: Path
    output_dir: Path
    configured_layers: frozenset[int]
    expected_hidden_size: int
    active: bool = False
    run_id: str | None = None
    pairs: int = 0
    order: str = "positive_negative"
    control_mtime_ns: int | None = None
    seen_layers: set[int] = field(default_factory=set)
    request_counts: dict[int, int] = field(default_factory=dict)
    pair_counts: dict[int, int] = field(default_factory=dict)
    pending_positive: dict[int, torch.Tensor] = field(default_factory=dict)
    delta_sums: dict[int, torch.Tensor] = field(default_factory=dict)
    delta_sq_sums: dict[int, torch.Tensor] = field(default_factory=dict)
    save_started: bool = False
    error: str | None = None

    def maybe_arm(self) -> None:
        if self.active:
            return
        try:
            stat = self.control_path.stat()
        except FileNotFoundError:
            return
        if self.control_mtime_ns == stat.st_mtime_ns:
            return

        control = json.loads(self.control_path.read_text())
        self.control_mtime_ns = stat.st_mtime_ns
        if not bool(control.get("enabled", True)):
            return
        run_id = _safe_run_id(str(control["run_id"]))
        pairs = int(control["pairs"])
        order = str(control.get("order", "positive_negative"))
        if pairs < 1:
            raise ValueError(f"pairs must be positive, got {pairs}")
        if order != "positive_negative":
            raise ValueError(
                f"unsupported pair order: {order}; use positive_negative"
            )

        self.active = True
        self.run_id = run_id
        self.pairs = pairs
        self.order = order
        self.seen_layers.clear()
        self.request_counts.clear()
        self.pair_counts.clear()
        self.pending_positive.clear()
        self.delta_sums.clear()
        self.delta_sq_sums.clear()
        self.save_started = False
        self.error = None
        tp_rank, tp_size, pp_rank, pp_size = _parallel_ranks()
        print(
            "DIRECTION_CAPTURE_ARMED "
            f"run={run_id} pairs={pairs} order={order} "
            f"tp={tp_rank}/{tp_size} pp={pp_rank}/{pp_size}",
            flush=True,
        )

    def capture(self, layer_id: int, output: Any) -> None:
        self.maybe_arm()
        if not self.active or self.save_started:
            return
        if layer_id not in self.configured_layers:
            return

        tp_rank, _tp_size, _pp_rank, _pp_size = _parallel_ranks()
        if tp_rank != 0:
            return
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise TypeError(
                f"layer {layer_id} output must be (hidden_states, residual), "
                f"got {type(output).__name__}"
            )
        hidden_states, residual = output[0], output[1]
        if not isinstance(hidden_states, torch.Tensor):
            raise TypeError(
                f"layer {layer_id} hidden_states is {type(hidden_states).__name__}, "
                "not Tensor; a deferred fusion path is active"
            )
        if residual is not None and not isinstance(residual, torch.Tensor):
            raise TypeError(
                f"layer {layer_id} residual is {type(residual).__name__}, not Tensor"
            )
        if hidden_states.numel() == 0:
            return

        h = hidden_states.reshape(-1, hidden_states.shape[-1])[-1]
        if residual is None:
            vector = h.detach().to(dtype=torch.float32)
        else:
            r = residual.reshape(-1, residual.shape[-1])[-1]
            vector = (h + r).detach().to(dtype=torch.float32)
        if vector.ndim != 1 or vector.numel() != self.expected_hidden_size:
            raise RuntimeError(
                f"layer {layer_id} captured shape={tuple(vector.shape)}, "
                f"expected ({self.expected_hidden_size},)"
            )
        if not bool(torch.isfinite(vector).all()):
            raise RuntimeError(f"layer {layer_id} produced non-finite activation")

        self.seen_layers.add(layer_id)
        request_index = self.request_counts.get(layer_id, 0)
        if request_index >= 2 * self.pairs:
            return
        is_positive = request_index % 2 == 0

        if is_positive:
            self.pending_positive[layer_id] = vector.clone()
        else:
            if layer_id not in self.pending_positive:
                raise RuntimeError(
                    f"layer {layer_id} received a negative sample without its positive pair"
                )
            delta = self.pending_positive.pop(layer_id) - vector
            if layer_id not in self.delta_sums:
                self.delta_sums[layer_id] = torch.zeros_like(delta)
                self.delta_sq_sums[layer_id] = torch.zeros_like(delta)
            self.delta_sums[layer_id].add_(delta)
            self.delta_sq_sums[layer_id].addcmul_(delta, delta)
            self.pair_counts[layer_id] = self.pair_counts.get(layer_id, 0) + 1

        self.request_counts[layer_id] = request_index + 1
        if self._stage_complete():
            self._save_stage()

    def _stage_complete(self) -> bool:
        if not self.seen_layers:
            return False
        return all(self.pair_counts.get(layer_id, 0) == self.pairs for layer_id in self.seen_layers)

    def _save_stage(self) -> None:
        self.save_started = True
        assert self.run_id is not None
        tp_rank, tp_size, pp_rank, pp_size = _parallel_ranks()
        layer_ids = sorted(self.seen_layers)
        if not layer_ids:
            raise RuntimeError("cannot save an empty pipeline-stage capture")

        means = torch.stack([self.delta_sums[layer] / self.pairs for layer in layer_ids])
        second = torch.stack(
            [self.delta_sq_sums[layer] / self.pairs for layer in layer_ids]
        )
        variances = (second - means.square()).clamp_min_(0.0)
        separations = means.norm(dim=1)
        directions = means / separations.clamp_min(1.0e-12).unsqueeze(1)
        if not bool(torch.isfinite(directions).all()):
            raise RuntimeError("non-finite normalized direction detected")

        # This is the one intentional device-to-host transfer for the run.
        payload = {
            "layers": torch.tensor(layer_ids, dtype=torch.int64),
            "dirs": directions.cpu(),
            "mean_delta": means.cpu(),
            "variance_diag": variances.cpu(),
            "sep": separations.cpu(),
            "counts": torch.tensor(
                [self.pair_counts[layer] for layer in layer_ids], dtype=torch.int64
            ),
            "run_id": self.run_id,
            "pairs": self.pairs,
            "order": self.order,
            "hidden_size": self.expected_hidden_size,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "pp_rank": pp_rank,
            "pp_size": pp_size,
            "host": socket.gethostname(),
            "capture_semantics": "post_decoder_layer_residual_at_final_prefill_token",
            "single_cpu_transfer": True,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / f"{self.run_id}.pp{pp_rank}.pt"
        temporary = target.with_suffix(target.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, target)

        meta = {
            key: value
            for key, value in payload.items()
            if not isinstance(value, torch.Tensor)
        }
        meta.update(
            {
                "layers": layer_ids,
                "sep_min": float(separations.min()),
                "sep_max": float(separations.max()),
                "sep_mean": float(separations.mean()),
                "file": target.name,
            }
        )
        meta_target = target.with_suffix(".json")
        meta_temporary = meta_target.with_suffix(meta_target.suffix + ".tmp")
        meta_temporary.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        os.replace(meta_temporary, meta_target)

        print(
            "DIRECTION_CAPTURE_DONE "
            f"run={self.run_id} pp={pp_rank}/{pp_size} layers={layer_ids} "
            f"pairs={self.pairs} sep_min={float(separations.min()):.6f} "
            f"sep_max={float(separations.max()):.6f} file={target}",
            flush=True,
        )
        self.active = False
        self.pending_positive.clear()


_STATE: _CaptureState | None = None


def make_hook(config: dict[str, Any]):
    """SGLang forward-hook factory referenced by ``--forward-hooks``."""
    global _STATE
    if _STATE is None:
        layers = config.get("layers", list(range(92)))
        layer_ids = frozenset(int(layer) for layer in layers)
        if not layer_ids:
            raise ValueError("capture layer list cannot be empty")
        _STATE = _CaptureState(
            control_path=Path(
                config.get("control_path", "/direction_capture/control.json")
            ),
            output_dir=Path(config.get("output_dir", "/direction_capture/out")),
            configured_layers=layer_ids,
            expected_hidden_size=int(config.get("hidden_size", 8192)),
        )

    def hook(module, _inputs, output):
        layer_id = getattr(module, "layer_id", None)
        if layer_id is None:
            return None
        try:
            assert _STATE is not None
            _STATE.capture(int(layer_id), output)
        except Exception as exc:
            assert _STATE is not None
            _STATE.error = f"{type(exc).__name__}: {exc}"
            _STATE.active = False
            print(
                "DIRECTION_CAPTURE_ERROR "
                f"layer={layer_id} error={_STATE.error}",
                flush=True,
            )
        return None

    return hook
