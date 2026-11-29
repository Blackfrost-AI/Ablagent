#!/usr/bin/env python3
"""Apply DWM to Qwen/Qwen3.8-27B only (dense hybrid, 64 x 5120).

Do not reuse these surfaces, this bank, or this alpha on any other model.
Streaming safetensor rewrite of residual-write tensors:

  * model.language_model.layers.L.self_attn.o_proj.weight
  * model.language_model.layers.L.linear_attn.out_proj.weight
  * model.language_model.layers.L.mlp.down_proj.weight

Only one attention-output surface exists per layer. The first two layers are
skipped by default. Vision, embeddings, input projections, gates, norms,
lm_head, and MTP are untouched. An optional second, already-orthogonalized
direction can be composed at one explicitly selected layer.

For unit r and DWM scale alpha, each pass applies

    W_next = W - alpha * r * (r^T W)

followed by one global Frobenius-norm restoration scalar. Source files are
never modified. Recipe/provenance metadata is written outside the checkpoint
directory so the output remains a clean loadable model folder.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


ATTN_OUT = re.compile(
    r"^model\.language_model\.layers\.(\d+)\."
    r"(?:self_attn\.o_proj|linear_attn\.out_proj)\.weight$"
)
MLP_DOWN = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.down_proj\.weight$"
)


def log(message: str) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"[{stamp}] {message}", flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_layer(name: str) -> int | None:
    for pattern in (ATTN_OUT, MLP_DOWN):
        match = pattern.match(name)
        if match:
            return int(match.group(1))
    return None


@torch.no_grad()
def directional_weight_modify(
    weight: torch.Tensor,
    direction: torch.Tensor,
    alpha: float,
    passes: int,
    norm_restore: bool = True,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return a softly modified residual-write matrix and audit statistics."""
    if weight.ndim != 2:
        raise ValueError(f"expected a 2D dense matrix, got {tuple(weight.shape)}")
    direction = direction.float()
    direction = direction / direction.norm().clamp_min(eps)
    if direction.numel() != weight.shape[0]:
        raise ValueError(
            f"direction width {direction.numel()} != output width {weight.shape[0]}"
        )

    original = weight.float()
    original_norm = original.norm()
    component_before = (direction @ original).norm()
    output = weight
    for _ in range(passes):
        current = output.float()
        modified = current - alpha * direction[:, None] * (direction @ current)[None, :]
        if norm_restore:
            modified.mul_(current.norm() / modified.norm().clamp_min(eps))
        # Match the established multipass implementation: round back to the
        # checkpoint dtype at the end of every pass.
        output = modified.to(weight.dtype)

    final = output.float()
    component_after = (direction @ final).norm()
    stats = {
        "norm_ratio": float(final.norm() / original_norm.clamp_min(eps)),
        "component_ratio": float(
            component_after / component_before.clamp_min(eps)
        ),
        "relative_delta": float(
            (final - original).norm() / original_norm.clamp_min(eps)
        ),
    }
    return output.contiguous(), stats


@torch.no_grad()
def directional_audit(
    original: torch.Tensor,
    final: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1.0e-8,
) -> dict[str, float]:
    """Measure final directional retention against the unmodified matrix."""
    direction = direction.float()
    direction = direction / direction.norm().clamp_min(eps)
    before = direction @ original.float()
    after = direction @ final.float()
    return {
        "component_ratio": float(after.norm() / before.norm().clamp_min(eps)),
        "signed_component_retention": float(
            (after * before).sum() / before.square().sum().clamp_min(eps)
        ),
    }


def worker(
    worker_id: int,
    source: str,
    output: str,
    shard_paths: list[str],
    targets: dict[str, list[str]],
    directions: torch.Tensor,
    alpha: float,
    passes: int,
    secondary_directions: torch.Tensor | None,
    secondary_layers: frozenset[int],
    secondary_alpha: float,
    secondary_passes: int,
    queue: mp.Queue,
) -> None:
    edited = 0
    audit: list[dict[str, float | int | str]] = []
    try:
        for shard_string in shard_paths:
            shard = Path(shard_string)
            destination = Path(output) / shard.name
            keys = targets.get(shard.name, [])
            if not keys:
                try:
                    os.link(shard, destination)
                    transfer = "linked"
                except OSError:
                    # Downloaded checkpoints may be owned by a container user;
                    # protected_hardlinks then forbids a link even on the same
                    # filesystem. A byte copy preserves the untouched tensor.
                    shutil.copy2(shard, destination)
                    transfer = "copied"
                log(f"worker={worker_id} {transfer} unchanged {shard.name}")
                continue

            tensors = load_file(shard, device="cpu")
            for key in keys:
                layer = target_layer(key)
                if layer is None:
                    raise RuntimeError(f"internal target-map error for {key}")
                original = tensors[key]
                changed, _primary_step_stats = directional_weight_modify(
                    tensors[key], directions[layer], alpha, passes
                )
                secondary_applied = (
                    secondary_directions is not None and layer in secondary_layers
                )
                if secondary_applied:
                    assert secondary_directions is not None
                    changed, _secondary_step_stats = directional_weight_modify(
                        changed,
                        secondary_directions[layer],
                        secondary_alpha,
                        secondary_passes,
                    )
                primary_audit = directional_audit(
                    original, changed, directions[layer]
                )
                original_f = original.float()
                final_f = changed.float()
                stats: dict[str, float | int | bool] = {
                    "norm_ratio": float(
                        final_f.norm() / original_f.norm().clamp_min(1.0e-8)
                    ),
                    "component_ratio": primary_audit["component_ratio"],
                    "signed_component_retention": primary_audit[
                        "signed_component_retention"
                    ],
                    "relative_delta": float(
                        (final_f - original_f).norm()
                        / original_f.norm().clamp_min(1.0e-8)
                    ),
                    "secondary_applied": secondary_applied,
                }
                if secondary_applied:
                    assert secondary_directions is not None
                    secondary_audit = directional_audit(
                        original, changed, secondary_directions[layer]
                    )
                    stats.update(
                        {
                            "secondary_component_ratio": secondary_audit[
                                "component_ratio"
                            ],
                            "secondary_signed_component_retention": secondary_audit[
                                "signed_component_retention"
                            ],
                        }
                    )
                tensors[key] = changed
                audit.append({"key": key, "layer": layer, **stats})
                edited += 1

            temporary = destination.with_suffix(destination.suffix + ".tmp")
            save_file(tensors, temporary, metadata={"format": "pt"})
            os.replace(temporary, destination)
            log(f"worker={worker_id} wrote {shard.name} targets={len(keys)}")
            del tensors
        queue.put(("ok", worker_id, edited, audit))
    except Exception as error:
        queue.put(("error", worker_id, f"{type(error).__name__}: {error}"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--directions", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument(
        "--secondary-directions",
        type=Path,
        help="optional orthogonal per-layer direction bank",
    )
    parser.add_argument(
        "--secondary-layer",
        type=int,
        help="single layer at which to compose the secondary direction",
    )
    parser.add_argument(
        "--secondary-all-layers",
        action="store_true",
        help="compose the secondary per-layer bank on every transformable layer",
    )
    parser.add_argument(
        "--secondary-alpha",
        type=float,
        help="secondary scale; defaults to --alpha",
    )
    parser.add_argument("--secondary-passes", type=int, default=1)
    parser.add_argument("--skip-early", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--provenance-out", type=Path)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    directions_path = args.directions.resolve()
    if source == output:
        parser.error("source and output must differ")
    if output.exists() and not args.gate_only:
        parser.error(f"output already exists: {output}")
    # Primary-direction sweeps intentionally include bounded over-reflection
    # points so degradation can be bracketed experimentally. Keep this bounded
    # rather than accepting an arbitrary amplification factor.
    if not 0.0 <= args.alpha <= 3.25:
        parser.error("primary DWM alpha must be in [0, 3.25]")
    if args.passes < 1:
        parser.error("passes must be positive")
    if args.secondary_directions is None:
        if args.secondary_layer is not None or args.secondary_all_layers:
            parser.error(
                "secondary scope requires --secondary-directions"
            )
    elif (args.secondary_layer is None) == (not args.secondary_all_layers):
        parser.error(
            "with --secondary-directions, choose exactly one of "
            "--secondary-layer or --secondary-all-layers"
        )
    secondary_alpha = (
        args.alpha if args.secondary_alpha is None else args.secondary_alpha
    )
    if (
        args.secondary_directions is not None
        and not 0.0 <= secondary_alpha <= 2.0
    ):
        parser.error("secondary DWM alpha must be in [0, 2]")
    if args.secondary_passes < 1:
        parser.error("secondary passes must be positive")
    if args.workers < 1:
        parser.error("workers must be positive")

    with (source / "config.json").open() as handle:
        config = json.load(handle)
    text_config = config.get("text_config", config)
    layers = int(text_config["num_hidden_layers"])
    hidden = int(text_config["hidden_size"])
    if any(
        text_config.get(name)
        for name in ("num_experts", "n_routed_experts", "num_local_experts")
    ):
        raise SystemExit("GATE FAIL: checkpoint declares routed experts")
    if (layers, hidden) != (64, 5120):
        raise SystemExit(
            f"GATE FAIL: expected Qwen hybrid 64x5120, got {layers}x{hidden}"
        )

    payload = torch.load(directions_path, map_location="cpu", weights_only=False)
    directions = payload["dirs"] if isinstance(payload, dict) else payload
    if not torch.is_tensor(directions) or tuple(directions.shape) != (layers, hidden):
        raise SystemExit(
            f"GATE FAIL: direction shape={getattr(directions, 'shape', None)} "
            f"expected={(layers, hidden)}"
        )
    if not bool(torch.isfinite(directions).all()):
        raise SystemExit("GATE FAIL: directions contain non-finite values")
    direction_norms = directions.float().norm(dim=1)
    if not torch.allclose(
        direction_norms, torch.ones_like(direction_norms), atol=2.0e-5, rtol=2.0e-5
    ):
        raise SystemExit(
            f"GATE FAIL: directions are not unit normalized: "
            f"min={float(direction_norms.min())} max={float(direction_norms.max())}"
        )

    secondary_payload: dict | torch.Tensor | None = None
    secondary_path: Path | None = None
    secondary_bank_normalized: torch.Tensor | None = None
    secondary_layers: frozenset[int] = frozenset()
    secondary_cosine_max_abs: float | None = None
    secondary_cosine_at_layer: float | None = None
    if args.secondary_directions is not None:
        secondary_path = args.secondary_directions.resolve()
        if args.secondary_all_layers:
            secondary_layers = frozenset(range(args.skip_early, layers))
        else:
            if not args.skip_early <= int(args.secondary_layer) < layers:
                parser.error(
                    f"secondary layer must be in [{args.skip_early}, {layers - 1}]"
                )
            secondary_layers = frozenset({int(args.secondary_layer)})
        secondary_payload = torch.load(
            secondary_path, map_location="cpu", weights_only=False
        )
        secondary_bank = (
            secondary_payload["dirs"]
            if isinstance(secondary_payload, dict)
            else secondary_payload
        )
        if not torch.is_tensor(secondary_bank) or tuple(secondary_bank.shape) != (
            layers,
            hidden,
        ):
            raise SystemExit(
                "GATE FAIL: secondary direction bank must have shape "
                f"{(layers, hidden)}, got {getattr(secondary_bank, 'shape', None)}"
            )
        if not bool(torch.isfinite(secondary_bank).all()):
            raise SystemExit("GATE FAIL: secondary directions contain non-finite values")
        secondary_bank_normalized = secondary_bank.float()
        secondary_bank_normalized /= secondary_bank_normalized.norm(
            dim=1, keepdim=True
        ).clamp_min(1.0e-8)
        primary_normalized = directions.float()
        primary_normalized /= primary_normalized.norm(
            dim=1, keepdim=True
        ).clamp_min(1.0e-8)
        selected = sorted(secondary_layers)
        selected_cosines = (
            primary_normalized[selected] * secondary_bank_normalized[selected]
        ).sum(dim=1)
        secondary_cosine_max_abs = float(selected_cosines.abs().max())
        if args.secondary_layer is not None:
            secondary_cosine_at_layer = float(
                selected_cosines[selected.index(int(args.secondary_layer))]
            )
        if secondary_cosine_max_abs > 1.0e-3:
            raise SystemExit(
                "GATE FAIL: secondary bank is not orthogonal enough to primary "
                f"on selected layers: max_abs_cosine={secondary_cosine_max_abs:.8f}"
            )

    with (source / "model.safetensors.index.json").open() as handle:
        index = json.load(handle)
    weight_map: dict[str, str] = index["weight_map"]
    targets: dict[str, list[str]] = {}
    attention_layers: list[int] = []
    full_attention_layers: list[int] = []
    linear_attention_layers: list[int] = []
    mlp_layers: list[int] = []
    for key, shard in weight_map.items():
        layer = target_layer(key)
        if layer is None:
            continue
        if ATTN_OUT.match(key):
            attention_layers.append(layer)
            if ".self_attn." in key:
                full_attention_layers.append(layer)
            else:
                linear_attention_layers.append(layer)
        else:
            mlp_layers.append(layer)
        if layer >= args.skip_early:
            targets.setdefault(shard, []).append(key)

    expected_layers = list(range(layers))
    if sorted(attention_layers) != expected_layers:
        raise SystemExit("GATE FAIL: not exactly one attention output per layer")
    if sorted(mlp_layers) != expected_layers:
        raise SystemExit("GATE FAIL: not exactly one dense MLP down projection per layer")
    if len(full_attention_layers) != 16 or len(linear_attention_layers) != 48:
        raise SystemExit(
            "GATE FAIL: expected 16 full-attention and 48 linear-attention layers"
        )
    expected_targets = 2 * (layers - args.skip_early)
    actual_targets = sum(len(keys) for keys in targets.values())
    if actual_targets != expected_targets:
        raise SystemExit(
            f"GATE FAIL: target count {actual_targets} != {expected_targets}"
        )

    shard_names = sorted(set(weight_map.values()))
    shard_paths = [source / name for name in shard_names]
    missing = [str(path) for path in shard_paths if not path.is_file()]
    if missing:
        raise SystemExit(f"GATE FAIL: missing shards: {missing}")

    retention = (1.0 - args.alpha) ** args.passes
    log(
        f"GATE PASS arch=dense-hybrid layers={layers} hidden={hidden} "
        f"full_attn=16 linear_attn=48 targets={actual_targets} "
        f"alpha={args.alpha} passes={args.passes} nominal_retention={retention:.6f} "
        f"secondary_scope={'all_transformable_layers' if args.secondary_all_layers else args.secondary_layer} "
        f"secondary_alpha={secondary_alpha if secondary_bank_normalized is not None else None} "
        f"secondary_passes={args.secondary_passes if secondary_bank_normalized is not None else None} "
        f"secondary_max_abs_cosine={secondary_cosine_max_abs}"
    )
    if args.gate_only:
        return 0

    output.mkdir(parents=True)
    assignments = [shard_paths[index :: args.workers] for index in range(args.workers)]
    # PyTorch initializes an OpenMP/thread-pool runtime during the direction
    # gates above. Forking after that initialization can park child workers on
    # inherited futexes, so use fresh interpreter processes.
    context = mp.get_context("spawn")
    queue: mp.Queue = context.Queue()
    processes = []
    for worker_id, assignment in enumerate(assignments):
        process = context.Process(
            target=worker,
            args=(
                worker_id,
                str(source),
                str(output),
                [str(path) for path in assignment],
                targets,
                directions,
                args.alpha,
                args.passes,
                secondary_bank_normalized,
                secondary_layers,
                secondary_alpha,
                args.secondary_passes,
                queue,
            ),
        )
        process.start()
        processes.append(process)

    results = [queue.get() for _ in processes]
    for process in processes:
        process.join()
    errors = [result for result in results if result[0] != "ok"]
    if errors:
        for error in errors:
            log(f"WORKER FAIL {error}")
        return 3

    audits = [entry for result in results for entry in result[3]]
    edited = sum(int(result[2]) for result in results)
    if edited != expected_targets or len(audits) != expected_targets:
        raise RuntimeError(
            f"edited/audit count mismatch: edited={edited} audit={len(audits)} "
            f"expected={expected_targets}"
        )

    # Preserve the upstream model package while omitting its stale CRC list.
    for source_file in source.iterdir():
        if not source_file.is_file():
            continue
        if source_file.name == "crc32.txt" or source_file.suffix == ".safetensors":
            continue
        if source_file.name == "model.safetensors.index.json":
            continue
        shutil.copy2(source_file, output / source_file.name)
    shutil.copy2(
        source / "model.safetensors.index.json",
        output / "model.safetensors.index.json",
    )

    component_ratios = [float(entry["component_ratio"]) for entry in audits]
    signed_retentions = [
        float(entry["signed_component_retention"]) for entry in audits
    ]
    norm_ratios = [float(entry["norm_ratio"]) for entry in audits]
    relative_deltas = [float(entry["relative_delta"]) for entry in audits]
    secondary_audits = [
        entry for entry in audits if bool(entry.get("secondary_applied"))
    ]
    expected_secondary_targets = 2 * len(secondary_layers)
    if len(secondary_audits) != expected_secondary_targets:
        raise RuntimeError(
            "secondary target count mismatch: "
            f"got={len(secondary_audits)} expected={expected_secondary_targets}"
        )
    provenance = {
        "method": "soft directional weight modification",
        "source": str(source),
        "output": str(output),
        "directions": str(directions_path),
        "direction_run_id": payload.get("run_id") if isinstance(payload, dict) else None,
        "direction_sha256": sha256(directions_path),
        "source_index_sha256": sha256(source / "model.safetensors.index.json"),
        "alpha": args.alpha,
        "passes": args.passes,
        "nominal_directional_retention": retention,
        "secondary": (
            {
                "directions": str(secondary_path),
                "direction_sha256": sha256(secondary_path),
                "direction_geometry": (
                    secondary_payload.get("geometry")
                    if isinstance(secondary_payload, dict)
                    else None
                ),
                "candidate_only": (
                    secondary_payload.get("candidate_only")
                    if isinstance(secondary_payload, dict)
                    else None
                ),
                "scope": (
                    "all_transformable_layers"
                    if args.secondary_all_layers
                    else "single_layer"
                ),
                "layer": (
                    int(args.secondary_layer)
                    if args.secondary_layer is not None
                    else None
                ),
                "selected_layers": sorted(secondary_layers),
                "alpha": secondary_alpha,
                "passes": args.secondary_passes,
                "nominal_directional_retention": (
                    (1.0 - secondary_alpha) ** args.secondary_passes
                ),
                "cosine_with_primary_at_single_layer": secondary_cosine_at_layer,
                "max_abs_cosine_with_primary": secondary_cosine_max_abs,
                "edited_matrices": len(secondary_audits),
                "component_ratio_min": min(
                    float(entry["secondary_component_ratio"])
                    for entry in secondary_audits
                ),
                "component_ratio_mean": sum(
                    float(entry["secondary_component_ratio"])
                    for entry in secondary_audits
                )
                / len(secondary_audits),
                "component_ratio_max": max(
                    float(entry["secondary_component_ratio"])
                    for entry in secondary_audits
                ),
                "signed_retention_min": min(
                    float(entry["secondary_signed_component_retention"])
                    for entry in secondary_audits
                ),
                "signed_retention_mean": sum(
                    float(entry["secondary_signed_component_retention"])
                    for entry in secondary_audits
                )
                / len(secondary_audits),
                "signed_retention_max": max(
                    float(entry["secondary_signed_component_retention"])
                    for entry in secondary_audits
                ),
            }
            if secondary_bank_normalized is not None
            else None
        ),
        "skip_early": args.skip_early,
        "layers": layers,
        "hidden_size": hidden,
        "edited_matrices": edited,
        "surface_counts": {
            "full_attention_output": len(
                [layer for layer in full_attention_layers if layer >= args.skip_early]
            ),
            "linear_attention_output": len(
                [layer for layer in linear_attention_layers if layer >= args.skip_early]
            ),
            "dense_mlp_down": len(
                [layer for layer in mlp_layers if layer >= args.skip_early]
            ),
        },
        "audit": {
            "component_ratio_min": min(component_ratios),
            "component_ratio_mean": sum(component_ratios) / len(component_ratios),
            "component_ratio_max": max(component_ratios),
            "signed_retention_min": min(signed_retentions),
            "signed_retention_mean": sum(signed_retentions)
            / len(signed_retentions),
            "signed_retention_max": max(signed_retentions),
            "norm_ratio_min": min(norm_ratios),
            "norm_ratio_mean": sum(norm_ratios) / len(norm_ratios),
            "norm_ratio_max": max(norm_ratios),
            "relative_delta_min": min(relative_deltas),
            "relative_delta_mean": sum(relative_deltas) / len(relative_deltas),
            "relative_delta_max": max(relative_deltas),
        },
        "checkpoint_contains_recipe_metadata": False,
        "source_modified": False,
    }
    provenance_path = args.provenance_out
    if provenance_path is not None:
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = provenance_path.with_suffix(provenance_path.suffix + ".tmp")
        temporary.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, provenance_path)

    log(
        f"DWM_DONE output={output} edited={edited} "
        f"component_ratio_mean={provenance['audit']['component_ratio_mean']:.6f} "
        f"norm_ratio_mean={provenance['audit']['norm_ratio_mean']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
