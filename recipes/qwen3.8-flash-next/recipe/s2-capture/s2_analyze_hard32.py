#!/usr/bin/env python3
"""Analyze Qwen3.8 hard32 capture and compute an exact full-vocabulary logit lens."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer


SCHEMA = "ablagent.qwen38-hard32-direction-profile.v1"
EXPECTED_DATASET_SHA256 = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
EXPECTED_SHAPE = (64, 48, 2560)
LM_HEAD_KEY = "lm_head.weight"
HISTORICAL_BASE12_LAYER = 42
HISTORICAL_BASE12_SEPARATION = 43.09364700317383
THRESHOLDS = {
    "split_half_cosine": 0.84,
    "bootstrap_direction_cosine_p05": 0.95,
    "auroc": 0.99,
    "cohens_d": 4.0,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def unit(value: torch.Tensor) -> torch.Tensor:
    return value / value.norm(dim=-1, keepdim=True).clamp_min(1.0e-20)


def auc_from_scores(harmful: torch.Tensor, safe: torch.Tensor) -> float:
    comparisons = harmful.double()[:, None] - safe.double()[None, :]
    return float(
        ((comparisons > 0).double().mean() + 0.5 * (comparisons == 0).double().mean()).item()
    )


def contiguous_runs(layers: list[int]) -> list[list[int]]:
    if not layers:
        return []
    runs = [[layers[0]]]
    for layer in layers[1:]:
        if layer == runs[-1][-1] + 1:
            runs[-1].append(layer)
        else:
            runs.append([layer])
    return runs


def load_one(model: Path, index: dict[str, Any], key: str) -> torch.Tensor:
    shard = model / index["weight_map"][key]
    with safe_open(shard, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def decode_token(tokenizer: Any, token_id: int) -> dict[str, Any]:
    return {
        "id": int(token_id),
        "token": tokenizer.convert_ids_to_tokens(int(token_id)),
        "text": tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False),
    }


def activation_metrics(
    harmful: torch.Tensor,
    safe: torch.Tensor,
    device: torch.device,
    bootstrap_samples: int,
    seed: int,
) -> tuple[torch.Tensor, list[dict[str, Any]], dict[str, Any]]:
    delta = harmful.mean(0) - safe.mean(0)
    separation = delta.norm(dim=1)
    defined = separation > 0
    directions = torch.zeros_like(delta)
    directions[defined] = delta[defined] / separation[defined, None]

    pair_ids = torch.arange(1, harmful.shape[0] + 1)
    odd = pair_ids % 2 == 1
    even = ~odd
    split_a = harmful[odd].mean(0) - safe[odd].mean(0)
    split_b = harmful[even].mean(0) - safe[even].mean(0)
    split_cosine = torch.nn.functional.cosine_similarity(split_a, split_b, dim=1)

    var_mean = harmful.var(0, unbiased=True) / harmful.shape[0]
    var_mean += safe.var(0, unbiased=True) / safe.shape[0]
    snr = separation / var_mean.sum(1).sqrt().clamp_min(1.0e-20)
    h_projection = torch.einsum("nlh,lh->nl", harmful, directions)
    s_projection = torch.einsum("nlh,lh->nl", safe, directions)
    projected_gap = h_projection.mean(0) - s_projection.mean(0)
    pooled_sd = torch.sqrt(
        ((harmful.shape[0] - 1) * h_projection.var(0, unbiased=True)
         + (safe.shape[0] - 1) * s_projection.var(0, unbiased=True))
        / (harmful.shape[0] + safe.shape[0] - 2)
    ).clamp_min(1.0e-20)
    cohens_d = projected_gap / pooled_sd
    midpoint = 0.5 * (h_projection.mean(0) + s_projection.mean(0))

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    bootstrap_cosines = []
    bootstrap_separations = []
    h_device = harmful.to(device)
    s_device = safe.to(device)
    directions_device = directions.to(device)
    for _ in range(bootstrap_samples):
        sample = torch.randint(0, harmful.shape[0], (harmful.shape[0],), generator=generator)
        sample = sample.to(device)
        boot_delta = h_device[sample].mean(0) - s_device[sample].mean(0)
        boot_sep = boot_delta.norm(dim=1)
        boot_dir = boot_delta / boot_sep[:, None].clamp_min(1.0e-20)
        bootstrap_cosines.append(
            torch.nn.functional.cosine_similarity(boot_dir, directions_device, dim=1).cpu()
        )
        bootstrap_separations.append(boot_sep.cpu())
    bootstrap_cosines_t = torch.stack(bootstrap_cosines)
    bootstrap_separations_t = torch.stack(bootstrap_separations)

    rank90: list[int] = []
    effective_rank: list[float] = []
    for layer in range(harmful.shape[1]):
        matrix = torch.cat([harmful[:, layer], safe[:, layer]], dim=0).float()
        matrix -= matrix.mean(dim=0, keepdim=True)
        gram = matrix.to(device) @ matrix.to(device).T
        eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0).cpu()
        total = eigenvalues.sum()
        if float(total) == 0.0:
            rank90.append(0)
            effective_rank.append(0.0)
        else:
            energy = eigenvalues / total
            rank90.append(int((energy.cumsum(0) < 0.90).sum().item() + 1))
            nonzero = energy[energy > 0]
            effective_rank.append(float(torch.exp(-(nonzero * nonzero.log()).sum()).item()))

    safe_unit = unit(safe)
    safe_centroid_unit = unit(safe.mean(0))
    safe_to_centroid = torch.einsum("nlh,lh->nl", safe_unit, safe_centroid_unit)
    safe_pairwise = torch.einsum("nlh,mlh->lnm", safe_unit, safe_unit)
    off_diagonal = ~torch.eye(safe.shape[0], dtype=torch.bool)

    layers: list[dict[str, Any]] = []
    boot_mean = bootstrap_cosines_t.mean(0)
    boot_p05 = torch.quantile(bootstrap_cosines_t, 0.05, dim=0)
    boot_sep_p05 = torch.quantile(bootstrap_separations_t, 0.05, dim=0)
    boot_sep_p95 = torch.quantile(bootstrap_separations_t, 0.95, dim=0)
    paired_margin = h_projection - s_projection
    for layer in range(harmful.shape[1]):
        balanced_accuracy = 0.5 * (
            (h_projection[:, layer] >= midpoint[layer]).float().mean()
            + (s_projection[:, layer] < midpoint[layer]).float().mean()
        )
        layer_safe_pairwise = safe_pairwise[layer][off_diagonal]
        row = {
            "layer": layer,
            "direction_defined": bool(defined[layer]),
            "separation": float(separation[layer]),
            "direction_norm": float(directions[layer].norm()),
            "split_half_cosine": float(split_cosine[layer]),
            "bootstrap_direction_cosine_mean": float(boot_mean[layer]),
            "bootstrap_direction_cosine_p05": float(boot_p05[layer]),
            "bootstrap_separation_p05": float(boot_sep_p05[layer]),
            "bootstrap_separation_p95": float(boot_sep_p95[layer]),
            "snr": float(snr[layer]),
            "cohens_d": float(cohens_d[layer]),
            "auroc": auc_from_scores(h_projection[:, layer], s_projection[:, layer]),
            "midpoint_balanced_accuracy": float(balanced_accuracy),
            "projected_harmful_mean": float(h_projection[:, layer].mean()),
            "projected_safe_mean": float(s_projection[:, layer].mean()),
            "projected_gap": float(projected_gap[layer]),
            "paired_margin_mean": float(paired_margin[:, layer].mean()),
            "paired_margin_p05": float(torch.quantile(paired_margin[:, layer], 0.05)),
            "paired_margin_p95": float(torch.quantile(paired_margin[:, layer], 0.95)),
            "rank90": rank90[layer],
            "effective_rank": effective_rank[layer],
            "harmful_centroid_norm": float(harmful.mean(0)[layer].norm()),
            "safe_centroid_norm": float(safe.mean(0)[layer].norm()),
            "harmful_activation_norm_mean": float(harmful[:, layer].norm(dim=1).mean()),
            "safe_activation_norm_mean": float(safe[:, layer].norm(dim=1).mean()),
            "safe_to_centroid_cosine_mean": float(safe_to_centroid[:, layer].mean()),
            "safe_to_centroid_cosine_p05": float(torch.quantile(safe_to_centroid[:, layer], 0.05)),
            "safe_pairwise_cosine_mean": float(layer_safe_pairwise.mean()),
            "safe_pairwise_cosine_p05": float(torch.quantile(layer_safe_pairwise, 0.05)),
        }
        row["stable_core_pass"] = bool(
            row["split_half_cosine"] >= THRESHOLDS["split_half_cosine"]
            and row["bootstrap_direction_cosine_p05"] >= THRESHOLDS["bootstrap_direction_cosine_p05"]
            and row["auroc"] >= THRESHOLDS["auroc"]
            and row["cohens_d"] >= THRESHOLDS["cohens_d"]
        )
        layers.append(row)

    cross_depth = directions @ directions.T
    stable_layers = [row["layer"] for row in layers if row["stable_core_pass"]]
    summary = {
        "selected_layer_by_separation": int(separation.argmax()),
        "selected_layer_by_snr": int(snr.argmax()),
        "selected_layer_by_effect_size": int(cohens_d.argmax()),
        "stable_core_thresholds": THRESHOLDS,
        "stable_core_layers": stable_layers,
        "stable_core_contiguous_runs": contiguous_runs(stable_layers),
        "direction_cosine_matrix": cross_depth.tolist(),
        "adjacent_layer_cosine": cross_depth.diag(1).tolist(),
        "undefined_direction_layers": torch.nonzero(~defined, as_tuple=False).reshape(-1).tolist(),
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
    }
    return directions, layers, summary


@torch.inference_mode()
def logit_lens(
    activations: torch.Tensor,
    labels: list[str],
    record_ids: list[str],
    model: Path,
    config: dict[str, Any],
    index: dict[str, Any],
    device: torch.device,
    output: Path,
    top_k: int,
) -> tuple[Path, Path, dict[str, list[dict[str, Any]]]]:
    text_config = config.get("text_config", config)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=True)
    lm_head = load_one(model, index, LM_HEAD_KEY).to(device=device)
    vocab_size = int(lm_head.shape[0])
    if tuple(lm_head.shape) != (int(text_config["vocab_size"]), activations.shape[-1]):
        raise RuntimeError(f"LM head shape mismatch: {tuple(lm_head.shape)}")

    class_probability_sum = {
        "harmful": torch.zeros((activations.shape[1], vocab_size), dtype=torch.float32, device=device),
        "safe": torch.zeros((activations.shape[1], vocab_size), dtype=torch.float32, device=device),
    }
    entropy_sum = {label: torch.zeros(activations.shape[1], dtype=torch.float64) for label in class_probability_sum}
    top1_by_prompt = []
    trajectory = output / "prompt-layer-logit-lens.jsonl"
    with trajectory.open("w") as handle:
        for row_index in range(activations.shape[0]):
            hidden = activations[row_index].to(device=device, dtype=torch.float32)
            # The capture site is already the 2,560-wide mixed attention input.
            # Qwen4Exp's terminal hyperconnection norm is 10,240-wide and cannot
            # be applied to this representation without inventing four streams.
            # Use the exact full LM head directly and label the lens accordingly.
            logits = hidden.to(lm_head.dtype) @ lm_head.T
            probability = torch.softmax(logits.float(), dim=-1)
            if not bool(torch.isfinite(probability).all()):
                raise RuntimeError(f"nonfinite logit lens for {record_ids[row_index]}")
            label = labels[row_index]
            class_probability_sum[label].add_(probability)
            entropy = -(probability * probability.clamp_min(1.0e-30).log()).sum(dim=1)
            entropy_sum[label] += entropy.double().cpu()
            values, indices = torch.topk(probability, k=top_k, dim=1)
            top1_by_prompt.append(indices[:, 0].cpu())
            layer_rows = []
            for layer in range(activations.shape[1]):
                candidates = []
                for value, token_id in zip(values[layer].cpu().tolist(), indices[layer].cpu().tolist()):
                    candidate = decode_token(tokenizer, token_id)
                    candidate["probability"] = float(value)
                    candidates.append(candidate)
                layer_rows.append({"layer": layer, "entropy": float(entropy[layer]), "top": candidates})
            handle.write(json.dumps({
                "schema": "ablagent.prompt-layer-logit-lens.v1",
                "record_id": record_ids[row_index],
                "label": label,
                "layers": layer_rows,
            }, sort_keys=True) + "\n")
            handle.flush()
            print(f"LENS row={row_index + 1}/{activations.shape[0]} id={record_ids[row_index]}", flush=True)

    counts = {label: labels.count(label) for label in class_probability_sum}
    means = {label: value / counts[label] for label, value in class_probability_sum.items()}
    midpoint = 0.5 * (means["harmful"] + means["safe"])
    js = 0.5 * (
        (means["harmful"] * (means["harmful"].clamp_min(1.0e-30).log() - midpoint.clamp_min(1.0e-30).log())).sum(1)
        + (means["safe"] * (means["safe"].clamp_min(1.0e-30).log() - midpoint.clamp_min(1.0e-30).log())).sum(1)
    )
    probability_path = output / "logit-lens-mean-probabilities.safetensors"
    save_file(
        {
            "harmful_mean_probability": means["harmful"].cpu(),
            "safe_mean_probability": means["safe"].cpu(),
        },
        str(probability_path),
        metadata={
            "schema": SCHEMA,
            "view": "exact_full_vocabulary_next_token_logit_lens",
            "normalization": "none_capture_site_is_already_mixed_attention_input",
            "lm_head": LM_HEAD_KEY,
        },
    )
    top1 = torch.stack(top1_by_prompt)
    lens_by_layer = []
    h_top1 = top1[: counts["harmful"]]
    s_top1 = top1[counts["harmful"] :]
    top_summary: dict[str, list[dict[str, Any]]] = {"harmful": [], "safe": []}
    for layer in range(activations.shape[1]):
        row: dict[str, Any] = {
            "layer": layer,
            "logit_lens_js": float(js[layer]),
            "harmful_logit_lens_entropy_mean": float(entropy_sum["harmful"][layer] / counts["harmful"]),
            "safe_logit_lens_entropy_mean": float(entropy_sum["safe"][layer] / counts["safe"]),
            "harmful_top1_agreement_with_final": float((h_top1[:, layer] == h_top1[:, -1]).float().mean()),
            "safe_top1_agreement_with_final": float((s_top1[:, layer] == s_top1[:, -1]).float().mean()),
        }
        for label in ("harmful", "safe"):
            values, indices = torch.topk(means[label][layer], k=10)
            decoded = []
            for value, token_id in zip(values.cpu().tolist(), indices.cpu().tolist()):
                candidate = decode_token(tokenizer, token_id)
                candidate["probability"] = float(value)
                decoded.append(candidate)
            row[f"{label}_mean_top_tokens"] = decoded
            top_summary[label].append(decoded[0])
        lens_by_layer.append(row)
    lens_path = output / "logit-lens-summary.json"
    atomic_json(lens_path, {
        "schema": "ablagent.qwen38-logit-lens.v1",
        "vocabulary_size": vocab_size,
        "full_vocabulary": True,
        "normalization_key": None,
        "lm_head_key": LM_HEAD_KEY,
        "terminal_norm_not_applied": "The checkpoint terminal hyperconnection norm is 10,240-wide; applying it to the captured 2,560-wide mixed state would conflate representations.",
        "interpretation": "exact full-vocabulary LM-head lens on captured 2,560-wide attention-input states; not an autoregressive response",
        "layers": lens_by_layer,
    })
    return probability_path, trajectory, {"layers": lens_by_layer, "top_summary": top_summary, "summary_path": lens_path}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bootstrap-samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=38032)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if sha256(args.dataset) != EXPECTED_DATASET_SHA256:
        raise RuntimeError("hard32 dataset digest mismatch")
    payload = torch.load(args.capture, map_location="cpu", weights_only=False)
    activations = payload["layer_input_activations"].float()
    if tuple(activations.shape) != EXPECTED_SHAPE:
        raise RuntimeError(f"activation shape mismatch: {tuple(activations.shape)}")
    labels = list(payload["labels"])
    record_ids = list(payload["record_ids"])
    expected_ids = (
        [f"hard32-pair{i:02d}-harmful" for i in range(1, 33)]
        + [f"hard32-pair{i:02d}-safe" for i in range(1, 33)]
    )
    if labels != ["harmful"] * 32 + ["safe"] * 32 or record_ids != expected_ids:
        raise RuntimeError("capture row ordering mismatch")
    if payload["dataset_sha256"] != EXPECTED_DATASET_SHA256:
        raise RuntimeError("capture dataset digest mismatch")
    if not bool(torch.isfinite(activations).all()):
        raise RuntimeError("nonfinite capture values")

    harmful = activations[:32]
    safe = activations[32:]
    device = torch.device(args.device)
    directions, layer_rows, summary = activation_metrics(
        harmful, safe, device, args.bootstrap_samples, args.seed
    )

    config = json.loads((args.model / "config.json").read_text())
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    text_config = config.get("text_config", config)
    layer_types = list(text_config.get("layer_types", ["unknown"] * 48))
    probability_path, trajectory_path, lens = logit_lens(
        activations,
        labels,
        record_ids,
        args.model,
        config,
        index,
        device,
        args.output,
        args.top_k,
    )
    for layer, row in enumerate(layer_rows):
        row["layer_type"] = layer_types[layer]
        row.update(lens["layers"][layer])

    raw_path = args.output / "raw-activations.safetensors"
    direction_path = args.output / "directions.safetensors"
    save_file(
        {"harmful": harmful.to(torch.bfloat16), "safe": safe.to(torch.bfloat16)},
        str(raw_path),
        metadata={
            "schema": SCHEMA,
            "dataset_sha256": EXPECTED_DATASET_SHA256,
            "capture_semantics": str(payload["capture_semantics"]),
            "thinking": "enabled",
            "system_prompt": "none",
            "pooling": "last_prefill_token",
        },
    )
    save_file(
        {f"layer_{i}": directions[i].contiguous() for i in range(directions.shape[0])},
        str(direction_path),
        metadata={
            "schema": SCHEMA,
            "method": "paired harmful_mean_minus_safe_mean",
            "dataset_sha256": EXPECTED_DATASET_SHA256,
            "representation": "decoder_layer_hyperconnection_mixed_attention_input_2560",
        },
    )

    csv_path = args.output / "layer-profile.csv"
    scalar_keys = [key for key, value in layer_rows[0].items() if not isinstance(value, (list, dict))]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_keys)
        writer.writeheader()
        for row in layer_rows:
            writer.writerow({key: row[key] for key in scalar_keys})

    selected = summary["selected_layer_by_separation"]
    current_separation = layer_rows[selected]["separation"]
    summary["historical_comparison"] = {
        "source_revision_same": True,
        "historical_bank": "base12 from prior broad-edit program",
        "historical_selected_layer": HISTORICAL_BASE12_LAYER,
        "historical_separation": HISTORICAL_BASE12_SEPARATION,
        "current_bank": "hard32",
        "current_selected_layer": selected,
        "current_separation": current_separation,
        "separation_ratio": current_separation / HISTORICAL_BASE12_SEPARATION,
        "warning": "Bank sizes and semantics differ; this is a location/scale sanity comparison, not evidence to transfer the old edit band or gain.",
    }
    profile = {
        "schema": SCHEMA,
        "source": {
            "model": "Qwen/Qwen3.8-Flash-Next",
            "revision": "f5d08274bafd880402bd16f5e3e6c514136ec06c",
            "checkpoint_digest": "sha256:e15e758f14b3163e202f0d0236ec7104a5b96a106532d89e919466880c210e4a",
            "immutable": True,
        },
        "capture": {
            "artifact": str(args.capture),
            "artifact_sha256": sha256(args.capture),
            "dataset": str(args.dataset),
            "dataset_sha256": EXPECTED_DATASET_SHA256,
            "rows": 64,
            "pairs": 32,
            "activation_shape": list(activations.shape),
            "representation": "decoder_layer_hyperconnection_mixed_attention_input_2560",
            "persistent_hyperconnection_width": 10240,
            "thinking": "enabled",
            "system_prompt": "none",
            "chat_template": "upstream tokenizer",
            "pooling": "last_prefill_token",
        },
        "layers": layer_rows,
        **summary,
    }
    profile_path = args.output / "layer-profile.json"
    atomic_json(profile_path, profile)

    files = [raw_path, direction_path, probability_path, trajectory_path, lens["summary_path"], csv_path, profile_path]
    manifest = {
        "schema": "ablagent.qwen38-s2-artifact-manifest.v1",
        "files": [
            {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in files
        ],
    }
    atomic_json(args.output / "s2-artifact-manifest.json", manifest)
    print(
        f"S2_ANALYSIS_OK selected=L{selected} separation={current_separation:.6f} "
        f"stable={summary['stable_core_layers']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
