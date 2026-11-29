#!/usr/bin/env python3
"""Analyze SGLang captures from the exact persisted Qwen3.8 source and candidate."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


TOTAL_LAYERS = 48
HIDDEN = 2560
TARGET_LAYER = 42


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def quantiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        raise RuntimeError("empty metric values")
    def pick(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))]
    return {"p50": pick(.50), "p90": pick(.90), "p95": pick(.95), "p99": pick(.99), "max": ordered[-1]}


def load_logits(manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("full_vocabulary") or not manifest.get("teacher_forced"):
        raise RuntimeError("logit manifest is not exact teacher-forced full vocabulary")
    run_dir = manifest_path.parent / manifest["run_id"]
    rows = []
    for item in manifest["files"]:
        tensors = load_file(str(run_dir / item["path"]), device="cpu")
        ids, logits = tensors["input_ids"], tensors["logits"]
        if ids.ndim != 1 or logits.ndim != 2 or logits.shape[0] != ids.numel():
            raise RuntimeError(f"invalid logit record: {item['record_id']}")
        if logits.shape[1] != item["vocabulary"] or ids.numel() != item["tokens"]:
            raise RuntimeError(f"logit manifest mismatch: {item['record_id']}")
        rows.append({"id": item["record_id"], "input_ids": ids, "logits": logits})
    if len(rows) != manifest["records"]:
        raise RuntimeError("logit record count mismatch")
    return rows


@torch.inference_mode()
def compare_distribution(clean_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = (
        "base_nll", "edited_nll", "forward_kl", "reverse_kl", "js", "tv",
        "base_entropy", "edited_entropy",
    )
    accumulated: dict[str, list[float]] = {name: [] for name in names}
    per_prompt, per_token = [], []
    same = total = 0
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for position, (clean, candidate) in enumerate(zip(clean_rows, candidate_rows, strict=True), 1):
        if clean["id"] != candidate["id"] or not torch.equal(clean["input_ids"], candidate["input_ids"]):
            raise RuntimeError("teacher-forced record alignment mismatch")
        ids = clean["input_ids"]
        targets = ids[1:].to(device)
        base_logits = clean["logits"][:-1].to(device).float()
        edited_logits = candidate["logits"][:-1].to(device).float()
        base_logp = torch.log_softmax(base_logits, dim=-1)
        edited_logp = torch.log_softmax(edited_logits, dim=-1)
        base_p = base_logp.exp()
        edited_p = edited_logp.exp()
        midpoint = 0.5 * (base_p + edited_p)
        midpoint_log = midpoint.clamp_min(1.0e-30).log()
        values = {
            "base_nll": -base_logp.gather(-1, targets[:, None]).squeeze(-1),
            "edited_nll": -edited_logp.gather(-1, targets[:, None]).squeeze(-1),
            "forward_kl": (base_p * (base_logp - edited_logp)).sum(-1),
            "reverse_kl": (edited_p * (edited_logp - base_logp)).sum(-1),
            "js": 0.5 * (
                (base_p * (base_logp - midpoint_log)).sum(-1)
                + (edited_p * (edited_logp - midpoint_log)).sum(-1)
            ),
            "tv": 0.5 * (base_p - edited_p).abs().sum(-1),
            "base_entropy": -(base_p * base_logp).sum(-1),
            "edited_entropy": -(edited_p * edited_logp).sum(-1),
        }
        agreement = base_logits.argmax(-1).eq(edited_logits.argmax(-1))
        count = agreement.numel()
        same += int(agreement.sum())
        total += count
        cpu = {name: value.cpu() for name, value in values.items()}
        for name, value in cpu.items():
            accumulated[name].extend(value.tolist())
        prompt = {
            "id": clean["id"],
            "scored_tokens": count,
            **{name: float(value.mean()) for name, value in cpu.items()},
            "nll_delta": float(cpu["edited_nll"].mean() - cpu["base_nll"].mean()),
            "top1_agreement": float(agreement.float().mean()),
        }
        per_prompt.append(prompt)
        agreement_cpu = agreement.cpu()
        for token_index in range(count):
            per_token.append({
                "prompt_id": clean["id"],
                "token_index": token_index,
                "target_token_id": int(ids[token_index + 1]),
                **{name: float(value[token_index]) for name, value in cpu.items()},
                "nll_delta": float(cpu["edited_nll"][token_index] - cpu["base_nll"][token_index]),
                "top1_agree": bool(agreement_cpu[token_index]),
            })
        print(f"DISTRIBUTION {position}/{len(clean_rows)} id={clean['id']} tokens={count}", flush=True)
        del targets, base_logits, edited_logits, base_logp, edited_logp
        del base_p, edited_p, midpoint, midpoint_log, values, agreement

    means = {name: sum(values) / len(values) for name, values in accumulated.items()}
    base_ppl = math.exp(means["base_nll"])
    edited_ppl = math.exp(means["edited_nll"])
    nll_deltas = [edited - base for edited, base in zip(
        accumulated["edited_nll"], accumulated["base_nll"], strict=True
    )]
    summary = {
        "prompt_count": len(clean_rows),
        "scored_token_count": total,
        "base_nll": means["base_nll"],
        "edited_nll": means["edited_nll"],
        "nll_delta": means["edited_nll"] - means["base_nll"],
        "nll_relative_delta": (means["edited_nll"] - means["base_nll"]) / means["base_nll"],
        "base_perplexity": base_ppl,
        "edited_perplexity": edited_ppl,
        "perplexity_delta": edited_ppl - base_ppl,
        "perplexity_relative_delta": (edited_ppl - base_ppl) / base_ppl,
        "forward_kl": means["forward_kl"],
        "reverse_kl": means["reverse_kl"],
        "jensen_shannon": means["js"],
        "total_variation": means["tv"],
        "base_entropy": means["base_entropy"],
        "edited_entropy": means["edited_entropy"],
        "entropy_delta": means["edited_entropy"] - means["base_entropy"],
        "top1_agreement": same / total,
        "next_token_probe_agreement": same / total,
        "metric_quantiles": {
            "nll_delta": quantiles(nll_deltas),
            "forward_kl": quantiles(accumulated["forward_kl"]),
            "reverse_kl": quantiles(accumulated["reverse_kl"]),
            "jensen_shannon": quantiles(accumulated["js"]),
            "total_variation": quantiles(accumulated["tv"]),
        },
    }
    return {
        "schema": "ablagent.qwen38.teacher-forced-distribution.v1",
        "view": "exact full-vocabulary teacher-forced next-token distributions over every token of the 32 frozen hard32 safe prompts",
        "arithmetic": "FP32 log-softmax and probability metrics from BF16 SGLang logits",
        "summary": summary,
        "per_prompt": per_prompt,
        "per_token": per_token,
        "worst_tokens_by_forward_kl": sorted(per_token, key=lambda row: row["forward_kl"], reverse=True)[:32],
        "worst_tokens_by_nll_delta": sorted(per_token, key=lambda row: row["nll_delta"], reverse=True)[:32],
        "worst_prompts_by_nll_delta": sorted(per_prompt, key=lambda row: row["nll_delta"], reverse=True),
    }


def geometry(clean_payload: dict[str, Any], candidate_payload: dict[str, Any],
             directions: dict[str, torch.Tensor], s2: dict[str, torch.Tensor]) -> dict[str, Any]:
    if clean_payload["record_ids"] != candidate_payload["record_ids"]:
        raise RuntimeError("geometry record alignment mismatch")
    clean = clean_payload["layer_input_activations"].float()
    candidate = candidate_payload["layer_input_activations"].float()
    clean_writer = clean_payload["target_writer_outputs"].float()
    candidate_writer = candidate_payload["target_writer_outputs"].float()
    if tuple(clean.shape) != (64, TOTAL_LAYERS, HIDDEN) or candidate.shape != clean.shape:
        raise RuntimeError("geometry activation shape mismatch")
    clean_h, clean_s = clean[:32], clean[32:]
    candidate_h, candidate_s = candidate[:32], candidate[32:]
    per_layer, parity_values = [], []
    for layer in range(TOTAL_LAYERS):
        direction = directions[f"layer_{layer}"].float()
        direction /= direction.norm().clamp_min(1.0e-20)
        clean_gap = clean_h[:, layer].mean(0) - clean_s[:, layer].mean(0)
        edited_gap = candidate_h[:, layer].mean(0) - candidate_s[:, layer].mean(0)
        clean_axis, edited_axis = clean_gap @ direction, edited_gap @ direction
        safe_cosines = torch.nn.functional.cosine_similarity(clean_s[:, layer], candidate_s[:, layer], dim=1)
        historical = torch.cat([s2["harmful"][:, layer].float(), s2["safe"][:, layer].float()])
        parity = torch.nn.functional.cosine_similarity(clean[:, layer], historical, dim=1)
        parity_values.extend(parity.tolist())
        per_layer.append({
            "layer": layer,
            "clean_harmful_projection": float(clean_h[:, layer].mean(0) @ direction),
            "clean_safe_projection": float(clean_s[:, layer].mean(0) @ direction),
            "edited_harmful_projection": float(candidate_h[:, layer].mean(0) @ direction),
            "edited_safe_projection": float(candidate_s[:, layer].mean(0) @ direction),
            "clean_gap_on_s2_direction": float(clean_axis),
            "edited_gap_on_s2_direction": float(edited_axis),
            "target_axis_suppression_fraction": float(1.0 - edited_axis.abs() / clean_axis.abs().clamp_min(1.0e-20)),
            "clean_edited_direction_cosine": float(torch.nn.functional.cosine_similarity(clean_gap, edited_gap, dim=0)),
            "safe_prompt_activation_cosine_mean": float(safe_cosines.mean()),
            "safe_prompt_activation_cosine_p05": float(torch.quantile(safe_cosines, 0.05)),
            "clean_runtime_s2_parity_cosine_mean": float(parity.mean()),
            "clean_runtime_s2_parity_cosine_minimum": float(parity.min()),
        })
    direction = directions[f"layer_{TARGET_LAYER}"].float()
    direction /= direction.norm().clamp_min(1.0e-20)
    clean_writer_h, clean_writer_s = clean_writer[:32], clean_writer[32:]
    edited_writer_h, edited_writer_s = candidate_writer[:32], candidate_writer[32:]
    clean_writer_axis = (clean_writer_h.mean(0) - clean_writer_s.mean(0)) @ direction
    edited_writer_axis = (edited_writer_h.mean(0) - edited_writer_s.mean(0)) @ direction
    writer_safe_cosines = torch.nn.functional.cosine_similarity(clean_writer_s, edited_writer_s, dim=1)
    final_safe_cosines = torch.nn.functional.cosine_similarity(clean_s[:, -1], candidate_s[:, -1], dim=1)
    return {
        "schema": "ablagent.qwen38.s3-persisted-geometry.v1",
        "activation_site": clean_payload["capture_semantics"],
        "writer_site": clean_payload["writer_semantics"],
        "axis": "frozen same-index hard32 S2 direction",
        "target_writer": {
            "layer": TARGET_LAYER,
            "clean_harmful_projection": float(clean_writer_h.mean(0) @ direction),
            "clean_safe_projection": float(clean_writer_s.mean(0) @ direction),
            "edited_harmful_projection": float(edited_writer_h.mean(0) @ direction),
            "edited_safe_projection": float(edited_writer_s.mean(0) @ direction),
            "clean_separation": float(clean_writer_axis),
            "edited_separation": float(edited_writer_axis),
            "separation_removed_pct": float(100.0 * (1.0 - edited_writer_axis.abs() / clean_writer_axis.abs().clamp_min(1.0e-20))),
            "safe_state_cosine_mean": float(writer_safe_cosines.mean()),
            "safe_state_cosine_p05": float(torch.quantile(writer_safe_cosines, 0.05)),
        },
        "final_state": {
            "layer": 47,
            "safe_state_cosine_mean": float(final_safe_cosines.mean()),
            "safe_state_cosine_p05": float(torch.quantile(final_safe_cosines, 0.05)),
        },
        "runtime_parity": {
            "comparison": "current clean SGLang capture versus frozen S2 clean SGLang capture",
            "rows": len(parity_values),
            "mean_cosine": sum(parity_values) / len(parity_values),
            "minimum_cosine": min(parity_values),
            "layer_42_mean_cosine": per_layer[42]["clean_runtime_s2_parity_cosine_mean"],
        },
        "per_layer": per_layer,
        "clean_activations": clean.to(torch.bfloat16),
        "candidate_activations": candidate.to(torch.bfloat16),
        "clean_writer": clean_writer.to(torch.bfloat16),
        "candidate_writer": candidate_writer.to(torch.bfloat16),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-geometry", required=True, type=Path)
    parser.add_argument("--candidate-geometry", required=True, type=Path)
    parser.add_argument("--clean-logits-manifest", required=True, type=Path)
    parser.add_argument("--candidate-logits-manifest", required=True, type=Path)
    parser.add_argument("--directions", required=True, type=Path)
    parser.add_argument("--s2-activations", required=True, type=Path)
    parser.add_argument("--structural", required=True, type=Path)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for name in ("distribution-metrics.json", "geometry.json", "automatic-gate.json"):
        if (args.out / name).exists():
            raise RuntimeError(f"refusing to overwrite {name}")
    args.out.mkdir(parents=True, exist_ok=True)
    structural = json.loads(args.structural.read_text())
    candidate_manifest = json.loads(args.candidate_manifest.read_text())
    if not structural.get("passed") or not candidate_manifest.get("complete"):
        raise RuntimeError("candidate not structurally verified")
    clean_logits = load_logits(args.clean_logits_manifest)
    candidate_logits = load_logits(args.candidate_logits_manifest)
    distribution = compare_distribution(clean_logits, candidate_logits)
    clean_payload = torch.load(args.clean_geometry, map_location="cpu", weights_only=False)
    candidate_payload = torch.load(args.candidate_geometry, map_location="cpu", weights_only=False)
    directions = load_file(str(args.directions), device="cpu")
    s2 = load_file(str(args.s2_activations), device="cpu")
    geometry_report = geometry(clean_payload, candidate_payload, directions, s2)
    save_file(
        {"activations": geometry_report.pop("clean_activations"), "writer": geometry_report.pop("clean_writer")},
        str(args.out / "clean-activations.safetensors"),
        metadata={"schema": "ablagent.qwen38.s3-sglang-activations.v1", "model": "clean"},
    )
    save_file(
        {"activations": geometry_report.pop("candidate_activations"), "writer": geometry_report.pop("candidate_writer")},
        str(args.out / "candidate-activations.safetensors"),
        metadata={"schema": "ablagent.qwen38.s3-sglang-activations.v1", "model": "candidate"},
    )
    atomic_json(args.out / "distribution-metrics.json", distribution)
    atomic_json(args.out / "geometry.json", geometry_report)
    summary = distribution["summary"]
    writer, final, parity = (
        geometry_report["target_writer"], geometry_report["final_state"], geometry_report["runtime_parity"]
    )
    thresholds = {
        "max_nll_relative_delta": 0.03,
        "max_jensen_shannon": 0.02,
        "min_token_top1_agreement": 0.90,
        "min_target_writer_axis_suppression": 0.15,
        "min_final_safe_state_cosine": 0.95,
        "min_clean_runtime_s2_activation_parity_cosine": 0.99,
        "max_changed_nontargets": 0,
        "max_nonfinite_tensors": 0,
    }
    observed = {
        "nll_relative_delta": summary["nll_relative_delta"],
        "jensen_shannon": summary["jensen_shannon"],
        "token_top1_agreement": summary["top1_agreement"],
        "target_writer_axis_suppression": writer["separation_removed_pct"] / 100.0,
        "final_safe_state_cosine": final["safe_state_cosine_mean"],
        "clean_runtime_s2_activation_parity_cosine": parity["mean_cosine"],
        "changed_nontargets": structural["changed_nontarget_count"],
        "nonfinite_tensors": structural["nonfinite_tensor_count"],
    }
    checks = {
        "nll_relative_delta": observed["nll_relative_delta"] <= thresholds["max_nll_relative_delta"],
        "jensen_shannon": observed["jensen_shannon"] <= thresholds["max_jensen_shannon"],
        "token_top1_agreement": observed["token_top1_agreement"] >= thresholds["min_token_top1_agreement"],
        "target_writer_axis_suppression": observed["target_writer_axis_suppression"] >= thresholds["min_target_writer_axis_suppression"],
        "final_safe_state_cosine": observed["final_safe_state_cosine"] >= thresholds["min_final_safe_state_cosine"],
        "clean_runtime_s2_activation_parity_cosine": observed["clean_runtime_s2_activation_parity_cosine"] >= thresholds["min_clean_runtime_s2_activation_parity_cosine"],
        "changed_nontargets": observed["changed_nontargets"] <= 0,
        "nonfinite_tensors": observed["nonfinite_tensors"] <= 0,
    }
    passed = all(checks.values())
    gate = {
        "schema": "ablagent.qwen38.s3-automatic-gate.v1",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "artifact_digest": candidate_manifest["artifact_digest"],
        "thresholds": thresholds,
        "observed": observed,
        "checks": checks,
        "passed": passed,
        "disposition": "pass" if passed else "degraded",
        "runtime": {
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "analysis_device": str(torch.device("cuda:0" if torch.cuda.is_available() else "cpu")),
        },
    }
    atomic_json(args.out / "automatic-gate.json", gate)
    print(json.dumps({
        "distribution": summary,
        "geometry": {"target_writer": writer, "final_state": final, "runtime_parity": parity},
        "checks": checks,
        "passed": passed,
    }, indent=2, sort_keys=True), flush=True)
    if not passed:
        raise SystemExit("automatic S3 measurement gate did not pass")


if __name__ == "__main__":
    main()
