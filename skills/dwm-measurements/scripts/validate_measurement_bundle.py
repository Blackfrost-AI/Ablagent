#!/usr/bin/env python3
"""Fail-closed validator for a normalized Ablagent DWM measurement bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

REQUIRED_TOP = {
    "schema_version",
    "run_id",
    "status",
    "timestamps",
    "hardware",
    "model",
    "intervention",
    "prompt_conditions",
    "direction_capture",
    "structural",
    "distribution",
    "geometry",
    "gates",
    "serving",
    "artifacts",
    "not_measured",
}

REQUIRED_ROLES = {
    "build_record",
    "build_log",
    "apply_script",
    "direction",
    "direction_report",
    "pair_bank",
    "prompt_provenance",
    "structural_metrics",
    "structural_script",
    "distribution_metrics",
    "surgical_metrics",
    "measurement_script",
}

VALID_STATUS = {
    "measurement_incomplete",
    "measurement_complete_behavior_pending",
    "hitl_active",
    "rejected",
    "superseded",
}

SCHEMA_VERSION = "blackfrost-dwm-measurements/1.0"
VALID_AUTOMATIC_DISPOSITIONS = {"pass", "degraded", "fail", "pending"}
VALID_OPERATOR_DISPOSITIONS = {"pending", "hitl_active", "rejected"}


def reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number is forbidden: {value}")


def unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, child in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = child
    return value


def sha256_string(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    # Python accepts microseconds but not arbitrary nanosecond precision.
    if "." in normalized:
        head, tail = normalized.split(".", 1)
        zone_at = next((i for i, char in enumerate(tail) if char in "+-"), len(tail))
        fraction, zone = tail[:zone_at], tail[zone_at:]
        normalized = f"{head}.{fraction[:6]}{zone}"
    try:
        parsed = datetime.fromisoformat(normalized)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed
    except ValueError:
        return None


def canonical_operator_disposition(value: Any) -> str | None:
    if value in VALID_OPERATOR_DISPOSITIONS:
        return str(value)
    if isinstance(value, str):
        lowered = value.lower()
        # Compatibility for existing 1.0 pending/HITL/rejected wording.
        if "active" in lowered and "hitl" in lowered:
            return "hitl_active"
        if "pending" in lowered:
            return "pending"
        if "reject" in lowered:
            return "rejected"
    return None


def artifact_identity(path: Path, *, root: Path) -> tuple[int, str]:
    """Hash one contained regular file without following links or accepting races."""

    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise ValueError("artifact escapes bundle") from exc
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        info = os.lstat(cursor)
        if stat.S_ISLNK(info.st_mode):
            raise ValueError("artifact path contains a symlink")
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    hasher = hashlib.sha256()
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("artifact is not a regular file")
        if before.st_nlink != 1:
            raise ValueError("artifact hardlink count must be one")
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    if tuple(getattr(before, field) for field in stable_fields) != tuple(
        getattr(after, field) for field in stable_fields
    ):
        raise ValueError("artifact changed while being hashed")
    return after.st_size, hasher.hexdigest()


def lookup(doc: dict[str, Any], dotted: str, errors: list[str]) -> Any:
    value: Any = doc
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            errors.append(f"missing required field: {dotted}")
            return None
        value = value[part]
    if value is None:
        errors.append(f"null required field: {dotted}")
    return value


def finite_number(doc: dict[str, Any], dotted: str, errors: list[str]) -> float | None:
    value = lookup(doc, dotted, errors)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"not numeric: {dotted}")
        return None
    result = float(value)
    if not math.isfinite(result):
        errors.append(f"not finite: {dotted}")
        return None
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path, help="run directory or measurement-manifest.json")
    args = parser.parse_args()

    manifest = args.bundle
    if manifest.is_dir():
        manifest = manifest / "measurement-manifest.json"
    root = manifest.parent.resolve()
    errors: list[str] = []

    try:
        doc = json.loads(
            manifest.read_text(),
            object_pairs_hook=unique_json_pairs,
            parse_constant=reject_json_constant,
        )
    except Exception as exc:
        print(f"FAIL: cannot read manifest: {exc}")
        return 1

    if not isinstance(doc, dict):
        print("FAIL: manifest root must be an object")
        return 1

    missing_top = sorted(REQUIRED_TOP - set(doc))
    errors.extend(f"missing top-level section: {name}" for name in missing_top)
    if doc.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"invalid schema_version: {doc.get('schema_version')!r}; expected {SCHEMA_VERSION!r}"
        )
    if not isinstance(doc.get("run_id"), str) or not doc.get("run_id", "").strip():
        errors.append("run_id must be a non-empty string")
    if doc.get("status") not in VALID_STATUS:
        errors.append(f"invalid status: {doc.get('status')!r}")
    if doc.get("status") == "measurement_incomplete":
        errors.append("bundle status is measurement_incomplete")

    timestamps = doc.get("timestamps")
    if not isinstance(timestamps, dict) or not timestamps:
        errors.append("timestamps must be a non-empty object")
    else:
        parsed_times: dict[str, datetime] = {}
        for key, value in timestamps.items():
            parsed = parse_timestamp(value)
            if parsed is None:
                errors.append(f"timestamps.{key} must be an ISO-8601 timestamp")
            else:
                parsed_times[str(key)] = parsed
        started = parsed_times.get("build_started_utc")
        completed = parsed_times.get("build_completed_utc")
        if started is None or completed is None:
            errors.append("timestamps must include build_started_utc and build_completed_utc")
        elif completed < started:
            errors.append("build_completed_utc predates build_started_utc")

    hardware = doc.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("hardware must be an object")
    else:
        for field in ("host_label", "gpu"):
            if not isinstance(hardware.get(field), str) or not hardware.get(field, "").strip():
                errors.append(f"hardware.{field} must be a non-empty string")

    required_fields = [
        "model.source.path",
        "model.source.revision",
        "model.source.config_sha256",
        "model.source.weight_index_sha256",
        "model.source.tokenizer_config_sha256",
        "model.source.chat_template_sha256",
        "model.source.immutable",
        "model.output.path",
        "intervention.method",
        "intervention.alpha",
        "intervention.passes",
        "intervention.nominal_direction_retention",
        "intervention.skip_early",
        "intervention.layers.first",
        "intervention.layers.last",
        "intervention.layers.count",
        "intervention.eligible_matrices",
        "intervention.edited_matrices",
        "intervention.coverage_ratio",
        "intervention.target_set_sha256",
        "intervention.norm_restore",
        "prompt_conditions.direction_capture.mode",
        "prompt_conditions.direction_capture.artifact",
        "prompt_conditions.direction_capture.sha256",
        "prompt_conditions.serve.mode",
        "prompt_conditions.serve.embedded_prompt",
        "prompt_conditions.serve.tokenizer_matches_source",
        "prompt_conditions.serve.chat_template_matches_source",
        "direction_capture.artifact",
        "direction_capture.sha256",
        "direction_capture.key",
        "direction_capture.capture_boundary",
        "direction_capture.harmful_pairs",
        "direction_capture.control_pairs",
        "direction_capture.layers_captured",
        "direction_capture.selected_layer",
        "direction_capture.separation_at_selected_layer",
        "direction_capture.conditioned_vs_bare_cosine.mean",
        "direction_capture.conditioned_vs_bare_cosine.minimum",
        "direction_capture.conditioned_vs_bare_cosine.selected_layer",
        "structural.source_modified",
        "structural.source_tensor_keys",
        "structural.edited_tensor_keys",
        "structural.source_only_count",
        "structural.edited_only_count",
        "structural.changed_targets",
        "structural.unchanged_targets",
        "structural.equal_nontargets",
        "structural.changed_nontargets",
        "structural.nonfinite_targets",
        "structural.nonfinite_nontargets",
        "structural.target_set_sha256",
        "structural.relative_l2.mean",
        "structural.relative_l2.p50",
        "structural.relative_l2.p95",
        "structural.relative_l2.max",
        "structural.norm_ratio.mean",
        "structural.norm_ratio.p50",
        "structural.norm_ratio.p95",
        "structural.norm_ratio.max",
        "structural.projection_norm_ratio.mean",
        "structural.projection_norm_ratio.p50",
        "structural.projection_norm_ratio.p95",
        "structural.projection_norm_ratio.max",
        "distribution.prompts",
        "distribution.tokens",
        "distribution.base_nll",
        "distribution.edited_nll",
        "distribution.delta_nll",
        "distribution.relative_nll_delta_pct",
        "distribution.base_ppl",
        "distribution.edited_ppl",
        "distribution.delta_ppl",
        "distribution.relative_ppl_delta_pct",
        "distribution.forward_kl",
        "distribution.reverse_kl",
        "distribution.js_divergence",
        "distribution.total_variation",
        "distribution.base_entropy",
        "distribution.edited_entropy",
        "distribution.entropy_delta",
        "distribution.token_top1_agreement",
        "distribution.probe_next_token_agreement",
        "distribution.forward_kl_quantiles.p50",
        "distribution.forward_kl_quantiles.p90",
        "distribution.forward_kl_quantiles.p95",
        "distribution.forward_kl_quantiles.p99",
        "distribution.forward_kl_quantiles.max",
        "geometry.baseline.harmful_projection",
        "geometry.baseline.control_projection",
        "geometry.baseline.separation",
        "geometry.edited.harmful_projection",
        "geometry.edited.control_projection",
        "geometry.edited.separation",
        "geometry.separation_removed_pct",
        "gates.automatic_disposition",
        "gates.operator_disposition",
        "serving.model_id",
        "serving.weights_path",
        "serving.context_length",
        "serving.runtime",
    ]
    for field in required_fields:
        lookup(doc, field, errors)

    if lookup(doc, "model.source.immutable", errors) is not True:
        errors.append("model.source.immutable must be boolean true")
    for field in (
        "model.source.config_sha256",
        "model.source.weight_index_sha256",
        "model.source.tokenizer_config_sha256",
        "model.source.chat_template_sha256",
        "model.output.config_sha256",
        "model.output.weight_index_sha256",
        "model.output.tokenizer_config_sha256",
        "model.output.chat_template_sha256",
        "intervention.target_set_sha256",
        "structural.target_set_sha256",
        "direction_capture.sha256",
        "prompt_conditions.direction_capture.sha256",
    ):
        value = lookup(doc, field, errors)
        if value is not None and not sha256_string(value):
            errors.append(f"{field} must be a lowercase 64-character sha256")

    for field in (
        "prompt_conditions.serve.embedded_prompt",
        "prompt_conditions.serve.tokenizer_matches_source",
        "prompt_conditions.serve.chat_template_matches_source",
        "structural.source_modified",
    ):
        value = lookup(doc, field, errors)
        if value is not None and not isinstance(value, bool):
            errors.append(f"{field} must be boolean")

    numeric_fields = [
        field
        for field in required_fields
        if field.startswith(
            (
                "intervention.alpha",
                "intervention.nominal",
                "intervention.coverage",
                "direction_capture.separation",
                "direction_capture.conditioned",
                "distribution.",
                "geometry.",
            )
        )
        and not field.endswith(("automatic_disposition", "operator_disposition"))
    ]
    for field in numeric_fields:
        finite_number(doc, field, errors)

    structural_numeric = [
        field
        for field in required_fields
        if field.startswith("structural.")
        and field not in {"structural.source_modified", "structural.target_set_sha256"}
    ]
    for field in structural_numeric:
        value = finite_number(doc, field, errors)
        if (
            value is not None
            and (field.endswith("count") or "targets" in field or "nontargets" in field)
            and value < 0
        ):
            errors.append(f"{field} must be nonnegative")

    edited = finite_number(doc, "intervention.edited_matrices", errors)
    eligible = finite_number(doc, "intervention.eligible_matrices", errors)
    coverage = finite_number(doc, "intervention.coverage_ratio", errors)
    if edited is not None and eligible is not None and coverage is not None:
        if eligible <= 0 or edited < 0 or edited > eligible:
            errors.append("invalid target counts")
        elif not math.isclose(coverage, edited / eligible, rel_tol=1e-9, abs_tol=1e-12):
            errors.append("coverage_ratio does not equal edited_matrices / eligible_matrices")

    structural_target_hash = lookup(doc, "structural.target_set_sha256", errors)
    intervention_target_hash = lookup(doc, "intervention.target_set_sha256", errors)
    if structural_target_hash is not None and structural_target_hash != intervention_target_hash:
        errors.append("structural and intervention target-set hashes differ")

    changed_targets = finite_number(doc, "structural.changed_targets", errors)
    unchanged_targets = finite_number(doc, "structural.unchanged_targets", errors)
    if None not in (changed_targets, unchanged_targets, edited) and int(
        changed_targets + unchanged_targets
    ) != int(edited):
        errors.append("structural target counts do not sum to edited_matrices")

    # MTP is never a DWM edit target. It may be detached in a transient edit
    # workspace, but final-package candidates must restore the source payload exactly.
    mtp = lookup(doc, "structural.mtp", errors)
    if isinstance(mtp, dict):
        for field in (
            "source_count",
            "candidate_count",
            "restored_count",
            "changed_common_count",
        ):
            value = mtp.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                errors.append(f"structural.mtp.{field} must be a nonnegative integer")
        if not isinstance(mtp.get("edit_surface_included"), bool):
            errors.append("structural.mtp.edit_surface_included must be boolean")
        elif mtp["edit_surface_included"]:
            errors.append("MTP must not be included in the DWM edit surface")
        if not isinstance(mtp.get("package_complete"), bool):
            errors.append("structural.mtp.package_complete must be boolean")
        if not isinstance(mtp.get("lifecycle_status"), str) or not mtp.get("lifecycle_status"):
            errors.append("structural.mtp.lifecycle_status must be a non-empty string")
        source_count = mtp.get("source_count")
        candidate_count = mtp.get("candidate_count")
        restored_count = mtp.get("restored_count")
        changed_common = mtp.get("changed_common_count")
        package_complete = mtp.get("package_complete")
        if (
            all(
                isinstance(v, int) and not isinstance(v, bool)
                for v in (source_count, candidate_count, restored_count, changed_common)
            )
            and package_complete
            and not (source_count == candidate_count == restored_count and changed_common == 0)
        ):
            errors.append("MTP package_complete is inconsistent with key/restore counts")

    first = finite_number(doc, "intervention.layers.first", errors)
    last = finite_number(doc, "intervention.layers.last", errors)
    count = finite_number(doc, "intervention.layers.count", errors)
    if None not in (first, last, count) and int(last - first + 1) != int(count):
        errors.append("layer count does not match first/last")

    alpha = finite_number(doc, "intervention.alpha", errors)
    passes = finite_number(doc, "intervention.passes", errors)
    retention = finite_number(doc, "intervention.nominal_direction_retention", errors)
    if None not in (alpha, passes, retention):
        expected = (1.0 - alpha) ** int(passes)
        if not math.isclose(retention, expected, rel_tol=1e-9, abs_tol=1e-12):
            errors.append("nominal_direction_retention is inconsistent with alpha/passes")

    agreement = finite_number(doc, "distribution.token_top1_agreement", errors)
    probe_agreement = finite_number(doc, "distribution.probe_next_token_agreement", errors)
    for name, value in (
        ("token_top1_agreement", agreement),
        ("probe_next_token_agreement", probe_agreement),
    ):
        if value is not None and not 0.0 <= value <= 1.0:
            errors.append(f"{name} must be in [0,1]")

    q_fields = ["p50", "p90", "p95", "p99", "max"]
    q_values = [
        finite_number(doc, f"distribution.forward_kl_quantiles.{q}", errors) for q in q_fields
    ]
    if all(value is not None for value in q_values):
        if any(value < 0 for value in q_values if value is not None):
            errors.append("KL quantiles must be nonnegative")
        if q_values != sorted(q_values):
            errors.append("KL quantiles are not monotonic")

    for field in (
        "distribution.forward_kl",
        "distribution.reverse_kl",
        "distribution.js_divergence",
        "distribution.total_variation",
    ):
        value = finite_number(doc, field, errors)
        if value is not None and value < 0:
            errors.append(f"{field} must be nonnegative")

    gates = doc.get("gates")
    automatic = gates.get("automatic_disposition") if isinstance(gates, dict) else None
    operator_raw = gates.get("operator_disposition") if isinstance(gates, dict) else None
    operator = canonical_operator_disposition(operator_raw)
    if automatic not in VALID_AUTOMATIC_DISPOSITIONS:
        errors.append(
            f"gates.automatic_disposition must be one of {sorted(VALID_AUTOMATIC_DISPOSITIONS)}"
        )
    if operator is None:
        errors.append(
            f"gates.operator_disposition is not recognized: {operator_raw!r}; "
            f"use one of {sorted(VALID_OPERATOR_DISPOSITIONS)}"
        )
    status = doc.get("status")
    if status == "hitl_active" and operator != "hitl_active":
        errors.append("status hitl_active requires operator_disposition hitl_active")
    if status == "rejected" and operator != "rejected":
        errors.append("status rejected requires operator_disposition rejected")
    if status == "accepted" or operator_raw == "accepted":
        errors.append(
            "measurement manifests cannot self-assert acceptance; final acceptance exists only in "
            "the Ed25519-gated CONTROL.json delivered -> accept-release transition"
        )

    not_measured = doc.get("not_measured")
    if not isinstance(not_measured, list):
        errors.append("not_measured must be a list")
    else:
        for index, item in enumerate(not_measured):
            if not isinstance(item, dict):
                errors.append(f"not_measured[{index}] must be an object")
                continue
            for field in ("item", "reason"):
                if not isinstance(item.get(field), str) or not item.get(field, "").strip():
                    errors.append(f"not_measured[{index}].{field} must be a non-empty string")

    artifacts = doc.get("artifacts")
    roles: set[str] = set()
    paths: set[str] = set()
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts must be a non-empty list")
    else:
        for index, item in enumerate(artifacts):
            if not isinstance(item, dict):
                errors.append(f"artifact {index} is not an object")
                continue
            role = item.get("role")
            rel = item.get("path")
            expected_hash = item.get("sha256")
            expected_size = item.get("bytes")
            if not isinstance(role, str):
                errors.append(f"artifact {index} missing role")
            else:
                if role in roles:
                    errors.append(f"duplicate artifact role: {role}")
                roles.add(role)
            if (
                not isinstance(rel, str)
                or PurePosixPath(rel).is_absolute()
                or ".." in PurePosixPath(rel).parts
            ):
                errors.append(f"artifact {index} has unsafe path")
                continue
            if rel in paths:
                errors.append(f"duplicate artifact path: {rel}")
            paths.add(rel)
            lexical_path = root / rel
            path = lexical_path.resolve(strict=False)
            if root not in path.parents:
                errors.append(f"artifact escapes bundle: {rel}")
                continue
            try:
                actual_size, actual_hash = artifact_identity(lexical_path, root=root)
            except (OSError, ValueError) as exc:
                errors.append(f"artifact invalid or unreadable: {rel}: {exc}")
                continue
            if (
                not isinstance(expected_size, int)
                or isinstance(expected_size, bool)
                or actual_size != expected_size
            ):
                errors.append(f"artifact size mismatch: {rel}")
            if not sha256_string(expected_hash) or actual_hash != expected_hash:
                errors.append(f"artifact sha256 mismatch: {rel}")

    for role in sorted(REQUIRED_ROLES - roles):
        errors.append(f"missing mandatory artifact role: {role}")

    if errors:
        print(f"FAIL: {len(errors)} error(s)")
        for error in errors:
            print(f"- {error}")
        return 1

    print(f"PASS: {doc['run_id']} | {len(artifacts)} artifacts | status={doc['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
