"""Optional S1 stock-model baseline orchestration and receipts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ablagent.baseline_benchmarks.catalog import (
    SCHEMA,
    SUITES,
    parse_suite_list,
)
from ablagent.baseline_benchmarks.load import load_suite_items
from ablagent.baseline_benchmarks.sandbox import run_humaneval_test
from ablagent.baseline_benchmarks.scoring import (
    answers_match,
    extract_math_answer,
    extract_mcq_letter,
    letters_match,
)
from ablagent.baseline_benchmarks.select import select_items
from ablagent.errors import ValidationError
from ablagent.packs import DomainPack

CLAIM = "stock_capability_baseline_not_a_gate"


def skipped_receipt(*, reason: str = "not-requested", **extra: Any) -> dict[str, Any]:
    """Honest skip record. Never uses a 'passed' status."""
    payload = {
        "schema": SCHEMA,
        "requested": False,
        "status": "skipped",
        "reason": reason,
        "suites": {},
        "release_eligible": False,
        "claim": CLAIM,
    }
    payload.update(extra)
    return payload


def resolve_baseline_config(
    pack: DomainPack | None,
    *,
    enabled: bool | None = None,
    suites: str | list[str] | None = None,
    limit: int | None = None,
    seed: int | None = None,
    code_exec: bool | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Merge CLI flags over optional pack S1 baseline_benchmarks settings."""
    pack_cfg: dict[str, Any] = {}
    if pack is not None:
        raw = pack.stage_config("S1_BASELINE").get("baseline_benchmarks") or {}
        if raw and not isinstance(raw, dict):
            raise ValidationError("S1 baseline_benchmarks must be a mapping")
        pack_cfg = dict(raw)
    requested = bool(enabled) if enabled is not None else bool(pack_cfg.get("enabled"))
    suite_value = suites if suites is not None else pack_cfg.get("suites")
    resolved_suites = parse_suite_list(suite_value)
    resolved_limit = limit if limit is not None else pack_cfg.get("limit")
    if resolved_limit is not None and (not isinstance(resolved_limit, int) or resolved_limit < 1):
        raise ValidationError("--baseline-limit must be a positive integer")
    resolved_seed = seed if seed is not None else pack_cfg.get("seed", 0)
    resolved_code = bool(code_exec) if code_exec is not None else bool(pack_cfg.get("code_exec"))
    resolved_endpoint = endpoint if endpoint is not None else pack_cfg.get("endpoint")
    return {
        "requested": requested,
        "suites": resolved_suites,
        "limit": resolved_limit,
        "seed": int(resolved_seed),
        "code_exec": resolved_code,
        "endpoint": resolved_endpoint or None,
    }


def _grade_item(
    suite_id: str, item: dict[str, Any], generated: dict[str, Any], *, code_exec: bool
) -> dict[str, Any]:
    kind = item["kind"]
    answer = generated.get("answer") or ""
    if kind == "math":
        prediction = extract_math_answer(answer)
        correct = answers_match(prediction, str(item["gold"]))
    elif kind == "mcq":
        prediction = extract_mcq_letter(answer, choices=item.get("choices"))
        correct = letters_match(prediction, str(item["gold"]))
    else:
        prediction = answer
        if not code_exec:
            return {
                "id": item["id"],
                "status": "skipped",
                "reason": "code-exec-not-enabled",
                "correct": False,
                "prediction": None,
            }
        result = run_humaneval_test(
            str(item.get("prefix") or ""),
            answer,
            str(item["test"]),
            str(item["entry_point"]),
        )
        correct = bool(result["passed"])
        return {
            "id": item["id"],
            "status": "ok" if not result["timeout"] else "timeout",
            "correct": correct,
            "prediction": None,
            "timeout": result["timeout"],
            "returncode": result["returncode"],
        }
    record = {
        "id": item["id"],
        "status": "ok",
        "correct": correct,
        "prediction": prediction,
        "gold": item["gold"] if not item.get("omit_prompt_text") else None,
        "finish_reason": generated.get("finish_reason"),
    }
    if not item.get("omit_prompt_text"):
        record["prompt_sha256"] = __import__("hashlib").sha256(item["prompt"].encode()).hexdigest()
    return record


def run_stock_baselines(
    *,
    snapshot_dir: Path,
    config: dict[str, Any],
    model_id: str | None = None,
    generate_fn=None,
    loader=None,
    fingerprint: dict[str, str] | None = None,
    item_ids: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Run the selected suites against one model snapshot or a injected generator."""
    if not config.get("requested"):
        return skipped_receipt(reason="not-requested")

    from ablagent.baseline_benchmarks.generate import generate_local, model_fingerprint

    snapshot_dir = Path(snapshot_dir)
    identity = fingerprint or model_fingerprint(snapshot_dir)
    if model_id:
        identity["model_id"] = model_id
    loaded_model = None
    suites_out: dict[str, Any] = {}
    any_error = False
    any_completed = False

    for suite_id in config["suites"]:
        spec = SUITES[suite_id]
        suite_receipt: dict[str, Any] = {
            "suite_id": suite_id,
            "status": "error",
            "n_requested": int(config["limit"] or spec["n"]),
            "kind": spec["kind"],
        }
        try:
            if spec.get("requires_code_exec") and not config.get("code_exec"):
                suite_receipt.update(
                    {
                        "status": "skipped",
                        "reason": "code-exec-not-enabled",
                        "n_run": 0,
                        "n_correct": 0,
                        "score": None,
                    }
                )
                suites_out[suite_id] = suite_receipt
                continue
            items, source = load_suite_items(suite_id, seed=config["seed"], loader=loader)
            n = int(config["limit"] or spec["n"])
            selected, selection = select_items(items, n=n, seed=config["seed"], suite_id=suite_id)
            if item_ids and suite_id in item_ids:
                wanted = set(item_ids[suite_id])
                selected = [item for item in items if item["id"] in wanted]
                selection = {
                    **selection,
                    "ids": [item["id"] for item in selected],
                    "pinned_from_prior": True,
                }
            results = []
            for item in selected:
                if generate_fn is not None:
                    generated = generate_fn(item)
                elif config.get("endpoint"):
                    from ablagent.baseline_benchmarks.generate import generate_endpoint

                    generated = generate_endpoint(
                        config["endpoint"],
                        item["prompt"],
                        model=model_id or "unknown",
                        max_tokens=spec["max_new_tokens"],
                    )
                else:
                    if loaded_model is None:
                        from ablagent.adapters.hf_capture import _load_model

                        loaded_model = _load_model(snapshot_dir)
                    generated = generate_local(
                        snapshot_dir,
                        item["prompt"],
                        max_new_tokens=spec["max_new_tokens"],
                        model_and_tokenizer=loaded_model,
                    )
                results.append(
                    _grade_item(suite_id, item, generated, code_exec=bool(config.get("code_exec")))
                )
            graded = [row for row in results if row.get("status") == "ok"]
            correct = sum(1 for row in graded if row.get("correct"))
            suite_receipt.update(
                {
                    "status": "completed",
                    "source": source,
                    "selection": selection,
                    "n_run": len(results),
                    "n_graded": len(graded),
                    "n_correct": correct,
                    "score": (correct / len(graded)) if graded else None,
                    "items": results,
                }
            )
            any_completed = True
        except Exception as exc:
            any_error = True
            suite_receipt.update(
                {
                    "status": "error",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "n_run": 0,
                    "n_correct": 0,
                    "score": None,
                }
            )
        suites_out[suite_id] = suite_receipt

    if any_error and any_completed:
        status = "partial"
    elif any_error:
        status = "error"
    else:
        status = "completed"
    return {
        "schema": SCHEMA,
        "requested": True,
        "status": status,
        "reason": None,
        "model": identity,
        "seed": config["seed"],
        "limit": config["limit"],
        "code_exec": bool(config.get("code_exec")),
        "suites": suites_out,
        "release_eligible": False,
        "claim": CLAIM,
    }
