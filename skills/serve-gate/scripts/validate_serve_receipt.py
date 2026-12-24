#!/usr/bin/env python3
"""Validate a serve receipt. Fails closed.

A receipt is the record, not a formality. This validator refuses to certify a
receipt that is missing a rung, that records a failed rung, or that carries a
BLOCK-severity finding. Deviations are allowed only when they carry a written
justification — an unexplained deviation is treated as a defect.

Usage:
  python3 validate_serve_receipt.py RECEIPT.json [--plan SERVE-PLAN.json] [--json]

Exit 0 = valid, 1 = invalid, 2 = usage/IO error.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import EXIT_BLOCK, EXIT_ERROR, EXIT_PASS, GateError, load_json, obj_hash

REQUIRED_RUNGS = (
    "process_alive",
    "health_200",
    "models_listed",
    "forward_pass",
    "semantic_correct",
    "parser_contract",
    "performance",
)

DECISION_RUNGS = (
    "process_alive",
    "health_200",
    "models_listed",
    "decision_contract",
    "probability_sane",
    "performance",
)


def validate(receipt: dict, plan: dict | None) -> list[str]:
    problems: list[str] = []

    if receipt.get("schema") != "ablagent-serve-receipt/1.0":
        problems.append(f"unexpected schema {receipt.get('schema')!r}")

    # Hash integrity: a mutated receipt must not validate.
    recorded = receipt.get("receipt_hash")
    if not recorded:
        problems.append("receipt_hash missing; receipt is not tamper-evident")
    else:
        recomputed = obj_hash({k: v for k, v in receipt.items() if k != "receipt_hash"})
        if recomputed != recorded:
            problems.append(
                f"receipt_hash mismatch: recorded {recorded[:16]}… recomputed {recomputed[:16]}…"
            )

    rungs = receipt.get("rungs") or {}
    required = DECISION_RUNGS if receipt.get("contract") == "decision" else REQUIRED_RUNGS
    for name in required:
        if name not in rungs:
            problems.append(f"rung {name!r} not recorded")
            continue
        if not rungs[name].get("passed"):
            problems.append(f"rung {name!r} did not pass: {rungs[name].get('detail')}")

    # A receipt must not pass by simply omitting the rungs it failed.
    declared = receipt.get("rungs_required")
    if declared is not None and set(declared) != set(required):
        problems.append(
            f"rungs_required {declared} does not match the "
            f"{receipt.get('contract') or 'generative'} contract"
        )

    if receipt.get("verdict") != "ready":
        problems.append(f"verdict is {receipt.get('verdict')!r}, not 'ready'")

    # Load-bearing: readiness must be tied to a plan, or it is an unfalsifiable claim.
    if not receipt.get("plan_hash"):
        problems.append("plan_hash missing; readiness is not bound to a resolved plan")
    elif plan is not None:
        expected = plan.get("plan_hash")
        if expected and receipt["plan_hash"] != expected:
            problems.append(
                f"plan_hash mismatch: receipt binds {receipt['plan_hash'][:16]}… "
                f"but supplied plan is {expected[:16]}…"
            )

    for item in receipt.get("findings") or []:
        if item.get("severity") == "block":
            problems.append(f"BLOCK finding {item.get('rule')}: {item.get('message')}")

    for dev in receipt.get("deviations") or []:
        if not str(dev.get("justification") or "").strip():
            problems.append(f"deviation without justification: {dev}")

    # A plan that blocked must not have produced a ready receipt.
    if plan is not None and plan.get("disposition") == "block":
        problems.append("plan disposition is 'block' but a ready receipt was recorded")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a serve receipt.")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="emit machine-readable result")
    args = parser.parse_args()

    receipt = load_json(args.receipt)
    plan = load_json(args.plan) if args.plan else None
    problems = validate(receipt, plan)

    result = {
        "valid": not problems,
        "receipt": str(args.receipt),
        "verdict": receipt.get("verdict"),
        "problems": problems,
    }
    if args.json:
        import json as _json

        print(_json.dumps(result, indent=2))
    else:
        print(f"RECEIPT {'VALID' if not problems else 'INVALID'}: {args.receipt}")
        for problem in problems:
            print(f"  - {problem}")

    return EXIT_PASS if not problems else EXIT_BLOCK


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from None
