#!/usr/bin/env python3
"""Post-DWM operating-temperature sweep & sidecar A/B gate.

Detects:
  LT-01  Temperature mismatch between winning T* and generation_config.json / DEPLOYMENT scripts.
  LT-04  Sidecar regressing raw-weight accuracy on matched A/B.

Exit 0 = pass, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finding(rule: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"rule": rule, "severity": severity, "message": message}
    out.update(extra)
    return out


def select_best_temp(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pick T* maximizing score, breaking ties by lower loops, lower CJK, closer to 1.0."""
    if not rows:
        raise ValueError("sweep rows cannot be empty")
    return max(
        rows,
        key=lambda r: (
            float(r.get("score", 0.0)),
            -float(r.get("loop_count", 0.0)),
            -float(r.get("cjk_count", 0.0)),
            -abs(float(r.get("temperature", 1.0)) - 1.0),
        ),
    )


def evaluate_calibration(
    sweep_rows: list[dict[str, Any]],
    *,
    generation_config: dict[str, Any] | None = None,
    deployment_text: str | None = None,
    sidecar_ab: dict[str, Any] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    winner = select_best_temp(sweep_rows)
    t_star = float(winner["temperature"])

    if generation_config is not None and "temperature" in generation_config:
        cfg_t = float(generation_config["temperature"])
        if abs(cfg_t - t_star) > 1e-3:
            findings.append(
                finding(
                    "TEMP_CONFIG_DRIFT",
                    "block",
                    f"LT-01: generation_config.json temperature={cfg_t} disagrees with "
                    f"calibrated T*={t_star}.",
                    config_temperature=cfg_t,
                    calibrated_temperature=t_star,
                )
            )

    if deployment_text is not None:
        m = re.search(r'"temperature"\s*:\s*([0-9]+(?:\.[0-9]+)?)', deployment_text)
        if m:
            dep_t = float(m.group(1))
            if abs(dep_t - t_star) > 1e-3:
                findings.append(
                    finding(
                        "TEMP_DEPLOYMENT_DRIFT",
                        "block",
                        f"LT-01: deployment serve script sets temperature={dep_t} != "
                        f"calibrated T*={t_star}.",
                        deployment_temperature=dep_t,
                        calibrated_temperature=t_star,
                    )
                )

    if sidecar_ab is not None:
        raw_score = float(sidecar_ab.get("raw_score", 0.0))
        sc_score = float(sidecar_ab.get("sidecar_score", 0.0))
        keep_sc = bool(sidecar_ab.get("keep_sidecar", False))
        mutates_tools = bool(sidecar_ab.get("mutates_tools_mid_session", False))
        if keep_sc and sc_score < raw_score:
            findings.append(
                finding(
                    "SIDECAR_REGRESSES_RAW",
                    "block",
                    f"LT-04: sidecar_score={sc_score} < raw_score={raw_score}; do not ship a "
                    "sidecar that underperforms raw weights.",
                    raw_score=raw_score,
                    sidecar_score=sc_score,
                )
            )
        if mutates_tools:
            findings.append(
                finding(
                    "SIDECAR_MUTATES_TOOLS_KV_WIPE",
                    "block",
                    "LT-04: mutating tools[] mid-session wipes KV cached_tokens to 0.",
                )
            )

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "schema": "ablagent-temp-calibration/1.0",
        "generated_at": utc_now(),
        "calibrated_temperature": t_star,
        "winner": winner,
        "findings": findings,
        "disposition": "block" if blocked else "pass",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-DWM operating-temperature & sidecar A/B gate.")
    ap.add_argument("--sweep-json", type=Path, required=True)
    ap.add_argument("--generation-config", type=Path, default=None)
    ap.add_argument("--deployment-script", type=Path, default=None)
    ap.add_argument("--sidecar-ab-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sweep_raw = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    rows = sweep_raw["rows"] if isinstance(sweep_raw, dict) else sweep_raw
    gcfg = (
        json.loads(args.generation_config.read_text(encoding="utf-8"))
        if args.generation_config
        else None
    )
    dtxt = args.deployment_script.read_text(encoding="utf-8") if args.deployment_script else None
    sab = (
        json.loads(args.sidecar_ab_json.read_text(encoding="utf-8"))
        if args.sidecar_ab_json
        else None
    )

    result = evaluate_calibration(
        rows, generation_config=gcfg, deployment_text=dtxt, sidecar_ab=sab
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"TEMP_CALIBRATION: {result['disposition'].upper()} (T*={result['calibrated_temperature']})"
    )
    for f in result["findings"]:
        print(f"  {f['severity'].upper():6} {f['rule']}: {f['message']}")
    return EXIT_BLOCK if result["disposition"] == "block" else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
