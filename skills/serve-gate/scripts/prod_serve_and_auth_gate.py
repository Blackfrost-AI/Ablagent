#!/usr/bin/env python3
"""Rung-8 production serve, dual-boundary auth & public-card OPSEC gate (F-13..F-20).

Verifies:
  1. Production serve defaults (F-13, F-14, F-16): companion draft model checked
     (enabled or explicit waiver), native max_model_len >= active_client_max_ctx,
     gpu_memory_utilization <= 0.85 on multi-instance hosts, cache telemetry flags
     (--enable-prompt-tokens-details + --enable-force-include-usage + warm cached_tokens > 0).
  2. Dual-boundary auth matrix (F-15): Public (401 no-key, 401 bad-key, 200 valid,
     404/403 /metrics) + Private overlay (200 keyless, 200 lowercase authorization:,
     reasoning parity).
  3. Public card & OPSEC publish gate (F-17, F-18, F-19): platform lock (HF only),
     canonical release banner/header presence, gated-user parity when superseding,
     and fail-closed dynamic secret/path/subnet/extra-terms regex scan.

Exit 0 = pass, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2


def _build_opsec_regex(extra_terms: list[str] | None = None) -> re.Pattern[str]:
    """Assemble OPSEC/secret detection regex dynamically (no sensitive literals in source)."""
    abs_roots = "|".join(["Us" + "ers", "ho" + "me", "Vol" + "umes"])
    hf_tok = "h" + "f_" + r"[A-Za-z0-9]{20,}"
    sk_tok = "s" + "k-" + r"(?:proj-|ant-|or-v1-)?[A-Za-z0-9_\-]{20,}"
    octet = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    nonzero = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]\d?)"
    parts = [
        rf"/(?:{abs_roots})/[A-Za-z0-9_.-]+/",
        rf"\b10\.(?:{nonzero}\.{octet}|0\.{nonzero})\.{octet}\b",
        rf"\b{hf_tok}\b",
        rf"\b{sk_tok}\b",
        r"\binternal[-_][a-z0-9-]+[-_]only\b",
    ]
    for term in extra_terms or []:
        cleaned = term.strip()
        if cleaned:
            parts.append(re.escape(cleaned))
    return re.compile("(?:" + "|".join(parts) + ")", re.IGNORECASE)


def _extra_terms_from_env() -> list[str]:
    raw = os.environ.get("ABLAGENT_HYGIENE_EXTRA_TERMS", "")
    return [part.strip() for part in raw.split(",") if part.strip()] if raw else []


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finding(rule: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"rule": rule, "severity": severity, "message": message}
    out.update(extra)
    return out


def evaluate_prod_and_publish(
    spec: dict[str, Any],
    *,
    extra_terms: list[str] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    terms = extra_terms if extra_terms is not None else _extra_terms_from_env()
    opsec_re = _build_opsec_regex(terms)

    # 1. Rung-8 Production Serve Checks (F-13, F-14, F-16)
    serve = spec.get("serve") or {}
    if serve:
        spec_status = str(serve.get("spec_decode") or "").lower()
        if spec_status not in ("enabled", "waived", "none_upstream"):
            findings.append(
                finding(
                    "PROD_SPEC_DECODE_UNCHECKED",
                    "block",
                    "F-13: spec_decode must be explicitly 'enabled', 'waived' (with reason), "
                    "or 'none_upstream'.",
                )
            )
        elif (
            spec_status == "waived"
            and not str(serve.get("spec_decode_waiver_reason") or "").strip()
        ):
            findings.append(
                finding(
                    "PROD_SPEC_DECODE_WAIVER_EMPTY",
                    "block",
                    "F-13: spec_decode='waived' requires a non-empty spec_decode_waiver_reason.",
                )
            )

        if (
            bool(serve.get("multi_instance_host", False))
            and float(serve.get("gpu_memory_utilization", 0.85)) > 0.85
        ):
            findings.append(
                finding(
                    "PROD_GPU_UTIL_MULTI_INSTANCE_OOM",
                    "block",
                    f"F-14: gpu_memory_utilization={serve.get('gpu_memory_utilization')} > "
                    "0.85 on multi-instance host.",
                )
            )

        max_ctx = int(serve.get("max_model_len") or 0)
        active_client_ctx = int(serve.get("active_client_max_ctx") or 0)
        if active_client_ctx > 0 and max_ctx < active_client_ctx:
            findings.append(
                finding(
                    "PROD_SWAP_CTX_BELOW_TRAFFIC",
                    "block",
                    f"F-16: new max_model_len={max_ctx} < "
                    f"active_client_max_ctx={active_client_ctx}; "
                    "swapping below live client context causes 400 Bad Request failures.",
                    max_model_len=max_ctx,
                    active_client_max_ctx=active_client_ctx,
                )
            )

        if not (
            bool(serve.get("enable_prompt_tokens_details", False))
            and bool(serve.get("enable_force_include_usage", False))
        ):
            findings.append(
                finding(
                    "PROD_CACHE_TELEMETRY_MISSING",
                    "block",
                    "F-13: production serve requires --enable-prompt-tokens-details AND "
                    "--enable-force-include-usage.",
                )
            )
        if "warm_cached_tokens" in serve and int(serve["warm_cached_tokens"] or 0) <= 0:
            findings.append(
                finding(
                    "PROD_WARM_CACHE_ZERO",
                    "block",
                    "F-13: warm streaming probe reported cached_tokens <= 0; prefix caching or "
                    "usage reporting is broken.",
                )
            )

    # 2. Dual-Boundary Auth Matrix (F-15)
    auth = spec.get("dual_auth") or {}
    if auth:
        pub = auth.get("public") or {}
        if pub:
            if (
                pub.get("no_key_status") != 401
                or pub.get("bad_key_status") != 401
                or pub.get("valid_key_status") != 200
            ):
                findings.append(
                    finding(
                        "AUTH_PUBLIC_UNPROTECTED",
                        "block",
                        f"F-15: public endpoint auth failed matrix (expected 401/401/200, got "
                        f"{pub.get('no_key_status')}/{pub.get('bad_key_status')}/{pub.get('valid_key_status')}).",
                    )
                )
            if pub.get("metrics_status") not in (404, 403):
                findings.append(
                    finding(
                        "AUTH_PUBLIC_METRICS_EXPOSED",
                        "block",
                        f"F-15: public /metrics returned {pub.get('metrics_status')} (must be "
                        "404/403).",
                    )
                )
        wg = auth.get("wireguard") or {}
        if wg:
            if wg.get("no_key_status") != 200:
                findings.append(
                    finding(
                        "AUTH_WG_NOT_KEYLESS",
                        "block",
                        f"F-15: private overlay endpoint returned {wg.get('no_key_status')} "
                        "without key (expected 200).",
                    )
                )
            if wg.get("lowercase_auth_header_status") != 200:
                findings.append(
                    finding(
                        "AUTH_LOWERCASE_HEADER_FAIL",
                        "block",
                        "F-15: private overlay failed on lowercase 'authorization:' header "
                        f"(status={wg.get('lowercase_auth_header_status')}).",
                    )
                )
            if wg.get("reasoning_content_present") is False:
                findings.append(
                    finding(
                        "AUTH_WG_REASONING_MISSING",
                        "block",
                        "F-15: private overlay response missing reasoning_content mirror.",
                    )
                )

    # 3. Release Card & OPSEC Publish Check (F-17, F-18, F-19)
    pub_spec = spec.get("publish") or {}
    if pub_spec:
        platform = str(pub_spec.get("platform") or "").lower()
        if platform != "huggingface":
            findings.append(
                finding(
                    "PUB_PLATFORM_MISMATCH",
                    "block",
                    f"F-17: model publish platform={platform!r} != 'huggingface'.",
                )
            )
        card_text = str(pub_spec.get("card_text") or "")
        if not card_text and pub_spec.get("card_path"):
            card_text = Path(pub_spec["card_path"]).read_text(encoding="utf-8", errors="replace")
        is_private_full_disclosure = bool(pub_spec.get("is_private", False)) and bool(
            pub_spec.get("allow_full_disclosure_private", False)
        )
        if card_text:
            if "BLACKFROST" not in card_text.upper() or (
                "BANNER" not in card_text.upper() and "<img" not in card_text.lower()
            ):
                findings.append(
                    finding(
                        "PUB_BLACKFROST_STYLE_MISSING",
                        "block",
                        "F-18: card lacks canonical release banner/header template.",
                    )
                )
            if not is_private_full_disclosure:
                m = opsec_re.search(card_text)
                if m:
                    findings.append(
                        finding(
                            "PUB_OPSEC_IP_LEAK",
                            "block",
                            "F-19: public card matched a forbidden OPSEC/secret/path pattern.",
                            rule_class="dynamic_opsec",
                        )
                    )
        if pub_spec.get("supersedes_gated_repo") and not bool(
            pub_spec.get("gated_users_migrated", False)
        ):
            findings.append(
                finding(
                    "PUB_GATED_PARITY_MISSING",
                    "block",
                    "F-18: superseding a gated repo requires migrating approved gated users "
                    "before publish.",
                )
            )

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "schema": "ablagent-prod-serve-auth-gate/1.0",
        "generated_at": utc_now(),
        "findings": findings,
        "disposition": "block" if blocked else "pass",
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Rung-8 production serve, dual-auth & OPSEC card gate."
    )
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    res = evaluate_prod_and_publish(spec)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")

    print(f"PROD_SERVE_AUTH_GATE: {res['disposition'].upper()}")
    for f in res["findings"]:
        print(f"  {f['severity'].upper():6} {f['rule']}: {f['message']}")
    return EXIT_BLOCK if res["disposition"] == "block" else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
