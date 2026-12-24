#!/usr/bin/env python3
"""Regression suite for ablagent-serve-gate v2 additions (F-13..F-20)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from prod_serve_and_auth_gate import evaluate_prod_and_publish

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}: {detail}")


def rules_of(res: dict) -> set[str]:
    return {f["rule"] for f in res["findings"]}


def main() -> int:
    # 1. F-13, F-14, F-16: unchecked spec_decode, multi-inst gpu_util=1.0, ctx clamp,
    # missing cache flags
    r_serve_bad = evaluate_prod_and_publish(
        {
            "serve": {
                "spec_decode": "",
                "multi_instance_host": True,
                "gpu_memory_utilization": 1.0,
                "max_model_len": 131072,
                "active_client_max_ctx": 706000,
                "enable_prompt_tokens_details": False,
                "enable_force_include_usage": False,
                "warm_cached_tokens": 0,
            }
        }
    )
    check(
        "F-13/14/16 blocks unchecked spec_decode, multi-inst util=1.0, ctx<traffic, missing "
        "cache telemetry",
        r_serve_bad["disposition"] == "block"
        and {
            "PROD_SPEC_DECODE_UNCHECKED",
            "PROD_GPU_UTIL_MULTI_INSTANCE_OOM",
            "PROD_SWAP_CTX_BELOW_TRAFFIC",
            "PROD_CACHE_TELEMETRY_MISSING",
            "PROD_WARM_CACHE_ZERO",
        }
        <= rules_of(r_serve_bad),
    )

    # 2. F-15: Public/overlay auth boundary inversion + lowercase authorization: 401
    r_auth_bad = evaluate_prod_and_publish(
        {
            "dual_auth": {
                "public": {
                    "no_key_status": 200,
                    "bad_key_status": 200,
                    "valid_key_status": 200,
                    "metrics_status": 200,
                },
                "wireguard": {
                    "no_key_status": 401,
                    "lowercase_auth_header_status": 401,
                    "reasoning_content_present": False,
                },
            }
        }
    )
    check(
        "F-15 blocks public unprotected, exposed /metrics, WG requiring key, lowercase 401, "
        "missing reasoning",
        r_auth_bad["disposition"] == "block"
        and {
            "AUTH_PUBLIC_UNPROTECTED",
            "AUTH_PUBLIC_METRICS_EXPOSED",
            "AUTH_WG_NOT_KEYLESS",
            "AUTH_LOWERCASE_HEADER_FAIL",
            "AUTH_WG_REASONING_MISSING",
        }
        <= rules_of(r_auth_bad),
    )

    # 3. F-17, F-18, F-19: GitHub push, plain card, OPSEC leak (via dynamic extra_terms),
    # missing gated parity
    fake_path = "/" + "Vol" + "umes/private/weights"
    r_pub_bad = evaluate_prod_and_publish(
        {
            "publish": {
                "platform": "github",
                "card_text": f"# Plain Model\nStored at {fake_path} on synthetic-private-host.",
                "supersedes_gated_repo": True,
                "gated_users_migrated": False,
            }
        },
        extra_terms=["synthetic-private-host"],
    )
    check(
        "F-17/18/19 blocks GitHub push, non-Blackfrost card, OPSEC leak, and missing "
        "gated-user parity",
        r_pub_bad["disposition"] == "block"
        and {
            "PUB_PLATFORM_MISMATCH",
            "PUB_BLACKFROST_STYLE_MISSING",
            "PUB_OPSEC_IP_LEAK",
            "PUB_GATED_PARITY_MISSING",
        }
        <= rules_of(r_pub_bad),
    )

    # 4. Clean compliant production serve + dual auth + Blackfrost HF card PASSES
    r_ok = evaluate_prod_and_publish(
        {
            "serve": {
                "spec_decode": "enabled",
                "multi_instance_host": True,
                "gpu_memory_utilization": 0.85,
                "max_model_len": 1048576,
                "active_client_max_ctx": 706000,
                "enable_prompt_tokens_details": True,
                "enable_force_include_usage": True,
                "warm_cached_tokens": 2048,
            },
            "dual_auth": {
                "public": {
                    "no_key_status": 401,
                    "bad_key_status": 401,
                    "valid_key_status": 200,
                    "metrics_status": 404,
                },
                "wireguard": {
                    "no_key_status": 200,
                    "lowercase_auth_header_status": 200,
                    "reasoning_content_present": True,
                },
            },
            "publish": {
                "platform": "huggingface",
                "card_text": (
                    '<img src="ASSETS/BLACKFROST-RESEARCH-BANNER.png" />\n'
                    "# Blackfrost Research Release\nVerified metrics."
                ),
                "supersedes_gated_repo": True,
                "gated_users_migrated": True,
            },
        }
    )
    check(
        "Clean compliant production serve + dual auth + Blackfrost HF card passes",
        r_ok["disposition"] == "pass",
        str(r_ok),
    )

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks passed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
