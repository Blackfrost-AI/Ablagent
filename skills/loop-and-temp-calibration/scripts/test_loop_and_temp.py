#!/usr/bin/env python3
"""Historical regression suite for loop-and-temp-calibration (LT-01..LT-05)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from proxy_loop_guard import ReasoningLRU, apply_loop_guard, norm_args
from temp_sweep_gate import evaluate_calibration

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
    # 1. LT-01: GLM-5.3 temp sweep (T=1.0 6/10 -> 0.9 7/10 -> 0.8 8/10) + drift detection
    glm_sweep = [
        {"temperature": 1.0, "score": 0.60, "cjk_count": 2, "loop_count": 1},
        {"temperature": 0.9, "score": 0.70, "cjk_count": 0, "loop_count": 0},
        {"temperature": 0.8, "score": 0.80, "cjk_count": 0, "loop_count": 0},
    ]
    res_drift = evaluate_calibration(
        glm_sweep,
        generation_config={"temperature": 1.0},
        deployment_text='--override-generation-config \'{"temperature": 1.0, "top_p": 0.95}\'',
    )
    check(
        "LT-01 GLM-5.3 detects T*=0.8 and blocks T=1.0 config + deployment drift",
        res_drift["calibrated_temperature"] == 0.8
        and res_drift["disposition"] == "block"
        and {"TEMP_CONFIG_DRIFT", "TEMP_DEPLOYMENT_DRIFT"} <= rules_of(res_drift),
    )
    res_ok = evaluate_calibration(
        glm_sweep,
        generation_config={"temperature": 0.8},
        deployment_text='--override-generation-config \'{"temperature": 0.8, "top_p": 0.95}\'',
    )
    check("LT-01 aligned T*=0.8 config & deployment passes", res_ok["disposition"] == "pass")

    # 2. LT-04: Sidecar regression (7/10 vs 9/10 raw) + mid-session tools[] mutation
    res_sc = evaluate_calibration(
        glm_sweep,
        sidecar_ab={
            "raw_score": 0.90,
            "sidecar_score": 0.70,
            "keep_sidecar": True,
            "mutates_tools_mid_session": True,
        },
    )
    check(
        "LT-04 blocks sidecar underperforming raw & mid-session tools[] mutation",
        res_sc["disposition"] == "block"
        and {"SIDECAR_REGRESSES_RAW", "SIDECAR_MUTATES_TOOLS_KV_WIPE"} <= rules_of(res_sc),
    )

    # 3. LT-03: Canonical sorted-JSON _norm_args
    check(
        "LT-03 norm_args canonicalizes key order & whitespace",
        norm_args('{ "b": 2, "a": 1 }') == norm_args('{"a":1,"b":2}'),
    )

    # 4. LT-03: id:-first ReasoningLRU prevents ct:/tc: retroactive overwrite (KV cache cliff)
    lru = ReasoningLRU()
    lru.record_assistant_message(
        {
            "role": "assistant",
            "content": "Checking status.",
            "reasoning_content": "THINK_TURN_1",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "run_shell", "arguments": '{"cmd": "ps"}'}}
            ],
        }
    )
    lru.record_assistant_message(
        {
            "role": "assistant",
            "content": "Checking status.",
            "reasoning_content": "THINK_TURN_2",
            "tool_calls": [
                {"id": "call_2", "function": {"name": "run_shell", "arguments": '{"cmd": "ps"}'}}
            ],
        }
    )
    hist = [
        {
            "role": "assistant",
            "content": "Checking status.",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "run_shell", "arguments": '{ "cmd": "ps" }'}}
            ],
        },
        {
            "role": "assistant",
            "content": "Checking status.",
            "tool_calls": [
                {"id": "call_2", "function": {"name": "run_shell", "arguments": '{"cmd":"ps"}'}}
            ],
        },
    ]
    n_rest = lru.restore_history(hist)
    check(
        "LT-03 id:-first LRU restores distinct THINK_TURN_1 and THINK_TURN_2 cleanly",
        n_rest == 2
        and hist[0]["reasoning_content"] == "THINK_TURN_1"
        and hist[1]["reasoning_content"] == "THINK_TURN_2",
        f"restored={n_rest}, got={[h.get('reasoning_content') for h in hist]}",
    )

    # 5. LT-02: Zero false positives on Read -> Edit -> Read (different output_hash)
    read_edit_read = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "read", "arguments": '{"p":"a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "v1 content"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c2", "function": {"name": "edit", "arguments": '{"p":"a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "ok"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c3", "function": {"name": "read", "arguments": '{"p":"a.py"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c3", "content": "v2 updated content"},
        ],
    }
    _, tel_ok = apply_loop_guard(read_edit_read)
    check(
        "LT-02 Read->Edit->Read has zero false positive (tier=0)", tel_ok["tier"] == 0, str(tel_ok)
    )

    # 6. LT-02: Tier 1 (same_io=2 -> repetition_penalty=1.10, drop seed, latest-tool-only
    # notice) & Tier 2 (same_io=3 -> tool_choice="none")
    loop2 = {
        "temperature": 0.6,
        "seed": 38421,
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "grep", "arguments": '{"q":"PS5"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "No results"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c2", "function": {"name": "grep", "arguments": '{ "q": "PS5" }'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": "No results"},
        ],
    }
    p1, tel1 = apply_loop_guard(loop2)
    check(
        "LT-02 Tier 1 sets rp=1.10, pp=0.5, temp=1.0, drops seed, keeps msg[1] untouched",
        tel1["tier"] == 1
        and p1["repetition_penalty"] == 1.10
        and p1["presence_penalty"] == 0.5
        and p1["temperature"] == 1.0
        and "seed" not in p1
        and p1["messages"][1]["content"] == "No results"
        and "[Loop guard:" in p1["messages"][3]["content"],
        str((tel1, p1)),
    )

    loop3 = {
        "messages": loop2["messages"]
        + [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c3", "function": {"name": "grep", "arguments": '{"q":"PS5"}'}}
                ],
            },
            {"role": "tool", "tool_call_id": "c3", "content": "No results"},
        ],
    }
    p2, tel2 = apply_loop_guard(loop3)
    check(
        "LT-02 Tier 2 forces tool_choice='none' on 3rd identical I/O cycle",
        tel2["tier"] == 2 and p2.get("tool_choice") == "none",
    )

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks passed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
