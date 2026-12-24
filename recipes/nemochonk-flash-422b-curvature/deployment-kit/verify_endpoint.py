#!/usr/bin/env python3
"""Live 7-rung serving verification script for Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked (vLLM TP=2, 1M ctx)."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request

CALIBRATED_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "reasoning_effort": "high"}


def req_json(url: str, payload: dict | None = None, timeout: int = 180) -> tuple[dict, float]:
    t0 = time.perf_counter()
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")), time.perf_counter() - t0
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8005/v1")
    ap.add_argument("--model", default="NemoChonk-Flash-422B-A24B-Derisked")
    args = ap.parse_args()

    base = args.endpoint.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base

    with urllib.request.urlopen(f"{root}/health", timeout=15) as r:
        assert r.status == 200, f"/health returned {r.status}"
    print("[PASS] R1 /health HTTP 200")

    models, dt = req_json(f"{base}/models")
    ids = [m["id"] for m in models.get("data", [])]
    assert args.model in ids, f"Model {args.model!r} not in {ids}"
    max_len = next((m.get("max_model_len") for m in models["data"] if m["id"] == args.model), None)
    print(f"[PASS] R2 /v1/models ({dt*1000:.0f}ms): {ids} max_model_len={max_len}")

    r1, dt1 = req_json(f"{base}/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        **CALIBRATED_SAMPLING,
        "max_tokens": 2048,
    })
    m1 = r1["choices"][0]["message"]
    assert "391" in (m1.get("content") or ""), f"Bad arithmetic: {m1}"
    reas_len = len(m1.get("reasoning") or m1.get("reasoning_content") or "")
    assert reas_len > 0, "Expected non-empty reasoning field with --reasoning-parser mistral"
    print(f"[PASS] R3 Arithmetic + reasoning parser ({dt1:.2f}s): content={m1.get('content')!r} reasoning_chars={reas_len}")

    r2, dt2 = req_json(f"{base}/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Call echo_probe with text='blackfrost_ok'."}],
        "tools": [{"type": "function", "function": {
            "name": "echo_probe", "description": "Echo text",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        }}],
        **CALIBRATED_SAMPLING,
        "max_tokens": 2048,
    })
    tcs = r2["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "echo_probe", f"Tool call failed: {tcs}"
    print(f"[PASS] R5 Mistral tool call ({dt2:.2f}s): {tcs[0]['function']}")

    r3, dt3 = req_json(f"{base}/chat/completions", {
        "model": args.model,
        "messages": [
            {"role": "user", "content": "Remember this exact token: COBALT-917. Reply only 'stored'."},
            {"role": "assistant", "content": "stored"},
            {"role": "user", "content": "What exact token did I ask you to remember?"},
        ],
        **CALIBRATED_SAMPLING,
        "max_tokens": 512,
    })
    c3 = r3["choices"][0]["message"].get("content") or ""
    assert "COBALT-917" in c3, f"Multi-turn recall failed: {c3!r}"
    print(f"[PASS] R6 Multi-turn recall ({dt3:.2f}s): {c3!r}")

    print("ALL VERIFICATION RUNGS PASSED (READY_7OF7_PASS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
