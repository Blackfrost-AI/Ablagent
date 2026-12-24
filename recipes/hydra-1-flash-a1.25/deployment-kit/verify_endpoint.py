#!/usr/bin/env python3
"""Live serving verification script for HYDRA-1-FLASH-DERISKED (SGLang TP=2)."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request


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
    ap.add_argument("--endpoint", default="http://127.0.0.1:8004/v1")
    ap.add_argument("--model", default="HYDRA-1-FLASH-DERISKED")
    args = ap.parse_args()

    base = args.endpoint.rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base

    with urllib.request.urlopen(f"{root}/health", timeout=15) as r:
        assert r.status == 200, f"/health returned {r.status}"
    print("[PASS] /health HTTP 200")

    models, dt = req_json(f"{base}/models")
    ids = [m["id"] for m in models.get("data", [])]
    assert args.model in ids, f"Model {args.model!r} not in {ids}"
    print(f"[PASS] /v1/models ({dt*1000:.0f}ms): {ids}")

    r1, dt1 = req_json(f"{base}/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 2048,
    })
    m1 = r1["choices"][0]["message"]
    assert "391" in (m1.get("content") or ""), f"Bad arithmetic: {m1}"
    print(f"[PASS] Arithmetic smoke ({dt1:.2f}s): content={m1.get('content')!r} rc_len={len(m1.get('reasoning_content') or '')}")

    r2, dt2 = req_json(f"{base}/chat/completions", {
        "model": args.model,
        "messages": [{"role": "user", "content": "Call echo_probe with text='hydra_ok'."}],
        "tools": [{"type": "function", "function": {
            "name": "echo_probe", "description": "Echo text",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        }}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 2048,
    })
    tcs = r2["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "echo_probe", f"Tool call failed: {tcs}"
    print(f"[PASS] glm47 tool call ({dt2:.2f}s): {tcs[0]['function']}")

    print("ALL VERIFICATION RUNGS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
