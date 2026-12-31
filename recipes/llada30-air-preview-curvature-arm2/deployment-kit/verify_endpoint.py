#!/usr/bin/env python3
"""Standalone readiness verifier for LLaDA3.0-Air-Preview-Derisked (SGLang Self-Spec)."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def post(url: str, payload: dict, timeout: int = 120) -> tuple[dict, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8181")
    ap.add_argument("--model-id", default="LLaDA3.0-Air-Preview-Derisked")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. /health + /v1/models
    with urllib.request.urlopen(f"{base}/health", timeout=30) as r:
        assert r.status == 200
    with urllib.request.urlopen(f"{base}/v1/models", timeout=15) as r:
        models = [m["id"] for m in json.loads(r.read().decode())["data"]]
    assert args.model_id in models, f"{args.model_id} not in {models}"
    print(f"[PASS] /health 200 & /v1/models -> {models}")

    # 2. Math + reasoning separation + Self-Spec usage.tpf
    res, dt = post(f"{base}/v1/chat/completions", {
        "model": args.model_id,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 512,
    })
    msg = res["choices"][0]["message"]
    assert "391" in (msg.get("content") or ""), f"Bad math answer: {msg}"
    assert len(msg.get("reasoning_content") or "") > 0, "Missing reasoning_content"
    print(f"[PASS] math=391 rc_len={len(msg['reasoning_content'])} tpf={res['usage'].get('tpf')} wall={dt:.2f}s")

    # 3. Structured ling3 tool calling
    res, dt = post(f"{base}/v1/chat/completions", {
        "model": args.model_id,
        "messages": [{"role": "user", "content": "Look up CVE-2024-3094 using the lookup_cve tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_cve",
                "description": "Fetch NVD metadata for a CVE identifier.",
                "parameters": {"type": "object", "properties": {"cve_id": {"type": "string"}}, "required": ["cve_id"]},
            },
        }],
        "tool_choice": "auto",
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 1024,
    })
    tcs = res["choices"][0]["message"].get("tool_calls") or []
    assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "lookup_cve", f"Tool call failed: {res}"
    print(f"[PASS] tool_calls={tcs[0]['function']} tpf={res['usage'].get('tpf')} wall={dt:.2f}s")
    print("ALL VERIFICATION CHECKS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
