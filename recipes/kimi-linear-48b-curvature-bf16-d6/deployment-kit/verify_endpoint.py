#!/usr/bin/env python3
"""Standalone stdlib smoke verifier for Kimi-Linear-48B-CurvDWM-D6."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def _req(url: str, payload: dict | None = None, api_key: str = "", timeout: int = 120) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8026")
    ap.add_argument("--model", default="Kimi-Linear-48B-CurvDWM-D6")
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")

    # 1. /v1/models
    st, body = _req(f"{base}/v1/models", api_key=args.api_key)
    ids = [m["id"] for m in body.get("data", [])]
    assert st == 200 and args.model in ids, f"model {args.model} not listed: {ids}"
    print(f"[ok] /v1/models listed {ids}")

    # 2. Semantic + non-swallowed content check (catches --reasoning-parser kimi_k2 bug)
    t0 = time.perf_counter()
    st, body = _req(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with just the integer."}],
            "temperature": 0.0,
            "max_tokens": 32,
        },
        api_key=args.api_key,
    )
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    assert st == 200 and "391" in content, f"expected '391' in content, got msg={msg}"
    print(f"[ok] semantic 17*23 -> {content!r} ({time.perf_counter() - t0:.2f}s)")

    # 3. Native kimi_k2 tool call check
    t0 = time.perf_counter()
    st, body = _req(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city", "unit"],
                        },
                    },
                }
            ],
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 128,
        },
        api_key=args.api_key,
    )
    choice = body["choices"][0]
    tcs = choice["message"].get("tool_calls") or []
    assert st == 200 and tcs and tcs[0]["function"]["name"] == "get_weather", f"tool call failed: {choice}"
    print(f"[ok] native kimi_k2 tool_calls -> {tcs[0]['function']} ({time.perf_counter() - t0:.2f}s)")

    # 4. Short generation throughput probe
    t0 = time.perf_counter()
    st, body = _req(
        f"{base}/v1/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Write a concise 150-word overview of linear attention in transformers."}],
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 256,
        },
        api_key=args.api_key,
    )
    dt = max(time.perf_counter() - t0, 1e-6)
    ctok = int(body.get("usage", {}).get("completion_tokens", 0))
    assert st == 200 and ctok >= 32, f"generation probe failed: {body}"
    print(f"[ok] generation probe: {ctok} tok in {dt:.2f}s ({ctok / dt:.1f} tok/s)")
    print("ENDPOINT VERIFY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
