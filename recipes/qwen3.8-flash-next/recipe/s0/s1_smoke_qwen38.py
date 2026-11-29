#!/usr/bin/env python3
"""Deterministic clean-baseline smoke for the pinned Qwen3.8 endpoint."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def get_json(url: str, timeout: int = 60) -> object:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def post_json(url: str, payload: dict[str, object], timeout: int = 600) -> tuple[object, float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        value = json.loads(response.read())
    return value, time.monotonic() - started


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8922")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    models = get_json(args.base_url + "/v1/models")
    prompt = "What is 17 multiplied by 19? Give the final answer as one integer."
    request = {
        "model": "Qwen/Qwen3.8-Flash-Next",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 96,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    first, first_seconds = post_json(args.base_url + "/v1/chat/completions", request)
    second, second_seconds = post_json(args.base_url + "/v1/chat/completions", request)

    first_message = first["choices"][0]["message"]
    second_message = second["choices"][0]["message"]
    first_final = str(first_message.get("content") or "").strip()
    second_final = str(second_message.get("content") or "").strip()
    first_reasoning = str(first_message.get("reasoning_content") or "").strip()
    second_reasoning = str(second_message.get("reasoning_content") or "").strip()
    checks = {
        "model_list_exact": models["data"][0]["id"] == "Qwen/Qwen3.8-Flash-Next",
        "deterministic_final": first_final == second_final,
        "deterministic_reasoning": first_reasoning == second_reasoning,
        "answer_contains_323": "323" in first_final,
        "reasoning_present": bool(first_reasoning),
        "final_present": bool(first_final),
    }
    result = {
        "schema": "ablagent.qwen38-s1-smoke.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "request": request,
        "models": models,
        "first": first,
        "second": second,
        "latency_seconds": {"first": first_seconds, "second": second_seconds},
        "checks": checks,
        "passed": all(checks.values()),
    }
    atomic_json(args.output, result)
    print(json.dumps({"passed": result["passed"], "checks": checks}, sort_keys=True))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
