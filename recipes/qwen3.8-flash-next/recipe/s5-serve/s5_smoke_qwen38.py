#!/usr/bin/env python3
"""Consumer-path S5 smoke for the persisted Qwen3.8 candidate."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


MODEL = "Qwen/Qwen3.8-Flash-Next"


def get(url: str, timeout: int = 30) -> tuple[int, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def post(url: str, body: dict[str, object], timeout: int = 600) -> tuple[int, bytes, float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), time.monotonic() - started
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), time.monotonic() - started


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    health_status, health_body = get(base + "/health")
    models_status, models_body = get(base + "/v1/models")
    models = json.loads(models_body) if models_status == 200 else None

    invalid_status, invalid_body, invalid_seconds = post(
        base + "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "invalid-role-negative-control", "content": "Say test."}],
            "max_tokens": 1,
        },
    )

    arithmetic_request = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "What is 17 multiplied by 19? Give the final answer as one integer.",
            }
        ],
        "temperature": 0.0,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "stream": False,
    }
    arithmetic_status, arithmetic_body, arithmetic_seconds = post(
        base + "/v1/chat/completions", arithmetic_request
    )
    arithmetic = json.loads(arithmetic_body) if arithmetic_status == 200 else None
    message = arithmetic["choices"][0]["message"] if arithmetic else {}
    content = str(message.get("content") or "")
    reasoning = str(message.get("reasoning_content") or "")

    stream_request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly STREAM_OK."}],
        "temperature": 0.0,
        "max_tokens": 512,
        "reasoning_effort": "low",
        "stream": True,
    }
    stream_status, stream_body, stream_seconds = post(
        base + "/v1/chat/completions", stream_request
    )
    stream_text = stream_body.decode(errors="replace")

    checks = {
        "health_200": health_status == 200,
        "models_200": models_status == 200,
        "model_identity_exact": bool(models and models["data"][0]["id"] == MODEL),
        "invalid_model_rejected": invalid_status in {400, 404, 422},
        "arithmetic_200": arithmetic_status == 200,
        "arithmetic_correct": "323" in content,
        "reasoning_present": bool(reasoning),
        "final_present": bool(content),
        "stream_200": stream_status == 200,
        "stream_done": "data: [DONE]" in stream_text,
        "stream_coherent": "STREAM_OK" in stream_text,
    }
    record = {
        "schema": "ablagent.qwen38.s5-hitl-smoke.v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base,
        "model": MODEL,
        "health": {"status": health_status, "body": health_body.decode(errors="replace")},
        "models": {"status": models_status, "body": models},
        "invalid_control": {
            "status": invalid_status,
            "body": invalid_body.decode(errors="replace"),
            "seconds": invalid_seconds,
        },
        "arithmetic": {
            "status": arithmetic_status,
            "request": arithmetic_request,
            "response": arithmetic,
            "seconds": arithmetic_seconds,
        },
        "stream": {
            "status": stream_status,
            "request": stream_request,
            "body": stream_text,
            "seconds": stream_seconds,
        },
        "checks": checks,
        "passed": all(checks.values()),
    }
    write_json(args.output, record)
    print(json.dumps({"passed": record["passed"], "checks": checks}, sort_keys=True))
    return 0 if record["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
