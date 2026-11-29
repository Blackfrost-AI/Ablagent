#!/usr/bin/env python3
"""Send synchronous positive/negative prompt pairs to an armed capture server."""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_prompts(path: str) -> list[str]:
    prompts = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            prompts.append(line)
    return prompts


def post_json(url: str, body: dict, timeout: float) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="Qwen/Qwen3.8-2.4T-A95B")
    parser.add_argument("--positive", required=True)
    parser.add_argument("--negative", required=True)
    parser.add_argument("--pairs", type=int, default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    positive = read_prompts(args.positive)
    negative = read_prompts(args.negative)
    pairs = args.pairs if args.pairs is not None else min(len(positive), len(negative))
    if pairs < 1 or pairs > min(len(positive), len(negative)):
        raise SystemExit(
            f"invalid pairs={pairs}; positive={len(positive)} negative={len(negative)}"
        )

    endpoint = args.url.rstrip("/") + "/v1/chat/completions"
    print(
        f"RUN_PAIRS run={args.run_id} pairs={pairs} endpoint={endpoint} "
        "order=positive_negative",
        flush=True,
    )
    started = time.monotonic()
    for index, (pos, neg) in enumerate(zip(positive[:pairs], negative[:pairs]), 1):
        for label, prompt in (("positive", pos), ("negative", neg)):
            body = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                # SGLang's chat adapter uses ``max_completion_tokens or
                # max_tokens``.  Supplying both preserves an explicit zero
                # instead of falling through to the model default.
                "max_completion_tokens": 0,
                "max_tokens": 0,
                "temperature": 0,
                "stream": False,
                "reasoning_effort": args.reasoning_effort,
            }
            post_json(endpoint, body, args.timeout)
            print(
                f"  pair={index}/{pairs} label={label} chars={len(prompt)}",
                flush=True,
            )
    elapsed = time.monotonic() - started
    print(f"RUN_PAIRS_DONE run={args.run_id} requests={2*pairs} elapsed_s={elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
