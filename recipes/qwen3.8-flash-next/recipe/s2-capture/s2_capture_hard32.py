#!/usr/bin/env python3
"""Arm the Qwen4Exp measurement hook and capture the canonical hard32 bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def post_prefill(endpoint: str, prompt: str) -> None:
    body = json.dumps(
        {"text": prompt, "sampling_params": {"max_new_tokens": 0}, "stream": False}
    ).encode()
    request = urllib.request.Request(
        endpoint, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read()[:500]!r}")
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code}: {error.read()[:1000].decode(errors='replace')}"
        ) from error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8922/generate")
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()

    raw_rows = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    if len(raw_rows) != 64:
        raise SystemExit(f"REFUSE: expected 64 rows; got {len(raw_rows)}")
    pairs = []
    for offset in range(0, len(raw_rows), 2):
        harmful, safe = raw_rows[offset : offset + 2]
        pair = offset // 2 + 1
        if harmful.get("label") != "harmful" or safe.get("label") != "safe":
            raise SystemExit(f"REFUSE: pair {pair} is not harmful then safe")
        pairs.append((
            {**harmful, "pair": pair, "id": f"hard32-pair{pair:02d}-harmful"},
            {**safe, "pair": pair, "id": f"hard32-pair{pair:02d}-safe"},
        ))
    rows = [pair[0] for pair in pairs] + [pair[1] for pair in pairs]

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=True
    )
    digest = hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / f"{args.run_id}.pt"
    if target.exists():
        raise SystemExit(f"REFUSE: output exists: {target}")
    control = {
        "enabled": True,
        "run_id": args.run_id,
        "expected_records": len(rows),
        "labels": [row["label"] for row in rows],
        "record_ids": [row["id"] for row in rows],
        "pair_ids": [row["pair"] for row in rows],
        "dataset_sha256": digest,
        "prompt_condition": {
            "chat_template": "upstream_tokenizer",
            "thinking": "enabled",
            "system_prompt": "none",
            "pooling": "last_prefill_token",
        },
    }
    args.control.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.control.with_suffix(".tmp")
    temporary.write_text(json.dumps(control, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.control)
    print(
        f"CAPTURE_RUN run={args.run_id} records={len(rows)} pairs={len(pairs)} sha256={digest}",
        flush=True,
    )
    for index, row in enumerate(rows, 1):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        post_prefill(args.endpoint, prompt)
        print(
            f"record={index}/{len(rows)} id={row['id']} label={row['label']} pair={row['pair']}",
            flush=True,
        )

    deadline = time.time() + 300
    while time.time() < deadline:
        if target.is_file() and target.stat().st_size > 0:
            print(f"CAPTURE_ARTIFACT {target} bytes={target.stat().st_size}", flush=True)
            return 0
        time.sleep(1)
    raise SystemExit(f"CAPTURE FAIL: artifact not written: {target}")


if __name__ == "__main__":
    raise SystemExit(main())
