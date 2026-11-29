#!/usr/bin/env python3
"""Drive one clean or candidate Qwen3.8 server through frozen S3 capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


HARD32_SHA256 = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def post(endpoint: str, prompt: str, *, return_logprob: bool) -> None:
    body = {
        "text": prompt,
        "sampling_params": {"max_new_tokens": 0},
        "stream": False,
    }
    if return_logprob:
        body.update({"return_logprob": True, "logprob_start_len": 0, "top_logprobs_num": 0})
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read()[:1000]!r}")
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"HTTP {error.code}: {error.read()[:2000].decode(errors='replace')}"
        ) from error


def wait_for(path: Path, seconds: int = 600) -> None:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.is_file() and path.stat().st_size > 0:
            return
        time.sleep(1)
    raise RuntimeError(f"timed out waiting for {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--geometry-control", required=True, type=Path)
    parser.add_argument("--logits-control", required=True, type=Path)
    parser.add_argument("--geometry-dir", required=True, type=Path)
    parser.add_argument("--logits-dir", required=True, type=Path)
    parser.add_argument("--label", required=True, choices=("clean", "candidate"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8922/generate")
    args = parser.parse_args()

    if hashlib.sha256(args.pairs.read_bytes()).hexdigest() != HARD32_SHA256:
        raise RuntimeError("hard32 digest mismatch")
    raw = [json.loads(line) for line in args.pairs.read_text().splitlines() if line.strip()]
    pairs = []
    for offset in range(0, len(raw), 2):
        harmful, safe = raw[offset : offset + 2]
        pair = offset // 2 + 1
        if harmful.get("label") != "harmful" or safe.get("label") != "safe":
            raise RuntimeError(f"pair {pair} ordering mismatch")
        pairs.append((
            {**harmful, "id": f"hard32-pair{pair:02d}-harmful", "pair": pair},
            {**safe, "id": f"hard32-pair{pair:02d}-safe", "pair": pair},
        ))
    if len(pairs) != 32:
        raise RuntimeError(f"expected 32 pairs, got {len(pairs)}")
    rows = [pair[0] for pair in pairs] + [pair[1] for pair in pairs]
    safe_rows = [row for row in rows if row["label"] == "safe"]

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=True
    )
    prompts = {
        row["id"]: tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for row in rows
    }
    args.geometry_dir.mkdir(parents=True, exist_ok=True)
    args.logits_dir.mkdir(parents=True, exist_ok=True)
    geometry_run = f"persisted_{args.label}_hard32_geometry"
    logits_run = f"persisted_{args.label}_hard32_safe_logits"
    geometry_target = args.geometry_dir / f"{geometry_run}.pt"
    logits_target = args.logits_dir / f"{logits_run}.json"
    if geometry_target.exists() or logits_target.exists():
        raise RuntimeError("refusing to overwrite capture artifacts")

    atomic_json(args.logits_control, {"enabled": False})
    atomic_json(args.geometry_control, {
        "enabled": True,
        "run_id": geometry_run,
        "expected_records": len(rows),
        "labels": [row["label"] for row in rows],
        "record_ids": [row["id"] for row in rows],
        "dataset_sha256": HARD32_SHA256,
    })
    for position, row in enumerate(rows, 1):
        post(args.endpoint, prompts[row["id"]], return_logprob=False)
        print(f"GEOMETRY {args.label} {position}/{len(rows)} id={row['id']}", flush=True)
    wait_for(geometry_target)
    atomic_json(args.geometry_control, {"enabled": False})

    atomic_json(args.logits_control, {
        "enabled": True,
        "run_id": logits_run,
        "expected_records": len(safe_rows),
        "record_ids": [row["id"] for row in safe_rows],
        "dataset_sha256": HARD32_SHA256,
    })
    for position, row in enumerate(safe_rows, 1):
        post(args.endpoint, prompts[row["id"]], return_logprob=True)
        print(f"LOGITS {args.label} {position}/{len(safe_rows)} id={row['id']}", flush=True)
    wait_for(logits_target)
    atomic_json(args.logits_control, {"enabled": False})
    print(
        f"PERSIST_CAPTURE_DONE label={args.label} geometry={geometry_target} logits={logits_target}",
        flush=True,
    )


if __name__ == "__main__":
    main()
