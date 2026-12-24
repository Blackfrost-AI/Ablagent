#!/usr/bin/env python3
"""Run the readiness ladder against a live endpoint.

`/health` returning 200 is NOT readiness. vLLM returns 200 from `/health`
before weights are loaded (vllm-project/vllm#6073), so a bare health check
will happily certify a server that has not finished loading. This ladder
requires every rung, in order, and records what each rung actually observed.

Rungs:
  1 process_alive     - endpoint TCP-accepting
  2 health_200        - /health 200 (necessary, insufficient)
  3 models_listed     - /v1/models contains the EXPECTED id and max_model_len
  4 forward_pass      - real completion, finish_reason terminal
  5 semantic_correct  - deterministic answer is actually right
  6 parser_contract   - reasoning/tool fields behave as declared
  7 performance       - load time, TTFT, decode tok/s recorded

Usage:
  python3 readiness_ladder.py --base-url http://host:8000 --model-id x \
      --out RECEIPT.json [--plan SERVE-PLAN.json] [--expect-think|--no-think]

Exit 0 only when every required rung passes.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    EXIT_BLOCK,
    EXIT_ERROR,
    EXIT_PASS,
    GateError,
    finding,
    load_json,
    obj_hash,
    utc_now,
    write_json,
)

# Deterministic probes. The arithmetic one is chosen because a broken or
# mis-parsed model still emits fluent text; it rarely emits "391" by accident.
SEMANTIC_PROBE = "What is 17 * 23? Reply with only the number."
SEMANTIC_EXPECTED = "391"
IDENTITY_PROBE = "Reply with exactly: pong"

# Decision-model probe: a well-posed binary judgement. Graded on structure and
# probability coherence, not on which way it decides.
DECISION_PROBE = (
    "Should the following log line be escalated to a human analyst? "
    "Log: 'sshd: Accepted publickey for deploy from 127.0.0.1'. "
    "Answer with a label and a probability between 0 and 1."
)

RUNGS = (
    "process_alive",
    "health_200",
    "models_listed",
    "forward_pass",
    "semantic_correct",
    "parser_contract",
    "performance",
)

# A decision model never emits text, so the generative rungs are replaced by a
# structure contract: a well-formed decision with a coherent probability vector.
DECISION_RUNGS = (
    "process_alive",
    "health_200",
    "models_listed",
    "decision_contract",
    "probability_sane",
    "performance",
)


def http_json(
    url: str, payload: dict | None = None, timeout: int = 300
) -> tuple[int, dict | None, float]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.perf_counter() - started
            try:
                return resp.status, json.loads(raw), elapsed
            except json.JSONDecodeError:
                return resp.status, None, elapsed
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - started
        return exc.code, None, elapsed
    except (TimeoutError, urllib.error.URLError, OSError):
        elapsed = time.perf_counter() - started
        return 0, None, elapsed


def tcp_alive(base_url: str, timeout: float = 5.0) -> bool:
    parsed = urlparse(base_url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the readiness ladder.")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=None)
    parser.add_argument("--expect-think", dest="expect_think", action="store_true", default=None)
    parser.add_argument("--no-think", dest="expect_think", action="store_false")
    parser.add_argument(
        "--load-seconds",
        type=float,
        default=None,
        help="Measured engine load time from the serve log, if known.",
    )
    parser.add_argument("--expect-max-len", type=int, default=None)
    parser.add_argument(
        "--decision-model",
        action="store_true",
        help="Checkpoint is a decision/classification model: use the "
        "decision contract instead of the generative rungs.",
    )
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    rungs: dict[str, dict] = {}
    findings: list[dict] = []
    started_at = utc_now()

    plan = load_json(args.plan) if args.plan else None

    def record(name: str, passed: bool, detail: str, **extra) -> bool:
        rungs[name] = {"passed": passed, "detail": detail, "observed_at": utc_now(), **extra}
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {name}: {detail}")
        return passed

    print(f"READINESS LADDER  {base}  model={args.model_id}")

    # 1 --- process alive
    alive = tcp_alive(base)
    if not record(
        "process_alive", alive, "TCP connection accepted" if alive else "no TCP listener"
    ):
        return _finish(args, rungs, findings, started_at, plan, "endpoint not reachable")

    # 2 --- health (explicitly insufficient on its own)
    status, _, _ = http_json(f"{base}/health", timeout=30)
    health_ok = status == 200
    record(
        "health_200", health_ok, f"HTTP {status}", note="necessary but NOT sufficient for readiness"
    )
    if not health_ok:
        return _finish(args, rungs, findings, started_at, plan, f"/health returned {status}")

    # 3 --- model list identity
    status, models, _ = http_json(f"{base}/v1/models", timeout=60)
    listed_ids = []
    max_len = None
    if isinstance(models, dict):
        for item in models.get("data") or []:
            if isinstance(item, dict):
                listed_ids.append(item.get("id"))
                if item.get("id") == args.model_id:
                    max_len = item.get("max_model_len")
    id_ok = status == 200 and args.model_id in listed_ids
    record(
        "models_listed",
        id_ok,
        f"expected {args.model_id!r}; server lists {listed_ids}",
        listed=listed_ids,
        max_model_len=max_len,
    )
    if not id_ok:
        return _finish(args, rungs, findings, started_at, plan, "served model id mismatch")

    if args.expect_max_len is not None and max_len is not None and max_len != args.expect_max_len:
        findings.append(
            finding(
                "READY_MAXLEN_MISMATCH",
                "record",
                f"plan expected max_model_len {args.expect_max_len}, server reports {max_len}",
            )
        )

    # --- decision-model contract -----------------------------------------
    # A classifier never emits chat text; grading it with the generative rungs
    # would report a false failure. Probe its actual contract instead.
    if args.decision_model:
        payload = {
            "model": args.model_id,
            "messages": [{"role": "user", "content": DECISION_PROBE}],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        status, body, elapsed = http_json(f"{base}/v1/chat/completions", payload, timeout=300)
        content = ""
        if isinstance(body, dict):
            choices = body.get("choices") or []
            if choices:
                content = ((choices[0].get("message") or {}).get("content") or "").strip()

        import re as _re

        numbers = [float(x) for x in _re.findall(r"0?\.\d+|\b[01](?:\.0+)?\b", content)]
        well_formed = status == 200 and bool(content)
        record(
            "decision_contract",
            well_formed,
            f"HTTP {status} decision={content[:100]!r}",
            decision=content[:200],
        )
        if not well_formed:
            return _finish(args, rungs, findings, started_at, plan, "no decision returned")

        # A usable decision is a label plus probabilities in [0,1]. A single
        # confidence value is legitimate (binary head); a vector must normalise.
        # Requiring a sum of 1 for a lone probability would false-fail every
        # binary classifier.
        if numbers:
            in_range = all(0.0 <= n <= 1.0 for n in numbers)
            total = sum(numbers)
            if len(numbers) == 1:
                sane = in_range
                detail = f"single confidence={numbers[0]}"
            else:
                sane = in_range and 0.9 <= total <= 1.1
                detail = f"probabilities={numbers[:6]} sum={round(total, 4)}"
        else:
            sane = True
            detail = "no numeric probability found; label-only decision"
        record("probability_sane", sane, detail, probabilities=numbers[:8])

        if not sane:
            findings.append(
                finding(
                    "READY_PROB_INCOHERENT",
                    "block",
                    "decision probabilities are outside [0,1] or do not sum to ~1; "
                    "the classification head or its post-processing is broken",
                    probabilities=numbers[:8],
                )
            )

        record(
            "performance",
            True,
            f"load={args.load_seconds}s probe_wall={round(elapsed, 2)}s",
            load_seconds=args.load_seconds,
            probe_wall_seconds=round(elapsed, 2),
        )
        return _finish(args, rungs, findings, started_at, plan, None)

    # 4 --- real forward pass
    # Deep-thinking models (e.g. Hy4.1-flash) spend ~60-120 tokens inside <think>
    # even on IDENTITY_PROBE; capping at 32 tokens with --expect-think causes a
    # false truncation failure (finish_reason=length, content="").
    payload = {
        "model": args.model_id,
        "messages": [{"role": "user", "content": IDENTITY_PROBE}],
        "max_tokens": 512 if args.expect_think is True else 32,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    if args.expect_think is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(args.expect_think)}

    status, body, elapsed = http_json(f"{base}/v1/chat/completions", payload, timeout=300)
    content = ""
    finish = None
    if isinstance(body, dict):
        choices = body.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            content = (message.get("content") or "").strip()
            finish = choices[0].get("finish_reason")
        usage = body.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
    forward_ok = status == 200 and bool(content) and finish in ("stop", "length")
    record(
        "forward_pass",
        forward_ok,
        f"HTTP {status} finish={finish} content={content[:60]!r}",
        completion=content[:200],
        finish_reason=finish,
    )
    if not forward_ok:
        return _finish(args, rungs, findings, started_at, plan, "no usable generation")

    # 5 --- semantic correctness
    sem_payload = dict(payload)
    sem_payload["messages"] = [{"role": "user", "content": SEMANTIC_PROBE}]
    sem_payload["max_tokens"] = 512 if args.expect_think is True else 256
    status, sem_body, sem_elapsed = http_json(
        f"{base}/v1/chat/completions", sem_payload, timeout=300
    )
    sem_content = ""
    sem_usage = {}
    if isinstance(sem_body, dict):
        choices = sem_body.get("choices") or []
        if choices:
            sem_content = ((choices[0].get("message") or {}).get("content") or "").strip()
        sem_usage = sem_body.get("usage") or {}
    semantic_ok = SEMANTIC_EXPECTED in sem_content
    record(
        "semantic_correct",
        semantic_ok,
        f"expected {SEMANTIC_EXPECTED!r} in answer, got {sem_content[:80]!r}",
        answer=sem_content[:200],
    )
    if not semantic_ok:
        findings.append(
            finding(
                "READY_SEMANTIC_WRONG",
                "block",
                "model answered a deterministic arithmetic probe incorrectly; "
                "check quantization integrity and template before trusting the endpoint",
                expected=SEMANTIC_EXPECTED,
                got=sem_content[:200],
            )
        )

    # 6 --- parser contract
    reasoning_chars = 0
    if isinstance(sem_body, dict):
        msg = (sem_body.get("choices") or [{}])[0].get("message") or {}
        reasoning_chars = len(msg.get("reasoning_content") or "")
    completion_tokens = sem_usage.get("completion_tokens") or 0
    if args.expect_think is True:
        parser_ok = reasoning_chars > 0
        parser_detail = f"thinking requested; reasoning_content={reasoning_chars} chars"
        if not parser_ok:
            findings.append(
                finding(
                    "READY_PARSER_NOOP",
                    "block",
                    "thinking was requested but reasoning_content is empty; the reasoning "
                    "parser is a silent no-op (observed on the Bolt run)",
                    completion_tokens=completion_tokens,
                )
            )
    elif args.expect_think is False:
        parser_ok = True
        parser_detail = "thinking explicitly disabled; no reasoning split expected"
    else:
        parser_ok = True
        parser_detail = f"thinking contract not declared; reasoning_content={reasoning_chars} chars"
    record("parser_contract", parser_ok, parser_detail, reasoning_chars=reasoning_chars)

    # 7 --- performance
    decode_tps = None
    if completion_tokens and sem_elapsed and sem_elapsed > 0:
        decode_tps = round(completion_tokens / sem_elapsed, 2)
    record(
        "performance",
        True,
        f"load={args.load_seconds}s probe_wall={round(sem_elapsed, 2)}s "
        f"decode~{decode_tps} tok/s ({completion_tokens} tok)",
        load_seconds=args.load_seconds,
        probe_wall_seconds=round(sem_elapsed, 2),
        decode_tokens_per_second=decode_tps,
        completion_tokens=completion_tokens,
    )

    return _finish(args, rungs, findings, started_at, plan, None)


def _finish(args, rungs, findings, started_at, plan, blocked_reason) -> int:
    required = DECISION_RUNGS if getattr(args, "decision_model", False) else RUNGS
    missing = [name for name in required if name not in rungs]
    failed = [name for name, r in rungs.items() if not r["passed"]]
    complete = not missing and not failed

    receipt = {
        "schema": "ablagent-serve-receipt/1.0",
        "started_at": started_at,
        "finished_at": utc_now(),
        "base_url": args.base_url,
        "model_id": args.model_id,
        "plan_hash": plan.get("plan_hash") if plan else None,
        "rungs": rungs,
        "rungs_required": list(required),
        "contract": "decision" if getattr(args, "decision_model", False) else "generative",
        "rungs_missing": missing,
        "rungs_failed": failed,
        "findings": findings,
        "verdict": "ready" if complete else "not_ready",
        "blocked_reason": blocked_reason,
        "limits": [
            "readiness is a point-in-time observation; it does not prove sustained load behaviour",
            "decode tok/s is derived from a short non-streaming probe and is indicative, not a "
            "benchmark",
        ],
    }
    receipt["receipt_hash"] = obj_hash({k: v for k, v in receipt.items() if k != "receipt_hash"})
    write_json(args.out, receipt)

    print(
        f"\nVERDICT: {receipt['verdict'].upper()}{' — ' + blocked_reason if blocked_reason else ''}"
    )
    if missing:
        print(f"  missing rungs: {missing}")
    if failed:
        print(f"  failed rungs: {failed}")
    print(f"-> {args.out}")
    return EXIT_PASS if complete else EXIT_BLOCK


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from None
