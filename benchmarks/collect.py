#!/usr/bin/env python3
"""Explicit OpenAI-compatible collector. No redirect, resume, overwrite or telemetry."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from . import contracts as c
    from . import registry
    from .scoring_v2 import row_map, usable
except ImportError:
    import contracts as c
    import registry
    from scoring_v2 import row_map, usable

ROOT = Path(__file__).resolve().parent
COLLECTOR_VERSION = "blackfrost.benchmark-collector.v2"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
REASONING_EFFORTS = ("low", "medium", "high", "max")
MAX_CONCURRENCY = 256


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("redirect refused")


def endpoint_check(endpoint):
    try:
        url = urllib.parse.urlsplit(endpoint)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in endpoint)
        ):
            raise ValueError("invalid endpoint")
        _ = url.port
    except (ValueError, AttributeError) as exc:
        raise ValueError("invalid endpoint") from exc


def parse_headers(values):
    headers = {}
    for value in values:
        if ":" not in value:
            raise ValueError("invalid header")
        key, val = value.split(":", 1)
        key, val = key.strip().lower(), val.strip()
        if (
            not re.fullmatch(r"[a-z0-9!#$%&\'*+.^_`|~-]+", key)
            or key in headers
            or key in {"host", "content-length", "content-type", "transfer-encoding"}
            or any(ord(ch) < 32 or ord(ch) == 127 or ord(ch) > 255 for ch in val)
        ):
            raise ValueError("invalid or duplicate header")
        headers[key] = val
    token = os.environ.get("ABLAGENT_BENCHMARK_TOKEN")
    if token and "authorization" not in headers:
        if any(ord(ch) < 32 or ord(ch) > 126 for ch in token):
            raise ValueError("invalid token encoding")
        headers["authorization"] = f"Bearer {token}"
    return headers


def chat_completion(endpoint, payload, headers):
    endpoint_check(endpoint)
    req = urllib.request.Request(
        endpoint,
        data=c.canonical(payload),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    # Disable environment proxies: credentials go only to the explicit endpoint.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=600) as resp:
        if not 200 <= resp.status < 300:
            raise ValueError("non-success HTTP status")
        data = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("response exceeds byte limit")
        return c.loads(data.decode("utf-8"))


def _nonneg_int(val):
    return val if type(val) is int and val >= 0 else None


def extract_usage(raw):
    """Extract optional token-usage telemetry from a raw completion dict."""
    if not isinstance(raw, dict):
        return None
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        return None
    out = {}
    prompt_tokens = _nonneg_int(usage.get("prompt_tokens"))
    if prompt_tokens is not None:
        out["prompt_tokens"] = prompt_tokens
    completion_tokens = _nonneg_int(usage.get("completion_tokens"))
    if completion_tokens is not None:
        out["completion_tokens"] = completion_tokens
    prompt_details = usage.get("prompt_tokens_details")
    cached_tokens = (
        _nonneg_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, dict)
        else _nonneg_int(usage.get("cached_tokens"))
    )
    if cached_tokens is not None:
        out["cached_tokens"] = cached_tokens
    completion_details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        _nonneg_int(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, dict)
        else _nonneg_int(usage.get("reasoning_tokens"))
    )
    if reasoning_tokens is not None:
        out["reasoning_tokens"] = reasoning_tokens
    return out or None


def extract(raw, model):
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("choices"), list)
        or len(raw["choices"]) != 1
    ):
        raise ValueError("invalid response shape")
    observed = raw.get("model")
    if observed is not None and (not isinstance(observed, str) or observed != model):
        raise ValueError("returned model mismatch")
    choice = raw["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("invalid response choice")
    msg = choice["message"]
    answer_raw = msg.get("content")
    rc_raw = msg.get("reasoning_content")
    r_raw = msg.get("reasoning")
    if answer_raw is not None and not isinstance(answer_raw, str):
        raise ValueError("non-text response")
    if rc_raw is not None and not isinstance(rc_raw, str):
        raise ValueError("non-text response")
    if r_raw is not None and not isinstance(r_raw, str):
        raise ValueError("non-text response")
    answer = answer_raw or ""
    reasoning = rc_raw or r_raw or ""
    finish = choice.get("finish_reason")
    if finish not in ("stop", "length"):
        raise ValueError("unsupported finish reason")
    return answer, reasoning, finish, observed


def _build_payload(model, prompt, settings, seed, enable_thinking, reasoning_effort):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        **{k: settings[k] for k in ("temperature", "top_p", "max_tokens")},
    }
    if seed is not None:
        payload["seed"] = seed
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def _fetch_record(position, rid, row, identity, settings, args, headers):
    enable_thinking = getattr(args, "enable_thinking", None)
    reasoning_effort = getattr(args, "reasoning_effort", None)
    payload = _build_payload(
        args.model, row["prompt"], settings, args.seed, enable_thinking, reasoning_effort
    )
    rec = {
        "schema": "blackfrost.benchmark-response.v2",
        **identity,
        "row_id": rid,
        "sequence": position,
        "requested_settings": settings,
        "observed_settings": {
            "model_id": None,
            "chat_template": None,
            "thinking_mode": "unknown",
        },
        "collector_version": COLLECTOR_VERSION,
        "response_text": "",
        "answer_text": "",
        "reasoning_text": "",
        "finish_reason": "error",
        "status": "error",
    }
    t0 = time.monotonic()
    try:
        raw = chat_completion(args.endpoint, payload, headers)
        latency_ms = round(max(0.0, (time.monotonic() - t0) * 1000.0), 3)
        answer, reasoning, finish, observed = extract(raw, args.model)
        usage = extract_usage(raw)
        rec.update(
            response_text=c.canonical(raw).decode("utf-8"),
            answer_text=answer,
            reasoning_text=reasoning,
            finish_reason=finish,
            status="ok" if finish == "stop" else "truncated",
            latency_ms=latency_ms,
        )
        if usage is not None:
            rec["usage"] = usage
        rec["observed_settings"]["model_id"] = observed
    except (OSError, ValueError, UnicodeError, RecursionError):
        # Never persist exception text, URL, headers or a malformed server body.
        print(f"COLLECT: row {position + 1} ERROR", file=sys.stderr)
    return rec


def collect(args):
    endpoint_check(args.endpoint)
    headers = parse_headers(args.header)
    concurrency = getattr(args, "concurrency", 1)
    enable_thinking = getattr(args, "enable_thinking", None)
    reasoning_effort = getattr(args, "reasoning_effort", None)
    if (
        not c.finite(args.temperature)
        or not 0 <= args.temperature <= 2
        or not c.finite(args.top_p)
        or not 0 < args.top_p <= 1
        or type(args.max_tokens) is not int
        or args.max_tokens < 1
        or type(concurrency) is not int
        or not 1 <= concurrency <= MAX_CONCURRENCY
        or (enable_thinking is not None and not isinstance(enable_thinking, bool))
        or (reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS)
        or not re.fullmatch("[0-9a-f]{64}", args.model_digest)
        or not args.run_id.strip()
        or not args.model.strip()
        or not args.chat_template.strip()
    ):
        raise ValueError("invalid collection settings/identity")
    rows = row_map(registry.rows(ROOT, args.corpus))
    items = list(rows.items())
    corpus_sha = registry.load(ROOT)[args.corpus]["sha256"]
    settings = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "chat_template": args.chat_template,
        "thinking_mode": args.thinking_mode,
    }
    if enable_thinking is not None:
        settings["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        settings["reasoning_effort"] = reasoning_effort
    identity = {
        "run_id": args.run_id,
        "model_id": args.model,
        "model_digest": args.model_digest,
        "corpus_id": args.corpus,
        "corpus_sha256": corpus_sha,
    }
    completion = Path(str(args.out) + ".complete.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if completion.exists() or completion.is_symlink():
        raise ValueError("completion path already exists")
    errors = 0
    written_hash = hashlib.sha256()

    def _emit(output, rec):
        nonlocal errors
        c.validate(rec, "responses")
        errors += not usable(rec)
        encoded = c.canonical(rec) + b"\n"
        output.write(encoded)
        written_hash.update(encoded)
        output.flush()
        os.fsync(output.fileno())

    # Exclusive creation also refuses dangling symlinks. Interruptions leave incomplete output.
    with args.out.open("xb") as output:
        if concurrency == 1:
            for position, (rid, row) in enumerate(items):
                rec = _fetch_record(position, rid, row, identity, settings, args, headers)
                _emit(output, rec)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                pending = {}
                next_submit = 0
                total = len(items)
                while next_submit < total and len(pending) < concurrency:
                    rid, row = items[next_submit]
                    pending[next_submit] = pool.submit(
                        _fetch_record, next_submit, rid, row, identity, settings, args, headers
                    )
                    next_submit += 1
                try:
                    for position in range(total):
                        rec = pending.pop(position).result()
                        if next_submit < total:
                            rid, row = items[next_submit]
                            pending[next_submit] = pool.submit(
                                _fetch_record,
                                next_submit,
                                rid,
                                row,
                                identity,
                                settings,
                                args,
                                headers,
                            )
                            next_submit += 1
                        _emit(output, rec)
                except BaseException:
                    for fut in pending.values():
                        fut.cancel()
                    raise
    if c.sha256(args.out) != written_hash.hexdigest():
        raise ValueError("response output changed during collection")
    receipt = {
        "schema": "blackfrost.benchmark-completion.v2",
        **identity,
        "responses_sha256": written_hash.hexdigest(),
        "rows": len(rows),
        "errors": errors,
        "complete": True,
        "release_eligible": False,
    }
    c.validate(receipt, "completion")
    with completion.open("xb") as output:
        output.write(c.canonical(receipt) + b"\n")
        output.flush()
        os.fsync(output.fileno())
    return receipt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True, choices=sorted(registry.IDS))
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-digest", required=True, help="operator-asserted checkpoint SHA-256")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--chat-template", default="model-default", help="intent only; not enforced")
    ap.add_argument(
        "--thinking-mode",
        choices=["on", "off", "intrinsic", "unknown"],
        default="unknown",
        help="intent only; not enforced",
    )
    thinking_group = ap.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="send chat_template_kwargs.enable_thinking=true",
    )
    thinking_group.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="send chat_template_kwargs.enable_thinking=false",
    )
    ap.add_argument(
        "--reasoning-effort",
        choices=list(REASONING_EFFORTS),
        default=None,
        help="send reasoning_effort parameter when supported by the server",
    )
    ap.add_argument("--header", action="append", default=[])
    args = ap.parse_args()
    try:
        receipt = collect(args)
    except (ValueError, OSError, UnicodeError):
        print(
            "COLLECT: FAIL — invalid input or IO failure; output may be incomplete", file=sys.stderr
        )
        return 1
    print(f"COLLECT: complete; sha256={receipt['responses_sha256']}; errors={receipt['errors']}")
    return 0 if receipt["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
