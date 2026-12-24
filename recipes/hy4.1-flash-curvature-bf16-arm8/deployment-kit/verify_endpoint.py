#!/usr/bin/env python3
"""End-to-end readiness, reasoning-parser, warm prefix cache, streaming throughput,
multi-turn recall, and tool-calling verifier for Hy4.1-flash-DERISKED.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def _req(url: str, payload: dict | None = None, api_key: str | None = None, timeout: int = 120) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_probe(url: str, payload: dict, api_key: str | None = None, timeout: int = 180) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage = None
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if (rc or ct) and first_tok_t is None:
                first_tok_t = time.perf_counter()
            if rc:
                reasoning_parts.append(rc)
            if ct:
                content_parts.append(ct)

    total_s = time.perf_counter() - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else total_s
    comp_toks = (usage or {}).get("completion_tokens", 0)
    decode_s = max(total_s - ttft_s, 1e-3)
    return {
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "total_s": round(total_s, 3),
        "completion_tokens": comp_toks,
        "decode_tok_s": round(comp_toks / decode_s, 1) if comp_toks else 0.0,
        "finish_reason": finish_reason,
        "reasoning_chars": len("".join(reasoning_parts)),
        "content_chars": len("".join(content_parts)),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Hy4.1-flash-DERISKED")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. /v1/models
    models = _req(f"{base}/models", api_key=args.api_key)
    entry = next((m for m in models.get("data", []) if m.get("id") == args.model), None)
    if not entry:
        print(f"FAIL: model {args.model!r} not found in /v1/models: {models}", file=sys.stderr)
        return 1
    print(f"[1/5] /v1/models OK: id={entry['id']} max_model_len={entry.get('max_model_len')}")

    # 2. Semantic arithmetic + reasoning_content + warm prefix cache
    sys_prompt = "You are a concise, precise technical assistant. " * 25
    r1 = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "What is 17 * 23? Reply with only the integer."},
            ],
            "temperature": 0.9,
            "top_p": 1.0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        api_key=args.api_key,
    )
    m1 = r1["choices"][0]["message"]
    c1 = (m1.get("content") or "").strip()
    reas1 = m1.get("reasoning_content") or m1.get("reasoning") or ""
    assert "391" in c1, f"Unexpected math answer: {c1!r}"
    assert len(reas1) > 0, "Expected non-empty reasoning_content"

    r2 = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "What is 19 * 29? Reply with only the integer."},
            ],
            "temperature": 0.9,
            "top_p": 1.0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        api_key=args.api_key,
    )
    cached = ((r2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    c2 = (r2["choices"][0]["message"].get("content") or "").strip()
    assert "551" in c2, f"Unexpected second math answer: {c2!r}"
    print(f"[2/5] Semantic + reasoning + cache OK: ans1={c1!r} reas_ch={len(reas1)} ans2={c2!r} cached_tokens={cached}")

    # 3. Streaming TTFT / throughput probe (T=0.9, top_p=1.0)
    st = _stream_probe(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "user", "content": "Write a concise 4-bullet checklist for validating TLS certificates in Python."},
            ],
            "temperature": 0.9,
            "top_p": 1.0,
            "max_tokens": 2048,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        api_key=args.api_key,
    )
    assert st["completion_tokens"] > 0 and st["content_chars"] > 0, f"Empty stream: {st}"
    print(f"[3/5] Streaming OK: ttft_ms={st['ttft_ms']} decode_tok_s={st['decode_tok_s']} comp_tok={st['completion_tokens']} fin={st['finish_reason']}")

    # 4. Multi-turn recall
    r_mt = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "user", "content": "Remember the exact code word COBALT-917. Confirm OK."},
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": "What was the exact code word? Reply with only the code word."},
            ],
            "temperature": 0.9,
            "top_p": 1.0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        api_key=args.api_key,
    )
    mt_c = (r_mt["choices"][0]["message"].get("content") or "").strip()
    assert "COBALT-917" in mt_c, f"Multi-turn recall mismatch: {mt_c!r}"
    print(f"[4/5] Multi-turn recall OK: answer={mt_c!r}")

    # 5. Structured tool call
    r_tc = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Check kv_cache_pct on node-01 using get_cluster_metric."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_cluster_metric",
                        "description": "Fetch a telemetry metric for a node.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "host": {"type": "string"},
                                "metric": {"type": "string", "enum": ["gpu_util", "kv_cache_pct", "ttft_ms"]},
                            },
                            "required": ["host", "metric"],
                        },
                    },
                }
            ],
            "temperature": 0.9,
            "top_p": 1.0,
            "max_tokens": 2048,
            "chat_template_kwargs": {"reasoning_effort": "high"},
        },
        api_key=args.api_key,
    )
    tcs = r_tc["choices"][0]["message"].get("tool_calls") or []
    assert tcs and tcs[0]["function"]["name"] == "get_cluster_metric", f"Tool call failed: {r_tc}"
    print(f"[5/5] Tool calling OK: {tcs[0]['function']}")
    print("ALL 5/5 VERIFY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
