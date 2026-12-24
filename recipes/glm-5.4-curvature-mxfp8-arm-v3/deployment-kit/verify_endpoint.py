#!/usr/bin/env python3
"""End-to-end endpoint readiness, glm45 reasoning-parser, streaming throughput,
multi-turn recall, and glm47 tool-calling verifier for GLM-5.4-DERISKED.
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
            rc = delta.get("reasoning") or delta.get("reasoning_content") or ""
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
        "ttft_s": round(ttft_s, 4),
        "total_s": round(total_s, 4),
        "completion_tokens": comp_toks,
        "decode_tok_s": round(comp_toks / decode_s, 1) if comp_toks else 0.0,
        "finish_reason": finish_reason,
        "reasoning_chars": len("".join(reasoning_parts)),
        "content_preview": "".join(content_parts)[:160],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="GLM-5.4-DERISKED")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. /v1/models + context window
    models = _req(f"{base}/models", api_key=args.api_key)
    entry = next((m for m in models.get("data", []) if m.get("id") == args.model), None)
    if not entry:
        print(f"FAIL: model {args.model!r} not found in /v1/models: {models}", file=sys.stderr)
        return 1
    print(f"[1/5] /v1/models OK: id={entry['id']} max_model_len={entry.get('max_model_len')}")

    # 2. Deterministic semantic math + glm45 reasoning-field check
    r_math = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with only the integer."}],
            "temperature": 0.0,
            "max_tokens": 512,
        },
        api_key=args.api_key,
    )
    msg = r_math["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    assert "391" in content, f"Unexpected math answer: {content!r}"
    assert len(reasoning) > 0, "Expected non-empty reasoning_content from glm45 parser"
    print(f"[2/5] Semantic + glm45 reasoning OK: answer={content!r} reasoning_chars={len(reasoning)}")

    # 3. Streaming TTFT / throughput probe
    s_payload = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": "Write a concise 4-bullet checklist for validating TLS certificates in Python."},
        ],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    s1 = _stream_probe(f"{base}/chat/completions", s_payload, api_key=args.api_key)
    s2 = _stream_probe(f"{base}/chat/completions", s_payload, api_key=args.api_key)
    print(f"[3/5] Stream 1: TTFT={s1['ttft_s']}s decode={s1['decode_tok_s']} tok/s finish={s1['finish_reason']}")
    print(f"      Stream 2: TTFT={s2['ttft_s']}s decode={s2['decode_tok_s']} tok/s finish={s2['finish_reason']}")

    # 4. Multi-turn recall check
    r_mt = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [
                {"role": "user", "content": "Remember the session token COBALT-917. Reply with READY."},
                {"role": "assistant", "content": "READY"},
                {"role": "user", "content": "Repeat only the exact session token I gave you."},
            ],
            "temperature": 0.0,
            "max_tokens": 256,
        },
        api_key=args.api_key,
    )
    mt_ans = (r_mt["choices"][0]["message"].get("content") or "").strip()
    assert "COBALT-917" in mt_ans, f"Multi-turn recall failed: {mt_ans!r}"
    print(f"[4/5] Multi-turn recall OK: answer={mt_ans!r}")

    # 5. glm47 tool-calling check
    r_tool = _req(
        f"{base}/chat/completions",
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Call echo_probe with message='BLACKFROST-OK'."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "echo_probe",
                        "description": "Echo a verification payload.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "message": {"type": "string"},
                            },
                            "required": ["message"],
                        },
                    },
                }
            ],
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": 512,
        },
        api_key=args.api_key,
    )
    c0 = r_tool["choices"][0]
    tcs = c0["message"].get("tool_calls") or []
    assert c0.get("finish_reason") == "tool_calls" and tcs, f"Tool call failed: {c0}"
    tc_args = json.loads(tcs[0]["function"]["arguments"])
    assert tc_args.get("message") == "BLACKFROST-OK", f"Bad tool args: {tc_args}"
    print(f"[5/5] glm47 tool-call OK: {tcs[0]['function']['name']}({tc_args})")
    print("ALL ENDPOINT VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
