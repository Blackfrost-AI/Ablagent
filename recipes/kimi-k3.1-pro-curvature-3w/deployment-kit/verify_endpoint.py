#!/usr/bin/env python3
"""Standalone 7-rung + MoonViT-V2 vision + kimi_k3 tool-call verifier for Kimi-K3.1-Pro-DERISKED."""
from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.request
import zlib


def post_json(url: str, payload: dict, timeout: int = 180) -> tuple[dict, float]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), round(time.perf_counter() - t0, 3)


def make_red_png_b64() -> str:
    w, h = 64, 64
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model-id", default="Kimi-K3.1-Pro-DERISKED")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    with urllib.request.urlopen(f"{base}/health", timeout=15) as r:
        assert r.status == 200
    with urllib.request.urlopen(f"{base}/v1/models", timeout=15) as r:
        models = json.loads(r.read().decode("utf-8"))
    ids = [m["id"] for m in models["data"]]
    assert args.model_id in ids, f"Expected {args.model_id}, got {ids}"
    print(f"[R1-R2 PASS] /health=200 /v1/models={ids} max_len={models['data'][0].get('max_model_len')}")

    body, dt = post_json(f"{base}/v1/chat/completions", {
        "model": args.model_id,
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with only the number."}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 512,
    })
    msg = body["choices"][0]["message"]
    ans = (msg.get("content") or "").strip()
    rea = (msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    assert "391" in ans and len(rea) > 0, f"Bad math/reasoning: ans={ans!r} rea_len={len(rea)}"
    print(f"[R3 PASS] 17*23={ans!r} reasoning_chars={len(rea)} ({dt}s)")

    v_body, v_dt = post_json(f"{base}/v1/chat/completions", {
        "model": args.model_id,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_red_png_b64()}"}},
            {"type": "text", "text": "What single solid color is this image? Reply with only the color name."},
        ]}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 512,
    })
    v_ans = (v_body["choices"][0]["message"].get("content") or "").strip()
    assert "red" in v_ans.lower(), f"Bad vision: {v_ans!r}"
    print(f"[R4 VISION PASS] content={v_ans!r} ({v_dt}s)")

    t_body, t_dt = post_json(f"{base}/v1/chat/completions", {
        "model": args.model_id,
        "messages": [{"role": "user", "content": "Call echo_probe with message='K31_OK'."}],
        "tools": [{"type": "function", "function": {
            "name": "echo_probe", "description": "Echo a diagnostic string.",
            "parameters": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]},
        }}],
        "tool_choice": "auto", "temperature": 1.0, "top_p": 0.95, "max_tokens": 512,
    })
    tc = t_body["choices"][0]["message"].get("tool_calls") or []
    assert len(tc) == 1 and tc[0]["function"]["name"] == "echo_probe", f"Bad tool call: {tc}"
    print(f"[R5 TOOL PASS] finish={t_body['choices'][0]['finish_reason']} tool={tc[0]['function']} ({t_dt}s)")
    print("ALL_PROBES_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
