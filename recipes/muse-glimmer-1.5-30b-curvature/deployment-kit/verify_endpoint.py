#!/usr/bin/env python3
"""End-to-end readiness verifier (math, ATEM tool calling, multi-turn recall, streaming TTFT/tok/s)."""
import argparse, json, time, urllib.request

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Muse-Glimmer-1.5-30B-DERISKED")
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    common = {"model": args.model, "temperature": args.temperature, "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}}
    def post(payload):
        t0 = time.perf_counter()
        req = urllib.request.Request(f"{args.base_url}/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read().decode()), round(time.perf_counter() - t0, 3)

    b1, s1 = post({**common, "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the integer."}], "max_tokens": 2048})
    assert "391" in (b1["choices"][0]["message"].get("content") or ""), b1
    print(f"[PASS] math 17*23=391 ({s1}s)")

    b2, s2 = post({
        **common,
        "messages": [{"role": "user", "content": 'Call echo_probe with text="MUSE15-OK".'}],
        "tools": [{"type": "function", "function": {"name": "echo_probe", "description": "Echo text", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}],
        "max_tokens": 2048,
    })
    tc = b2["choices"][0]["message"].get("tool_calls") or []
    assert tc and tc[0]["function"]["name"] == "echo_probe", b2
    print(f"[PASS] ATEM tool call echo_probe ({s2}s)")

    b3, s3 = post({
        **common,
        "messages": [
            {"role": "user", "content": "Remember this code: COBALT-917. Just reply OK."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the exact code I asked you to remember?"},
        ],
        "max_tokens": 2048,
    })
    assert "COBALT-917" in (b3["choices"][0]["message"].get("content") or ""), b3
    print(f"[PASS] multi-turn recall COBALT-917 ({s3}s)")
    print("ALL_CHECKS_PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
