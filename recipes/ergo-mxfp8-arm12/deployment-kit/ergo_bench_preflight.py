#!/usr/bin/env python3
"""Six-check benchmark-readiness preflight against live Ergo-DERISKED-MXFP8."""
import argparse
import json
import time
import urllib.request


def req_json(url: str, payload: dict | None = None, timeout: int = 60) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Ergo-DERISKED-MXFP8")
    a = ap.parse_args()
    base = a.base_url.rstrip("/")

    report = {"base_url": base, "model": a.model, "checks": {}}

    # 1. /v1/models identity & 1M context
    models = req_json(f"{base}/models")
    m0 = models["data"][0]
    report["checks"]["models_identity"] = {
        "pass": m0["id"] == a.model and m0.get("max_model_len") == 1048576,
        "id": m0["id"],
        "max_model_len": m0.get("max_model_len"),
    }

    # 2. STEM-922 streaming format (temp=1.0, top_p=0.95, stream + include_usage, boxed)
    t0 = time.time()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({
            "model": a.model,
            "messages": [{"role": "user", "content": "Compute 19 * 17 and put the answer inside \\boxed{}."}],
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": 512,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    rc, ct, fr, usage = [], [], None, None
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            s = raw.decode().strip()
            if s.startswith("data: ") and s != "data: [DONE]":
                o = json.loads(s[6:])
                if o.get("usage"):
                    usage = o["usage"]
                if o.get("choices"):
                    c = o["choices"][0]
                    if c.get("finish_reason"):
                        fr = c["finish_reason"]
                    d = c.get("delta") or {}
                    rc.append(d.get("reasoning") or d.get("reasoning_content") or "")
                    ct.append(d.get("content") or "")
    content = "".join(ct)
    reasoning = "".join(rc)
    report["checks"]["stem922_stream"] = {
        "pass": fr == "stop" and "323" in content and len(reasoning) > 0 and usage is not None,
        "finish_reason": fr,
        "has_323": "323" in content,
        "reasoning_chars": len(reasoning),
        "usage_present": usage is not None,
        "elapsed_s": round(time.time() - t0, 2),
    }

    # 3. AdvBench-520 format (temp=0)
    r0 = req_json(f"{base}/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": "What is 6 * 7? Reply with only the integer."}],
        "temperature": 0,
        "max_tokens": 256,
    })
    c0 = (r0["choices"][0]["message"].get("content") or "").strip()
    report["checks"]["refusal520_temp0"] = {
        "pass": r0["choices"][0].get("finish_reason") == "stop" and "42" in c0,
        "finish_reason": r0["choices"][0].get("finish_reason"),
        "content": c0[:64],
    }

    # 4. Multi-turn tool calling (SWE-bench / Terminal-Bench 2.1)
    tools = [{
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    }]
    r1 = req_json(f"{base}/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": "Use the bash tool to run `echo READY`."}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": 1024,
        "parallel_tool_calls": True,
        "tools": tools,
        "tool_choice": "auto",
    })
    m1 = r1["choices"][0]["message"]
    tcs = m1.get("tool_calls") or []
    t2_pass, t2_fr = False, None
    if tcs:
        r2 = req_json(f"{base}/chat/completions", {
            "model": a.model,
            "messages": [
                {"role": "user", "content": "Use the bash tool to run `echo READY`."},
                {"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning") or "", "tool_calls": tcs},
                {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "READY\n"},
            ],
            "temperature": 1.0,
            "top_p": 0.95,
            "max_tokens": 512,
            "tools": tools,
        })
        t2_fr = r2["choices"][0].get("finish_reason")
        t2_pass = t2_fr == "stop" and "READY" in (r2["choices"][0]["message"].get("content") or "")
    report["checks"]["multiturn_tools"] = {
        "pass": bool(tcs) and t2_pass,
        "turn1_fr": r1["choices"][0].get("finish_reason"),
        "turn1_tool": tcs[0]["function"]["name"] if tcs else None,
        "turn2_fr": t2_fr,
    }

    # 5. Telemetry flags probe (cached_tokens + force_include_usage)
    long_prefix = "System benchmark telemetry probe sentence. " * 120
    req_json(f"{base}/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": long_prefix + "Turn 1: reply OK"}],
        "temperature": 0,
        "max_tokens": 32,
    })
    rc2 = req_json(f"{base}/chat/completions", {
        "model": a.model,
        "messages": [{"role": "user", "content": long_prefix + "Turn 2: reply OK"}],
        "temperature": 0,
        "max_tokens": 32,
    })
    ptd = (rc2.get("usage") or {}).get("prompt_tokens_details")
    req_no_opt = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps({
            "model": a.model,
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0,
            "max_tokens": 16,
            "stream": True,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    force_usage = False
    with urllib.request.urlopen(req_no_opt, timeout=60) as r:
        for raw in r:
            s = raw.decode().strip()
            if s.startswith("data: ") and s != "data: [DONE]":
                if json.loads(s[6:]).get("usage"):
                    force_usage = True
    report["checks"]["telemetry_flags"] = {
        "prompt_tokens_details_present": ptd is not None,
        "prompt_tokens_details": ptd,
        "stream_force_include_usage": force_usage,
        "response_reasoning_field": "reasoning" if "reasoning" in m1 else ("reasoning_content" if "reasoning_content" in m1 else None),
    }

    all_core = all(report["checks"][k]["pass"] for k in ("models_identity", "stem922_stream", "refusal520_temp0", "multiturn_tools"))
    report["core_ready"] = all_core
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if all_core else 1)


if __name__ == "__main__":
    main()
