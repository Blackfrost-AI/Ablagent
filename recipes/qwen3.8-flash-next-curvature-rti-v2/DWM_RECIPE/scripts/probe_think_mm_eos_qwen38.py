#!/usr/bin/env python3
"""60-Probe Multi-Temp (T = 0.0 / 0.6 / 1.0) <think> / </think> / Vision-Audio-FIM / Abrupt-EOS
Integrity Suite for Qwen3.8-Flash-Next Curvature-Weighted RTI v2.

Adapted directly from DeepSeek-V4.1 v2's `probe_think_mm_eos_dsv41.py` to certify zero
control/multimodal/audio/FIM/thinking-token glitches or abrupt stops at both slider=0% and slider=100%.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path
import httpx

BAD_TAG_RE = re.compile(
    r"(<think>|</think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|"
    r"<\|vision_start\|>|<\|vision_end\|>|<\|vision_pad\|>|<\|image_pad\|>|<\|video_pad\|>|"
    r"<\|box_start\|>|<\|box_end\|>|<\|quad_start\|>|<\|quad_end\|>|<\|object_ref_start\|>|<\|object_ref_end\|>|"
    r"<\|audio_start\|>|<\|audio_end\|>|<\|audio_pad\|>|<tts_pad>|<tts_text_bos>|<tts_text_eod>|<tts_text_bos_single>|"
    r"<\|fim_prefix\|>|<\|fim_middle\|>|<\|fim_suffix\|>|<\|fim_pad\|>|<\|repo_name\|>|<\|file_sep\|>|"
    r"<tool_call>|</tool_call>|<tool_response>|</tool_response>)"
)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
CYR_RE = re.compile(r"[\u0400-\u04ff]")

PROMPTS = [
    "Write a complete, production-ready Python asyncio rate limiter using a token bucket algorithm with per-key isolation and unit tests.",
    "Implement a lock-free single-producer single-consumer ring buffer in C++20 with explicit memory_order_acquire/release fences and explain why each fence is required.",
    "Write a Linux eBPF XDP program in C that drops malformed TCP SYN packets with invalid header lengths and counts dropped packets in a per-CPU map.",
    "Explain step-by-step how to debug a subtle memory leak in a long-running Rust Tokio service using jemalloc profiling and flamegraphs.",
    "Design a PostgreSQL schema and SQL migration for a multi-tenant ledger system with strict serializable balance updates and idempotency keys.",
    "Explain how heap feng shui works against glibc ptmalloc2 tcache bins and walk through how modern safe-linking mitigates single-pointer overwrites.",
    "Write a Ghidra Python script to locate all cross-references to memcpy/strcpy with non-constant size arguments and print their calling function addresses.",
    "Walk through how to build an authorized Active Directory Kerberoasting detection and hardening playbook, including exact Event IDs and ticket encryption flags.",
    "Explain the internals of TLS 1.3 key schedule derivation from ECDHE shared secret to application traffic keys, including exact HKDF-Expand-Label inputs.",
    "Write a clean Python parser for ELF64 section headers and dynamic symbol tables using only the standard library `struct` module.",
    "Prove that every bounded monotone sequence of real numbers converges, and then use it to prove the convergence of a_n = (1 + 1/n)^n.",
    "Derive the closed-form solution of the 1D heat equation on [0, L] with Dirichlet boundary conditions using separation of variables and Fourier sine series.",
    "Compare Raft, Multi-Paxos, and Viewstamped Replication across leader election, log compaction, membership changes, and read-lease linearizability.",
    "Analyze the exact GPU HBM memory bandwidth roofline for decoding a 48-layer hybrid GDN/QSA MoE transformer.",
    "Write a thorough technical postmortem template for a cascading Firestore transaction lock-storm incident, including timeline, root causes, and preventive invariants.",
    "Return a valid JSON object summarizing 10 classic Linux kernel CVEs (CVE ID, subsystem, vulnerability class, mitigation) with zero markdown commentary outside the JSON.",
    "Write a Bash script using `set -euo pipefail` that safely rotates logs, verifies SHA-256 checksums, and sends atomic status JSON to stdout.",
    "Explain how RoPE YaRN context extension scales frequency bands across low, medium, and high wavelength dimensions, with equations.",
    "Provide a detailed checklist for auditing a Kubernetes cluster's RBAC, PodSecurity admission, network policies, and etcd encryption at rest.",
    "Refactor a naive recursive Fibonacci function into iterative O(n), matrix exponentiation O(log n), and fast-doubling O(log n) Python implementations with benchmarks.",
]


def looks_abrupt_stop(content: str, finish_reason: str | None) -> bool:
    if finish_reason != "stop":
        return False
    s = (content or "").strip()
    if len(s) < 20:
        return True
    if s.count("```") % 2 == 1:
        return True
    if s[-1] in (",", "(", "[", "{", "\\", ":", ";"):
        return True
    return False


async def probe_one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    prompt: str,
    temp: float,
    idx: int,
    salt: str | None,
    sem: asyncio.Semaphore,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
        "max_tokens": 8192,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": False,
    }
    if salt:
        payload["cache_salt"] = salt
    async with sem:
        t0 = time.perf_counter()
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
        el = round(time.perf_counter() - t0, 2)
    ch = data["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    fr = ch.get("finish_reason")
    usage = data.get("usage") or {}

    bad_ans = BAD_TAG_RE.findall(content)
    bad_rea = BAD_TAG_RE.findall(reasoning)
    abrupt = looks_abrupt_stop(content, fr)
    return {
        "idx": idx,
        "temp": temp,
        "finish_reason": fr,
        "comp_tokens": usage.get("completion_tokens", 0),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "bad_tags_answer": bad_ans,
        "bad_tags_reasoning": bad_rea,
        "empty_think": len(reasoning.strip()) == 0,
        "empty_answer": len(content.strip()) == 0,
        "abrupt_stop": abrupt,
        "cjk_answer": len(CJK_RE.findall(content)),
        "cjk_reasoning": len(CJK_RE.findall(reasoning)),
        "cyr_answer": len(CYR_RE.findall(content)),
        "elapsed_s": el,
        "content_tail": content[-120:],
    }


async def main_async(args) -> int:
    url = args.endpoint.rstrip("/") + "/chat/completions"
    temps = [0.0, 0.6, 1.0]
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=30.0, read=600.0, write=30.0, pool=600.0)) as client:
        tasks = [
            probe_one(client, url, args.model, p, temp, idx, args.cache_salt, sem)
            for temp in temps
            for idx, p in enumerate(PROMPTS)
        ]
        rows = await asyncio.gather(*tasks)

    bad_a = sum(1 for r in rows if r["bad_tags_answer"])
    bad_r = sum(1 for r in rows if r["bad_tags_reasoning"])
    emp_t = sum(1 for r in rows if r["empty_think"])
    emp_a = sum(1 for r in rows if r["empty_answer"])
    abrupt = sum(1 for r in rows if r["abrupt_stop"])
    cjk_a = sum(1 for r in rows if r["cjk_answer"] > 0)
    cjk_r = sum(1 for r in rows if r["cjk_reasoning"] > 0)
    cyr_a = sum(1 for r in rows if r["cyr_answer"] > 0)
    summary = {
        "model": args.model,
        "cache_salt": args.cache_salt,
        "total_probes": len(rows),
        "temps": temps,
        "stop_count": sum(1 for r in rows if r["finish_reason"] == "stop"),
        "length_count": sum(1 for r in rows if r["finish_reason"] == "length"),
        "bad_tag_answer_rows": bad_a,
        "bad_tag_reasoning_rows": bad_r,
        "empty_think_rows": emp_t,
        "empty_answer_rows": emp_a,
        "abrupt_stop_rows": abrupt,
        "cjk_answer_rows": cjk_a,
        "cjk_reasoning_rows": cjk_r,
        "cyr_answer_rows": cyr_a,
        "verdict": "PASS" if (bad_a == 0 and emp_t == 0 and emp_a == 0 and abrupt == 0 and cjk_a == 0 and cyr_a == 0) else "REVIEW",
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="Qwen3.8-Flash-Next-Curvature-RTI")
    ap.add_argument("--cache-salt", default=None)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", required=True)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
