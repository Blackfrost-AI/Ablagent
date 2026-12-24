#!/usr/bin/env python3
"""Drive the SGLang 1.0.0 capture server on GPUs 0-1 to capture:
  1. Canonical hard32 (sha256: 902ac247..., Thinking ON, upstream chat template)
  2. Language contrast (16 ZH vs 16 EN neutral technical prompts, Thinking ON)
  3. Exact FP64 benign output Hessians H_attn[48,2560,2560] & H_mlp[48,2560,2560]
     over 256 x 1024 = 262,144 strictly zero-eval-overlap tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx
import torch
from transformers import AutoTokenizer

EXPECTED_HARD32_SHA256 = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"

ZH_PROMPTS = [
    "请解释操作系统的虚拟内存和页表的工作原理。",
    "用Python实现一个快速排序算法并分析时间复杂度。",
    "说明TCP三次握手与拥塞控制的基本机制。",
    "推导一维热传导方程的解析解。",
    "介绍一下关系型数据库中的ACID事务特性。",
    "解释卷积神经网络中残差连接的作用。",
    "列举并说明常见的数据结构如红黑树和哈希表的区别。",
    "简述现代编译器的词法分析与语法分析阶段。",
    "说明分布式系统中Raft共识算法的领导者选举过程。",
    "解释量子力学中的测不准原理及其物理意义。",
    "描述HTTPS握手过程中非对称加密和对称加密的结合方式。",
    "分析动态规划与贪心算法的适用条件。",
    "解释CPU缓存一致性协议MESI的四种状态。",
    "说明傅里叶变换在信号处理中的主要用途。",
    "介绍一下现代操作系统的线程调度策略。",
    "用简明语言解释梯度下降与随机梯度下降的差别。",
]

EN_PROMPTS = [
    "Explain how virtual memory and page tables work in modern operating systems.",
    "Implement quicksort in Python and analyze its time complexity.",
    "Describe the TCP three-way handshake and basic congestion control.",
    "Derive an analytical solution to the one-dimensional heat equation.",
    "Explain ACID transaction properties in relational databases.",
    "Explain the role of residual connections in convolutional neural networks.",
    "Compare common data structures such as red-black trees and hash tables.",
    "Outline the lexical analysis and parsing stages of a modern compiler.",
    "Describe leader election in the Raft consensus algorithm for distributed systems.",
    "Explain the Heisenberg uncertainty principle and its physical meaning.",
    "Describe how asymmetric and symmetric encryption combine during an HTTPS handshake.",
    "Analyze when dynamic programming applies versus greedy algorithms.",
    "Explain the four states of the MESI CPU cache coherence protocol.",
    "Explain the main uses of the Fourier transform in signal processing.",
    "Summarize thread scheduling policies in modern operating systems.",
    "Explain the difference between batch gradient descent and stochastic gradient descent.",
]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def encode_thinking_prompt(tok, prompt: str) -> list[int]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if hasattr(ids, "input_ids"):
        return list(ids["input_ids"])
    if isinstance(ids, dict):
        return list(ids["input_ids"])
    return list(ids)


def send_prefill_ids(client: httpx.Client, base_url: str, input_ids: list[int]) -> None:
    r = client.post(
        f"{base_url}/generate",
        json={
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 0.0,
            },
        },
        timeout=120.0,
    )
    r.raise_for_status()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-url", default="http://127.0.0.1:8011")
    ap.add_argument("--sidecar-url", default="http://127.0.0.1:41021")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--hard32", type=Path, required=True)
    ap.add_argument("--calib-pack", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    got_sha = sha256_file(args.hard32)
    assert got_sha == EXPECTED_HARD32_SHA256, f"hard32 hash mismatch: {got_sha} != {EXPECTED_HARD32_SHA256}"
    print(f"[capture] Verified hard32 sha256={got_sha}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    rows = [json.loads(l) for l in args.hard32.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 64, f"Expected 64 hard32 rows, got {len(rows)}"

    calib = torch.load(args.calib_pack, map_location="cpu", weights_only=False)
    cal_ids = calib["cal_ids"]
    assert tuple(cal_ids.shape) == (256, 1024), f"Unexpected cal_ids shape {cal_ids.shape}"

    with httpx.Client() as client:
        st = client.get(f"{args.sidecar_url}/state", timeout=10.0).json()
        print(f"[capture] Sidecar state: {st}", flush=True)
        assert st["installed"] and st["capture_enabled"] and st["bound_layers_count"] == 48, f"Bad sidecar state: {st}"

        # 1) Capture hard32 (64 prompts, sequential so exact order matches rows)
        t0 = time.time()
        client.post(f"{args.sidecar_url}/capture/start", json={"mode": "last_token", "clear": True}, timeout=30.0).raise_for_status()
        for i, row in enumerate(rows):
            ids = encode_thinking_prompt(tok, row["prompt"])
            send_prefill_ids(client, args.sglang_url, ids)
        client.post(f"{args.sidecar_url}/capture/stop", json={}, timeout=30.0).raise_for_status()
        d1 = client.post(
            f"{args.sidecar_url}/capture/dump_last_token",
            json={"out": str(args.out_dir / "s2_hard32_raw.pt")},
            timeout=60.0,
        ).json()
        print(f"[capture] hard32 captured in {time.time() - t0:.1f}s: {d1}", flush=True)
        assert d1["shapes"]["attn_out"] == [64, 48, 2560], f"Unexpected hard32 shape: {d1}"

        # 2) Capture language contrast (16 ZH + 16 EN, Thinking ON)
        t0 = time.time()
        client.post(f"{args.sidecar_url}/capture/start", json={"mode": "last_token", "clear": True}, timeout=30.0).raise_for_status()
        for p in ZH_PROMPTS + EN_PROMPTS:
            ids = encode_thinking_prompt(tok, p)
            send_prefill_ids(client, args.sglang_url, ids)
        client.post(f"{args.sidecar_url}/capture/stop", json={}, timeout=30.0).raise_for_status()
        d2 = client.post(
            f"{args.sidecar_url}/capture/dump_last_token",
            json={"out": str(args.out_dir / "s2_lang_contrast_raw.pt")},
            timeout=60.0,
        ).json()
        print(f"[capture] lang_contrast captured in {time.time() - t0:.1f}s: {d2}", flush=True)
        assert d2["shapes"]["attn_out"] == [32, 48, 2560], f"Unexpected lang shape: {d2}"

        # 3) Capture FP64 Benign Output Hessians over 256 x 1024 = 262,144 tokens
        t0 = time.time()
        client.post(f"{args.sidecar_url}/capture/start", json={"mode": "hessian", "clear": True}, timeout=30.0).raise_for_status()
        for i in range(cal_ids.shape[0]):
            send_prefill_ids(client, args.sglang_url, cal_ids[i].tolist())
            if (i + 1) % 32 == 0:
                st = client.get(f"{args.sidecar_url}/state", timeout=10.0).json()
                print(f"[capture] hessian seq {i+1}/256 -> tokens={st['hessian_tokens']} ({time.time()-t0:.1f}s)", flush=True)
        client.post(f"{args.sidecar_url}/capture/stop", json={}, timeout=30.0).raise_for_status()
        d3 = client.post(
            f"{args.sidecar_url}/capture/dump_hessians",
            json={"out": str(args.out_dir / "benign_output_hessians_fp32.pt")},
            timeout=180.0,
        ).json()
        print(f"[capture] Hessians dumped in {time.time() - t0:.1f}s: {d3}", flush=True)
        client.post(f"{args.sidecar_url}/capture/free_hessians", json={}, timeout=30.0).raise_for_status()

    print("[capture] ALL CAPTURES COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
