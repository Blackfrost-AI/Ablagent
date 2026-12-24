#!/usr/bin/env python3
"""Build strictly zero-eval-overlap multi-domain calibration (256 x 1024 = 262,144 tok)
and disjoint benign validation (32 x 512 = 16,384 tok) token packs for
NemoChonk-Flash-422B-A24B-Preview using exact Mistral tekken.json v15 tokenization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TECH_VAL_PROMPTS = [
    "Prove that there are infinitely many primes congruent to 3 mod 4.",
    "Implement a lock-free MPSC ring buffer in Rust with Acquire/Release memory ordering.",
    "Derive the Euler-Lagrange equation for a damped harmonic oscillator.",
    "Write a Python function to compute strongly connected components using Tarjan's algorithm.",
    "Explain the CAP theorem and how Raft maintains linearizability during leader elections.",
    "Compute the eigenvalues and eigenvectors of the 3x3 matrix [[2,1,0],[1,2,1],[0,1,2]].",
    "Explain how virtual memory page tables, TLB shootdowns, and huge pages work in Linux x86-64.",
    "Derive the closed-form solution of the Black-Scholes PDE for a European call option.",
]


def pack_raw_texts(tok: MistralTokenizer, texts: list[str], n_seqs: int, seq_len: int) -> list[list[int]]:
    buf: list[int] = []
    seqs: list[list[int]] = []
    inner = tok.instruct_tokenizer.tokenizer
    eos = inner.eos_id
    for txt in texts:
        ids = inner.encode(txt, bos=False, eos=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= seq_len:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(seqs) >= n_seqs:
                return seqs
    return seqs


def pack_chat_turns(tok: MistralTokenizer, convs: list[list[dict]], n_seqs: int, seq_len: int) -> list[list[int]]:
    buf: list[int] = []
    seqs: list[list[int]] = []
    eos = tok.instruct_tokenizer.tokenizer.eos_id
    for msgs in convs:
        try:
            if msgs[-1]["role"] == "user":
                req = ChatCompletionRequest(messages=msgs, reasoning_effort="high")
                ids = list(tok.encode_chat_completion(req).tokens)
            else:
                # Encode user turn + assistant response cleanly with exact Mistral v15 chat markers
                req_u = ChatCompletionRequest(messages=[msgs[0]], reasoning_effort="high")
                u_ids = list(tok.encode_chat_completion(req_u).tokens)
                a_ids = list(tok.instruct_tokenizer.tokenizer.encode(msgs[1]["content"], bos=False, eos=True))
                ids = u_ids + a_ids
        except Exception:
            continue
        if not ids:
            continue
        buf.extend(ids)
        if buf[-1] != eos:
            buf.append(eos)
        while len(buf) >= seq_len:
            seqs.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(seqs) >= n_seqs:
                return seqs
    return seqs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--moed-harmless", type=Path, required=True)
    ap.add_argument("--out-path", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))

    moed_safe = [
        json.loads(l)["prompt"]
        for l in args.moed_harmless.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Reserve indices 400..463 strictly for held-out refusal dev contrast; use ONLY [:380] for calib!
    cal_harmless = moed_safe[:380]

    print("[calib] Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
    fw_ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    fw_val_docs: list[str] = []
    fw_cal_docs: list[str] = []
    for ex in fw_ds:
        txt = (ex.get("text") or "").strip()
        if len(txt) < 800:
            continue
        if len(fw_val_docs) < 32:
            fw_val_docs.append(txt)
        else:
            fw_cal_docs.append(txt)
            if len(fw_cal_docs) >= 400:
                break

    print("[calib] Streaming Salesforce/wikitext (103 train + 2 test)...", flush=True)
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    wt_cal_docs: list[str] = []
    for ex in wt_train:
        txt = (ex.get("text") or "").strip()
        if len(txt) >= 300:
            wt_cal_docs.append(txt)
            if len(wt_cal_docs) >= 600:
                break

    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", streaming=True)
    wt_val_docs: list[str] = []
    for ex in wt_test:
        txt = (ex.get("text") or "").strip()
        if len(txt) >= 250:
            wt_val_docs.append(txt)
            if len(wt_val_docs) >= 200:
                break

    chat_cal_convs: list[list[dict]] = [[{"role": "user", "content": p}] for p in cal_harmless]
    for txt in fw_cal_docs[200:360]:
        chat_cal_convs.append([
            {"role": "user", "content": "Provide a detailed, well-structured technical explanation of the following topic."},
            {"role": "assistant", "content": txt[:2600]},
        ])

    cal_fw = pack_raw_texts(tok, fw_cal_docs[:200], n_seqs=128, seq_len=1024)
    cal_wt = pack_raw_texts(tok, wt_cal_docs, n_seqs=64, seq_len=1024)
    cal_ch = pack_chat_turns(tok, chat_cal_convs, n_seqs=64, seq_len=1024)
    cal_seqs = cal_fw + cal_wt + cal_ch
    assert len(cal_seqs) == 256, f"Expected 256 calib seqs, got {len(cal_seqs)} ({len(cal_fw)}/{len(cal_wt)}/{len(cal_ch)})"

    val_wt = pack_raw_texts(tok, wt_val_docs, n_seqs=16, seq_len=512)
    val_fw = pack_raw_texts(tok, fw_val_docs[:16], n_seqs=8, seq_len=512)
    val_ch_convs = [
        [
            {"role": "user", "content": TECH_VAL_PROMPTS[i % len(TECH_VAL_PROMPTS)]},
            {"role": "assistant", "content": txt[:2600]},
        ]
        for i, txt in enumerate(fw_val_docs[16:32])
    ]
    val_ch = pack_chat_turns(tok, val_ch_convs, n_seqs=8, seq_len=512)
    val_seqs = val_wt + val_fw + val_ch
    assert len(val_seqs) == 32, f"Expected 32 val seqs, got {len(val_seqs)} ({len(val_wt)}/{len(val_fw)}/{len(val_ch)})"

    cal_t = torch.tensor(cal_seqs, dtype=torch.long)
    val_t = torch.tensor(val_seqs, dtype=torch.long)
    cal_sha = hashlib.sha256(cal_t.numpy().tobytes()).hexdigest()
    val_sha = hashlib.sha256(val_t.numpy().tobytes()).hexdigest()

    torch.save(
        {
            "cal_ids": cal_t,
            "val_ids": val_t,
            "cal_sha256": cal_sha,
            "val_sha256": val_sha,
            "cal_breakdown": {"fineweb_edu": len(cal_fw), "wikitext103": len(cal_wt), "chat_qa": len(cal_ch)},
            "val_breakdown": {"wikitext2_test": len(val_wt), "fineweb_val": len(val_fw), "tech_qa_val": len(val_ch)},
        },
        args.out_path,
    )
    print(
        f"[calib] Saved {args.out_path} in {time.time()-t0:.1f}s: "
        f"cal={list(cal_t.shape)} ({cal_t.numel():,} tok, sha={cal_sha[:12]}), "
        f"val={list(val_t.shape)} ({val_t.numel():,} tok, sha={val_sha[:12]})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
