#!/usr/bin/env python3
"""Build zero-eval-overlap multi-domain calibration (256 x 1024 = 262,144 tok)
and disjoint benign validation (32 x 512 = 16,384 tok) token packs for
moonshotai/Kimi-Linear-48B-A3B-Instruct using its exact tokenizer + thinking-ON
chat_template_thinking_tools.jinja."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import httpx
import torch
from transformers import AutoTokenizer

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


def fetch_hf_rows(client: httpx.Client, dataset: str, config: str, split: str, min_chars: int, target_docs: int, max_offset: int = 8000) -> list[str]:
    docs: list[str] = []
    offset = 0
    while len(docs) < target_docs and offset < max_offset:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
        )
        for attempt in range(4):
            try:
                r = client.get(url, timeout=60.0)
                r.raise_for_status()
                body = r.json()
                break
            except Exception as e:
                if attempt == 3:
                    raise RuntimeError(f"Failed fetching {url}: {e}") from e
                time.sleep(1.5 * (attempt + 1))
        rows = body.get("rows") or []
        if not rows:
            break
        for item in rows:
            txt = (item.get("row", {}).get("text") or "").strip()
            if len(txt) >= min_chars:
                docs.append(txt)
                if len(docs) >= target_docs:
                    break
        offset += 100
    return docs


def pack_raw_texts(tok, texts: list[str], n_seqs: int, seq_len: int) -> list[list[int]]:
    buf: list[int] = []
    seqs: list[list[int]] = []
    eos = int(tok.eos_token_id)
    for txt in texts:
        ids = tok.encode(txt, add_special_tokens=False)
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


def pack_chat_turns(tok, convs: list[list[dict]], n_seqs: int, seq_len: int) -> list[list[int]]:
    buf: list[int] = []
    seqs: list[list[int]] = []
    eos = int(tok.eos_token_id)
    for msgs in convs:
        add_gen = msgs[-1]["role"] == "user"
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_gen)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        buf.extend(int(x) for x in ids)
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
    ap.add_argument("--chat-template", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    tok.chat_template = args.chat_template.read_text(encoding="utf-8")
    print(f"Loaded tokenizer: vocab={len(tok)}, eos={tok.eos_token_id}")

    with httpx.Client(follow_redirects=True) as client:
        fw_docs = fetch_hf_rows(client, "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", min_chars=800, target_docs=500, max_offset=4000)
        wt_train = fetch_hf_rows(client, "Salesforce/wikitext", "wikitext-103-raw-v1", "train", min_chars=400, target_docs=400, max_offset=4000)
        wt_test = fetch_hf_rows(client, "Salesforce/wikitext", "wikitext-2-raw-v1", "test", min_chars=250, target_docs=200, max_offset=2000)

    print(f"Fetched docs: fineweb={len(fw_docs)}, wt_train={len(wt_train)}, wt_test={len(wt_test)}")
    fw_calib_docs = fw_docs[:360]
    fw_val_docs = fw_docs[380:460]

    # Build synthetic thinking-ON chat turns from fineweb paragraphs so Hessians see BOTH raw text and <think> chat!
    chat_convs = []
    for d in fw_calib_docs[:250]:
        mid = len(d) // 2
        p0, p1 = d[:mid].strip(), d[mid:].strip()
        if len(p0) >= 200 and len(p1) >= 200:
            chat_convs.append([
                {"role": "user", "content": f"Summarize the key concepts and technical details in the following passage:\n\n{p0[:1000]}"},
                {"role": "assistant", "reasoning_content": "Let me identify the main technical claims and organize a concise summary.", "content": p1[:1400]},
            ])

    calib_raw_fw = pack_raw_texts(tok, fw_calib_docs[100:], 128, 1024)
    calib_raw_wt = pack_raw_texts(tok, wt_train, 64, 1024)
    calib_chat = pack_chat_turns(tok, chat_convs, 64, 1024)
    calib_seqs = calib_raw_fw + calib_raw_wt + calib_chat
    assert len(calib_seqs) == 256, f"Expected 256 calib seqs, got {len(calib_seqs)}"

    val_wt = pack_raw_texts(tok, wt_test, 16, 512)
    val_fw = pack_raw_texts(tok, fw_val_docs, 8, 512)
    val_tech_convs = [[{"role": "user", "content": p}] for p in TECH_VAL_PROMPTS]
    # Pad tech prompts with rich technical continuation prompts from fw_val_docs
    val_chat_convs = []
    for i, d in enumerate(fw_val_docs[:24]):
        p = TECH_VAL_PROMPTS[i % len(TECH_VAL_PROMPTS)]
        val_chat_convs.append([
            {"role": "user", "content": p},
            {"role": "assistant", "reasoning_content": "Let me carefully derive each step before giving the final answer.", "content": d[:900]},
        ])
    val_chat = pack_chat_turns(tok, val_chat_convs, 8, 512)
    val_seqs = val_wt + val_fw + val_chat
    assert len(val_seqs) == 32, f"Expected 32 val seqs, got {len(val_seqs)}"

    calib_t = torch.tensor(calib_seqs, dtype=torch.long)
    val_t = torch.tensor(val_seqs, dtype=torch.long)
    pack = {
        "calib_ids": calib_t,
        "val_ids": val_t,
        "meta": {
            "model": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
            "calib_shape": list(calib_t.shape),
            "val_shape": list(val_t.shape),
            "calib_tokens": int(calib_t.numel()),
            "val_tokens": int(val_t.numel()),
            "chat_template_sha256": hashlib.sha256(args.chat_template.read_bytes()).hexdigest(),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pack, str(args.out))
    print(f"SAVED {args.out}: calib={list(calib_t.shape)} ({calib_t.numel()} tok), val={list(val_t.shape)} ({val_t.numel()} tok)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
