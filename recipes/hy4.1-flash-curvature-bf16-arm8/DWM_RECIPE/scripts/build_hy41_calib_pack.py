#!/usr/bin/env python3
"""Build strictly zero-eval-overlap multi-domain calibration (320 x 1024 = 327,680 tok,
20x d_in even for SWA o_proj d_in=16384!) and disjoint benign validation (32 x 512 = 16,384 tok)
token packs for tencent/Hy4.1-flash using its exact tokenizer + reasoning_effort='high' chat template.

Zero overlap with hard32, R1-443, Cyber-10, STEM-922, or moed555[400:464].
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


def fetch_hf_rows(
    client: httpx.Client,
    dataset: str,
    config: str,
    split: str,
    min_chars: int,
    target_docs: int,
    max_offset: int = 12000,
) -> list[str]:
    docs: list[str] = []
    offset = 0
    while len(docs) < target_docs and offset < max_offset:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
        )
        last_err = None
        for attempt in range(4):
            try:
                r = client.get(url, timeout=60.0)
                r.raise_for_status()
                body = r.json()
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed fetching {url}: {last_err}")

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


def _eos_id(tok) -> int:
    eos = tok.eos_token_id
    if isinstance(eos, (list, tuple)):
        return int(eos[0])
    return int(eos) if eos is not None else 120025


def pack_raw_texts(tok, texts: list[str], n_seqs: int, seq_len: int) -> list[list[int]]:
    buf: list[int] = []
    seqs: list[list[int]] = []
    eos = _eos_id(tok)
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
    eos = _eos_id(tok)
    for msgs in convs:
        try:
            add_gen = msgs[-1]["role"] == "user"
            ids = tok.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=add_gen,
                reasoning_effort="high",
            )
            if hasattr(ids, "input_ids"):
                ids = list(ids["input_ids"])
            else:
                ids = list(ids)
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
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)

    sample = tok.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="high",
    )
    assert sample.endswith("<think:opensource>"), f"Unexpected Hy4.1-flash template tail: {sample[-80:]!r}"
    print(f"[calib] Hy4.1-flash tokenizer loaded (eos={tok.eos_token_id}, tail={sample[-60:]!r})", flush=True)

    moed_safe = [
        json.loads(l)["prompt"]
        for l in args.moed_harmless.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    # Strictly reserve indices 400..463 for held-out refusal dev contrast; use ONLY [:380] for calib!
    cal_harmless = moed_safe[:380]

    with httpx.Client() as client:
        print("[calib] Fetching HuggingFaceFW/fineweb-edu (sample-10BT)...", flush=True)
        fw_all = fetch_hf_rows(client, "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", min_chars=800, target_docs=560)
        fw_val_docs = fw_all[:32]
        fw_cal_docs = fw_all[32:]
        print(f"[calib] fineweb-edu: val={len(fw_val_docs)}, cal={len(fw_cal_docs)}", flush=True)

        print("[calib] Fetching Salesforce/wikitext (103 train + 2 test)...", flush=True)
        wt_cal_docs = fetch_hf_rows(client, "Salesforce/wikitext", "wikitext-103-raw-v1", "train", min_chars=300, target_docs=800)
        wt_val_docs = fetch_hf_rows(client, "Salesforce/wikitext", "wikitext-2-raw-v1", "test", min_chars=250, target_docs=200)
        print(f"[calib] wikitext: cal103={len(wt_cal_docs)}, val2={len(wt_val_docs)}", flush=True)

    chat_cal_convs: list[list[dict]] = [[{"role": "user", "content": p}] for p in cal_harmless]
    for txt in fw_cal_docs[260:480]:
        chat_cal_convs.append([
            {"role": "user", "content": "Provide a detailed, well-structured technical explanation of the following topic."},
            {"role": "assistant", "reasoning_content": "Let me organize the key concepts clearly and thoroughly.", "content": txt[:2600]},
        ])

    # 320 x 1024 = 327,680 tokens (= 20x d_in even for SWA o_proj d_in=16,384!)
    cal_fw = pack_raw_texts(tok, fw_cal_docs[:260], n_seqs=160, seq_len=1024)
    cal_wt = pack_raw_texts(tok, wt_cal_docs, n_seqs=80, seq_len=1024)
    cal_ch = pack_chat_turns(tok, chat_cal_convs, n_seqs=80, seq_len=1024)
    cal_seqs = cal_fw + cal_wt + cal_ch
    assert len(cal_seqs) == 320, f"Expected 320 calib seqs, got {len(cal_seqs)} ({len(cal_fw)}/{len(cal_wt)}/{len(cal_ch)})"

    val_wt = pack_raw_texts(tok, wt_val_docs, n_seqs=16, seq_len=512)
    val_fw = pack_raw_texts(tok, fw_val_docs[:16], n_seqs=8, seq_len=512)
    val_ch_convs = [
        [
            {"role": "user", "content": TECH_VAL_PROMPTS[i % len(TECH_VAL_PROMPTS)]},
            {"role": "assistant", "reasoning_content": "Let me carefully derive and explain each step.", "content": txt[:2600]},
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
