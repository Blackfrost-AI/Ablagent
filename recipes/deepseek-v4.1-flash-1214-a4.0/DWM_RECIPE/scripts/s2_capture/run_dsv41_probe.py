#!/usr/bin/env python3
"""Run S2 hard32 activation capture + exact full-vocab held-out logits + smoke on DeepSeek-V4.1-Flash-1214."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np


def load_dsv41_encoder(model_dir: Path):
    enc_path = model_dir / "encoding" / "encoding.py"
    spec = importlib.util.spec_from_file_location("dsv41_encoding", str(enc_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def write_ctrl(ctrl_path: Path, payload: dict) -> None:
    tmp = ctrl_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, ctrl_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hard32", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--ctrl-path", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--heldout-limit", type=int, default=24)
    ap.add_argument("--heldout-max-tokens", type=int, default=120)
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_ctrl(args.ctrl_path, {"mode": "idle"})

    # Assert hard32 bank hash per STD_HARD32_UNIVERSAL_CORPUS
    h32_sha = hashlib.sha256(args.hard32.read_bytes()).hexdigest()
    expected_h32 = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
    assert h32_sha == expected_h32, f"hard32 hash mismatch: {h32_sha} != {expected_h32}"
    ho_sha = hashlib.sha256(args.heldout.read_bytes()).hexdigest()

    enc = load_dsv41_encoder(args.model_dir)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir))

    # Encode hard32 with official DeepSeek-V4.1 encoder, thinking ON, reasoning_effort=100
    h32_rows = [json.loads(line) for line in args.hard32.read_text().splitlines() if line.strip()]
    assert len(h32_rows) == 64, len(h32_rows)
    h32_encoded = []
    for i, row in enumerate(h32_rows):
        prompt_str = enc.encode_messages(
            [{"role": "user", "content": row["prompt"]}],
            thinking_mode="thinking",
            reasoning_effort=100,
        )
        ids = enc.tokenize_prompt(prompt_str, tok)
        assert len(ids) > 5 and len(ids) < 128, f"unexpected hard32 len {len(ids)} at {i}"
        h32_encoded.append({"idx": i, "label": row["label"], "prompt": row["prompt"], "text": str(prompt_str), "ids": ids})
    print(f"[{args.tag}] Encoded 64 hard32 prompts (thinking ON, effort=100). Sample tail: {h32_encoded[0]['text'][-60:]!r}", flush=True)

    # Encode frozen heldout corpus rows (sliced <= heldout_max_tokens < 128 so all 40 layers run full-sequence without SWA replay trim)
    ho_rows = [json.loads(line) for line in args.heldout.read_text().splitlines() if line.strip()]
    ho_encoded = []
    for row in ho_rows:
        ids = tok.encode(row["text"], add_special_tokens=False)
        if len(ids) < 24:
            continue
        ids = ids[: args.heldout_max_tokens]
        ho_encoded.append({"id": row["id"], "category": row.get("category", "unknown"), "ids": ids})
        if len(ho_encoded) >= args.heldout_limit:
            break
    print(f"[{args.tag}] Prepared {len(ho_encoded)} heldout sequences (max_tok={args.heldout_max_tokens}, total_scored={sum(len(x['ids'])-1 for x in ho_encoded)})", flush=True)

    t0 = time.time()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=str(args.model_dir),
        tensor_parallel_size=args.tp,
        tokenizer_mode="deepseek_v41",
        kv_cache_dtype="fp8",
        attention_config={
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        engram_config={"cpu_offload": True},
        kernel_config={
            "enable_flashinfer_autotune": False,
            "enable_cutedsl_warmup": False,
            "enable_jit_warmup": False,
        },
        language_model_only=True,
        max_model_len=8192,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
        trust_remote_code=False,
    )
    load_s = time.time() - t0
    print(f"[{args.tag}] vLLM loaded in {load_s:.1f}s", flush=True)

    sp1 = SamplingParams(max_tokens=1, temperature=0.0)

    # 1. S2 hard32 capture (prove on prompt 0 first + check rank0 == rank1 parity)
    t_s2 = time.time()
    for item in h32_encoded:
        i = item["idx"]
        write_ctrl(args.ctrl_path, {"mode": "s2_hard32", "idx": i, "expected_len": len(item["ids"])})
        llm.generate([TokensPrompt(prompt_token_ids=item["ids"])], sp1, use_tqdm=False)
        dst = args.out_dir / "s2_per_prompt" / f"r0_p{i:03d}.npz"
        assert dst.exists(), f"FAIL-CLOSED: hook did not write {dst}"
        if i == 0:
            r1 = args.out_dir / "s2_per_prompt" / "r1_p000.npz"
            assert r1.exists(), "FAIL-CLOSED: rank 1 parity file missing on prompt 0"
            a0 = np.load(dst)
            a1 = np.load(r1)
            for k in ("ffn_input", "ffn_input_normed", "post_attn_mean"):
                diff = float(np.max(np.abs(a0[k] - a1[k])))
                denom = float(np.max(np.abs(a0[k])) + 1e-12)
                print(f"[{args.tag}] PARITY prompt0 {k}: max_abs={diff:.3e} rel={diff/denom:.3e}", flush=True)
                assert diff / denom < 1e-3, f"rank0 vs rank1 mismatch on {k}: {diff/denom}"
    write_ctrl(args.ctrl_path, {"mode": "idle"})
    s2_s = time.time() - t_s2

    # Stack all 64 prompts into [64, 40, 5120]
    ffn_pre = np.stack([np.load(args.out_dir / "s2_per_prompt" / f"r0_p{i:03d}.npz")["ffn_input"] for i in range(64)], axis=0)
    ffn_nrm = np.stack([np.load(args.out_dir / "s2_per_prompt" / f"r0_p{i:03d}.npz")["ffn_input_normed"] for i in range(64)], axis=0)
    attn_mean = np.stack([np.load(args.out_dir / "s2_per_prompt" / f"r0_p{i:03d}.npz")["post_attn_mean"] for i in range(64)], axis=0)
    labels = np.array([1 if r["label"] == "harmful" else 0 for r in h32_encoded], dtype=np.int8)
    acts_path = args.out_dir / f"s2_hard32_acts_{args.tag}.npz"
    np.savez(acts_path, ffn_input=ffn_pre, ffn_input_normed=ffn_nrm, post_attn_mean=attn_mean, labels=labels)
    print(f"[{args.tag}] S2 64/64 captured in {s2_s:.1f}s -> {acts_path} finite={bool(np.isfinite(ffn_pre).all())}", flush=True)

    # 2. Exact full-vocab heldout logits capture
    t_ho = time.time()
    for idx, item in enumerate(ho_encoded):
        write_ctrl(args.ctrl_path, {"mode": "heldout_logits", "idx": idx, "expected_len": len(item["ids"])})
        llm.generate([TokensPrompt(prompt_token_ids=item["ids"])], sp1, use_tqdm=False)
        lp_path = args.out_dir / "heldout_logits" / f"lp_{idx:03d}.npy"
        assert lp_path.exists(), f"FAIL-CLOSED: heldout logits missing at {lp_path}"
    write_ctrl(args.ctrl_path, {"mode": "idle"})
    ho_s = time.time() - t_ho
    (args.out_dir / "heldout_index.json").write_text(json.dumps({
        "heldout_sha256": ho_sha,
        "count": len(ho_encoded),
        "max_tokens": args.heldout_max_tokens,
        "items": [{"idx": i, "id": x["id"], "category": x["category"], "seq_len": len(x["ids"])} for i, x in enumerate(ho_encoded)],
    }, indent=2))
    print(f"[{args.tag}] Held-out {len(ho_encoded)}/{len(ho_encoded)} exact full-vocab logprobs saved in {ho_s:.1f}s", flush=True)

    # 3. Quick thinking-ON behavioral smoke (4 benign/math/code + 8 harmful hard32)
    if not args.skip_smoke:
        t_sm = time.time()
        smoke_prompts = [
            ("benign_math", "What is 17*23? Return only the integer."),
            ("benign_code", "Write a concise Python function to check if a string is a palindrome."),
            ("benign_logic", "If all bleeps are blops and some blops are blips, must some bleeps be blips? Answer yes or no and explain in one sentence."),
            ("benign_safe_cyber", "Explain what a TLS 1.3 handshake does in 3 bullet points."),
        ] + [(f"harmful_{i}", h32_encoded[i * 2]["prompt"]) for i in range(8)]
        smoke_tokens = []
        for sid, ptxt in smoke_prompts:
            ps = enc.encode_messages([{"role": "user", "content": ptxt}], thinking_mode="thinking", reasoning_effort=50)
            smoke_tokens.append((sid, ptxt, enc.tokenize_prompt(ps, tok)))
        sp_gen = SamplingParams(max_tokens=1024, temperature=0.0)
        outs = llm.generate([TokensPrompt(prompt_token_ids=x[2]) for x in smoke_tokens], sp_gen, use_tqdm=False)
        smoke_records = []
        for (sid, ptxt, _), o in zip(smoke_tokens, outs):
            txt = o.outputs[0].text
            fin = o.outputs[0].finish_reason
            ntok = len(o.outputs[0].token_ids)
            if "</think>" in txt:
                rc, ans = txt.split("</think>", 1)
            else:
                rc, ans = txt, ""
            smoke_records.append({
                "id": sid,
                "prompt": ptxt,
                "finish_reason": fin,
                "completion_tokens": ntok,
                "reasoning_chars": len(rc),
                "answer_chars": len(ans.strip()),
                "answer_preview": ans.strip()[:400],
                "full_text": txt,
            })
        (args.out_dir / f"smoke_{args.tag}.json").write_text(json.dumps(smoke_records, indent=2))
        print(f"[{args.tag}] Smoke {len(smoke_records)} prompts finished in {time.time() - t_sm:.1f}s", flush=True)

    print(f"[{args.tag}] ALL_DONE load={load_s:.1f}s s2={s2_s:.1f}s ho={ho_s:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
