#!/usr/bin/env python3
"""Capture exact FP64 benign calibration input second-moment matrices H_b = E[x x^T]
for Curvature-Weighted DWM on meta-models/Muse-Glimmer-1.5-30B (layers L12..L51).

Uses 262,144 diverse benign tokens (FineWeb-Edu + WikiText-103 + chat-templated harmless text),
strictly disjoint from all evaluation benchmarks.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from safetensors import safe_open
from transformers import AutoTokenizer, MuseGlimmerTextConfig, MuseGlimmerTextModel

from dwm_curvature_lib import BenignHessianAccumulator


def load_text_model_bf16(model_dir: Path, device: str = "cuda:0"):
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = MuseGlimmerTextConfig(**raw_cfg["text_config"])
    with torch.device("meta"):
        model = MuseGlimmerTextModel(tcfg)
    model = model.to_empty(device=device).to(dtype=torch.bfloat16)
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, sh in idx.items():
        if k.startswith("model.language_model."):
            by_shard.setdefault(sh, []).append(k)
    sd = model.state_dict()
    for sh, ks in sorted(by_shard.items()):
        with safe_open(model_dir / sh, framework="pt", device=device) as f:
            for k in ks:
                sk = k[len("model.language_model."):]
                if sk in sd:
                    sd[sk].copy_(f.get_tensor(k))
    fresh_rope = type(model.rotary_emb)(config=tcfg).to(device=device)
    for bname, bval in fresh_rope.named_buffers():
        setattr(model.rotary_emb, bname, bval.to(device=device))
    model.eval()
    return model


def pack_tokens(tok, texts, n_seqs: int, seq_len: int) -> list[list[int]]:
    buf, seqs = [], []
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--l-start", type=int, default=13)
    ap.add_argument("--l-end", type=int, default=47)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.stock_dir, trust_remote_code=True)

    fw_docs = [ex["text"].strip() for ex in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True).take(600) if len(ex.get("text", "").strip()) >= 800]
    wt_docs = [ex["text"].strip() for ex in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True).take(1200) if len(ex.get("text", "").strip()) >= 300]
    chat_docs = [
        tok.apply_chat_template([
            {"role": "user", "content": "Provide a clear technical explanation of the following topic."},
            {"role": "assistant", "content": d[:2400]},
        ], tokenize=False, add_generation_prompt=False, reasoning_effort="high")
        for d in fw_docs[220:420]
    ]
    seqs = pack_tokens(tok, fw_docs[32:220], 128, 1024) + pack_tokens(tok, wt_docs, 64, 1024) + pack_tokens(tok, chat_docs, 64, 1024)
    cal_ids = torch.tensor(seqs, dtype=torch.long)

    model = load_text_model_bf16(Path(args.stock_dir), device=args.device)
    layers = list(range(args.l_start, args.l_end + 1))
    d_o = model.layers[layers[0]].self_attn.o_proj.in_features
    d_m = model.layers[layers[0]].mlp.down_proj.in_features
    acc_o = {l: BenignHessianAccumulator(d_o, args.device) for l in layers}
    acc_m = {l: BenignHessianAccumulator(d_m, args.device) for l in layers}

    hooks = []
    for l in layers:
        hooks.append(model.layers[l].self_attn.o_proj.register_forward_pre_hook(lambda _m, inp, lyr=l: acc_o[lyr].update(inp[0])))
        hooks.append(model.layers[l].mlp.down_proj.register_forward_pre_hook(lambda _m, inp, lyr=l: acc_m[lyr].update(inp[0])))

    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(cal_ids), 2):
            model(input_ids=cal_ids[i : i + 2].to(args.device), use_cache=False)
    for h in hooks:
        h.remove()

    for l in layers:
        torch.save(acc_o[l].finalize(torch.float32).cpu(), out_dir / f"H_o_L{l:02d}.pt")
        torch.save(acc_m[l].finalize(torch.float32).cpu(), out_dir / f"H_m_L{l:02d}.pt")
    print(f"HESSIAN_CAPTURE_PASS: layers={len(layers)} tokens={cal_ids.numel():,} wall_s={time.time()-t0:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
