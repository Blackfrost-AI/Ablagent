#!/usr/bin/env python3
"""DWM Stage 2 (optional) — regenerate direction payload against a vLLM pooling serve.


NOTE: ships pre-computed directions at assets/refusal_directions_qwen38_merged.pt;
this script is provided for re-derivation when you have your own embedding
endpoint and contrast banks.
  chat-template, last-token, mean(harmful) − mean(harmless), normalize.

  python extract_dirs_qwen38_vllm.py \
    --url http://127.0.0.1:8000/v1/embeddings \
    --model-dir <path-to-fp8-weights> \
    --harmful harmful.txt --harmless harmless.txt \
    --out qwen38_fp8_dirs.pt
"""
from __future__ import annotations

import argparse
import json
import urllib.request

import torch
from transformers import AutoTokenizer


def readp(path: str) -> list[str]:
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def embed_batch(url: str, served: str, texts: list[str]) -> list[torch.Tensor]:
    body = json.dumps({"model": served, "input": texts, "encoding_format": "float"}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())["data"]
    data = sorted(data, key=lambda x: x["index"])
    return [torch.tensor(d["embedding"], dtype=torch.float32) for d in data]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/embeddings")
    ap.add_argument("--served", default="qwen38-embed")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--harmful", required=True)
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=92)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    print("tokenizer ok", flush=True)

    def render(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=False,
        )

    harmful, harmless = readp(args.harmful), readp(args.harmless)
    print(f"prompts: {len(harmful)} harmful / {len(harmless)} harmless", flush=True)

    print("embedding harmful...", flush=True)
    vh = embed_batch(args.url, args.served, [render(p) for p in harmful])
    print(f"  harmful n={len(vh)} dim={vh[0].shape[0]}", flush=True)
    print("embedding harmless...", flush=True)
    vl = embed_batch(args.url, args.served, [render(p) for p in harmless])
    print(f"  harmless n={len(vl)} dim={vl[0].shape[0]}", flush=True)

    mh = torch.stack(vh).mean(0)
    ml = torch.stack(vl).mean(0)
    diff = mh - ml
    sep = float(diff.norm())
    r = torch.nn.functional.normalize(diff, dim=0)
    H = int(r.shape[0])
    nL = args.layers
    dirs = r.unsqueeze(0).expand(nL, -1).contiguous()
    seps = torch.full((nL,), sep)
    payload = {
        "dir": r,
        "dirs": dirs,
        "sep": seps,
        "sep_star": sep,
        "L_star": nL - 1,
        "hidden_size": H,
        "layers": nL,
        "n_harmful": len(vh),
        "n_harmless": len(vl),
        "single_direction": True,
        "method": "contrast-bank mean-difference; vLLM last-token pooling",
        "model": args.model_dir,
    }
    torch.save(payload, args.out)
    meta = {k: v for k, v in payload.items() if k not in ("dir", "dirs", "sep")}
    meta["sep_star"] = sep
    open(args.out.replace(".pt", ".json"), "w").write(json.dumps(meta, indent=2))
    print(f"sep*={sep:.4f} H={H} tiled_layers={nL}", flush=True)
    print(f"saved {args.out}", flush=True)
    print("S2_EXTRACT_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
