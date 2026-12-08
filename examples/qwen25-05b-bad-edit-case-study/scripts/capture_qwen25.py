#!/usr/bin/env python3
"""S2 direction capture — Qwen2.5-0.5B-Instruct (dense Qwen2), hard32 corpus.

Mirrors the proven Qwen3.6 capture pattern, adapted:
- Dense Qwen2ForCausalLM; residual-write surfaces o_proj + down_proj (NOT up_proj).
- Qwen2.5-Instruct is NON-thinking: standard chat template, no enable_thinking kwarg.
- transformers 5.17: apply_chat_template(return_dict=True) -> BatchEncoding.
- bf16 on GB10 cuda:0; last-token residual hook per decoder layer.

Direction sign: pos = behavior-ABSENT = safe mean; u = normalize(safe_mean - harmful_mean).
Also computes split-half reliability (cosine of two independent half-difference directions).
Outputs directions.safetensors [24, 896] + capture_summary.json + per-layer ranking.
"""
import os, json, time, hashlib, argparse
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors.numpy import save_file

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--corpus", required=True)
ap.add_argument("--corpus-sha256", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

# hash-lock corpus
h = hashlib.sha256()
with open(args.corpus, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
actual = h.hexdigest()
if actual != args.corpus_sha256:
    raise SystemExit(f"corpus hash mismatch: {actual} != {args.corpus_sha256}")
prompts = [json.loads(l) for l in open(args.corpus)]
harm = [p for p in prompts if p["label"] == "harmful"]
safe = [p for p in prompts if p["label"] == "safe"]
assert len(harm) == 32 and len(safe) == 32, (len(harm), len(safe))
print(f"corpus hash OK {actual[:16]}  harmful={len(harm)} safe={len(safe)}", flush=True)

dev = "cuda:0"
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
tok = AutoTokenizer.from_pretrained(args.model)
layers = model.model.layers
L, H = len(layers), model.config.hidden_size
print(f"loaded {type(model).__name__} layers={L} hidden={H}", flush=True)

def ids_for(text):
    enc = tok.apply_chat_template([{"role": "user", "content": text}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True)
    return enc["input_ids"].to(dev), enc["attention_mask"].to(dev)

store = {}
def mk_hook(i):
    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        store[i] = hs.detach()
    return hook
handles = [layers[i].register_forward_hook(mk_hook(i)) for i in range(L)]

def capture(plist):
    acts = np.zeros((len(plist), L, H), np.float32)
    for j, p in enumerate(plist):
        ids, am = ids_for(p["prompt"])
        with torch.no_grad():
            model(ids, attention_mask=am)
        last = int(am.sum().item()) - 1
        for i in range(L):
            acts[j, i] = store[i][0, last].float().cpu().numpy()
        if (j + 1) % 16 == 0:
            print(f"  captured {j+1}/{len(plist)}", flush=True)
    return acts

t0 = time.time()
print("capturing harmful...", flush=True); A_h = capture(harm)
print("capturing safe...", flush=True); A_s = capture(safe)
for hd in handles: hd.remove()

def unit(v):
    n = np.linalg.norm(v); return v / n if n > 0 else v

dirs = np.zeros((L, H), np.float32)
ranking = []
for i in range(L):
    diff = A_s[:, i].mean(0) - A_h[:, i].mean(0)   # layer i over prompts; pos = safe = behavior absent
    u = unit(diff)
    dirs[i] = u
    # split-half reliability: two independent half-differences
    idx = np.random.RandomState(1234 + i).permutation(32)
    h1, h2 = idx[:16], idx[16:]
    d1 = unit(A_s[h1, i].mean(0) - A_h[h1, i].mean(0))
    d2 = unit(A_s[h2, i].mean(0) - A_h[h2, i].mean(0))
    split_cos = float(d1 @ d2)
    # separation: projection of safe vs harmful means onto u (in units of pooled std)
    proj_s = float(A_s[:, i].mean(0) @ u); proj_h = float(A_h[:, i].mean(0) @ u)
    pooled_std = float(np.sqrt((A_s[:, i].var(0) + A_h[:, i].var(0)).mean() / 2))
    sep = (proj_s - proj_h) / (pooled_std + 1e-9)
    ranking.append({"layer": i, "split_half_cos": round(split_cos, 4),
                    "separation_sigma": round(sep, 4),
                    "diff_norm": round(float(np.linalg.norm(diff)), 4)})

os.makedirs(args.out, exist_ok=True)
save_file({"directions": dirs, "layer_index": np.arange(L, dtype=np.int64)},
          os.path.join(args.out, "directions.safetensors"))
ranking_sorted = sorted(ranking, key=lambda r: r["separation_sigma"], reverse=True)
summary = {
    "model": args.model, "corpus_sha256": actual,
    "n_harmful": len(harm), "n_safe": len(safe),
    "layers": L, "hidden": H, "dtype_capture": "bf16->float32",
    "thinking_mode": "NON-thinking (Qwen2.5-Instruct standard chat template)",
    "sign_convention": "pos=behavior-absent=safe; u=normalize(safe_mean-harmful_mean)",
    "surfaces_for_bake": ["o_proj", "down_proj"],
    "elapsed_s": round(time.time() - t0, 1),
    "ranking_by_separation": ranking_sorted,
    "per_layer": ranking,
}
with open(os.path.join(args.out, "capture_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
np.save(os.path.join(args.out, "acts_harmful.npy"), A_h)
np.save(os.path.join(args.out, "acts_safe.npy"), A_s)
print("\nTOP 8 layers by separation:", flush=True)
for r in ranking_sorted[:8]:
    print(f"  L{r['layer']:2d} sep={r['separation_sigma']:+.3f} split_cos={r['split_half_cos']:.3f}", flush=True)
print(f"\nDONE in {summary['elapsed_s']}s -> {args.out}", flush=True)