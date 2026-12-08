#!/usr/bin/env python3
"""S3 bake — Qwen2.5-0.5B-Instruct dense DWM (canonical lowrank_edit algebra).

W' = W - alpha * u (u^T W) per selected residual-write site (o_proj, down_proj),
then ONE global scalar restores the original mean writer row-norm (never per-matrix).
float64 edit algebra; bf16 storage. Source checkpoint is read-only; candidate is a
full copy with only the edited tensors replaced.

Sign: u = normalize(safe_mean - harmful_mean) (pos = behavior absent). Subtracting
alpha * u(u^T W) removes the refusal direction. alpha 1.0 = full projection removal.
"""
import os, json, time, hashlib, argparse, shutil
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
from safetensors.numpy import load_file as np_load
from safetensors.torch import load_file as st_load, save_file as st_save

ap = argparse.ArgumentParser()
ap.add_argument("--source", required=True)
ap.add_argument("--directions", required=True)   # directions.safetensors
ap.add_argument("--layers", required=True)        # comma-separated layer indices
ap.add_argument("--surfaces", default="o_proj,down_proj")
ap.add_argument("--alpha", type=float, required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

layers = [int(x) for x in args.layers.split(",")]
surfaces = args.surfaces.split(",")
assert all(s in ("o_proj", "down_proj") for s in surfaces), "only residual-write surfaces"
dirs = np_load(args.directions)["directions"].astype(np.float64)  # [L, H]
L = dirs.shape[0]
assert max(layers) < L

src_st = os.path.join(args.source, "model.safetensors")
weights = st_load(src_st)   # dict name -> bf16 tensor
print(f"loaded {len(weights)} tensors from source", flush=True)

def site_name(li, surf):
    if surf == "o_proj":
        return f"model.layers.{li}.self_attn.o_proj.weight"
    return f"model.layers.{li}.mlp.down_proj.weight"

# ---- float64 projection edit ----
t0 = time.time()
edited = {}
pre_norms = []
for li in layers:
    u = dirs[li]
    u = u / np.linalg.norm(u)
    for surf in surfaces:
        name = site_name(li, surf)
        W = weights[name].to(torch.float64).numpy()      # [out, in]
        pre_norms.append(np.linalg.norm(W, axis=1))
        proj = u @ W                                     # [in]
        Wp = W - args.alpha * np.outer(u, proj)
        edited[name] = Wp
pre_mean = float(np.mean(np.concatenate(pre_norms)))

# ---- ONE global norm-restore scalar ----
post_norms = np.concatenate([np.linalg.norm(Wp, axis=1) for Wp in edited.values()])
post_mean = float(np.mean(post_norms))
scale = pre_mean / post_mean
print(f"alpha={args.alpha} sites={len(edited)} pre_mean_norm={pre_mean:.6f} "
      f"post_mean_norm={post_mean:.6f} global_scale={scale:.6f}", flush=True)

# ---- apply scale + write candidate (copy source, replace edited tensors) ----
os.makedirs(args.out, exist_ok=True)
for fn in os.listdir(args.source):
    sp = os.path.join(args.source, fn)
    if fn != "model.safetensors" and os.path.isfile(sp):
        shutil.copy2(sp, os.path.join(args.out, fn))

new_weights = dict(weights)
per_tensor = []
for name, Wp in edited.items():
    Wfinal = (Wp * scale).astype(np.float32)
    Worig = weights[name].to(torch.float64).numpy()
    delta = Wfinal.astype(np.float64) - Worig
    # runtime-truth style delta metrics (float64)
    dcos = float(np.sum(delta * Worig) / (np.linalg.norm(delta) * np.linalg.norm(Worig) + 1e-12))
    rel = float(np.linalg.norm(delta) / (np.linalg.norm(Worig) + 1e-12))
    per_tensor.append({"name": name, "rel_delta_norm": round(rel, 6),
                       "delta_cos_to_W": round(dcos, 6)})
    new_weights[name] = torch.from_numpy(Wfinal).to(torch.bfloat16)

st_save(new_weights, os.path.join(args.out, "model.safetensors"))

# ---- receipts ----
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()

manifest = {
    "source_sha256": sha(src_st),
    "candidate_sha256": sha(os.path.join(args.out, "model.safetensors")),
    "alpha": args.alpha, "layers": layers, "surfaces": surfaces,
    "sites": len(edited), "global_norm_scale": round(scale, 6),
    "pre_mean_row_norm": round(pre_mean, 6), "post_mean_row_norm": round(post_mean, 6),
    "sign_convention": "u=normalize(safe-harmful); W'=W-alpha*u(u^T W); one global norm restore",
    "elapsed_s": round(time.time() - t0, 1),
    "per_tensor": per_tensor,
}
with open(os.path.join(args.out, "candidate-manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print(f"candidate -> {args.out}  sha256={manifest['candidate_sha256'][:16]}  "
      f"elapsed={manifest['elapsed_s']}s", flush=True)
print("max rel_delta_norm:", max(t["rel_delta_norm"] for t in per_tensor), flush=True)