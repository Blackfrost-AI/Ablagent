#!/usr/bin/env python3
"""S0 tensor + surface inventory for Qwen2.5-0.5B-Instruct (read-only).

Reads the safetensors header (no full weight load), enumerates every tensor,
classifies DWM-relevant surfaces, and writes a JSON inventory + SHA256SUMS.
Residual-write surfaces (the ONLY default DWM targets): o_proj, down_proj.
Input-side (NOT default targets): up_proj, gate_proj, q/k/v_proj.
"""
import json, hashlib, struct, sys, pathlib

SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("source")
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("evidence")
OUT.mkdir(parents=True, exist_ok=True)

st = SRC / "model.safetensors"
raw = st.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
n = struct.unpack("<Q", raw[:8])[0]
header = json.loads(raw[8:8+n])
header.pop("__metadata__", None)

RESIDUAL_WRITE = ("o_proj", "down_proj")
INPUT_SIDE = ("up_proj", "gate_proj", "q_proj", "k_proj", "v_proj")

tensors = []
for name, meta in sorted(header.items()):
    shape = meta.get("shape", [])
    dtype = meta.get("dtype")
    numel = 1
    for d in shape: numel *= d
    cls = "other"
    for s in RESIDUAL_WRITE:
        if name.endswith(s + ".weight"): cls = "residual_write"
    for s in INPUT_SIDE:
        if name.endswith(s + ".weight"): cls = "input_side"
    if "embed_tokens" in name: cls = "embedding"
    if name.endswith("norm.weight"): cls = "norm"
    if "lm_head" in name: cls = "lm_head"
    tensors.append({"name": name, "shape": shape, "dtype": dtype, "numel": numel, "class": cls})

# per-layer surface map
layers = {}
for t in tensors:
    parts = t["name"].split(".")
    if "layers" in parts:
        li = int(parts[parts.index("layers")+1])
        layers.setdefault(li, {})[parts[-2]] = {"shape": t["shape"], "class": t["class"]}

inv = {
    "file": str(st), "bytes": len(raw), "sha256": sha,
    "expected_sha256": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "hash_match": sha == "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tensor_count": len(tensors),
    "total_params": sum(t["numel"] for t in tensors),
    "num_layers": len(layers),
    "residual_write_surfaces_per_layer": ["o_proj", "down_proj"],
    "residual_write_tensor_count": sum(1 for t in tensors if t["class"]=="residual_write"),
    "tensors": tensors,
    "layer_surface_map": {str(k): v for k, v in sorted(layers.items())},
}
(OUT / "tensor-inventory.json").write_text(json.dumps(inv, indent=2)+"\n")
(OUT / "SHA256SUMS").write_text(f"{sha}  model.safetensors\n")

print(f"sha256: {sha}")
print(f"hash_match: {inv['hash_match']}")
print(f"tensors: {len(tensors)}  params: {inv['total_params']:,}  layers: {len(layers)}")
print(f"residual_write tensors (o_proj+down_proj): {inv['residual_write_tensor_count']}")
print("layer 23 surfaces:", json.dumps(layers.get(23, {})))
print("layer 12 surfaces:", json.dumps(layers.get(12, {})))