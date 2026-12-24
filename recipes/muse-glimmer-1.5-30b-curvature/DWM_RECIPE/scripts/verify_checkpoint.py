#!/usr/bin/env python3
"""Standalone byte-exact checkpoint verifier for locally rebuilt Muse-Glimmer-1.5-30B Curvature-Weighted DWM BF16 master (upstream of public -NVFP4 and -FP8 releases).

Verifies against pristine meta-models/Muse-Glimmer-1.5-30B:
- Exact 12 shards and 1,436/1,436 keys with matching shapes & dtypes
- Strictly 70/70 target DWM matrices (L13..L47 self_attn.o_proj & mlp.down_proj) modified
- All 1,366/1,366 untouched keys (809 vision + 409 norms + embeddings + lm_head + L0..L12 + L48..L51) 100% byte-identical
- Zero NaN/Inf across all floating-point tensors
"""
import argparse, json, time
from pathlib import Path
import torch
from safetensors import safe_open

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", required=True, help="Path to pristine meta-models/Muse-Glimmer-1.5-30B")
    ap.add_argument("--derisked-dir", required=True, help="Path to Muse-Glimmer-1.5-30B-DERISKED")
    args = ap.parse_args()

    t0 = time.time()
    stock, derisked = Path(args.stock_dir), Path(args.derisked_dir)
    idx_s = json.loads((stock / "model.safetensors.index.json").read_text())["weight_map"]
    idx_d = json.loads((derisked / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(idx_s.keys()) == set(idx_d.keys()), "Tensor key set mismatch!"

    expected_edited = set()
    for L in range(13, 48):
        expected_edited.add(f"model.language_model.layers.{L}.self_attn.o_proj.weight")
        expected_edited.add(f"model.language_model.layers.{L}.mlp.down_proj.weight")

    checked = edited_ok = untouched_exact = vision_exact = norms_exact = nan_inf = 0
    mismatches = []
    for sh in sorted(set(idx_s.values())):
        with safe_open(stock / sh, framework="pt", device="cpu") as fs, safe_open(derisked / sh, framework="pt", device="cpu") as fd:
            for k in fs.keys():
                ts, td = fs.get_tensor(k), fd.get_tensor(k)
                checked += 1
                if ts.shape != td.shape or ts.dtype != td.dtype:
                    mismatches.append((k, "shape/dtype"))
                    continue
                if td.is_floating_point() and (torch.isnan(td).any() or torch.isinf(td).any()):
                    nan_inf += 1
                if k in expected_edited:
                    if torch.equal(ts, td):
                        mismatches.append((k, "expected_edited_unchanged"))
                    else:
                        edited_ok += 1
                else:
                    if not torch.equal(ts, td):
                        mismatches.append((k, "untouched_modified"))
                    else:
                        untouched_exact += 1
                        if "vision" in k: vision_exact += 1
                        if "norm" in k: norms_exact += 1

    ok = (not mismatches and nan_inf == 0 and edited_ok == 70 and checked == 1436)
    print(json.dumps({
        "verdict": "VERIFY_PASS" if ok else "VERIFY_FAIL",
        "wall_s": round(time.time() - t0, 2),
        "total_keys": checked,
        "edited_keys_ok": edited_ok,
        "untouched_keys_byte_exact": untouched_exact,
        "vision_keys_byte_exact": vision_exact,
        "norm_keys_byte_exact": norms_exact,
        "nan_inf_count": nan_inf,
        "mismatches": mismatches,
    }, indent=2))
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
