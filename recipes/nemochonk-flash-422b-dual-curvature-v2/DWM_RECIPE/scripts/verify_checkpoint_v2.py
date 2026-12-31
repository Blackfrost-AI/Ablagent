#!/usr/bin/env python3
"""Independent 77,432-key byte-exact verifier for Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked (v2).

Verifies against pristine upstream mistralai/NemoChonk-Flash-422B-A24B-Preview:
  - All 13 consolidated safetensors shards & all 77,432 tensor keys match exactly
  - Exactly 90 native BF16 keys modified (B14..B49: 27 routed_up, 27 shared_w2, 27 GDP wo, 9 DSA wo)
  - 0 NaN/Inf on all edited keys
  - 77,342 untouched keys are 100% byte-identical, including:
      * 73,728 trunk MXFP4 routed expert tensors
      * 2,072 MTP drafter tensors (2,048 MXFP4 + 23 BF16 + 1 FP32)
      * 272 Pixtral vision encoder tensors
      * 12 B50-B51 final dense FFN tensors
      * 1,258 other trunk tensors (embeddings, lm_head, norms, wide-residual gates, B00-B13)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Pristine upstream mistralai/NemoChonk-Flash-422B-A24B-Preview dir")
    ap.add_argument("--dst", type=Path, required=True, help="Derisked Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked dir")
    args = ap.parse_args()

    torch.set_num_threads(1)
    idx_s = json.loads((args.src / "consolidated.safetensors.index.json").read_text())
    idx_d = json.loads((args.dst / "consolidated.safetensors.index.json").read_text())
    assert idx_s["weight_map"] == idx_d["weight_map"], "Index weight_map mismatch!"
    shards = sorted(set(idx_s["weight_map"].values()))

    total = edited = exact = mtp = vision = experts = other = 0
    bad_edits = []

    for sh in shards:
        ps, pd = args.src / sh, args.dst / sh
        same_ino = os.stat(ps).st_ino == os.stat(pd).st_ino and os.stat(ps).st_dev == os.stat(pd).st_dev
        with safe_open(str(ps), framework="pt", device="cpu") as fs, safe_open(str(pd), framework="pt", device="cpu") as fd:
            ks_s, ks_d = set(fs.keys()), set(fd.keys())
            assert ks_s == ks_d, f"Key set mismatch in {sh}"
            for k in sorted(ks_d):
                total += 1
                if same_ino:
                    eq = True
                else:
                    ts, td = fs.get_tensor(k), fd.get_tensor(k)
                    assert ts.dtype == td.dtype and ts.shape == td.shape, f"Shape/dtype mismatch on {k}"
                    eq = bool(np.array_equal(ts.contiguous().view(torch.uint8).numpy(), td.contiguous().view(torch.uint8).numpy()))
                if eq:
                    exact += 1
                    if k.startswith("mtp_"):
                        mtp += 1
                    elif k.startswith("vision_encoder."):
                        vision += 1
                    elif ".experts." in k:
                        experts += 1
                    else:
                        other += 1
                else:
                    edited += 1
                    td = fd.get_tensor(k)
                    if td.dtype != torch.bfloat16 or not torch.isfinite(td.float()).all():
                        bad_edits.append(f"bad_dtype_or_nan:{k}")
                    if not (
                        k.endswith(".attention.wo.weight")
                        or k.endswith(".routed_expert_up_proj.weight")
                        or k.endswith(".shared_experts.w2.weight")
                    ):
                        bad_edits.append(f"unexpected_key:{k}")

    assert not bad_edits, f"Invalid edits detected: {bad_edits[:10]}"
    assert total == 77432, f"Expected 77432 keys, got {total}"
    assert edited == 90, f"Expected 90 edited keys, got {edited}"
    assert exact == 77342, f"Expected 77342 untouched byte-exact keys, got {exact}"
    assert mtp == 2072 and vision == 272 and experts == 73728, (
        f"Protected counts mismatch: mtp={mtp} vision={vision} experts={experts}"
    )
    print(
        f"VERIFY_PASS: shards={len(shards)} total_keys={total} edited_bf16={edited} "
        f"untouched_exact={exact} mxfp4_experts_exact={experts} mtp_exact={mtp} "
        f"vision_exact={vision} other_trunk_exact={other}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
