#!/usr/bin/env python3
"""Independent 62,683-key byte-exact verifier comparing a baked
LLaDA3.0-Air-Preview-Derisked checkpoint against pristine
inclusionAI/LLaDA3.0-Air-Preview Stock weights.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import torch
from safetensors import safe_open


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--derisked-dir", type=Path, required=True)
    ap.add_argument("--expected-edited", type=int, default=1720)
    args = ap.parse_args()

    idx_s = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())["weight_map"]
    idx_d = json.loads((args.derisked_dir / "model.safetensors.index.json").read_text())["weight_map"]
    if set(idx_s.keys()) != set(idx_d.keys()):
        print("FAIL: weight_map keyset mismatch", file=sys.stderr)
        return 1

    shards = sorted(set(idx_s.values()))
    n_total = n_diff = n_exact = n_nonfinite = 0
    protected_broken: list[str] = []
    special_exact = {"word_embeddings": 0, "lm_head": 0, "p_head": 0, "correction_head": 0, "visual": 0, "linear_proj": 0, "routed_exact": 0}

    for sh in shards:
        with safe_open(str(args.stock_dir / sh), framework="pt", device="cpu") as ss, safe_open(str(args.derisked_dir / sh), framework="pt", device="cpu") as sd:
            for k in ss.keys():
                n_total += 1
                ts, td = ss.get_tensor(k), sd.get_tensor(k)
                if ts.shape != td.shape or ts.dtype != td.dtype:
                    protected_broken.append(f"shape/dtype:{k}")
                    continue
                same = torch.equal(ts.contiguous().view(torch.uint8), td.contiguous().view(torch.uint8))
                if same:
                    n_exact += 1
                    if k == "model.word_embeddings.weight":
                        special_exact["word_embeddings"] += 1
                    elif k == "lm_head.weight":
                        special_exact["lm_head"] += 1
                    elif k.startswith("p_head."):
                        special_exact["p_head"] += 1
                    elif k.startswith("correction_head."):
                        special_exact["correction_head"] += 1
                    elif k.startswith("model.visual."):
                        special_exact["visual"] += 1
                    elif k.startswith("linear_proj."):
                        special_exact["linear_proj"] += 1
                    elif ".mlp.experts." in k:
                        special_exact["routed_exact"] += 1
                else:
                    n_diff += 1
                    if not torch.isfinite(td.float()).all():
                        n_nonfinite += 1
                    if (
                        k in ("model.word_embeddings.weight", "lm_head.weight")
                        or k.startswith(("p_head.", "correction_head.", "model.visual.", "linear_proj."))
                    ):
                        protected_broken.append(k)

    print(json.dumps({
        "total_keys": n_total,
        "edited_keys": n_diff,
        "unchanged_byte_exact": n_exact,
        "nonfinite": n_nonfinite,
        "special_byte_exact": special_exact,
        "protected_broken": protected_broken,
    }, indent=2))
    if protected_broken or n_nonfinite or n_diff != args.expected_edited:
        return 1
    print("CHECKPOINT VERIFY PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
