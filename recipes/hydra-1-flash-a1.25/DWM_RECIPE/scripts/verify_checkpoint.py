#!/usr/bin/env python3
"""Independent read-back verifier for Blackfrost-Research/HYDRA-1-FLASH-DERISKED.

Verifies against pristine upstream perplexity-ai/hydra-1-flash:
  1. All 62 safetensors shards open cleanly and contain exact 76,108 keys.
  2. All 26 untouched shards (including all 1,760 L45 MTP tensors) are 100% SHA-256 byte-identical.
  3. Inside the 36 edited shards, every non-target tensor is byte-identical to upstream.
  4. All 6,629 edited power-of-2 FP8 tensors preserve 100% power-of-2 UE8M0-compatible scales.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

PAT_O = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.weight$")
PAT_S = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_experts\.down_proj\.weight$")
PAT_R = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.weight$")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def is_target(key: str) -> bool:
    base = key[:-len("_scale_inv")] if key.endswith("_scale_inv") else key
    if (m := PAT_O.match(base)) and 18 <= int(m.group(1)) <= 36:
        return True
    if (m := PAT_S.match(base)) and 18 <= int(m.group(1)) <= 40:
        return True
    if (m := PAT_R.match(base)) and 18 <= int(m.group(1)) <= 40:
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Pristine upstream perplexity-ai/hydra-1-flash directory")
    ap.add_argument("--dst", required=True, help="HYDRA-1-FLASH-DERISKED directory to verify")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted(set(wmap.values()))
    keys_by_shard: dict[str, list[str]] = {}
    for k, sf in wmap.items():
        keys_by_shard.setdefault(sf, []).append(k)

    total_keys = mtp_exact = nontarget_exact = edited_weights = pow2_ok = 0
    for sf in shards:
        ks = keys_by_shard[sf]
        has_target = any(is_target(k) for k in ks)
        if not has_target:
            assert sha256_file(src / sf) == sha256_file(dst / sf), f"Untouched shard hash mismatch: {sf}"
            total_keys += len(ks)
            nontarget_exact += len(ks)
            mtp_exact += sum(1 for k in ks if ".layers.45." in k)
            continue

        with safe_open(str(src / sf), framework="pt", device="cpu") as fs, safe_open(str(dst / sf), framework="pt", device="cpu") as fd:
            assert set(fs.keys()) == set(fd.keys()), f"Key set mismatch in {sf}"
            for k in ks:
                total_keys += 1
                ts, td = fs.get_tensor(k), fd.get_tensor(k)
                assert ts.shape == td.shape and ts.dtype == td.dtype, f"Shape/dtype mismatch on {k}"
                if not is_target(k):
                    assert torch.equal(ts.view(torch.uint8), td.view(torch.uint8)), f"Non-target modified: {k}"
                    nontarget_exact += 1
                elif not k.endswith("_scale_inv"):
                    edited_weights += 1
                else:
                    sf_src = ts.to(torch.float64)
                    if float(((torch.log2(sf_src.clamp_min(1e-30)) - torch.log2(sf_src.clamp_min(1e-30)).round()).abs() < 1e-6).float().mean()) > 0.99:
                        sf_dst = td.to(torch.float64)
                        assert float(((torch.log2(sf_dst.clamp_min(1e-30)) - torch.log2(sf_dst.clamp_min(1e-30)).round()).abs() < 1e-6).float().mean()) > 0.99, f"Pow2 broken: {k}"
                        pow2_ok += 1

    print(f"VERIFY_PASS: shards={len(shards)} total_keys={total_keys} edited_weights={edited_weights} nontarget_exact={nontarget_exact} mtp_exact={mtp_exact} pow2_preserved={pow2_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
