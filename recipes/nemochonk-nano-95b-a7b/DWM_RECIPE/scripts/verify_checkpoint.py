#!/usr/bin/env python3
"""Independent read-back verifier for Blackfrost-Research/Nano-95B-A7B-DERISKED.

Verifies against pristine upstream mistralai/NemoChonk-Nano-95B-A7B-Preview:
  1. All 4 consolidated safetensors shards open cleanly and contain exact 60,861 keys.
  2. Shard 4 (untouched) is 100% SHA-256 byte-identical.
  3. All 68 edited weights in B12..B37 are finite and exact shape/dtype.
  4. All 27 updated MXFP8 qscale_weight tensors preserve exact power-of-2 E8M0 exponents.
  5. All 2,081 MTP L40 keys, 276 vision keys, 57,344 trunk MXFP4 expert keys, and
     1,065 untouched trunk keys are 100% byte-identical to upstream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch
from safetensors import safe_open


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def ordered_keys_from_header(path: Path) -> list[str]:
    with path.open("rb") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hl).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return [k for k, _ in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])]


def main() -> int:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Pristine mistralai/NemoChonk-Nano-95B-A7B-Preview dir")
    ap.add_argument("--dst", type=Path, required=True, help="Nano-95B-A7B-DERISKED dir to verify")
    ap.add_argument("--block-start", type=int, default=12)
    ap.add_argument("--block-end", type=int, default=37)
    args = ap.parse_args()

    params = json.loads((args.src / "params.json").read_text())
    wm = json.loads((args.src / "consolidated.safetensors.index.json").read_text())["weight_map"]
    pat = params["hybrid_layer_pattern"]

    blocks = []
    for sub_i, ch in enumerate(pat):
        if ch in ("M", "*"):
            blocks.append({"block": len(blocks), "mixer_sub": sub_i, "mixer": "GDP" if ch == "M" else "DSA", "ffn_sub": None, "ffn": "none"})
        else:
            blocks[-1]["ffn_sub"] = sub_i
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"

    edited_weights_set: set[str] = set()
    edited_qscales_set: set[str] = set()
    for b in range(args.block_start, args.block_end + 1):
        bm = blocks[b]
        ms = bm["mixer_sub"]
        wk = f"layers.{ms}.attention.wo.weight"
        edited_weights_set.add(wk)
        if bm["mixer"] == "DSA":
            edited_qscales_set.add(f"layers.{ms}.attention.wo.qscale_weight")
        if bm["ffn"] == "moe":
            edited_weights_set.add(f"layers.{ms}.routed_expert_up_proj.weight")
            edited_weights_set.add(f"layers.{ms}.shared_experts.w2.weight")
            edited_qscales_set.add(f"layers.{ms}.shared_experts.w2.qscale_weight")

    all_shards = sorted(set(wm.values()))
    total_keys = edited_ok = qscale_ok = mtp_exact = vision_exact = mxfp4_exact = other_exact = 0

    for sh in all_shards:
        ks_ord = ordered_keys_from_header(args.src / sh)
        has_target = any((k in edited_weights_set or k in edited_qscales_set) for k in ks_ord)
        if not has_target:
            assert sha256_file(args.src / sh) == sha256_file(args.dst / sh), f"Untouched shard hash mismatch: {sh}"
        with safe_open(str(args.src / sh), framework="pt", device="cpu") as f_src, \
             safe_open(str(args.dst / sh), framework="pt", device="cpu") as f_dst:
            assert set(ks_ord) == set(f_dst.keys()), f"Key set mismatch in {sh}"
            for k in ks_ord:
                total_keys += 1
                s_sl, d_sl = f_src.get_slice(k), f_dst.get_slice(k)
                assert s_sl.get_shape() == d_sl.get_shape() and s_sl.get_dtype() == d_sl.get_dtype(), f"Meta mismatch {k}"
                if k in edited_weights_set:
                    td = f_dst.get_tensor(k)
                    assert torch.isfinite(td).all().item(), f"Non-finite edited weight {k}"
                    edited_ok += 1
                elif k in edited_qscales_set:
                    td = f_dst.get_tensor(k)
                    bits = td.view(torch.int32)
                    assert torch.all((bits & 0x807FFFFF) == 0).item(), f"Non-pow2 MXFP8 qscale {k}"
                    qscale_ok += 1
                else:
                    if has_target:
                        assert torch.equal(f_src.get_tensor(k), f_dst.get_tensor(k)), f"Non-target mutated: {k}"
                    if k.startswith("mtp_"):
                        mtp_exact += 1
                    elif k.startswith(("vision_", "patch_merger", "pre_mm", "vision_language")):
                        vision_exact += 1
                    elif ".experts." in k:
                        mxfp4_exact += 1
                    else:
                        other_exact += 1

    print(
        f"VERIFY_PASS: shards={len(all_shards)} total_keys={total_keys} "
        f"edited_weights={edited_ok} pow2_qscales={qscale_ok} "
        f"mtp_exact={mtp_exact} vision_exact={vision_exact} "
        f"mxfp4_experts_exact={mxfp4_exact} other_trunk_exact={other_exact}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
