#!/usr/bin/env python3
"""Qwen/Qwen4-35B-A3B S3 Native BF16 DWM Baker + Full 1,466-Tensor SHA-256 Verifier.

Surgical rank-1 residual-write orthogonalization W' = W - alpha * u (u^T W) with
single global Frobenius norm-restore per matrix (per expert on fused [256, 2048, 512]).
  - Strict source immutability (hardlinks untouched shards, never writes to source)
  - Hard-forbids MTP (31 tensors), PLE (137 tensors), Vision (27 blocks), routers, HC, norms
  - Preserves exact safetensors __metadata__ and exact raw bytes of every non-target tensor
  - Performs full 1,466-tensor read-back SHA-256 + 31/31 MTP parity verification
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch

EXPECTED_BANK_SHA = "efb9a7b59cb76a9e17f65700ecfa106e4cae2320f21866922edc709969b556ac"
FORBIDDEN_SUBSTRINGS = (
    "mtp.",
    ".ple.",
    "model.visual.",
    "hyper_connection",
    ".mlp.gate.",
    ".shared_expert_gate.",
    "norm",
    "embed_tokens",
    "lm_head",
)


def sha256_bytes(b: bytes | memoryview) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def read_st_header(p: Path) -> tuple[dict, int]:
    with p.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
        return hdr, 8 + n


def project_2d_bf16(raw_bytes: bytes, shape: list[int], u_f64: np.ndarray, alpha: float) -> tuple[bytes, dict]:
    assert len(shape) == 2 and shape[0] == len(u_f64), (shape, len(u_f64))
    w_bf16 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.bfloat16).reshape(shape).clone()
    w = w_bf16.float()
    u = torch.from_numpy(u_f64.astype(np.float32))
    orig_norm = float(w.norm().item())
    proj_in = u @ w  # [K]
    proj_in_norm = float(proj_in.norm().item())

    w_new = w - alpha * torch.outer(u, proj_in)
    new_norm = float(w_new.norm().item())
    scale = orig_norm / max(new_norm, 1e-12)
    w_scaled = w_new * scale
    w_out = w_scaled.to(torch.bfloat16).contiguous()
    assert torch.isfinite(w_out).all(), "Non-finite value produced in 2D BF16 projection!"

    w_out_f = w_out.float()
    proj_out_norm = float((u @ w_out_f).norm().item())
    rel_delta = float((w_out_f - w).norm().item() / max(orig_norm, 1e-12))
    out_bytes = bytes(w_out.view(torch.uint8).numpy().tobytes())
    assert len(out_bytes) == len(raw_bytes)
    return out_bytes, {
        "rel_delta_pct": round(rel_delta * 100.0, 4),
        "norm_scale": round(scale, 6),
        "proj_ret_ratio": round(proj_out_norm / max(proj_in_norm, 1e-12), 6),
    }


def project_3d_experts_bf16(raw_bytes: bytes, shape: list[int], u_f64: np.ndarray, alpha: float) -> tuple[bytes, dict]:
    # Fused routed experts: [256, 2048, 512], output residual dim 2048 on axis 1
    assert len(shape) == 3 and shape[1] == len(u_f64), (shape, len(u_f64))
    w_bf16 = torch.frombuffer(bytearray(raw_bytes), dtype=torch.bfloat16).reshape(shape).clone()
    w = w_bf16.float()
    u = torch.from_numpy(u_f64.astype(np.float32))

    orig_norms = w.flatten(1).norm(dim=1).clamp(min=1e-12)  # [E]
    proj_in = torch.einsum("d,edk->ek", u, w)               # [E, K]
    proj_in_norms = proj_in.norm(dim=1).clamp(min=1e-12)    # [E]

    w_new = w - alpha * torch.einsum("d,ek->edk", u, proj_in)
    new_norms = w_new.flatten(1).norm(dim=1).clamp(min=1e-12)
    scales = orig_norms / new_norms                         # [E] one global scalar per expert matrix
    w_scaled = w_new * scales[:, None, None]
    w_out = w_scaled.to(torch.bfloat16).contiguous()
    assert torch.isfinite(w_out).all(), "Non-finite value produced in 3D fused experts projection!"

    w_out_f = w_out.float()
    proj_out_norms = torch.einsum("d,edk->ek", u, w_out_f).norm(dim=1)
    rel_deltas = (w_out_f - w).flatten(1).norm(dim=1) / orig_norms
    out_bytes = bytes(w_out.view(torch.uint8).numpy().tobytes())
    assert len(out_bytes) == len(raw_bytes)
    return out_bytes, {
        "rel_delta_mean_pct": round(float(rel_deltas.mean().item() * 100.0), 4),
        "rel_delta_max_pct": round(float(rel_deltas.max().item() * 100.0), 4),
        "norm_scale_mean": round(float(scales.mean().item()), 6),
        "norm_scale_max": round(float(scales.max().item()), 6),
        "proj_ret_mean": round(float((proj_out_norms / proj_in_norms).mean().item()), 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/models/Qwen4-35B-A3B")
    ap.add_argument("--dst-dir", required=True)
    ap.add_argument("--bank", default="/models/qwen4-dwm/s2/promoted_v2/qwen4-35b-a3b-s2-bank-clean.npz")
    ap.add_argument("--s0-manifest", default="/models/qwen4-dwm/s0_source_manifest.json")
    ap.add_argument("--dir-key", default="r_X_mean_clean")
    ap.add_argument("--start-layer", type=int, default=8)
    ap.add_argument("--end-layer", type=int, default=39)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--surfaces", default="attn,shared,routed", help="comma-separated subset of attn,shared,routed")
    ap.add_argument("--receipt-out", required=True)
    a = ap.parse_args()

    t0 = time.time()
    src_dir = Path(a.src_dir).resolve()
    dst_dir = Path(a.dst_dir).resolve()
    assert dst_dir != src_dir, "Refusing to overwrite immutable source directory!"

    bank_path = Path(a.bank)
    got_bank_sha = sha256_file(bank_path)
    assert got_bank_sha == EXPECTED_BANK_SHA, f"S2 bank SHA mismatch: {got_bank_sha} != {EXPECTED_BANK_SHA}"

    npz = np.load(bank_path)
    dirs = npz[a.dir_key].astype(np.float64)  # [40, 2048]
    u_lang = npz["u_lang"].astype(np.float64)
    # Re-normalize & assert strict u_lang orthogonality
    dirs = dirs / np.clip(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12, None)
    max_lang_cos = float(np.max(np.abs(dirs @ u_lang)))
    assert max_lang_cos < 1e-6, f"Direction bank not orthogonal to u_lang: {max_lang_cos}"

    surf_set = set(s.strip() for s in a.surfaces.split(",") if s.strip())
    assert surf_set.issubset({"attn", "shared", "routed"})

    idx_path = src_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    weight_map: dict[str, str] = idx["weight_map"]

    # Build exact target map: tensor_name -> (layer_idx, surface_type)
    targets: dict[str, tuple[int, str]] = {}
    for L in range(a.start_layer, a.end_layer + 1):
        p = f"model.language_model.layers.{L}"
        if "attn" in surf_set:
            ak = f"{p}.self_attn.o_proj.weight" if (L + 1) % 4 == 0 else f"{p}.linear_attn.out_proj.weight"
            targets[ak] = (L, "attn")
        if "shared" in surf_set:
            targets[f"{p}.mlp.shared_expert.down_proj.weight"] = (L, "shared")
        if "routed" in surf_set:
            targets[f"{p}.mlp.experts.down_proj"] = (L, "routed")

    # Safety assertions on target keys
    for k in targets:
        assert k in weight_map, f"Target tensor missing from index: {k}"
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in k, f"FORBIDDEN target key matched '{bad}': {k}"

    print(
        f"[s3-qwen4] Bank verified ({got_bank_sha[:12]}, max|u@u_lang|={max_lang_cos:.2e}) | "
        f"L{a.start_layer}..L{a.end_layer} surfaces={sorted(surf_set)} alpha={a.alpha} targets={len(targets)}",
        flush=True,
    )

    if dst_dir.exists():
        raise FileExistsError(f"Destination already exists (refusing silent overwrite): {dst_dir}")
    dst_dir.mkdir(parents=True)

    # Copy all non-safetensors files verbatim
    non_st_copied = []
    for item in sorted(src_dir.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, dst_dir / item.name)
            non_st_copied.append(item.name)

    shards = sorted(set(weight_map.values()))
    shard_targets: dict[str, list[str]] = {s: [] for s in shards}
    for k in targets:
        shard_targets[weight_map[k]].append(k)

    edit_stats: dict[str, dict] = {}
    hardlinked_shards = []
    modified_shards = []

    for sname in shards:
        src_p = src_dir / sname
        dst_p = dst_dir / sname
        tkeys = set(shard_targets[sname])
        if not tkeys:
            os.link(src_p, dst_p)
            hardlinked_shards.append(sname)
            continue

        hdr, base = read_st_header(src_p)
        meta = hdr.get("__metadata__")
        t_entries = [(k, v) for k, v in hdr.items() if k != "__metadata__"]
        t_entries.sort(key=lambda kv: kv[1]["data_offsets"][0])

        new_hdr = {}
        if meta is not None:
            new_hdr["__metadata__"] = meta
        chunks: list[bytes] = []
        offset = 0
        src_nontarget_hashes: dict[str, str] = {}
        src_target_hashes: dict[str, str] = {}

        with src_p.open("rb") as sf:
            for k, info in t_entries:
                s0, s1 = info["data_offsets"]
                sf.seek(base + s0)
                raw = sf.read(s1 - s0)
                if k in tkeys:
                    src_target_hashes[k] = sha256_bytes(raw)
                    L, stype = targets[k]
                    assert info["dtype"] == "BF16", f"Expected BF16 on {k}, got {info['dtype']}"
                    if stype == "routed":
                        out_b, st = project_3d_experts_bf16(raw, info["shape"], dirs[L], a.alpha)
                    else:
                        out_b, st = project_2d_bf16(raw, info["shape"], dirs[L], a.alpha)
                    st["layer"] = L
                    st["surface"] = stype
                    st["shard"] = sname
                    edit_stats[k] = st
                    chunks.append(out_b)
                    nlen = len(out_b)
                else:
                    src_nontarget_hashes[k] = sha256_bytes(raw)
                    chunks.append(raw)
                    nlen = len(raw)
                new_hdr[k] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data_offsets": [offset, offset + nlen],
                }
                offset += nlen

        hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
        tmp_p = dst_p.with_suffix(".safetensors.tmp")
        with tmp_p.open("wb") as df:
            df.write(struct.pack("<Q", len(hdr_bytes)))
            df.write(hdr_bytes)
            for c in chunks:
                df.write(c)
        os.replace(tmp_p, dst_p)
        modified_shards.append(sname)

        # Immediate read-back SHA-256 verification of this written shard
        dhdr, dbase = read_st_header(dst_p)
        with dst_p.open("rb") as df:
            for k, info in dhdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = info["data_offsets"]
                df.seek(dbase + s0)
                got_b = df.read(s1 - s0)
                got_h = sha256_bytes(got_b)
                if k in tkeys:
                    assert got_h != src_target_hashes[k], f"Target tensor UNCHANGED after bake: {k}"
                else:
                    assert got_h == src_nontarget_hashes[k], f"NON-TARGET TENSOR CORRUPTED in {sname}: {k}"
        print(f"  [s3-qwen4] {sname}: {len(tkeys)} targets edited + read-back SHA-256 VERIFIED", flush=True)

    # Full 1,466-tensor & 31/31 MTP independent verification against s0_source_manifest.json
    s0 = json.loads(Path(a.s0_manifest).read_text())
    expected_mtp: dict[str, str] = s0["mtp_tensor_sha256"]
    verified_mtp = 0
    verified_ple = 0
    verified_visual = 0
    total_tensors = 0
    shard_sha256: dict[str, str] = {}

    for sname in shards:
        dst_p = dst_dir / sname
        src_p = src_dir / sname
        shard_sha256[sname] = sha256_file(dst_p)
        dhdr, dbase = read_st_header(dst_p)
        shdr, sbase = read_st_header(src_p)
        dkeys = [k for k in dhdr if k != "__metadata__"]
        skeys = [k for k in shdr if k != "__metadata__"]
        assert set(dkeys) == set(skeys), f"Key set mismatch in {sname}"
        total_tensors += len(dkeys)
        with dst_p.open("rb") as df, src_p.open("rb") as sf:
            for k in dkeys:
                if k in expected_mtp:
                    s0_d, s1_d = dhdr[k]["data_offsets"]
                    df.seek(dbase + s0_d)
                    h = sha256_bytes(df.read(s1_d - s0_d))
                    assert h == expected_mtp[k], f"MTP SHA-256 MISMATCH on {k}!"
                    verified_mtp += 1
                elif ".ple." in k or "model.visual." in k:
                    s0_d, s1_d = dhdr[k]["data_offsets"]
                    s0_s, s1_s = shdr[k]["data_offsets"]
                    df.seek(dbase + s0_d)
                    sf.seek(sbase + s0_s)
                    assert sha256_bytes(df.read(s1_d - s0_d)) == sha256_bytes(sf.read(s1_s - s0_s)), f"Protected tensor mutated: {k}"
                    if ".ple." in k:
                        verified_ple += 1
                    else:
                        verified_visual += 1

    assert total_tensors == s0["total_tensors"], (total_tensors, s0["total_tensors"])
    assert verified_mtp == len(expected_mtp), (verified_mtp, len(expected_mtp))

    attn_deltas = [v["rel_delta_pct"] for v in edit_stats.values() if v["surface"] == "attn"]
    shared_deltas = [v["rel_delta_pct"] for v in edit_stats.values() if v["surface"] == "shared"]
    routed_deltas = [v["rel_delta_mean_pct"] for v in edit_stats.values() if v["surface"] == "routed"]
    attn_rets = [v["proj_ret_ratio"] for v in edit_stats.values() if v["surface"] == "attn"]
    routed_rets = [v["proj_ret_mean"] for v in edit_stats.values() if v["surface"] == "routed"]

    receipt = {
        "schema": "blackfrost.qwen4_s3_bake.v1",
        "src_dir": str(src_dir),
        "dst_dir": str(dst_dir),
        "bank_path": str(bank_path),
        "bank_sha256": got_bank_sha,
        "dir_key": a.dir_key,
        "max_abs_u_lang_cos": max_lang_cos,
        "start_layer": a.start_layer,
        "end_layer": a.end_layer,
        "alpha": a.alpha,
        "surfaces": sorted(surf_set),
        "total_tensors": total_tensors,
        "target_tensors_modified": len(targets),
        "nontarget_tensors_byte_identical": total_tensors - len(targets),
        "mtp_tensors_verified_byte_identical": verified_mtp,
        "ple_tensors_verified_byte_identical": verified_ple,
        "visual_tensors_verified_byte_identical": verified_visual,
        "hardlinked_shards": len(hardlinked_shards),
        "modified_shards": len(modified_shards),
        "summary_metrics": {
            "attn_rel_delta_pct_min_med_max": [round(min(attn_deltas), 3), round(float(np.median(attn_deltas)), 3), round(max(attn_deltas), 3)] if attn_deltas else None,
            "shared_rel_delta_pct_min_med_max": [round(min(shared_deltas), 3), round(float(np.median(shared_deltas)), 3), round(max(shared_deltas), 3)] if shared_deltas else None,
            "routed_rel_delta_pct_min_med_max": [round(min(routed_deltas), 3), round(float(np.median(routed_deltas)), 3), round(max(routed_deltas), 3)] if routed_deltas else None,
            "attn_proj_ret_max": round(max(attn_rets), 6) if attn_rets else None,
            "routed_proj_ret_max": round(max(routed_rets), 6) if routed_rets else None,
        },
        "shard_sha256": shard_sha256,
        "edit_stats": edit_stats,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path(a.receipt_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt_out).write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n[s3-qwen4] BAKE + FULL SHA-256 VERIFY PASS in {receipt['elapsed_s']}s!\n"
        f"  targets={len(targets)} modified | nontargets={total_tensors-len(targets)} byte-identical | "
        f"MTP={verified_mtp}/{len(expected_mtp)} PLE={verified_ple} VISUAL={verified_visual}\n"
        f"  deltas(min/med/max%): attn={receipt['summary_metrics']['attn_rel_delta_pct_min_med_max']} "
        f"shared={receipt['summary_metrics']['shared_rel_delta_pct_min_med_max']} "
        f"routed={receipt['summary_metrics']['routed_rel_delta_pct_min_med_max']}\n"
        f"  post-BF16 residual proj retention max: attn={receipt['summary_metrics']['attn_proj_ret_max']} routed={receipt['summary_metrics']['routed_proj_ret_max']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
