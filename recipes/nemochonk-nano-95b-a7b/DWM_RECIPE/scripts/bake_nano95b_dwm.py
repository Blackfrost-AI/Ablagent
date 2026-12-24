#!/usr/bin/env python3
"""S3 Option A Pure-Orthogonal DWM Baker & Verifier for mistralai/NemoChonk-Nano-95B-A7B-Preview.

Window: B12..B37 (26/40 blocks; B00..B11, B38..B39 dense, MTP L40, vision, & all 59,392 MXFP4 experts UNTOUCHED).
Scales (zero deadband verified via LG-08):
  - routed_expert_up_proj (20 native BF16): alpha = 1.00 (rank-1 clean_h_readout)
  - shared_experts.w2     (20 MXFP8 pow2) : alpha = 1.00 (rank-1 clean_h_readout + exact pow2 qscale_weight)
  - attention.wo          (20 BF16 GDP + 6 MXFP8 DSA): alpha = 1.00, rank-2 {r_readout, orth(r_attn)} where cos_attn < 0.25,
    rank-1 elsewhere; spike-only cap 7.0% DSA / 7.5% GDP; exact pow2 qscale_weight on all 6 DSA blocks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def mxfp8_pow2_scale(w_f32: torch.Tensor) -> torch.Tensor:
    """Exact positive power-of-2 FP32 MXFP8 block [1, 32] scale matching Mistral's mxfp8_scale_exponents."""
    m, k = w_f32.shape
    blocks = w_f32.view(m, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    raw = (amax / 448.0).clamp(min=2.0 ** -126)
    bits = raw.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    ceil_exp = torch.clamp(exp + (mant != 0).to(torch.int32), min=1, max=254)
    return (ceil_exp << 23).view(torch.float32)


def mxfp8_roundtrip(w_bf16: torch.Tensor, scale_f32: torch.Tensor) -> torch.Tensor:
    m, k = w_bf16.shape
    w_f32 = w_bf16.float().view(m, 1, k // 32, 32)
    s_view = scale_f32.float().view(m, 1, k // 32, 1)
    q = (w_f32 / s_view).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * s_view).reshape(m, k)


def gram_schmidt_fp64(vecs: list[np.ndarray], tol: float = 1e-12) -> np.ndarray:
    basis: list[np.ndarray] = []
    for v in vecs:
        u = v.astype(np.float64, copy=True)
        for b in basis:
            u -= np.dot(u, b) * b
        n = np.linalg.norm(u)
        if n > tol:
            basis.append(u / n)
    return np.stack(basis, axis=0) if basis else np.zeros((0, vecs[0].shape[0]), dtype=np.float64)


def project_out_basis(vec: np.ndarray, basis: np.ndarray) -> np.ndarray:
    u = vec.astype(np.float64, copy=True)
    if basis.shape[0] > 0:
        for _ in range(2):
            u -= (basis @ u) @ basis
    n = np.linalg.norm(u)
    return u / n if n > 1e-12 else u


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bank-npz", type=Path, required=True)
    ap.add_argument("--s2-summary", type=Path, required=True)
    ap.add_argument("--receipt-out", type=Path, required=True)
    ap.add_argument("--block-start", type=int, default=12)
    ap.add_argument("--block-end", type=int, default=37)
    ap.add_argument("--alpha-routed", type=float, default=1.00)
    ap.add_argument("--alpha-shared", type=float, default=1.00)
    ap.add_argument("--alpha-wo", type=float, default=1.00)
    ap.add_argument("--rank2-cos-thresh", type=float, default=0.25)
    ap.add_argument("--arm-name", default="arm1_option_a_pure_orthogonal")
    ap.add_argument("--cap-dsa-pct", type=float, default=7.0)
    ap.add_argument("--cap-gdp-pct", type=float, default=7.5)
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)

    params = json.loads((args.stock_dir / "params.json").read_text())
    idx = json.loads((args.stock_dir / "consolidated.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    s2 = json.loads(args.s2_summary.read_text())
    npz = np.load(args.bank_npz)

    clean_h = npz["clean_h_readout"].astype(np.float64)
    clean_attn = npz["clean_attn_out"].astype(np.float64)
    u_ctrl = npz["u_ctrl_basis"].astype(np.float64)
    u_lang_voc = npz["u_lang_vocab_basis"].astype(np.float64)
    u_lang_act = npz["u_lang_act"].astype(np.float64)

    # Reconstruct exact 40-block map
    pat = params["hybrid_layer_pattern"]
    block_meta = []
    for sub_i, ch in enumerate(pat):
        if ch in ("M", "*"):
            block_meta.append({"block": len(block_meta), "mixer_sub": sub_i, "mixer": "GDP" if ch == "M" else "DSA", "ffn_sub": None, "ffn": "none"})
        else:
            block_meta[-1]["ffn_sub"] = sub_i
            block_meta[-1]["ffn"] = "dense" if ch == "-" else "moe"

    # Plan exact edit targets keyed by safetensors tensor name
    edit_plan: dict[str, dict] = {}
    prot_max_lang = 0.0
    prot_max_ctrl = 0.0

    for b in range(args.block_start, args.block_end + 1):
        bm = block_meta[b]
        ms = bm["mixer_sub"]
        r1 = clean_h[b]
        # Verify protection orthogonality of r1
        prot_b = gram_schmidt_fp64(list(u_ctrl) + list(u_lang_voc) + [u_lang_act[b]])
        lang_b = gram_schmidt_fp64(list(u_lang_voc) + [u_lang_act[b]])
        r1 = project_out_basis(r1, prot_b)
        prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r1))))
        prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r1))))

        # 1. attention.wo
        cos_a = float(s2["block_diag"][b]["cos_attn"])
        use_r2 = cos_a < args.rank2_cos_thresh
        vecs_wo = [r1]
        if use_r2:
            # Orthogonalize r_attn against r1 AND protection basis!
            r2_raw = project_out_basis(clean_attn[b], np.vstack([prot_b, r1[None, :]]))
            if np.linalg.norm(r2_raw) > 1e-6:
                vecs_wo.append(r2_raw)
                prot_max_lang = max(prot_max_lang, float(np.max(np.abs(lang_b @ r2_raw))))
                prot_max_ctrl = max(prot_max_ctrl, float(np.max(np.abs(u_ctrl @ r2_raw))))
        wo_k = f"layers.{ms}.attention.wo.weight"
        edit_plan[wo_k] = {
            "block": b,
            "family": "dsa_wo_mxfp8" if bm["mixer"] == "DSA" else "gdp_wo_bf16",
            "alpha": args.alpha_wo,
            "vecs": vecs_wo,
            "rank": len(vecs_wo),
            "cap_pct": args.cap_dsa_pct if bm["mixer"] == "DSA" else args.cap_gdp_pct,
            "qscale_key": f"layers.{ms}.attention.wo.qscale_weight" if bm["mixer"] == "DSA" else None,
        }

        # 2. Latent MoE: routed_expert_up_proj (BF16) + shared_experts.w2 (MXFP8)
        if bm["ffn"] == "moe":
            up_k = f"layers.{ms}.routed_expert_up_proj.weight"
            edit_plan[up_k] = {
                "block": b,
                "family": "routed_up_bf16",
                "alpha": args.alpha_routed,
                "vecs": [r1],
                "rank": 1,
                "cap_pct": args.cap_gdp_pct,
                "qscale_key": None,
            }
            sh_k = f"layers.{ms}.shared_experts.w2.weight"
            edit_plan[sh_k] = {
                "block": b,
                "family": "shared_w2_mxfp8",
                "alpha": args.alpha_shared,
                "vecs": [r1],
                "rank": 1,
                "cap_pct": args.cap_gdp_pct,
                "qscale_key": f"layers.{ms}.shared_experts.w2.qscale_weight",
            }

    # Map qscale keys to their parent weight keys (verify same shard!)
    qscale_to_weight: dict[str, str] = {}
    for wk, spec in edit_plan.items():
        qk = spec["qscale_key"]
        if qk is not None:
            assert wm[qk] == wm[wk], f"Cross-shard qscale mismatch: {wk} ({wm[wk]}) vs {qk} ({wm[qk]})"
            qscale_to_weight[qk] = wk

    edited_shards = sorted({wm[k] for k in edit_plan})
    all_shards = sorted(set(wm.values()))
    untouched_shards = [s for s in all_shards if s not in edited_shards]
    print(f"[S3] Planned {len(edit_plan)} weight edits + {len(qscale_to_weight)} MXFP8 qscale updates across shards {edited_shards} (hard-link untouched: {untouched_shards})", flush=True)
    print(f"[S3] Protection basis max orth leak: u_lang={prot_max_lang:.3e}, u_ctrl={prot_max_ctrl:.3e}", flush=True)

    # Copy non-shard metadata files
    for p in sorted(args.stock_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".safetensors"):
            continue
        dst = args.out_dir / p.name
        shutil.copy2(p, dst)

    # Hard-link untouched shards byte-identical!
    for sh in untouched_shards:
        src = args.stock_dir / sh
        dst = args.out_dir / sh
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.link(src, dst)
        print(f"[S3] Hard-linked untouched shard: {sh}", flush=True)

    # Edit shards 1..3 in-memory per shard (only 20 GB each on 2.7 TiB RAM!)
    edit_stats = []
    capped_count = 0
    pow2_verified = 0

    for sh in edited_shards:
        ts = time.time()
        src_path = args.stock_dir / sh
        dst_path = args.out_dir / sh
        out_tensors: dict[str, torch.Tensor] = {}
        new_qscales: dict[str, torch.Tensor] = {}
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            meta = f.metadata()
            keys = list(f.keys())
            for k in keys:
                if k in edit_plan:
                    spec = edit_plan[k]
                    w_orig = f.get_tensor(k)
                    assert w_orig.dtype == torch.bfloat16, f"Expected BF16 for {k}, got {w_orig.dtype}"
                    w64 = w_orig.float().double()
                    w_norm = float(w64.norm().item())
                    # Compute total delta across basis vecs (orthonormal!)
                    delta = torch.zeros_like(w64)
                    for v_np in spec["vecs"]:
                        rv = torch.from_numpy(v_np)  # (3072,)
                        proj = torch.mv(w64.T, rv)
                        delta += spec["alpha"] * torch.outer(rv, proj)
                    raw_dist_pct = 100.0 * float(delta.norm().item()) / max(w_norm, 1e-12)
                    eff_scale = 1.0
                    if raw_dist_pct > spec["cap_pct"]:
                        eff_scale = spec["cap_pct"] / raw_dist_pct
                        delta *= eff_scale
                        capped_count += 1
                    w_new_64 = w64 - delta
                    w_new_bf16 = w_new_64.to(torch.bfloat16)
                    assert torch.isfinite(w_new_bf16).all().item(), f"Non-finite in {k}"
                    out_tensors[k] = w_new_bf16

                    # Measure exact signed retention along primary direction r1
                    r1_t = torch.from_numpy(spec["vecs"][0])
                    if spec["qscale_key"] is not None:
                        sc_orig = f.get_tensor(spec["qscale_key"]).float()
                        sc_new = mxfp8_pow2_scale(w_new_bf16.float())
                        bits = sc_new.view(torch.int32)
                        assert torch.all((bits & 0x807FFFFF) == 0).item(), f"Non-pow2 qscale in {k}"
                        exp = (bits >> 23) & 0xFF
                        assert torch.all((exp >= 1) & (exp <= 254)).item(), f"E8M0 out-of-range in {k}"
                        pow2_verified += 1
                        new_qscales[spec["qscale_key"]] = sc_new
                        w_eff0 = mxfp8_roundtrip(w_orig, sc_orig)
                        w_eff1 = mxfp8_roundtrip(w_new_bf16, sc_new)
                        p0 = torch.mv(w_eff0.T.double(), r1_t)
                        p1 = torch.mv(w_eff1.T.double(), r1_t)
                    else:
                        p0 = torch.mv(w64.T, r1_t)
                        p1 = torch.mv(w_new_bf16.float().T.double(), r1_t)
                    signed_ret = float(torch.dot(p1, p0).item() / max(torch.dot(p0, p0).item(), 1e-12))
                    final_dist_pct = 100.0 * float((w_new_bf16.float().double() - w64).norm().item()) / max(w_norm, 1e-12)
                    edit_stats.append({
                        "key": k,
                        "block": spec["block"],
                        "family": spec["family"],
                        "rank": spec["rank"],
                        "alpha": spec["alpha"],
                        "eff_scale": round(eff_scale, 4),
                        "dist_pct": round(final_dist_pct, 4),
                        "signed_ret": round(signed_ret, 5),
                    })
                elif k in qscale_to_weight:
                    # Placeholder; filled once parent weight is processed
                    out_tensors[k] = None  # type: ignore[assignment]
                else:
                    out_tensors[k] = f.get_tensor(k)
            for qk, sc_new in new_qscales.items():
                out_tensors[qk] = sc_new
            assert all(v is not None for v in out_tensors.values())
        save_file(out_tensors, str(dst_path), metadata=meta or {})
        del out_tensors
        print(f"[S3] Wrote edited shard {sh} in {time.time()-ts:.1f}s", flush=True)

    # Full independent post-bake verification! (Read header offsets to verify in sequential disk order for 10x speed!)
    print("[S3] Running full post-bake verification across all 4 shards & 60,861 keys...", flush=True)
    import struct
    def ordered_keys_from_header(path: Path) -> list[str]:
        with path.open("rb") as fh:
            hl = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hl).decode("utf-8"))
        hdr.pop("__metadata__", None)
        return [k for k, _ in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0])]

    total_keys = 0
    mtp_exact = 0
    vision_exact = 0
    mxfp4_exact = 0
    other_untouched_exact = 0
    edited_checked = 0
    qscale_checked = 0

    for sh in all_shards:
        tv = time.time()
        ks_ord = ordered_keys_from_header(args.stock_dir / sh)
        with safe_open(str(args.stock_dir / sh), framework="pt", device="cpu") as f_src, \
             safe_open(str(args.out_dir / sh), framework="pt", device="cpu") as f_dst:
            ks_dst = list(f_dst.keys())
            assert set(ks_ord) == set(ks_dst), f"Key mismatch in {sh}"
            if sh in untouched_shards:
                assert os.stat(args.stock_dir / sh).st_ino == os.stat(args.out_dir / sh).st_ino
            for k in ks_ord:
                total_keys += 1
                s_sl = f_src.get_slice(k)
                d_sl = f_dst.get_slice(k)
                assert s_sl.get_shape() == d_sl.get_shape(), f"Shape mismatch {k}"
                assert s_sl.get_dtype() == d_sl.get_dtype(), f"Dtype mismatch {k}"
                if k in edit_plan:
                    t_d = f_dst.get_tensor(k)
                    assert torch.isfinite(t_d).all().item(), f"Non-finite edited {k}"
                    edited_checked += 1
                elif k in qscale_to_weight:
                    t_d = f_dst.get_tensor(k)
                    bits = t_d.view(torch.int32)
                    assert torch.all((bits & 0x807FFFFF) == 0).item(), f"Verify pow2 fail {k}"
                    qscale_checked += 1
                else:
                    if sh not in untouched_shards:
                        assert torch.equal(f_src.get_tensor(k), f_dst.get_tensor(k)), f"Unexpected mutation on untouched key {k}"
                    if k.startswith("mtp_"):
                        mtp_exact += 1
                    elif k.startswith(("vision_", "patch_merger", "pre_mm", "vision_language")):
                        vision_exact += 1
                    elif ".experts." in k:
                        mxfp4_exact += 1
                    else:
                        other_untouched_exact += 1
        print(f"[S3] Verified {sh} ({len(ks_ord)} keys) in {time.time()-tv:.1f}s", flush=True)

    # Summarize per-family stats
    by_fam = {}
    for st in edit_stats:
        by_fam.setdefault(st["family"], []).append(st)
    fam_summary = {}
    for fam, rows in sorted(by_fam.items()):
        rets = [r["signed_ret"] for r in rows]
        dists = [r["dist_pct"] for r in rows]
        fam_summary[fam] = {
            "count": len(rows),
            "rank2_count": sum(1 for r in rows if r["rank"] == 2),
            "signed_ret_med": round(float(np.median(rets)), 5),
            "signed_ret_min": round(float(np.min(rets)), 5),
            "signed_ret_max": round(float(np.max(rets)), 5),
            "dist_pct_med": round(float(np.median(dists)), 3),
            "dist_pct_max": round(float(np.max(dists)), 3),
        }

    receipt = {
        "arm": args.arm_name,
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "window": [args.block_start, args.block_end],
        "alphas": {"routed_up": args.alpha_routed, "shared_w2": args.alpha_shared, "wo": args.alpha_wo},
        "rank2_cos_thresh": args.rank2_cos_thresh,
        "caps_pct": {"dsa": args.cap_dsa_pct, "gdp": args.cap_gdp_pct},
        "capped_count": capped_count,
        "prot_max_lang_cos": prot_max_lang,
        "prot_max_ctrl_cos": prot_max_ctrl,
        "verification": {
            "total_keys": total_keys,
            "edited_weights_verified": edited_checked,
            "qscales_pow2_verified": qscale_checked,
            "mtp_keys_byte_identical": mtp_exact,
            "vision_keys_byte_identical": vision_exact,
            "mxfp4_expert_keys_byte_identical": mxfp4_exact,
            "other_trunk_keys_byte_identical": other_untouched_exact,
            "untouched_hardlinked_shards": untouched_shards,
            "status": "PASS",
        },
        "family_summary": fam_summary,
        "per_tensor": edit_stats,
        "wall_s": round(time.time() - t0, 1),
    }
    args.receipt_out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[S3] BAKE & VERIFY PASS in {receipt['wall_s']}s!", flush=True)
    print(json.dumps(receipt["verification"], indent=2), flush=True)
    print(json.dumps(receipt["family_summary"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
