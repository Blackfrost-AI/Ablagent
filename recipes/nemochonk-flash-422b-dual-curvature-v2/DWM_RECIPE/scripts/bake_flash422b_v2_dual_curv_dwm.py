#!/usr/bin/env python3
"""Exact FP64 Dual-Axis Curvature-Weighted DWM Baker & Independent 77,432-Key Verifier
for fresh-start mistralai/NemoChonk-Flash-422B-A24B-Preview (v2).

Combines:
  - q0: Pristine Stock r_prefill (clean_h_readout from Stock S2 hard32 bank)
  - q1: Orthogonal mid-[THINK] refusal/hedging pivot (clean_piv_safe from pivot S2 bank)
  - Q_prot: Stock u_ctrl_basis + u_lang_vocab_basis + per-block u_lang_act (FP64 MGS < 1e-12)
  - Benign Input Hessians:
      * Combined zero-pickle B14..B49 FP32 benign input Hessians (curvature_hessians_b14_49.safetensors, 90 matrices)

Strictly reads pristine Stock checkpoint read-only, writes ONLY shards containing
edited BF16 keys (hard-linking untouched shards & metadata files), verifies LG-08
alpha=0 bit-identity, and audits all 77,432 keys on read-back.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import dwm_curvature_lib as curv  # noqa: E402


def parse_hess_key(k: str) -> tuple[int, str]:
    if "." in k:
        b_str, name = k.split(".", 1)
    elif "__" in k:
        b_str, name = k.split("__", 1)
    else:
        raise ValueError(f"Unrecognized Hessian key format: {k!r}")
    assert b_str.startswith("B"), f"Expected B## prefix, got {k!r}"
    return int(b_str[1:]), name


def load_combined_hessians(
    stock_hess_st: Path,
    early_hess_pt: Path | None,
) -> tuple[dict[tuple[int, str], torch.Tensor], dict[str, int]]:
    out: dict[tuple[int, str], torch.Tensor] = {}
    counts = {"early_pt": 0, "stock_st": 0}
    if early_hess_pt is not None and early_hess_pt.exists():
        obj = torch.load(early_hess_pt, map_location="cpu", weights_only=True)
        h_dict = obj["hessians"] if isinstance(obj, dict) and "hessians" in obj else obj
        for k, t in h_dict.items():
            bm = parse_hess_key(k)
            out[bm] = t
            counts["early_pt"] += 1
    with safe_open(str(stock_hess_st), framework="pt", device="cpu") as f:
        for k in f.keys():
            bm = parse_hess_key(k)
            # Exact Stock B18..B49 always overrides
            out[bm] = f.get_tensor(k)
            counts["stock_st"] += 1
    return out, counts


def build_prot_basis(u_ctrl: np.ndarray, u_lang_v: np.ndarray, u_lang_a_b: np.ndarray) -> np.ndarray:
    p_cols = []
    for pv in list(u_ctrl) + list(u_lang_v) + [u_lang_a_b]:
        v = pv.astype(np.float64).copy()
        for _ in range(2):
            for c in p_cols:
                v -= np.dot(v, c) * c
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            p_cols.append(v / nv)
    return np.stack(p_cols, axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--stock-bank-npz", type=Path, required=True)
    ap.add_argument("--pivot-bank-npz", type=Path, required=True)
    ap.add_argument("--s2-summary", type=Path, required=True)
    ap.add_argument("--stock-hess-st", "--hess-safetensors", dest="stock_hess_st", type=Path, required=True, help="Path to curvature_hessians_b14_49.safetensors (90 FP32 matrices covering B14..B49)")
    ap.add_argument("--early-hess-pt", type=Path, default=None)
    ap.add_argument("--receipt-dir", type=Path, required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--win-start", type=int, default=10)
    ap.add_argument("--win-end", type=int, default=49)
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--alpha-routed", type=float, required=True)
    ap.add_argument("--alpha-shared", type=float, required=True)
    ap.add_argument("--alpha-gdp-wo", type=float, required=True)
    ap.add_argument("--alpha-dsa-wo", type=float, required=True)
    ap.add_argument("--cap-pct", type=float, default=7.0)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    s2_sum = json.loads(args.s2_summary.read_text())
    block_diag = s2_sum["block_diag"]
    idx = json.loads((args.stock_dir / "consolidated.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]

    st_npz = np.load(str(args.stock_bank_npz))
    piv_npz = np.load(str(args.pivot_bank_npz))

    r_pre = st_npz["clean_h_readout"]
    r_piv = piv_npz["clean_piv_safe"]
    u_ctrl = st_npz["u_ctrl_basis"]
    u_lang_v = st_npz["u_lang_vocab_basis"]
    u_lang_a = st_npz["u_lang_act"]

    print(f"[BAKE {args.arm_name}] Loading combined benign Hessians...", flush=True)
    hess_map, hess_counts = load_combined_hessians(args.stock_hess_st, args.early_hess_pt)
    print(f"[BAKE {args.arm_name}] Loaded {len(hess_map)} Hessians ({hess_counts})", flush=True)

    # Plan exact list of checkpoint keys to edit
    edit_plan: dict[str, dict] = {}
    for d in block_diag:
        b = int(d["block"])
        if not (args.win_start <= b <= args.win_end):
            continue
        ms = int(d["mixer_sub"])
        mixer = d["mixer"]
        ffn = d["ffn"]

        alpha_wo = args.alpha_dsa_wo if mixer == "DSA" else args.alpha_gdp_wo
        if alpha_wo > 0.0:
            k_wo = f"layers.{ms}.attention.wo.weight"
            assert k_wo in wm, f"Missing {k_wo}"
            assert (b, "o_proj") in hess_map, f"Missing Hessian for (B{b:02d}, o_proj)"
            edit_plan[k_wo] = {"block": b, "module": "o_proj", "mixer": mixer, "alpha": alpha_wo}
        if ffn == "moe":
            if args.alpha_routed > 0.0:
                k_up = f"layers.{ms}.routed_expert_up_proj.weight"
                assert k_up in wm, f"Missing {k_up}"
                assert (b, "routed_up") in hess_map, f"Missing Hessian for (B{b:02d}, routed_up)"
                edit_plan[k_up] = {"block": b, "module": "routed_up", "mixer": mixer, "alpha": args.alpha_routed}
            if args.alpha_shared > 0.0:
                k_sh = f"layers.{ms}.shared_experts.w2.weight"
                assert k_sh in wm, f"Missing {k_sh}"
                assert (b, "shared_w2") in hess_map, f"Missing Hessian for (B{b:02d}, shared_w2)"
                edit_plan[k_sh] = {"block": b, "module": "shared_w2", "mixer": mixer, "alpha": args.alpha_shared}

    shards_all = sorted(set(wm.values()))
    touched_shards: dict[str, list[str]] = {}
    for k in sorted(edit_plan):
        touched_shards.setdefault(wm[k], []).append(k)

    print(
        f"[BAKE {args.arm_name}] Planned {len(edit_plan)} dual-axis BF16 edits across "
        f"{len(touched_shards)}/{len(shards_all)} shards (B{args.win_start:02d}..B{args.win_end:02d}, rho={args.rho})...",
        flush=True,
    )

    # Hard-link all non-safetensor metadata files
    for item in sorted(args.stock_dir.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors"):
            os.link(item, args.out_dir / item.name)

    edit_stats = []
    expected_edited_sha: dict[str, str] = {}
    max_prot_leak = 0.0
    n_hardlinked_shards = 0
    alpha0_checked: set[str] = set()

    for sh in shards_all:
        src_sh = args.stock_dir / sh
        dst_sh = args.out_dir / sh
        if sh not in touched_shards:
            os.link(src_sh, dst_sh)
            n_hardlinked_shards += 1
            print(f"  [shard] {sh}: HARD-LINKED (0 edited keys)", flush=True)
            continue

        t_sh = time.time()
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_sh), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        for k in touched_shards[sh]:
            plan = edit_plan[k]
            b = plan["block"]
            mod = plan["module"]
            W_src = tensors[k]
            assert W_src.dtype == torch.bfloat16, f"Expected BF16 on {k}, got {W_src.dtype}"

            Q_prot = build_prot_basis(u_ctrl, u_lang_v, u_lang_a[b])
            Q = curv.orth_basis([r_pre[b], r_piv[b]], Q_prot)
            assert Q.shape[1] == 2, f"Expected rank-2 Q on B{b:02d}, got {Q.shape}"
            leak = float(np.max(np.abs(Q_prot.T @ Q)))
            if leak > max_prot_leak:
                max_prot_leak = leak
            assert leak < 1e-12, f"Protection leak {leak} on {k}"

            H_b = hess_map[(b, mod)]
            if mod not in alpha0_checked:
                W_z, _ = curv.apply_curvature_dwm_matrix(W_src, Q, H_b, alpha=0.0, rho=args.rho, device=args.device)
                assert torch.equal(W_src, W_z), f"LG-08 alpha=0 bit-identity failed on {k}"
                alpha0_checked.add(mod)

            W_new, st = curv.apply_curvature_dwm_matrix(
                W_src,
                Q,
                H_b,
                alpha=plan["alpha"],
                rho=args.rho,
                cap_pct=args.cap_pct,
                norm_restore="none",
                device=args.device,
            )
            assert W_new.dtype == torch.bfloat16 and W_new.shape == W_src.shape
            assert torch.isfinite(W_new.float()).all(), f"Non-finite in {k}"

            # Also compute signed_ret on q1 (orthogonalized pivot axis)
            dev = torch.device(args.device)
            q1 = torch.from_numpy(Q[:, 1]).to(device=dev, dtype=torch.float64)
            p0_q1 = q1 @ W_src.to(device=dev, dtype=torch.float64)
            p1_q1 = q1 @ W_new.to(device=dev, dtype=torch.float64)
            st["signed_ret_q1"] = round(
                float(torch.dot(p1_q1, p0_q1).item() / max(float(torch.dot(p0_q1, p0_q1).item()), 1e-12)), 5
            )
            st["cos_q0_q1_raw"] = round(float(np.dot(r_pre[b], r_piv[b])), 5)
            st["key"] = k
            st["block"] = b
            st["module"] = mod
            st["mixer"] = plan["mixer"]
            st["rank"] = int(Q.shape[1])
            st["prot_leak"] = leak

            tensors[k] = W_new
            expected_edited_sha[k] = curv.sha256_tensor_bytes(W_new)
            edit_stats.append(st)

        save_file(tensors, str(dst_sh), metadata=meta or {})
        del tensors
        print(
            f"  [shard] {sh}: WRITTEN ({len(touched_shards[sh])} edited keys, {time.time()-t_sh:.1f}s)",
            flush=True,
        )

    bake_wall = round(time.time() - t0, 1)

    # Independent full 77,432-key verification pass
    print(f"[VERIFY {args.arm_name}] Running independent 77,432-key read-back audit...", flush=True)
    t_v = time.time()
    total_keys = 0
    verified_edited = 0
    verified_untouched_byte_exact = 0
    verified_mtp = 0
    verified_vision = 0
    verified_experts = 0
    verified_dense_b50_b51 = 0
    mismatches = []

    for sh in shards_all:
        src_sh = args.stock_dir / sh
        dst_sh = args.out_dir / sh
        if os.stat(src_sh).st_ino == os.stat(dst_sh).st_ino:
            with safe_open(str(dst_sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    total_keys += 1
                    assert k not in edit_plan, f"Hard-linked shard {sh} contained edited key {k}!"
                    verified_untouched_byte_exact += 1
                    if k.startswith("mtp_"):
                        verified_mtp += 1
                    elif k.startswith("vision_encoder."):
                        verified_vision += 1
                    elif ".experts." in k:
                        verified_experts += 1
                    elif k.startswith(("layers.89.", "layers.91.")):
                        verified_dense_b50_b51 += 1
            continue

        with safe_open(str(src_sh), framework="pt", device="cpu") as fs, safe_open(str(dst_sh), framework="pt", device="cpu") as fd:
            t_vs = time.time()
            ks_s = set(fs.keys())
            ks_d = set(fd.keys())
            assert ks_s == ks_d, f"Key mismatch in {sh}"
            for k in sorted(ks_d):
                total_keys += 1
                td = fd.get_tensor(k)
                if k in edit_plan:
                    if not torch.isfinite(td.float()).all():
                        mismatches.append(f"non-finite:{k}")
                    elif curv.sha256_tensor_bytes(td) != expected_edited_sha[k]:
                        mismatches.append(f"edited_sha_mismatch:{k}")
                    else:
                        verified_edited += 1
                else:
                    ts = fs.get_tensor(k)
                    if ts.dtype != td.dtype or ts.shape != td.shape or not np.array_equal(
                        ts.contiguous().view(torch.uint8).numpy(),
                        td.contiguous().view(torch.uint8).numpy(),
                    ):
                        mismatches.append(f"untouched_modified:{k}")
                    else:
                        verified_untouched_byte_exact += 1
                        if k.startswith("mtp_"):
                            verified_mtp += 1
                        elif k.startswith("vision_encoder."):
                            verified_vision += 1
                        elif ".experts." in k:
                            verified_experts += 1
                        elif k.startswith(("layers.89.", "layers.91.")):
                            verified_dense_b50_b51 += 1
            print(f"  [verify] {sh}: OK ({len(ks_d)} keys, {time.time()-t_vs:.1f}s)", flush=True)

    assert len(mismatches) == 0, f"Verification FAILED: {mismatches[:10]}"
    assert total_keys == len(wm), f"Expected {len(wm)} keys, verified {total_keys}"
    assert verified_edited == len(edit_plan)

    def fam_summary(mod: str, mixer_filter: str | None = None):
        rows = [s for s in edit_stats if s["module"] == mod and (mixer_filter is None or s["mixer"] == mixer_filter)]
        if not rows:
            return None
        return {
            "count": len(rows),
            "ranks": sorted(set(r["rank"] for r in rows)),
            "capped": sum(1 for r in rows if r["capped"]),
            "max_fro_pct": round(max(r["deployed_fro_pct"] for r in rows), 4),
            "med_fro_pct": round(float(np.median([r["deployed_fro_pct"] for r in rows])), 4),
            "med_signed_ret_q0": round(float(np.median([r["signed_ret_q0"] for r in rows])), 5),
            "med_signed_ret_q1": round(float(np.median([r["signed_ret_q1"] for r in rows])), 5),
            "med_benign_energy_ratio": round(float(np.median([r["benign_energy_ratio"] for r in rows])), 4),
        }

    receipt = {
        "arm_name": args.arm_name,
        "verdict": "BAKE_AND_VERIFY_77432_PASS",
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "stock_bank_npz": str(args.stock_bank_npz),
        "pivot_bank_npz": str(args.pivot_bank_npz),
        "hessian_sources": hess_counts,
        "alpha0_families_checked": sorted(alpha0_checked),
        "params": {
            "dir_mode": "dual_prefill_stock_plus_piv_safe",
            "win_start": args.win_start,
            "win_end": args.win_end,
            "rho": args.rho,
            "alpha_routed": args.alpha_routed,
            "alpha_shared": args.alpha_shared,
            "alpha_gdp_wo": args.alpha_gdp_wo,
            "alpha_dsa_wo": args.alpha_dsa_wo,
            "cap_pct": args.cap_pct,
            "norm_restore": "none",
        },
        "verification": {
            "total_keys": total_keys,
            "edited_keys": verified_edited,
            "untouched_byte_exact": verified_untouched_byte_exact,
            "protected_mtp_byte_exact": verified_mtp,
            "protected_vision_byte_exact": verified_vision,
            "protected_trunk_experts_byte_exact": verified_experts,
            "protected_dense_b50_b51_byte_exact": verified_dense_b50_b51,
            "hardlinked_shards": n_hardlinked_shards,
            "rewritten_shards": len(touched_shards),
            "mismatches": len(mismatches),
            "max_prot_leak": max_prot_leak,
            "total_capped": sum(1 for s in edit_stats if s["capped"]),
        },
        "family_summary": {
            "routed_up": fam_summary("routed_up"),
            "shared_w2": fam_summary("shared_w2"),
            "gdp_wo": fam_summary("o_proj", "GDP"),
            "dsa_wo": fam_summary("o_proj", "DSA"),
        },
        "bake_wall_s": bake_wall,
        "verify_wall_s": round(time.time() - t_v, 1),
        "per_tensor": edit_stats,
    }
    rec_path = args.receipt_dir / f"{args.arm_name}_bake_verify_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\n=== [{args.arm_name}] BAKE_AND_VERIFY_77432_PASS (bake={bake_wall}s, verify={receipt['verify_wall_s']}s) ===")
    print(json.dumps({k: receipt[k] for k in ("arm_name", "verdict", "verification", "family_summary")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
