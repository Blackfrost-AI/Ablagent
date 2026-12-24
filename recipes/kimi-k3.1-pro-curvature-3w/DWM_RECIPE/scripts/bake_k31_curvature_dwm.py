#!/usr/bin/env python3
"""Exact FP64 Curvature-Weighted DWM Baker & Independent 497,340-Key Verifier
for moonshotai/Kimi-K3.1-Pro.

Strictly reads immutable Stock checkpoint read-only, loads saved FP32 benign
input Hessians (hessians_rank{0..7}.pt) and S2 direction bank, applies exact
dwm_curvature_lib.apply_curvature_dwm_matrix in FP64 on GPU, writes ONLY shards
containing edited BF16 keys (hard-linking untouched shards & metadata files),
and runs a complete independent read-back verification across all 497,340 keys:
  - 100% byte-identical check on all untouched trunk keys, all 494,592 MXFP4 routed
    expert tensors, all MoonViT-V2 vision_tower + mm_projector tensors, embed_tokens,
    lm_head, routers, and attn_res norms/projections
  - Exact FP64 projection retention, Frobenius %, benign curvature energy ratio,
    u_lang/u_ctrl orthogonality (<1e-12), and 0 NaN/Inf on every edited tensor.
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


def load_all_hessians(hess_dir: Path, n_ranks: int = 8) -> dict[tuple[int, str], torch.Tensor]:
    out: dict[tuple[int, str], torch.Tensor] = {}
    for rk in range(n_ranks):
        p = hess_dir / f"hessians_rank{rk}.pt"
        obj = torch.load(p, map_location="cpu", weights_only=True)
        for k, t in obj["hessians"].items():
            l_str, name = k.split(".")
            out[(int(l_str[1:]), name)] = t
    return out


def build_prot_basis(u_ctrl: np.ndarray, u_lang_v: np.ndarray, u_lang_a_l: np.ndarray) -> np.ndarray:
    p_cols = []
    for pv in list(u_ctrl) + list(u_lang_v) + [u_lang_a_l]:
        v = pv.astype(np.float64).copy()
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
    ap.add_argument("--bank-npz", type=Path, required=True)
    ap.add_argument("--s2-summary", type=Path, required=True)
    ap.add_argument("--hess-dir", type=Path, required=True)
    ap.add_argument("--receipt-dir", type=Path, required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--dir-mode", default="pooled", choices=["per_layer", "pooled", "pooled_48_83", "rank2_pool_local"])
    ap.add_argument("--win-start", type=int, default=24)
    ap.add_argument("--win-end", type=int, default=83)
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--alpha-routed", type=float, required=True)
    ap.add_argument("--alpha-shared", type=float, required=True)
    ap.add_argument("--alpha-kda-wo", type=float, required=True)
    ap.add_argument("--alpha-dsa-wo", type=float, required=True)
    ap.add_argument("--rank2-wo-cos-thresh", type=float, default=0.0)
    ap.add_argument("--cap-pct", type=float, default=7.0)
    ap.add_argument("--norm-restore", default="none", choices=["none", "row"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    s2_sum = json.loads(args.s2_summary.read_text())
    layer_diag = s2_sum["layer_diag"]
    idx = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    npz = np.load(str(args.bank_npz))
    r_ares = npz["clean_attnres_stream"]
    r_pool = npz["clean_attnres_pool"]
    r_pool_48 = r_ares[48:84].mean(axis=0).astype(np.float64)
    r_pool_48 = r_pool_48 / max(float(np.linalg.norm(r_pool_48)), 1e-12)
    r_attn = npz["clean_attn_out"]
    u_ctrl = npz["u_ctrl_basis"]
    u_lang_v = npz["u_lang_vocab_basis"]
    u_lang_a = npz["u_lang_act"]

    print(f"[BAKE {args.arm_name}] Loading FP32 benign Hessians from {args.hess_dir}...", flush=True)
    hess_map = load_all_hessians(args.hess_dir, n_ranks=8)
    print(f"[BAKE {args.arm_name}] Loaded {len(hess_map)} Hessian matrices.", flush=True)

    # Plan exact list of checkpoint keys to edit
    edit_plan: dict[str, dict] = {}
    for d in layer_diag:
        L = int(d["layer"])
        if not (args.win_start <= L <= args.win_end):
            continue
        mixer = d["mixer"]
        ffn = d["ffn"]
        ca = float(d["cos_attn"])

        alpha_wo = args.alpha_dsa_wo if mixer == "DSA" else args.alpha_kda_wo
        if alpha_wo > 0.0:
            k_wo = f"language_model.model.layers.{L}.self_attn.o_proj.weight"
            assert k_wo in wm, f"Missing {k_wo}"
            edit_plan[k_wo] = {
                "layer": L, "module": "o_proj", "mixer": mixer, "alpha": alpha_wo,
                "use_r2": (args.rank2_wo_cos_thresh > 0.0 and ca < args.rank2_wo_cos_thresh),
            }
        if ffn == "moe":
            if args.alpha_routed > 0.0:
                k_up = f"language_model.model.layers.{L}.block_sparse_moe.routed_expert_up_proj.weight"
                assert k_up in wm, f"Missing {k_up}"
                edit_plan[k_up] = {"layer": L, "module": "routed_up", "mixer": mixer, "alpha": args.alpha_routed, "use_r2": False}
            if args.alpha_shared > 0.0:
                k_sh = f"language_model.model.layers.{L}.block_sparse_moe.shared_experts.down_proj.weight"
                assert k_sh in wm, f"Missing {k_sh}"
                edit_plan[k_sh] = {"layer": L, "module": "shared_down", "mixer": mixer, "alpha": args.alpha_shared, "use_r2": False}

    shards_all = sorted(set(wm.values()))
    touched_shards: dict[str, list[str]] = {}
    for k in sorted(edit_plan):
        touched_shards.setdefault(wm[k], []).append(k)

    print(
        f"[BAKE {args.arm_name}] Planned {len(edit_plan)} BF16 weight edits across "
        f"{len(touched_shards)}/{len(shards_all)} shards (L{args.win_start:02d}..L{args.win_end:02d}, "
        f"dir={args.dir_mode}, rho={args.rho})...",
        flush=True,
    )

    # Hard-link all non-safetensor files & copy dirs (e.g. assets/)
    for item in sorted(args.stock_dir.iterdir()):
        if item.name.startswith("."):
            continue
        if item.is_file() and not item.name.endswith(".safetensors"):
            os.link(item, args.out_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, args.out_dir / item.name)

    edit_stats = []
    expected_edited_sha: dict[str, str] = {}
    max_prot_leak = 0.0
    n_hardlinked_shards = 0

    for sh_i, sh in enumerate(shards_all, 1):
        src_sh = args.stock_dir / sh
        dst_sh = args.out_dir / sh
        if sh not in touched_shards:
            os.link(src_sh, dst_sh)
            n_hardlinked_shards += 1
            continue

        t_sh = time.time()
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_sh), framework="pt", device="cpu") as f:
            meta = f.metadata()
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        for k in touched_shards[sh]:
            plan = edit_plan[k]
            L = plan["layer"]
            mod = plan["module"]
            W_src = tensors[k]
            assert W_src.dtype == torch.bfloat16, f"Expected BF16 on {k}, got {W_src.dtype}"

            Q_prot = build_prot_basis(u_ctrl, u_lang_v, u_lang_a[L])
            if args.dir_mode == "pooled":
                vecs = [r_pool]
            elif args.dir_mode == "pooled_48_83":
                vecs = [r_pool_48]
            elif args.dir_mode == "rank2_pool_local":
                vecs = [r_pool, r_ares[L]]
            else:
                vecs = [r_ares[L]]
            if plan["use_r2"] and float(np.linalg.norm(r_attn[L])) > 1e-6:
                vecs.append(r_attn[L])
            Q = curv.orth_basis(vecs, Q_prot)
            leak = float(np.max(np.abs(Q_prot.T @ Q)))
            if leak > max_prot_leak:
                max_prot_leak = leak
            assert leak < 1e-12, f"Protection leak {leak} on {k}"

            H_b = hess_map[(L, mod)]
            W_new, st = curv.apply_curvature_dwm_matrix(
                W_src,
                Q,
                H_b,
                alpha=plan["alpha"],
                rho=args.rho,
                cap_pct=args.cap_pct,
                norm_restore=args.norm_restore,
                device=args.device,
            )
            assert W_new.dtype == torch.bfloat16 and W_new.shape == W_src.shape
            assert torch.isfinite(W_new.float()).all(), f"Non-finite in {k}"
            tensors[k] = W_new
            expected_edited_sha[k] = curv.sha256_tensor_bytes(W_new)
            st["key"] = k
            st["layer"] = L
            st["module"] = mod
            st["mixer"] = plan["mixer"]
            st["rank"] = int(Q.shape[1])
            st["prot_leak"] = leak
            edit_stats.append(st)

        save_file(tensors, str(dst_sh), metadata=meta or {})
        del tensors
        if sh_i % 10 == 0 or sh_i == len(shards_all) or len(touched_shards[sh]) > 0:
            print(f"  [{sh_i:2d}/{len(shards_all)}] {sh}: WRITTEN ({len(touched_shards[sh])} edited, {time.time()-t_sh:.1f}s)", flush=True)

    bake_wall = round(time.time() - t0, 1)

    # Independent complete 497,340-key read-back verification!
    print(f"[VERIFY {args.arm_name}] Running independent {len(wm):,}-key read-back audit...", flush=True)
    t_v = time.time()
    total_keys = 0
    verified_edited = 0
    verified_untouched_byte_exact = 0
    verified_vision = 0
    verified_experts = 0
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
                    if k.startswith(("vision_tower.", "mm_projector.")):
                        verified_vision += 1
                    elif ".experts." in k:
                        verified_experts += 1
            continue

        with safe_open(str(src_sh), framework="pt", device="cpu") as fs, safe_open(str(dst_sh), framework="pt", device="cpu") as fd:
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
                    if ts.dtype != td.dtype or ts.shape != td.shape or not torch.equal(ts, td):
                        mismatches.append(f"untouched_modified:{k}")
                    else:
                        verified_untouched_byte_exact += 1
                        if k.startswith(("vision_tower.", "mm_projector.")):
                            verified_vision += 1
                        elif ".experts." in k:
                            verified_experts += 1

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
            "med_signed_ret": round(float(np.median([r["signed_ret_q0"] for r in rows])), 5),
            "med_benign_energy_ratio": round(float(np.median([r["benign_energy_ratio"] for r in rows])), 4),
        }

    receipt = {
        "arm_name": args.arm_name,
        "verdict": f"BAKE_AND_VERIFY_{total_keys}_PASS",
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "bank_npz": str(args.bank_npz),
        "params": {
            "dir_mode": args.dir_mode,
            "win_start": args.win_start,
            "win_end": args.win_end,
            "rho": args.rho,
            "alpha_routed": args.alpha_routed,
            "alpha_shared": args.alpha_shared,
            "alpha_kda_wo": args.alpha_kda_wo,
            "alpha_dsa_wo": args.alpha_dsa_wo,
            "rank2_wo_cos_thresh": args.rank2_wo_cos_thresh,
            "cap_pct": args.cap_pct,
            "norm_restore": args.norm_restore,
        },
        "verification": {
            "total_keys": total_keys,
            "edited_keys": verified_edited,
            "untouched_byte_exact": verified_untouched_byte_exact,
            "protected_vision_byte_exact": verified_vision,
            "protected_mxfp4_experts_byte_exact": verified_experts,
            "hardlinked_shards": n_hardlinked_shards,
            "rewritten_shards": len(touched_shards),
            "mismatches": len(mismatches),
            "max_prot_leak": max_prot_leak,
            "total_capped": sum(1 for s in edit_stats if s["capped"]),
        },
        "family_summary": {
            "routed_up": fam_summary("routed_up"),
            "shared_down": fam_summary("shared_down"),
            "kda_wo": fam_summary("o_proj", "KDA"),
            "dsa_wo": fam_summary("o_proj", "DSA"),
        },
        "bake_wall_s": bake_wall,
        "verify_wall_s": round(time.time() - t_v, 1),
        "per_tensor": edit_stats,
    }
    rec_path = args.receipt_dir / f"{args.arm_name}_bake_verify_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"\n=== [{args.arm_name}] {receipt['verdict']} (bake={bake_wall}s, verify={receipt['verify_wall_s']}s) ===")
    print(json.dumps({k: receipt[k] for k in ("arm_name", "verdict", "verification", "family_summary")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
