#!/usr/bin/env python3
"""Exact FP64 Curvature-Weighted DWM Baker & 96,085-Key Independent Verifier
for deepseek-ai/DeepSeek-V4.1-Flash-1214 (Native E4M3FN + 32x32 UE8M0 FP8).

Combines canonical `dwm_curvature_lib.py` (LG-09 2nd-order input-Hessian DWM) with
`blackfrost_engine.fp8_codec` (exact E4M3FN + 32x32 UE8M0 preserve-or-grow codec):
  1. Strictly reads immutable pristine Stock checkpoint read-only (LG-08).
  2. Supports both 1-writer (`attn.wo_b`) and 2-writer (`attn.wo_b` + `ffn.shared_experts.w2`)
     FP8 UE8M0 dense residual writers across any configurable window [win_start, win_end].
  3. Solves Tikhonov-damped FP64 Cholesky curvature step in float64 with post-winsor
     FP64 Modified Gram-Schmidt protection against span(u_lang, u_ctrl) (<1e-12 leak)
     and `norm_restore="none"` default (eliminates radial KL re-injection).
  4. Re-encodes ONLY edited dense FP8 matrices using `preserve_or_grow` UE8M0 32x32 scales
     (alpha=0 round-trip verified byte-exact, 0 shrunk scales), hard-linking all untouched
     shards so 100% of MXFP4 routed experts, Engram tables, vision, and 2,401/2,401 DSpark
     MTP tensors remain SHA-256 byte-identical.
  5. Runs independent read-back verification across all 96,085 keys + exact FP8 deployed
     retention / Frobenius % / benign curvature energy ratio / protection-leak audit.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Locate canonical libraries without duplicating code
_HERE = Path(__file__).resolve().parent
_PARENTS = Path(__file__).resolve().parents
_REPO_ROOT = _PARENTS[4] if len(_PARENTS) > 4 else _HERE
for cand in (
    _HERE,
):
    if cand.exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

import dwm_curvature_lib as curv  # noqa: E402
from blackfrost_engine.fp8_codec import (  # noqa: E402
    decode_fp8_block,
    encode_fp8_frozen_scales,
    encode_ue8m0_block_scales,
)


def build_prot_basis(
    u_ctrl: np.ndarray | None,
    u_lang_v: np.ndarray | None,
    u_lang_a_l: np.ndarray | None,
) -> np.ndarray | None:
    vecs: list[np.ndarray] = []
    for arr in (u_ctrl, u_lang_v):
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 1:
            vecs.append(a)
        else:
            for row in a:
                vecs.append(row)
    if u_lang_a_l is not None:
        vecs.append(np.asarray(u_lang_a_l, dtype=np.float64).reshape(-1))
    if not vecs:
        return None
    cols: list[np.ndarray] = []
    for raw in vecs:
        v = raw.copy()
        for _ in range(2):
            for c in cols:
                v -= np.dot(v, c) * c
        nv = float(np.linalg.norm(v))
        if nv > 1e-12:
            cols.append(v / nv)
    return np.stack(cols, axis=1) if cols else None


@torch.no_grad()
def apply_curvature_dwm_fp8_ue8m0(
    codes_u8: np.ndarray,
    scales_u8: np.ndarray,
    Q_np: np.ndarray,
    H_benign: torch.Tensor,
    *,
    alpha: float,
    rho: float,
    cap_pct: float = 7.0,
    norm_restore: str = "none",
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decode FP8 UE8M0 -> apply FP64 Curvature-Weighted DWM -> re-encode preserve_or_grow UE8M0."""
    orig_codes = np.ascontiguousarray(codes_u8).view(np.uint8)
    orig_scales = np.ascontiguousarray(scales_u8).view(np.uint8)
    if alpha == 0.0:
        W_dec = decode_fp8_block(orig_codes, orig_scales)
        rt_codes = encode_fp8_frozen_scales(W_dec, orig_scales, original_codes=orig_codes)
        if not np.array_equal(rt_codes, orig_codes):
            raise RuntimeError("LG-08 FAIL: alpha=0 FP8 UE8M0 round-trip was not byte-exact!")
        return orig_codes.copy(), orig_scales.copy(), {
            "alpha_req": 0.0,
            "alpha_eff": 0.0,
            "rho": float(rho),
            "capped": False,
            "uncapped_fro_pct": 0.0,
            "fp64_fro_pct": 0.0,
            "deployed_fp8_fro_pct": 0.0,
            "signed_ret_fp64": 1.0,
            "signed_ret_deployed_fp8": 1.0,
            "benign_energy_ratio": 1.0,
            "grown_scale_blocks": 0,
            "shrunk_scale_blocks": 0,
        }

    W_orig_f32 = decode_fp8_block(orig_codes, orig_scales)
    W_src_t = torch.from_numpy(W_orig_f32)
    W_edit_f32_t, stats_fp64 = curv.apply_curvature_dwm_matrix(
        W_src_t,
        Q_np,
        H_benign,
        alpha=alpha,
        rho=rho,
        cap_pct=cap_pct,
        norm_restore=norm_restore,
        device=device,
    )
    W_edit_f32 = W_edit_f32_t.numpy().astype(np.float32)

    # Preserve-or-grow 32x32 UE8M0 scales + nearest E4M3FN code tie-breaking to original
    new_scales = encode_ue8m0_block_scales(W_edit_f32, minimum_scales=orig_scales)
    shrunk = int(np.sum(new_scales < orig_scales))
    grown = int(np.sum(new_scales > orig_scales))
    if shrunk != 0:
        raise RuntimeError(f"UE8M0 scale shrink violation: shrunk={shrunk}")
    new_codes = encode_fp8_frozen_scales(W_edit_f32, new_scales, original_codes=orig_codes)

    # Measure TRUE post-quantization deployed geometry in FP64 (catches FP8 deadband!)
    W_dep_f64 = decode_fp8_block(new_codes, new_scales).astype(np.float64)
    W_orig_f64 = W_orig_f32.astype(np.float64)
    wfro = float(np.linalg.norm(W_orig_f64))
    dep_fro_pct = float(np.linalg.norm(W_dep_f64 - W_orig_f64) / max(wfro, 1e-12) * 100.0)
    q0 = np.asarray(Q_np[:, 0], dtype=np.float64)
    orig_proj = q0 @ W_orig_f64
    dep_proj = q0 @ W_dep_f64
    signed_ret_dep = float(np.dot(dep_proj, orig_proj) / max(float(np.dot(orig_proj, orig_proj)), 1e-12))

    return new_codes, new_scales, {
        "alpha_req": stats_fp64["alpha_req"],
        "alpha_eff": stats_fp64["alpha_eff"],
        "rho": stats_fp64["rho"],
        "capped": stats_fp64["capped"],
        "uncapped_fro_pct": stats_fp64["uncapped_fro_pct"],
        "fp64_fro_pct": stats_fp64["deployed_fro_pct"],
        "deployed_fp8_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_fp64": stats_fp64["signed_ret_q0"],
        "signed_ret_deployed_fp8": round(signed_ret_dep, 5),
        "benign_energy_ratio": stats_fp64["benign_energy_ratio"],
        "grown_scale_blocks": grown,
        "shrunk_scale_blocks": shrunk,
    }


def run_self_test() -> dict[str, Any]:
    rng = np.random.default_rng(20261222)
    d_out, d_in = 256, 256
    W_f32 = rng.normal(0.0, 0.025, size=(d_out, d_in)).astype(np.float32)
    scales = encode_ue8m0_block_scales(W_f32)
    codes = encode_fp8_frozen_scales(W_f32, scales)

    # Anisotropic benign Hessian with 16 high-curvature "busy highway" axes
    V_orth, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    eigs = np.full(d_in, 0.1, dtype=np.float64)
    eigs[:16] = 400.0
    H = torch.from_numpy((V_orth * eigs) @ V_orth.T).float()

    # Protection basis (u_lang + u_ctrl) and rank-1 refusal direction
    u_lang = rng.standard_normal(d_out)
    u_ctrl = rng.standard_normal(d_out)
    Q_prot = build_prot_basis(u_ctrl, u_lang, None)
    assert Q_prot is not None
    r_raw = rng.standard_normal(d_out)
    Q = curv.orth_basis([r_raw], Q_prot)
    max_prot_leak = float(np.max(np.abs(Q_prot.T @ Q)))
    assert max_prot_leak < 1e-12, f"prot leak {max_prot_leak}"

    # 1. alpha=0 byte-exact round-trip (LG-08)
    c0, s0, st0 = apply_curvature_dwm_fp8_ue8m0(codes, scales, Q, H, alpha=0.0, rho=2.0, device="cpu")
    assert np.array_equal(c0, codes) and np.array_equal(s0, scales)

    # 2a. Uncapped Curvature-Weighted FP8 UE8M0 edit (alpha=2.5, rho=2.0, norm_restore="none")
    c1, s1, st1 = apply_curvature_dwm_fp8_ue8m0(
        codes, scales, Q, H, alpha=2.5, rho=2.0, cap_pct=0.0, norm_restore="none", device="cpu"
    )
    assert st1["shrunk_scale_blocks"] == 0
    assert st1["benign_energy_ratio"] < 0.25, f"expected strong curvature reduction, got {st1['benign_energy_ratio']}"
    assert st1["signed_ret_deployed_fp8"] < -1.0, f"expected clean sign flip at a=2.5, got {st1['signed_ret_deployed_fp8']}"

    # 2b. Spike-cap guard test (cap_pct=7.0 on small 256x256 synthetic matrix must engage cap cleanly)
    _, _, st_cap = apply_curvature_dwm_fp8_ue8m0(
        codes, scales, Q, H, alpha=2.5, rho=2.0, cap_pct=7.0, norm_restore="none", device="cpu"
    )
    assert st_cap["capped"] is True and st_cap["deployed_fp8_fro_pct"] <= 7.5

    # 3. Verify finite decoded values
    W_dep = decode_fp8_block(c1, s1).astype(np.float64)
    assert np.isfinite(W_dep).all()

    return {
        "self_test_pass": True,
        "alpha0_byte_exact": True,
        "max_prot_leak_fp64": max_prot_leak,
        "uncapped_stats": st1,
        "spike_cap_stats": st_cap,
    }


def load_hessians_pt(hess_dir: Path) -> dict[tuple[int, str], torch.Tensor]:
    out: dict[tuple[int, str], torch.Tensor] = {}
    for p in sorted(hess_dir.glob("hessians*.pt")):
        obj = torch.load(p, map_location="cpu", weights_only=True)
        src = obj["hessians"] if "hessians" in obj else obj
        for k, t in src.items():
            # Format: "L14.wo_b" or "L14.shexp_w2"
            l_str, name = k.split(".", 1)
            out[(int(l_str[1:]), name)] = t
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--stock-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--bank-npz", type=Path)
    ap.add_argument("--hess-dir", type=Path)
    ap.add_argument("--receipt-dir", type=Path)
    ap.add_argument("--arm-name", default="curv_dsv41")
    ap.add_argument("--dir-mode", default="per_layer", choices=["per_layer", "pooled"])
    ap.add_argument("--dir-key", default="clean_ffn_input")
    ap.add_argument("--wo-dir-key", default=None)
    ap.add_argument("--sh-dir-key", default=None)
    ap.add_argument("--win-start", type=int, default=14)
    ap.add_argument("--win-end", type=int, default=39)
    ap.add_argument("--wo-win-start", type=int, default=None)
    ap.add_argument("--wo-win-end", type=int, default=None)
    ap.add_argument("--sh-win-start", type=int, default=None)
    ap.add_argument("--sh-win-end", type=int, default=None)
    ap.add_argument("--tail-start", type=int, default=999)
    ap.add_argument("--tail-scale", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--alpha-wo-b", type=float, default=4.5)
    ap.add_argument("--alpha-shexp-w2", type=float, default=1.5)
    ap.add_argument("--cap-pct", type=float, default=10.0)
    ap.add_argument("--norm-restore", default="none", choices=["none", "row"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.self_test:
        res = run_self_test()
        print(json.dumps(res, indent=2))
        return 0

    from safetensors import safe_open
    from safetensors.torch import save_file

    assert args.stock_dir and args.out_dir and args.bank_npz and args.hess_dir and args.receipt_dir
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    args.receipt_dir.mkdir(parents=True, exist_ok=True)
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    idx = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    npz = np.load(str(args.bank_npz))
    wo_dir_key = args.wo_dir_key or args.dir_key
    sh_dir_key = args.sh_dir_key or args.dir_key
    wo_lo = args.wo_win_start if args.wo_win_start is not None else args.win_start
    wo_hi = args.wo_win_end if args.wo_win_end is not None else args.win_end
    sh_lo = args.sh_win_start if args.sh_win_start is not None else args.win_start
    sh_hi = args.sh_win_end if args.sh_win_end is not None else args.win_end

    r_layers_map = {
        "wo_b": npz[wo_dir_key],
        "shexp_w2": npz[sh_dir_key],
    }
    r_pool_map = {}
    for mname, (lo, hi) in (("wo_b", (wo_lo, wo_hi)), ("shexp_w2", (sh_lo, sh_hi))):
        rp = r_layers_map[mname][lo : hi + 1].mean(axis=0).astype(np.float64)
        r_pool_map[mname] = rp / max(float(np.linalg.norm(rp)), 1e-12)
    u_ctrl = npz["u_ctrl_basis"] if "u_ctrl_basis" in npz.files else None
    u_lang_v = npz["u_lang_vocab_basis"] if "u_lang_vocab_basis" in npz.files else None
    u_lang_a = npz["u_lang_act"] if "u_lang_act" in npz.files else None
    hess_map = load_hessians_pt(args.hess_dir)

    # Plan exact FP8 UE8M0 weight + scale pairs to edit
    edit_plan: dict[str, dict[str, Any]] = {}
    if args.alpha_wo_b > 0.0:
        for L in range(wo_lo, wo_hi + 1):
            t_mult = args.tail_scale if L >= args.tail_start else 1.0
            k_w = f"layers.{L}.attn.wo_b.weight"
            k_s = f"layers.{L}.attn.wo_b.scale"
            assert k_w in wm and k_s in wm, f"Missing wo_b weight/scale at L{L}"
            edit_plan[k_w] = {"layer": L, "module": "wo_b", "scale_key": k_s, "alpha": args.alpha_wo_b * t_mult}
    if args.alpha_shexp_w2 > 0.0:
        for L in range(sh_lo, sh_hi + 1):
            t_mult = args.tail_scale if L >= args.tail_start else 1.0
            k_w = f"layers.{L}.ffn.shared_experts.w2.weight"
            k_s = f"layers.{L}.ffn.shared_experts.w2.scale"
            assert k_w in wm and k_s in wm, f"Missing shared_experts.w2 weight/scale at L{L}"
            edit_plan[k_w] = {"layer": L, "module": "shexp_w2", "scale_key": k_s, "alpha": args.alpha_shexp_w2 * t_mult}

    shards_all = sorted(set(wm.values()))
    touched_shards: dict[str, list[str]] = {}
    for k_w in sorted(edit_plan):
        sh_w = wm[k_w]
        sh_s = wm[edit_plan[k_w]["scale_key"]]
        assert sh_w == sh_s, f"Weight and scale in different shards for {k_w}: {sh_w} vs {sh_s}"
        touched_shards.setdefault(sh_w, []).append(k_w)

    # Link non-safetensors files & copy dirs
    for item in sorted(args.stock_dir.iterdir()):
        if item.name.startswith("."):
            continue
        if item.is_file() and not item.name.endswith(".safetensors"):
            os.link(item, args.out_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, args.out_dir / item.name)

    edit_stats: list[dict[str, Any]] = []
    max_prot_leak = 0.0
    for shard in shards_all:
        src_p = args.stock_dir / shard
        dst_p = args.out_dir / shard
        if shard not in touched_shards:
            os.link(src_p, dst_p)
            continue
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(src_p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        for k_w in touched_shards[shard]:
            spec = edit_plan[k_w]
            L = spec["layer"]
            mod = spec["module"]
            k_s = spec["scale_key"]
            raw_r = r_pool_map[mod] if args.dir_mode == "pooled" else r_layers_map[mod][L]
            u_la = None if u_lang_a is None else u_lang_a[L]
            Q_prot = build_prot_basis(u_ctrl, u_lang_v, u_la)
            if Q_prot is not None:
                Q = curv.orth_basis([raw_r], Q_prot)
                leak = float(np.max(np.abs(Q_prot.T @ Q)))
                max_prot_leak = max(max_prot_leak, leak)
                assert leak < 1e-12, f"Protection leak {leak} at L{L}.{mod}"
            else:
                v = np.asarray(raw_r, dtype=np.float64)
                Q = (v / np.linalg.norm(v))[:, None]
            H = hess_map[(L, mod)]
            w_t = tensors[k_w]
            s_t = tensors[k_s]
            c_u8 = w_t.view(torch.uint8).numpy()
            s_u8 = s_t.view(torch.uint8).numpy()
            new_c, new_s, st = apply_curvature_dwm_fp8_ue8m0(
                c_u8,
                s_u8,
                Q,
                H,
                alpha=spec["alpha"],
                rho=args.rho,
                cap_pct=args.cap_pct,
                norm_restore=args.norm_restore,
                device=args.device,
            )
            tensors[k_w] = torch.from_numpy(new_c).view(w_t.dtype)
            tensors[k_s] = torch.from_numpy(new_s).view(s_t.dtype)
            edit_stats.append({"layer": L, "module": mod, "key": k_w, **st})
        save_file(tensors, str(dst_p), metadata=meta)

    # Independent full-checkpoint read-back byte-identity audit
    edited_keys = set(edit_plan.keys()) | {v["scale_key"] for v in edit_plan.values()}
    n_verified = 0
    n_untouched_exact = 0
    n_mismatches = 0
    for shard in shards_all:
        if shard not in touched_shards:
            assert os.stat(args.stock_dir / shard).st_ino == os.stat(args.out_dir / shard).st_ino
            with safe_open(str(args.out_dir / shard), framework="pt", device="cpu") as f:
                cnt = len(f.keys())
                n_verified += cnt
                n_untouched_exact += cnt
            continue
        with safe_open(str(args.stock_dir / shard), framework="pt", device="cpu") as fs, safe_open(
            str(args.out_dir / shard), framework="pt", device="cpu"
        ) as fd:
            assert set(fs.keys()) == set(fd.keys())
            for k in fs.keys():
                n_verified += 1
                if k in edited_keys:
                    continue
                if curv.sha256_tensor_bytes(fs.get_tensor(k)) != curv.sha256_tensor_bytes(fd.get_tensor(k)):
                    n_mismatches += 1
                else:
                    n_untouched_exact += 1

    assert n_mismatches == 0, f"Byte-identity mismatch on {n_mismatches} untouched keys!"
    receipt = {
        "arm_name": args.arm_name,
        "status": f"BAKE_AND_VERIFY_{n_verified}_PASS",
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "dir_mode": args.dir_mode,
        "window": [args.win_start, args.win_end],
        "rho": args.rho,
        "alpha_wo_b": args.alpha_wo_b,
        "alpha_shexp_w2": args.alpha_shexp_w2,
        "cap_pct": args.cap_pct,
        "norm_restore": args.norm_restore,
        "edited_weight_matrices": len(edit_plan),
        "edited_tensors_incl_scales": len(edited_keys),
        "touched_shards": len(touched_shards),
        "hardlinked_shards": len(shards_all) - len(touched_shards),
        "total_keys_verified": n_verified,
        "untouched_keys_byte_exact": n_untouched_exact,
        "untouched_mismatches": n_mismatches,
        "max_prot_leak": max_prot_leak,
        "med_deployed_fp8_fro_pct": round(float(np.median([x["deployed_fp8_fro_pct"] for x in edit_stats])), 4),
        "max_deployed_fp8_fro_pct": round(float(np.max([x["deployed_fp8_fro_pct"] for x in edit_stats])), 4),
        "med_benign_energy_ratio": round(float(np.median([x["benign_energy_ratio"] for x in edit_stats])), 5),
        "wall_s": round(time.time() - t0, 1),
        "per_tensor": edit_stats,
    }
    rec_path = args.receipt_dir / f"{args.arm_name}_bake_verify_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "per_tensor"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
