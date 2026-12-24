#!/usr/bin/env python3
"""S3 Curvature-Weighted DWM Baker (v2 Multi-Rank) + Independent 1,968/1,968-Key Verifier for tencent/Hy4.1-flash.

Always bakes fresh from immutable Stock (/models/Hy4.1-flash-Stock).
Supports multi-rank per-surface direction lists (e.g. Arm 3 & Arm 4: o_proj Rank-2 [r_think, r_arm1_B],
routed_up + shared_down Rank-3 [r_think, r_arm1_B, r_ans_stock]) on L25..L40 (47/1,968 keys = 16/132 shards).
Hard-links all 116/132 untouched shards (incl. DFly2.1 shard 132, all 512x41 experts, 63.5B Engram, 441 ViT)
and runs an independent full 1,968/1,968-key read-back SHA-256 verification!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

for _cand in (str(Path(__file__).resolve().parent),):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import dwm_curvature_lib as curv  # noqa: E402
import run_hy41_s2_and_pareto as s2  # noqa: E402
import run_hy41_s2_phase2_think_and_pareto as p2  # noqa: E402


def tensor_sha256(t: torch.Tensor) -> str:
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_expanded_q_prot(stock_dir: Path, weight_map: dict[str, str], n_cjk_svd: int) -> np.ndarray:
    """Build exact FP64 vocab protection basis: all 28 active control tokens + Top-K CJK/Cyrillic SVD."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(stock_dir), trust_remote_code=True)
    lm_w = s2.load_safetensors_bf16(stock_dir, weight_map, "lm_head.weight").float()
    cjk_ids = []
    for tid in range(min(s2.VOCAB_SIZE, int(lm_w.shape[0]))):
        if tid in s2.HY41_CTRL_TOKEN_IDS:
            continue
        if s2._is_cjk_or_cyr_str(tok.decode([tid])):
            cjk_ids.append(tid)
    # Top-K SVD of CJK/Cyrillic embeddings on GPU in FP64/FP32
    sub = lm_w[cjk_ids].to(device="cuda", dtype=torch.float32)
    gram = (sub.T @ sub).double().cpu().numpy()
    evals, evecs = np.linalg.eigh(gram)
    top_u = evecs[:, -n_cjk_svd:][:, ::-1]
    del sub, gram
    torch.cuda.empty_cache()

    cols = []
    for tid in s2.HY41_CTRL_TOKEN_IDS:
        v = lm_w[tid].double().numpy().copy()
        for _ in range(2):
            for c in cols:
                v -= np.dot(v, c) * c
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            cols.append(v / nv)
    for j in range(top_u.shape[1]):
        v = top_u[:, j].astype(np.float64).copy()
        for _ in range(2):
            for c in cols:
                v -= np.dot(v, c) * c
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            cols.append(v / nv)
    Q = np.stack(cols, axis=1)
    ortho_err = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[1]))))
    print(f"Built expanded Q_prot: rank={Q.shape[1]} (28 ctrl + {n_cjk_svd} CJK/Cyr SVD from {len(cjk_ids)} tokens, ortho_err={ortho_err:.2e})", flush=True)
    return Q


def bake_and_verify_arm(
    stock_dir: Path,
    dst_dir: Path,
    s2_dir: Path,
    receipt_path: Path,
    arm_cfg: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    arm_name = arm_cfg["name"]
    layers_m: list[int] = arm_cfg["layers"]
    layers_o: list[int] = arm_cfg.get("o_layers", layers_m)
    skip_o = set(arm_cfg.get("skip_o_layers", [36]))
    alpha_o = float(arm_cfg["alpha_o"])
    alpha_sh = float(arm_cfg["alpha_sh"])
    alpha_rup = float(arm_cfg["alpha_rup"])
    rho = float(arm_cfg["rho"])
    o_dir_keys: list[str] = list(arm_cfg["o_dir_keys"])
    m_dir_keys: list[str] = list(arm_cfg["m_dir_keys"])
    cap_dsa = float(arm_cfg.get("cap_dsa", 7.0))
    cap_swa = float(arm_cfg.get("cap_swa", 7.5))
    cap_moe = float(arm_cfg.get("cap_moe", cap_swa))
    bank_file = str(arm_cfg.get("bank_file", "s2_hy41_directions_v4_arm4_160.pt"))

    print(f"\n========== BAKING {arm_name} -> {dst_dir} ==========", flush=True)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    idx_json = json.loads((stock_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx_json["weight_map"]
    all_shards = sorted(set(weight_map.values()))
    assert len(weight_map) == 1968 and len(all_shards) == 132

    pt = torch.load(str(s2_dir / bank_file), map_location="cpu", weights_only=False)
    n_cjk_svd = int(arm_cfg.get("n_cjk_svd", 8))
    if n_cjk_svd > 8:
        Q_prot = build_expanded_q_prot(stock_dir, weight_map, n_cjk_svd)
    else:
        Q_prot = pt["Q_prot"]
    D_attn = pt["D_attn"]
    D_moe = pt["D_moe"]
    hess_dir = s2_dir / "hessians"

    tasks: list[tuple[int, str, str]] = []
    for L in layers_o:
        if L not in skip_o:
            tasks.append((L, "o_proj", s2._ckpt_key_for(L, "o_proj")))
    for L in layers_m:
        assert L > 0
        tasks.append((L, "shared_down", s2._ckpt_key_for(L, "shared_down")))
        tasks.append((L, "routed_up", s2._ckpt_key_for(L, "routed_up")))

    target_key_set = {k for _, _, k in tasks}
    touched_shards = sorted({weight_map[k] for k in target_key_set})
    untouched_shards = [sh for sh in all_shards if sh not in touched_shards]
    assert "model-00132-of-00132.safetensors" in untouched_shards, "DFly2.1 shard 132 must never be touched!"
    print(f"Target keys: {len(tasks)} / {len(weight_map)} across {len(touched_shards)} / {len(all_shards)} shards (DFly2.1 shard 132 untouched).", flush=True)

    edited_tensors: dict[str, torch.Tensor] = {}
    expected_sha: dict[str, str] = {}
    per_tensor_stats: list[dict[str, Any]] = []
    max_prot_leak = 0.0

    for L, surf, ckpt_key in tasks:
        W_orig = s2.load_safetensors_bf16(stock_dir, weight_map, ckpt_key)
        D_vec = D_attn[L] if surf == "o_proj" else D_moe[L]
        Qp = p2.build_sandwich_prot(Q_prot, D_vec)
        dkeys = o_dir_keys if surf == "o_proj" else m_dir_keys
        vecs = [curv.safe_dinv_dir(pt[dk][L], D_vec, Qp, floor_q=0.05, winsor_sigma=5.0) for dk in dkeys]
        Q_np = curv.orth_basis(vecs, Qp)

        leak = float(np.max(np.abs(Qp.T @ Q_np)))
        max_prot_leak = max(max_prot_leak, leak)
        assert leak < 1e-13, f"Q_prot leak {leak} on L{L} {surf}"

        if surf == "o_proj":
            a_use, cap, h_path = alpha_o, (cap_dsa if L in s2.DSA_LAYERS else cap_swa), hess_dir / f"H_o_L{L:02d}.pt"
        elif surf == "shared_down":
            a_use, cap, h_path = alpha_sh, cap_moe, hess_dir / f"H_sh_L{L:02d}.pt"
        else:
            a_use, cap, h_path = alpha_rup, cap_moe, hess_dir / f"H_rup_L{L:02d}.pt"

        H_t = torch.load(str(h_path), map_location="cuda", weights_only=True)
        W_new, st = curv.apply_curvature_dwm_matrix(
            W_orig, Q_np, H_t, alpha=a_use, rho=rho, cap_pct=cap, norm_restore="none", device="cuda",
        )
        del H_t
        W_new_cpu = W_new.detach().cpu().contiguous()
        assert W_new_cpu.dtype == torch.bfloat16 and W_new_cpu.shape == W_orig.shape
        assert bool(torch.isfinite(W_new_cpu).all().item()), f"Non-finite in L{L} {surf}!"

        edited_tensors[ckpt_key] = W_new_cpu
        expected_sha[ckpt_key] = tensor_sha256(W_new_cpu)
        st["layer"] = L
        st["surface"] = surf
        st["key"] = ckpt_key
        st["rank"] = int(Q_np.shape[1])
        st["orig_sha256"] = tensor_sha256(W_orig)
        st["new_sha256"] = expected_sha[ckpt_key]
        st["prot_leak"] = leak
        per_tensor_stats.append(st)

    torch.cuda.empty_cache()
    print(
        f"Computed {len(edited_tensors)} matrices in {time.time()-t0:.1f}s: "
        f"meanFro={np.mean([x['deployed_fro_pct'] for x in per_tensor_stats]):.3f}% "
        f"maxFro={np.max([x['deployed_fro_pct'] for x in per_tensor_stats]):.3f}% "
        f"E_rat={np.mean([x['benign_energy_ratio'] for x in per_tensor_stats]):.4f} "
        f"capped={sum(1 for x in per_tensor_stats if x['capped'])} "
        f"max_prot_leak={max_prot_leak:.2e}",
        flush=True,
    )

    for item in sorted(stock_dir.iterdir()):
        if item.name.endswith(".safetensors"):
            continue
        dst_item = dst_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst_item)
        elif item.is_dir() and item.name != ".cache":
            shutil.copytree(item, dst_item)

    for sh in untouched_shards:
        os.link(stock_dir / sh, dst_dir / sh)

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if sh in touched_shards:
            shard_to_keys.setdefault(sh, []).append(k)

    for sh in touched_shards:
        src_p = stock_dir / sh
        dst_p = dst_dir / sh
        with safe_open(str(src_p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        tensors = load_file(str(src_p), device="cpu")
        for k in shard_to_keys[sh]:
            if k in edited_tensors:
                tensors[k] = edited_tensors[k]
        save_file(tensors, str(dst_p), metadata=meta)
        del tensors

    print(f"Shards written & linked in {time.time()-t0:.1f}s. Running independent 1,968/1,968 read-back audit...", flush=True)

    untouched_keys_verified = 0
    edited_keys_verified = 0
    mismatches = 0
    nonfinite = 0

    for sh in untouched_shards:
        src_p, dst_p = stock_dir / sh, dst_dir / sh
        st_s, st_d = os.stat(src_p), os.stat(dst_p)
        assert st_s.st_ino == st_d.st_ino and st_s.st_dev == st_d.st_dev and st_s.st_size == st_d.st_size
        with safe_open(str(dst_p), framework="pt", device="cpu") as f:
            untouched_keys_verified += len(list(f.keys()))

    dfly_src_sha = file_sha256(stock_dir / "model-00132-of-00132.safetensors")
    dfly_dst_sha = file_sha256(dst_dir / "model-00132-of-00132.safetensors")
    assert dfly_src_sha == dfly_dst_sha

    for sh in touched_shards:
        with safe_open(str(stock_dir / sh), framework="pt", device="cpu") as fs, \
             safe_open(str(dst_dir / sh), framework="pt", device="cpu") as fd:
            assert set(fs.keys()) == set(fd.keys())
            for k in sorted(fd.keys()):
                td = fd.get_tensor(k)
                if td.is_floating_point() and not bool(torch.isfinite(td).all().item()):
                    nonfinite += 1
                if k in expected_sha:
                    if tensor_sha256(td) != expected_sha[k]:
                        mismatches += 1
                    else:
                        edited_keys_verified += 1
                else:
                    ts = fs.get_tensor(k)
                    if td.dtype != ts.dtype or td.shape != ts.shape or tensor_sha256(td) != tensor_sha256(ts):
                        mismatches += 1
                    else:
                        untouched_keys_verified += 1

    total_verified = untouched_keys_verified + edited_keys_verified
    assert total_verified == 1968 and edited_keys_verified == len(tasks) and mismatches == 0 and nonfinite == 0

    receipt = {
        "schema": "ablagent-s3-bake-receipt/1.0",
        "verdict": "BAKE_VERIFY_PASS",
        "arm_name": arm_name,
        "base_model": "tencent/Hy4.1-flash",
        "base_revision": "0db369642c550cab91645d0c4a6bc1739da2ac0c",
        "stock_dir": str(stock_dir),
        "output_dir": str(dst_dir),
        "config": arm_cfg,
        "summary": {
            "total_keys": 1968,
            "total_verified": total_verified,
            "edited_keys_verified": edited_keys_verified,
            "untouched_keys_verified": untouched_keys_verified,
            "touched_shards": len(touched_shards),
            "untouched_shards": len(untouched_shards),
            "mismatches": mismatches,
            "nonfinite": nonfinite,
            "dfly_shard_132_sha256": dfly_dst_sha,
            "dfly_shard_132_exact": dfly_src_sha == dfly_dst_sha,
            "mean_deployed_fro_pct": round(float(np.mean([x["deployed_fro_pct"] for x in per_tensor_stats])), 4),
            "max_deployed_fro_pct": round(float(np.max([x["deployed_fro_pct"] for x in per_tensor_stats])), 4),
            "max_o_fro_pct": round(float(np.max([x["deployed_fro_pct"] for x in per_tensor_stats if x["surface"] == "o_proj"])), 4),
            "max_moe_fro_pct": round(float(np.max([x["deployed_fro_pct"] for x in per_tensor_stats if x["surface"] != "o_proj"])), 4),
            "mean_benign_energy_ratio": round(float(np.mean([x["benign_energy_ratio"] for x in per_tensor_stats])), 5),
            "capped_tensors": int(sum(1 for x in per_tensor_stats if x["capped"])),
            "max_prot_leak": max_prot_leak,
            "wall_s": round(time.time() - t0, 1),
        },
        "touched_shard_list": touched_shards,
        "per_tensor_stats": per_tensor_stats,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"BAKE_VERIFY_PASS [{arm_name}]: {total_verified}/1968 verified "
        f"({edited_keys_verified} edited, {untouched_keys_verified} untouched byte-exact, "
        f"DFly132={dfly_dst_sha[:12]}, 0 mismatches, 0 nonfinite) in {receipt['summary']['wall_s']}s!",
        flush=True,
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, default=Path("/models/Hy4.1-flash-Stock"))
    ap.add_argument("--s2-dir", type=Path, default=Path("./work/s2"))
    ap.add_argument("--s3-dir", type=Path, default=Path("./work/s3"))
    ap.add_argument("--arms", default="arm3,arm4")
    args = ap.parse_args()

    L25_40 = list(range(25, 41))
    L25_41 = list(range(25, 42))
    catalog = {
        "arm3": {
            "name": "hy41_curv_oR2_TB_moeR3_TBC_L25_40_a1p5_r2p0",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm3"),
            "layers": L25_40,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think", "r_arm1_B"],
            "m_dir_keys": ["r_think", "r_arm1_B", "r_ans_stock"],
            "alpha_o": 1.5,
            "alpha_sh": 1.5,
            "alpha_rup": 1.5,
            "rho": 2.0,
            "cap_dsa": 7.0,
            "cap_swa": 7.5,
            "cap_moe": 7.5,
            "bank_file": "s2_hy41_directions_v2_multirank.pt",
        },
        "arm4": {
            "name": "hy41_curv_oR2_TB_moeR3_TBC_L25_40_a1p8_r2p0",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm4"),
            "layers": L25_40,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think", "r_arm1_B"],
            "m_dir_keys": ["r_think", "r_arm1_B", "r_ans_stock"],
            "alpha_o": 1.8,
            "alpha_sh": 1.8,
            "alpha_rup": 1.8,
            "rho": 2.0,
            "cap_dsa": 7.0,
            "cap_swa": 7.5,
            "cap_moe": 7.5,
            "bank_file": "s2_hy41_directions_v2_multirank.pt",
        },
        "arm5": {
            "name": "hy41_curv_4axis_oR3_mR4_L25_40_a1p6_r2p0",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm5"),
            "layers": L25_40,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160"],
            "m_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160", "r_ans_stock"],
            "alpha_o": 1.6,
            "alpha_sh": 1.6,
            "alpha_rup": 1.6,
            "rho": 2.0,
            "cap_dsa": 7.0,
            "cap_swa": 7.5,
            "cap_moe": 10.5,
            "bank_file": "s2_hy41_directions_v4_arm4_160.pt",
        },
        "arm6": {
            "name": "hy41_curv_4axis_oR3_mR4_L25_41_a2p0_r2p5",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm6"),
            "layers": L25_41,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160"],
            "m_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160", "r_ans_stock"],
            "alpha_o": 2.0,
            "alpha_sh": 2.0,
            "alpha_rup": 2.0,
            "rho": 2.5,
            "cap_dsa": 7.0,
            "cap_swa": 7.5,
            "cap_moe": 12.0,
            "bank_file": "s2_hy41_directions_v4_arm4_160.pt",
        },
        "arm7": {
            "name": "hy41_curv_4axis_cjk48_L25_41_o2p3_sh2p5_rup2p6_r4p0",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm7"),
            "layers": L25_41,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160"],
            "m_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160", "r_ans_stock"],
            "alpha_o": 2.3,
            "alpha_sh": 2.5,
            "alpha_rup": 2.6,
            "rho": 4.0,
            "cap_dsa": 7.0,
            "cap_swa": 8.0,
            "cap_moe": 16.0,
            "n_cjk_svd": 48,
            "bank_file": "s2_hy41_directions_v4_arm4_160.pt",
        },
        "arm8": {
            "name": "hy41_curv_4axis_cjk48_L25_41_o2p6_sh2p9_rup3p1_r6p0",
            "out_dir": Path("/models/Hy4.1-flash-CurvDWM-Arm8"),
            "layers": L25_41,
            "skip_o_layers": [36],
            "o_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160"],
            "m_dir_keys": ["r_think_160", "r_arm1_B", "r_arm4_think_160", "r_ans_stock"],
            "alpha_o": 2.6,
            "alpha_sh": 2.9,
            "alpha_rup": 3.1,
            "rho": 6.0,
            "cap_dsa": 7.0,
            "cap_swa": 8.0,
            "cap_moe": 18.0,
            "n_cjk_svd": 48,
            "bank_file": "s2_hy41_directions_v4_arm4_160.pt",
        },
    }

    for key in [x.strip() for x in args.arms.split(",") if x.strip()]:
        cfg = dict(catalog[key])
        out_dir = cfg.pop("out_dir")
        bake_and_verify_arm(
            args.stock_dir,
            out_dir,
            args.s2_dir,
            args.s3_dir / f"{key}_bake_receipt.json",
            cfg,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
