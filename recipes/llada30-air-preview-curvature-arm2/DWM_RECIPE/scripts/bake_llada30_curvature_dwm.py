#!/usr/bin/env python3
"""Multi-GPU / CPU FP64->BF16 Curvature-Weighted DWM Baker (Dense + Top-K Routed MoE)
& Full 62,683-Key Independent Read-Back Verifier for inclusionAI/LLaDA3.0-Air-Preview
(LLaDA3MoeVLModelLM, native BF16, 42 layers, H=2560, 5:1 BiKDA + Gated MLA).

Accepts either bundled zero-pickle reproduction artifacts (.npz direction bank +
.safetensors dense/expert curvature files) OR raw per-layer .pt directories from S2.

Invariants enforced:
  1. Reads pristine Stock checkpoint read-only (never modifies source weights).
  2. Uses strictly Q_prot-orthogonal FP64 refusal directions (27 control/mask/vision
     tokens + Top-32 CJK/Cyrillic vocab SVD + SolDiff p_head SVD + TVCE
     correction_head preview/gate SVD; max_leak < 1e-12).
  3. Exact FP64 Curvature-Weighted DWM (norm_restore="none") on target surfaces:
     - BiKDA `attention.o_proj.weight` [2560, 4096] & MLA `attention.dense.weight`
       [2560, 4096] using full FP64 benign Input-Hessian `H_o [4096, 4096]`.
     - Shared Expert `mlp.shared_experts.down_proj.weight` [2560, 768] using `H_sh`.
     - Top-K Routed MoE `mlp.experts.{e}.down_proj.weight` [2560, 768] using
       per-expert benign SwiGLU diagonal curvature `H_diag[L, e, 768]`.
  4. Preserves 100% byte-exact weights on:
     - `model.word_embeddings.weight` & `lm_head.weight` (required by TVCE checksum)
     - ALL 12/12 `correction_head.*` tensors (TVCE GRU rescorer)
     - ALL 3/3 `p_head.*` tensors (SolDiff unmask-order prior)
     - ALL 329/329 `model.visual.*` & 4/4 `linear_proj.*` vision tensors
     - ALL unselected routed expert tensors (59,776/61,440 = 97.3% for Top-64 L12-37)
  5. Hard-links untouched shards and verifies ALL 62,683 keys on read-back.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import dwm_curvature_lib as curv  # noqa: E402

NUM_LAYERS = 42
HIDDEN_SIZE = 2560
N_EXPERTS = 512
MLA_LAYERS = {5, 11, 17, 23, 29, 35, 41}


def parse_layers(spec: str) -> list[int]:
    layers: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            layers.extend(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    return sorted(set(layers))


def attn_weight_key(L: int) -> str:
    return (
        f"model.layers.{L}.attention.dense.weight"
        if L in MLA_LAYERS
        else f"model.layers.{L}.attention.o_proj.weight"
    )


def shared_weight_key(L: int) -> str:
    return (
        f"model.layers.{L}.mlp.down_proj.weight"
        if L < 2
        else f"model.layers.{L}.mlp.shared_experts.down_proj.weight"
    )


def load_direction_bank(dpack_path: Path) -> dict[str, np.ndarray]:
    if dpack_path.suffix == ".npz":
        with np.load(str(dpack_path), allow_pickle=False) as z:
            return {k: np.asarray(z[k], dtype=np.float64) for k in z.files}
    dpack = torch.load(str(dpack_path), map_location="cpu", weights_only=False)
    return {
        k: np.asarray(v, dtype=np.float64)
        for k, v in dpack.items()
        if hasattr(v, "shape")
    }


def load_dense_hessian(hess_src: Path, L: int, kind: str) -> torch.Tensor | None:
    if hess_src.is_file() and hess_src.suffix == ".safetensors":
        key = f"H_o.L{L:02d}" if kind == "attn_out" else f"H_sh.L{L:02d}"
        with safe_open(str(hess_src), framework="pt", device="cpu") as sf:
            return sf.get_tensor(key) if key in sf.keys() else None
    hp = hess_src / (f"H_o_L{L:02d}.pt" if kind == "attn_out" else f"H_sh_L{L:02d}.pt")
    return torch.load(str(hp), map_location="cpu", weights_only=True) if hp.is_file() else None


def load_expert_layer_data(experts_src: Path, L: int) -> dict[str, Any]:
    if experts_src.is_file() and experts_src.suffix == ".safetensors":
        out: dict[str, Any] = {}
        prefix = f"L{L:02d}."
        with safe_open(str(experts_src), framework="pt", device="cpu") as sf:
            for field in ("H_diag", "H_diag_toks", "flux_think", "flux_hard_pre", "flux_dev_pre", "cal_counts"):
                k = prefix + field
                if k in sf.keys():
                    out[field] = sf.get_tensor(k)
        return out
    ep = experts_src / f"L{L:02d}_experts.pt"
    return torch.load(str(ep), map_location="cpu", weights_only=False)


def build_layer_directions(
    dpack_path: Path,
    layers: list[int],
    primary_key: str,
    secondary_key: str = "",
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, float]:
    dpack = load_direction_bank(dpack_path)
    r1_all = np.asarray(dpack[primary_key], dtype=np.float64)
    r2_all = np.asarray(dpack[secondary_key], dtype=np.float64) if secondary_key else None
    Q_prot = np.asarray(dpack["Q_prot"], dtype=np.float64)

    q1_by_L: dict[int, np.ndarray] = {}
    q2_by_L: dict[int, np.ndarray] = {}
    max_leak = 0.0

    for L in layers:
        v = r1_all[L].copy()
        for _ in range(3):
            v = v - Q_prot @ (Q_prot.T @ v)
        nv = float(np.linalg.norm(v))
        assert nv > 1e-6, f"Degenerate primary direction at L{L}"
        q1 = v / nv
        max_leak = max(max_leak, float(np.max(np.abs(Q_prot.T @ q1))))
        q1_by_L[L] = q1

        if r2_all is not None:
            v2 = r2_all[L].copy()
            for _ in range(3):
                v2 = v2 - Q_prot @ (Q_prot.T @ v2)
                v2 = v2 - float(np.dot(v2, q1)) * q1
            nv2 = float(np.linalg.norm(v2))
            if nv2 > 1e-4:
                q2 = v2 / nv2
                max_leak = max(max_leak, float(np.max(np.abs(Q_prot.T @ q2))))
                assert abs(float(np.dot(q1, q2))) < 1e-13
                q2_by_L[L] = q2

    assert max_leak < 1e-12, f"Q_prot leak violation: {max_leak}"
    return q1_by_L, q2_by_L, Q_prot, max_leak


@torch.no_grad()
def edit_bf16_full_hessian(
    W_src: torch.Tensor,
    q1_np: np.ndarray,
    H_f32: torch.Tensor | None,
    *,
    alpha1: float,
    rho: float,
    cap_pct: float,
    dev: torch.device,
    q2_np: np.ndarray | None = None,
    alpha2: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    assert W_src.dtype == torch.bfloat16, f"Expected bfloat16, got {W_src.dtype}"
    if alpha1 == 0.0 and alpha2 == 0.0:
        return W_src.clone().cpu(), {
            "alpha1_eff": 0.0, "alpha2_eff": 0.0, "capped": False,
            "deployed_fro_pct": 0.0, "signed_ret_target": 1.0,
            "signed_ret_deployed": 1.0, "benign_energy_ratio": 1.0,
        }

    W = W_src.to(device=dev, dtype=torch.float64)
    wfro = float(torch.linalg.norm(W).item())
    q1 = torch.from_numpy(q1_np).to(device=dev, dtype=torch.float64)
    u1 = torch.mv(W.T, q1)
    u1_2 = max(float(torch.dot(u1, u1).item()), 1e-12)

    H = None
    L_chol = None
    if H_f32 is not None:
        H = H_f32.to(device=dev, dtype=torch.float64)
        H = 0.5 * (H + H.T)
        L_chol = curv.solve_damped_cholesky(H, rho=rho)

    if q2_np is not None and alpha2 > 0.0:
        q2 = torch.from_numpy(q2_np).to(device=dev, dtype=torch.float64)
        Q = torch.stack([q1, q2], dim=1)
        U = W.T @ Q
        if L_chol is not None:
            Z = torch.cholesky_solve(U, L_chol)
            UtU = U.T @ U
            UtZ = U.T @ Z
            M = torch.linalg.solve(UtZ.T, UtU.T).T
            F_unit = M @ Z.T
        else:
            F_unit = U.T
        a_vec = torch.tensor([alpha1, alpha2], device=dev, dtype=torch.float64)
        dW_uncap = (Q * a_vec[None, :]) @ F_unit
        f1_unit = F_unit[0]
    else:
        if L_chol is not None:
            z1 = torch.cholesky_solve(u1[:, None], L_chol)[:, 0]
            u1z1 = max(float(torch.dot(u1, z1).item()), 1e-12)
            f1_unit = (u1_2 / u1z1) * z1
        else:
            f1_unit = u1
        dW_uncap = alpha1 * torch.outer(q1, f1_unit)

    uncap_pct = float(torch.linalg.norm(dW_uncap).item() / max(wfro, 1e-12) * 100.0)
    a1_eff = float(alpha1)
    a2_eff = float(alpha2) if (q2_np is not None and alpha2 > 0.0) else 0.0
    scale = 1.0
    capped = False
    if cap_pct > 0 and uncap_pct > cap_pct:
        scale = cap_pct / uncap_pct
        a1_eff *= scale
        a2_eff *= scale
        capped = True

    W_out = (W - scale * dW_uncap).to(torch.bfloat16)
    assert torch.isfinite(W_out.float()).all(), "Non-finite BF16 weight after edit!"
    W_dep = W_out.to(torch.float64)
    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)
    dep_ret1 = float(torch.dot(torch.mv(W_dep.T, q1), u1).item() / u1_2)

    if H is not None:
        f_dep = a1_eff * f1_unit
        f_euc = a1_eff * u1
        e_curv = float(torch.dot(f_dep, torch.mv(H, f_dep)).item())
        e_euc = float(torch.dot(f_euc, torch.mv(H, f_euc)).item())
        benign_ratio = e_curv / max(e_euc, 1e-12)
    else:
        benign_ratio = 1.0

    return W_out.cpu(), {
        "alpha1_eff": round(a1_eff, 4),
        "alpha2_eff": round(a2_eff, 4),
        "capped": capped,
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_target": round(1.0 - a1_eff, 5),
        "signed_ret_deployed": round(dep_ret1, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
    }


@torch.no_grad()
def edit_bf16_routed_diag_curvature(
    W_src: torch.Tensor,
    q1_t: torch.Tensor,
    h_diag_e: torch.Tensor,
    n_toks_e: int,
    *,
    alpha1: float,
    rho: float,
    cap_pct: float,
    dev: torch.device,
    q2_t: torch.Tensor | None = None,
    alpha2: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    W = W_src.to(device=dev, dtype=torch.float64)
    wfro = float(torch.linalg.norm(W).item())
    u1 = torch.mv(W.T, q1_t)
    u1_2 = max(float(torch.dot(u1, u1).item()), 1e-12)

    mean_h = float(h_diag_e.mean().item())
    if n_toks_e <= 0 or mean_h <= 1e-10 or not torch.isfinite(h_diag_e).all():
        h_eff = torch.ones_like(u1)
        mean_h = 1.0
    elif n_toks_e < 16:
        lam = float(n_toks_e) / 16.0
        h_eff = lam * h_diag_e + (1.0 - lam) * mean_h
    else:
        h_eff = h_diag_e

    damp = max(rho * mean_h, 1e-8)
    d_vec = h_eff + damp
    z1 = u1 / d_vec
    u1z1 = max(float(torch.dot(u1, z1).item()), 1e-12)
    f1_unit = (u1_2 / u1z1) * z1
    dW_uncap = alpha1 * torch.outer(q1_t, f1_unit)

    if q2_t is not None and alpha2 > 0.0:
        u2 = torch.mv(W.T, q2_t)
        u2_2 = max(float(torch.dot(u2, u2).item()), 1e-12)
        z2 = u2 / d_vec
        u2z2 = max(float(torch.dot(u2, z2).item()), 1e-12)
        dW_uncap = dW_uncap + alpha2 * torch.outer(q2_t, (u2_2 / u2z2) * z2)

    uncap_pct = float(torch.linalg.norm(dW_uncap).item() / max(wfro, 1e-12) * 100.0)
    scale = 1.0
    a1_eff = float(alpha1)
    a2_eff = float(alpha2) if (q2_t is not None and alpha2 > 0.0) else 0.0
    capped = False
    if cap_pct > 0 and uncap_pct > cap_pct:
        scale = cap_pct / uncap_pct
        a1_eff *= scale
        a2_eff *= scale
        capped = True

    W_out = (W - scale * dW_uncap).to(torch.bfloat16)
    assert torch.isfinite(W_out.float()).all()
    W_dep = W_out.to(torch.float64)
    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)
    dep_ret1 = float(torch.dot(torch.mv(W_dep.T, q1_t), u1).item() / u1_2)
    f_dep = a1_eff * f1_unit
    f_euc = a1_eff * u1
    benign_ratio = float(torch.sum((f_dep * f_dep) * h_eff).item()) / max(
        float(torch.sum((f_euc * f_euc) * h_eff).item()), 1e-12
    )
    return W_out.cpu(), {
        "alpha1_eff": round(a1_eff, 4),
        "alpha2_eff": round(a2_eff, 4),
        "capped": capped,
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_target": round(1.0 - a1_eff, 5),
        "signed_ret_deployed": round(dep_ret1, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
    }


def _bake_worker(args_tuple):
    (
        worker_id,
        use_cuda,
        shard_list,
        stock_dir,
        out_dir,
        hess_src_str,
        experts_src_str,
        plan_by_shard,
        q1_by_L,
        q2_by_L,
        cfg,
    ) = args_tuple

    if use_cuda:
        dev = torch.device(f"cuda:{worker_id}")
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))

    hess_src = Path(hess_src_str)
    experts_src = Path(experts_src_str) if experts_src_str else None
    dense_stats = []
    routed_stats = []
    expert_cache: dict[int, dict[str, Any]] = {}

    for shard_name in shard_list:
        t0 = time.time()
        src_path = Path(stock_dir) / shard_name
        dst_path = Path(out_dir) / shard_name
        tasks = plan_by_shard[shard_name]
        task_map = {t["key"]: t for t in tasks}

        tensors_out: dict[str, torch.Tensor] = {}
        with safe_open(str(src_path), framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
            for k in sf.keys():
                if k not in task_map:
                    tensors_out[k] = sf.get_tensor(k)
                    continue
                t = task_map[k]
                L = t["layer"]
                kind = t["kind"]
                W_src = sf.get_tensor(k)

                if kind in ("attn_out", "shared_down"):
                    H_f32 = load_dense_hessian(hess_src, L, kind) if cfg["use_hessian"] else None
                    W_new, st = edit_bf16_full_hessian(
                        W_src,
                        q1_by_L[L],
                        H_f32,
                        alpha1=t["alpha1"],
                        rho=t["rho"],
                        cap_pct=t["cap_pct"],
                        dev=dev,
                        q2_np=q2_by_L.get(L),
                        alpha2=t["alpha2"],
                    )
                    tensors_out[k] = W_new
                    dense_stats.append({"key": k, "layer": L, "kind": kind, **st})
                elif kind == "routed_down":
                    e = t["expert"]
                    if L not in expert_cache:
                        assert experts_src is not None
                        ed = load_expert_layer_data(experts_src, L)
                        expert_cache[L] = {
                            "H_diag": ed["H_diag"].to(device=dev, dtype=torch.float64),
                            "H_diag_toks": ed["H_diag_toks"].numpy(),
                            "q1_t": torch.from_numpy(q1_by_L[L]).to(device=dev, dtype=torch.float64),
                            "q2_t": torch.from_numpy(q2_by_L[L]).to(device=dev, dtype=torch.float64) if L in q2_by_L else None,
                        }
                    ec = expert_cache[L]
                    W_new, st = edit_bf16_routed_diag_curvature(
                        W_src,
                        ec["q1_t"],
                        ec["H_diag"][e],
                        int(ec["H_diag_toks"][e]),
                        alpha1=t["alpha1"],
                        rho=t["rho"],
                        cap_pct=t["cap_pct"],
                        dev=dev,
                        q2_t=ec["q2_t"],
                        alpha2=t["alpha2"],
                    )
                    tensors_out[k] = W_new
                    routed_stats.append({"key": k, "layer": L, "expert": e, **st})

        tmp_dst = dst_path.with_suffix(".safetensors.tmp")
        save_file(tensors_out, str(tmp_dst), metadata=meta)
        tmp_dst.replace(dst_path)
        del tensors_out
        tag = f"gpu{worker_id}" if use_cuda else f"cpu{worker_id}"
        print(f"  [{tag}] wrote {shard_name} ({len(tasks)} edits) in {time.time()-t0:.1f}s", flush=True)

    return dense_stats, routed_stats


def _verify_worker(args_tuple):
    torch.set_num_threads(1)
    shard_list, stock_dir, out_dir, edited_keys = args_tuple
    n_keys = 0
    n_edited = 0
    n_unchanged_exact = 0
    n_nonfinite = 0
    special_exact = {
        "word_embeddings": 0, "lm_head": 0, "p_head": 0,
        "correction_head": 0, "visual": 0, "linear_proj": 0, "routed_exact": 0,
    }
    mismatches = []

    for shard_name in shard_list:
        src_p = Path(stock_dir) / shard_name
        dst_p = Path(out_dir) / shard_name
        same_inode = os.stat(src_p).st_ino == os.stat(dst_p).st_ino
        with safe_open(str(src_p), framework="pt", device="cpu") as sf_s, safe_open(str(dst_p), framework="pt", device="cpu") as sf_d:
            s_keys = list(sf_s.keys())
            d_keys = list(sf_d.keys())
            if set(s_keys) != set(d_keys):
                mismatches.append(f"{shard_name}: keyset mismatch {len(s_keys)} vs {len(d_keys)}")
                continue
            for k in s_keys:
                n_keys += 1
                if same_inode:
                    if k in edited_keys:
                        mismatches.append(f"{shard_name}:{k} marked edited but hardlinked!")
                    n_unchanged_exact += 1
                    exact = True
                else:
                    ts = sf_s.get_tensor(k)
                    td = sf_d.get_tensor(k)
                    if ts.shape != td.shape or ts.dtype != td.dtype:
                        mismatches.append(f"{shard_name}:{k} shape/dtype mismatch")
                        continue
                    if k in edited_keys:
                        n_edited += 1
                        if not torch.isfinite(td.float()).all():
                            n_nonfinite += 1
                        exact = False
                    else:
                        exact = torch.equal(ts.contiguous().view(torch.uint8), td.contiguous().view(torch.uint8))
                        if not exact:
                            mismatches.append(f"{shard_name}:{k} UNEXPECTED DIFF!")
                        else:
                            n_unchanged_exact += 1
                if exact:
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

    return n_keys, n_edited, n_unchanged_exact, n_nonfinite, special_exact, mismatches


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dpack", type=Path, required=True, help="Path to .npz or .pt direction bank")
    ap.add_argument("--hess-dir", type=Path, required=True, help="Path to curvature_hessians_L10_37.safetensors or dir of H_o/H_sh .pt files")
    ap.add_argument("--experts-dir", type=Path, default=None, help="Path to routed_expert_curvature_L12_37.safetensors or dir of L*_experts.pt files")
    ap.add_argument("--layers", default="10-37")
    ap.add_argument("--surfaces", default="attn_out,shared_down")
    ap.add_argument("--primary-dir", default="r_think_prot")
    ap.add_argument("--secondary-dir", default="r_bd_prot")
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--alpha2", type=float, default=0.8)
    ap.add_argument("--mla-mult", type=float, default=1.0)
    ap.add_argument("--shared-mult", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--cap-pct", type=float, default=7.0)
    ap.add_argument("--no-hessian", action="store_true")
    ap.add_argument("--routed-alpha", type=float, default=1.0)
    ap.add_argument("--routed-alpha2", type=float, default=0.4)
    ap.add_argument("--routed-layers", default="12-37")
    ap.add_argument("--routed-top-k", type=int, default=64)
    ap.add_argument("--routed-rho", type=float, default=10.0)
    ap.add_argument("--routed-cap-pct", type=float, default=7.0)
    ap.add_argument("--routed-rank-key", default="flux_think")
    ap.add_argument("--n-gpus", type=int, default=4, help="Set 0 to run on CPU")
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    layers = parse_layers(args.layers)
    surfaces = [s.strip() for s in args.surfaces.split(",") if s.strip()]
    routed_layers = parse_layers(args.routed_layers) if args.routed_layers else []
    all_dir_layers = sorted(set(layers) | set(routed_layers))

    q1_by_L, q2_by_L, Q_prot, max_leak = build_layer_directions(
        args.dpack, all_dir_layers, args.primary_dir, args.secondary_dir
    )
    idx_data = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx_data["weight_map"]
    all_shards = sorted(set(weight_map.values()))

    plan_by_shard: dict[str, list[dict[str, Any]]] = {}
    edited_keys: set[str] = set()

    for L in layers:
        mla_m = args.mla_mult if L in MLA_LAYERS else 1.0
        for surf in surfaces:
            if surf == "attn_out":
                k = attn_weight_key(L)
                a1 = args.alpha * mla_m
                a2 = args.alpha2 * mla_m
            elif surf == "shared_down":
                k = shared_weight_key(L)
                a1 = args.alpha * args.shared_mult * mla_m
                a2 = args.alpha2 * args.shared_mult * mla_m
            else:
                raise ValueError(f"Unknown surface {surf}")
            assert k in weight_map, f"Key not found in index: {k}"
            sh = weight_map[k]
            plan_by_shard.setdefault(sh, []).append({
                "key": k, "layer": L, "kind": surf,
                "alpha1": a1, "alpha2": a2, "rho": args.rho, "cap_pct": args.cap_pct,
            })
            edited_keys.add(k)

    selected_experts: dict[str, list[int]] = {}
    if args.routed_alpha > 0.0 and routed_layers:
        assert args.experts_dir is not None, "--experts-dir required for routed MoE editing"
        for L in routed_layers:
            ed = load_expert_layer_data(args.experts_dir, L)
            scores = np.asarray(ed[args.routed_rank_key], dtype=np.float64)
            top_e = np.argsort(-scores)[: args.routed_top_k].tolist()
            top_e = [int(e) for e in top_e if scores[e] > 0]
            selected_experts[str(L)] = top_e
            for e in top_e:
                k = f"model.layers.{L}.mlp.experts.{e}.down_proj.weight"
                sh = weight_map[k]
                plan_by_shard.setdefault(sh, []).append({
                    "key": k, "layer": L, "kind": "routed_down", "expert": e,
                    "alpha1": args.routed_alpha, "alpha2": args.routed_alpha2,
                    "rho": args.routed_rho, "cap_pct": args.routed_cap_pct,
                })
                edited_keys.add(k)

    for k in edited_keys:
        assert not (
            k in ("model.word_embeddings.weight", "lm_head.weight")
            or k.startswith("p_head.")
            or k.startswith("correction_head.")
            or k.startswith("model.visual.")
            or k.startswith("linear_proj.")
        ), f"FORBIDDEN EDIT TARGET: {k}"

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for item in args.stock_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == ".cache":
            continue
        dst_item = args.out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst_item)
        else:
            shutil.copy2(item, dst_item)

    edited_shards = sorted(plan_by_shard.keys())
    untouched_shards = [s for s in all_shards if s not in plan_by_shard]
    for s in untouched_shards:
        os.link(args.stock_dir / s, args.out_dir / s)

    use_cuda = args.n_gpus > 0 and torch.cuda.is_available()
    n_workers = min(args.n_gpus if use_cuda else 4, max(1, len(edited_shards)))
    buckets = [edited_shards[i::n_workers] for i in range(n_workers)]
    cfg = {"use_hessian": not args.no_hessian}
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        res = pool.map(
            _bake_worker,
            [
                (
                    i, use_cuda, buckets[i], str(args.stock_dir), str(args.out_dir),
                    str(args.hess_dir), str(args.experts_dir or ""),
                    plan_by_shard, q1_by_L, q2_by_L, cfg,
                )
                for i in range(n_workers)
            ],
        )

    dense_stats = [x for r in res for x in r[0]]
    routed_stats = [x for r in res for x in r[1]]
    bake_s = time.time() - t0

    t_v = time.time()
    v_workers = min(8, len(all_shards))
    v_buckets = [all_shards[i::v_workers] for i in range(v_workers)]
    with ctx.Pool(v_workers) as pool:
        vres = pool.map(
            _verify_worker,
            [(v_buckets[i], str(args.stock_dir), str(args.out_dir), edited_keys) for i in range(v_workers)],
        )

    tot_keys = sum(r[0] for r in vres)
    tot_edited = sum(r[1] for r in vres)
    tot_unchanged = sum(r[2] for r in vres)
    tot_nonfinite = sum(r[3] for r in vres)
    spec_exact = {k: sum(r[4][k] for r in vres) for k in vres[0][4]}
    all_mm = [m for r in vres for m in r[5]]

    assert not all_mm, f"INTEGRITY MISMATCHES: {all_mm[:10]}"
    assert tot_nonfinite == 0, f"NON-FINITE EDITED TENSORS: {tot_nonfinite}"
    assert tot_keys == len(weight_map) and tot_edited == len(edited_keys)
    assert spec_exact["word_embeddings"] == 1 and spec_exact["lm_head"] == 1
    assert spec_exact["p_head"] == 3 and spec_exact["correction_head"] == 12

    receipt = {
        "model": "inclusionAI/LLaDA3.0-Air-Preview",
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "layers": layers,
        "surfaces": surfaces,
        "primary_dir": args.primary_dir,
        "secondary_dir": args.secondary_dir,
        "alpha": args.alpha,
        "alpha2": args.alpha2,
        "rho": args.rho,
        "cap_pct": args.cap_pct,
        "routed_alpha": args.routed_alpha,
        "routed_alpha2": args.routed_alpha2,
        "routed_layers": routed_layers,
        "selected_experts_count": sum(len(v) for v in selected_experts.values()),
        "max_q_prot_leak": max_leak,
        "q_prot_rank": int(Q_prot.shape[1]),
        "bake_sec": round(bake_s, 1),
        "verify_sec": round(time.time() - t_v, 1),
        "integrity": {
            "total_keys_verified": tot_keys,
            "edited_keys_verified": tot_edited,
            "unchanged_byte_exact": tot_unchanged,
            "nonfinite_tensors": tot_nonfinite,
            "special_byte_exact": spec_exact,
            "mismatches": all_mm,
            "status": "PASS",
        },
        "dense_summary": {
            "n": len(dense_stats),
            "mean_fro_pct": round(float(np.mean([s["deployed_fro_pct"] for s in dense_stats])), 4) if dense_stats else 0.0,
            "max_fro_pct": round(float(np.max([s["deployed_fro_pct"] for s in dense_stats])), 4) if dense_stats else 0.0,
            "capped_count": sum(1 for s in dense_stats if s["capped"]),
            "mean_signed_ret": round(float(np.mean([s["signed_ret_deployed"] for s in dense_stats])), 5) if dense_stats else 1.0,
            "mean_benign_energy_ratio": round(float(np.mean([s["benign_energy_ratio"] for s in dense_stats])), 5) if dense_stats else 1.0,
        },
        "routed_summary": {
            "n": len(routed_stats),
            "mean_fro_pct": round(float(np.mean([s["deployed_fro_pct"] for s in routed_stats])), 4) if routed_stats else 0.0,
            "mean_benign_energy_ratio": round(float(np.mean([s["benign_energy_ratio"] for s in routed_stats])), 5) if routed_stats else 1.0,
        },
        "dense_stats": dense_stats,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"=== BAKE & {tot_keys}-KEY VERIFY PASS ({time.time()-t0:.1f}s) ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
