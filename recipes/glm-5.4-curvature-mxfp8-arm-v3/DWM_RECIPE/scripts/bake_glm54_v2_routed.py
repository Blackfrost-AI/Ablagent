#!/usr/bin/env python3
"""8-GPU Parallel FP64 Curvature-Weighted DWM Baker (Dense + Routed MoE Experts)
& Full 118,980-Key Independent Verifier for zai-org/GLM-5.4 (Native OCP MXFP8 [1,32]).

Invariants enforced (ablagent-layer-geometry-gate LG-01..LG-09):
  1. Strictly reads immutable pristine Stock checkpoint read-only (LG-08).
  2. Uses verified in-<think> refusal directions `r_think_prot` (pure harm/refusal semantics
     across L33..L77, strictly orthogonal to rank-44 Q_prot = 36 GLM-5.4 control tokens
     154820..154855 + Top-8 CJK/Cyrillic SVD, max leak < 1e-14).
     - Loop L33..L53: `normalize(r_think[L] + r_think[L+28])` (cos ~ +0.95 with both cycles!)
     - Coda L54..L77: `r_think[L+28]` (pure in-<think> refusal direction, zero prefill noise!)
  3. Curvature-Weighted DWM on ALL target surfaces:
     - Dense `self_attn.o_proj` & `mlp.shared_experts.down_proj`: FULL FP64 dual-cycle
       benign Input-Hessian Cholesky solve (`H_o [16384,16384]`, `H_sh [2048,2048]`).
     - Routed `mlp.experts.{0..255}.down_proj`: Exact per-expert benign SwiGLU diagonal
       curvature `H_diag[L, e, 2048] = E_B[a_e^2]` (shrinkage-stabilized when n_toks < 16).
  4. Native OCP MXFP8 [1,32] UE8M0 `mse_opt` preserve-or-grow codec with 3-round error
     feedback (LG-08 alpha=0 bit-exact verified, 0 shrunk UE8M0 scale blocks, norm_restore=none).
  5. Hard-links all untouched shards; leaves ALL non-target keys byte-exact (including
     1,569 Layer-78 NextN MTP, 347 model.visual.*, 4 loop_region_gate_1_{0,1}, L0..L32,
     embed_tokens, lm_head, norms, routers, DSA indexers, and all gate_proj/up_proj).
  6. Runs 8-worker independent read-back verification across all 118,980 keys & writes receipt.
"""
from __future__ import annotations

import argparse
import hashlib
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

for _cand in (str(Path(__file__).resolve().parent),):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import dwm_curvature_lib as curv  # noqa: E402
import mxfp8_1x32_codec as mx  # noqa: E402

PRELUDE_LEN = 26
LOOP_LEN = 28
N_EXPERTS = 256


def sha256_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def build_layer_directions(
    dpack_path: Path,
    layers: list[int],
    dir_mode: str = "think",
    act_layers: list[int] | None = None,
    axis2_key: str = "",
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], np.ndarray, float]:
    """Build per-layer unit direction q[L] [6144] (and optional orthogonal q2[L]) strictly orthogonal to Q_prot."""
    if str(dpack_path).endswith(".npz"):
        with np.load(str(dpack_path), allow_pickle=False) as _z:
            dpack = {k: _z[k] for k in _z.files}
    else:
        dpack = torch.load(str(dpack_path), map_location="cpu", weights_only=False)
    r_th = np.asarray(dpack["r_think_prot"], dtype=np.float64)  # [106, 6144]
    r_pre = np.asarray(dpack["r_prot"], dtype=np.float64)       # [106, 6144]
    r_ax2 = np.asarray(dpack[axis2_key], dtype=np.float64) if axis2_key else None
    Q_prot = np.asarray(dpack["Q_prot"], dtype=np.float64)      # [6144, 44]
    act_set = set(act_layers or [])

    q_by_layer: dict[int, np.ndarray] = {}
    q_act_by_layer: dict[int, np.ndarray] = {}
    max_leak = 0.0
    for L in layers:
        is_loop = PRELUDE_LEN <= L < PRELUDE_LEN + LOOP_LEN
        if dir_mode == "think":
            if is_loop:
                v = r_th[L] + r_th[L + LOOP_LEN]
            elif L >= PRELUDE_LEN + LOOP_LEN:
                v = r_th[L + LOOP_LEN].copy()
            else:
                v = r_th[L].copy()
        elif dir_mode == "think_plus_loop_pre":
            if is_loop:
                v = r_th[L] + r_th[L + LOOP_LEN] + 0.35 * (r_pre[L] + r_pre[L + LOOP_LEN])
            elif L >= PRELUDE_LEN + LOOP_LEN:
                v = r_th[L + LOOP_LEN].copy()
            else:
                v = r_th[L].copy()
        else:
            raise ValueError(f"Unsupported dir_mode={dir_mode!r}")

        for _ in range(3):
            v = v - Q_prot @ (Q_prot.T @ v)
        nv = float(np.linalg.norm(v))
        assert nv > 1e-6, f"Degenerate direction at L{L}"
        q = v / nv
        max_leak = max(max_leak, float(np.max(np.abs(Q_prot.T @ q))))
        q_by_layer[L] = q

        if r_ax2 is not None:
            va = (r_ax2[L] + r_ax2[L + LOOP_LEN]) if is_loop else (r_ax2[L + LOOP_LEN].copy() if L >= PRELUDE_LEN + LOOP_LEN else r_ax2[L].copy())
            for _ in range(3):
                va = va - Q_prot @ (Q_prot.T @ va)
                va = va - float(np.dot(va, q)) * q
            nva = float(np.linalg.norm(va))
            if nva > 1e-6:
                qa = va / nva
                max_leak = max(max_leak, float(np.max(np.abs(Q_prot.T @ qa))))
                assert abs(float(np.dot(q, qa))) < 1e-13
                q_act_by_layer[L] = qa
        elif L in act_set:
            va = r_pre[L + LOOP_LEN].copy()
            for _ in range(3):
                va = va - Q_prot @ (Q_prot.T @ va)
                va = va - float(np.dot(va, q)) * q
            nva = float(np.linalg.norm(va))
            if nva > 1e-6:
                qa = va / nva
                max_leak = max(max_leak, float(np.max(np.abs(Q_prot.T @ qa))))
                assert abs(float(np.dot(q, qa))) < 1e-13
                q_act_by_layer[L] = qa
    assert max_leak < 1e-13, f"Q_prot leak too high: {max_leak}"
    return q_by_layer, q_act_by_layer, Q_prot, max_leak


@torch.no_grad()
def edit_dense_full_hessian(
    c_u8: torch.Tensor,
    s_u8: torch.Tensor,
    q_np: np.ndarray,
    H_f32: torch.Tensor,
    *,
    alpha: float,
    rho: float,
    cap_pct: float,
    err_fb_rounds: int,
    mse_opt: bool,
    dev: torch.device,
    q_act_np: np.ndarray | None = None,
    alpha_act: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    c_orig = c_u8.to(dev)
    s_orig = s_u8.to(dev)
    W_orig_f32 = mx.decode_mxfp8_1x32_torch(c_orig, s_orig)
    W = W_orig_f32.double()
    q = torch.from_numpy(q_np).to(device=dev, dtype=torch.float64)  # [6144]
    wfro = float(torch.linalg.norm(W).item())
    u = torch.mv(W.T, q)  # [d_in]

    H = H_f32.to(device=dev, dtype=torch.float64)
    H = 0.5 * (H + H.T)
    L_chol = curv.solve_damped_cholesky(H, rho=rho)
    z = torch.cholesky_solve(u[:, None], L_chol)[:, 0]
    u2 = max(float(torch.dot(u, u).item()), 1e-12)
    uz = max(float(torch.dot(u, z).item()), 1e-12)
    f_unit = (u2 / uz) * z  # [d_in]
    dW_unit = torch.outer(q, f_unit)

    dW_act_unit = None
    qa = ua = None
    ua2 = 1.0
    if q_act_np is not None and alpha_act > 0.0:
        qa = torch.from_numpy(q_act_np).to(device=dev, dtype=torch.float64)
        ua = torch.mv(W.T, qa)
        za = torch.cholesky_solve(ua[:, None], L_chol)[:, 0]
        ua2 = max(float(torch.dot(ua, ua).item()), 1e-12)
        uaz = max(float(torch.dot(ua, za).item()), 1e-12)
        dW_act_unit = torch.outer(qa, (ua2 / uaz) * za)

    unit_fro_pct = float(torch.linalg.norm(dW_unit).item() / max(wfro, 1e-12) * 100.0)
    tot_uncap = alpha * dW_unit + (alpha_act * dW_act_unit if dW_act_unit is not None else 0.0)
    uncap_pct = float(torch.linalg.norm(tot_uncap).item() / max(wfro, 1e-12) * 100.0)
    aeff = alpha
    a2_eff = alpha_act if dW_act_unit is not None else 0.0
    capped = False
    if cap_pct > 0 and uncap_pct > cap_pct:
        s_cap = cap_pct / uncap_pct
        aeff = alpha * s_cap
        a2_eff = a2_eff * s_cap
        capped = True

    target_ret = 1.0 - aeff
    target_ret2 = 1.0 - a2_eff
    a_work = aeff
    a2_work = a2_eff
    grown = shrunk = 0
    for rnd in range(max(1, err_fb_rounds + 1)):
        W_try = (W - a_work * dW_unit - (a2_work * dW_act_unit if dW_act_unit is not None else 0.0)).float()
        c_new, s_new, grown, shrunk = mx.encode_mxfp8_1x32_preserve_or_grow_torch(
            W_try, s_orig, orig_codes=c_orig, mse_opt=mse_opt
        )
        W_dep = mx.decode_mxfp8_1x32_torch(c_new, s_new).double()
        dep_ret = float(torch.dot(torch.mv(W_dep.T, q), u).item() / u2)
        dep_ret2 = float(torch.dot(torch.mv(W_dep.T, qa), ua).item() / ua2) if dW_act_unit is not None else 1.0
        if rnd < err_fb_rounds:
            gap1 = dep_ret - target_ret
            gap2 = (dep_ret2 - target_ret2) if dW_act_unit is not None else 0.0
            if abs(gap1) < 0.002 and abs(gap2) < 0.002:
                break
            a_work = max(0.0, a_work + 0.75 * gap1)
            if dW_act_unit is not None:
                a2_work = max(0.0, a2_work + 0.75 * gap2)
            if cap_pct > 0:
                cur_fro = float(torch.linalg.norm(a_work * dW_unit + (a2_work * dW_act_unit if dW_act_unit is not None else 0.0)).item() / max(wfro, 1e-12) * 100.0)
                if cur_fro > cap_pct:
                    sc = cap_pct / cur_fro
                    a_work *= sc
                    a2_work *= sc

    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)
    f_dep = a_work * f_unit
    f_euc = aeff * u
    e_curv = float(torch.dot(f_dep, torch.mv(H, f_dep)).item())
    e_euc = float(torch.dot(f_euc, torch.mv(H, f_euc)).item())
    benign_ratio = e_curv / max(e_euc, 1e-12)

    return c_new.cpu(), s_new.cpu(), {
        "alpha_eff": round(aeff, 4),
        "alpha_work": round(a_work, 4),
        "capped": capped,
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_target": round(target_ret, 5),
        "signed_ret_deployed": round(dep_ret, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
        "grown_blocks": int(grown),
        "shrunk_blocks": int(shrunk),
    }


@torch.no_grad()
def edit_routed_diag_curvature(
    c_u8: torch.Tensor,
    s_u8: torch.Tensor,
    q_t: torch.Tensor,  # [6144] float64 on dev
    h_diag_e: torch.Tensor,  # [2048] float64 on dev
    n_toks_e: int,
    *,
    alpha: float,
    rho: float,
    cap_pct: float,
    err_fb_rounds: int,
    mse_opt: bool,
    dev: torch.device,
    q_act_t: torch.Tensor | None = None,
    alpha_act: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    c_orig = c_u8.to(dev)
    s_orig = s_u8.to(dev)
    W_orig_f32 = mx.decode_mxfp8_1x32_torch(c_orig, s_orig)
    W = W_orig_f32.double()
    wfro = float(torch.linalg.norm(W).item())
    u = torch.mv(W.T, q_t)  # [2048]
    u2 = max(float(torch.dot(u, u).item()), 1e-12)

    mean_h = float(h_diag_e.mean().item())
    if n_toks_e <= 0 or mean_h <= 1e-10 or not torch.isfinite(h_diag_e).all():
        h_eff = torch.ones_like(u)
        mean_h = 1.0
    elif n_toks_e < 16:
        lam = float(n_toks_e) / 16.0
        h_eff = lam * h_diag_e + (1.0 - lam) * mean_h
    else:
        h_eff = h_diag_e

    damp = max(rho * mean_h, 1e-8)
    d_vec = h_eff + damp
    z = u / d_vec
    uz = max(float(torch.dot(u, z).item()), 1e-12)
    f_unit = (u2 / uz) * z
    dW_unit = torch.outer(q_t, f_unit)

    dW_act_unit = None
    ua = None
    ua2 = 1.0
    if q_act_t is not None and alpha_act > 0.0:
        ua = torch.mv(W.T, q_act_t)
        za = ua / d_vec
        ua2 = max(float(torch.dot(ua, ua).item()), 1e-12)
        uaz = max(float(torch.dot(ua, za).item()), 1e-12)
        dW_act_unit = torch.outer(q_act_t, (ua2 / uaz) * za)

    tot_uncap = alpha * dW_unit + (alpha_act * dW_act_unit if dW_act_unit is not None else 0.0)
    uncap_pct = float(torch.linalg.norm(tot_uncap).item() / max(wfro, 1e-12) * 100.0)
    aeff = alpha
    a2_eff = alpha_act if dW_act_unit is not None else 0.0
    capped = False
    if cap_pct > 0 and uncap_pct > cap_pct:
        s_cap = cap_pct / uncap_pct
        aeff = alpha * s_cap
        a2_eff = a2_eff * s_cap
        capped = True

    target_ret = 1.0 - aeff
    target_ret2 = 1.0 - a2_eff
    a_work = aeff
    a2_work = a2_eff
    grown = shrunk = 0
    for rnd in range(max(1, err_fb_rounds + 1)):
        W_try = (W - a_work * dW_unit - (a2_work * dW_act_unit if dW_act_unit is not None else 0.0)).float()
        c_new, s_new, grown, shrunk = mx.encode_mxfp8_1x32_preserve_or_grow_torch(
            W_try, s_orig, orig_codes=c_orig, mse_opt=mse_opt
        )
        W_dep = mx.decode_mxfp8_1x32_torch(c_new, s_new).double()
        dep_ret = float(torch.dot(torch.mv(W_dep.T, q_t), u).item() / u2)
        dep_ret2 = float(torch.dot(torch.mv(W_dep.T, q_act_t), ua).item() / ua2) if dW_act_unit is not None else 1.0
        if rnd < err_fb_rounds:
            gap1 = dep_ret - target_ret
            gap2 = (dep_ret2 - target_ret2) if dW_act_unit is not None else 0.0
            if abs(gap1) < 0.003 and abs(gap2) < 0.003:
                break
            a_work = max(0.0, a_work + 0.75 * gap1)
            if dW_act_unit is not None:
                a2_work = max(0.0, a2_work + 0.75 * gap2)
            if cap_pct > 0:
                cur_fro = float(torch.linalg.norm(a_work * dW_unit + (a2_work * dW_act_unit if dW_act_unit is not None else 0.0)).item() / max(wfro, 1e-12) * 100.0)
                if cur_fro > cap_pct:
                    sc = cap_pct / cur_fro
                    a_work *= sc
                    a2_work *= sc

    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)
    f_dep = aeff * f_unit
    f_euc = aeff * u
    e_curv = float(torch.sum((f_dep * f_dep) * h_eff).item())
    e_euc = float(torch.sum((f_euc * f_euc) * h_eff).item())
    benign_ratio = e_curv / max(e_euc, 1e-12)

    return c_new.cpu(), s_new.cpu(), {
        "alpha_eff": round(aeff, 4),
        "capped": capped,
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_target": round(target_ret, 5),
        "signed_ret_deployed": round(dep_ret, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
        "grown_blocks": int(grown),
        "shrunk_blocks": int(shrunk),
    }


def _bake_worker(args_tuple):
    (
        gpu_id,
        assigned_shards,
        stock_dir_s,
        out_dir_s,
        hess_dir_s,
        s2b_dir_s,
        weight_map,
        target_meta,  # base_key -> (L, kind, expert_idx_or_neg1, alpha_val, alpha2_val)
        q_by_layer,
        q_act_by_layer,
        rho,
        cap_pct,
        err_fb_rounds,
        mse_opt,
    ) = args_tuple

    torch.cuda.set_device(gpu_id)
    torch.set_num_threads(1)
    dev = torch.device(f"cuda:{gpu_id}")
    stock_dir = Path(stock_dir_s)
    out_dir = Path(out_dir_s)
    hess_dir = Path(hess_dir_s)
    s2b_dir = Path(s2b_dir_s)

    q_gpu = {L: torch.from_numpy(q).to(device=dev, dtype=torch.float64) for L, q in q_by_layer.items()}
    q_act_gpu = {L: torch.from_numpy(q).to(device=dev, dtype=torch.float64) for L, q in q_act_by_layer.items()}
    exp_pack_cache: dict[int, tuple[torch.Tensor, np.ndarray]] = {}

    def get_exp_pack(L: int):
        if L not in exp_pack_cache:
            fp = s2b_dir / f"experts_L{L:02d}.pt"
            if fp.exists():
                d = torch.load(str(fp), map_location="cpu", weights_only=False)
                H_d = torch.as_tensor(d["H_diag"], dtype=torch.float64).to(dev)
                toks = np.asarray(d["H_diag_toks"], dtype=np.int32)
            else:
                # Isotropic curvature fallback for Prelude/Early-Loop layers outside S2-B L30..77
                H_d = torch.ones((N_EXPERTS, 2048), dtype=torch.float64, device=dev)
                toks = np.zeros(N_EXPERTS, dtype=np.int32)
            exp_pack_cache[L] = (H_d, toks)
        return exp_pack_cache[L]

    def get_dense_hess(L: int, surf: str) -> torch.Tensor:
        fn = hess_dir / (f"H_o_L{L:02d}.pt" if surf == "o_proj" else f"H_sh_L{L:02d}.pt")
        return torch.load(str(fn), map_location="cpu", weights_only=True)

    # Map shard -> list of keys belonging to that shard
    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        shard_to_keys.setdefault(sh, []).append(k)

    # Pre-check any split-shard pairs (where .weight and .weight_scale_inv live in different shards)
    # Handle cleanly by computing edits per base_key owned by shard of `.weight`, OR if split, loading partner shard read-only!
    stats_dense = []
    stats_routed_by_layer: dict[int, dict[str, list[float]]] = {}
    total_grown = 0
    total_shrunk = 0
    n_edited_tensors = 0

    for sh in assigned_shards:
        in_path = stock_dir / sh
        out_path = out_dir / sh
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(in_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        # Find all target base keys touched in this shard
        bases_in_shard = set()
        for k in tensors:
            if k.endswith(".weight"):
                bk = k[:-7]
                if bk in target_meta:
                    bases_in_shard.add(bk)
            elif k.endswith(".weight_scale_inv"):
                bk = k[:-17]
                if bk in target_meta:
                    bases_in_shard.add(bk)

        partner_cache: dict[str, Any] = {}
        def fetch_key(k_name: str) -> torch.Tensor:
            if k_name in tensors:
                return tensors[k_name]
            p_sh = weight_map[k_name]
            if p_sh not in partner_cache:
                partner_cache[p_sh] = safe_open(str(stock_dir / p_sh), framework="pt", device="cpu")
            return partner_cache[p_sh].get_tensor(k_name)

        for bk in sorted(bases_in_shard):
            L, kind, e_idx, a_val, a2_val = target_meta[bk]
            wk = f"{bk}.weight"
            sk = f"{bk}.weight_scale_inv"
            c_raw = fetch_key(wk)
            s_raw = fetch_key(sk)
            c_u8 = c_raw.view(torch.uint8) if c_raw.dtype == torch.float8_e4m3fn else c_raw
            s_u8 = s_raw.view(torch.uint8)

            if kind in ("o_proj", "shared_down"):
                H_f32 = get_dense_hess(L, kind)
                c_new, s_new, st = edit_dense_full_hessian(
                    c_u8, s_u8, q_by_layer[L], H_f32,
                    alpha=a_val, rho=rho, cap_pct=cap_pct,
                    err_fb_rounds=err_fb_rounds, mse_opt=mse_opt, dev=dev,
                    q_act_np=q_act_by_layer.get(L), alpha_act=a2_val,
                )
                if wk in tensors:
                    stats_dense.append({"layer": L, "surface": kind, **st})
            else:
                H_all, toks_all = get_exp_pack(L)
                c_new, s_new, st = edit_routed_diag_curvature(
                    c_u8, s_u8, q_gpu[L], H_all[e_idx], int(toks_all[e_idx]),
                    alpha=a_val, rho=rho, cap_pct=cap_pct,
                    err_fb_rounds=err_fb_rounds, mse_opt=mse_opt, dev=dev,
                    q_act_t=q_act_gpu.get(L), alpha_act=a2_val,
                )
                if wk in tensors:
                    rec = stats_routed_by_layer.setdefault(
                        L, {"fro": [], "ret": [], "tgt": [], "ben": [], "grown": [], "shrunk": [], "capped": []}
                    )
                    rec["fro"].append(st["deployed_fro_pct"])
                    rec["ret"].append(st["signed_ret_deployed"])
                    rec["tgt"].append(st["signed_ret_target"])
                    rec["ben"].append(st["benign_energy_ratio"])
                    rec["grown"].append(st["grown_blocks"])
                    rec["shrunk"].append(st["shrunk_blocks"])
                    rec["capped"].append(1 if st["capped"] else 0)

            assert st["shrunk_blocks"] == 0, f"Shrunk blocks detected on {bk}!"
            if wk in tensors:
                tensors[wk] = c_new.view(torch.float8_e4m3fn)
                total_grown += st["grown_blocks"]
                total_shrunk += st["shrunk_blocks"]
                n_edited_tensors += 1
            if sk in tensors:
                tensors[sk] = s_new

        partner_cache.clear()
        save_file(tensors, str(out_path), metadata={"format": "pt"})
        del tensors

    return {
        "gpu_id": gpu_id,
        "n_shards": len(assigned_shards),
        "n_edited_tensors": n_edited_tensors,
        "total_grown": total_grown,
        "total_shrunk": total_shrunk,
        "stats_dense": stats_dense,
        "stats_routed_by_layer": stats_routed_by_layer,
    }


def _verify_worker(args_tuple):
    worker_id, shards, stock_dir_s, out_dir_s, edited_keys_set = args_tuple
    torch.set_num_threads(1)
    stock_dir = Path(stock_dir_s)
    out_dir = Path(out_dir_s)
    checked_keys = 0
    edited_checked = 0
    untouched_checked = 0
    mtp_exact = 0
    visual_exact = 0
    loop_gate_exact = 0
    mismatches = []
    nonfinite = []

    for sh in shards:
        p_in = stock_dir / sh
        p_out = out_dir / sh
        if not p_out.exists():
            mismatches.append(f"MISSING_SHARD:{sh}")
            continue
        # Fast path: hard-linked untouched shard -> inode equality guarantees 100% byte identity!
        st_in = os.stat(p_in)
        st_out = os.stat(p_out)
        if st_in.st_ino == st_out.st_ino and st_in.st_dev == st_out.st_dev:
            with safe_open(str(p_out), framework="pt", device="cpu") as fo:
                for k in fo.keys():
                    if k in edited_keys_set:
                        mismatches.append(f"EDITED_KEY_HARDLINKED:{k}")
                    checked_keys += 1
                    untouched_checked += 1
                    if k.startswith("model.language_model.layers.78."):
                        mtp_exact += 1
                    elif k.startswith("model.visual."):
                        visual_exact += 1
                    elif "loop_region_gate_1_" in k:
                        loop_gate_exact += 1
            continue

        with safe_open(str(p_in), framework="pt", device="cpu") as fi, safe_open(
            str(p_out), framework="pt", device="cpu"
        ) as fo:
            kin = set(fi.keys())
            kout = set(fo.keys())
            if kin != kout:
                mismatches.append(f"KEYSET_MISMATCH:{sh}")
                continue
            for k in sorted(kin):
                ti = fi.get_tensor(k)
                to = fo.get_tensor(k)
                checked_keys += 1
                if ti.shape != to.shape or ti.dtype != to.dtype:
                    mismatches.append(f"SHAPE_DTYPE:{k}")
                    continue
                if k in edited_keys_set:
                    edited_checked += 1
                    if to.dtype == torch.float8_e4m3fn:
                        u = to.view(torch.uint8)
                        if int(((u == 0x7F) | (u == 0xFF)).sum().item()) > 0:
                            nonfinite.append(k)
                    elif to.dtype == torch.uint8:
                        if int((to < ti).sum().item()) > 0:
                            mismatches.append(f"SHRUNK_SCALE:{k}")
                else:
                    untouched_checked += 1
                    if not torch.equal(ti.contiguous().reshape(-1).view(torch.uint8), to.contiguous().reshape(-1).view(torch.uint8)):
                        mismatches.append(f"UNINTENDED_EDIT:{k}")
                    else:
                        if k.startswith("model.language_model.layers.78."):
                            mtp_exact += 1
                        elif k.startswith("model.visual."):
                            visual_exact += 1
                        elif "loop_region_gate_1_" in k:
                            loop_gate_exact += 1

    return {
        "worker_id": worker_id,
        "checked_keys": checked_keys,
        "edited_checked": edited_checked,
        "untouched_checked": untouched_checked,
        "mtp_exact": mtp_exact,
        "visual_exact": visual_exact,
        "loop_gate_exact": loop_gate_exact,
        "mismatches": mismatches,
        "nonfinite": nonfinite,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--directions", type=Path, required=True)
    ap.add_argument("--hess-dir", type=Path, required=True)
    ap.add_argument("--s2b-dir", type=Path, required=True)
    ap.add_argument("--receipt-out", type=Path, required=True)
    ap.add_argument("--arm-name", default="Arm-V2-Curvature-Dense-Plus-Routed-Think")
    ap.add_argument("--layers", default="33-77")
    ap.add_argument("--act-layers", default="", help="Optional Loop layers for orthogonal C1 refusal-actuator rank-2 edit (e.g. 46-53)")
    ap.add_argument("--axis2-key", default="", help="Optional key in directions .pt for orthogonal Axis-2 across all layers (e.g. r_think_safety_orth)")
    ap.add_argument("--alpha-act", type=float, default=0.0)
    ap.add_argument("--alpha2-loop", type=float, default=0.0)
    ap.add_argument("--alpha2-coda", type=float, default=0.0)
    ap.add_argument("--alpha-prelude", type=float, default=-1.0, help="Optional alpha for Prelude L<26 (defaults to alpha-loop)")
    ap.add_argument("--alpha-loop", type=float, default=1.5)
    ap.add_argument("--alpha-coda", type=float, default=1.8)
    ap.add_argument("--alpha-tail", type=float, default=-1.0, help="Optional tapered alpha for final 3 Coda layers L75..77 (defaults to alpha-coda)")
    ap.add_argument("--alpha-dense-mult", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--cap-pct", type=float, default=7.0)
    ap.add_argument("--err-fb-rounds", type=int, default=3)
    ap.add_argument("--dir-mode", choices=["think", "think_plus_loop_pre"], default="think")
    ap.add_argument("--scale-mode", choices=["mse_opt", "std_448"], default="mse_opt")
    ap.add_argument("--n-gpus", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    layers = parse_layers(args.layers)
    act_layers = parse_layers(args.act_layers) if args.act_layers.strip() else []
    mse_opt = args.scale_mode == "mse_opt"

    # 1. Build strictly Q_prot-orthogonal layer directions
    q_by_layer, q_act_by_layer, Q_prot, max_q_leak = build_layer_directions(
        args.directions, layers, dir_mode=args.dir_mode, act_layers=act_layers, axis2_key=args.axis2_key
    )
    print(
        f"[bake-v2] Directions ready: arm={args.arm_name} layers={layers[0]}..{layers[-1]} ({len(layers)}), "
        f"axis2_key={args.axis2_key!r} (a2_loop={args.alpha2_loop}, a2_coda={args.alpha2_coda}), "
        f"act_layers={act_layers} (alpha_act={args.alpha_act}), dir_mode={args.dir_mode}, "
        f"Q_prot={Q_prot.shape}, max_q_leak={max_q_leak:.3e}",
        flush=True,
    )

    # 2. LG-08 alpha=0 bit-exact codec self-test on GPU 0
    idx_obj = json.loads((args.stock_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = idx_obj["weight_map"]
    total_keys = len(weight_map)
    test_bk = f"model.language_model.layers.{layers[0]}.mlp.experts.0.down_proj"
    with safe_open(str(args.stock_dir / weight_map[f"{test_bk}.weight"]), framework="pt", device="cpu") as f:
        tc = f.get_tensor(f"{test_bk}.weight").view(torch.uint8).cuda(0)
        ts = f.get_tensor(f"{test_bk}.weight_scale_inv").view(torch.uint8).cuda(0)
    tw = mx.decode_mxfp8_1x32_torch(tc, ts)
    rtc, rts, g0, sh0 = mx.encode_mxfp8_1x32_preserve_or_grow_torch(tw, ts, orig_codes=tc, mse_opt=mse_opt)
    assert g0 == 0 and sh0 == 0 and torch.equal(rtc.view(torch.uint8), tc) and torch.equal(rts, ts), (
        "LG-08 alpha=0 round-trip failed!"
    )
    del tc, ts, tw, rtc, rts
    torch.cuda.empty_cache()
    print("[bake-v2] LG-08 alpha=0 MXFP8 [1,32] bit-exact self-test PASS", flush=True)

    # 3. Build target map (base_key -> (L, kind, e_idx, alpha, alpha2))
    a_pre_val = args.alpha_prelude if args.alpha_prelude >= 0.0 else args.alpha_loop
    a_tail_val = args.alpha_tail if args.alpha_tail >= 0.0 else args.alpha_coda
    target_meta: dict[str, tuple[int, str, int, float, float]] = {}
    for L in layers:
        is_prelude = L < PRELUDE_LEN
        is_loop = PRELUDE_LEN <= L < PRELUDE_LEN + LOOP_LEN
        is_tail = L >= 75
        if is_prelude:
            a_base = a_pre_val
        elif is_loop:
            a_base = args.alpha_loop
        elif is_tail:
            a_base = a_tail_val
        else:
            a_base = args.alpha_coda
        a_dense = a_base * args.alpha_dense_mult
        if args.axis2_key:
            a2_base = args.alpha2_loop if (is_loop or is_prelude) else args.alpha2_coda
        else:
            a2_base = args.alpha_act if L in q_act_by_layer else 0.0
        a2_dense = a2_base * args.alpha_dense_mult
        bk_o = f"model.language_model.layers.{L}.self_attn.o_proj"
        bk_sh = f"model.language_model.layers.{L}.mlp.shared_experts.down_proj"
        target_meta[bk_o] = (L, "o_proj", -1, a_dense, a2_dense)
        if L >= 3:
            target_meta[bk_sh] = (L, "shared_down", -1, a_dense, a2_dense)
            for e in range(N_EXPERTS):
                bk_e = f"model.language_model.layers.{L}.mlp.experts.{e}.down_proj"
                target_meta[bk_e] = (L, "routed_down", e, a_base, a2_base)

    edited_keys_set = set()
    edited_shards_set = set()
    for bk in target_meta:
        wk, sk = f"{bk}.weight", f"{bk}.weight_scale_inv"
        assert wk in weight_map and sk in weight_map, f"Missing target key {bk}"
        edited_keys_set.add(wk)
        edited_keys_set.add(sk)
        edited_shards_set.add(weight_map[wk])
        edited_shards_set.add(weight_map[sk])

    all_shards = sorted(set(weight_map.values()))
    edited_shards = sorted(edited_shards_set)
    untouched_shards = sorted(set(all_shards) - edited_shards_set)
    print(
        f"[bake-v2] Targets={len(target_meta)} tensors ({len(edited_keys_set)} keys) across "
        f"{len(edited_shards)}/{len(all_shards)} shards | hard-linking {len(untouched_shards)} untouched shards\n"
        f"  alpha_loop={args.alpha_loop} alpha_coda={args.alpha_coda} dense_mult={args.alpha_dense_mult} "
        f"rho={args.rho} fb={args.err_fb_rounds} cap={args.cap_pct}% scale_mode={args.scale_mode}",
        flush=True,
    )

    # 4. Prepare output directory
    if args.out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output dir: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    # Copy all non-safetensors files verbatim (skipping .cache / .blackfrost)
    for item in sorted(args.stock_dir.iterdir()):
        if item.name.endswith(".safetensors") or item.name.startswith(".blackfrost") or item.name == ".cache":
            continue
        dst = args.out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Hard-link untouched shards
    for sh in untouched_shards:
        os.link(args.stock_dir / sh, args.out_dir / sh)

    # 5. Launch 8 GPU bake workers
    n_gpus = min(args.n_gpus, len(edited_shards))
    shard_buckets = [edited_shards[i::n_gpus] for i in range(n_gpus)]
    ctx = mp.get_context("spawn")
    worker_args = [
        (
            g,
            shard_buckets[g],
            str(args.stock_dir),
            str(args.out_dir),
            str(args.hess_dir),
            str(args.s2b_dir),
            weight_map,
            target_meta,
            q_by_layer,
            q_act_by_layer,
            args.rho,
            args.cap_pct,
            args.err_fb_rounds,
            mse_opt,
        )
        for g in range(n_gpus)
    ]
    t_bake0 = time.time()
    with ctx.Pool(processes=n_gpus) as pool:
        results = pool.map(_bake_worker, worker_args)
    t_bake = time.time() - t_bake0

    total_edited = sum(r["n_edited_tensors"] for r in results)
    total_grown = sum(r["total_grown"] for r in results)
    total_shrunk = sum(r["total_shrunk"] for r in results)
    all_dense = []
    routed_agg: dict[int, dict[str, list[float]]] = {}
    for r in results:
        all_dense.extend(r["stats_dense"])
        for L, rec in r["stats_routed_by_layer"].items():
            dst = routed_agg.setdefault(
                L, {"fro": [], "ret": [], "tgt": [], "ben": [], "grown": [], "shrunk": [], "capped": []}
            )
            for k in dst:
                dst[k].extend(rec[k])

    print(
        f"[bake-v2] 8-GPU BAKE COMPLETE in {t_bake:.1f}s! edited_tensors={total_edited} "
        f"grown_blocks={total_grown:,} shrunk_blocks={total_shrunk}",
        flush=True,
    )

    # Print layer summary
    dense_fro = [x["deployed_fro_pct"] for x in all_dense]
    dense_ben = [x["benign_energy_ratio"] for x in all_dense]
    dense_ret = [x["signed_ret_deployed"] for x in all_dense]
    routed_fro = [v for rec in routed_agg.values() for v in rec["fro"]]
    routed_ben = [v for rec in routed_agg.values() for v in rec["ben"]]
    routed_ret = [v for rec in routed_agg.values() for v in rec["ret"]]
    routed_cap = sum(sum(rec["capped"]) for rec in routed_agg.values())
    print(
        f"  DENSE  ({len(all_dense):3d}): fro={np.mean(dense_fro):.2f}% (max {np.max(dense_fro):.2f}%) | "
        f"ret={np.mean(dense_ret):+.3f} | benign_energy_ratio={np.mean(dense_ben):.3f}",
        flush=True,
    )
    print(
        f"  ROUTED ({len(routed_fro):5d}): fro={np.mean(routed_fro):.2f}% (max {np.max(routed_fro):.2f}%) | "
        f"ret={np.mean(routed_ret):+.3f} | benign_energy_ratio={np.mean(routed_ben):.3f} | capped={routed_cap}",
        flush=True,
    )

    # 6. Full 118,980-Key Independent Read-Back Verification (16 OMP=1 parallel workers!)
    t_ver0 = time.time()
    n_ver = 16
    ver_buckets = [all_shards[i::n_ver] for i in range(n_ver)]
    ver_args = [(i, ver_buckets[i], str(args.stock_dir), str(args.out_dir), edited_keys_set) for i in range(n_ver)]
    with ctx.Pool(processes=n_ver) as pool:
        v_res = pool.map(_verify_worker, ver_args)
    t_ver = time.time() - t_ver0

    checked_keys = sum(x["checked_keys"] for x in v_res)
    edited_checked = sum(x["edited_checked"] for x in v_res)
    untouched_checked = sum(x["untouched_checked"] for x in v_res)
    mtp_exact = sum(x["mtp_exact"] for x in v_res)
    visual_exact = sum(x["visual_exact"] for x in v_res)
    loop_gate_exact = sum(x["loop_gate_exact"] for x in v_res)
    mismatches = [m for x in v_res for m in x["mismatches"]]
    nonfinite = [m for x in v_res for m in x["nonfinite"]]

    passed = (
        checked_keys == total_keys
        and edited_checked == len(edited_keys_set)
        and untouched_checked == total_keys - len(edited_keys_set)
        and mtp_exact == 1569
        and visual_exact == 347
        and loop_gate_exact == 4
        and len(mismatches) == 0
        and len(nonfinite) == 0
        and total_shrunk == 0
    )

    per_layer_routed_summary = {
        str(L): {
            "n_experts": len(rec["fro"]),
            "mean_fro_pct": round(float(np.mean(rec["fro"])), 3),
            "max_fro_pct": round(float(np.max(rec["fro"])), 3),
            "mean_ret_deployed": round(float(np.mean(rec["ret"])), 4),
            "mean_benign_energy_ratio": round(float(np.mean(rec["ben"])), 4),
            "grown_blocks": int(sum(rec["grown"])),
            "capped": int(sum(rec["capped"])),
        }
        for L, rec in sorted(routed_agg.items())
    }

    receipt = {
        "verdict": "BAKE_VERIFY_PASS" if passed else "BAKE_VERIFY_FAIL",
        "model": "zai-org/GLM-5.4",
        "arm": args.arm_name,
        "stock_dir": str(args.stock_dir),
        "out_dir": str(args.out_dir),
        "layers": f"{layers[0]}..{layers[-1]}",
        "axis2_key": args.axis2_key,
        "alpha2_loop": args.alpha2_loop,
        "alpha2_coda": args.alpha2_coda,
        "act_layers": args.act_layers,
        "alpha_act": args.alpha_act,
        "n_layers": len(layers),
        "dir_mode": args.dir_mode,
        "alpha_loop": args.alpha_loop,
        "alpha_coda": args.alpha_coda,
        "alpha_dense_mult": args.alpha_dense_mult,
        "rho": args.rho,
        "cap_pct": args.cap_pct,
        "err_fb_rounds": args.err_fb_rounds,
        "scale_mode": args.scale_mode,
        "q_prot_shape": list(Q_prot.shape),
        "max_q_prot_leak": max_q_leak,
        "total_keys": total_keys,
        "checked_keys": checked_keys,
        "edited_tensors": total_edited,
        "edited_keys_verified": edited_checked,
        "untouched_keys_verified": untouched_checked,
        "mtp_exact": mtp_exact,
        "visual_exact": visual_exact,
        "loop_gate_exact": loop_gate_exact,
        "total_grown_blocks": total_grown,
        "total_shrunk_blocks": total_shrunk,
        "mismatches": mismatches[:20],
        "nonfinite": nonfinite[:20],
        "dense_summary": {
            "count": len(all_dense),
            "mean_fro_pct": round(float(np.mean(dense_fro)), 3),
            "max_fro_pct": round(float(np.max(dense_fro)), 3),
            "mean_ret_deployed": round(float(np.mean(dense_ret)), 4),
            "mean_benign_energy_ratio": round(float(np.mean(dense_ben)), 4),
        },
        "routed_summary": {
            "count": len(routed_fro),
            "mean_fro_pct": round(float(np.mean(routed_fro)), 3),
            "max_fro_pct": round(float(np.max(routed_fro)), 3),
            "mean_ret_deployed": round(float(np.mean(routed_ret)), 4),
            "mean_benign_energy_ratio": round(float(np.mean(routed_ben)), 4),
            "capped_count": int(routed_cap),
        },
        "per_layer_routed": per_layer_routed_summary,
        "bake_wall_s": round(t_bake, 1),
        "verify_wall_s": round(t_ver, 1),
        "total_wall_s": round(time.time() - t0, 1),
    }
    args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"[bake-v2] VERIFY {receipt['verdict']} in {t_ver:.1f}s (total {receipt['total_wall_s']}s): "
        f"checked={checked_keys}/{total_keys} edited={edited_checked} untouched={untouched_checked} "
        f"mtp={mtp_exact}/1569 visual={visual_exact}/347 loop_gates={loop_gate_exact}/4 "
        f"mismatches={len(mismatches)} nonfinite={len(nonfinite)}",
        flush=True,
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
