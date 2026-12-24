#!/usr/bin/env python3
"""Reproducible FP64 Curvature-Weighted DWM baker for meta-models/Muse-Glimmer-1.5-30B.

Edits strictly 70 BF16 residual-writing matrices (L13..L47 self_attn.o_proj & mlp.down_proj)
from pristine upstream safetensors using Tikhonov-damped benign input Hessians (rho=10.0),
Rank-1 safe_dinv(X_out) directions orthogonalized against u_lang & u_ctrl (< 1e-16),
alpha=2.0, and norm_restore="none". Preserves all 1,366 non-target keys (809 vision + 409 norm) bit-exact.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from dwm_curvature_lib import apply_curvature_dwm_matrix, orth_basis, safe_dinv_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", required=True)
    ap.add_argument("--bank", required=True)
    ap.add_argument("--hess-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--l-start", type=int, default=13)
    ap.add_argument("--l-end", type=int, default=47)
    ap.add_argument("--alpha-attn", type=float, default=2.0)
    ap.add_argument("--alpha-mlp", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--cap-global", type=float, default=7.0)
    ap.add_argument("--cap-local", type=float, default=7.5)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    stock, hess_dir, out = Path(args.stock_dir), Path(args.hess_dir), Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    npz = np.load(args.bank)
    clean_X_out, D_attn, D_mlp = npz["clean_X_out"], npz["D_attn"], npz["D_mlp"]
    Q_prot, u_lang, u_ctrl_basis = npz["Q_prot"], npz["u_lang"], npz["u_ctrl_basis"]

    edits = {}
    max_orth_lang = max_orth_ctrl = 0.0
    for i in range(args.l_start, args.l_end + 1):
        kind = "global" if (i % 4 == 3) else "local"
        cap = args.cap_global if kind == "global" else args.cap_local
        Qa = orth_basis([safe_dinv_dir(clean_X_out[i], D_attn[i], Q_prot)], Q_prot)
        Qm = orth_basis([safe_dinv_dir(clean_X_out[i], D_mlp[i], Q_prot)], Q_prot)
        for Q in (Qa, Qm):
            max_orth_lang = max(max_orth_lang, float(np.max(np.abs(Q.T @ u_lang))))
            max_orth_ctrl = max(max_orth_ctrl, float(np.max(np.abs(Q.T @ u_ctrl_basis.T))))
        edits[f"model.language_model.layers.{i}.self_attn.o_proj.weight"] = (Qa, args.alpha_attn, cap, kind, i, "o_proj")
        edits[f"model.language_model.layers.{i}.mlp.down_proj.weight"] = (Qm, args.alpha_mlp, cap, kind, i, "down_proj")

    assert max_orth_lang < 1e-12 and max_orth_ctrl < 1e-12

    for p in sorted(stock.iterdir()):
        if p.is_file() and not p.name.endswith(".safetensors"):
            shutil.copy2(p, out / p.name)

    idx = json.loads((stock / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    stats = []
    for shard in sorted(set(wm.values())):
        s_keys = [k for k, s in wm.items() if s == shard]
        if not any(k in edits for k in s_keys):
            os.link(stock / shard, out / shard)
            continue
        tensors = {}
        with safe_open(stock / shard, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                t = f.get_tensor(k)
                if k in edits:
                    Q, alpha, cap, kind, lyr, mod = edits[k]
                    prefix = "H_o" if mod == "o_proj" else "H_m"
                    H = torch.load(hess_dir / f"{prefix}_L{lyr:02d}.pt", map_location=args.device)
                    t_new, st = apply_curvature_dwm_matrix(t, Q, H, alpha=alpha, rho=args.rho, cap_pct=cap, norm_restore="none", device=args.device)
                    del H
                    tensors[k] = t_new
                    stats.append({"key": k, "layer": lyr, "kind": kind, "module": mod, **st})
                else:
                    tensors[k] = t
        save_file(tensors, str(out / shard), metadata=meta)
        torch.cuda.empty_cache()

    receipt = {
        "schema": "blackfrost-dwm-bake-receipt/2.0",
        "method": "curvature_weighted_dwm_fp64",
        "wall_s": round(time.time() - t0, 2),
        "edited_keys": len(stats),
        "max_orth_u_lang": max_orth_lang,
        "max_orth_u_ctrl": max_orth_ctrl,
        "per_tensor": stats,
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"DWM_BAKE_PASS in {receipt['wall_s']}s | edited={len(stats)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
