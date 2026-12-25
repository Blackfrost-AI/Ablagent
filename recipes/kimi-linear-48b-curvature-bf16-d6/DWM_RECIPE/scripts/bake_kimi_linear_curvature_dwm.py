#!/usr/bin/env python3
"""Pristine-origin S3 BF16 Curvature-Weighted DWM Baker for
moonshotai/Kimi-Linear-48B-A3B-Instruct.

Enforces every ablagent-layer-geometry-gate (LG-01..LG-09) & ablagent-dwm-measurements invariant:
  1. Reads exclusively from immutable Stock checkpoint (./models/Kimi-Linear-48B-A3B-Instruct-Stock).
  2. Never stacks on derived weights; asserts exact alpha=0 round-trip bit-identity on first target tensor.
  3. Applies exact FP64 Tikhonov-damped Curvature-Weighted DWM (norm_restore='none') to:
       - self_attn.o_proj.weight         (exact full FP64 H_o [4096, 4096])
       - block_sparse_moe.shared_experts.down_proj.weight (exact full FP64 H_sh [1024, 1024])
       - block_sparse_moe.experts.{0..255}.w2.weight      (exact per-expert diagonal H_routed_diag [1024] + min_tokens shrinkage)
     using either rank-1 (r_think) or dual-boundary rank-2 (orth([r_think, r_native])) orthogonal to FP64 Q_prot.
  4. Copies every untouched tensor verbatim and verifies 100% byte-exact SHA-256 identity on ALL untouched keys
     and exact key-count parity (20,493 / 20,493 keys) across all 20 safetensors shards.
  5. Writes BAKE-RECEIPT.json with full per-layer geometry, Frobenius distortion, signed retention,
     benign curvature energy reduction, and shard SHA-256 hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dwm_curvature_lib import apply_curvature_dwm_matrix, orth_basis, sha256_tensor_bytes

FULL_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 26}
NUM_EXPERTS = 256
MOE_INTER = 1024


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def apply_routed_single_expert(
    W_src: torch.Tensor,
    Q_t: torch.Tensor,
    hd_row: torch.Tensor,
    n_tok: int,
    alpha: float,
    rho: float,
    cap_pct: float = 7.5,
    min_tokens: int = 16,
    device: str = "cuda:0",
) -> tuple[torch.Tensor, dict]:
    if alpha == 0.0:
        return W_src.clone().cpu(), {
            "alpha_eff": 0.0,
            "capped": False,
            "deployed_fro_pct": 0.0,
            "benign_energy_ratio": 1.0,
        }
    dev = torch.device(device)
    W = W_src.to(device=dev, dtype=torch.float64)
    wfro = float(torch.linalg.norm(W).item())
    U = W.T @ Q_t  # [1024, r]
    r = Q_t.shape[1]
    if n_tok >= min_tokens:
        hd = hd_row.to(device=dev, dtype=torch.float64)
        damp = max(rho * float(hd.mean().item()), 1e-8)
        inv_d = 1.0 / (hd + damp)
    else:
        inv_d = torch.ones(MOE_INTER, dtype=torch.float64, device=dev)
        hd = torch.ones(MOE_INTER, dtype=torch.float64, device=dev)

    Z = inv_d.unsqueeze(1) * U
    if r == 1:
        num = float((U[:, 0] * U[:, 0]).sum().item())
        den = float((U[:, 0] * Z[:, 0]).sum().item())
        F_unit = (num / max(den, 1e-12)) * Z.T
    else:
        UtU = U.T @ U
        UtZ = U.T @ Z
        M = torch.linalg.solve(UtZ.T, UtU.T).T
        F_unit = M @ Z.T
    dW_unit = Q_t @ F_unit
    uncap_pct = float(alpha * torch.linalg.norm(dW_unit).item() / max(wfro, 1e-12) * 100.0)
    capped = False
    aeff = float(alpha)
    if cap_pct > 0 and uncap_pct > cap_pct:
        aeff = float(alpha) * (cap_pct / uncap_pct)
        capped = True
    W_new = (W - aeff * dW_unit).to(dtype=W_src.dtype)
    dep_fro = float(torch.linalg.norm(W_new.double() - W).item() / max(wfro, 1e-12) * 100.0)
    F_dep = aeff * F_unit
    F_euc = aeff * U.T
    e_curv = float(((F_dep ** 2) * hd.unsqueeze(0)).sum().item())
    e_euc = float(((F_euc ** 2) * hd.unsqueeze(0)).sum().item())
    return W_new.cpu(), {
        "alpha_eff": round(aeff, 4),
        "capped": capped,
        "deployed_fro_pct": round(dep_fro, 4),
        "benign_energy_ratio": round(e_curv / max(e_euc, 1e-12), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../models/Kimi-Linear-48B-A3B-Instruct-Stock")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--banks-dir", default="./work/banks")
    ap.add_argument("--bank-npz", default="", help="Optional bundled FP64 .npz direction bank (overrides .npy files in --banks-dir)")
    ap.add_argument("--hessians-pt", default="", help="Optional path to kimi_linear_benign_hessians.pt (defaults to <banks-dir>/kimi_linear_benign_hessians.pt)")
    ap.add_argument("--basis", default="dual", choices=["think", "native", "dual"])
    ap.add_argument("--l-start", type=int, default=5)
    ap.add_argument("--l-end", type=int, default=26)
    ap.add_argument("--a-o", type=float, default=1.25)
    ap.add_argument("--a-sh", type=float, default=1.25)
    ap.add_argument("--a-r", type=float, default=1.25)
    ap.add_argument("--rho", type=float, default=10.0)
    ap.add_argument("--cap-global", type=float, default=7.0)
    ap.add_argument("--cap-local", type=float, default=7.5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--arm-name", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    src = Path(args.src)
    dst = Path(args.dst)
    banks = Path(args.banks_dir)
    assert src.resolve() != dst.resolve(), "NEVER overwrite immutable Stock checkpoint!"
    dst.mkdir(parents=True, exist_ok=True)

    if args.bank_npz:
        with np.load(args.bank_npz, allow_pickle=False) as z:
            r_think = z["r_X_orth"].astype(np.float64)
            r_native = z["r_X_native_orth"].astype(np.float64)
            Q_prot = z["Q_prot"].astype(np.float64)
    else:
        r_think = np.load(banks / "r_X_orth.npy")
        r_native = np.load(banks / "r_X_native_orth.npy")
        Q_prot = np.load(banks / "Q_prot.npy")
    hess_path = Path(args.hessians_pt) if args.hessians_pt else (banks / "kimi_linear_benign_hessians.pt")
    hess = torch.load(hess_path, map_location="cpu", weights_only=True)
    H_o = hess["H_o"]
    H_sh = hess["H_sh"]
    H_routed_diag = hess["H_routed_diag"]
    N_routed = hess["N_routed"]

    target_layers = set(range(args.l_start, args.l_end + 1))
    dev = torch.device(args.device)

    # Prebuild orthonormal Q_L on CPU/GPU per target layer + verify Q_prot orthogonality < 1e-12
    Q_by_layer_np: dict[int, np.ndarray] = {}
    Q_by_layer_t: dict[int, torch.Tensor] = {}
    max_prot_cos = 0.0
    for l in sorted(target_layers):
        if args.basis == "dual":
            Q = orth_basis([r_think[l], r_native[l]], Q_prot)
        elif args.basis == "think":
            Q = orth_basis([r_think[l]], Q_prot)
        else:
            Q = orth_basis([r_native[l]], Q_prot)
        pc = float(np.max(np.abs(Q_prot.T @ Q)))
        max_prot_cos = max(max_prot_cos, pc)
        assert pc < 1e-10, f"Q_prot orthogonality violated at L{l}: {pc}"
        Q_by_layer_np[l] = Q
        Q_by_layer_t[l] = torch.from_numpy(Q).to(device=dev, dtype=torch.float64)

    print(
        f"[bake] arm={args.arm_name} basis={args.basis} layers=L{args.l_start}..L{args.l_end} ({len(target_layers)} layers) "
        f"a_o={args.a_o} a_sh={args.a_sh} a_r={args.a_r} rho={args.rho} max_Qprot_cos={max_prot_cos:.2e}",
        flush=True,
    )

    # Copy all non-safetensors metadata/code/tokenizer/license files verbatim from Stock
    copied_meta = []
    for item in sorted(src.iterdir()):
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, dst / item.name)
            copied_meta.append(item.name)

    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wmap: dict[str, str] = idx["weight_map"]
    shards = sorted(set(wmap.values()))
    total_keys_expected = len(wmap)

    alpha0_checked = False
    total_keys_written = 0
    total_keys_edited = 0
    total_keys_untouched_verified = 0
    layer_telemetry: dict[int, dict] = {
        l: {"kind": "MLA" if l in FULL_ATTN_LAYERS else "KDA", "routed_fros": [], "routed_eratios": [], "routed_capped": 0}
        for l in sorted(target_layers)
    }
    shard_hashes = {}

    for si, sh in enumerate(shards, 1):
        t_sh = time.perf_counter()
        out_tensors: dict[str, torch.Tensor] = {}
        untouched_src_hashes: dict[str, str] = {}
        with safe_open(str(src / sh), framework="pt", device="cpu") as f:
            meta_hdr = f.metadata()
            keys = list(f.keys())
            for k in keys:
                t = f.get_tensor(k)
                edited = False
                if k.startswith("model.layers."):
                    parts = k.split(".")
                    l = int(parts[2])
                    if l in target_layers:
                        rest = ".".join(parts[3:])
                        if rest == "self_attn.o_proj.weight" and args.a_o > 0:
                            if not alpha0_checked:
                                W0, _ = apply_curvature_dwm_matrix(
                                    t, Q_by_layer_np[l], H_o[l], alpha=0.0, rho=args.rho, device=args.device
                                )
                                assert torch.equal(t, W0), "LG-08 alpha=0 round-trip bit-identity FAILED!"
                                alpha0_checked = True
                            cap = args.cap_global if l in FULL_ATTN_LAYERS else args.cap_local
                            W_new, st = apply_curvature_dwm_matrix(
                                t, Q_by_layer_np[l], H_o[l], alpha=args.a_o, rho=args.rho,
                                cap_pct=cap, norm_restore="none", device=args.device
                            )
                            out_tensors[k] = W_new
                            layer_telemetry[l]["o_proj"] = st
                            edited = True
                        elif rest == "block_sparse_moe.shared_experts.down_proj.weight" and l >= 1 and args.a_sh > 0:
                            W_new, st = apply_curvature_dwm_matrix(
                                t, Q_by_layer_np[l], H_sh[l - 1], alpha=args.a_sh, rho=args.rho,
                                cap_pct=args.cap_local, norm_restore="none", device=args.device
                            )
                            out_tensors[k] = W_new
                            layer_telemetry[l]["sh_down"] = st
                            edited = True
                        elif rest.startswith("block_sparse_moe.experts.") and rest.endswith(".w2.weight") and l >= 1 and args.a_r > 0:
                            eid = int(parts[5])
                            W_new, st = apply_routed_single_expert(
                                t, Q_by_layer_t[l], H_routed_diag[l, eid], int(N_routed[l, eid].item()),
                                alpha=args.a_r, rho=args.rho, cap_pct=args.cap_local, device=args.device
                            )
                            out_tensors[k] = W_new
                            layer_telemetry[l]["routed_fros"].append(st["deployed_fro_pct"])
                            layer_telemetry[l]["routed_eratios"].append(st["benign_energy_ratio"])
                            if st["capped"]:
                                layer_telemetry[l]["routed_capped"] += 1
                            edited = True

                if edited:
                    total_keys_edited += 1
                else:
                    untouched_src_hashes[k] = sha256_tensor_bytes(t)
                    out_tensors[k] = t

        dst_sh = dst / sh
        save_file(out_tensors, str(dst_sh), metadata=meta_hdr or {"format": "pt"})

        # Verify written shard: exact keys, finite values, byte-exact untouched tensors
        with safe_open(str(dst_sh), framework="pt", device="cpu") as vf:
            vkeys = list(vf.keys())
            assert set(vkeys) == set(out_tensors.keys()), f"Shard {sh} key mismatch!"
            for k in vkeys:
                vt = vf.get_tensor(k)
                if k in untouched_src_hashes:
                    assert sha256_tensor_bytes(vt) == untouched_src_hashes[k], f"Untouched tensor mutated: {k}!"
                    total_keys_untouched_verified += 1
                else:
                    assert torch.isfinite(vt.float()).all(), f"Non-finite value in edited tensor: {k}!"
        total_keys_written += len(out_tensors)
        shard_hashes[sh] = sha256_file(dst_sh)
        print(
            f"  [bake] shard {si:02d}/{len(shards)} {sh}: keys={len(out_tensors)} "
            f"edited_cum={total_keys_edited} untouched_ok={total_keys_untouched_verified} ({time.perf_counter()-t_sh:.1f}s)",
            flush=True,
        )

    assert total_keys_written == total_keys_expected, f"Key count mismatch: {total_keys_written} != {total_keys_expected}"
    assert alpha0_checked, "alpha=0 bit-identity check never ran!"

    # Compact per-layer telemetry summary
    summary_layers = {}
    for l, d in sorted(layer_telemetry.items()):
        rf = d.pop("routed_fros")
        re_ = d.pop("routed_eratios")
        if rf:
            d["routed_summary"] = {
                "n_experts": len(rf),
                "n_capped": d.pop("routed_capped"),
                "mean_fro_pct": round(float(np.mean(rf)), 4),
                "max_fro_pct": round(float(np.max(rf)), 4),
                "mean_benign_energy_ratio": round(float(np.mean(re_)), 5),
            }
        else:
            d.pop("routed_capped", None)
        summary_layers[str(l)] = d

    receipt = {
        "schema": "ablagent-bake-receipt/1.0",
        "arm_name": args.arm_name,
        "source_checkpoint": str(src),
        "output_checkpoint": str(dst),
        "method": "Curvature-Weighted DWM (LG-09, exact FP64 Tikhonov-damped input Hessian, norm_restore=none)",
        "basis": args.basis,
        "layer_band": [args.l_start, args.l_end],
        "alpha": {"o_proj": args.a_o, "shared_down": args.a_sh, "routed_w2": args.a_r},
        "rho": args.rho,
        "caps_pct": {"global_mla": args.cap_global, "local_kda_and_mlp": args.cap_local},
        "max_q_prot_cos": max_prot_cos,
        "alpha0_roundtrip_bit_identical": alpha0_checked,
        "total_keys_expected": total_keys_expected,
        "total_keys_written": total_keys_written,
        "total_keys_edited": total_keys_edited,
        "total_keys_untouched_byte_verified": total_keys_untouched_verified,
        "copied_metadata_files": copied_meta,
        "shard_sha256": shard_hashes,
        "wall_s": round(time.perf_counter() - t0, 1),
        "per_layer_telemetry": summary_layers,
    }
    rec_path = dst / "BAKE-RECEIPT.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"\n[bake] VERIFIED PASS: {total_keys_written}/{total_keys_expected} keys "
        f"({total_keys_edited} edited, {total_keys_untouched_verified} untouched byte-identical) in {receipt['wall_s']}s -> {rec_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
