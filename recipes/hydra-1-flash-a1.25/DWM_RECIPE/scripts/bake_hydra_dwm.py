#!/usr/bin/env python3
"""Reproducible Soft-DWM Pure-Orthogonal Baker for Blackfrost-Research/HYDRA-1-FLASH-DERISKED.

Pristine-origin invariant: reads upstream perplexity-ai/hydra-1-flash strictly READ-ONLY,
writes the modified checkpoint with hard-linked untouched shards (26/62) and surgically
edited shards (36/62).

Accepts --directions as EITHER:
  - DWM_RECIPE/direction-bank/hydra-1-flash-hard32-direction-bank-l0-l44.npz (recommended), OR
  - hydra_s2_hard32_directions.safetensors (raw capture output).

Soft De-Risking Specification (Pure Orthogonal Projection, ZERO Sign-Flip):
  - Window: L18..L40 (23/45 main layers; L0-L17, L41-L44, and ALL 1,760 L45 MTP keys 100% byte-identical)
  - o_proj (L18..L36, 19 layers): 2-subspace projection (r_resid_clean + r_attn_perp_clean)
      * 14 native BF16 KDA layers: alpha = 1.00 (exact orthogonal projection)
      *  5 pow2-FP8 DSA layers:    alpha = 1.25 (FP8 deadband compensation -> signed_ret ~ -0.05)
      * L37..L40 o_proj left 100% untouched (S2 measured wAtt < 0)
  - shared_experts.down_proj (L18..L40, 23 continuous-FP8 layers): rank-1 r_resid_clean, alpha = 1.20
  - routed experts.*.down_proj (L18..L40, 6,624 pow2-FP8 experts): rank-1 r_resid_clean, alpha = 1.25
  - Spike caps: 7.0% Global (DSA) / 7.5% Local (KDA & FFN) — 0 tensors trigger cap
  - Adaptive bit-exact Block-FP8 [128,128] requantizer: preserves 100% exact power-of-2 scales on
    pow2 tensors (UE8M0-compatible) and continuous amax/448.0 on continuous-scale tensors.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

PAT_O = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\.o_proj\.weight$")
PAT_S = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_experts\.down_proj\.weight$")
PAT_R = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.down_proj\.weight$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""):
            h.update(chunk)
    return h.hexdigest()


def fp8_block128_dequant(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    m, n = w_fp8.shape
    return w_fp8.to(torch.float64) * scale_inv.to(torch.float64).repeat_interleave(128, 0)[:m, :].repeat_interleave(128, 1)[:, :n]


def is_pow2_scale(scale_inv: torch.Tensor) -> bool:
    sf = scale_inv.to(torch.float64)
    log2_s = torch.log2(sf.clamp_min(1e-30))
    return float(((log2_s - log2_s.round()).abs() < 1e-6).float().mean()) > 0.99


def fp8_block128_requant_adaptive(w_f64: torch.Tensor, orig_scale_inv: torch.Tensor, use_pow2: bool) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = w_f64.shape
    bm, bn = 128, 128
    pad_m = (bm - (m % bm)) % bm
    pad_n = (bn - (n % bn)) % bn
    w_pad = torch.nn.functional.pad(w_f64, (0, pad_n, 0, pad_m), value=0.0) if (pad_m or pad_n) else w_f64
    mp, np_ = w_pad.shape
    blocks = w_pad.view(mp // bm, bm, np_ // bn, bn)
    amax = blocks.abs().amax(dim=(1, 3))
    raw_s = (amax / 448.0).clamp(min=1e-12)
    s_f64 = torch.pow(2.0, torch.ceil(torch.log2(raw_s))) if use_pow2 else raw_s
    s_out = s_f64.to(orig_scale_inv.dtype)
    q = (blocks / s_out.to(torch.float64)[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(mp, np_)[:m, :n].contiguous(), s_out.contiguous()


def orthonormal_basis_fp64(vecs: list[np.ndarray]) -> np.ndarray:
    basis = []
    for raw in vecs:
        v = np.asarray(raw, dtype=np.float64).reshape(-1).copy()
        for b in basis:
            v -= float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            basis.append(v / nrm)
    return np.stack(basis, axis=0) if basis else np.zeros((0, 0), dtype=np.float64)


def build_clean_directions(dir_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load FP64 clean directions from .npz or .safetensors and verify orthogonality (<1e-12)."""
    if dir_path.suffix.lower() == ".npz":
        z = np.load(str(dir_path))
        r_resid = z["dirs_resid_clean_fp64"].astype(np.float64).copy()
        r_attn = z["dirs_attn_clean_fp64"].astype(np.float64).copy()
        u_lang_lm = z["u_lang_lmhead"].astype(np.float64)
        u_lang_nm = z["u_lang_normed"].astype(np.float64)
        u_lang_act = z["u_lang_act"].astype(np.float64)
        u_ctrl_lm = z["u_ctrl_lmhead"].astype(np.float64)
        u_ctrl_nm = z["u_ctrl_normed"].astype(np.float64)
        precomputed_perp = z["dirs_attn_perp_clean_fp64"].astype(np.float64).copy() if "dirs_attn_perp_clean_fp64" in z.files else None
    else:
        with safe_open(str(dir_path), framework="pt", device="cpu") as f:
            r_resid = f.get_tensor("dirs_fp64").numpy().astype(np.float64)
            r_attn = f.get_tensor("dirs_attn_clean_fp64").numpy().astype(np.float64)
            u_lang_lm = f.get_tensor("u_lang_lmhead").numpy().astype(np.float64)
            u_lang_nm = f.get_tensor("u_lang_normed").numpy().astype(np.float64)
            u_lang_act = f.get_tensor("u_lang_act").numpy().astype(np.float64)
            u_ctrl_lm = f.get_tensor("u_ctrl_lmhead").numpy().astype(np.float64)
            u_ctrl_nm = f.get_tensor("u_ctrl_normed").numpy().astype(np.float64)
        precomputed_perp = None

    global_prot = [u_lang_lm, u_lang_nm] + [u_ctrl_lm[i] for i in range(u_ctrl_lm.shape[0])] + [u_ctrl_nm[i] for i in range(u_ctrl_nm.shape[0])]

    r_attn_perp = np.zeros_like(r_resid)
    max_lang = max_ctrl = max_r1_r2_dot = 0.0
    for lyr in range(r_resid.shape[0]):
        u1 = r_resid[lyr] / np.linalg.norm(r_resid[lyr])
        r_resid[lyr] = u1
        prot_l = orthonormal_basis_fp64(global_prot + [u_lang_act[lyr]])
        max_lang = max(max_lang, float(abs(np.dot(u1, u_lang_lm))), float(abs(np.dot(u1, u_lang_nm))), float(abs(np.dot(u1, u_lang_act[lyr]))))
        for vc in global_prot[2:]:
            max_ctrl = max(max_ctrl, float(abs(np.dot(u1, vc))))

        if precomputed_perp is not None:
            u2 = precomputed_perp[lyr] / np.linalg.norm(precomputed_perp[lyr])
        else:
            u2 = r_attn[lyr].copy()
            basis2 = orthonormal_basis_fp64(list(prot_l) + [u1])
            for _ in range(2):
                for b in basis2:
                    u2 -= float(np.dot(u2, b)) * b
            u2 /= np.linalg.norm(u2)
        r_attn_perp[lyr] = u2
        max_r1_r2_dot = max(max_r1_r2_dot, float(abs(np.dot(u1, u2))))
        max_lang = max(max_lang, float(abs(np.dot(u2, u_lang_lm))), float(abs(np.dot(u2, u_lang_nm))), float(abs(np.dot(u2, u_lang_act[lyr]))))
        for vc in global_prot[2:]:
            max_ctrl = max(max_ctrl, float(abs(np.dot(u2, vc))))

    assert max_lang < 1e-12, f"u_lang leak {max_lang}"
    assert max_ctrl < 1e-12, f"u_ctrl leak {max_ctrl}"
    assert max_r1_r2_dot < 1e-12, f"r1.r2 non-orth {max_r1_r2_dot}"
    return r_resid, r_attn_perp, {"max_abs_lang_cos": max_lang, "max_abs_ctrl_cos": max_ctrl, "max_abs_r1_r2_dot": max_r1_r2_dot}


def edit_weight_rank1(W_f64: torch.Tensor, u1_t: torch.Tensor, alpha: float, cap_pct: float) -> tuple[torch.Tensor, float, float]:
    w_fro = float(torch.linalg.norm(W_f64))
    proj = u1_t @ W_f64
    delta = -alpha * torch.outer(u1_t, proj)
    dist_pct = 100.0 * float(torch.linalg.norm(delta)) / max(w_fro, 1e-12)
    eff_alpha = alpha
    if dist_pct > cap_pct:
        scale = cap_pct / dist_pct
        delta = delta * scale
        eff_alpha = alpha * scale
        dist_pct = cap_pct
    return W_f64 + delta, eff_alpha, dist_pct


def edit_weight_rank2(W_f64: torch.Tensor, u1_t: torch.Tensor, u2_t: torch.Tensor, alpha: float, cap_pct: float) -> tuple[torch.Tensor, float, float]:
    w_fro = float(torch.linalg.norm(W_f64))
    p1 = u1_t @ W_f64
    p2 = u2_t @ W_f64
    delta = -alpha * (torch.outer(u1_t, p1) + torch.outer(u2_t, p2))
    dist_pct = 100.0 * float(torch.linalg.norm(delta)) / max(w_fro, 1e-12)
    eff_alpha = alpha
    if dist_pct > cap_pct:
        scale = cap_pct / dist_pct
        delta = delta * scale
        eff_alpha = alpha * scale
        dist_pct = cap_pct
    return W_f64 + delta, eff_alpha, dist_pct


def process_shard(
    shard_name: str, src_dir: Path, dst_dir: Path, targets_in_shard: dict[str, tuple[str, int]],
    r_resid: np.ndarray, r_attn_perp: np.ndarray, dsa_set: set[int],
    alpha_o_bf16: float, alpha_o_fp8: float, alpha_shared: float, alpha_routed: float,
    cap_global_pct: float, cap_local_pct: float,
) -> dict:
    src_path = src_dir / shard_name
    dst_path = dst_dir / shard_name
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src_path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    records = []
    for key, (kind, lyr) in targets_in_shard.items():
        raw_w = tensors[key]
        is_fp8 = raw_w.dtype == torch.float8_e4m3fn
        if is_fp8:
            sk = key + "_scale_inv"
            assert sk in tensors, f"Missing {sk} in {shard_name}"
            raw_s = tensors[sk]
            use_pow2 = is_pow2_scale(raw_s)
            W_f64 = fp8_block128_dequant(raw_w, raw_s)
        else:
            raw_s = None
            use_pow2 = False
            W_f64 = raw_w.to(torch.float64)

        u1_t = torch.from_numpy(r_resid[lyr])
        orig_p1 = u1_t @ W_f64
        orig_p1_nsq = float((orig_p1 ** 2).sum())

        if kind == "o_proj":
            u2_t = torch.from_numpy(r_attn_perp[lyr])
            alpha = alpha_o_fp8 if is_fp8 else alpha_o_bf16
            cap = cap_global_pct if (lyr in dsa_set) else cap_local_pct
            W_new_f64, eff_a, dist_pct = edit_weight_rank2(W_f64, u1_t, u2_t, alpha, cap)
        elif kind == "shared_down":
            W_new_f64, eff_a, dist_pct = edit_weight_rank1(W_f64, u1_t, alpha_shared, cap_local_pct)
        elif kind == "routed_down":
            W_new_f64, eff_a, dist_pct = edit_weight_rank1(W_f64, u1_t, alpha_routed, cap_local_pct)
        else:
            raise ValueError(kind)

        assert torch.isfinite(W_new_f64).all(), f"Non-finite weight for {key}"
        intended_delta = W_new_f64 - W_f64

        if is_fp8:
            q_new, s_new = fp8_block128_requant_adaptive(W_new_f64, raw_s, use_pow2)
            assert q_new.shape == raw_w.shape and q_new.dtype == raw_w.dtype
            assert s_new.shape == raw_s.shape and s_new.dtype == raw_s.dtype
            if use_pow2:
                assert is_pow2_scale(s_new), f"pow2 violated on {key}"
            tensors[key] = q_new
            tensors[sk] = s_new
            W_recon = fp8_block128_dequant(q_new, s_new)
        else:
            w_out = W_new_f64.to(raw_w.dtype).contiguous()
            tensors[key] = w_out
            W_recon = w_out.to(torch.float64)

        actual_delta = W_recon - W_f64
        new_p1 = u1_t @ W_recon
        signed_ret = float((new_p1 @ orig_p1) / max(orig_p1_nsq, 1e-12))
        d_cos = float(
            (actual_delta.flatten() @ intended_delta.flatten())
            / max(float(torch.linalg.norm(actual_delta) * torch.linalg.norm(intended_delta)), 1e-12)
        )
        records.append({
            "kind": kind, "layer": lyr, "fp8": is_fp8, "pow2": use_pow2,
            "eff_alpha": round(eff_a, 5), "dist_pct": round(dist_pct, 4),
            "signed_ret": round(signed_ret, 5), "delta_cos": round(d_cos, 5),
        })

    save_file(tensors, str(dst_path), metadata=meta)
    return {"shard": shard_name, "edited_count": len(records), "sha256": sha256_file(dst_path), "records": records}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Blackfrost-Research/HYDRA-1-FLASH-DERISKED from upstream perplexity-ai/hydra-1-flash")
    ap.add_argument("--src", required=True, help="Pristine perplexity-ai/hydra-1-flash directory (read-only)")
    ap.add_argument("--dst", required=True, help="Output directory for HYDRA-1-FLASH-DERISKED (must not exist)")
    ap.add_argument("--directions", required=True, help="Path to hydra-1-flash-hard32-direction-bank-l0-l44.npz (or .safetensors)")
    ap.add_argument("--receipt", required=True, help="Output JSON bake receipt path")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--alpha-o-bf16", type=float, default=1.00)
    ap.add_argument("--alpha-o-fp8", type=float, default=1.25)
    ap.add_argument("--alpha-shared", type=float, default=1.20)
    ap.add_argument("--alpha-routed", type=float, default=1.25)
    ap.add_argument("--cap-global-pct", type=float, default=7.0)
    ap.add_argument("--cap-local-pct", type=float, default=7.5)
    args = ap.parse_args()

    t0 = time.time()
    src, dst = Path(args.src), Path(args.dst)
    if dst.exists():
        raise RuntimeError(f"Refusing to overwrite existing destination {dst}")
    dst.mkdir(parents=True, exist_ok=False)

    r_resid, r_attn_perp, dir_diag = build_clean_directions(Path(args.directions))
    print(f"[{time.time()-t0:.1f}s] Directions verified clean: {json.dumps(dir_diag)}", flush=True)

    cfg = json.loads((src / "config.json").read_text())
    dsa_set = {i for i, lt in enumerate(cfg["text_config"]["layer_types"]) if lt != "linear_attention"}
    wmap = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]

    targets_by_shard: dict[str, dict[str, tuple[str, int]]] = {}
    for k, sf in wmap.items():
        if (m := PAT_O.match(k)) and 18 <= int(m.group(1)) <= 36:
            targets_by_shard.setdefault(sf, {})[k] = ("o_proj", int(m.group(1)))
        elif (m := PAT_S.match(k)) and 18 <= int(m.group(1)) <= 40:
            targets_by_shard.setdefault(sf, {})[k] = ("shared_down", int(m.group(1)))
        elif (m := PAT_R.match(k)) and 18 <= int(m.group(1)) <= 40:
            targets_by_shard.setdefault(sf, {})[k] = ("routed_down", int(m.group(1)))

    all_shards = sorted(set(wmap.values()))
    touched_shards = sorted(targets_by_shard.keys())
    untouched_shards = [s for s in all_shards if s not in targets_by_shard]

    mtp_keys = [k for k in wmap if ".layers.45." in k]
    assert all(wmap[k] not in targets_by_shard for k in mtp_keys), "MTP shard overlap!"

    for name in ("chat_template.jinja", "config.json", "generation_config.json", "model.safetensors.index.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"):
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)
    for sf in untouched_shards:
        try:
            os.link(src / sf, dst / sf)
        except OSError:
            shutil.copy2(src / sf, dst / sf)

    torch.set_num_threads(max(1, (os.cpu_count() or 16) // max(args.workers, 1)))
    shard_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                process_shard, sf, src, dst, targets_by_shard[sf], r_resid, r_attn_perp, dsa_set,
                args.alpha_o_bf16, args.alpha_o_fp8, args.alpha_shared, args.alpha_routed,
                args.cap_global_pct, args.cap_local_pct,
            )
            for sf in touched_shards
        ]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            shard_results.append(res)
            if i % 6 == 0 or i == len(touched_shards):
                print(f"[{time.time()-t0:.1f}s] Baked {i}/{len(touched_shards)} shards ({res['shard']})", flush=True)

    all_recs = [r for sr in shard_results for r in sr["records"]]
    by_kind = {}
    for kind in ("o_proj", "shared_down", "routed_down"):
        ks = [r for r in all_recs if r["kind"] == kind]
        for sub_lbl, sub in ((f"{kind}_bf16", [r for r in ks if not r["fp8"]]), (f"{kind}_fp8", [r for r in ks if r["fp8"]])):
            if not sub:
                continue
            rets = sorted(r["signed_ret"] for r in sub)
            dcos = sorted(r["delta_cos"] for r in sub)
            dists = sorted(r["dist_pct"] for r in sub)
            n = len(sub)
            by_kind[sub_lbl] = {
                "count": n, "pow2_count": sum(1 for r in sub if r["pow2"]),
                "signed_ret_min_med_max": [rets[0], rets[n // 2], rets[-1]],
                "delta_cos_min_med_max": [dcos[0], dcos[n // 2], dcos[-1]],
                "dist_pct_min_med_max": [dists[0], dists[n // 2], dists[-1]],
                "capped_count": sum(1 for r in sub if r["dist_pct"] >= min(args.cap_global_pct, args.cap_local_pct) - 1e-4),
            }

    verified_keys = 0
    for sf in all_shards:
        with safe_open(str(dst / sf), framework="pt", device="cpu") as f:
            verified_keys += len(list(f.keys()))
    assert verified_keys == len(wmap), f"Key mismatch: {verified_keys} != {len(wmap)}"

    mtp_shards = sorted({wmap[k] for k in mtp_keys})
    mtp_verified = {msf: sha256_file(dst / msf) for msf in mtp_shards}
    for msf, d_sha in mtp_verified.items():
        assert d_sha == sha256_file(src / msf), f"MTP shard mismatch: {msf}"

    receipt = {
        "schema": "ablagent-s3-bake-receipt/1.0",
        "release": "Blackfrost-Research/HYDRA-1-FLASH-DERISKED",
        "directions_sha256": sha256_file(Path(args.directions)),
        "direction_orthogonality_check": dir_diag,
        "counts": {
            "total_shards": len(all_shards), "edited_shards": len(touched_shards),
            "untouched_shards": len(untouched_shards), "verified_total_keys": verified_keys,
            "edited_weight_tensors": len(all_recs), "l45_mtp_keys_verified_byte_identical": len(mtp_keys),
            "l45_mtp_shards_sha256": mtp_verified,
        },
        "edit_metrics_by_group": by_kind,
        "edited_shard_sha256": {sr["shard"]: sr["sha256"] for sr in sorted(shard_results, key=lambda x: x["shard"])},
        "elapsed_s": round(time.time() - t0, 1),
        "status": "BAKED_AND_VERIFIED",
    }
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[{time.time()-t0:.1f}s] COMPLETE edited={len(all_recs)} keys={verified_keys} mtp_exact={len(mtp_keys)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
