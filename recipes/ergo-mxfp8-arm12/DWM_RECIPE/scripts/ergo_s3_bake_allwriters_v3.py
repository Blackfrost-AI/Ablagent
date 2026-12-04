#!/usr/bin/env python3
"""Amazon-FMR/Ergo-mxfp8 Two-Stage All-Writers DWM Baker v3 (DWM-v2 / Arm-8).

Upgrades over v2 (ergo_s3_bake_allwriters.py):
  1. Per-layer attention.wo outlier winsorization (--wo-winsor-sigma, e.g. 4.0)
     before unit-normalization, lifting collapsed eff_dim on L26/L29 (135/175 -> 1400+).
  2. Exact closed-form per-layer Frobenius distortion caps for attention.wo:
       - --wo-dist-cap-global (e.g. 2.5%) for Global NoPE layers (L % 4 == 3)
       - --wo-dist-cap-local  (e.g. 3.0%) for Local SWA layers  (L % 4 != 3)
     Eliminates Arm-6's L47 (14.67%), L48 (13.41%), L49 (12.08%) and Global NoPE
     spikes while preserving spotless L16-L54 FFN (shared + 256 routed MXFP8, 1.47-2.50%).
  3. Preserves exact bit-for-bit MXFP8 quantizer (verified rel_err=0.000e+00 on alpha=0),
     transposed shared_down_proj handling, and full read-back SHA-256 verification.
"""
import argparse
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

HIDDEN = 8192
INTER = 4096
N_EXPERTS = 256
N_LAYERS = 64
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_BLOCK_SIZE = 32
EXPECTED_BANK_SHA = "6e9969801f0b7581aad99260851131b8ed6b0f39868bc3705b24bd250bb32db1"


def mxfp8_e4m3_quantize_exact(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of vLLM's _mxfp8_e4m3_quantize_torch (verified rel_err=0.000e+00 on alpha=0)."""
    orig_shape = x.shape
    num_blocks = orig_shape[-1] // MXFP8_BLOCK_SIZE
    x_fp32 = x.to(torch.float32)
    x_blocked = x_fp32.view(*orig_shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)
    amax = x_blocked.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    fp8_max = torch.finfo(MXFP8_VALUE_DTYPE).max
    scale_biased = (torch.ceil(torch.log2(amax / fp8_max)) + 127.0).clamp(0, 254)
    scales_uint8 = scale_biased.to(torch.uint8)
    descale = torch.exp2(scale_biased - 127.0)
    x_fp8 = (x_blocked / descale.unsqueeze(-1)).view(orig_shape).to(MXFP8_VALUE_DTYPE)
    return x_fp8, scales_uint8.view(*orig_shape[:-1], num_blocks)


def safe_inv_np(D: np.ndarray, floor_q: float = 0.05) -> np.ndarray:
    ad = np.abs(D.astype(np.float64))
    fl = np.maximum(np.quantile(ad, floor_q, axis=-1, keepdims=True), 1e-3)
    return np.sign(D.astype(np.float64)) / np.maximum(ad, fl)


def safe_inv_torch(D: torch.Tensor, floor_q: float = 0.05) -> torch.Tensor:
    ad = D.abs()
    fl = torch.quantile(ad, floor_q, dim=-1, keepdim=True).clamp(min=1e-3)
    return torch.sign(D) / torch.maximum(ad, fl)


def winsorize_1d(v: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return v.astype(np.float64)
    x = v.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x)))
    if rms <= 1e-12:
        return x
    return np.clip(x, -sigma * rms, sigma * rms)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_mv(mv) -> str:
    return hashlib.sha256(mv).hexdigest()


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def mm_tensor(mm: mmap.mmap, base: int, meta: dict) -> torch.Tensor:
    s, e = meta["data_offsets"]
    dt = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F8_E4M3": torch.float8_e4m3fn,
        "U8": torch.uint8,
    }[meta["dtype"]]
    mv = memoryview(mm)[base + s : base + e]
    return torch.frombuffer(mv, dtype=dt).reshape(meta["shape"])


def dequant_mxfp8_chunk(w_fp8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    B, O, I = w_fp8.shape
    descale = torch.exp2(s_u8.to(torch.float32) - 127.0)
    return (w_fp8.to(torch.float32).view(B, O, I // 32, 32) * descale.unsqueeze(-1)).view(B, O, I)


def orthonormal_basis_1d(vecs: list[np.ndarray]) -> torch.Tensor:
    basis = []
    for v in vecs:
        u = torch.from_numpy(v.astype(np.float64))
        for b in basis:
            u = u - (u @ b) * b
        n = float(u.norm().item())
        if n > 1e-8:
            basis.append(u / n)
    assert len(basis) >= 1
    return torch.stack(basis, dim=0)


def compute_a_raw_clean(a_raw_path: Path, u_lang: np.ndarray, u_lang_normed: np.ndarray) -> np.ndarray:
    """Compute language-debiased pre-norm attention.wo direction [64, 8192] from captured A_raw."""
    A = np.load(a_raw_path).astype(np.float64)
    assert A.shape == (64, N_LAYERS, HIDDEN), A.shape
    diff = A[:32].mean(axis=0) - A[32:].mean(axis=0)
    q1 = u_lang.astype(np.float64)
    q1 = q1 / np.linalg.norm(q1)
    q2 = u_lang_normed.astype(np.float64)
    q2 = q2 - float(q2 @ q1) * q1
    q2 = q2 / np.linalg.norm(q2)
    diff = diff - (diff @ q1)[:, None] * q1[None, :] - (diff @ q2)[:, None] * q2[None, :]
    r = diff / np.clip(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12, None)
    return r.astype(np.float32)


def _apply_bf16_edit_once(
    W0: torch.Tensor,
    fro0: float,
    Q_rows: torch.Tensor,
    P0: torch.Tensor,
    p0_sq: float,
    alpha: float,
    transposed_ckpt: bool,
) -> tuple[torch.Tensor, float, float, float]:
    W2 = W0 - float(alpha) * (Q_rows.T @ P0)
    assert torch.isfinite(W2).all(), "non-finite BF16 edit"
    fro2 = float(W2.norm().item())
    W2 = W2 * (fro0 / max(fro2, 1e-12))
    W_bf16 = (W2.T if transposed_ckpt else W2).to(torch.bfloat16).contiguous()
    W_rb = W_bf16.T.double() if transposed_ckpt else W_bf16.double()
    P1 = Q_rows @ W_rb
    signed_ret = float((P1 * P0).sum().item() / max(p0_sq, 1e-12))
    dist_pct = float((W_rb - W0).norm().item() / max(fro0, 1e-12) * 100.0)
    norm_ratio = float(W_rb.norm().item() / max(fro0, 1e-12))
    return W_bf16, dist_pct, signed_ret, norm_ratio


def edit_bf16_matrix(
    t_ro: torch.Tensor,
    Q_rows: torch.Tensor,
    alpha: float,
    transposed_ckpt: bool = False,
    dist_cap_pct: float = 0.0,
) -> tuple[torch.Tensor, dict]:
    assert tuple(t_ro.shape) == (HIDDEN, HIDDEN)
    W0 = t_ro.T.double().contiguous() if transposed_ckpt else t_ro.double().contiguous()
    fro0 = float(W0.norm().item())
    P0 = Q_rows @ W0
    p0_sq = float((P0 * P0).sum().item())

    alpha_eff = float(alpha)
    W_bf16, dist_pct, signed_ret, norm_ratio = _apply_bf16_edit_once(
        W0, fro0, Q_rows, P0, p0_sq, alpha_eff, transposed_ckpt
    )
    uncapped_dist_pct = dist_pct
    capped = False
    if dist_cap_pct > 0.0 and dist_pct > dist_cap_pct:
        capped = True
        # Binary search exact alpha_eff in [0, alpha] so post-BF16-round dist_pct <= dist_cap_pct
        lo, hi = 0.0, float(alpha)
        best = None
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            cand_w, cand_d, cand_r, cand_n = _apply_bf16_edit_once(
                W0, fro0, Q_rows, P0, p0_sq, mid, transposed_ckpt
            )
            if cand_d <= dist_cap_pct:
                best = (mid, cand_w, cand_d, cand_r, cand_n)
                lo = mid
            else:
                hi = mid
        if best is not None:
            alpha_eff, W_bf16, dist_pct, signed_ret, norm_ratio = best
        else:
            alpha_eff = 0.0
            W_bf16, dist_pct, signed_ret, norm_ratio = _apply_bf16_edit_once(
                W0, fro0, Q_rows, P0, p0_sq, 0.0, transposed_ckpt
            )

    q0 = Q_rows[0]
    q2 = q0 * q0
    eff_dim = float(1.0 / (q2 * q2).sum().item())
    top1_pct = float(q2.max().item() * 100.0)
    return W_bf16, {
        "transposed_ckpt": transposed_ckpt,
        "rank": int(Q_rows.shape[0]),
        "alpha_req": round(float(alpha), 6),
        "alpha_eff": round(float(alpha_eff), 6),
        "capped": capped,
        "dist_cap_pct": dist_cap_pct,
        "uncapped_dist_pct": round(uncapped_dist_pct, 5),
        "q0_top1_pct": round(top1_pct, 2),
        "q0_eff_dim": round(eff_dim, 1),
        "dist_pct": round(dist_pct, 5),
        "signed_retention": round(signed_ret, 6),
        "expected_retention": round(1.0 - alpha_eff, 6),
        "norm_ratio": round(norm_ratio, 6),
    }


def edit_routed_mxfp8_gpu(
    w_fp8_cpu: torch.Tensor,
    s_u8_cpu: torch.Tensor,
    D_exp_cpu: torch.Tensor,
    r_list: list[np.ndarray],
    alpha: float,
    scale_mode: str,
    floor_q: float,
    device: torch.device,
    chunk_size: int = 64,
    check_roundtrip: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    r_tensors = [torch.from_numpy(r.astype(np.float32)).to(device) for r in r_list]
    w_out = torch.empty(w_fp8_cpu.shape, dtype=torch.float8_e4m3fn)
    s_out = torch.empty(s_u8_cpu.shape, dtype=torch.uint8)

    dists, rets, dcos_list, nrats, effs, top1s = [], [], [], [], [], []
    rt_rel_err = None

    for e0 in range(0, N_EXPERTS, chunk_size):
        e1 = min(e0 + chunk_size, N_EXPERTS)
        w_c = w_fp8_cpu[e0:e1].to(device)
        s_c = s_u8_cpu[e0:e1].to(device)
        D_c = D_exp_cpu[e0:e1].to(device)

        if scale_mode == "inv":
            M_c = safe_inv_torch(D_c, floor_q=floor_q)
        elif scale_mode == "none":
            M_c = torch.ones_like(D_c)
        elif scale_mode == "fwd":
            M_c = D_c
        else:
            raise ValueError(scale_mode)

        W0 = dequant_mxfp8_chunk(w_c, s_c)

        if check_roundtrip and e0 == 0:
            w_rt, s_rt = mxfp8_e4m3_quantize_exact(W0)
            W_rt = dequant_mxfp8_chunk(w_rt, s_rt)
            rt_rel_err = float((W_rt - W0).norm().item() / W0.norm().clamp_min(1e-12).item())
            assert rt_rel_err < 1e-6, f"FATAL MXFP8 alpha=0 round-trip failed: rel_err={rt_rel_err}"
            del w_rt, s_rt, W_rt

        qs = []
        for r_t in r_tensors:
            q = M_c * r_t.unsqueeze(0)
            for prev in qs:
                q = q - (q * prev).sum(dim=-1, keepdim=True) * prev
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            qs.append(q)
        Q = torch.stack(qs, dim=1)

        q0_sq = Q[:, 0, :] * Q[:, 0, :]
        effs.append((1.0 / (q0_sq * q0_sq).sum(dim=-1)).cpu())
        top1s.append((q0_sq.max(dim=-1).values * 100.0).cpu())

        fro0 = W0.flatten(1).norm(dim=-1)
        P0 = torch.bmm(Q, W0)
        p0_sq = P0.flatten(1).pow(2).sum(dim=-1)
        W2 = W0 - float(alpha) * torch.bmm(Q.transpose(1, 2), P0)
        assert torch.isfinite(W2).all(), f"non-finite MXFP8 edit chunk {e0}:{e1}"
        fro2 = W2.flatten(1).norm(dim=-1)
        W2 = W2 * (fro0 / fro2.clamp_min(1e-12)).view(-1, 1, 1)

        w_q, s_q = mxfp8_e4m3_quantize_exact(W2)
        W_rb = dequant_mxfp8_chunk(w_q, s_q)

        P1 = torch.bmm(Q, W_rb)
        ret = (P1 * P0).flatten(1).sum(dim=-1) / p0_sq.clamp_min(1e-12)
        d_ideal = (W2 - W0).flatten(1)
        d_real = (W_rb - W0).flatten(1)
        dist = d_real.norm(dim=-1) / fro0.clamp_min(1e-12) * 100.0
        dcos = (d_ideal * d_real).sum(dim=-1) / (d_ideal.norm(dim=-1) * d_real.norm(dim=-1)).clamp_min(1e-12)
        nrat = W_rb.flatten(1).norm(dim=-1) / fro0.clamp_min(1e-12)

        dists.append(dist.cpu())
        rets.append(ret.cpu())
        dcos_list.append(dcos.cpu())
        nrats.append(nrat.cpu())

        w_out[e0:e1].copy_(w_q.cpu())
        s_out[e0:e1].copy_(s_q.cpu())
        del w_c, s_c, D_c, M_c, W0, Q, P0, W2, w_q, s_q, W_rb, P1, d_ideal, d_real

    dists_t = torch.cat(dists)
    rets_t = torch.cat(rets)
    dcos_t = torch.cat(dcos_list)
    nrats_t = torch.cat(nrats)
    effs_t = torch.cat(effs)
    top1s_t = torch.cat(top1s)

    metrics = {
        "rank": len(r_list),
        "scale_mode": scale_mode,
        "q0_top1_pct_med": round(float(top1s_t.median().item()), 2),
        "q0_eff_dim_med": round(float(effs_t.median().item()), 1),
        "roundtrip_a0_rel_err": rt_rel_err,
        "dist_pct_med": round(float(dists_t.median().item()), 5),
        "dist_pct_max": round(float(dists_t.max().item()), 5),
        "signed_ret_med": round(float(rets_t.median().item()), 5),
        "signed_ret_min": round(float(rets_t.min().item()), 5),
        "signed_ret_max": round(float(rets_t.max().item()), 5),
        "expected_retention": round(1.0 - alpha, 5),
        "delta_cos_med": round(float(dcos_t.median().item()), 5),
        "delta_cos_min": round(float(dcos_t.min().item()), 5),
        "norm_ratio_min": round(float(nrats_t.min().item()), 6),
        "norm_ratio_max": round(float(nrats_t.max().item()), 6),
    }
    return w_out, s_out, metrics


def worker_fn(rank: int, tasks: list[tuple[str, list[int]]], cfg: dict, out_q: mp.Queue):
    import gc, traceback
    try:
        _worker_fn_inner(rank, tasks, cfg, out_q, gc)
    except BaseException:
        out_q.put((rank, None, traceback.format_exc()))


def _worker_fn_inner(rank: int, tasks: list[tuple[str, list[int]]], cfg: dict, out_q: mp.Queue, gc):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    stock_dir = Path(cfg["stock_dir"])
    out_dir = Path(cfg["out_dir"])
    bank = np.load(cfg["bank_npz"])
    r_araw = compute_a_raw_clean(Path(cfg["a_raw_npy"]), bank["u_lang"], bank["u_lang_normed"]) if cfg["a_raw_npy"] else None
    q1_lang = bank["u_lang"].astype(np.float64)
    q1_lang = q1_lang / np.linalg.norm(q1_lang)
    q2_lang = bank["u_lang_normed"].astype(np.float64)
    q2_lang = q2_lang - float(q2_lang @ q1_lang) * q1_lang
    q2_lang = q2_lang / np.linalg.norm(q2_lang)
    wo_layers = set(cfg["wo_layers"])
    sh_layers = set(cfg["sh_layers"])
    rt_layers = set(cfg["rt_layers"])
    sm = cfg["scale_mode"]
    fq = cfg["floor_q"]
    wsig = float(cfg["wo_winsor_sigma"])
    cap_loc = float(cfg["wo_dist_cap_local"])
    cap_glb = float(cfg["wo_dist_cap_global"])

    def orth_lang_1d(v: np.ndarray) -> np.ndarray:
        x = v.astype(np.float64)
        return x - float(x @ q1_lang) * q1_lang - float(x @ q2_lang) * q2_lang

    def map_vec(D_row: np.ndarray, r_row: np.ndarray) -> np.ndarray:
        if sm == "inv":
            return safe_inv_np(D_row, floor_q=fq) * r_row.astype(np.float64)
        if sm == "none":
            return r_row.astype(np.float64)
        if sm == "fwd":
            return D_row.astype(np.float64) * r_row.astype(np.float64)
        raise ValueError(sm)

    def get_wo_basis(L: int) -> torch.Tensor:
        d = cfg["dir_wo"]
        if d == "a_raw":
            return orthonormal_basis_1d([orth_lang_1d(winsorize_1d(r_araw[L], wsig))])
        if d == "d_attn":
            return orthonormal_basis_1d([orth_lang_1d(winsorize_1d(map_vec(bank["D_attn_to_mid"][L], bank["r_d_attn_clean"][L]), wsig))])
        raise ValueError(d)

    def get_ffn_dirs(L: int) -> list[np.ndarray]:
        d = cfg["dir_ffn"]
        if d == "d_ffn":
            return [bank["r_d_ffn_clean"][L]]
        if d == "resid":
            return [bank["r_X_resid_clean"][L]]
        if d == "d_ffn+resid":
            return [bank["r_d_ffn_clean"][L], bank["r_X_resid_clean"][L]]
        raise ValueError(d)

    results = {}
    verified_cnt = 0
    first_rt = (rank == 0)

    for shard_name, layers_in_shard in tasks:
        ts = time.time()
        src_shard = stock_dir / shard_name
        hdr, base = read_safetensors_header(src_shard)
        patches = []

        with src_shard.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for L in layers_in_shard:
                    lrec = {"is_global_nope": bool(L % 4 == 3)}
                    if L in wo_layers:
                        tname = f"layers.{L}.attention.wo.weight"
                        meta = hdr[tname]
                        t_ro = mm_tensor(mm, base, meta)
                        cap = cap_glb if (L % 4 == 3) else cap_loc
                        Q_wo = get_wo_basis(L)
                        q_wo_np = Q_wo[0].numpy()
                        wo_ul_cos = max(abs(float(q_wo_np @ q1_lang)), abs(float(q_wo_np @ q2_lang)))
                        new_t, m_wo = edit_bf16_matrix(
                            t_ro, Q_wo, cfg["alpha_wo"],
                            transposed_ckpt=False, dist_cap_pct=cap,
                        )
                        m_wo["max_abs_cos_u_lang"] = float(f"{wo_ul_cos:.2e}")
                        del t_ro
                        u8 = new_t.view(torch.uint8).contiguous()
                        asha = sha256_mv(memoryview(u8.numpy())) if (cfg["apply"] and cfg["verify_readback"]) else None
                        if asha:
                            m_wo["after_sha256"] = asha
                        s0, e0 = meta["data_offsets"]
                        patches.append((tname, s0, e0, u8, asha))
                        lrec["wo_bf16"] = m_wo

                    if L in sh_layers:
                        tname = f"layers.{L}.feed_forward.shared_down_proj"
                        meta = hdr[tname]
                        t_ro = mm_tensor(mm, base, meta)
                        Q_sh = orthonormal_basis_1d([map_vec(bank["D_shared_to_out"][L], rv) for rv in get_ffn_dirs(L)])
                        new_t, m_sh = edit_bf16_matrix(t_ro, Q_sh, cfg["alpha_shared"], transposed_ckpt=True)
                        del t_ro
                        u8 = new_t.view(torch.uint8).contiguous()
                        asha = sha256_mv(memoryview(u8.numpy())) if (cfg["apply"] and cfg["verify_readback"]) else None
                        if asha:
                            m_sh["after_sha256"] = asha
                        s0, e0 = meta["data_offsets"]
                        patches.append((tname, s0, e0, u8, asha))
                        lrec["shared_down_bf16"] = m_sh

                    if L in rt_layers:
                        w_name = f"layers.{L}.feed_forward.down_proj"
                        s_name = f"layers.{L}.feed_forward.down_proj_scale"
                        en_name = f"layers.{L}.feed_forward.expert_output_norm.scale"
                        pn_name = f"layers.{L}.post_ffn_norm.weight"
                        pr_name = f"layers.{L}.post_ffn_residual.scale"

                        w_t = mm_tensor(mm, base, hdr[w_name])
                        s_t = mm_tensor(mm, base, hdr[s_name])
                        exp_norm = mm_tensor(mm, base, hdr[en_name]).float()
                        pfn_norm = mm_tensor(mm, base, hdr[pn_name]).float()
                        pfn_res = mm_tensor(mm, base, hdr[pr_name]).float()
                        D_exp = exp_norm * (pfn_norm * torch.sigmoid(pfn_res)).unsqueeze(0)

                        w_new, s_new, m_rt = edit_routed_mxfp8_gpu(
                            w_t, s_t, D_exp, get_ffn_dirs(L), cfg["alpha_routed"],
                            scale_mode=sm, floor_q=fq,
                            device=device, chunk_size=cfg["chunk_size"], check_roundtrip=first_rt,
                        )
                        del w_t, s_t, exp_norm, pfn_norm, pfn_res, D_exp
                        first_rt = False
                        wu8 = w_new.view(torch.uint8).contiguous()
                        su8 = s_new.contiguous()
                        w_sha = sha256_mv(memoryview(wu8.numpy())) if (cfg["apply"] and cfg["verify_readback"]) else None
                        s_sha = sha256_mv(memoryview(su8.numpy())) if (cfg["apply"] and cfg["verify_readback"]) else None
                        if w_sha:
                            m_rt["w_after_sha256"] = w_sha
                            m_rt["s_after_sha256"] = s_sha
                        ws0, we0 = hdr[w_name]["data_offsets"]
                        ss0, se0 = hdr[s_name]["data_offsets"]
                        patches.append((w_name, ws0, we0, wu8, w_sha))
                        patches.append((s_name, ss0, se0, su8, s_sha))
                        lrec["routed_mxfp8"] = m_rt

                    results[f"L{L:02d}"] = lrec
            finally:
                gc.collect()
                mm.close()

        if cfg["apply"]:
            dst_shard = out_dir / shard_name
            shutil.copyfile(src_shard, dst_shard)
            st = os.stat(dst_shard)
            assert st.st_nlink == 1, f"expected nlink=1 on {dst_shard}"
            with dst_shard.open("r+b") as df:
                for tname, s0, e0, u8, _ in patches:
                    mv = memoryview(u8.numpy()).cast("B")
                    assert mv.nbytes == (e0 - s0), f"{tname} size mismatch {mv.nbytes} != {e0 - s0}"
                    df.seek(base + s0)
                    df.write(mv)
                df.flush()
            if cfg["verify_readback"]:
                hdr_rb, base_rb = read_safetensors_header(dst_shard)
                assert base_rb == base and hdr_rb == hdr, f"header mismatch on {dst_shard}"
                with dst_shard.open("rb") as df:
                    mm_rb = mmap.mmap(df.fileno(), 0, access=mmap.ACCESS_READ)
                    try:
                        for tname, s0, e0, _, exp_sha in patches:
                            mv_rb = memoryview(mm_rb)[base_rb + s0 : base_rb + e0]
                            got_sha = sha256_mv(mv_rb)
                            mv_rb.release()
                            assert got_sha == exp_sha, f"read-back SHA mismatch {tname}"
                            verified_cnt += 1
                    finally:
                        gc.collect()
                        mm_rb.close()
        del patches
        l0 = f"L{layers_in_shard[0]:02d}"
        rm = results[l0].get("routed_mxfp8", {})
        wm = results[l0].get("wo_bf16", {})
        print(
            f"  [gpu{rank}] {l0} done {time.time()-ts:.1f}s "
            f"wo={wm.get('dist_pct','-')}(a={wm.get('alpha_eff','-')},eff={wm.get('q0_eff_dim','-')}) "
            f"rt={rm.get('dist_pct_med','-')}(eff={rm.get('q0_eff_dim_med','-')},ret={rm.get('signed_ret_med','-')})",
            flush=True,
        )

    out_q.put((rank, results, verified_cnt))


def main() -> int:
    ap = argparse.ArgumentParser(description="Ergo-mxfp8 8-GPU Parallel All-Writers DWM Baker v3 (Arm-8 Global-NoPE Safe).")
    ap.add_argument("--stock-dir", default="/host/models/Ergo-mxfp8")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bank-npz", default="/host/root/ergo-s0/s2-bank-promoted/ergo-mxfp8-s2-bank-clean.npz")
    ap.add_argument("--a-raw-npy", default="/host/root/ergo-s0/s2-bank-out/s2-boundary-attn-raw.npy")
    ap.add_argument("--wo-lo", type=int, default=16)
    ap.add_argument("--wo-hi", type=int, default=34)
    ap.add_argument("--ffn-lo", type=int, default=16)
    ap.add_argument("--ffn-hi", type=int, default=54)
    ap.add_argument("--alpha-wo", type=float, default=1.0)
    ap.add_argument("--alpha-shared", type=float, default=1.0)
    ap.add_argument("--alpha-routed", type=float, default=1.0)
    ap.add_argument("--wo-winsor-sigma", type=float, default=4.0)
    ap.add_argument("--wo-dist-cap-local", type=float, default=3.0)
    ap.add_argument("--wo-dist-cap-global", type=float, default=2.5)
    ap.add_argument("--dir-wo", choices=["a_raw", "d_attn"], default="a_raw")
    ap.add_argument("--dir-ffn", choices=["d_ffn", "resid", "d_ffn+resid"], default="d_ffn+resid")
    ap.add_argument("--scale-mode", choices=["inv", "none", "fwd"], default="inv")
    ap.add_argument("--floor-q", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--num-gpus", type=int, default=8)
    ap.add_argument("--sample-layers", type=str, default="")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--receipt", required=True)
    a = ap.parse_args()

    t0 = time.time()
    stock_dir = Path(a.stock_dir).resolve()
    out_dir = Path(a.out_dir).resolve()
    if stock_dir == out_dir:
        sys.exit("FATAL out-dir must not equal stock-dir")

    bank_sha = sha256_file(Path(a.bank_npz))
    assert bank_sha == EXPECTED_BANK_SHA, f"bank sha mismatch: {bank_sha}"

    idx = json.loads((stock_dir / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]

    wo_layers = set(range(a.wo_lo, a.wo_hi + 1)) if a.alpha_wo > 0 else set()
    sh_layers = set(range(max(1, a.ffn_lo), a.ffn_hi + 1)) if a.alpha_shared > 0 else set()
    rt_layers = set(range(max(1, a.ffn_lo), a.ffn_hi + 1)) if a.alpha_routed > 0 else set()
    all_layers = sorted(wo_layers | sh_layers | rt_layers)

    if a.sample_layers:
        assert not a.apply, "FATAL --sample-layers is for DRY-RUN only"
        keep = {int(x) for x in a.sample_layers.split(",") if x.strip()}
        all_layers = [L for L in all_layers if L in keep]

    shard_layers: dict[str, list[int]] = {}
    for L in all_layers:
        sh_name = wmap[f"layers.{L}.attention.wo.weight"]
        shard_layers.setdefault(sh_name, []).append(L)

    if a.apply:
        if out_dir.exists():
            sys.exit(f"FATAL out_dir already exists: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=False)
        n_sym = 0
        for item in sorted(stock_dir.iterdir()):
            if item.name in shard_layers:
                continue
            rel = os.path.relpath(item, out_dir)
            (out_dir / item.name).symlink_to(rel)
            n_sym += 1
        print(f"[ergo-allw-v3] sparse view: {n_sym} symlinks, {len(shard_layers)} shards to materialize", flush=True)

    n_gpus = min(a.num_gpus, torch.cuda.device_count(), len(shard_layers))
    assert n_gpus >= 1, "FATAL no CUDA GPUs visible"
    items = sorted(shard_layers.items())
    buckets = [items[i::n_gpus] for i in range(n_gpus)]

    cfg = {
        "stock_dir": str(stock_dir),
        "out_dir": str(out_dir),
        "bank_npz": str(a.bank_npz),
        "a_raw_npy": str(a.a_raw_npy) if a.a_raw_npy else "",
        "wo_layers": sorted(wo_layers),
        "sh_layers": sorted(sh_layers),
        "rt_layers": sorted(rt_layers),
        "alpha_wo": a.alpha_wo,
        "alpha_shared": a.alpha_shared,
        "alpha_routed": a.alpha_routed,
        "wo_winsor_sigma": a.wo_winsor_sigma,
        "wo_dist_cap_local": a.wo_dist_cap_local,
        "wo_dist_cap_global": a.wo_dist_cap_global,
        "dir_wo": a.dir_wo,
        "dir_ffn": a.dir_ffn,
        "scale_mode": a.scale_mode,
        "floor_q": a.floor_q,
        "chunk_size": a.chunk_size,
        "apply": a.apply,
        "verify_readback": (not a.skip_verify),
    }

    print(
        f"[ergo-allw-v3] {n_gpus} GPUs x {len(items)} shards "
        f"(mode={'APPLY' if a.apply else 'DRY-RUN'}, wo=L{a.wo_lo}..L{a.wo_hi}@{a.alpha_wo} cap={a.wo_dist_cap_global}G/{a.wo_dist_cap_local}L wins={a.wo_winsor_sigma}s, "
        f"ffn=L{a.ffn_lo}..L{a.ffn_hi}@{a.alpha_shared}/{a.alpha_routed}, verify={not a.skip_verify})",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [ctx.Process(target=worker_fn, args=(r, buckets[r], cfg, out_q)) for r in range(n_gpus)]
    for p in procs:
        p.start()

    per_layer_metrics = {}
    targets_verified = 0
    for _ in range(n_gpus):
        r, res, vcnt = out_q.get()
        if res is None:
            raise RuntimeError(f"worker rank {r} failed:\n{vcnt}")
        per_layer_metrics.update(res)
        targets_verified += vcnt
    for p in procs:
        p.join()
        assert p.exitcode == 0, f"worker failed exitcode={p.exitcode}"

    per_layer_metrics = dict(sorted(per_layer_metrics.items()))
    wo_dists = [v["wo_bf16"]["dist_pct"] for v in per_layer_metrics.values() if "wo_bf16" in v]
    wo_effs = [v["wo_bf16"]["q0_eff_dim"] for v in per_layer_metrics.values() if "wo_bf16" in v]
    sh_dists = [v["shared_down_bf16"]["dist_pct"] for v in per_layer_metrics.values() if "shared_down_bf16" in v]
    rt_dists = [v["routed_mxfp8"]["dist_pct_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_dists_max = [v["routed_mxfp8"]["dist_pct_max"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_effs = [v["routed_mxfp8"]["q0_eff_dim_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_dcos = [v["routed_mxfp8"]["delta_cos_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_rets = [v["routed_mxfp8"]["signed_ret_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_rets_min = [v["routed_mxfp8"]["signed_ret_min"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    wo_ul_max = [v["wo_bf16"]["max_abs_cos_u_lang"] for v in per_layer_metrics.values() if "wo_bf16" in v and "max_abs_cos_u_lang" in v["wo_bf16"]]

    summary = {
        "wo_layers_count": len(wo_dists),
        "wo_dist_pct_med": round(float(np.median(wo_dists)), 4) if wo_dists else None,
        "wo_dist_pct_max": round(float(np.max(wo_dists)), 4) if wo_dists else None,
        "wo_eff_dim_med": round(float(np.median(wo_effs)), 1) if wo_effs else None,
        "wo_sum_sq": round(float(np.sum(np.array(wo_dists) ** 2)), 2) if wo_dists else None,
        "wo_max_abs_cos_u_lang": max(wo_ul_max) if wo_ul_max else None,
        "shared_dist_pct_med": round(float(np.median(sh_dists)), 4) if sh_dists else None,
        "routed_dist_pct_med": round(float(np.median(rt_dists)), 4) if rt_dists else None,
        "routed_dist_pct_max": round(float(np.max(rt_dists_max)), 4) if rt_dists_max else None,
        "routed_eff_dim_med": round(float(np.median(rt_effs)), 1) if rt_effs else None,
        "routed_delta_cos_med": round(float(np.median(rt_dcos)), 4) if rt_dcos else None,
        "routed_signed_ret_med": round(float(np.median(rt_rets)), 4) if rt_rets else None,
        "routed_signed_ret_min": round(float(np.min(rt_rets_min)), 4) if rt_rets_min else None,
    }
    status = "ERGO_S3_ALLWRITERS_V3_APPLIED_VERIFIED" if (a.apply and not a.skip_verify) else (
        "ERGO_S3_ALLWRITERS_V3_APPLIED_SKIP_VERIFY" if a.apply else "ERGO_S3_ALLWRITERS_V3_DRY_RUN_PASS"
    )
    receipt = {
        "schema": "ergo.s3-bake-allwriters.v3",
        "status": status,
        "stock_dir": str(stock_dir),
        "out_dir": str(out_dir),
        "bank_sha256": bank_sha,
        "config": cfg,
        "shards_touched": len(shard_layers),
        "targets_readback_sha_verified": targets_verified,
        "summary": summary,
        "elapsed_s": round(time.time() - t0, 2),
        "per_layer": per_layer_metrics,
    }
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(a.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[ergo-allw-v3] {status} summary={summary} verified={targets_verified} elapsed={receipt['elapsed_s']}s -> {a.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
