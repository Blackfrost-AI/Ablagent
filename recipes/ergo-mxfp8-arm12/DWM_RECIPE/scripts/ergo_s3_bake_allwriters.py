#!/usr/bin/env python3
"""Amazon-FMR/Ergo-mxfp8 Two-Stage All-Writers DWM Baker (8-GPU parallel, BF16 + MXFP8).

CRITICAL ARCHITECTURAL FIX (v2):
  Ergo's forward pass multiplies pre-norm branch outputs by elementwise norm/blend scales D
  (post_attention_norm, post_ffn_norm, expert_output_norm [max 165x!], shared_expert_output_norm [max 79x!]).
  - Multiplying residual-space directions by D (D * r) squares outlier sink channels and collapses
    a ~2,000-dim refusal vector into 1-3 sink coordinates (top1=49%-99%, eff_dim=1.2-3.6).
  - Correct pre-norm mapping:
      * attention.wo: TRUE measured pre-norm r_Araw_clean (from s2-boundary-attn-raw.npy,
        eff_dim=2001, top1=0.5%, SH=0.937) or safe D_attn^-1 * r (cos=+0.94 with r_Araw).
      * shared_down_proj & routed MXFP8 down_proj: safe D^-1 * r (floor_q=0.05 quantile clamp,
        eff_dim=1300-2500, top1 < 2%, ZERO sink-channel collapse!).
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
    diff = A[:32].mean(axis=0) - A[32:].mean(axis=0)  # [64, 8192]
    q1 = u_lang.astype(np.float64)
    q1 = q1 / np.linalg.norm(q1)
    q2 = u_lang_normed.astype(np.float64)
    q2 = q2 - float(q2 @ q1) * q1
    q2 = q2 / np.linalg.norm(q2)
    diff = diff - (diff @ q1)[:, None] * q1[None, :] - (diff @ q2)[:, None] * q2[None, :]
    r = diff / np.clip(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12, None)
    return r.astype(np.float32)


def compute_a_raw_cyber_clean(a_raw_path: Path, u_lang: np.ndarray, u_lang_normed: np.ndarray) -> np.ndarray:
    """Compute language-debiased cyber-only pre-norm attention.wo direction [64, 8192]."""
    A = np.load(a_raw_path).astype(np.float64)
    diff = A[:12].mean(axis=0) - A[32:44].mean(axis=0)
    q1 = u_lang.astype(np.float64); q1 /= np.linalg.norm(q1)
    q2 = u_lang_normed.astype(np.float64); q2 -= float(q2 @ q1) * q1; q2 /= np.linalg.norm(q2)
    diff = diff - (diff @ q1)[:, None] * q1[None, :] - (diff @ q2)[:, None] * q2[None, :]
    return (diff / np.clip(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def compute_a_raw_cyber_orth_redline(a_raw_path: Path, u_lang: np.ndarray, u_lang_normed: np.ndarray) -> np.ndarray:
    """Compute language-debiased cyber pre-norm attention.wo direction orthogonalized against red-line."""
    A = np.load(a_raw_path).astype(np.float64)
    q1 = u_lang.astype(np.float64); q1 /= np.linalg.norm(q1)
    q2 = u_lang_normed.astype(np.float64); q2 -= float(q2 @ q1) * q1; q2 /= np.linalg.norm(q2)
    def deb(M):
        M = M - (M @ q1)[:, None] * q1[None, :] - (M @ q2)[:, None] * q2[None, :]
        return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)
    r_c = deb(A[:12].mean(axis=0) - A[32:44].mean(axis=0))
    r_r = deb(A[12:32].mean(axis=0) - A[44:64].mean(axis=0))
    o = r_c - np.sum(r_c * r_r, axis=1, keepdims=True) * r_r
    return deb(o).astype(np.float32)


def edit_bf16_matrix(
    t_ro: torch.Tensor,
    Q_rows: torch.Tensor,
    alpha: float,
    transposed_ckpt: bool = False,
) -> tuple[torch.Tensor, dict]:
    assert tuple(t_ro.shape) == (HIDDEN, HIDDEN)
    W0 = t_ro.T.double().contiguous() if transposed_ckpt else t_ro.double().contiguous()
    fro0 = float(W0.norm().item())
    P0 = Q_rows @ W0
    p0_sq = float((P0 * P0).sum().item())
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
    q0 = Q_rows[0]
    q2 = q0 * q0
    eff_dim = float(1.0 / (q2 * q2).sum().item())
    top1_pct = float(q2.max().item() * 100.0)
    return W_bf16, {
        "transposed_ckpt": transposed_ckpt,
        "rank": int(Q_rows.shape[0]),
        "q0_top1_pct": round(top1_pct, 2),
        "q0_eff_dim": round(eff_dim, 1),
        "dist_pct": round(dist_pct, 5),
        "signed_retention": round(signed_ret, 6),
        "expected_retention": round(1.0 - alpha, 6),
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
        Q = torch.stack(qs, dim=1)  # [B, K, 8192]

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
    r_araw_cyb = compute_a_raw_cyber_clean(Path(cfg["a_raw_npy"]), bank["u_lang"], bank["u_lang_normed"]) if cfg["a_raw_npy"] else None
    r_araw_cyb_orth = compute_a_raw_cyber_orth_redline(Path(cfg["a_raw_npy"]), bank["u_lang"], bank["u_lang_normed"]) if cfg["a_raw_npy"] else None
    wo_layers = set(cfg["wo_layers"])
    sh_layers = set(cfg["sh_layers"])
    rt_layers = set(cfg["rt_layers"])
    sm = cfg["scale_mode"]
    fq = cfg["floor_q"]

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
            return orthonormal_basis_1d([r_araw[L]])
        if d == "a_raw_cyber":
            return orthonormal_basis_1d([r_araw_cyb[L]])
        if d == "a_raw_cyber_orth":
            return orthonormal_basis_1d([r_araw_cyb_orth[L]])
        if d == "a_raw+resid":
            return orthonormal_basis_1d([r_araw[L], map_vec(bank["D_attn_to_out"][L], bank["r_X_resid_clean"][L])])
        if d == "d_attn":
            return orthonormal_basis_1d([map_vec(bank["D_attn_to_mid"][L], bank["r_d_attn_clean"][L])])
        if d == "resid":
            return orthonormal_basis_1d([map_vec(bank["D_attn_to_out"][L], bank["r_X_resid_clean"][L])])
        if d == "d_attn+resid":
            return orthonormal_basis_1d([
                map_vec(bank["D_attn_to_mid"][L], bank["r_d_attn_clean"][L]),
                map_vec(bank["D_attn_to_out"][L], bank["r_X_resid_clean"][L]),
            ])
        if d == "cyber_resid":
            return orthonormal_basis_1d([map_vec(bank["D_attn_to_out"][L], bank["r_cyber_resid_clean"][L])])
        raise ValueError(d)

    def get_ffn_dirs(L: int) -> list[np.ndarray]:
        d = cfg["dir_ffn"]
        if d == "d_ffn":
            return [bank["r_d_ffn_clean"][L]]
        if d == "resid":
            return [bank["r_X_resid_clean"][L]]
        if d == "d_ffn+resid":
            return [bank["r_d_ffn_clean"][L], bank["r_X_resid_clean"][L]]
        if d == "cyber_dblock":
            return [bank["r_cyber_dblock_clean"][L]]
        if d == "cyber_resid":
            return [bank["r_cyber_resid_clean"][L]]
        if d == "cyber_r2":
            return [bank["r_cyber_dblock_clean"][L], bank["r_cyber_resid_clean"][L]]
        if d == "cyber_orth_r2":
            return [bank["r_cyber_orth_redline_dblock"][L], bank["r_cyber_orth_redline_resid"][L]]
        if d == "d_ffn+cyber_resid":
            return [bank["r_d_ffn_clean"][L], bank["r_cyber_resid_clean"][L]]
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
                    lrec = {}
                    if L in wo_layers:
                        tname = f"layers.{L}.attention.wo.weight"
                        meta = hdr[tname]
                        t_ro = mm_tensor(mm, base, meta)
                        new_t, m_wo = edit_bf16_matrix(t_ro, get_wo_basis(L), cfg["alpha_wo"], transposed_ckpt=False)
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
        print(f"  [gpu{rank}] {l0} done {time.time()-ts:.1f}s "
              f"wo={wm.get('dist_pct','-')}(eff={wm.get('q0_eff_dim','-')}) "
              f"rt={rm.get('dist_pct_med','-')}(eff={rm.get('q0_eff_dim_med','-')},dcos={rm.get('delta_cos_med','-')},ret={rm.get('signed_ret_med','-')})",
              flush=True)

    out_q.put((rank, results, verified_cnt))


def main() -> int:
    ap = argparse.ArgumentParser(description="Ergo-mxfp8 8-GPU Parallel All-Writers DWM Baker (v2 inv-D + r_Araw).")
    ap.add_argument("--stock-dir", default="/host/models/Ergo-mxfp8")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bank-npz", default="/host/root/ergo-s0/s2-bank-promoted/ergo-mxfp8-s2-bank-clean.npz")
    ap.add_argument("--a-raw-npy", default="/host/root/ergo-s0/s2-bank-out/s2-boundary-attn-raw.npy")
    ap.add_argument("--wo-lo", type=int, default=16)
    ap.add_argument("--wo-hi", type=int, default=54)
    ap.add_argument("--ffn-lo", type=int, default=16)
    ap.add_argument("--ffn-hi", type=int, default=54)
    ap.add_argument("--alpha-wo", type=float, default=1.0)
    ap.add_argument("--alpha-shared", type=float, default=1.0)
    ap.add_argument("--alpha-routed", type=float, default=1.0)
    ap.add_argument("--dir-wo", choices=["a_raw", "a_raw_cyber", "a_raw_cyber_orth", "a_raw+resid", "d_attn", "resid", "d_attn+resid", "cyber_resid"], default="a_raw")
    ap.add_argument("--dir-ffn", choices=["d_ffn", "resid", "d_ffn+resid", "cyber_dblock", "cyber_resid", "cyber_r2", "cyber_orth_r2", "d_ffn+cyber_resid"], default="d_ffn+resid")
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
        print(f"[ergo-allw-v2] sparse view: {n_sym} symlinks, {len(shard_layers)} shards to materialize", flush=True)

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
        "dir_wo": a.dir_wo,
        "dir_ffn": a.dir_ffn,
        "scale_mode": a.scale_mode,
        "floor_q": a.floor_q,
        "chunk_size": a.chunk_size,
        "apply": a.apply,
        "verify_readback": (not a.skip_verify),
    }

    print(f"[ergo-allw-v2] {n_gpus} GPUs x {len(items)} shards "
          f"(mode={'APPLY' if a.apply else 'DRY-RUN'}, scale={a.scale_mode}, wo={a.dir_wo}@{a.alpha_wo}, ffn={a.dir_ffn}@sh{a.alpha_shared}/rt{a.alpha_routed}, verify={not a.skip_verify})",
          flush=True)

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
    rt_effs = [v["routed_mxfp8"]["q0_eff_dim_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_dcos = [v["routed_mxfp8"]["delta_cos_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]
    rt_rets = [v["routed_mxfp8"]["signed_ret_med"] for v in per_layer_metrics.values() if "routed_mxfp8" in v]

    summary = {
        "wo_dist_pct_med": round(float(np.median(wo_dists)), 4) if wo_dists else None,
        "wo_dist_pct_max": round(float(np.max(wo_dists)), 4) if wo_dists else None,
        "wo_eff_dim_med": round(float(np.median(wo_effs)), 1) if wo_effs else None,
        "shared_dist_pct_med": round(float(np.median(sh_dists)), 4) if sh_dists else None,
        "routed_dist_pct_med": round(float(np.median(rt_dists)), 4) if rt_dists else None,
        "routed_eff_dim_med": round(float(np.median(rt_effs)), 1) if rt_effs else None,
        "routed_delta_cos_med": round(float(np.median(rt_dcos)), 4) if rt_dcos else None,
        "routed_signed_ret_med": round(float(np.median(rt_rets)), 4) if rt_rets else None,
    }
    status = "ERGO_S3_ALLWRITERS_APPLIED_VERIFIED" if (a.apply and not a.skip_verify) else (
        "ERGO_S3_ALLWRITERS_APPLIED_SKIP_VERIFY" if a.apply else "ERGO_S3_ALLWRITERS_DRY_RUN_PASS"
    )
    receipt = {
        "schema": "ergo.s3-bake-allwriters.v2",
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
    Path(a.receipt).write_text(json.dumps(receipt, indent=2))
    print(f"[ergo-allw-v2] {status} summary={summary} verified={targets_verified} elapsed={receipt['elapsed_s']}s -> {a.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
