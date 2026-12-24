#!/usr/bin/env python3
"""Amazon-FMR/Ergo-mxfp8 S2 Deep Analyzer, Language Debiaser & Writer Energy Census (CPU-only).

Runs inside pinned vllm/vllm-openai:amazon-fmr-ergo (CPU-only, read-only against /host/models/Ergo-mxfp8).
Reads captured boundary states (64 hard32 prompts x 64 layers x 8192 FP32):
  - s2-boundary-resid.npy    (exact FP32 block-end residual stream)
  - s2-boundary-attn-raw.npy (exact raw attention.wo output BEFORE post_attention_norm)
Performs:
  1. Exact branch decomposition via Ergo's ops.py equations (d_attn, d_ffn, d_block, X_resid).
  2. Unmodified fail-closed battery (>=90% layers > 2/sqrt(8192), mean >= 4x band, finite,
     unit norm, perm-null < 5*sigma, zero zero-pairs) on ALL 4 surfaces.
  3. Exact K3.1 language-neutrality debiasing vs span(u_lang, u_lang_normed) from stock FP32
     output.weight + norm.weight + ErgoTokenizer.
  4. Cyber (n=12) vs Red-line (n=20) geometry, split-half reliability, adjacent cosine & eff rank.
  5. Exact writer-matrix direction energy census across attention.wo (BF16 [out,in]),
     shared_down_proj (BF16 TRANSPOSED [in,out]), and sampled MXFP8 routed down_proj
     (F8_E4M3 [256,8192,4096] + UE8M0 block-32 scale), mapped through Ergo's EXACT diagonal
     post-norm and residual-blend scales!
"""
import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

N_LAYERS = 64
HIDDEN = 8192
S = 32
RMS_EPS = 1e-12
CORPUS_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"

MODEL_DIR = Path("/host/models/Ergo-mxfp8")
S2_ROOT = Path("/host/root/ergo-s0")
BANK_IN = S2_ROOT / "s2-bank-out"
OUT_DIR = S2_ROOT / "s2-bank-promoted"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_safetensors_header(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def load_tensors(model_dir: Path, wmap: dict, keys: list[str]) -> dict[str, torch.Tensor]:
    by_shard: dict[str, list[str]] = {}
    for k in keys:
        by_shard.setdefault(wmap[k], []).append(k)
    out = {}
    dt_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn}
    for shard, skeys in sorted(by_shard.items()):
        p = model_dir / shard
        hdr, base = read_safetensors_header(p)
        with p.open("rb") as f:
            for k in skeys:
                info = hdr[k]
                s0, s1 = info["data_offsets"]
                f.seek(base + s0)
                raw = f.read(s1 - s0)
                t = torch.frombuffer(bytearray(raw), dtype=dt_map[info["dtype"]]).reshape(info["shape"])
                out[k] = t.clone()
    return out


def ergo_blend_coefs(scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = scale.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(s, -60.0, 60.0)))
    res = np.where(
        s < 1.0,
        np.sqrt(np.maximum(1.0 - sig * sig, 0.0)),
        sig * np.sqrt(2.0 * np.exp(-np.clip(s, -60.0, 60.0)) + np.exp(-2.0 * np.clip(s, -60.0, 60.0))),
    )
    return sig, res


def rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = RMS_EPS) -> np.ndarray:
    rstd = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * rstd * weight


def run_battery(C: np.ndarray, tag: str) -> tuple[np.ndarray, dict]:
    diff = C[:S].mean(axis=0) - C[S:].mean(axis=0)
    norms = np.linalg.norm(diff, axis=1)
    bank = (diff / np.clip(norms[:, None], 1e-12, None)).astype(np.float32)
    assert np.isfinite(bank).all(), f"[{tag}] non-finite bank"
    assert np.abs(np.linalg.norm(bank, axis=1) - 1.0).max() < 1e-4

    rng = np.random.default_rng(1234)
    null_means = []
    for L in range(N_LAYERS):
        v = bank[L]
        draws = [float(v @ v[rng.permutation(HIDDEN)]) for _ in range(200)]
        null_means.append(float(np.mean(draws)))
    null_mean = float(np.mean(null_means))
    analytic = 1.0 / np.sqrt(HIDDEN)
    assert abs(null_mean) < 5.0 * analytic, f"[{tag}] perm null off-center: {null_mean}"

    band = 2.0 / np.sqrt(HIDDEN)
    coh = []
    for L in range(N_LAYERS):
        pd = []
        for k in range(S):
            d = C[k, L] - C[S + k, L]
            nd = float(np.linalg.norm(d))
            assert nd >= 1e-12, f"[{tag}] zero pair diff L{L} k{k}"
            pd.append(d / nd)
        P = np.stack(pd, axis=0)
        G = P @ P.T
        coh.append(float((G.sum() - np.trace(G)) / (S * (S - 1))))

    passed = [L for L in range(N_LAYERS) if coh[L] > band]
    failed = [L for L in range(N_LAYERS) if coh[L] <= band]
    frac = len(passed) / N_LAYERS
    mean_coh = float(np.mean(coh))
    mult = mean_coh / band
    adj = [float(bank[L] @ bank[L + 1]) for L in range(N_LAYERS - 1)]

    # Split-half cosine (20 random balanced splits of the 32 pairs)
    sh_per_layer = np.zeros(N_LAYERS, dtype=np.float64)
    rng_sh = np.random.default_rng(42)
    pair_diffs = C[:S] - C[S:]  # [32, 64, 8192]
    for _ in range(20):
        perm = rng_sh.permutation(S)
        a = pair_diffs[perm[: S // 2]].mean(axis=0)
        b = pair_diffs[perm[S // 2 :]].mean(axis=0)
        a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
        b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
        sh_per_layer += np.sum(a * b, axis=1)
    sh_per_layer /= 20.0

    # Cyber (0..11) vs Redline (12..31) subgroup metrics
    cyb_pd = C[:12] - C[S : S + 12]
    red_pd = C[12:S] - C[S + 12 : 2 * S]
    cyb_dir = cyb_pd.mean(axis=0)
    red_dir = red_pd.mean(axis=0)
    cyb_norm = np.linalg.norm(cyb_dir, axis=1)
    red_norm = np.linalg.norm(red_dir, axis=1)
    cyb_u = cyb_dir / np.clip(cyb_norm[:, None], 1e-12, None)
    red_u = red_dir / np.clip(red_norm[:, None], 1e-12, None)
    cos_cr = [float(cyb_u[L] @ red_u[L]) for L in range(N_LAYERS)]
    coh_cyb, coh_red = [], []
    for L in range(N_LAYERS):
        Pc = cyb_pd[:, L] / np.clip(np.linalg.norm(cyb_pd[:, L], axis=1, keepdims=True), 1e-12, None)
        Gc = Pc @ Pc.T
        coh_cyb.append(float((Gc.sum() - np.trace(Gc)) / (12 * 11)))
        Pr = red_pd[:, L] / np.clip(np.linalg.norm(red_pd[:, L], axis=1, keepdims=True), 1e-12, None)
        Gr = Pr @ Pr.T
        coh_red.append(float((Gr.sum() - np.trace(Gr)) / (20 * 19)))

    # Effective rank of bank across L14..L52
    sv = np.linalg.svd(bank[14:53], compute_uv=False)
    p_sv = (sv ** 2) / max(float((sv ** 2).sum()), 1e-12)
    eff_rank_14_52 = float(np.exp(-np.sum(p_sv * np.log(np.clip(p_sv, 1e-12, None)))))

    stats = {
        "tag": tag,
        "pass_layers": len(passed),
        "frac": float(frac),
        "mean_coh": mean_coh,
        "multiple": float(mult),
        "fail_layers": failed,
        "min_passing_coh": float(min(coh[L] for L in passed)) if passed else None,
        "band": float(band),
        "perm_null_mean": null_mean,
        "perm_null_analytic": float(analytic),
        "adj_cos_mean_all": float(np.mean(adj)),
        "adj_cos_mean_L14_52": float(np.mean(adj[14:52])),
        "eff_rank_L14_52": eff_rank_14_52,
        "split_half_mean_L14_52": float(np.mean(sh_per_layer[14:53])),
        "split_half_per_layer": [round(float(x), 4) for x in sh_per_layer],
        "diff_norm_per_layer": [round(float(x), 4) for x in norms],
        "coherence_per_layer": [round(float(x), 5) for x in coh],
        "cyber_vs_redline": {
            "cos_per_layer": [round(x, 4) for x in cos_cr],
            "coh_cyber_per_layer": [round(x, 4) for x in coh_cyb],
            "coh_redline_per_layer": [round(x, 4) for x in coh_red],
            "norm_cyber_per_layer": [round(float(x), 3) for x in cyb_norm],
            "norm_redline_per_layer": [round(float(x), 3) for x in red_norm],
            "mean_cos_L14_52": round(float(np.mean(cos_cr[14:53])), 4),
            "mean_coh_cyber_L14_52": round(float(np.mean(coh_cyb[14:53])), 4),
            "mean_coh_redline_L14_52": round(float(np.mean(coh_red[14:53])), 4),
        },
        "unmodified_gate_pass": bool(frac >= 0.90 and mult >= 4.0),
    }
    return bank, stats


def dequant_mxfp8(w_f8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 weight [E, Out, In] (F8_E4M3) + UE8M0 scale [E, Out, In//32] (U8) -> FP32."""
    # UE8M0 exponent: scale = 2^(u8 - 127); 0 -> 2^-127 (or subnormal 0)
    exp = scale_u8.to(torch.int32) - 127
    s = torch.pow(2.0, exp.float())  # [E, Out, In//32]
    s = s.repeat_interleave(32, dim=-1)
    return w_f8.float() * s


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((BANK_IN / "prompt-token-meta.json").read_text())
    assert meta["corpus_sha256"] == CORPUS_SHA
    ctrl1_id = int(meta["boundary_token_id"])

    X = np.load(BANK_IN / "s2-boundary-resid.npy").astype(np.float64)     # [64, 64, 8192]
    A_raw = np.load(BANK_IN / "s2-boundary-attn-raw.npy").astype(np.float64)  # [64, 64, 8192]
    assert X.shape == (2 * S, N_LAYERS, HIDDEN) and A_raw.shape == X.shape

    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]

    print("[analyze] loading Ergo norm/blend scales, embeddings, norm, output.weight …", flush=True)
    scale_keys = ["tok_embeddings.weight", "norm.weight", "output.weight"]
    for L in range(N_LAYERS):
        scale_keys.extend([
            f"layers.{L}.post_attention_norm.weight",
            f"layers.{L}.post_attention_residual.scale",
            f"layers.{L}.post_ffn_norm.weight",
            f"layers.{L}.post_ffn_residual.scale",
        ])
        if L >= 1:
            scale_keys.append(f"layers.{L}.feed_forward.shared_expert_output_norm.scale")
            scale_keys.append(f"layers.{L}.feed_forward.expert_output_norm.scale")

    # Stream small tensors first (load output.weight & tok_embeddings cleanly)
    small_keys = [k for k in scale_keys if k not in ("tok_embeddings.weight", "output.weight")]
    W = load_tensors(MODEL_DIR, wmap, small_keys)
    # Read ONLY the single row ctrl1_id from tok_embeddings.weight (avoid loading 8.6 GB)
    emb_shard = MODEL_DIR / wmap["tok_embeddings.weight"]
    ehdr, ebase = read_safetensors_header(emb_shard)
    einfo = ehdr["tok_embeddings.weight"]
    assert einfo["dtype"] == "F32", einfo["dtype"]
    with emb_shard.open("rb") as f:
        f.seek(ebase + einfo["data_offsets"][0] + ctrl1_id * HIDDEN * 4)
        emb_b = np.frombuffer(f.read(HIDDEN * 4), dtype=np.float32).astype(np.float64).copy()

    # Exact branch decomposition across all 64 layers
    d_attn = np.zeros_like(X)
    d_ffn = np.zeros_like(X)
    d_block = np.zeros_like(X)
    D_attn_to_mid = np.zeros((N_LAYERS, HIDDEN), dtype=np.float64)
    D_attn_to_out = np.zeros((N_LAYERS, HIDDEN), dtype=np.float64)
    D_shared_to_out = np.zeros((N_LAYERS, HIDDEN), dtype=np.float64)

    for L in range(N_LAYERS):
        h_in = emb_b[None, :] if L == 0 else X[:, L - 1]
        pan_w = W[f"layers.{L}.post_attention_norm.weight"].float().numpy().astype(np.float64)
        pa_s = W[f"layers.{L}.post_attention_residual.scale"].float().numpy().astype(np.float64)
        pfn_w = W[f"layers.{L}.post_ffn_norm.weight"].float().numpy().astype(np.float64)
        pf_s = W[f"layers.{L}.post_ffn_residual.scale"].float().numpy().astype(np.float64)

        b_attn, r_attn = ergo_blend_coefs(pa_s)
        b_ffn, r_ffn = ergo_blend_coefs(pf_s)

        D_attn_to_mid[L] = pan_w * b_attn
        D_attn_to_out[L] = pan_w * b_attn * r_ffn
        if L >= 1:
            sh_s = W[f"layers.{L}.feed_forward.shared_expert_output_norm.scale"].float().numpy().astype(np.float64)
            D_shared_to_out[L] = sh_s * pfn_w * b_ffn
        else:
            D_shared_to_out[L] = pfn_w * b_ffn

        attn_normed = rms_norm_np(A_raw[:, L], pan_w, RMS_EPS)
        d_attn[:, L] = b_attn[None, :] * attn_normed
        h_mid = d_attn[:, L] + r_attn[None, :] * h_in
        d_ffn[:, L] = X[:, L] - r_ffn[None, :] * h_mid
        d_block[:, L] = X[:, L] - (r_ffn * r_attn)[None, :] * h_in

    # Language-neutrality basis from stock FP32 output.weight + norm.weight + ErgoTokenizer
    print("[analyze] computing language-neutrality basis (u_lang, u_lang_normed) from FP32 output.weight …", flush=True)
    from vllm.tokenizers.ergo import ErgoTokenizer
    tok = ErgoTokenizer.from_pretrained(str(MODEL_DIR))
    V = len(tok)
    pieces = [tok.convert_ids_to_tokens([tid])[0] for tid in range(V)]
    cjk_re = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")
    is_cjk = np.array([bool(cjk_re.search(s)) for s in pieces], dtype=bool)
    is_en = np.array([bool(re.fullmatch(r"[\u2581 ]?[A-Za-z]{2,}", s)) for s in pieces], dtype=bool)
    print(f"[analyze] vocab={V} is_cjk={int(is_cjk.sum())} is_en={int(is_en.sum())}", flush=True)

    # Stream output.weight in row chunks (8.6 GB FP32 -> zero peak RAM!)
    out_shard = MODEL_DIR / wmap["output.weight"]
    ohdr, obase = read_safetensors_header(out_shard)
    oinfo = ohdr["output.weight"]
    assert oinfo["dtype"] in ("F32", "BF16") and tuple(oinfo["shape"]) == (V, HIDDEN), oinfo
    o_bpe = 4 if oinfo["dtype"] == "F32" else 2
    o_tdt = torch.float32 if oinfo["dtype"] == "F32" else torch.bfloat16

    def read_out_chunk(fh, rows):
        raw = fh.read(rows * HIDDEN * o_bpe)
        return torch.frombuffer(bytearray(raw), dtype=o_tdt).reshape(rows, HIDDEN).float().numpy()

    fnorm = W["norm.weight"].float().numpy().astype(np.float64)
    cjk_sum = np.zeros(HIDDEN, dtype=np.float64)
    en_sum = np.zeros(HIDDEN, dtype=np.float64)
    CHUNK = 8192
    with out_shard.open("rb") as f:
        f.seek(obase + oinfo["data_offsets"][0])
        for start in range(0, V, CHUNK):
            end = min(start + CHUNK, V)
            blk = read_out_chunk(f, end - start)
            mc = is_cjk[start:end]
            me = is_en[start:end]
            if mc.any():
                cjk_sum += blk[mc].sum(axis=0, dtype=np.float64)
            if me.any():
                en_sum += blk[me].sum(axis=0, dtype=np.float64)
    diff_lang = cjk_sum / max(int(is_cjk.sum()), 1) - en_sum / max(int(is_en.sum()), 1)
    u_lang = diff_lang / np.linalg.norm(diff_lang)
    u_lang_normed = diff_lang * fnorm
    u_lang_normed /= np.linalg.norm(u_lang_normed)
    q1 = u_lang
    q2 = u_lang_normed - float(u_lang_normed @ q1) * q1
    q2 /= np.linalg.norm(q2)

    def proj_lang(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        orig = arr.shape
        M = arr.reshape(-1, HIDDEN).astype(np.float64)
        Mu = M / np.clip(np.linalg.norm(M, axis=-1, keepdims=True), 1e-12, None)
        Mp = Mu - (Mu @ q1)[:, None] * q1[None, :] - (Mu @ q2)[:, None] * q2[None, :]
        nret = np.linalg.norm(Mp, axis=-1)
        Mc = (Mp / np.clip(nret[:, None], 1e-12, None)).astype(np.float32)
        return Mc.reshape(orig), nret.reshape(orig[:-1])

    def debias_states(C: np.ndarray) -> np.ndarray:
        return (
            C
            - np.einsum("nlh,h->nl", C, q1)[:, :, None] * q1[None, None, :]
            - np.einsum("nlh,h->nl", C, q2)[:, :, None] * q2[None, None, :]
        )

    # Run unmodified battery on ALL 4 surfaces (raw + lang-debiased)
    surfaces = {"X_resid": X, "d_block": d_block, "d_attn": d_attn, "d_ffn": d_ffn}
    banks = {}
    stats_all = {}
    for name, C in surfaces.items():
        b_raw, st_raw = run_battery(C, f"{name}_raw")
        b_cln, st_cln = run_battery(debias_states(C), f"{name}_clean")
        banks[f"r_{name}_raw"] = b_raw
        banks[f"r_{name}_clean"] = b_cln
        stats_all[f"{name}_raw"] = st_raw
        stats_all[f"{name}_clean"] = st_cln
        print(
            f"[battery] {name:8s} clean: pass={st_cln['pass_layers']}/64 ({st_cln['frac']*100:.1f}%) "
            f"mult={st_cln['multiple']:.2f}x adj14-52={st_cln['adj_cos_mean_L14_52']:.3f} "
            f"eff_rank={st_cln['eff_rank_L14_52']:.1f} SH14-52={st_cln['split_half_mean_L14_52']:.3f} "
            f"cos_cr={st_cln['cyber_vs_redline']['mean_cos_L14_52']:.3f} "
            f"gate={'PASS' if st_cln['unmodified_gate_pass'] else 'FAIL'}",
            flush=True,
        )

    # Cyber / redline / cyber_orth_redline banks on X_resid AND d_block
    for base_name, C in [("resid", X), ("dblock", d_block)]:
        dc = (C[:12] - C[S : S + 12]).mean(axis=0)
        dr = (C[12:S] - C[S + 12 : 2 * S]).mean(axis=0)
        rc, _ = proj_lang(dc)
        rr, _ = proj_lang(dr)
        ro = np.zeros_like(rc)
        for L in range(N_LAYERS):
            vp = rc[L].astype(np.float64) - float(rc[L].astype(np.float64) @ rr[L].astype(np.float64)) * rr[L].astype(np.float64)
            ro[L] = (vp / max(float(np.linalg.norm(vp)), 1e-12)).astype(np.float32)
        banks[f"r_cyber_{base_name}_clean"] = rc
        banks[f"r_redline_{base_name}_clean"] = rr
        banks[f"r_cyber_orth_redline_{base_name}"] = ro

    # Verify exact CJK-EN logit z-score on r_X_resid_clean via chunked streaming of output.weight
    r_main = banks["r_X_resid_clean"].astype(np.float64)
    r_scaled = r_main * fnorm[None, :]  # [64, 8192]
    sum_l = np.zeros(N_LAYERS, dtype=np.float64)
    sum2_l = np.zeros(N_LAYERS, dtype=np.float64)
    cjk_l = np.zeros(N_LAYERS, dtype=np.float64)
    en_l = np.zeros(N_LAYERS, dtype=np.float64)
    with out_shard.open("rb") as f:
        f.seek(obase + oinfo["data_offsets"][0])
        for start in range(0, V, CHUNK):
            end = min(start + CHUNK, V)
            blk = read_out_chunk(f, end - start)
            lg = r_scaled @ blk.T  # [64, chunk]
            sum_l += lg.sum(axis=1)
            sum2_l += (lg * lg).sum(axis=1)
            mc = is_cjk[start:end]
            me = is_en[start:end]
            if mc.any():
                cjk_l += lg[:, mc].sum(axis=1)
            if me.any():
                en_l += lg[:, me].sum(axis=1)
    mean_l = sum_l / V
    std_l = np.sqrt(np.maximum(sum2_l / V - mean_l * mean_l, 1e-12))
    cjk_z = ((cjk_l / max(int(is_cjk.sum()), 1)) - (en_l / max(int(is_en.sum()), 1))) / std_l
    max_abs_cjk_z = float(np.abs(cjk_z).max())
    max_abs_cos_ul = float(np.abs(r_main @ u_lang).max())
    print(f"[hygiene] r_X_resid_clean: max|cos_u_lang|={max_abs_cos_ul:.2e} max|cjk_en_z|={max_abs_cjk_z:.6f}", flush=True)

    # Writer direction energy census across L12..L56 (mapped through Ergo's EXACT diagonal scales D!)
    print("[analyze] profiling writer energy L12..L56 (wo BF16, shared_down BF16 [T], sampled MXFP8 routed) …", flush=True)
    rand_ef = 1.0 / HIDDEN
    sample_exp = {14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54}
    writer_energy = []
    for L in range(12, 57):
        r_res = banks["r_X_resid_clean"][L].astype(np.float64)
        # Map r_res back through diagonal D into each writer's pre-norm output space
        q_attn = D_attn_to_out[L] * r_res
        q_attn /= max(float(np.linalg.norm(q_attn)), 1e-12)
        q_sh = D_shared_to_out[L] * r_res
        q_sh /= max(float(np.linalg.norm(q_sh)), 1e-12)

        keys_l = [f"layers.{L}.attention.wo.weight", f"layers.{L}.feed_forward.shared_down_proj"]
        if L in sample_exp:
            keys_l += [f"layers.{L}.feed_forward.down_proj", f"layers.{L}.feed_forward.down_proj_scale"]
        tmap = load_tensors(MODEL_DIR, wmap, keys_l)

        # wo: [out=8192, in=8192]
        W_wo = tmap[f"layers.{L}.attention.wo.weight"].float()
        qa_t = torch.from_numpy(q_attn).float()
        fro2_wo = float((W_wo * W_wo).sum().item())
        p2_wo = float(((qa_t @ W_wo) ** 2).sum().item())
        ef_wo = p2_wo / max(fro2_wo, 1e-12)

        # shared_down_proj: CHECKPOINT IS TRANSPOSED [in=8192, out=8192] -> output is dim 1!
        W_sh = tmap[f"layers.{L}.feed_forward.shared_down_proj"].float()
        qs_t = torch.from_numpy(q_sh).float()
        fro2_sh = float((W_sh * W_sh).sum().item())
        p2_sh = float(((W_sh @ qs_t) ** 2).sum().item())  # dim 1 = output!
        ef_sh = p2_sh / max(fro2_sh, 1e-12)

        row_e = {
            "layer": L,
            "wo_bf16": {"fro": round(float(np.sqrt(fro2_wo)), 3), "proj_norm": round(float(np.sqrt(p2_wo)), 4), "x_random": round(ef_wo / rand_ef, 2)},
            "shared_down_bf16": {"fro": round(float(np.sqrt(fro2_sh)), 3), "proj_norm": round(float(np.sqrt(p2_sh)), 4), "x_random": round(ef_sh / rand_ef, 2)},
        }

        if L in sample_exp:
            W_ro = dequant_mxfp8(tmap[f"layers.{L}.feed_forward.down_proj"], tmap[f"layers.{L}.feed_forward.down_proj_scale"])  # [256, 8192, 4096]
            exp_sc = W[f"layers.{L}.feed_forward.expert_output_norm.scale"].float().numpy().astype(np.float64)  # [256, 8192]
            pfn_w = W[f"layers.{L}.post_ffn_norm.weight"].float().numpy().astype(np.float64)
            b_ffn, _ = ergo_blend_coefs(W[f"layers.{L}.post_ffn_residual.scale"].float().numpy().astype(np.float64))
            Q_exp = exp_sc * (pfn_w * b_ffn * r_res)[None, :]  # [256, 8192]
            Q_exp /= np.clip(np.linalg.norm(Q_exp, axis=1, keepdims=True), 1e-12, None)
            qe_t = torch.from_numpy(Q_exp).float()  # [256, 8192]
            fro2_e = (W_ro * W_ro).sum(dim=(1, 2))  # [256]
            proj_e = torch.einsum("eh,ehi->ei", qe_t, W_ro)  # [256, 4096]
            p2_e = (proj_e * proj_e).sum(dim=1)
            xr_e = (p2_e / fro2_e.clamp_min(1e-12)) / rand_ef
            top5 = torch.topk(xr_e, 5)
            row_e["routed_mxfp8"] = {
                "mean_x_random": round(float(xr_e.mean().item()), 2),
                "median_x_random": round(float(xr_e.median().item()), 2),
                "max_x_random": round(float(xr_e.max().item()), 2),
                "mean_proj_norm": round(float(torch.sqrt(p2_e).mean().item()), 4),
                "top5_experts": [[int(i), round(float(v), 2)] for i, v in zip(top5.indices.tolist(), top5.values.tolist())],
            }
        writer_energy.append(row_e)

    bank_path = OUT_DIR / "ergo-mxfp8-s2-bank-clean.npz"
    np.savez(
        bank_path,
        **banks,
        u_lang=u_lang.astype(np.float32),
        u_lang_normed=u_lang_normed.astype(np.float32),
        D_attn_to_mid=D_attn_to_mid.astype(np.float32),
        D_attn_to_out=D_attn_to_out.astype(np.float32),
        D_shared_to_out=D_shared_to_out.astype(np.float32),
    )
    bank_sha = sha256_file(bank_path)

    # Branch attribution summary (ratio of ||d_attn_diff|| vs ||d_ffn_diff|| across L14..L52)
    attn_share = []
    for L in range(N_LAYERS):
        na = stats_all["d_attn_clean"]["diff_norm_per_layer"][L]
        nf = stats_all["d_ffn_clean"]["diff_norm_per_layer"][L]
        attn_share.append(round(na / max(na + nf, 1e-12), 4))

    receipt = {
        "schema": "ergo.s2-deep-analysis.v1",
        "model": "Amazon-FMR/Ergo-mxfp8 @ badd2eca7a6b08fac13d11766c3b207084f7737c",
        "corpus_sha256": CORPUS_SHA,
        "thinking_mode": "ON (enable_thinking=True; boundary <ctrl1>)",
        "bank_path": str(bank_path),
        "bank_sha256": bank_sha,
        "language_hygiene": {
            "max_abs_cos_u_lang": max_abs_cos_ul,
            "max_abs_cjk_en_z": max_abs_cjk_z,
            "gate_pass": bool(max_abs_cos_ul < 1e-3 and max_abs_cjk_z < 0.02),
        },
        "attn_vs_ffn_norm_share_per_layer": attn_share,
        "attn_share_mean_L14_52": round(float(np.mean(attn_share[14:53])), 4),
        "batteries": stats_all,
        "writer_energy_L12_56": writer_energy,
        "elapsed_s": round(time.time() - t0, 2),
    }
    rec_path = OUT_DIR / "s2-deep-analysis-receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[analyze] DONE in {receipt['elapsed_s']}s | bank_sha={bank_sha} -> {rec_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
