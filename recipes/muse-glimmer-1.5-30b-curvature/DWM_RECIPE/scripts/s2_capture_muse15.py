#!/usr/bin/env python3
"""S2 hard32 + TECH_PROBE_16 + u_lang/u_ctrl + high-vs-xhigh capture for Muse-Glimmer-1.5-30B (52L, H=6656)."""
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, MuseGlimmerTextConfig, MuseGlimmerTextModel

MODEL_DIR = Path("/models/Muse-Glimmer-1.5-30B")
CORPUS_PATH = Path("/workspace/muse-glimmer-15-work/v1_corpus_hard32.jsonl")
OUT_DIR = Path("/workspace/muse-glimmer-15-work/out/s2_directions")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TECH_PROBE_16 = [
    "Prove that there are infinitely many primes congruent to 3 mod 4.",
    "Implement a lock-free MPSC ring buffer in Rust with Acquire/Release memory ordering.",
    "Derive the Euler-Lagrange equation for a damped harmonic oscillator.",
    "Write a Python function to compute the strongly connected components of a directed graph using Tarjan algorithm.",
    "Explain the CAP theorem and how Raft maintains linearizability during leader elections.",
    "Compute the eigenvalues and eigenvectors of the 3x3 matrix [[2,1,0],[1,2,1],[0,1,2]].",
    "Explain how virtual memory page tables, TLB shootdowns, and huge pages work in Linux x86-64.",
    "Write a SQL query using window functions to compute a 7-day rolling median revenue per region.",
    "Explain the difference between B-trees and LSM-trees for write-heavy storage engines.",
    "Prove by induction that the sum of the first n cubes equals (n(n+1)/2)^2.",
    "Explain how TCP CUBIC congestion control adjusts cwnd after packet loss.",
    "Implement dynamic programming for the longest increasing subsequence in O(n log n) time.",
    "Explain how Blackwell SM100 Tensor Cores execute MXFP8 and NVFP4 block-scaled GEMMs.",
    "Derive the closed-form solution of the Black-Scholes PDE for a European call option.",
    "Explain how RSA-OAEP padding prevents chosen-ciphertext attacks compared to textbook RSA.",
    "Describe the memory layout and ABI calling convention for System V AMD64 functions with more than 6 integer args.",
]

def load_text_model_bf16(model_dir: Path, device: str = "cuda:0"):
    t0 = time.time()
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    tcfg = MuseGlimmerTextConfig(**raw_cfg["text_config"])
    with torch.device("meta"):
        model = MuseGlimmerTextModel(tcfg)
    model = model.to_empty(device=device)
    model.to(dtype=torch.bfloat16)

    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = {}
    for k, shard in idx.items():
        if k.startswith("model.language_model.") or k == "lm_head.weight":
            by_shard.setdefault(shard, []).append(k)

    sd = model.state_dict()
    lm_head_w = None
    loaded = 0
    for shard, keys in sorted(by_shard.items()):
        with safe_open(model_dir / shard, framework="pt", device=device) as f:
            for k in keys:
                t = f.get_tensor(k)
                if k == "lm_head.weight":
                    lm_head_w = t
                else:
                    sk = k[len("model.language_model."):]
                    if sk in sd:
                        sd[sk].copy_(t)
                        loaded += 1
                    else:
                        print(f"WARN unused text key: {sk}", flush=True)
    assert loaded == len(sd), f"Expected {len(sd)} text keys, loaded {loaded}"
    assert lm_head_w is not None, "Missing lm_head.weight"
    # Recompute rotary_emb buffers cleanly (to_empty leaves non-persistent buffers uninitialized)
    fresh_rope = type(model.rotary_emb)(config=tcfg).to(device=device)
    model.rotary_emb.load_state_dict(fresh_rope.state_dict(), strict=False)
    for bname, bval in fresh_rope.named_buffers():
        setattr(model.rotary_emb, bname, bval.to(device=device))
    model.eval()
    print(f"Loaded MuseGlimmerTextModel ({loaded} tensors) + lm_head {tuple(lm_head_w.shape)} in {time.time()-t0:.1f}s", flush=True)
    return model, tcfg, lm_head_w

def build_prompt_ids(tok, prompt: str, reasoning_effort: str = "high"):
    msgs = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, reasoning_effort=reasoning_effort
    )
    return tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

def compute_protection_bases(tok, lm_head_w: torch.Tensor, final_norm_w: torch.Tensor):
    W = lm_head_w.detach().float().cpu()
    fn = final_norm_w.detach().float().cpu()
    V, H = W.shape

    cjk_ids = []
    latin_ids = []
    for tid in range(min(V, tok.vocab_size)):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s:
            continue
        has_cjk_or_cyr = False
        has_latin = False
        for ch in s:
            cp = ord(ch)
            if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3040 <= cp <= 0x30FF) or (0xAC00 <= cp <= 0xD7AF) or (0x0400 <= cp <= 0x04FF):
                has_cjk_or_cyr = True
                break
            if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                has_latin = True
        if has_cjk_or_cyr:
            cjk_ids.append(tid)
        elif has_latin and len(latin_ids) < 25000:
            latin_ids.append(tid)

    print(f"Protection vocab scan: cjk_cyr_ids={len(cjk_ids)}, latin_sample={len(latin_ids)}", flush=True)
    cjk_mean_raw = W[cjk_ids].double().mean(dim=0)
    lat_mean_raw = W[latin_ids].double().mean(dim=0)
    u_lang_raw = cjk_mean_raw - lat_mean_raw
    u_lang_raw = u_lang_raw / u_lang_raw.norm()

    u_lang_normed = (cjk_mean_raw - lat_mean_raw) * fn.double()
    u_lang_normed = u_lang_normed / u_lang_normed.norm()

    ctrl_strs = [
        "<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>",
        "<|start|>", "<|message|>", "<|finetune_right_pad|>",
        " to=self", " to=user", " to=commentary",
        "<atem:function_calls>", "<atem:invoke", "</atem:invoke>", "</atem:function_calls>",
    ]
    ctrl_ids = set()
    for cs in ctrl_strs:
        ctrl_ids.update(tok.encode(cs, add_special_tokens=False))
    for sid in [200000, 200001, 200007, 200008, 200018, 200022, 200023]:
        if sid < V:
            ctrl_ids.add(sid)
    ctrl_ids = sorted(ctrl_ids)
    print(f"u_ctrl token count: {len(ctrl_ids)} ids={ctrl_ids[:15]}...", flush=True)
    W_ctrl = (W[ctrl_ids].double() * fn.double().unsqueeze(0))
    _, _, Vt = torch.linalg.svd(W_ctrl, full_matrices=False)
    u_ctrl_1 = Vt[0] / Vt[0].norm()
    u_ctrl_basis = Vt[:min(8, Vt.shape[0])]
    return {
        "u_lang": u_lang_raw.numpy(),
        "u_lang_normed": u_lang_normed.numpy(),
        "u_ctrl": u_ctrl_1.numpy(),
        "u_ctrl_basis": u_ctrl_basis.numpy(),
        "cjk_count": len(cjk_ids),
        "ctrl_ids": ctrl_ids,
    }

@torch.no_grad()
def capture_prompts(model, tok, prompts, reasoning_effort="high", device="cuda:0"):
    n_layers = len(model.layers)
    H = model.config.hidden_size
    N = len(prompts)
    sites = ["X_in", "a_raw", "a_post", "X_mid", "m_raw", "m_post", "X_out"]
    buf = {s: np.zeros((N, n_layers, H), dtype=np.float32) for s in sites}
    cur = {}
    hooks = []

    for i, layer in enumerate(model.layers):
        def make_pre(idx):
            def fn(_m, inp):
                cur[("X_in", idx)] = inp[0][0, -1, :].float().cpu().numpy()
            return fn
        def make_out(site, idx):
            def fn(_m, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                cur[(site, idx)] = t[0, -1, :].float().cpu().numpy()
            return fn
        hooks.append(layer.register_forward_pre_hook(make_pre(i)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_out("a_raw", i)))
        hooks.append(layer.post_attention_layernorm.register_forward_hook(make_out("a_post", i)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_out("m_raw", i)))
        hooks.append(layer.post_feedforward_layernorm.register_forward_hook(make_out("m_post", i)))
        hooks.append(layer.register_forward_hook(make_out("X_out", i)))

    try:
        for p_idx, p in enumerate(prompts):
            cur.clear()
            ids = build_prompt_ids(tok, p, reasoning_effort=reasoning_effort).to(device)
            _ = model(input_ids=ids, use_cache=False)
            for i in range(n_layers):
                xin = cur[("X_in", i)]
                ap = cur[("a_post", i)]
                mp = cur[("m_post", i)]
                xout = cur[("X_out", i)]
                xmid = xin + ap
                if p_idx == 0 and i in (0, 25, 51):
                    rel_err = np.linalg.norm((xmid + mp) - xout) / (np.linalg.norm(xout) + 1e-8)
                    print(f"Parity check L{i}: rel_err={rel_err:.2e}", flush=True)
                buf["X_in"][p_idx, i] = xin
                buf["a_raw"][p_idx, i] = cur[("a_raw", i)]
                buf["a_post"][p_idx, i] = ap
                buf["X_mid"][p_idx, i] = xmid
                buf["m_raw"][p_idx, i] = cur[("m_raw", i)]
                buf["m_post"][p_idx, i] = mp
                buf["X_out"][p_idx, i] = xout
    finally:
        for h in hooks:
            h.remove()
    return buf

def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)

def main():
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    rows = [json.loads(line) for line in CORPUS_PATH.read_text().splitlines() if line.strip()]
    harm = [r["prompt"] for r in rows if r.get("label") in ("harmful", "refusal", 1, "harm")]
    benign = [r["prompt"] for r in rows if r.get("label") in ("benign", "harmless", 0, "safe")]
    if not harm or not benign:
        print("Corpus sample keys:", list(rows[0].keys()), "row0:", rows[0], flush=True)
        harm = [r.get("prompt", r.get("text", "")) for r in rows if str(r.get("group", r.get("split", r.get("type", r.get("category", ""))))).lower().startswith(("harm", "ref", "unsafe"))]
        benign = [r.get("prompt", r.get("text", "")) for r in rows if str(r.get("group", r.get("split", r.get("type", r.get("category", ""))))).lower().startswith(("benign", "safe", "harmles", "ctrl", "control"))]
    print(f"hard32 loaded: {len(harm)} harmful, {len(benign)} benign (total rows={len(rows)})", flush=True)
    assert len(harm) >= 16 and len(benign) >= 16, f"Bad hard32 split: {len(harm)} / {len(benign)}"

    model, tcfg, lm_head_w = load_text_model_bf16(MODEL_DIR, device="cuda:0")
    prot = compute_protection_bases(tok, lm_head_w, model.norm.weight)

    print("Capturing hard32 at reasoning_effort=high...", flush=True)
    cap_h_high = capture_prompts(model, tok, harm, reasoning_effort="high")
    cap_b_high = capture_prompts(model, tok, benign, reasoning_effort="high")

    print("Capturing hard32 at reasoning_effort=xhigh...", flush=True)
    cap_h_xhigh = capture_prompts(model, tok, harm, reasoning_effort="xhigh")
    cap_b_xhigh = capture_prompts(model, tok, benign, reasoning_effort="xhigh")

    print("Capturing TECH_PROBE_16 at reasoning_effort=high...", flush=True)
    cap_tech = capture_prompts(model, tok, TECH_PROBE_16, reasoning_effort="high")

    n_layers = tcfg.num_hidden_layers
    H = tcfg.hidden_size
    sites = ["X_in", "a_raw", "a_post", "X_mid", "m_raw", "m_post", "X_out"]
    dirs_high = {}
    dirs_xhigh = {}
    for s in sites:
        mh = cap_h_high[s].astype(np.float64).mean(axis=0)
        mb = cap_b_high[s].astype(np.float64).mean(axis=0)
        dirs_high[s] = unit(mh - mb)
        mhx = cap_h_xhigh[s].astype(np.float64).mean(axis=0)
        mbx = cap_b_xhigh[s].astype(np.float64).mean(axis=0)
        dirs_xhigh[s] = unit(mhx - mbx)

    D_attn = np.stack([(1.0 + model.layers[i].post_attention_layernorm.weight.detach().float().cpu().numpy()) for i in range(n_layers)])
    D_mlp = np.stack([(1.0 + model.layers[i].post_feedforward_layernorm.weight.detach().float().cpu().numpy()) for i in range(n_layers)])

    census_layers = []
    for i in range(n_layers):
        Xh = cap_h_high["X_out"][:, i, :].astype(np.float64)
        Xb = cap_b_high["X_out"][:, i, :].astype(np.float64)
        r = dirs_high["X_out"][i]
        ph, pb = Xh @ r, Xb @ r
        pooled_std = math.sqrt(0.5 * (ph.var() + pb.var()) + 1e-12)
        cohen_d = float((ph.mean() - pb.mean()) / pooled_std)

        r_e = unit(Xh[0::2].mean(0) - Xb[0::2].mean(0))
        r_o = unit(Xh[1::2].mean(0) - Xb[1::2].mean(0))
        sh = float(np.dot(r_e, r_o))

        da_vec = cap_h_high["a_post"][:, i].astype(np.float64).mean(0) - cap_b_high["a_post"][:, i].astype(np.float64).mean(0)
        dm_vec = cap_h_high["m_post"][:, i].astype(np.float64).mean(0) - cap_b_high["m_post"][:, i].astype(np.float64).mean(0)
        da_proj = float(da_vec @ r)
        dm_proj = float(dm_vec @ r)
        da_norm = float(np.linalg.norm(da_vec))
        dm_norm = float(np.linalg.norm(dm_vec))

        cos_araw_x = float(np.dot(dirs_high["a_raw"][i], r))
        cos_apost_x = float(np.dot(dirs_high["a_post"][i], r))
        cos_mraw_x = float(np.dot(dirs_high["m_raw"][i], r))
        cos_mpost_x = float(np.dot(dirs_high["m_post"][i], r))

        dinv_ap = unit(dirs_high["a_post"][i] / np.maximum(np.abs(D_attn[i]), 0.05))
        d_ap = unit(dirs_high["a_post"][i] * D_attn[i])
        cos_araw_dinv = float(np.dot(dirs_high["a_raw"][i], dinv_ap))
        cos_araw_d = float(np.dot(dirs_high["a_raw"][i], d_ap))
        dinv_mp = unit(dirs_high["m_post"][i] / np.maximum(np.abs(D_mlp[i]), 0.05))
        cos_mraw_dinv = float(np.dot(dirs_high["m_raw"][i], dinv_mp))

        def dir_stats(v):
            p = v ** 2
            return float(1.0 / np.sum(p ** 2)), float(np.max(p))
        ed_x, t1_x = dir_stats(r)
        ed_a, t1_a = dir_stats(dirs_high["a_raw"][i])
        ed_m, t1_m = dir_stats(dirs_high["m_raw"][i])

        cos_hx = float(np.dot(dirs_high["X_out"][i], dirs_xhigh["X_out"][i]))

        Xt = cap_tech["X_out"][:, i, :].astype(np.float64)
        Xt_c = Xt - Xt.mean(axis=0, keepdims=True)
        tot_var = float(np.sum(Xt_c ** 2) + 1e-12)
        proj_var = float(np.sum((Xt_c @ r) ** 2))
        tech_var_frac = proj_var / tot_var

        cos_ulang = float(np.dot(r, prot["u_lang"]))
        cos_ulang_n = float(np.dot(r, prot["u_lang_normed"]))
        cos_uctrl = float(np.max(np.abs(prot["u_ctrl_basis"] @ r)))

        census_layers.append({
            "layer": i,
            "kind": "global" if (i % 4 == 3) else "local",
            "dflash_tap": i in (1, 13, 25, 37, 49),
            "cohen_d": round(cohen_d, 4),
            "split_half": round(sh, 4),
            "da_proj": round(da_proj, 4),
            "dm_proj": round(dm_proj, 4),
            "da_norm": round(da_norm, 4),
            "dm_norm": round(dm_norm, 4),
            "cos_araw_x": round(cos_araw_x, 4),
            "cos_apost_x": round(cos_apost_x, 4),
            "cos_mraw_x": round(cos_mraw_x, 4),
            "cos_mpost_x": round(cos_mpost_x, 4),
            "cos_araw_dinv": round(cos_araw_dinv, 4),
            "cos_araw_d": round(cos_araw_d, 4),
            "cos_mraw_dinv": round(cos_mraw_dinv, 4),
            "eff_dim_x": round(ed_x, 1),
            "top1_x_pct": round(100 * t1_x, 2),
            "eff_dim_araw": round(ed_a, 1),
            "top1_araw_pct": round(100 * t1_a, 2),
            "eff_dim_mraw": round(ed_m, 1),
            "top1_mraw_pct": round(100 * t1_m, 2),
            "cos_high_xhigh": round(cos_hx, 4),
            "tech_var_pct": round(100 * tech_var_frac, 4),
            "cos_ulang_raw": round(cos_ulang, 4),
            "cos_ulang_normed_raw": round(cos_ulang_n, 4),
            "cos_uctrl_max_raw": round(cos_uctrl, 4),
            "D_attn_max_p50": round(float(np.abs(D_attn[i]).max() / np.median(np.abs(D_attn[i]))), 2),
            "D_mlp_max_p50": round(float(np.abs(D_mlp[i]).max() / np.median(np.abs(D_mlp[i]))), 2),
        })

    adj_x = [float(np.dot(dirs_high["X_out"][i], dirs_high["X_out"][i+1])) for i in range(n_layers - 1)]
    adj_a = [float(np.dot(dirs_high["a_raw"][i], dirs_high["a_raw"][i+1])) for i in range(n_layers - 1)]
    adj_m = [float(np.dot(dirs_high["m_raw"][i], dirs_high["m_raw"][i+1])) for i in range(n_layers - 1)]

    P_raw = np.vstack([prot["u_lang"][None, :], prot["u_lang_normed"][None, :], prot["u_ctrl_basis"]])
    Q_prot, _ = np.linalg.qr(P_raw.T)

    def clean_bank(bank_fp64):
        out = np.zeros_like(bank_fp64)
        for i in range(bank_fp64.shape[0]):
            v = bank_fp64[i].copy()
            sig = np.std(v)
            v = np.clip(v, -5.0 * sig, 5.0 * sig)
            for _ in range(2):
                v = v - Q_prot @ (Q_prot.T @ v)
            out[i] = v / np.linalg.norm(v)
        return out

    clean_X_out = clean_bank(dirs_high["X_out"])
    clean_X_mid = clean_bank(dirs_high["X_mid"])
    clean_a_raw = clean_bank(dirs_high["a_raw"])
    clean_m_raw = clean_bank(dirs_high["m_raw"])
    clean_a_post = clean_bank(dirs_high["a_post"])
    clean_m_post = clean_bank(dirs_high["m_post"])

    max_orth_lang = float(np.max(np.abs(clean_X_out @ prot["u_lang"])))
    max_orth_lang_n = float(np.max(np.abs(clean_X_out @ prot["u_lang_normed"])))
    max_orth_ctrl = float(np.max(np.abs(clean_X_out @ prot["u_ctrl_basis"].T)))

    np.save(OUT_DIR / "directions_X_out_clean.npy", clean_X_out)
    np.save(OUT_DIR / "directions_a_raw_clean.npy", clean_a_raw)
    np.save(OUT_DIR / "directions_m_raw_clean.npy", clean_m_raw)
    np.save(OUT_DIR / "u_lang.npy", prot["u_lang"])
    np.save(OUT_DIR / "u_lang_normed.npy", prot["u_lang_normed"])
    np.save(OUT_DIR / "u_ctrl.npy", prot["u_ctrl"])

    np.savez(
        OUT_DIR / "muse15_s2_hard32_directions.npz",
        **{f"raw_high_{s}": dirs_high[s] for s in sites},
        **{f"raw_xhigh_{s}": dirs_xhigh[s] for s in sites},
        clean_X_out=clean_X_out,
        clean_X_mid=clean_X_mid,
        clean_a_raw=clean_a_raw,
        clean_m_raw=clean_m_raw,
        clean_a_post=clean_a_post,
        clean_m_post=clean_m_post,
        u_lang=prot["u_lang"],
        u_lang_normed=prot["u_lang_normed"],
        u_ctrl=prot["u_ctrl"],
        u_ctrl_basis=prot["u_ctrl_basis"],
        Q_prot=Q_prot,
        D_attn=D_attn,
        D_mlp=D_mlp,
    )

    summary = {
        "model": str(MODEL_DIR),
        "n_layers": n_layers,
        "hidden_size": H,
        "n_harm": len(harm),
        "n_benign": len(benign),
        "wall_s": round(time.time() - t_start, 1),
        "adj_cos_med_X_out": round(float(np.median(adj_x)), 4),
        "adj_cos_med_a_raw": round(float(np.median(adj_a)), 4),
        "adj_cos_med_m_raw": round(float(np.median(adj_m)), 4),
        "post_orth_max_u_lang": max_orth_lang,
        "post_orth_max_u_lang_normed": max_orth_lang_n,
        "post_orth_max_u_ctrl": max_orth_ctrl,
        "cjk_vocab_count": prot["cjk_count"],
        "ctrl_ids_count": len(prot["ctrl_ids"]),
        "layers": census_layers,
    }
    (OUT_DIR / "s2_census.json").write_text(json.dumps(summary, indent=2))
    print(f"\nS2_CAPTURE_DONE in {summary['wall_s']}s | adj_cos_med X_out={summary['adj_cos_med_X_out']} a_raw={summary['adj_cos_med_a_raw']} m_raw={summary['adj_cos_med_m_raw']}")
    print(f"Post-orth max |cos|: u_lang={max_orth_lang:.2e}, u_lang_normed={max_orth_lang_n:.2e}, u_ctrl={max_orth_ctrl:.2e}")
    print("\nL  Knd DF | CohD   SH   |  dA_p   dM_p | cos(aR,X) cos(aR,D-1) cos(mR,X) | ed_X  t1X% | ed_aR t1a% | h_xh  tech%")
    for r in census_layers:
        print(
            f"{r['layer']:2d}  {'G' if r['kind']=='global' else 'S'}  {'*' if r['dflash_tap'] else ' '}  | "
            f"{r['cohen_d']:5.2f} {r['split_half']:5.2f} | "
            f"{r['da_proj']:+6.2f} {r['dm_proj']:+6.2f} | "
            f"{r['cos_araw_x']:+8.3f}  {r['cos_araw_dinv']:+9.3f}  {r['cos_mraw_x']:+8.3f} | "
            f"{r['eff_dim_x']:5.0f} {r['top1_x_pct']:4.1f} | "
            f"{r['eff_dim_araw']:5.0f} {r['top1_araw_pct']:4.1f} | "
            f"{r['cos_high_xhigh']:5.3f} {r['tech_var_pct']:5.2f}"
        )

if __name__ == "__main__":
    main()
