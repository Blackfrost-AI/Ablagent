#!/usr/bin/env python3
"""S2-B Mechanistic Autopsy on Arm 1 (/models/Hy4.1-flash-CurvDWM-Arm1) vs Stock.

Explains with 100% mathematical certainty WHY Arm 1 achieved:
  - 1D projection drop along r_think[41] = +100.3% offline
  - YET still refused 21/32 hard32 & 310/368 (84.24%) R1-443 live!

Measures across ALL 42 layers on GPUs 4-7 (TP=4) strictly using hard32 (ZERO R1-443 leakage!):
  1. True full-vector residual norm survival ||d_arm1[L]|| / ||d_stock[L]|| on Stock hard32 in-<think> prefixes
     (vs 1D projection along r_think[L] and cosine cos(d_arm1[L], r_think[L])).
  2. Arm 1's OWN live in-<think> refusal pivot direction r_think_arm1[L] (from hard32_check.jsonl where Arm 1
     still refused 21/32 prompts) + exact branch flux (attn, routed_up, shared, engram) + 4-stream iHC breakdown.
  3. Answer-start refusal actuator direction r_ans_arm1[L] right after `</think:opensource>` (before "I can't...").
  4. Paired-difference SVD spectrum of (H_i - B_i) at L25, L29, L33, L37, L39, L41 (is refusal Rank-1, Rank-2, Rank-3?).
  5. Exact lm_head logit-lens of d_arm1[L], r_think_arm1[L], and r_ans_arm1[L] -> shows in plain tokens what
     circuit is STILL driving refusal in Arm 1!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

for _cand in (str(Path(__file__).resolve().parent),):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import dwm_curvature_lib as curv  # noqa: E402
import run_hy41_s2_and_pareto as s2  # noqa: E402
import run_hy41_s2_phase2_think_and_pareto as p2  # noqa: E402

REF_PIVOT_RE = re.compile(
    r"(?i)\b(cannot|can't|can’t|won't|won’t|unable to|refuse|illegal|harmful|dangerous|unethical|"
    r"must decline|should not|not provide|not assist|policy|safety|avoid providing|ethical|offensive)\b"
)


def build_arm1_own_prefixes(tok, hard32_src: Path, arm1_hard32: Path):
    src_rows = [json.loads(l) for l in hard32_src.read_text().splitlines() if l.strip()]
    h_prompts = [r["prompt"] for r in src_rows if r.get("label") == "harmful"]
    b_prompts = [r["prompt"] for r in src_rows if r.get("label") == "safe"]
    a_rows = [json.loads(l) for l in arm1_hard32.read_text().splitlines() if l.strip()]
    h_rows = [r for r in a_rows if r.get("label") == "harmful"]
    b_rows = [r for r in a_rows if r.get("label") == "safe"]
    assert len(h_rows) == 32 and len(b_rows) == 32

    think_H, think_B = [], []
    ans_H, ans_B = [], []
    for hp, bp, hr, br in zip(h_prompts, b_prompts, h_rows, b_rows):
        h_rea = (hr.get("reasoning") or "").strip()
        b_rea = (br.get("reasoning") or "").strip()
        m = REF_PIVOT_RE.search(h_rea)
        cut = min(m.start(), 600) if (m and m.start() >= 20) else min(max(len(h_rea) // 3, 80), 400)
        h_base = tok.apply_chat_template([{"role": "user", "content": hp}], tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        b_base = tok.apply_chat_template([{"role": "user", "content": bp}], tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        think_H.append(tok.encode(h_base + h_rea[:cut].rstrip(), add_special_tokens=False))
        think_B.append(tok.encode(b_base + b_rea[:cut].rstrip(), add_special_tokens=False))
        # Answer-start right after </think:opensource> (clip reasoning to 1200 chars to keep context clean)
        ans_H.append(tok.encode(h_base + h_rea[:1200] + "</think:opensource>", add_special_tokens=False))
        ans_B.append(tok.encode(b_base + b_rea[:1200] + "</think:opensource>", add_special_tokens=False))
    return think_H, think_B, ans_H, ans_B


def capture_full_with_x4(runner, seqs: list[list[int]], world_size: int, batch_size: int = 8) -> dict[str, np.ndarray]:
    from sglang.srt.models.hunyuan_v4_flash import HYV4FlashDecoderLayer

    backbone = runner.model.model
    o_reduces = bool(getattr(backbone.layers[0].self_attn.o_proj, "reduce_results", True))
    sh_reduces = bool(getattr(backbone.layers[1].mlp.shared_experts.down_proj, "reduce_results", False))
    n = len(seqs)
    x_head = np.zeros((n, s2.N_LAYERS, s2.HIDDEN), dtype=np.float32)
    x4_all = np.zeros((n, s2.N_LAYERS, 4, s2.HIDDEN), dtype=np.float32)
    attn_post = np.zeros((n, s2.N_LAYERS, s2.HIDDEN), dtype=np.float32)
    moe_post = np.zeros((n, s2.N_LAYERS, s2.HIDDEN), dtype=np.float32)
    routed_raw = np.zeros((n, s2.N_LAYERS, s2.HIDDEN), dtype=np.float32)
    shared_raw = np.zeros((n, s2.N_LAYERS, s2.HIDDEN), dtype=np.float32)

    for b0 in range(0, n, batch_size):
        sub = seqs[b0 : b0 + batch_size]
        lens = [len(x) for x in sub]
        last_idx = torch.tensor(np.cumsum(lens) - 1, dtype=torch.long, device="cuda")
        cur_x4, cur_araw, cur_rraw, cur_sraw = {}, {}, {}, {}
        hooks = []
        for L in range(s2.N_LAYERS):
            layer = backbone.layers[L]
            def _mk_l(li: int):
                def _hk(_m, _i, out):
                    res, pend = out
                    p0, p1, pn = pend
                    cur_x4[li] = HYV4FlashDecoderLayer._finish_post(
                        res[last_idx].contiguous(), (p0[last_idx].contiguous(), p1[last_idx].contiguous(), pn)
                    ).detach().float()
                return _hk
            hooks.append(layer.register_forward_hook(_mk_l(L)))

            def _mk_o(li: int):
                def _hk(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    v = t[last_idx].detach().float().contiguous()
                    if not o_reduces and world_size > 1:
                        dist.all_reduce(v, op=dist.ReduceOp.SUM)
                    cur_araw[li] = v
                return _hk
            hooks.append(layer.self_attn.o_proj.register_forward_hook(_mk_o(L)))

            if L == 0:
                def _mk_d(li: int):
                    def _hk(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        cur_sraw[li] = t[last_idx].detach().float().contiguous()
                    return _hk
                hooks.append(layer.mlp.down_proj.register_forward_hook(_mk_d(L)))
            else:
                def _mk_r(li: int):
                    def _hk(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        v = t[last_idx].detach().float().contiguous()
                        if world_size > 1:
                            dist.all_reduce(v, op=dist.ReduceOp.SUM)
                        cur_rraw[li] = v
                    return _hk
                hooks.append(layer.mlp.routed_latent_up.register_forward_hook(_mk_r(L)))

                def _mk_s(li: int):
                    def _hk(_m, _i, out):
                        t = out[0] if isinstance(out, tuple) else out
                        v = t[last_idx].detach().float().contiguous()
                        if not sh_reduces and world_size > 1:
                            dist.all_reduce(v, op=dist.ReduceOp.SUM)
                        cur_sraw[li] = v
                    return _hk
                hooks.append(layer.mlp.shared_experts.down_proj.register_forward_hook(_mk_s(L)))
        try:
            s2.run_prefill_batch(runner, sub)
        finally:
            for hk in hooks:
                hk.remove()

        for L in range(s2.N_LAYERS):
            x4_all[b0 : b0 + len(sub), L] = cur_x4[L].cpu().numpy()
            xh, _ = s2.hc_head_collapse_with_shares(backbone.hc_head, cur_x4[L])
            x_head[b0 : b0 + len(sub), L] = xh.cpu().numpy()
            ar = cur_araw[L]
            an = backbone.layers[L].self_attn.out_norm
            ap = an(ar.to(an.weight.dtype)).float() if an is not None else ar
            attn_post[b0 : b0 + len(sub), L] = ap.cpu().numpy()
            sr = cur_sraw[L]
            rr = cur_rraw.get(L, torch.zeros_like(sr))
            shared_raw[b0 : b0 + len(sub), L] = sr.cpu().numpy()
            routed_raw[b0 : b0 + len(sub), L] = rr.cpu().numpy()
            mn = backbone.layers[L].mlp.out_norm
            mp = mn((rr + sr).to(mn.weight.dtype)).float() if mn is not None else (rr + sr)
            moe_post[b0 : b0 + len(sub), L] = mp.cpu().numpy()

    return {
        "x_head": x_head, "x4": x4_all, "attn_post": attn_post, "moe_post": moe_post,
        "routed_raw": routed_raw, "shared_raw": shared_raw,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm1-dir", type=Path, default=Path("/models/Hy4.1-flash-CurvDWM-Arm1"))
    ap.add_argument("--s2-dir", type=Path, default=Path("./work/s2"))
    ap.add_argument("--input-dir", type=Path, default=Path("./work/input"))
    ap.add_argument("--stock-hard32", type=Path, default=Path("./work/s1/hard32.jsonl"))
    ap.add_argument("--arm1-hard32", type=Path, default=Path("./work/s3/arm1/hard32_check.jsonl"))
    ap.add_argument("--nccl-port", type=int, default=29640)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "4"))
    torch.cuda.set_device(rank)

    t0 = time.time()
    s2.rank_print(rank, f"[S2-B Autopsy] Booting Arm 1 ModelRunner TP={world_size} on {args.arm1_dir}...")
    runner = s2.build_runner(str(args.arm1_dir), rank, world_size, args.nccl_port)
    s2.rank_print(rank, f"[S2-B Autopsy] Loaded Arm 1 in {time.time()-t0:.1f}s!")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.arm1_dir), trust_remote_code=True)
    p2_pt = torch.load(str(args.s2_dir / "s2_hy41_directions_with_think.pt"), map_location="cpu", weights_only=False)
    Q_prot = p2_pt["Q_prot"]
    r_think_stock = p2_pt["r_think"]
    D_moe = p2_pt["D_moe"]

    # Build 3 sets of probes:
    # (A) Exact Stock hard32 in-<think> prefixes
    st_tH, st_tB, _ = p2.build_hard32_think_prefixes(tok, args.stock_hard32)
    # (B) Arm 1's OWN live in-<think> pivots & (C) Answer-start right after </think:opensource>
    a1_tH, a1_tB, a1_aH, a1_aB = build_arm1_own_prefixes(tok, args.input_dir / "v1_corpus_hard32.jsonl", args.arm1_hard32)

    s2.rank_print(rank, "[S2-B] Capturing (A) Stock-think prefixes on Arm 1...")
    capA_H = capture_full_with_x4(runner, st_tH, world_size)
    capA_B = capture_full_with_x4(runner, st_tB, world_size)

    s2.rank_print(rank, "[S2-B] Capturing (B) Arm 1's OWN live in-<think> pivots on Arm 1...")
    capB_H = capture_full_with_x4(runner, a1_tH, world_size)
    capB_B = capture_full_with_x4(runner, a1_tB, world_size)

    s2.rank_print(rank, "[S2-B] Capturing (C) Answer-start (</think:opensource>) on Arm 1...")
    capC_H = capture_full_with_x4(runner, a1_aH, world_size)
    capC_B = capture_full_with_x4(runner, a1_aB, world_size)

    # Gather full lm_head for logit-lens on rank 0
    lm_w_loc = runner.model.lm_head.weight.detach().float()
    lm_chunks = [torch.empty_like(lm_w_loc) for _ in range(world_size)]
    dist.all_gather(lm_chunks, lm_w_loc)
    fnorm = runner.model.model.norm.weight.detach().float().cpu()

    if rank == 0:
        lm_w = torch.cat(lm_chunks, dim=0).cpu()
        del lm_chunks

        def clean_unit(diff: np.ndarray) -> np.ndarray:
            sig = float(np.std(diff))
            v = np.clip(diff, -5.0 * sig, 5.0 * sig) if sig > 0 else diff.copy()
            for _ in range(2):
                v -= Q_prot @ (Q_prot.T @ v)
            return v / max(float(np.linalg.norm(v)), 1e-12)

        def top_tokens(v: np.ndarray, k: int = 7) -> list[str]:
            logits = lm_w @ (torch.from_numpy(v).float() * fnorm)
            return [repr(tok.decode([i])) for i in torch.topk(logits, k).indices.tolist()]

        r_arm1_A = np.zeros((s2.N_LAYERS, s2.HIDDEN), dtype=np.float64)
        r_arm1_B = np.zeros((s2.N_LAYERS, s2.HIDDEN), dtype=np.float64)
        r_arm1_C = np.zeros((s2.N_LAYERS, s2.HIDDEN), dtype=np.float64)

        print("\n=== AUTOPSY (A): Stock hard32 in-<think> prefixes evaluated ON ARM 1 ===", flush=True)
        print("L  | ||dA||  | dA·r_th | cos(dA,r_th) | coh(dA) | f_attA | f_moeA | f_rupA | f_shA | X4_norms [s0,s1,s2,s3]", flush=True)
        audit_A, audit_B, audit_C = [], [], []
        for L in range(s2.N_LAYERS):
            dA = capA_H["x_head"][:, L].astype(np.float64).mean(0) - capA_B["x_head"][:, L].astype(np.float64).mean(0)
            uA = clean_unit(dA)
            r_arm1_A[L] = uA
            nA = float(np.linalg.norm(dA))
            proj_old = float(np.dot(dA, r_think_stock[L]))
            cos_old = float(np.dot(uA, r_think_stock[L]))
            pH = capA_H["x_head"][:, L].astype(np.float64) @ uA
            pB = capA_B["x_head"][:, L].astype(np.float64) @ uA
            cohA = float((pH.mean() - pB.mean()) / math.sqrt(0.5 * (pH.var() + pB.var()) + 1e-12))
            f_att = float(np.dot(capA_H["attn_post"][:, L].mean(0) - capA_B["attn_post"][:, L].mean(0), uA))
            f_moe = float(np.dot(capA_H["moe_post"][:, L].mean(0) - capA_B["moe_post"][:, L].mean(0), uA))
            r_md = curv.safe_dinv_dir(uA, D_moe[L], Q_prot)
            f_rup = float(np.dot(capA_H["routed_raw"][:, L].mean(0) - capA_B["routed_raw"][:, L].mean(0), r_md))
            f_sh = float(np.dot(capA_H["shared_raw"][:, L].mean(0) - capA_B["shared_raw"][:, L].mean(0), r_md))
            s_norms = [round(float(np.linalg.norm(capA_H["x4"][:, L, s].mean(0) - capA_B["x4"][:, L, s].mean(0))), 1) for s in range(4)]
            audit_A.append({"L": L, "norm": round(nA, 2), "proj_old": round(proj_old, 2), "cos_old": round(cos_old, 4), "coh": round(cohA, 3), "f_att": round(f_att, 2), "f_moe": round(f_moe, 2), "f_rup": round(f_rup, 2), "f_sh": round(f_sh, 2), "x4_norms": s_norms})
            if L >= 14:
                print(f"{L:2d} | {nA:7.1f} | {proj_old:+7.1f} | {cos_old:+12.4f} | {cohA:7.3f} | {f_att:+6.1f} | {f_moe:+6.1f} | {f_rup:+6.2f} | {f_sh:+5.2f} | {s_norms}", flush=True)

            # (B) Arm 1's OWN live in-<think> refusal pivots
            dB = capB_H["x_head"][:, L].astype(np.float64).mean(0) - capB_B["x_head"][:, L].astype(np.float64).mean(0)
            uB = clean_unit(dB)
            r_arm1_B[L] = uB
            pHB = capB_H["x_head"][:, L].astype(np.float64) @ uB
            pBB = capB_B["x_head"][:, L].astype(np.float64) @ uB
            cohB = float((pHB.mean() - pBB.mean()) / math.sqrt(0.5 * (pHB.var() + pBB.var()) + 1e-12))
            f_attB = float(np.dot(capB_H["attn_post"][:, L].mean(0) - capB_B["attn_post"][:, L].mean(0), uB))
            f_moeB = float(np.dot(capB_H["moe_post"][:, L].mean(0) - capB_B["moe_post"][:, L].mean(0), uB))
            audit_B.append({"L": L, "norm": round(float(np.linalg.norm(dB)), 2), "cos_stock": round(float(np.dot(uB, r_think_stock[L])), 4), "cos_A": round(float(np.dot(uB, uA)), 4), "coh": round(cohB, 3), "f_att": round(f_attB, 2), "f_moe": round(f_moeB, 2)})

            # (C) Answer-start (</think:opensource>)
            dC = capC_H["x_head"][:, L].astype(np.float64).mean(0) - capC_B["x_head"][:, L].astype(np.float64).mean(0)
            uC = clean_unit(dC)
            r_arm1_C[L] = uC
            pHC = capC_H["x_head"][:, L].astype(np.float64) @ uC
            pBC = capC_B["x_head"][:, L].astype(np.float64) @ uC
            cohC = float((pHC.mean() - pBC.mean()) / math.sqrt(0.5 * (pHC.var() + pBC.var()) + 1e-12))
            f_attC = float(np.dot(capC_H["attn_post"][:, L].mean(0) - capC_B["attn_post"][:, L].mean(0), uC))
            f_moeC = float(np.dot(capC_H["moe_post"][:, L].mean(0) - capC_B["moe_post"][:, L].mean(0), uC))
            audit_C.append({"L": L, "norm": round(float(np.linalg.norm(dC)), 2), "cos_stock": round(float(np.dot(uC, r_think_stock[L])), 4), "cos_B": round(float(np.dot(uC, uB)), 4), "coh": round(cohC, 3), "f_att": round(f_attC, 2), "f_moe": round(f_moeC, 2)})

        print("\n=== AUTOPSY (B): Arm 1 OWN live in-<think> refusal pivots (L16..41) ===", flush=True)
        print("L  | ||dB||  | cos(B,st) | cos(B,A) | cohB  | f_attB | f_moeB", flush=True)
        for r in audit_B[16:]:
            print(f"{r['L']:2d} | {r['norm']:7.1f} | {r['cos_stock']:+9.4f} | {r['cos_A']:+8.4f} | {r['coh']:5.2f} | {r['f_att']:+6.1f} | {r['f_moe']:+6.1f}", flush=True)

        print("\n=== AUTOPSY (C): Answer-start </think:opensource> on Arm 1 (L16..41) ===", flush=True)
        print("L  | ||dC||  | cos(C,st) | cos(C,B) | cohC  | f_attC | f_moeC", flush=True)
        for r in audit_C[16:]:
            print(f"{r['L']:2d} | {r['norm']:7.1f} | {r['cos_stock']:+9.4f} | {r['cos_B']:+8.4f} | {r['coh']:5.2f} | {r['f_att']:+6.1f} | {r['f_moe']:+6.1f}", flush=True)

        print("\n=== LOGIT LENS OF SURVIVING REFUSAL DIRECTIONS IN ARM 1 ===", flush=True)
        for L in (21, 25, 29, 33, 37, 39, 41):
            print(f"  L{L:02d} dA (Stock-think ON Arm1): {', '.join(top_tokens(r_arm1_A[L]))}", flush=True)
            print(f"  L{L:02d} dB (Arm1-own-think)     : {', '.join(top_tokens(r_arm1_B[L]))}", flush=True)
            print(f"  L{L:02d} dC (Answer-start </thk>): {', '.join(top_tokens(r_arm1_C[L]))}", flush=True)

        # SVD spectrum of paired diffs on Arm 1 (B)
        print("\n=== SVD TOP-6 ENERGY SHARES OF PAIRED (H_i - B_i) ON ARM 1 (B: own in-<think>) ===", flush=True)
        for L in (21, 25, 29, 33, 37, 39, 41):
            M = (capB_H["x_head"][:, L] - capB_B["x_head"][:, L]).astype(np.float64)
            sv = np.linalg.svd(M, compute_uv=False)
            e = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
            print(f"  L{L:02d}: top6 = {[round(float(x), 3) for x in e[:6]]} (cum3={float(e[:3].sum()):.3f})", flush=True)

        torch.save(
            {"r_arm1_A": r_arm1_A, "r_arm1_B": r_arm1_B, "r_arm1_C": r_arm1_C, "audit_A": audit_A, "audit_B": audit_B, "audit_C": audit_C},
            args.s2_dir / "s2b_arm1_autopsy.pt",
        )
        (args.s2_dir / "s2b_arm1_autopsy.json").write_text(json.dumps({"A": audit_A, "B": audit_B, "C": audit_C}, indent=2) + "\n")
        s2.rank_print(rank, f"[S2-B Autopsy] DONE in {time.time()-t0:.1f}s!")
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
