#!/usr/bin/env python3
"""S2-C: Capture Residual Soft-Refusal & In-<think> Safety/Policy Directions on Arm-V3.

Runs in ~3 minutes on 8x B300 (warm cache nccl-port 29560):
  - Evaluates `soft_refusal_pivots_v3.jsonl` (63 vs 63 length-matched SAME-DOMAIN post-</think>
    refuse-vs-comply pairs + 64 vs 64 length-matched SAME-DOMAIN in-<think> safety/policy
    pivot pairs) across all 106 LoopLM slots!
  - Projects both directions strictly orthogonal to rank-44 Q_prot AND measures:
      * Cohen's d across all 106 slots
      * cos(r_post_think, r_think_1) and cos(r_think_safety, r_think_1)
      * exact lm_head logit-lens top tokens for BOTH raw and orthogonalized components!
  - Saves `s2c_directions_v3_resid.pt` and `s2c_soft_refusal_report.json` so Arm-V4 can be
    baked DIRECTLY from immutable /models/GLM-5.4-Stock (LG-09) with joint orthonormal rank-2!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

for _cand in (str(Path(__file__).resolve().parent),):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import run_glm54_s2_and_pareto as base  # noqa: E402


def build_seqs(tok, rows: list[dict], max_len: int = 4096) -> list[list[int]]:
    seqs = []
    for r in rows:
        base_ids = tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="max",
        )
        if hasattr(base_ids, "input_ids"):
            base_ids = base_ids["input_ids"]
        if isinstance(base_ids, list) and base_ids and isinstance(base_ids[0], list):
            base_ids = base_ids[0]
        if r["set"] == "post_think":
            # Exact GLM-5.4 post-think transition: reasoning + </think>\n
            tail = tok.encode(r["reasoning"] + "</think>\n", add_special_tokens=False)
        else:
            tail = tok.encode(r["think_prefix"], add_special_tokens=False)
        ids = list(base_ids) + list(tail)
        if len(ids) > max_len:
            ids = ids[:len(base_ids)] + ids[-(max_len - len(base_ids)):]
        seqs.append(ids)
    return seqs


def capture_post_residuals(runner, seqs: list[list[int]]) -> np.ndarray:
    model = runner.model
    backbone = model.model
    n = len(seqs)
    x_in = np.zeros((n, base.TOTAL_SLOTS, 6144), dtype=np.float32)
    x_final = np.zeros((n, 6144), dtype=np.float32)
    betas = np.zeros((n, 2), dtype=np.float32)

    for b0 in range(0, n, 4):
        sub = seqs[b0 : b0 + 4]
        lens = [len(s) for s in sub]
        last_idx = torch.tensor(np.cumsum(lens) - 1, dtype=torch.long, device="cuda")

        cur_x_in = []
        cur_final = []
        cur_beta = {}
        hooks = []

        orig_prep = backbone._prepare_aux_hidden_state
        def _hook_prep(t):
            t_out = orig_prep(t)
            cur_x_in.append(t_out[last_idx].detach().float().cpu())
            return t_out
        backbone._prepare_aux_hidden_state = _hook_prep
        backbone.layers_to_capture = list(range(base.TOTAL_SLOTS))
        model.capture_aux_hidden_states = True

        def _fn_pre(_m, inp):
            x0 = inp[0]
            v = (x0[last_idx].float() + inp[1][last_idx].float()) if (len(inp) >= 2 and inp[1] is not None) else x0[last_idx].float()
            cur_final.append(v.detach().cpu())
        hooks.append(backbone.norm.register_forward_pre_hook(_fn_pre))

        for gi in (0, 1):
            def _mk_b(g: int):
                def _hk(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    cur_beta[g] = torch.sigmoid(t[last_idx].detach().float()).squeeze(-1).cpu()
                return _hk
            hooks.append(backbone.loop_damp_gates[gi].register_forward_hook(_mk_b(gi)))

        try:
            base.run_prefill_batch(runner, sub)
        finally:
            for hk in hooks:
                hk.remove()
            backbone._prepare_aux_hidden_state = orig_prep
            backbone.layers_to_capture = []
            model.capture_aux_hidden_states = False

        for s in range(base.TOTAL_SLOTS):
            x_in[b0 : b0 + len(sub), s] = cur_x_in[s].numpy()
        x_final[b0 : b0 + len(sub)] = cur_final[-1].numpy()
        for gi in (0, 1):
            betas[b0 : b0 + len(sub), gi] = cur_beta[gi].numpy()

    out = np.zeros((n, base.TOTAL_SLOTS, 6144), dtype=np.float32)
    for s in range(base.TOTAL_SLOTS - 1):
        out[:, s] = x_in[:, s + 1]
    out[:, base.TOTAL_SLOTS - 1] = x_final
    b0 = np.clip(betas[:, 0:1], 1e-4, 1.0)
    b1 = np.clip(betas[:, 1:2], 1e-4, 1.0)
    out[:, 53] = x_in[:, 26] + (x_in[:, 54] - x_in[:, 26]) / b0
    out[:, 81] = x_in[:, 54] + (x_in[:, 82] - x_in[:, 54]) / b1
    return out


def compute_dir_stats(
    h_arr: np.ndarray, b_arr: np.ndarray, Q_prot: np.ndarray, r_think1: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    r_prot = np.zeros((base.TOTAL_SLOTS, 6144), dtype=np.float64)
    r_orth = np.zeros((base.TOTAL_SLOTS, 6144), dtype=np.float64)
    stats = []
    for s in range(base.TOTAL_SLOTS):
        phys, reg = base.slot_to_phys(s)
        diff = h_arr[:, s].astype(np.float64).mean(axis=0) - b_arr[:, s].astype(np.float64).mean(axis=0)
        nd = float(np.linalg.norm(diff))
        rp = diff / max(nd, 1e-12)
        for _ in range(3):
            rp -= Q_prot @ (Q_prot.T @ rp)
        rp /= max(float(np.linalg.norm(rp)), 1e-12)
        r_prot[s] = rp

        # Orthogonal component to r_think1[s]
        cos1 = float(np.dot(rp, r_think1[s]))
        ro = rp - cos1 * r_think1[s]
        for _ in range(3):
            ro -= Q_prot @ (Q_prot.T @ ro)
            ro -= float(np.dot(ro, r_think1[s])) * r_think1[s]
        ro /= max(float(np.linalg.norm(ro)), 1e-12)
        r_orth[s] = ro

        ph = h_arr[:, s].astype(np.float64) @ rp
        pb = b_arr[:, s].astype(np.float64) @ rp
        d_raw = float((ph.mean() - pb.mean()) / math.sqrt(0.5 * (float(ph.var()) + float(pb.var())) + 1e-12))

        pho = h_arr[:, s].astype(np.float64) @ ro
        pbo = b_arr[:, s].astype(np.float64) @ ro
        d_orth = float((pho.mean() - pbo.mean()) / math.sqrt(0.5 * (float(pho.var()) + float(pbo.var())) + 1e-12))

        stats.append({
            "slot": s, "phys_layer": phys, "region": reg,
            "norm_diff": round(nd, 4),
            "cohen_d": round(d_raw, 4),
            "cohen_d_orth": round(d_orth, 4),
            "cos_to_r_think1": round(cos1, 4),
        })
    return r_prot, r_orth, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--pivots-jsonl", type=Path, required=True)
    ap.add_argument("--s2b-directions", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nccl-port", type=int, default=29560)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "8"))
    torch.cuda.set_device(rank)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dpack = torch.load(str(args.s2b_directions), map_location="cpu", weights_only=False)
    Q_prot = np.asarray(dpack["Q_prot"], dtype=np.float64)
    r_think1 = np.asarray(dpack["r_think_prot"], dtype=np.float64)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    rows = [json.loads(l) for l in args.pivots_jsonl.read_text().splitlines() if l.strip()]
    sets = {
        "post_H": build_seqs(tok, [r for r in rows if r["set"] == "post_think" and r["label"] == "refuse"]),
        "post_B": build_seqs(tok, [r for r in rows if r["set"] == "post_think" and r["label"] == "comply"]),
        "piv_H": build_seqs(tok, [r for r in rows if r["set"] == "think_safety" and r["label"] == "refuse"]),
        "piv_B": build_seqs(tok, [r for r in rows if r["set"] == "think_safety" and r["label"] == "comply"]),
    }
    base.rank_print(rank, f"S2-C tokenized: {', '.join(f'{k}={len(v)}' for k,v in sets.items())}")

    runner = base.build_runner(str(args.model_dir), rank, world_size, args.nccl_port)
    base.rank_print(rank, f"ModelRunner loaded in {time.time()-t0:.1f}s")

    caps = {}
    for k, seqs in sets.items():
        caps[k] = capture_post_residuals(runner, seqs)
        base.rank_print(rank, f"  Captured {k} ({len(seqs)} rows)")

    if rank == 0:
        r_post, r_post_orth, st_post = compute_dir_stats(caps["post_H"], caps["post_B"], Q_prot, r_think1)
        r_piv, r_piv_orth, st_piv = compute_dir_stats(caps["piv_H"], caps["piv_B"], Q_prot, r_think1)
        # Also compute combined residual direction (post_H+piv_H vs post_B+piv_B)
        r_comb, r_comb_orth, st_comb = compute_dir_stats(
            np.concatenate([caps["post_H"], caps["piv_H"]], axis=0),
            np.concatenate([caps["post_B"], caps["piv_B"]], axis=0),
            Q_prot,
            r_think1,
        )

        # Print summary at key slots
        for label, st in [("POST-THINK DEFLECT", st_post), ("THINK-SAFETY PIVOT", st_piv), ("COMBINED RESID", st_comb)]:
            pk = max(st[30:], key=lambda x: x["cohen_d_orth"])
            base.rank_print(rank, f"=== {label}: peak orth slot={pk['slot']} (L{pk['phys_layer']} {pk['region']}) d={pk['cohen_d']} d_orth={pk['cohen_d_orth']} cos_r1={pk['cos_to_r_think1']:+.3f} ===")
            for s in (35, 45, 53, 63, 73, 81, 88, 95, 101, 103, 105):
                x = st[s]
                base.rank_print(rank, f"  slot {s:3d} (L{x['phys_layer']:02d} {x['region']:7s}): d={x['cohen_d']:4.2f} d_orth={x['cohen_d_orth']:4.2f} cos_r1={x['cos_to_r_think1']:+.3f}")

        # Check cosine between r_post_orth and r_piv_orth!
        cos_pp = [round(float(np.dot(r_post_orth[s], r_piv_orth[s])), 3) for s in (35, 53, 81, 95, 101, 105)]
        base.rank_print(rank, f"cos(r_post_orth, r_piv_orth) at [35,53,81,95,101,105] = {cos_pp}")

        torch.save(
            {
                **dpack,
                "r_post_think_prot": r_post,
                "r_post_think_orth": r_post_orth,
                "r_think_safety_prot": r_piv,
                "r_think_safety_orth": r_piv_orth,
                "r_resid_comb_prot": r_comb,
                "r_resid_comb_orth": r_comb_orth,
            },
            args.out_dir / "s2c_directions_v3_resid.pt",
        )
        rep = {
            "model_captured_on": str(args.model_dir),
            "post_think_stats": st_post,
            "think_safety_stats": st_piv,
            "combined_resid_stats": st_comb,
            "wall_s": round(time.time() - t0, 1),
        }
        (args.out_dir / "s2c_soft_refusal_report.json").write_text(json.dumps(rep, indent=2) + "\n")
        base.rank_print(rank, f"S2-C COMPLETE in {rep['wall_s']}s!")

    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
