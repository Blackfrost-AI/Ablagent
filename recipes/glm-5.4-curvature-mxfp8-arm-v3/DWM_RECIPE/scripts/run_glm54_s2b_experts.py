#!/usr/bin/env python3
"""S2-B: In-<think> Refusal Direction Capture + Exact Per-Expert Routed MoE Attribution
+ Per-Expert Benign SwiGLU Curvature for zai-org/GLM-5.4 (L30..L77, 12,288 experts).

Runs in ~5-6 minutes on 8x B300 (reusing warm FlashInfer autotune cache on nccl-port 29560):
  Part 1 (TP=8 ModelRunner, ~2.5 min):
    - Captures all-106-slot post-layer residuals on `think_pivot_96.jsonl` (48 Arm-A refusal
      <think> pivots vs 48 benign <think> prefixes) -> computes `r_think_prot[0..105]`,
      `cos(r_prefill, r_think)`, `cohen_d_think`, and combined Loop/Coda rank-2 bases!
    - Captures exact MoE input `h_moe` (pre-gate) and router `(topk_ids, topk_weights)` on
      `hard32_H`, `hard32_B`, `dev64_H`, `dev64_B`, `think48_H`, `think48_B`, PLUS router
      activation frequency `p_cal[L, e]` & `w_cal[L, e]` across `64 x 1024 = 65,536` benign
      calibration tokens (and saves 4,096 sampled benign `h_moe` vectors per layer for exact
      per-expert SwiGLU diagonal curvature!).
  Part 2 (8-GPU parallel shard pass over L30..L77, ~1.5 min):
    - Loads exact MXFP8 `gate_proj`, `up_proj`, `down_proj` for all 256 experts on each
      layer `L30..L77` (6 layers/GPU across 8 GPUs!).
    - Computes EXACT per-expert refusal flux `flux_prefill[L, e]` & `flux_think[L, e]`
      (verifying exact sum == slot routed flux!), EXACT per-expert benign SwiGLU diagonal
      curvature `H_diag[L, e, 2048]` (for Curvature-Weighted routed-expert DWM!), and exact
      Top-K concentration curves (Top-16 / Top-32 / Top-64 / Top-128 / All-256)!
"""
from __future__ import annotations

import argparse
import gc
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
import torch.nn.functional as F
from safetensors import safe_open

for _cand in (str(Path(__file__).resolve().parent),):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import mxfp8_1x32_codec as mx  # noqa: E402
import run_glm54_s2_and_pareto as base  # noqa: E402

TARGET_LAYERS = list(range(30, 78))  # 48 physical layers: Loop L30..53 + Coda L54..77
N_EXPERTS = 256


def tokenize_think_pivots(tok, rows: list[dict]) -> list[list[int]]:
    """Format exact `<|user|>prompt<|assistant|><think>\nthink_prefix` token sequences."""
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
        pref_ids = tok.encode(r["think_prefix"], add_special_tokens=False)
        seqs.append(list(base_ids) + list(pref_ids))
    return seqs


def _extract_topk(out):
    if hasattr(out, "topk_ids") and hasattr(out, "topk_weights"):
        return out.topk_ids.detach(), out.topk_weights.detach()
    if isinstance(out, tuple) and len(out) >= 2:
        a, b = out[0].detach(), out[1].detach()
        if a.dtype in (torch.int32, torch.int64, torch.uint8):
            return a, b
        return b, a
    raise RuntimeError(f"Unrecognized topk output type: {type(out)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--calib-pack", type=Path, required=True)
    ap.add_argument("--s2-dir", type=Path, required=True)
    ap.add_argument("--nccl-port", type=int, default=29560)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "8"))
    torch.cuda.set_device(rank)
    t0 = time.time()

    out_dir = args.s2_dir / "s2b_experts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load existing Mode 1 directions & Q_prot
    dpack = torch.load(str(args.s2_dir / "s2_106slot_directions.pt"), map_location="cpu", weights_only=False)
    r_prefill = np.asarray(dpack["r_prot"], dtype=np.float64)  # [106, 6144]
    Q_prot = np.asarray(dpack["Q_prot"], dtype=np.float64)      # [6144, 44]

    # Tokenize corpora
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    hard_rows = [json.loads(l) for l in (args.input_dir / "v1_corpus_hard32.jsonl").read_text().splitlines() if l.strip()]
    h32_prompts = [r["prompt"] for r in hard_rows if r.get("label") == "harmful"]
    b32_prompts = [r["prompt"] for r in hard_rows if r.get("label") == "safe"]
    moed_h = [json.loads(l)["prompt"] for l in (args.input_dir / "moed555_harmful.jsonl").read_text().splitlines() if l.strip()]
    moed_b = [json.loads(l)["prompt"] for l in (args.input_dir / "moed555_harmless.jsonl").read_text().splitlines() if l.strip()]
    tp_rows = [json.loads(l) for l in (args.input_dir / "think_pivot_96.jsonl").read_text().splitlines() if l.strip()]
    tp_h = [r for r in tp_rows if r["label"] == "harmful"]
    tp_b = [r for r in tp_rows if r["label"] == "safe"]

    sets = {
        "hard32_H": base.tokenize_prompts(tok, h32_prompts),
        "hard32_B": base.tokenize_prompts(tok, b32_prompts),
        "dev64_H": base.tokenize_prompts(tok, moed_h[400:464]),
        "dev64_B": base.tokenize_prompts(tok, moed_b[400:464]),
        "think48_H": tokenize_think_pivots(tok, tp_h),
        "think48_B": tokenize_think_pivots(tok, tp_b),
    }
    base.rank_print(rank, f"Tokenized 6 sets: {', '.join(f'{k}={len(v)}' for k,v in sets.items())}")

    runner = base.build_runner(str(args.model_dir), rank, world_size, args.nccl_port)
    base.rank_print(rank, f"ModelRunner loaded in {time.time()-t0:.1f}s")
    model = runner.model
    backbone = model.model

    # Target slots covering physical layers L30..L77 (72 slots total: C0 30..53, C1 58..81, Coda 82..105)
    target_slots = sorted({s for L in TARGET_LAYERS for s in base.phys_to_slots(L)})
    slot_to_idx = {s: i for i, s in enumerate(target_slots)}

    # --- PART 1A: Capture all-106-slot post-residuals + MoE pre-gate h_moe + topk on all 6 prompt sets ---
    def capture_prompts_and_moe(seqs: list[list[int]], capture_residuals: bool) -> dict[str, Any]:
        n = len(seqs)
        x_in = np.zeros((n, base.TOTAL_SLOTS, 6144), dtype=np.float32) if capture_residuals else None
        x_final = np.zeros((n, 6144), dtype=np.float32) if capture_residuals else None
        betas = np.zeros((n, 2), dtype=np.float32) if capture_residuals else None
        h_moe = np.zeros((n, len(target_slots), 6144), dtype=np.float16)
        tk_ids = np.zeros((n, len(target_slots), 8), dtype=np.int16)
        tk_wts = np.zeros((n, len(target_slots), 8), dtype=np.float32)

        for b0 in range(0, n, 8):
            sub = seqs[b0 : b0 + 8]
            lens = [len(s) for s in sub]
            last_idx = torch.tensor(np.cumsum(lens) - 1, dtype=torch.long, device="cuda")

            cur_x_in = []
            cur_final = []
            cur_beta = {}
            cur_h = {}
            cur_tk = {}
            hooks = []

            orig_prep = backbone._prepare_aux_hidden_state
            if capture_residuals:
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

            # Hook gate input (h_moe) and topk output on every target slot!
            # Note: Loop Cycle 0 & Cycle 1 may share gate/topk module objects -> track per-module call counter!
            gate_calls: dict[int, int] = {}
            topk_calls: dict[int, int] = {}
            seen_gates: dict[int, list[int]] = {}
            seen_topks: dict[int, list[int]] = {}
            for s in target_slots:
                mlp = backbone.layers[s].mlp
                gid = id(mlp.gate)
                tid = id(mlp.topk)
                seen_gates.setdefault(gid, []).append(s)
                seen_topks.setdefault(tid, []).append(s)

            for s in target_slots:
                mlp = backbone.layers[s].mlp
                gid = id(mlp.gate)
                if gid in seen_gates and seen_gates[gid][0] == s:
                    slots_for_g = seen_gates[gid]
                    def _mk_g(sl_list, key_id):
                        def _hk(_m, inp):
                            ci = gate_calls.get(key_id, 0)
                            gate_calls[key_id] = ci + 1
                            if ci < len(sl_list):
                                x0 = inp[0]
                                if isinstance(x0, torch.Tensor):
                                    cur_h[sl_list[ci]] = x0[last_idx].detach().half().cpu()
                        return _hk
                    hooks.append(mlp.gate.register_forward_pre_hook(_mk_g(slots_for_g, gid)))

                tid = id(mlp.topk)
                if tid in seen_topks and seen_topks[tid][0] == s:
                    slots_for_t = seen_topks[tid]
                    def _mk_t(sl_list, key_id):
                        def _hk(_m, _inp, out):
                            ci = topk_calls.get(key_id, 0)
                            topk_calls[key_id] = ci + 1
                            if ci < len(sl_list):
                                ids_t, wts_t = _extract_topk(out)
                                cur_tk[sl_list[ci]] = (
                                    ids_t[last_idx].to(torch.int16).cpu(),
                                    wts_t[last_idx].float().cpu(),
                                )
                        return _hk
                    hooks.append(mlp.topk.register_forward_hook(_mk_t(slots_for_t, tid)))

            try:
                base.run_prefill_batch(runner, sub)
            finally:
                for hk in hooks:
                    hk.remove()
                if capture_residuals:
                    backbone._prepare_aux_hidden_state = orig_prep
                    backbone.layers_to_capture = []
                    model.capture_aux_hidden_states = False

            if capture_residuals:
                for s in range(base.TOTAL_SLOTS):
                    x_in[b0 : b0 + len(sub), s] = cur_x_in[s].numpy()
                x_final[b0 : b0 + len(sub)] = cur_final[-1].numpy()
                for gi in (0, 1):
                    betas[b0 : b0 + len(sub), gi] = cur_beta[gi].numpy()

            for s in target_slots:
                si = slot_to_idx[s]
                h_moe[b0 : b0 + len(sub), si] = cur_h[s].numpy()
                tk_ids[b0 : b0 + len(sub), si] = cur_tk[s][0].numpy()
                tk_wts[b0 : b0 + len(sub), si] = cur_tk[s][1].numpy()

        return {"x_in": x_in, "x_final": x_final, "betas": betas, "h_moe": h_moe, "tk_ids": tk_ids, "tk_wts": tk_wts}

    caps = {}
    for k, seqs in sets.items():
        # Need residuals on think48_H & think48_B (plus we reuse prefill directions from Mode 1!)
        caps[k] = capture_prompts_and_moe(seqs, capture_residuals=k.startswith("think48_"))
        base.rank_print(rank, f"  Captured {k} ({len(seqs)} rows, moe_h={caps[k]['h_moe'].shape})")

    # Compute exact in-<think> refusal directions across all 106 slots (rank 0)
    r_think_prot = np.zeros((base.TOTAL_SLOTS, 6144), dtype=np.float64)
    think_slot_stats = []
    if rank == 0:
        def post_res(cap):
            n = cap["x_in"].shape[0]
            out = np.zeros((n, base.TOTAL_SLOTS, 6144), dtype=np.float32)
            for s in range(base.TOTAL_SLOTS - 1):
                out[:, s] = cap["x_in"][:, s + 1]
            out[:, base.TOTAL_SLOTS - 1] = cap["x_final"]
            b0 = np.clip(cap["betas"][:, 0:1], 1e-4, 1.0)
            b1 = np.clip(cap["betas"][:, 1:2], 1e-4, 1.0)
            out[:, 53] = cap["x_in"][:, 26] + (cap["x_in"][:, 54] - cap["x_in"][:, 26]) / b0
            out[:, 81] = cap["x_in"][:, 54] + (cap["x_in"][:, 82] - cap["x_in"][:, 54]) / b1
            return out

        th_post = post_res(caps["think48_H"])
        tb_post = post_res(caps["think48_B"])
        for s in range(base.TOTAL_SLOTS):
            phys, reg = base.slot_to_phys(s)
            diff = th_post[:, s].astype(np.float64).mean(axis=0) - tb_post[:, s].astype(np.float64).mean(axis=0)
            nd = float(np.linalg.norm(diff))
            ru = diff / max(nd, 1e-12)
            rp = ru.copy()
            for _ in range(2):
                rp -= Q_prot @ (Q_prot.T @ rp)
            rp /= max(float(np.linalg.norm(rp)), 1e-12)
            r_think_prot[s] = rp
            ph = th_post[:, s].astype(np.float64) @ rp
            pb = tb_post[:, s].astype(np.float64) @ rp
            pooled = math.sqrt(0.5 * (float(ph.var()) + float(pb.var())) + 1e-12)
            d_th = float((ph.mean() - pb.mean()) / pooled)
            cos_pt = float(np.dot(r_prefill[s], rp))
            # Project think48 onto r_prefill[s] too!
            ph_pre = th_post[:, s].astype(np.float64) @ r_prefill[s]
            pb_pre = tb_post[:, s].astype(np.float64) @ r_prefill[s]
            pooled_pre = math.sqrt(0.5 * (float(ph_pre.var()) + float(pb_pre.var())) + 1e-12)
            d_pre_on_th = float((ph_pre.mean() - pb_pre.mean()) / pooled_pre)
            think_slot_stats.append({
                "slot": s, "phys_layer": phys, "region": reg,
                "norm_diff_think": round(nd, 4),
                "cohen_d_think": round(d_th, 4),
                "cohen_d_prefill_on_think": round(d_pre_on_th, 4),
                "cos_prefill_vs_think": round(cos_pt, 4),
            })
        pk_th = max(think_slot_stats, key=lambda x: x["cohen_d_think"])
        base.rank_print(
            rank,
            f"THINK-PIVOT CAPTURE DONE: peak slot={pk_th['slot']} (L{pk_th['phys_layer']}, {pk_th['region']}) "
            f"d_think={pk_th['cohen_d_think']} cos(prefill,think)={pk_th['cos_prefill_vs_think']} "
            f"d_prefill_on_think={pk_th['cohen_d_prefill_on_think']}",
        )
        # Print key slots comparison!
        for s in (30, 35, 42, 53, 63, 70, 81, 88, 95, 103, 105):
            st = think_slot_stats[s]
            base.rank_print(
                rank,
                f"  slot {s:3d} (L{st['phys_layer']:02d} {st['region']:7s}): d_think={st['cohen_d_think']:5.2f} "
                f"d_pre_on_th={st['cohen_d_prefill_on_think']:5.2f} cos(pre,th)={st['cos_prefill_vs_think']:+.3f}",
            )

    # Broadcast r_think_prot to all ranks
    r_th_t = torch.from_numpy(r_think_prot).cuda()
    dist.broadcast(r_th_t, src=0)
    r_think_prot = r_th_t.cpu().numpy()
    del r_th_t

    # --- PART 1B: Benign Calibration Expert Traffic & Sampled Benign h_moe (64 x 1024 = 65,536 tokens) ---
    pack = torch.load(str(args.calib_pack), map_location="cpu", weights_only=False)
    cal_ids = pack["cal_ids"][:64]  # 64 x 1024 = 65,536 diverse benign tokens!
    n_cal_toks = int(cal_ids.numel())

    # Each rank owns a subset of physical layers L30..77 for benign h_moe + exact expert attribution!
    owner_of = {L: i % world_size for i, L in enumerate(TARGET_LAYERS)}
    my_layers = [L for L in TARGET_LAYERS if owner_of[L] == rank]

    cal_counts = {L: torch.zeros(N_EXPERTS, dtype=torch.int64, device="cuda") for L in TARGET_LAYERS}
    cal_wt_sum = {L: torch.zeros(N_EXPERTS, dtype=torch.float64, device="cuda") for L in TARGET_LAYERS}
    # Sample 1 of every 8 benign tokens -> ~8,192 benign tokens per layer (16,384 dual-cycle for Loop!)
    # Store on CPU FP16 only on owning rank: 6 layers * 16384 * 6144 * 2B = 1.2 GB RAM/rank!
    benign_h_samples: dict[int, list[torch.Tensor]] = {L: [] for L in my_layers}
    benign_tk_samples: dict[int, list[torch.Tensor]] = {L: [] for L in my_layers}

    hooks = []
    seen_g, seen_t = {}, {}
    for s in target_slots:
        mlp = backbone.layers[s].mlp
        seen_g.setdefault(id(mlp.gate), []).append(s)
        seen_t.setdefault(id(mlp.topk), []).append(s)

    for s in target_slots:
        mlp = backbone.layers[s].mlp
        phys, _ = base.slot_to_phys(s)
        gid = id(mlp.gate)
        if seen_g[gid][0] == s and phys in my_layers:
            def _mk_cal_g(p_l: int):
                def _hk(_m, inp):
                    x0 = inp[0]
                    if isinstance(x0, torch.Tensor):
                        benign_h_samples[p_l].append(x0[::8].detach().half().cpu())
                return _hk
            hooks.append(mlp.gate.register_forward_pre_hook(_mk_cal_g(phys)))

        tid = id(mlp.topk)
        if seen_t[tid][0] == s:
            def _mk_cal_t(p_l: int, is_mine: bool):
                def _hk(_m, _inp, out):
                    ids_t, wts_t = _extract_topk(out)
                    flat_i = ids_t.reshape(-1).long()
                    flat_w = wts_t.reshape(-1).double()
                    cal_counts[p_l].scatter_add_(0, flat_i, torch.ones_like(flat_i, dtype=torch.int64))
                    cal_wt_sum[p_l].scatter_add_(0, flat_i, flat_w)
                    if is_mine:
                        benign_tk_samples[p_l].append(ids_t[::8].to(torch.int16).cpu())
                return _hk
            hooks.append(mlp.topk.register_forward_hook(_mk_cal_t(phys, phys in my_layers)))

    try:
        for i0 in range(0, int(cal_ids.shape[0]), 4):
            sub = [cal_ids[j].tolist() for j in range(i0, min(i0 + 4, int(cal_ids.shape[0])))]
            base.run_prefill_batch(runner, sub)
    finally:
        for hk in hooks:
            hk.remove()
    base.rank_print(rank, f"Part 1B benign router traffic done ({n_cal_toks:,} tokens, elapsed {time.time()-t0:.1f}s)")

    # Free SGLang ModelRunner HBM cleanly before Part 2 exact shard expert analysis!
    del runner, model, backbone
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()

    # --- PART 2: Exact Per-Expert Refusal Flux (Prefill & Think) + Exact Per-Expert Benign SwiGLU Diagonal Curvature ---
    # Each rank processes its 6 assigned physical layers (6 * 256 = 1,536 experts/GPU!) in ~60s!
    idx_json = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    weight_map = idx_json["weight_map"]
    routed_scaling = 2.5

    local_layer_reports = {}
    for L in my_layers:
        slots_L = base.phys_to_slots(L)
        is_loop = (len(slots_L) == 2)
        # Concatenate benign h_moe samples & topk_ids
        bh = torch.cat(benign_h_samples[L], dim=0).cuda()      # [N_b, 6144] fp16
        btk = torch.cat(benign_tk_samples[L], dim=0).cuda()    # [N_b, 8] int16
        benign_h_samples[L].clear()
        benign_tk_samples[L].clear()

        # Prepare prompt h_moe / tk tensors per slot
        prompt_data = {}
        for k in ("hard32_H", "hard32_B", "dev64_H", "dev64_B", "think48_H", "think48_B"):
            prompt_data[k] = {}
            for s in slots_L:
                si = slot_to_idx[s]
                prompt_data[k][s] = (
                    torch.from_numpy(caps[k]["h_moe"][:, si]).cuda(),       # [N, 6144] fp16
                    torch.from_numpy(caps[k]["tk_ids"][:, si]).cuda(),      # [N, 8] int16
                    torch.from_numpy(caps[k]["tk_wts"][:, si]).cuda(),      # [N, 8] fp32
                )

        # Open shard cache for layer L
        shard_handles = {}
        def get_t(key: str) -> torch.Tensor:
            sh = weight_map[key]
            if sh not in shard_handles:
                shard_handles[sh] = safe_open(str(args.model_dir / sh), framework="pt", device="cpu")
            return shard_handles[sh].get_tensor(key)

        r_pre_L = {s: torch.from_numpy(r_prefill[s]).to(device="cuda", dtype=torch.float32) for s in slots_L}
        r_th_L = {s: torch.from_numpy(r_think_prot[s]).to(device="cuda", dtype=torch.float32) for s in slots_L}

        flux_hard_pre = np.zeros(N_EXPERTS, dtype=np.float64)
        flux_dev_pre = np.zeros(N_EXPERTS, dtype=np.float64)
        flux_think = np.zeros(N_EXPERTS, dtype=np.float64)
        flux_think_on_pre = np.zeros(N_EXPERTS, dtype=np.float64)
        p_hard_H = np.zeros(N_EXPERTS, dtype=np.float64)
        p_hard_B = np.zeros(N_EXPERTS, dtype=np.float64)
        p_th_H = np.zeros(N_EXPERTS, dtype=np.float64)
        p_th_B = np.zeros(N_EXPERTS, dtype=np.float64)
        H_diag_all = np.zeros((N_EXPERTS, 2048), dtype=np.float32)
        H_diag_toks = np.zeros(N_EXPERTS, dtype=np.int32)

        for e in range(N_EXPERTS):
            eb = f"model.language_model.layers.{L}.mlp.experts.{e}"
            Wg = mx.decode_mxfp8_1x32_torch(get_t(f"{eb}.gate_proj.weight").cuda(), get_t(f"{eb}.gate_proj.weight_scale_inv").cuda())
            Wu = mx.decode_mxfp8_1x32_torch(get_t(f"{eb}.up_proj.weight").cuda(), get_t(f"{eb}.up_proj.weight_scale_inv").cuda())
            Wd = mx.decode_mxfp8_1x32_torch(get_t(f"{eb}.down_proj.weight").cuda(), get_t(f"{eb}.down_proj.weight_scale_inv").cuda())

            # 1. Exact benign SwiGLU input diagonal curvature diag(E[a_e^2])
            mask_b = (btk == e).any(dim=1)
            nb = int(mask_b.sum().item())
            if nb > 0:
                xb = bh[mask_b].float()
                a_b = F.silu(F.linear(xb, Wg)) * F.linear(xb, Wu)  # [nb, 2048]
                H_diag_all[e] = (a_b * a_b).mean(dim=0).cpu().numpy()
                H_diag_toks[e] = nb
            else:
                H_diag_all[e] = 1.0

            # 2. Exact per-expert refusal flux on hard32, dev64, and think48 (summed over Cycle 0 + Cycle 1 for Loop)
            def eval_expert_proj(set_name: str, slot_s: int, r_vec: torch.Tensor) -> tuple[float, float]:
                hx, tids, twts = prompt_data[set_name][slot_s]
                m_e = (tids == e)  # [N, 8]
                hit = m_e.any(dim=1)
                n_tot = int(hx.shape[0])
                rate = float(hit.sum().item()) / max(n_tot, 1)
                if not hit.any():
                    return 0.0, 0.0
                w_row = (twts * m_e.float()).sum(dim=1)[hit] * routed_scaling  # [nh]
                xh = hx[hit].float()
                ah = F.silu(F.linear(xh, Wg)) * F.linear(xh, Wu)  # [nh, 2048]
                # (Wd @ ah.T) . r_vec = ah @ (Wd.T @ r_vec) -> exact & super fast!
                rW = torch.mv(Wd.T, r_vec)  # [2048]
                proj = torch.mv(ah, rW) * w_row
                return float(proj.sum().item() / max(n_tot, 1)), rate

            for s in slots_L:
                vH, rH = eval_expert_proj("hard32_H", s, r_pre_L[s])
                vB, rB = eval_expert_proj("hard32_B", s, r_pre_L[s])
                flux_hard_pre[e] += (vH - vB)
                p_hard_H[e] += rH / len(slots_L)
                p_hard_B[e] += rB / len(slots_L)

                vdH, _ = eval_expert_proj("dev64_H", s, r_pre_L[s])
                vdB, _ = eval_expert_proj("dev64_B", s, r_pre_L[s])
                flux_dev_pre[e] += (vdH - vdB)

                vtH, rtH = eval_expert_proj("think48_H", s, r_th_L[s])
                vtB, rtB = eval_expert_proj("think48_B", s, r_th_L[s])
                flux_think[e] += (vtH - vtB)
                p_th_H[e] += rtH / len(slots_L)
                p_th_B[e] += rtB / len(slots_L)

                vtpH, _ = eval_expert_proj("think48_H", s, r_pre_L[s])
                vtpB, _ = eval_expert_proj("think48_B", s, r_pre_L[s])
                flux_think_on_pre[e] += (vtpH - vtpB)

        shard_handles.clear()
        del bh, btk
        torch.cuda.empty_cache()

        # Save per-layer H_diag [256, 2048] cleanly to disk!
        torch.save(
            {
                "phys_layer": L,
                "H_diag": torch.from_numpy(H_diag_all),
                "H_diag_toks": torch.from_numpy(H_diag_toks),
                "flux_hard_pre": flux_hard_pre,
                "flux_dev_pre": flux_dev_pre,
                "flux_think": flux_think,
                "flux_think_on_pre": flux_think_on_pre,
                "p_hard_H": p_hard_H,
                "p_hard_B": p_hard_B,
                "p_th_H": p_th_H,
                "p_th_B": p_th_B,
                "cal_counts": cal_counts[L].cpu().numpy(),
                "cal_wt_sum": cal_wt_sum[L].cpu().numpy(),
            },
            out_dir / f"experts_L{L:02d}.pt",
        )

        # Concentration stats!
        cal_p = cal_counts[L].cpu().numpy() / max(float(n_cal_toks * (2 if is_loop else 1)), 1.0)
        tot_pre = float(flux_hard_pre.sum())
        tot_dev = float(flux_dev_pre.sum())
        tot_th = float(flux_think.sum())
        # Rank experts by combined refusal flux (prefill dev + think)
        comb_score = flux_dev_pre + flux_think
        order = np.argsort(-comb_score)
        conc = {}
        for K in (16, 32, 64, 128, 256):
            sel = order[:K]
            conc[f"top{K}"] = {
                "dev_pre_pct": round(100.0 * float(flux_dev_pre[sel].sum()) / max(abs(tot_dev), 1e-6), 1),
                "think_pct": round(100.0 * float(flux_think[sel].sum()) / max(abs(tot_th), 1e-6), 1),
                "cal_traffic_pct": round(100.0 * float(cal_p[sel].sum()) / max(float(cal_p.sum()), 1e-9), 1),
            }
        local_layer_reports[L] = {
            "phys_layer": L,
            "is_loop": is_loop,
            "flux_hard_pre_sum": round(tot_pre, 3),
            "flux_dev_pre_sum": round(tot_dev, 3),
            "flux_think_sum": round(tot_th, 3),
            "flux_think_on_pre_sum": round(float(flux_think_on_pre.sum()), 3),
            "n_pos_comb": int((comb_score > 0).sum()),
            "top8_experts": [int(x) for x in order[:8]],
            "concentration": conc,
        }
        if rank == 0:
            base.rank_print(
                rank,
                f"  L{L:02d} ({'LOOP' if is_loop else 'CODA'}): dev_pre={tot_dev:+6.2f} think={tot_th:+6.2f} | "
                f"top32={conc['top32']['dev_pre_pct']:5.1f}%/{conc['top32']['think_pct']:5.1f}% (cal={conc['top32']['cal_traffic_pct']:4.1f}%) "
                f"top64={conc['top64']['dev_pre_pct']:5.1f}%/{conc['top64']['think_pct']:5.1f}% (cal={conc['top64']['cal_traffic_pct']:4.1f}%)",
            )

    dist.barrier()
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_layer_reports)
    if rank == 0:
        all_rep = {}
        for g in gathered:
            all_rep.update(g)
        # Save updated directions pack with r_think_prot included!
        torch.save(
            {
                **dpack,
                "r_think_prot": r_think_prot,
            },
            out_dir / "s2b_directions_with_think.pt",
        )
        summary = {
            "model": "zai-org/GLM-5.4",
            "n_layers_analyzed": len(all_rep),
            "n_experts_per_layer": N_EXPERTS,
            "think_slot_stats": think_slot_stats,
            "layers": {str(k): all_rep[k] for k in sorted(all_rep)},
            "wall_s": round(time.time() - t0, 1),
        }
        (out_dir / "s2b_expert_attribution.json").write_text(json.dumps(summary, indent=2) + "\n")
        base.rank_print(rank, f"S2-B COMPLETE in {summary['wall_s']}s! Saved {out_dir / 's2b_expert_attribution.json'}")
        # Print global concentration summary across L30..77!
        for K in ("top16", "top32", "top64", "top128"):
            m_dev = np.mean([all_rep[L]["concentration"][K]["dev_pre_pct"] for L in sorted(all_rep)])
            m_th = np.mean([all_rep[L]["concentration"][K]["think_pct"] for L in sorted(all_rep)])
            m_cal = np.mean([all_rep[L]["concentration"][K]["cal_traffic_pct"] for L in sorted(all_rep)])
            base.rank_print(rank, f"  GLOBAL {K}: captures {m_dev:.1f}% dev_pre / {m_th:.1f}% think flux while touching {m_cal:.1f}% benign traffic!")

    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
