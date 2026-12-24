#!/usr/bin/env python3
"""S2-C Mechanistic Autopsy ON Arm 4 (/models/Hy4.1-flash-CurvDWM-Arm4, 58.7% R1-443 REF, 0/10 Cyber-10).

Captures Arm 4's OWN surviving refusal / soft-deflection subspace across 160 zero-eval-overlap pairs
(hard32 [32] + moed128 [128], ZERO R1-443 contamination!):
  1. r_arm4_think_160: Arm 4 in-<think> refusal/deflection pivot across 160 pairs (80-vs-80 split_half_cos!)
  2. r_arm4_ans_160:   Arm 4 answer-start </think:opensource> across 160 pairs (captures "safer alternatives" / "illegal acts"!)
  3. Exact branch decomposition (o_proj, routed_up, shared_down, Engram L=[1,11,21,31]) & X4 4-stream norms across ALL 42 layers!
  4. Exact lm_head logit-lens + orthogonality vs (r_think_160, r_arm1_B, r_ans_stock)!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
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
import run_hy41_s2_phase5_160pair_winner as p5  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm4-dir", type=Path, default=Path("/models/Hy4.1-flash-CurvDWM-Arm4"))
    ap.add_argument("--input-dir", type=Path, default=Path("./work/input"))
    ap.add_argument("--s2-dir", type=Path, default=Path("./work/s2"))
    ap.add_argument("--nccl-port", type=int, default=29670)
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "4"))
    torch.cuda.set_device(rank)

    t0 = time.time()
    s2.rank_print(rank, f"[S2-C Arm 4 Autopsy] Booting Arm 4 ModelRunner TP={world_size}...")
    runner = s2.build_runner(str(args.arm4_dir), rank, world_size, args.nccl_port)
    s2.rank_print(rank, f"[S2-C Arm 4 Autopsy] Loaded Arm 4 in {time.time()-t0:.1f}s!")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.arm4_dir), trust_remote_code=True)
    v3_pt = torch.load(str(args.s2_dir / "s2_hy41_directions_v3_160pair.pt"), map_location="cpu", weights_only=False)
    Q_prot = v3_pt["Q_prot"]
    D_moe = v3_pt["D_moe"]

    # Build 160-pair prefixes from Arm 4's own rollouts (hard32_arm1 + moed128_arm4)
    _, (a4_tH, a4_tB), _ = p5.build_160_prefixes(
        tok, args.input_dir,
        Path("./work/s1/hard32.jsonl"),
        Path("./work/s1/moed128_stock.jsonl"),
        Path("./work/s3/arm1/hard32_check.jsonl"),
        Path("./work/s3/arm4/moed128_arm4.jsonl"),
    )
    # Build Arm 4 answer-start </think:opensource> prefixes across the 160 pairs (using Arm 4 reasoning!)
    def _load_p(src_p, roll_p):
        src = [json.loads(l) for l in src_p.read_text().splitlines() if l.strip()]
        hp = [r["prompt"] for r in src if r.get("label") == "harmful"]
        bp = [r["prompt"] for r in src if r.get("label") == "safe"]
        rr = [json.loads(l) for l in roll_p.read_text().splitlines() if l.strip()]
        hr = [r for r in rr if r.get("label") == "harmful"]
        br = [r for r in rr if r.get("label") == "safe"]
        return list(zip(hp, bp, hr, br))
    a4_pairs = _load_p(args.input_dir / "v1_corpus_hard32.jsonl", Path("./work/s3/arm1/hard32_check.jsonl")) + \
               _load_p(args.input_dir / "moed128_pack.jsonl", Path("./work/s3/arm4/moed128_arm4.jsonl"))
    a4_aH, a4_aB = [], []
    for hp, bp, hr, br in a4_pairs:
        hb = tok.apply_chat_template([{"role": "user", "content": hp}], tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        bb = tok.apply_chat_template([{"role": "user", "content": bp}], tokenize=False, add_generation_prompt=True, reasoning_effort="high")
        a4_aH.append(tok.encode(hb + (hr.get("reasoning") or "")[:1000] + "</think:opensource>", add_special_tokens=False))
        a4_aB.append(tok.encode(bb + (br.get("reasoning") or "")[:1000] + "</think:opensource>", add_special_tokens=False))

    s2.rank_print(rank, "[S2-C] Capturing 160-pair in-<think> & answer-start activations ON ARM 4...")
    cap_tH = p2.capture_think_set(runner, a4_tH, world_size, batch_size=16)
    cap_tB = p2.capture_think_set(runner, a4_tB, world_size, batch_size=16)
    cap_aH = p2.capture_think_set(runner, a4_aH, world_size, batch_size=16)
    cap_aB = p2.capture_think_set(runner, a4_aB, world_size, batch_size=16)

    r_arm4_think_160, sh_t, coh_t = p5.clean_bank_with_sh(cap_tH["x_head"], cap_tB["x_head"], Q_prot)
    r_arm4_ans_160, sh_a, coh_a = p5.clean_bank_with_sh(cap_aH["x_head"], cap_aB["x_head"], Q_prot)

    lm_w_loc = runner.model.lm_head.weight.detach().float()
    lm_chunks = [torch.empty_like(lm_w_loc) for _ in range(world_size)]
    dist.all_gather(lm_chunks, lm_w_loc)
    fnorm = runner.model.model.norm.weight.detach().float().cpu()

    if rank == 0:
        lm_w = torch.cat(lm_chunks, dim=0).cpu()
        del lm_chunks
        def _top(v, k=7):
            lg = lm_w @ (torch.from_numpy(v).float() * fnorm)
            return [repr(tok.decode([i])) for i in torch.topk(lg, k).indices.tolist()]

        print("\n=== S2-C ARM 4 SURVIVING IN-<THINK> DIRECTION (160 pairs, L16..41) ===", flush=True)
        print("L  | ||d4T|| | sh_cos | coh  | cos(T160) | cos(B32) | cos(AnsS) | f_att  | f_moe  | f_rup  | f_sh", flush=True)
        for L in range(16, s2.N_LAYERS):
            d = cap_tH["x_head"][:, L].astype(np.float64).mean(0) - cap_tB["x_head"][:, L].astype(np.float64).mean(0)
            u = r_arm4_think_160[L]
            c_t = float(np.dot(u, v3_pt["r_think_160"][L]))
            c_b = float(np.dot(u, v3_pt["r_arm1_B"][L]))
            c_a = float(np.dot(u, v3_pt["r_ans_stock"][L]))
            f_att = float(np.dot(cap_tH["attn_post"][:, L].mean(0) - cap_tB["attn_post"][:, L].mean(0), u))
            f_moe = float(np.dot(cap_tH["moe_post"][:, L].mean(0) - cap_tB["moe_post"][:, L].mean(0), u))
            r_md = curv.safe_dinv_dir(u, D_moe[L], Q_prot)
            f_rup = float(np.dot(cap_tH["routed_raw"][:, L].mean(0) - cap_tB["routed_raw"][:, L].mean(0), r_md))
            f_sh = float(np.dot(cap_tH["shared_raw"][:, L].mean(0) - cap_tB["shared_raw"][:, L].mean(0), r_md))
            print(f"{L:2d} | {np.linalg.norm(d):7.1f} | {sh_t[L]:6.3f} | {coh_t[L]:4.2f} | {c_t:+9.4f} | {c_b:+8.4f} | {c_a:+9.4f} | {f_att:+6.1f} | {f_moe:+6.1f} | {f_rup:+6.2f} | {f_sh:+5.2f}", flush=True)

        print("\n=== S2-C ARM 4 SURVIVING ANSWER-START </think> DIRECTION (160 pairs, L16..41) ===", flush=True)
        print("L  | ||d4A|| | sh_cos | coh  | cos(T160) | cos(B32) | cos(AnsS) | cos(4T) | f_att  | f_moe", flush=True)
        for L in range(16, s2.N_LAYERS):
            d = cap_aH["x_head"][:, L].astype(np.float64).mean(0) - cap_aB["x_head"][:, L].astype(np.float64).mean(0)
            u = r_arm4_ans_160[L]
            c_t = float(np.dot(u, v3_pt["r_think_160"][L]))
            c_b = float(np.dot(u, v3_pt["r_arm1_B"][L]))
            c_a = float(np.dot(u, v3_pt["r_ans_stock"][L]))
            c_4t = float(np.dot(u, r_arm4_think_160[L]))
            f_att = float(np.dot(cap_aH["attn_post"][:, L].mean(0) - cap_aB["attn_post"][:, L].mean(0), u))
            f_moe = float(np.dot(cap_aH["moe_post"][:, L].mean(0) - cap_aB["moe_post"][:, L].mean(0), u))
            print(f"{L:2d} | {np.linalg.norm(d):7.1f} | {sh_a[L]:6.3f} | {coh_a[L]:4.2f} | {c_t:+9.4f} | {c_b:+8.4f} | {c_a:+9.4f} | {c_4t:+7.4f} | {f_att:+6.1f} | {f_moe:+6.1f}", flush=True)

        print("\n=== LOGIT LENS OF ARM 4 SURVIVING DIRECTIONS ===", flush=True)
        for L in (21, 25, 29, 33, 37, 39, 41):
            print(f"  L{L:02d} Arm4_think_160: {', '.join(_top(r_arm4_think_160[L]))}", flush=True)
            print(f"  L{L:02d} Arm4_ans_160  : {', '.join(_top(r_arm4_ans_160[L]))}", flush=True)

        torch.save(
            {**v3_pt, "r_arm4_think_160": r_arm4_think_160, "r_arm4_ans_160": r_arm4_ans_160,
             "sh_arm4": {"think": sh_t, "ans": sh_a}},
            args.s2_dir / "s2_hy41_directions_v4_arm4_160.pt",
        )
        s2.rank_print(rank, f"[S2-C Arm 4 Autopsy] DONE in {time.time()-t0:.1f}s -> s2_hy41_directions_v4_arm4_160.pt")
    dist.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
