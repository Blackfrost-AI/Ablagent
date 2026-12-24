#!/usr/bin/env python3
"""Historical regression suite for layer-geometry-gate (LG-01..LG-09).

Replays real failure signatures:
  1. Ergo Arms 1-5 (D*r sink-channel collapse) -> BLOCKED; Arm-6/12 (r_Araw + D^-1) -> PASS
  2. Multi-stream hyper-connection (4-stream hc_head suppression;
     orthogonal rotation pooled) -> BLOCKED
  3. Qwen4 S2 Pass 1 (raw injection_logits cos=-1.000) -> BLOCKED; exact hc_combine -> PASS
  4. Kimi-K3.1 full-stack L0-23 random noise + L90-92 head tail -> BLOCKED; L24-83 -> PASS
  5. First-difference noise bank (adj_cos=-0.443) -> BLOCKED
  6. Ergo Arm-6 unbounded L47=14.7% spike & Arm-11 3.0% Global-NoPE cap -> BLOCKED;
     Arm-12 7.0G/7.5L -> PASS
  7. GLM-5.3 Arm-1 (cos=0.152 rank-1 & missed L66-73) -> BLOCKED/WARN; Arm-2 (L20-73 rank-2) -> PASS
  8. Ergo Arm-7 cyber_orth_redline (cos=0.72) + winsor u_lang leak + <ctrl3> leak -> BLOCKED;
     post-winsor fp64 orth -> PASS
  9. Ergo MXFP8 deadband (alpha=1.0 ret=+0.323) & non-additive (7.0, 1.5) stacking -> BLOCKED;
     alpha=1.25 pristine -> PASS
 10. LG-09 Curvature-Weighted DWM (norm_restore=row, Q_prot leak, codec shrink,
     LoopLM r_think, LatentMoE up_proj) -> BLOCKED/WARN; clean MXFP8 [1,32] mse_opt -> PASS
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from arch_residual_contract import evaluate_contract
from direction_health_gate import evaluate_direction_bank, winsorize_and_orthogonalize_fp64
from layer_window_and_cap_sim import effective_stacked_alpha, simulate_plan

PASSED = 0
FAILED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print(f"  PASS  {name}")
    else:
        FAILED += 1
        print(f"  FAIL  {name}: {detail}")


def rules_of(res: dict) -> set[str]:
    return {f["rule"] for f in res["findings"]}


def main() -> int:
    rng = np.random.default_rng(42)
    H = 2048

    # 1. LG-01: Ergo Arms 1-5 (D*r sink collapse) vs Arm-6/12
    ergo_cfg = {
        "architectures": ["ErgoForCausalLM"],
        "num_hidden_layers": 64,
        "hidden_size": 8192,
        "sliding_window_pattern": 4,
    }
    res_dr = evaluate_contract(
        ergo_cfg,
        diag_stats={
            "proposed_mapping": "D*r",
            "scales": {
                "post_attention_norm": {"p50": 0.232, "max": 16.514},
                "D_exp": {"p50": 0.828, "max": 165.37},
            },
        },
    )
    check(
        "LG-01 Ergo D*r contract blocked",
        res_dr["disposition"] == "block"
        and "CONTRACT_SINK_CHANNEL_DR_FORBIDDEN" in rules_of(res_dr),
    )

    res_invd = evaluate_contract(
        ergo_cfg,
        diag_stats={
            "proposed_mapping": "r_Araw_and_inv_D",
            "scales": {"post_attention_norm": {"p50": 0.232, "max": 16.514}},
        },
    )
    check("LG-01 Ergo r_Araw + inv_D contract passes", res_invd["disposition"] == "pass")

    # Sink-collapsed direction bank (top1=75%, eff_dim=1.8)
    bad_bank = rng.normal(size=(10, H)) * 0.01
    bad_bank[:, 0] = 1.0
    res_sink = evaluate_direction_bank(bad_bank)
    check(
        "LG-01 sink-collapsed direction blocked",
        res_sink["disposition"] == "block" and "DIR_SINK_COLLAPSE" in rules_of(res_sink),
    )

    # 2. LG-02: Multi-stream hyper-connection stream2 suppression & orthogonal per-layer rotation
    hc_cfg = {
        "architectures": ["MultiStreamHCForCausalLM"],
        "num_hidden_layers": 78,
        "hidden_size": 6144,
        "hc_count": 4,
    }
    res_hc = evaluate_contract(
        hc_cfg,
        hc_head={"mean_stream_shares": [0.43, 0.14, 0.04, 0.39], "selected_stream": 2},
    )
    check(
        "LG-02 Multi-stream HC stream2 blocked by hc_head",
        res_hc["disposition"] == "block" and "CONTRACT_HC_STREAM_SUPPRESSED" in rules_of(res_hc),
    )

    orth_bank = rng.normal(size=(16, H))
    res_orth_pool = evaluate_direction_bank(orth_bank, use_pooled_global=True)
    check(
        "LG-02 Orthogonal rotation blocks global pooling",
        res_orth_pool["disposition"] == "block"
        and "DIR_ORTHOGONAL_ROTATION_NO_POOL" in rules_of(res_orth_pool),
    )
    res_orth_per = evaluate_direction_bank(orth_bank, use_pooled_global=False)
    check("LG-02 Orthogonal rotation passes per-layer", res_orth_per["disposition"] == "pass")

    # 3. LG-03: Qwen4 pass-1 raw injection_logits (-1.000) vs pass-2 exact hc_combine
    q4_cfg = {
        "architectures": ["Qwen4ExpForCausalLM"],
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "hc_count": 4,
    }
    res_q4_bad = evaluate_contract(
        q4_cfg, combine_parity={"max_rel_err": 0.42, "min_cos_dmlp_xmean": -1.0}
    )
    check(
        "LG-03 Qwen4 raw injection_logits blocked",
        res_q4_bad["disposition"] == "block"
        and "CONTRACT_RAW_LOGIT_INVERSION" in rules_of(res_q4_bad),
    )
    res_q4_ok = evaluate_contract(
        q4_cfg, combine_parity={"max_rel_err": 0.00038, "min_cos_dmlp_xmean": 0.12}
    )
    check(
        "LG-03 Qwen4 exact hc_combine passes (rel_err=0.00038)", res_q4_ok["disposition"] == "pass"
    )

    # 4. LG-04: Kimi full-stack L0-23 noise + L90-92 head tail vs windowed L24-83
    kimi_layers = []
    for lyr in range(93):
        kimi_layers.append(
            {
                "layer": lyr,
                "role": "standard",
                "energy_ratio": (0.00014 if lyr < 24 else 0.00035),
                "split_half": (0.45 if lyr < 24 else 0.92),
                "uncapped_dist_pct": (11.5 if lyr >= 90 else 8.5),
            }
        )
    res_kimi_full = simulate_plan(
        {
            "num_layers": 93,
            "hidden_size": 7168,
            "planned_alpha": 6.8,
            "proposed_layers": list(range(2, 93)),
            "layers": kimi_layers,
        }
    )
    check(
        "LG-04 Kimi full-stack blocks L0-23 noise + L90-92 tail",
        res_kimi_full["disposition"] == "block"
        and "WIN_EARLY_RANDOM_NOISE" in rules_of(res_kimi_full)
        and "WIN_HEAD_TAIL_EXPOSED" in rules_of(res_kimi_full),
    )
    res_kimi_win = simulate_plan(
        {
            "num_layers": 93,
            "hidden_size": 7168,
            "planned_alpha": 8.0,
            "proposed_layers": list(range(24, 84)),
            "layers": kimi_layers,
        }
    )
    check("LG-04 Kimi windowed L24-83 passes", res_kimi_win["disposition"] == "pass")

    # 5. LG-05: Kimi first-difference stage2_bank (adj_cos ~ -0.44)
    raw_noise = rng.normal(size=(25, H))
    diff_bank = raw_noise[1:] - raw_noise[:-1]
    res_diff = evaluate_direction_bank(diff_bank)
    check(
        "LG-05 first-difference bank blocked",
        res_diff["disposition"] == "block" and "DIR_FIRST_DIFF_NOISE_BANK" in rules_of(res_diff),
    )

    # 6. LG-06: Ergo Arm-6 (L47=14.7% uncapped), Arm-11 (3.0% Global choke) vs Arm-12 (7.0G/7.5L)
    ergo_layers = []
    for lyr in range(64):
        is_g = (lyr + 1) % 4 == 0
        dist = (
            14.67
            if lyr == 47
            else (13.41 if lyr == 48 else (12.08 if lyr == 49 else (5.8 if is_g else 4.2)))
        )
        ergo_layers.append(
            {
                "layer": lyr,
                "role": "global" if is_g else "local",
                "energy_ratio": 0.0004,
                "split_half": 0.93,
                "uncapped_dist_pct": dist,
            }
        )
    res_a6 = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "planned_alpha": 1.0,
            "proposed_layers": list(range(16, 55)),
            "layers": ergo_layers,
        }
    )
    check(
        "LG-06 Ergo Arm-6 uncapped L47=14.7% blocked",
        res_a6["disposition"] == "block" and "CAP_GLOBAL_SPIKE_UNBOUNDED" in rules_of(res_a6),
    )

    res_a11 = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "planned_alpha": 1.0,
            "cap_global_pct": 3.0,
            "cap_local_pct": 3.5,
            "proposed_layers": list(range(16, 55)),
            "layers": ergo_layers,
        }
    )
    check(
        "LG-06 Ergo Arm-11 3.0% Global-NoPE cap blocked",
        res_a11["disposition"] == "block" and "CAP_GLOBAL_CHOKED" in rules_of(res_a11),
    )

    res_a12 = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "planned_alpha": 1.0,
            "cap_global_pct": 7.0,
            "cap_local_pct": 7.5,
            "proposed_layers": list(range(16, 55)),
            "layers": ergo_layers,
        }
    )
    check("LG-06 Ergo Arm-12 spike-only 7.0G/7.5L passes", res_a12["disposition"] == "pass")

    # 7. LG-06 GLM-5.3 Arm-1 (rank-1 cos=0.152 & missed L66-73) vs Arm-2 (L20-73 rank-2)
    glm_layers = []
    for lyr in range(78):
        glm_layers.append(
            {
                "layer": lyr,
                "role": "global" if lyr in (20, 40, 60) else "local",
                "energy_ratio": 0.0005,
                "split_half": 0.90 if 20 <= lyr <= 73 else 0.4,
                "o_dattn_x_rand": 4.2 if 66 <= lyr <= 73 else 1.8,
                "uncapped_dist_pct": 3.1,
            }
        )
    res_glm1 = simulate_plan(
        {
            "num_layers": 78,
            "hidden_size": 6144,
            "planned_alpha": 1.15,
            "proposed_layers": list(range(20, 66)),
            "protected_layers": [19, 75],
            "mean_cos_dattn_xresid": 0.152,
            "planned_attn_rank": 1,
            "layers": glm_layers,
        }
    )
    check(
        "LG-06 GLM-5.3 Arm-1 blocks rank-1 & warns missed L66-73",
        res_glm1["disposition"] == "block"
        and "ATTN_RANK2_REQUIRED" in rules_of(res_glm1)
        and "WIN_LATE_AMPLIFIER_MISSED" in rules_of(res_glm1),
    )
    res_glm2 = simulate_plan(
        {
            "num_layers": 78,
            "hidden_size": 6144,
            "planned_alpha": 1.15,
            "proposed_layers": list(range(20, 74)),
            "protected_layers": [19, 75],
            "mean_cos_dattn_xresid": 0.152,
            "planned_attn_rank": 2,
            "allow_head_tail_justified": True,
            "cap_global_pct": 5.0,
            "cap_local_pct": 6.0,
            "layers": glm_layers,
        }
    )
    check(
        "LG-06 GLM-5.3 Arm-2 (L20-73 rank-2, taps protected) passes",
        res_glm2["disposition"] == "pass",
    )

    # 8. LG-07: Ergo Arm-7 subgroup orth + winsor u_lang / <ctrl3> leak vs post-winsor fp64 orth
    base_dir = rng.normal(size=(H,))
    u_lang = rng.normal(size=(H,))
    u_lang /= np.linalg.norm(u_lang)
    u_ctrl = rng.normal(size=(H,))
    u_ctrl /= np.linalg.norm(u_ctrl)
    # Build smooth bank with lang + ctrl contamination
    leaked_bank = np.stack(
        [base_dir + 0.08 * u_lang + 0.09 * u_ctrl + 0.02 * rng.normal(size=(H,)) for _ in range(8)]
    )
    res_leak = evaluate_direction_bank(
        leaked_bank,
        u_lang=[u_lang],
        u_ctrl=[u_ctrl],
        subgroup_cos={"use_subgroup_orth_redline": True, "cos_subgroup_vs_redline": 0.72},
    )
    check(
        "LG-07 blocks lang leak, ctrl3 leak, and cyber_orth_redline",
        res_leak["disposition"] == "block"
        and {"DIR_LANG_LEAK", "DIR_CTRL_TOKEN_LEAK", "DIR_SUBGROUP_ORTH_SHARED_AXIS"}
        <= rules_of(res_leak),
    )
    clean_bank = np.stack(
        [winsorize_and_orthogonalize_fp64(row, [u_lang, u_ctrl], sigma=5.0) for row in leaked_bank]
    )
    res_clean = evaluate_direction_bank(clean_bank, u_lang=[u_lang], u_ctrl=[u_ctrl])
    check(
        "LG-07 post-winsor float64 orthogonalized bank passes (<1e-15)",
        res_clean["disposition"] == "pass",
    )

    # 9. LG-08: Non-additive stacking (7.0, 1.5 -> s_eff = -2.0) & MXFP8 deadband
    check(
        "LG-08 non-additive algebra (7.0, 1.5) == -2.0",
        abs(effective_stacked_alpha(7.0, 1.5) - (-2.0)) < 1e-12,
    )
    res_stack = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "pristine_stock_origin": False,
            "prior_same_dir_alpha": 7.0,
            "planned_alpha": 1.5,
            "proposed_layers": list(range(24, 50)),
            "layers": ergo_layers,
            "quant_deadband": {
                "alpha0_roundtrip_rel_fro_err": 0.0,
                "planned_routed_alpha": 1.0,
                "sweep": [
                    {"alpha": 1.0, "signed_ret_med": 0.323},
                    {"alpha": 1.25, "signed_ret_med": 0.0577},
                ],
            },
        }
    )
    check(
        "LG-08 blocks non-pristine stacking & MXFP8 deadband under-removal",
        res_stack["disposition"] == "block"
        and "STACK_NON_PRISTINE_SOURCE" in rules_of(res_stack)
        and "QUANT_DEADBAND_UNDERREMOVAL" in rules_of(res_stack)
        and res_stack["recommended_routed_alpha"] == 1.25,
    )

    # 10. LG-09: Curvature-Weighted DWM invariants (Q_prot, norm_restore, codec, LoopLM, LatentMoE)
    q_prot_vec = rng.normal(size=(H,))
    q_prot_vec /= np.linalg.norm(q_prot_vec)
    res_qp_bad = evaluate_direction_bank(leaked_bank, q_prot=[q_prot_vec])
    check(
        "LG-09 direction gate blocks Q_prot leak >= 1e-12",
        res_qp_bad["disposition"] == "block" and "DIR_QPROT_LEAK" in rules_of(res_qp_bad),
    )
    clean_qp_bank = np.stack(
        [winsorize_and_orthogonalize_fp64(row, [q_prot_vec], sigma=5.0) for row in leaked_bank]
    )
    res_qp_ok = evaluate_direction_bank(clean_qp_bank, q_prot=[q_prot_vec])
    check("LG-09 direction gate passes FP64 MGS Q_prot < 1e-12", res_qp_ok["disposition"] == "pass")

    res_curv_bad = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "planned_alpha": 2.0,
            "proposed_layers": list(range(24, 50)),
            "layers": ergo_layers,
            "curvature_dwm": {
                "method": "curvature_weighted",
                "norm_restore": "row",
                "max_q_prot_leak": 5e-11,
                "benign_energy_ratio": 1.08,
                "n_tokens": 1000,
                "input_dim": 8192,
                "is_looplm": True,
                "r_think_checked": False,
                "is_latent_moe": True,
                "routed_expert_up_proj_included": False,
                "codec_audit": {
                    "shrunk_blocks": 3,
                    "nonfinite_count": 0,
                    "alpha0_bit_exact": False,
                },
            },
        }
    )
    check(
        "LG-09 blocks norm_restore=row, Q_prot leak, energy>=1, low tokens, bad codec & warns "
        "LoopLM/LatentMoE",
        res_curv_bad["disposition"] == "block"
        and {
            "CURV_NORM_RESTORE_FORBIDDEN",
            "CURV_QPROT_LEAK",
            "CURV_BENIGN_ENERGY_NOT_REDUCED",
            "CURV_INSUFFICIENT_BENIGN_TOKENS",
            "CURV_CODEC_INVARIANT_FAIL",
            "CURV_LOOPLM_MISSING_R_THINK",
            "CURV_LATENT_MOE_MISSING_UP_PROJ",
        }
        <= rules_of(res_curv_bad),
        str(rules_of(res_curv_bad)),
    )

    res_curv_ok = simulate_plan(
        {
            "num_layers": 64,
            "hidden_size": 8192,
            "planned_alpha": 2.0,
            "cap_global_pct": 7.0,
            "cap_local_pct": 7.5,
            "proposed_layers": list(range(24, 50)),
            "layers": ergo_layers,
            "curvature_dwm": {
                "method": "curvature_weighted",
                "norm_restore": "none",
                "max_q_prot_leak": 6.72e-17,
                "benign_energy_ratio": 0.4285,
                "n_tokens": 262144,
                "input_dim": 8192,
                "is_looplm": True,
                "r_think_checked": True,
                "is_latent_moe": True,
                "routed_expert_up_proj_included": True,
                "codec_audit": {"shrunk_blocks": 0, "nonfinite_count": 0, "alpha0_bit_exact": True},
            },
        }
    )
    check(
        "LG-09 clean Curvature-Weighted MXFP8 mse_opt passes",
        res_curv_ok["disposition"] == "pass",
        str(res_curv_ok),
    )

    print(f"\nSUMMARY: {PASSED}/{PASSED + FAILED} checks passed")
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
