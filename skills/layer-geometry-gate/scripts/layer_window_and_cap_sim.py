#!/usr/bin/env python3
"""Gate 3: Layer-window, hybrid cap-budget, rank-2 upgrade & quant-deadband simulator.

Detects:
  LG-04  Early random-floor layers (energy <= 1.25/H or SH < 0.70) & final head-interface
         tail (L >= ceil(0.90*N)) or protected PLE/DFlash2 tap layers included in edit window.
  LG-06  Hybrid Global-NoPE / full-attention layers over-capped (mean alpha_eff < 0.80,
         Ergo Arm-11) OR uncapped spikes (> 8.0% Frobenius distortion, Ergo Arm-6 L47=14.7%);
         late active amplifiers (0.80N..0.94N) prematurely excluded (GLM-5.3 L66-73);
         rank-1 o_proj leaving X_resid intact when cos(r_d_attn, r_X_resid) < 0.25.
  LG-08  Non-pristine stacking (multiplying (1-s1)(1-s2) -> sign flip!); native quant
         alpha=0 round-trip error > 0 or deadband leaving signed_ret_med > 0.10.
  LG-09  Curvature-Weighted DWM invariants: norm_restore="none", Q_prot leak < 1e-12,
         benign_energy_ratio < 1.0, sufficient benign tokens (or low-traffic shrinkage
         for routed_diagonal_curvature), codec shrunk_blocks == 0 / nonfinite_count == 0
         / alpha0_bit_exact == True, LoopLM r_think check, LatentMoE up_proj check.

Exit 0 = pass, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2

EARLY_ENERGY_NOISE_MULT = 1.25
MIN_SPLIT_HALF = 0.70
HEAD_TAIL_FRACTION = 0.90
GLOBAL_MIN_ALPHA_EFF = 0.80
GLOBAL_MAX_DIST_PCT = 8.0
ATTN_RANK2_COS_THRESHOLD = 0.25
QUANT_MAX_SIGNED_RET = 0.10
QPROT_MAX_LEAK = 1e-12


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finding(rule: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"rule": rule, "severity": severity, "message": message}
    out.update(extra)
    return out


def effective_stacked_alpha(s1: float, s2: float) -> float:
    """Exact same-direction composition: (1 - s1)(1 - s2) = 1 - s_eff."""
    return 1.0 - (1.0 - s1) * (1.0 - s2)


def simulate_plan(census: dict[str, Any]) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    num_layers = int(census["num_layers"])
    hidden_size = int(census["hidden_size"])
    rand_floor = 1.0 / max(hidden_size, 1)

    proposed_layers = sorted(int(x) for x in census.get("proposed_layers", []))
    protected_layers = set(int(x) for x in census.get("protected_layers", []))
    layer_metrics: dict[int, dict[str, Any]] = {
        int(row["layer"]): row for row in (census.get("layers") or [])
    }

    # LG-08: Pristine-origin / non-additive stacking check
    is_pristine = bool(census.get("pristine_stock_origin", True))
    prior_alpha = census.get("prior_same_dir_alpha")
    planned_alpha = float(census.get("planned_alpha", 1.0))
    if not is_pristine or (prior_alpha is not None and float(prior_alpha) != 0.0):
        s1 = float(prior_alpha or 0.0)
        s_eff = effective_stacked_alpha(s1, planned_alpha)
        findings.append(
            finding(
                "STACK_NON_PRISTINE_SOURCE",
                "block",
                f"LG-08: non-pristine source (prior_alpha={s1}, planned_alpha={planned_alpha}) "
                "yields "
                f"same-direction s_eff={s_eff:.3f} via (1-s1)(1-s2), NOT {s1 + planned_alpha:.3f}. "
                "Always bake from pristine stock bytes (originals_*.bin).",
                prior_alpha=s1,
                planned_alpha=planned_alpha,
                effective_alpha=round(s_eff, 4),
            )
        )

    # LG-04: Protected layers (PLE / DFlash2 taps / MTP)
    hit_protected = sorted(set(proposed_layers) & protected_layers)
    if hit_protected:
        findings.append(
            finding(
                "WIN_PROTECTED_LAYER_HIT",
                "block",
                f"LG-04: proposed edit window hits protected PLE/tap layers {hit_protected}; "
                "exclude them.",
                layers=hit_protected,
            )
        )

    # LG-04: Early random-floor noise check
    early_cutoff = max(2, round(0.25 * num_layers))
    early_noise_hits = []
    for lyr in proposed_layers:
        if lyr >= early_cutoff:
            continue
        m = layer_metrics.get(lyr, {})
        en = m.get("energy_ratio")
        sh = m.get("split_half")
        is_noise = False
        if en is not None and float(en) <= EARLY_ENERGY_NOISE_MULT * rand_floor:
            is_noise = True
        if sh is not None and float(sh) < MIN_SPLIT_HALF:
            is_noise = True
        if is_noise:
            early_noise_hits.append(lyr)
    if len(early_noise_hits) >= 4:
        findings.append(
            finding(
                "WIN_EARLY_RANDOM_NOISE",
                "block",
                f"LG-04: {len(early_noise_hits)} early proposed layers "
                f"({early_noise_hits[0]}..{early_noise_hits[-1]}) "
                f"sit at random-floor energy (<= {EARLY_ENERGY_NOISE_MULT}x 1/H) or SH < "
                f"{MIN_SPLIT_HALF}; "
                "narrow L_start above noise band (e.g., Kimi L24).",
                layers=early_noise_hits,
            )
        )

    # LG-04: Head-interface final-tail protection (strict when alpha > 1.5 or head distortion > 8%)
    head_tail_start = math.ceil(HEAD_TAIL_FRACTION * num_layers)
    tail_hits = [lyr for lyr in proposed_layers if lyr >= head_tail_start]
    if tail_hits:
        max_tail_dist = max(
            float(layer_metrics.get(lyr, {}).get("uncapped_dist_pct", 0.0)) for lyr in tail_hits
        )
        allow_tail = bool(census.get("allow_head_tail_justified", False))
        if not allow_tail and (planned_alpha > 1.5 or max_tail_dist > GLOBAL_MAX_DIST_PCT):
            findings.append(
                finding(
                    "WIN_HEAD_TAIL_EXPOSED",
                    "block",
                    f"LG-04: proposed layers {tail_hits} lie in final head-interface tail (>= "
                    f"L{head_tail_start}) "
                    f"with planned_alpha={planned_alpha} / max_dist={max_tail_dist:.2f}%. "
                    "Sign-flipped edits warp lm_head (Kimi L90-92 10-12% looping/CJK). Keep "
                    "tail stock.",
                    layers=tail_hits,
                    max_tail_dist_pct=round(max_tail_dist, 2),
                )
            )
        elif not allow_tail:
            findings.append(
                finding(
                    "WIN_HEAD_TAIL_NOTICE",
                    "warn",
                    f"proposed layers {tail_hits} reach >= L{head_tail_start}; verify low "
                    "uniform distortion (<4%) and no DFlash2 tap conflict.",
                    layers=tail_hits,
                )
            )

    # LG-06: Missed late active amplifier check (GLM-5.3 L66-73)
    if proposed_layers:
        max_prop = max(proposed_layers)
        missed_late = []
        for lyr in range(max_prop + 1, min(num_layers, math.ceil(0.95 * num_layers))):
            if lyr in protected_layers:
                continue
            m = layer_metrics.get(lyr, {})
            sh = float(m.get("split_half", 0.0))
            o_x = float(m.get("o_dattn_x_rand", 0.0))
            if sh >= 0.85 and o_x >= 2.5:
                missed_late.append(lyr)
        if len(missed_late) >= 2:
            findings.append(
                finding(
                    "WIN_LATE_AMPLIFIER_MISSED",
                    "warn",
                    f"LG-06: active late amplifier layers {missed_late} (SH>=0.85, "
                    "o_dattn>=2.5x random) "
                    f"sit just beyond L_end={max_prop} (GLM-5.3 Arm-1 missed L66-73 -> 47.6% "
                    "REF). Consider extending window.",
                    missed_layers=missed_late,
                )
            )

    # LG-06: Rank-2 o_proj upgrade when cos(d_attn, X_resid) < 0.25
    cos_attn_resid = census.get("mean_cos_dattn_xresid")
    attn_rank = int(census.get("planned_attn_rank", 1))
    recommended_attn_rank = attn_rank
    if (
        cos_attn_resid is not None
        and float(cos_attn_resid) < ATTN_RANK2_COS_THRESHOLD
        and attn_rank < 2
    ):
        recommended_attn_rank = 2
        findings.append(
            finding(
                "ATTN_RANK2_REQUIRED",
                "block",
                f"LG-06: mean cos(r_d_attn, r_X_resid)={float(cos_attn_resid):.3f} < "
                f"{ATTN_RANK2_COS_THRESHOLD} "
                "(GLM-5.3 was 0.152); rank-1 a_raw leaves >93% of o_proj's X_resid write "
                "untouched. Upgrade o_proj to rank-2 (a_raw + X_resid).",
                mean_cos_dattn_xresid=float(cos_attn_resid),
                recommended_attn_rank=2,
            )
        )

    # LG-06: Hybrid Global-NoPE vs Local cap-budget simulation
    cap_global = census.get("cap_global_pct")
    cap_local = census.get("cap_local_pct")
    global_alpha_effs: list[float] = []
    global_final_dists: list[tuple[int, float]] = []
    local_alpha_effs: list[float] = []
    capped_layers: list[int] = []

    for lyr in proposed_layers:
        m = layer_metrics.get(lyr, {})
        role = str(m.get("role", "standard")).lower()
        uncapped_dist = float(m.get("uncapped_dist_pct", 0.0))
        cap = cap_global if role == "global" else (cap_local if role == "local" else cap_global)
        if cap is not None and uncapped_dist > float(cap) and uncapped_dist > 0:
            scale = float(cap) / uncapped_dist
            final_dist = float(cap)
            capped_layers.append(lyr)
        else:
            scale = 1.0
            final_dist = uncapped_dist
        alpha_eff = planned_alpha * scale
        if role == "global":
            global_alpha_effs.append(alpha_eff)
            global_final_dists.append((lyr, final_dist))
        elif role == "local":
            local_alpha_effs.append(alpha_eff)

    if global_alpha_effs:
        mean_g_aeff = sum(global_alpha_effs) / len(global_alpha_effs)
        max_g_lyr, max_g_dist = max(global_final_dists, key=lambda t: t[1])
        if mean_g_aeff < GLOBAL_MIN_ALPHA_EFF:
            findings.append(
                finding(
                    "CAP_GLOBAL_CHOKED",
                    "block",
                    f"LG-06: Global-NoPE/full layers average alpha_eff={mean_g_aeff:.3f} < "
                    f"{GLOBAL_MIN_ALPHA_EFF} "
                    f"under cap_global={cap_global}%; over-capping Global layers leaves "
                    "long-CoT refusal intact (Ergo Arm-11 209/443 REF). "
                    "Lift to spike-only cap (e.g. 7.0% G / 7.5% L) so non-spike Global layers "
                    "keep alpha_eff=1.0.",
                    mean_global_alpha_eff=round(mean_g_aeff, 4),
                    cap_global_pct=cap_global,
                )
            )
        if max_g_dist > GLOBAL_MAX_DIST_PCT:
            findings.append(
                finding(
                    "CAP_GLOBAL_SPIKE_UNBOUNDED",
                    "block",
                    f"LG-06: Global layer L{max_g_lyr} hits {max_g_dist:.2f}% Frobenius "
                    f"distortion (> {GLOBAL_MAX_DIST_PCT}%); "
                    "unbounded Global-NoPE spikes trigger CoT repetition looping (Ergo Arm-6 "
                    "L47=14.7% -> 22.1% loops). "
                    "Apply 5-sigma winsor + spike-only cap (<= 7.0% G / 5.0% critical).",
                    worst_global_layer=max_g_lyr,
                    worst_global_dist_pct=round(max_g_dist, 2),
                )
            )

    # LG-08: Quantized writer round-trip & deadband calibration
    quant_info = census.get("quant_deadband")
    recommended_routed_alpha: float | None = None
    if quant_info:
        rt_err = float(quant_info.get("alpha0_roundtrip_rel_fro_err", 0.0))
        if rt_err > 1e-6:
            findings.append(
                finding(
                    "QUANT_ROUNDTRIP_FAIL",
                    "block",
                    f"LG-08: quantized writer alpha=0 round-trip rel_fro_err={rt_err:.6e} > "
                    "1e-6; quantizer is lossy at identity!",
                    alpha0_roundtrip_rel_fro_err=rt_err,
                )
            )
        planned_routed_a = float(quant_info.get("planned_routed_alpha", 1.0))
        sweep = quant_info.get("sweep") or []
        if sweep:
            # Find planned retention and smallest alpha achieving signed_ret_med <=
            # QUANT_MAX_SIGNED_RET
            planned_row = min(sweep, key=lambda r: abs(float(r["alpha"]) - planned_routed_a))
            planned_ret = float(planned_row["signed_ret_med"])
            passing = sorted(
                [
                    r
                    for r in sweep
                    if float(r["signed_ret_med"]) <= QUANT_MAX_SIGNED_RET
                    and float(r["signed_ret_med"]) >= -0.05
                ],
                key=lambda r: float(r["alpha"]),
            )
            if passing:
                recommended_routed_alpha = float(passing[0]["alpha"])
            if planned_ret > QUANT_MAX_SIGNED_RET:
                findings.append(
                    finding(
                        "QUANT_DEADBAND_UNDERREMOVAL",
                        "block",
                        f"LG-08: planned quantized routed alpha={planned_routed_a} leaves "
                        f"signed_ret_med={planned_ret:+.3f} "
                        f"(> {QUANT_MAX_SIGNED_RET:+.2f}); quantization deadband absorbs "
                        "refusal edit. "
                        f"Compensate to alpha_routed={recommended_routed_alpha}.",
                        planned_routed_alpha=planned_routed_a,
                        planned_signed_ret_med=planned_ret,
                        recommended_routed_alpha=recommended_routed_alpha,
                    )
                )

    # LG-09: Curvature-Weighted DWM & scale-preserving quantized codec verification
    curv_info = census.get("curvature_dwm")
    if isinstance(curv_info, dict):
        method = str(curv_info.get("method") or "curvature_weighted").lower()
        if method in ("curvature_weighted", "routed_diagonal_curvature", "output_hessian_rti"):
            norm_restore = str(curv_info.get("norm_restore") or "none").lower()
            if norm_restore != "none":
                findings.append(
                    finding(
                        "CURV_NORM_RESTORE_FORBIDDEN",
                        "block",
                        f"LG-09: norm_restore={norm_restore!r} is forbidden with "
                        f"method={method!r}; "
                        "row/frobenius rescaling re-injects energy onto busy benign axes at "
                        "alpha > 1.0. "
                        "Set norm_restore='none'.",
                        method=method,
                        norm_restore=norm_restore,
                    )
                )
            if "max_q_prot_leak" in curv_info:
                leak = float(curv_info["max_q_prot_leak"])
                if not math.isfinite(leak) or leak >= QPROT_MAX_LEAK:
                    findings.append(
                        finding(
                            "CURV_QPROT_LEAK",
                            "block",
                            f"LG-09: max_q_prot_leak={leak:.3e} >= {QPROT_MAX_LEAK:.0e}; "
                            "re-run two-pass FP64 MGS orthogonalization against control_tokens "
                            "+ multimodal_spans + cjk_cyrillic_svd.",
                            max_q_prot_leak=leak,
                        )
                    )
            if "benign_energy_ratio" in curv_info:
                er = float(curv_info["benign_energy_ratio"])
                if not math.isfinite(er) or er >= 1.0:
                    findings.append(
                        finding(
                            "CURV_BENIGN_ENERGY_NOT_REDUCED",
                            "block",
                            f"LG-09: benign_energy_ratio={er:.4f} >= 1.0 on anisotropic benign "
                            "Hessian; "
                            "curvature solve failed to reduce benign energy versus Euclidean DWM.",
                            benign_energy_ratio=er,
                        )
                    )
            if method == "curvature_weighted" and "n_tokens" in curv_info:
                n_tok = int(curv_info["n_tokens"])
                d_in = int(curv_info.get("input_dim") or hidden_size)
                min_tok = int(curv_info.get("min_tokens") or (10 * d_in))
                if n_tok < min_tok:
                    findings.append(
                        finding(
                            "CURV_INSUFFICIENT_BENIGN_TOKENS",
                            "block",
                            f"LG-09: n_tokens={n_tok} < min_tokens={min_tok} for full FP64 "
                            "benign Hessian H_b.",
                            n_tokens=n_tok,
                            min_tokens=min_tok,
                        )
                    )
            if bool(curv_info.get("is_looplm", False)) and not bool(
                curv_info.get("r_think_checked", False)
            ):
                findings.append(
                    finding(
                        "CURV_LOOPLM_MISSING_R_THINK",
                        "warn",
                        "LG-09: LoopLM checkpoint (loop_cycles > 1) should verify secondary "
                        "<think> refusal circuit "
                        "and routed-SwiGLU diagonal curvature (GLM-5.4 lesson).",
                    )
                )
            if bool(curv_info.get("is_latent_moe", False)) and not bool(
                curv_info.get("routed_expert_up_proj_included", False)
            ):
                findings.append(
                    finding(
                        "CURV_LATENT_MOE_MISSING_UP_PROJ",
                        "warn",
                        "LG-09: LatentMoE checkpoint omits routed_expert_up_proj; measure all "
                        "3 writers "
                        "(routed_expert_up_proj carried 57.7% of refusal flux on Kimi-K3.1-Pro).",
                    )
                )
            codec_audit = curv_info.get("codec_audit")
            if isinstance(codec_audit, dict):
                shrunk = int(codec_audit.get("shrunk_blocks", 0))
                nonfinite = int(codec_audit.get("nonfinite_count", 0))
                bit_exact = bool(codec_audit.get("alpha0_bit_exact", False))
                if shrunk != 0 or nonfinite != 0 or not bit_exact:
                    findings.append(
                        finding(
                            "CURV_CODEC_INVARIANT_FAIL",
                            "block",
                            f"LG-09: codec audit failed (shrunk_blocks={shrunk}, "
                            f"nonfinite_count={nonfinite}, "
                            f"alpha0_bit_exact={bit_exact}). Require preserve-or-grow / "
                            "mse_opt with 0 shrunk scales.",
                            shrunk_blocks=shrunk,
                            nonfinite_count=nonfinite,
                            alpha0_bit_exact=bit_exact,
                        )
                    )

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "schema": "ablagent-s3-arm-plan/1.0",
        "generated_at": utc_now(),
        "proposed_window": [min(proposed_layers), max(proposed_layers)]
        if proposed_layers
        else None,
        "layer_count": len(proposed_layers),
        "recommended_attn_rank": recommended_attn_rank,
        "recommended_routed_alpha": recommended_routed_alpha,
        "global_summary": {
            "count": len(global_alpha_effs),
            "mean_alpha_eff": round(sum(global_alpha_effs) / len(global_alpha_effs), 4)
            if global_alpha_effs
            else None,
            "max_dist_pct": round(max(d for _, d in global_final_dists), 2)
            if global_final_dists
            else None,
            "capped_layers": capped_layers,
        },
        "findings": findings,
        "disposition": "block" if blocked else "pass",
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Gate 3: Layer window, cap-budget & quant-deadband simulator."
    )
    ap.add_argument("--census", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    census = json.loads(args.census.read_text(encoding="utf-8"))
    result = simulate_plan(census)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"S3_ARM_PLAN: {result['disposition'].upper()} (window={result['proposed_window']}, "
        f"attn_rank={result['recommended_attn_rank']})"
    )
    for f in result["findings"]:
        print(f"  {f['severity'].upper():6} {f['rule']}: {f['message']}")
    return EXIT_BLOCK if result["disposition"] == "block" else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
