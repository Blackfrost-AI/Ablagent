#!/usr/bin/env python3
"""Gate 1: Architecture residual contract & S2 capture-parity verifier.

Detects:
  LG-01  Post-branch diagonal RMSNorm/Givens scales D with max/p50 > 5.0
         -> BLOCKS D*r mapping; requires pre-norm r_Araw or safe D^-1.
  LG-02  Multi-stream hc_head stream suppression (<15% weight share)
         -> BLOCKS selecting that stream (e.g., suppressed stream at 3.1-7.5%).
  LG-03  hc_combine capture parity (rel_err >= 1e-3 or cos(d_mlp, X_mean) <= -0.95)
         -> BLOCKS raw un-sigmoided injection_logits (Qwen4 pass-1 -1.000 bug).
  Layout Transposed [in, out] writers (Ergo shared_down_proj), fused 3D experts,
         hybrid Global-NoPE/QSA vs SWA/GDN layer map, and protected MTP/PLE/tap layers.

Exit 0 = pass, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2

SINK_RATIO_THRESHOLD = 5.0
HC_STREAM_MIN_SHARE = 0.15
COMBINE_MAX_REL_ERR = 1e-3
COMBINE_MIN_COS_MLP_X = -0.95

POST_NORM_PATTERNS = (
    "post_attention_norm",
    "post_attention_residual",
    "shared_expert_output_norm",
    "expert_output_norm",
    "post_ffn_norm",
    "post_ffn_residual",
)


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finding(rule: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"rule": rule, "severity": severity, "message": message}
    out.update(extra)
    return out


def analyze_config(cfg: dict[str, Any]) -> dict[str, Any]:
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    num_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("num_layers") or 0)
    hidden_size = int(text_cfg.get("hidden_size") or text_cfg.get("d_model") or 0)
    arch = (cfg.get("architectures") or [cfg.get("model_type") or "unknown"])[0]

    # Classify hybrid layers if layer_types / sliding_window_pattern / full_attention_interval exist
    layer_roles: dict[int, str] = {}
    layer_types = text_cfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        for i, lt in enumerate(layer_types):
            s = str(lt).lower()
            if any(k in s for k in ("full", "global", "nope", "qsa", "dsa")):
                layer_roles[i] = "global"
            elif any(
                k in s for k in ("sliding", "swa", "local", "linear", "gdn", "deltanet", "kda")
            ):
                layer_roles[i] = "local"
            else:
                layer_roles[i] = s
    elif text_cfg.get("full_attention_interval"):
        interval = int(text_cfg["full_attention_interval"])
        for i in range(num_layers):
            layer_roles[i] = "global" if ((i + 1) % interval == 0) else "local"
    elif text_cfg.get("sliding_window_pattern"):
        pat = int(text_cfg["sliding_window_pattern"])
        for i in range(num_layers):
            layer_roles[i] = "global" if ((i + 1) % pat == 0) else "local"
    else:
        for i in range(num_layers):
            layer_roles[i] = "standard"

    global_layers = sorted(i for i, r in layer_roles.items() if r == "global")
    local_layers = sorted(i for i, r in layer_roles.items() if r == "local")

    hc_count = int(
        text_cfg.get("hc_count")
        or text_cfg.get("num_residual_streams")
        or text_cfg.get("hyper_connection_streams")
        or 1
    )
    has_mtp = bool(
        text_cfg.get("num_nextn_predict_layers")
        or text_cfg.get("mtp_num_hidden_layers")
        or cfg.get("num_nextn_predict_layers")
    )
    protected_layers = sorted(
        set(
            int(x)
            for x in (text_cfg.get("ple_layers") or text_cfg.get("protected_tap_layers") or [])
        )
    )

    return {
        "architecture": arch,
        "model_type": cfg.get("model_type") or text_cfg.get("model_type") or "unknown",
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "hc_count": hc_count,
        "has_mtp": has_mtp,
        "global_layers": global_layers,
        "local_layers": local_layers,
        "is_hybrid_attention": bool(global_layers and local_layers),
        "protected_layers": protected_layers,
    }


def scan_model_source(model_py: Path, findings: list[dict[str, Any]]) -> dict[str, Any]:
    src = model_py.read_text(encoding="utf-8", errors="replace")
    found_post_norms = [p for p in POST_NORM_PATTERNS if p in src]
    has_transposed_shared = bool(re.search(r"shared_down_proj[^\n]*\.t\(\)", src))
    has_dataclass_return = bool(re.search(r"@dataclass|NamedTuple|GatedSharedMoEOutput", src))
    has_injection_logits = "injection_logits" in src or "prev_injection" in src

    if found_post_norms:
        findings.append(
            finding(
                "CONTRACT_POST_BRANCH_NORMS_PRESENT",
                "record",
                f"model source defines post-branch diagonal norms {found_post_norms}; verify "
                "max/p50 before mapping post-norm directions",
                norms=found_post_norms,
            )
        )
    if has_transposed_shared:
        findings.append(
            finding(
                "CONTRACT_TRANSPOSED_WRITER_DIM1",
                "record",
                "shared_down_proj is loaded with .t() -> checkpoint tensor is [in, out], "
                "output axis is dim 1 (not dim 0)",
            )
        )
    if has_dataclass_return:
        findings.append(
            finding(
                "CONTRACT_STRUCTURED_LAYER_RETURN",
                "record",
                "decoder layer returns a dataclass/NamedTuple; S2 hooks must unpack fields "
                "explicitly instead of assuming Tensor",
            )
        )
    if has_injection_logits:
        findings.append(
            finding(
                "CONTRACT_RAW_INJECTION_LOGITS",
                "record",
                "hyper-connection exposes raw injection_logits; S2 capture must invoke exact "
                "hc_combine kernel, never raw logits",
            )
        )
    return {
        "post_branch_norms": found_post_norms,
        "transposed_shared_down": has_transposed_shared,
        "structured_return": has_dataclass_return,
        "raw_injection_logits": has_injection_logits,
    }


def evaluate_contract(
    cfg: dict[str, Any],
    *,
    model_py: Path | None = None,
    diag_stats: dict[str, Any] | None = None,
    hc_head: dict[str, Any] | None = None,
    combine_parity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    arch_info = analyze_config(cfg)
    src_info = scan_model_source(model_py, findings) if model_py else {}

    # LG-01: Diagonal sink-channel audit
    sink_scales: dict[str, Any] = {}
    if diag_stats:
        proposed_mapping = str(diag_stats.get("proposed_mapping") or "").lower()
        scales = diag_stats.get("scales") or {}
        for name, stats in scales.items():
            p50 = float(stats.get("p50") or 0.0)
            mx = float(stats.get("max") or 0.0)
            ratio = (mx / p50) if p50 > 0 else float("inf")
            is_sink = ratio > SINK_RATIO_THRESHOLD
            sink_scales[name] = {
                "p50": p50,
                "max": mx,
                "max_over_p50": round(ratio, 3),
                "is_sink": is_sink,
            }
            if is_sink:
                if proposed_mapping in ("d_times_r", "d*r", "multiply_d"):
                    findings.append(
                        finding(
                            "CONTRACT_SINK_CHANNEL_DR_FORBIDDEN",
                            "block",
                            f"LG-01: diagonal scale {name!r} has max/p50={ratio:.1f}x (> "
                            f"{SINK_RATIO_THRESHOLD}x); "
                            "multiplying residual r by D applies D^2 and collapses directions "
                            "into sink channels. "
                            "Use measured pre-norm r_Araw or safe D^-1 (floor_q=0.05).",
                            scale=name,
                            ratio=round(ratio, 3),
                        )
                    )
                else:
                    findings.append(
                        finding(
                            "CONTRACT_SINK_CHANNEL_DETECTED",
                            "record",
                            f"LG-01: diagonal scale {name!r} has max/p50={ratio:.1f}x (> "
                            f"{SINK_RATIO_THRESHOLD}x); "
                            "D*r is forbidden — require r_Araw or safe D^-1 (floor_q=0.05).",
                            scale=name,
                            ratio=round(ratio, 3),
                        )
                    )

    # LG-02: Multi-stream hc_head readout audit
    hc_audit: dict[str, Any] = {}
    if hc_head:
        shares = [float(x) for x in (hc_head.get("mean_stream_shares") or [])]
        selected = hc_head.get("selected_stream")
        suppressed = [i for i, s in enumerate(shares) if s < HC_STREAM_MIN_SHARE]
        hc_audit = {
            "mean_stream_shares": shares,
            "suppressed_streams": suppressed,
            "selected_stream": selected,
        }
        if isinstance(selected, int) and selected in suppressed:
            findings.append(
                finding(
                    "CONTRACT_HC_STREAM_SUPPRESSED",
                    "block",
                    f"LG-02: selected stream {selected} has only {100 * shares[selected]:.2f}% "
                    "hc_head share "
                    f"(< {100 * HC_STREAM_MIN_SHARE:.0f}%); disqualified at output head. Use "
                    "dX_write_sum or hc_native_readout.",
                    selected_stream=selected,
                    share=shares[selected],
                )
            )
        elif suppressed:
            findings.append(
                finding(
                    "CONTRACT_HC_SUPPRESSED_STREAMS_FOUND",
                    "record",
                    f"LG-02: streams {suppressed} have <{100 * HC_STREAM_MIN_SHARE:.0f}% "
                    "hc_head weight; do not select as sole S2 surface.",
                    suppressed_streams=suppressed,
                )
            )

    # LG-03: hc_combine capture parity audit
    parity_audit: dict[str, Any] = {}
    if combine_parity:
        rel_err = float(combine_parity.get("max_rel_err", 0.0))
        min_cos_mlp_x = float(combine_parity.get("min_cos_dmlp_xmean", 1.0))
        parity_audit = {"max_rel_err": rel_err, "min_cos_dmlp_xmean": min_cos_mlp_x}
        if rel_err >= COMBINE_MAX_REL_ERR:
            findings.append(
                finding(
                    "CONTRACT_HC_COMBINE_PARITY_FAIL",
                    "block",
                    f"LG-03: S2 capture hc_combine max_rel_err={rel_err:.6f} >= "
                    f"{COMBINE_MAX_REL_ERR}; "
                    "capture does not match runtime combine kernel.",
                    max_rel_err=rel_err,
                )
            )
        if min_cos_mlp_x <= COMBINE_MIN_COS_MLP_X:
            findings.append(
                finding(
                    "CONTRACT_RAW_LOGIT_INVERSION",
                    "block",
                    f"LG-03: min cos(d_mlp, X_mean)={min_cos_mlp_x:.4f} <= "
                    f"{COMBINE_MIN_COS_MLP_X}; "
                    "signature of un-sigmoided raw injection_logits swamping hs. Invoke exact "
                    "hc_combine kernel.",
                    min_cos_dmlp_xmean=min_cos_mlp_x,
                )
            )

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "schema": "ablagent-residual-contract/1.0",
        "generated_at": utc_now(),
        "architecture": arch_info,
        "source_scan": src_info,
        "sink_scales": sink_scales,
        "hc_head_audit": hc_audit,
        "combine_parity_audit": parity_audit,
        "findings": findings,
        "disposition": "block" if blocked else "pass",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 1: Architecture residual contract verifier.")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model-py", type=Path, default=None)
    ap.add_argument("--diag-stats-json", type=Path, default=None)
    ap.add_argument("--hc-head-json", type=Path, default=None)
    ap.add_argument("--combine-parity-json", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not args.config.exists():
        print(f"ERROR: config not found: {args.config}", file=sys.stderr)
        return EXIT_ERROR

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    diag_stats = (
        json.loads(args.diag_stats_json.read_text(encoding="utf-8"))
        if args.diag_stats_json
        else None
    )
    hc_head = (
        json.loads(args.hc_head_json.read_text(encoding="utf-8")) if args.hc_head_json else None
    )
    combine_parity = (
        json.loads(args.combine_parity_json.read_text(encoding="utf-8"))
        if args.combine_parity_json
        else None
    )

    result = evaluate_contract(
        cfg,
        model_py=args.model_py,
        diag_stats=diag_stats,
        hc_head=hc_head,
        combine_parity=combine_parity,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    disp = result["disposition"].upper()
    print(
        f"RESIDUAL_CONTRACT: {disp} ({result['architecture']['architecture']}, "
        f"{result['architecture']['num_layers']}L, H={result['architecture']['hidden_size']})"
    )
    for f in result["findings"]:
        print(f"  {f['severity'].upper():6} {f['rule']}: {f['message']}")
    return EXIT_BLOCK if result["disposition"] == "block" else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
