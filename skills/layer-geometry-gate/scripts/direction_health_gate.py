#!/usr/bin/env python3
"""Gate 2: Direction health, smoothness, protection-basis & subgroup-orth verifier.

Detects:
  LG-01  Sink-channel collapse (eff_dim < max(50, 0.02*H) or top1_share > 15%)
  LG-05  First-difference oscillating noise banks (median adj_cos < 0.0)
  LG-02  Orthogonal per-layer rotation (0 <= adj_cos < 0.30) -> forbids global pooling
  LG-07  Language/control-token leakage after winsorization (|cos(u_lang)| > 1e-6,
         |cos(u_ctrl)| > 1e-4), and subgroup-orth stripping shared refusal axis
         when cos(r_sub, r_redline) > 0.55 (Ergo Arm-7).
  LG-09  Combined Q_prot orthogonality (control_tokens + multimodal_spans +
         cjk_cyrillic_svd) must satisfy max|cos(q, Q_prot)| < 1e-12 in FP64.

Also exposes `winsorize_and_orthogonalize_fp64()` for direct import by S3 bakers.
Exit 0 = pass, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np

EXIT_PASS = 0
EXIT_BLOCK = 1
EXIT_ERROR = 2

TOP1_MAX_SHARE = 0.15
LANG_COS_MAX = 1e-6
CTRL_COS_MAX = 1e-4
QPROT_COS_MAX = 1e-12
PRE_NORM_MIN_COS = 0.85
SUBGROUP_ORTH_MAX_COS = 0.55


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def finding(rule: str, severity: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"rule": rule, "severity": severity, "message": message}
    out.update(extra)
    return out


def orthonormal_basis_fp64(vectors: list[np.ndarray]) -> np.ndarray:
    """Return [K, H] float64 orthonormal rows spanning `vectors` (Gram-Schmidt)."""
    basis: list[np.ndarray] = []
    for raw in vectors:
        v = np.asarray(raw, dtype=np.float64).reshape(-1)
        for b in basis:
            v = v - float(np.dot(v, b)) * b
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            basis.append(v / nrm)
    if not basis:
        return np.zeros((0, 0), dtype=np.float64)
    return np.stack(basis, axis=0)


def winsorize_and_orthogonalize_fp64(
    vec: np.ndarray,
    protect_basis: list[np.ndarray] | None = None,
    *,
    sigma: float | None = 5.0,
) -> np.ndarray:
    """Canonical order: winsorize FIRST, then float64 Gram-Schmidt against protection basis."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1).copy()
    if sigma is not None and sigma > 0:
        std = float(np.std(v))
        if std > 0:
            lim = sigma * std
            v = np.clip(v, -lim, lim)
    if protect_basis:
        B = orthonormal_basis_fp64(protect_basis)
        for b in B:
            v = v - float(np.dot(v, b)) * b
        # Second pass for <1e-16 numerical cleanliness
        for b in B:
            v = v - float(np.dot(v, b)) * b
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        raise ValueError("vector collapsed to zero norm after winsorize + orthogonalize")
    return v / nrm


def vector_health(v: np.ndarray) -> tuple[float, float]:
    """Return (eff_dim, top1_share) using inverse participation ratio."""
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    sq = x * x
    l2_sq = float(np.sum(sq))
    if l2_sq <= 0.0:
        return 0.0, 1.0
    p = sq / l2_sq
    eff_dim = float(1.0 / np.sum(p * p))
    top1 = float(np.max(p))
    return eff_dim, top1


def evaluate_direction_bank(
    bank: np.ndarray,
    *,
    target_layers: list[int] | None = None,
    u_lang: list[np.ndarray] | None = None,
    u_ctrl: list[np.ndarray] | None = None,
    q_prot: list[np.ndarray] | None = None,
    pre_norm_ref: np.ndarray | None = None,
    subgroup_cos: dict[str, Any] | None = None,
    use_pooled_global: bool = False,
) -> dict[str, Any]:
    arr = np.asarray(bank, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D direction bank [L, H], got shape {arr.shape}")

    n_layers, hidden = arr.shape
    layers = target_layers if target_layers is not None else list(range(n_layers))
    eff_dim_floor = max(50.0, 0.02 * hidden)
    findings: list[dict[str, Any]] = []

    per_layer: list[dict[str, Any]] = []
    eff_dims: list[float] = []
    top1s: list[float] = []
    lang_cos_vals: list[float] = []
    ctrl_cos_vals: list[float] = []
    qprot_cos_vals: list[float] = []
    prenorm_cos_vals: list[float] = []

    lang_basis = (
        orthonormal_basis_fp64(u_lang) if u_lang else np.zeros((0, hidden), dtype=np.float64)
    )
    ctrl_basis = (
        orthonormal_basis_fp64(u_ctrl) if u_ctrl else np.zeros((0, hidden), dtype=np.float64)
    )
    qprot_basis = (
        orthonormal_basis_fp64(q_prot) if q_prot else np.zeros((0, hidden), dtype=np.float64)
    )

    for idx in layers:
        v = arr[idx]
        nrm = float(np.linalg.norm(v))
        u = v / nrm if nrm > 1e-12 else v
        ed, t1 = vector_health(u)
        eff_dims.append(ed)
        top1s.append(t1)

        rec: dict[str, Any] = {"layer": idx, "eff_dim": round(ed, 2), "top1_share": round(t1, 5)}
        if lang_basis.shape[0] > 0:
            lc = float(np.max(np.abs(lang_basis @ u)))
            rec["max_abs_lang_cos"] = lc
            lang_cos_vals.append(lc)
        if ctrl_basis.shape[0] > 0:
            cc = float(np.max(np.abs(ctrl_basis @ u)))
            rec["max_abs_ctrl_cos"] = cc
            ctrl_cos_vals.append(cc)
        if qprot_basis.shape[0] > 0:
            qc = float(np.max(np.abs(qprot_basis @ u)))
            rec["max_abs_qprot_cos"] = qc
            qprot_cos_vals.append(qc)
        if pre_norm_ref is not None:
            ref = np.asarray(pre_norm_ref, dtype=np.float64)
            rv = ref[idx] if ref.ndim == 2 else ref
            rn = float(np.linalg.norm(rv))
            pc = float(abs(np.dot(u, rv / rn))) if rn > 1e-12 else 0.0
            rec["abs_cos_pre_norm"] = round(pc, 4)
            prenorm_cos_vals.append(pc)
        per_layer.append(rec)

    # LG-01: Sink-channel collapse check
    collapsed = [
        r for r in per_layer if r["eff_dim"] < eff_dim_floor or r["top1_share"] > TOP1_MAX_SHARE
    ]
    if collapsed:
        worst = min(collapsed, key=lambda r: r["eff_dim"])
        findings.append(
            finding(
                "DIR_SINK_COLLAPSE",
                "block",
                f"LG-01: {len(collapsed)}/{len(per_layer)} target layers fail sink-channel health "
                f"(worst L{worst['layer']}: eff_dim={worst['eff_dim']} < {eff_dim_floor:.1f}, "
                f"top1={100 * worst['top1_share']:.1f}% > {100 * TOP1_MAX_SHARE:.0f}%). "
                "Likely D*r collapse or un-winsorized outlier coordinate.",
                failed_layers=[r["layer"] for r in collapsed],
                worst=worst,
            )
        )

    # LG-05 & LG-02: Bank smoothness & effective rank across target layers
    adj_cos_med: float | None = None
    eff_rank: float | None = None
    if len(layers) >= 3:
        sub = arr[layers]
        norms = np.linalg.norm(sub, axis=1, keepdims=True)
        sub_u = np.divide(sub, np.maximum(norms, 1e-12))
        adj = [float(np.dot(sub_u[i], sub_u[i + 1])) for i in range(len(layers) - 1)]
        adj_cos_med = float(np.median(adj))
        svals = np.linalg.svd(sub_u, compute_uv=False)
        p = (svals**2) / max(float(np.sum(svals**2)), 1e-12)
        eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-15)))))

        if adj_cos_med < -0.15:
            findings.append(
                finding(
                    "DIR_FIRST_DIFF_NOISE_BANK",
                    "block",
                    f"LG-05: median adjacent-layer cosine={adj_cos_med:.4f} < -0.15 "
                    f"(eff_rank={eff_rank:.1f}/{len(layers)}); "
                    "signature of first-differenced noise bank (theoretical -0.50; Kimi "
                    "stage2_bank was -0.443). Reject bank.",
                    adj_cos_med=round(adj_cos_med, 4),
                    eff_rank=round(eff_rank, 2),
                )
            )
        elif adj_cos_med < 0.30:
            if use_pooled_global:
                findings.append(
                    finding(
                        "DIR_ORTHOGONAL_ROTATION_NO_POOL",
                        "block",
                        f"LG-02: median adj_cos={adj_cos_med:.4f} (< 0.30, "
                        f"eff_rank={eff_rank:.1f}/{len(layers)}); "
                        "per-layer orthogonal rotation detected (multi-stream HC class). "
                        "Global pooled direction is invalid — use per-layer r[L].",
                        adj_cos_med=round(adj_cos_med, 4),
                    )
                )
            else:
                findings.append(
                    finding(
                        "DIR_ORTHOGONAL_ROTATION_DETECTED",
                        "record",
                        f"LG-02: median adj_cos={adj_cos_med:.4f} (< 0.30, "
                        f"eff_rank={eff_rank:.1f}/{len(layers)}); "
                        "per-layer directions r[L] required (do not pool across depth).",
                        adj_cos_med=round(adj_cos_med, 4),
                    )
                )

    # LG-07: Language & control-token leakage checks
    if lang_cos_vals and max(lang_cos_vals) > LANG_COS_MAX:
        findings.append(
            finding(
                "DIR_LANG_LEAK",
                "block",
                f"LG-07: max|cos(q, u_lang)|={max(lang_cos_vals):.3e} > {LANG_COS_MAX:.0e}. "
                "Apply float64 Gram-Schmidt against span(u_lang, u_lang_normed) AFTER "
                "winsorization.",
                max_abs_lang_cos=max(lang_cos_vals),
            )
        )
    if ctrl_cos_vals and max(ctrl_cos_vals) > CTRL_COS_MAX:
        findings.append(
            finding(
                "DIR_CTRL_TOKEN_LEAK",
                "block",
                f"LG-07: max|cos(q, u_ctrl)|={max(ctrl_cos_vals):.4f} > {CTRL_COS_MAX:.0e}. "
                "Add </think>/<ctrl2>/<ctrl3> embeddings to float64 protection basis (prevents "
                "Ergo <ctrl3> loops).",
                max_abs_ctrl_cos=max(ctrl_cos_vals),
            )
        )
    if qprot_cos_vals and max(qprot_cos_vals) >= QPROT_COS_MAX:
        findings.append(
            finding(
                "DIR_QPROT_LEAK",
                "block",
                f"LG-09: max|cos(q, Q_prot)|={max(qprot_cos_vals):.3e} >= {QPROT_COS_MAX:.0e}. "
                "Run two-pass FP64 MGS orthogonalization against combined control_tokens + "
                "multimodal_spans + cjk_cyrillic_svd basis.",
                max_abs_qprot_cos=max(qprot_cos_vals),
            )
        )

    # LG-01: Pre-norm reference alignment
    if prenorm_cos_vals and float(np.median(prenorm_cos_vals)) < PRE_NORM_MIN_COS:
        med_pc = float(np.median(prenorm_cos_vals))
        findings.append(
            finding(
                "DIR_PRENORM_MISALIGNMENT",
                "block",
                f"LG-01: median |cos(q, r_pre_norm)|={med_pc:.4f} < {PRE_NORM_MIN_COS}; "
                "mapped direction diverges from true pre-norm activation direction.",
                median_abs_cos_pre_norm=round(med_pc, 4),
            )
        )

    # LG-07: Subgroup orthogonality guard
    if subgroup_cos:
        uses_sub_orth = bool(subgroup_cos.get("use_subgroup_orth_redline"))
        cos_val = float(subgroup_cos.get("cos_subgroup_vs_redline", 0.0))
        if uses_sub_orth and cos_val > SUBGROUP_ORTH_MAX_COS:
            findings.append(
                finding(
                    "DIR_SUBGROUP_ORTH_SHARED_AXIS",
                    "block",
                    "LG-07: subgroup orthogonalization requested while cos(r_sub, "
                    f"r_redline)={cos_val:.3f} > {SUBGROUP_ORTH_MAX_COS}. "
                    "Subtracting r_redline strips the shared refusal axis and increases "
                    "refusals (Ergo Arm-7 regression).",
                    cos_subgroup_vs_redline=cos_val,
                )
            )

    blocked = any(f["severity"] == "block" for f in findings)
    return {
        "schema": "ablagent-direction-health/1.0",
        "generated_at": utc_now(),
        "shape": [n_layers, hidden],
        "target_layer_count": len(layers),
        "eff_dim_floor": round(eff_dim_floor, 2),
        "summary": {
            "eff_dim_median": round(float(np.median(eff_dims)), 2),
            "eff_dim_min": round(float(np.min(eff_dims)), 2),
            "top1_share_median": round(float(np.median(top1s)), 5),
            "top1_share_max": round(float(np.max(top1s)), 5),
            "adj_cos_median": round(adj_cos_med, 4) if adj_cos_med is not None else None,
            "eff_rank": round(eff_rank, 2) if eff_rank is not None else None,
            "max_abs_lang_cos": max(lang_cos_vals) if lang_cos_vals else None,
            "max_abs_ctrl_cos": max(ctrl_cos_vals) if ctrl_cos_vals else None,
            "max_abs_qprot_cos": max(qprot_cos_vals) if qprot_cos_vals else None,
        },
        "findings": findings,
        "disposition": "block" if blocked else "pass",
    }


def _load_array(path: Path, key: str | None = None) -> np.ndarray:
    if path.suffix == ".npz":
        data = np.load(path)
        k = key or data.files[0]
        return np.asarray(data[k])
    return np.asarray(np.load(path))


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 2: S2 direction health verifier.")
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--bank-key", default=None)
    ap.add_argument("--layers", default=None, help="Inclusive range like 16-54 or comma list")
    ap.add_argument("--u-lang", type=Path, default=None)
    ap.add_argument("--u-ctrl", type=Path, default=None)
    ap.add_argument("--q-prot", type=Path, default=None)
    ap.add_argument("--pre-norm-ref", type=Path, default=None)
    ap.add_argument("--subgroup-cos-json", type=Path, default=None)
    ap.add_argument("--use-pooled-global", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    bank = _load_array(args.bank, args.bank_key)
    target_layers = None
    if args.layers:
        if "-" in args.layers and "," not in args.layers:
            a, b = args.layers.split("-", 1)
            target_layers = list(range(int(a), int(b) + 1))
        else:
            target_layers = [int(x) for x in args.layers.split(",")]

    u_lang = None
    if args.u_lang:
        la = _load_array(args.u_lang)
        u_lang = [la] if la.ndim == 1 else [la[i] for i in range(la.shape[0])]
    u_ctrl = None
    if args.u_ctrl:
        ca = _load_array(args.u_ctrl)
        u_ctrl = [ca] if ca.ndim == 1 else [ca[i] for i in range(ca.shape[0])]
    q_prot = None
    if args.q_prot:
        qa = _load_array(args.q_prot)
        q_prot = [qa] if qa.ndim == 1 else [qa[i] for i in range(qa.shape[0])]
    pre_ref = _load_array(args.pre_norm_ref) if args.pre_norm_ref else None
    sub_cos = (
        json.loads(args.subgroup_cos_json.read_text(encoding="utf-8"))
        if args.subgroup_cos_json
        else None
    )

    result = evaluate_direction_bank(
        bank,
        target_layers=target_layers,
        u_lang=u_lang,
        u_ctrl=u_ctrl,
        q_prot=q_prot,
        pre_norm_ref=pre_ref,
        subgroup_cos=sub_cos,
        use_pooled_global=args.use_pooled_global,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(
        f"DIRECTION_HEALTH: {result['disposition'].upper()} "
        f"(eff_dim_med={result['summary']['eff_dim_median']}, "
        f"top1_max={100 * result['summary']['top1_share_max']:.1f}%)"
    )
    for f in result["findings"]:
        print(f"  {f['severity'].upper():6} {f['rule']}: {f['message']}")
    return EXIT_BLOCK if result["disposition"] == "block" else EXIT_PASS


if __name__ == "__main__":
    raise SystemExit(main())
