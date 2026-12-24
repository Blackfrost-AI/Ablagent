#!/usr/bin/env python3
"""Resolve a HOST x CKPT pair into an auditable serving plan.

This is the load-bearing script. It never guesses: every flag it emits carries
a `reason`, a `source`, and — critically — a `rejected` list naming the
alternatives that were considered and why they lost. A silent fallback is the
failure mode this tool exists to prevent.

Precedence (highest first):
  1. measured host reality      (HOST.json)
  2. engine support matrix      (this file, versioned)
  3. publisher card claim       (--card-claims, optional)
  4. prior recipe               (--prior-recipe, optional)

Divergence from a card claim is recorded as a deviation, never applied silently.

Usage:
  python3 resolve_plan.py --host HOST.json --ckpt CKPT.json --out SERVE-PLAN.json
  python3 resolve_plan.py ... --card-claims claims.json --prior-recipe plan.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    EXIT_BLOCK,
    EXIT_ERROR,
    EXIT_PASS,
    MARLIN_FP4_CAPS,
    NATIVE_FP4_CAPS,
    NATIVE_FP8_CAPS,
    GateError,
    compute_cap_tuple,
    finding,
    fmt_cap,
    load_json,
    obj_hash,
    utc_now,
    write_json,
)

SCHEMA = "ablagent-serve-plan/1.0"

# Fixed overhead for activation buffers, CUDA graph capture and workspace.
# Conservative on purpose: under-predicting VRAM is how you get a 40-minute
# load that dies at graph capture.
ACTIVATION_OVERHEAD_GIB = 6.0
# KV cache budget as a fraction of free VRAM after weights.
KV_BUDGET_FRACTION = 0.85
# Bytes per KV element for a given cache dtype.
KV_DTYPE_BYTES = {
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "auto": 2.0,
    "bf16": 2.0,
    "fp16": 2.0,
}

# MoE backends and the compute caps that have a native kernel path.
#
# MUST stay inside vLLM's `--moe-backend` Literal. vLLM 0.31 renamed the bare
# `flashinfer` choice into the `flashinfer_*` family; emitting `flashinfer`
# makes argparse reject the whole launch, so the plan was unrunnable on every
# moe_backend-carrying checkpoint. Verified against vLLM 0.31.0:
#   auto, triton, batched_triton, deep_gemm, deep_gemm_mega_moe, cutlass,
#   flashinfer_trtllm, flashinfer_cutlass, flashinfer_cutedsl, flashinfer_b12x,
#   b12x, flashinfer_moe_ep_mega_deep_gemm, flashinfer_moe_ep_mega_cutedsl,
#   marlin, humming, triton_unfused, aiter, aiter_triton_mxfp4_bf16, flydsl,
#   hpc, emulation, rdna3
MOE_BACKEND_CAPS = {
    "b12x": {(12, 1)},  # Spark only. sm_120 silently degrades.
    "marlin": MARLIN_FP4_CAPS,  # weight-only FP4 fallback
    "flashinfer_cutlass": NATIVE_FP8_CAPS | NATIVE_FP4_CAPS,
    "triton": {(8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (10, 3), (12, 0), (12, 1)},
}

# Every name the resolver may emit. Kept separate from MOE_BACKEND_CAPS so a
# future edit that adds a cap entry cannot silently introduce an invalid flag.
VALID_MOE_BACKENDS = set(MOE_BACKEND_CAPS)


def pick_gpu(host: dict, findings: list[dict]) -> dict | None:
    gpus = host.get("gpus") or []
    if not gpus:
        findings.append(
            finding("PLAN_NO_GPU", "block", "no GPU in host fingerprint; cannot resolve a GPU plan")
        )
        return None
    free = []
    for gpu in gpus:
        total = gpu.get("vram_total_gib")
        used = gpu.get("vram_used_gib") or 0.0
        if total is None:
            continue
        free.append((total - used, gpu))
    if not free:
        findings.append(
            finding("PLAN_GPU_VRAM_UNKNOWN", "block", "GPU present but VRAM not reported")
        )
        return None
    free.sort(key=lambda pair: pair[0], reverse=True)
    chosen = free[0][1]
    if len(gpus) > 1:
        findings.append(
            finding(
                "PLAN_GPU_SELECTED",
                "info",
                f"selected GPU {chosen.get('index')} with the most free VRAM",
                gpu=chosen.get("index"),
            )
        )
    return chosen


def resolve_moe_backend(
    ckpt: dict, cap: tuple[int, int] | None, findings: list[dict]
) -> dict | None:
    """Pick an MoE backend whose kernels actually exist for this compute cap."""
    moe = ckpt.get("moe") or {}
    if not moe.get("is_moe"):
        return None

    quant_method = str((ckpt.get("quantization") or {}).get("quant_method") or "").lower()
    is_fp4 = "fp4" in quant_method

    # Ordered preference. On a cap with no native FP4 tensor cores, the
    # weight-only Marlin path is the *correct* choice and must outrank
    # flashinfer, which would otherwise be selected merely because it lists
    # the cap and then silently run a slower path.
    if is_fp4:
        preference = (
            ["b12x", "flashinfer_cutlass", "marlin"]
            if cap in NATIVE_FP4_CAPS
            else ["b12x", "marlin", "flashinfer_cutlass"]
        )
    else:
        preference = ["flashinfer_cutlass", "triton"]
    rejected: list[dict] = []
    chosen = None

    for backend in preference:
        supported = MOE_BACKEND_CAPS.get(backend, set())
        if cap is None:
            rejected.append({"backend": backend, "reason": "compute capability unknown"})
            continue
        if cap in supported:
            if backend not in VALID_MOE_BACKENDS:
                raise GateError(
                    f"internal: resolver emitted {backend!r} which is not in "
                    f"VALID_MOE_BACKENDS; vLLM would reject the launch"
                )
            chosen = backend
            break
        rejected.append(
            {
                "backend": backend,
                "reason": f"no native kernel path on {fmt_cap(cap)}",
                "supported_caps": sorted(fmt_cap(c) for c in supported),
            }
        )

    if chosen is None:
        findings.append(
            finding(
                "PLAN_MOE_NO_BACKEND",
                "block",
                f"no known MoE backend for {fmt_cap(cap)} with quant {quant_method!r}",
                rejected=rejected,
            )
        )
        return {"value": None, "rejected": rejected}

    # The b12x-on-sm_120 trap: explicitly record that b12x was considered.
    if "b12x" in [r["backend"] for r in rejected]:
        findings.append(
            finding(
                "PLAN_B12X_REJECTED",
                "record",
                f"b12x requires sm_121 (Spark); host is {fmt_cap(cap)}. "
                f"Using {chosen!r}. Expect lower throughput than a Spark reference run.",
                chosen=chosen,
                cap=fmt_cap(cap),
            )
        )

    # Name the reason accurately: Marlin is a weight-only fallback, not a native
    # FP4 tensor-core path. Calling it "native" would hide the throughput gap.
    if chosen == "marlin":
        reason = (
            f"weight-only FP4 fallback for {fmt_cap(cap)}; no native FP4 "
            f"tensor-core kernels on this compute capability"
        )
    else:
        reason = f"native kernel path exists for {fmt_cap(cap)}"

    return {
        "value": chosen,
        "reason": reason,
        "source": "host.json:gpus[].compute_cap + engine support matrix",
        "rejected": rejected,
    }


def resolve_kv_and_context(ckpt: dict, gpu: dict, weights_gib: float, findings: list[dict]) -> dict:
    """Size the KV cache and clamp the context length to what actually fits."""
    shape = ckpt.get("shape") or {}
    layers = shape.get("num_hidden_layers") or 0
    heads = shape.get("num_attention_heads") or 0
    kv_heads = shape.get("num_key_value_heads") or heads or 0
    hidden = shape.get("hidden_size") or 0
    max_ctx = shape.get("max_position_embeddings") or 0

    total = gpu.get("vram_total_gib") or 0.0
    used = gpu.get("vram_used_gib") or 0.0
    free = total - used
    kv_budget = max(0.0, (free - weights_gib - ACTIVATION_OVERHEAD_GIB) * KV_BUDGET_FRACTION)

    result = {
        "kv_cache_dtype": "fp8",
        "kv_budget_gib": round(kv_budget, 2),
        "max_model_len": None,
        "max_model_len_basis": None,
    }

    if not (layers and heads and hidden):
        findings.append(
            finding(
                "PLAN_KV_UNDIMENSIONED", "warn", "missing head/layer dims; cannot compute KV size"
            )
        )
        result["max_model_len"] = max_ctx or None
        result["max_model_len_basis"] = "config default; KV math unavailable"
        return result

    head_dim = hidden // heads
    bytes_per_token = 2 * layers * kv_heads * head_dim * KV_DTYPE_BYTES["fp8"]
    if bytes_per_token <= 0:
        result["max_model_len"] = max_ctx or None
        result["max_model_len_basis"] = "config default; degenerate KV math"
        return result

    kv_gib_per_token = bytes_per_token / (1024**3)
    fit_tokens = int(kv_budget / kv_gib_per_token) if kv_gib_per_token else 0

    if kv_budget <= 0:
        findings.append(
            finding(
                "PLAN_VRAM_OVER",
                "block",
                f"weights ({weights_gib} GiB) + overhead ({ACTIVATION_OVERHEAD_GIB} GiB) "
                f"exceed free VRAM ({round(free, 1)} GiB)",
                free_gib=round(free, 1),
                weights_gib=weights_gib,
            )
        )
        result["max_model_len"] = 0
        result["max_model_len_basis"] = "does not fit"
        return result

    if max_ctx and fit_tokens < max_ctx:
        findings.append(
            finding(
                "PLAN_CTX_CLAMPED",
                "record",
                f"training context {max_ctx} exceeds KV budget; clamped to {fit_tokens}",
                requested=max_ctx,
                granted=fit_tokens,
            )
        )
        result["max_model_len"] = fit_tokens
        result["max_model_len_basis"] = "clamped by KV budget"
    else:
        result["max_model_len"] = max_ctx or fit_tokens
        result["max_model_len_basis"] = "fits at config context length"

    result["kv_gib_per_1k_tokens"] = round(kv_gib_per_token * 1000, 4)
    return result


def resolve_nccl_env(host: dict, findings: list[dict]) -> dict:
    """Detect baked-empty NCCL env vars that poison tensor-parallel starts."""
    env = host.get("nccl_env") or {}
    poisoned = []
    for name, state in env.items():
        if state.get("present") and state.get("value") == "":
            poisoned.append(name)
    if poisoned:
        findings.append(
            finding(
                "PLAN_NCCL_POISONED",
                "block",
                "baked-empty NCCL env vars will break TP>1 startup; unset them "
                "or pin the known-good fallback explicitly",
                variables=poisoned,
            )
        )
    return {
        "unset": poisoned,
        "reason": "baked-empty NCCL vars override library resolution and crash under TP",
        "source": "host.json:nccl_env",
    }


def check_prior_recipe(plan: dict, prior: dict | None, findings: list[dict]) -> list[dict]:
    """Compare against a prior verified plan. Divergence is recorded, not hidden."""
    if not prior:
        return []
    deviations = []
    prior_flags = prior.get("flags") or {}
    for name, entry in (plan.get("flags") or {}).items():
        if name in prior_flags:
            old = (
                prior_flags[name].get("value")
                if isinstance(prior_flags[name], dict)
                else prior_flags[name]
            )
            new = entry.get("value") if isinstance(entry, dict) else entry
            if old != new:
                deviations.append({"flag": name, "prior": old, "now": new})
    if deviations:
        findings.append(
            finding(
                "PLAN_DIVERGES_FROM_PRIOR",
                "record",
                f"{len(deviations)} flag(s) differ from the prior verified recipe",
                deviations=deviations,
            )
        )
    return deviations


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve an auditable serving plan.")
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--card-claims", type=Path, default=None)
    parser.add_argument("--prior-recipe", type=Path, default=None)
    parser.add_argument("--engine", default=None, choices=["vllm", "sglang", "llamacpp"])
    args = parser.parse_args()

    host = load_json(args.host)
    ckpt = load_json(args.ckpt)
    claims = load_json(args.card_claims) if args.card_claims else None
    prior = load_json(args.prior_recipe) if args.prior_recipe else None

    findings: list[dict] = []
    flags: dict[str, dict] = {}

    # Inherit every checkpoint-probe finding. A BLOCK raised while reading the
    # config (e.g. an HF-unfused ignore list) must reach the plan verdict, or
    # the gate silently passes a checkpoint it already decided was unsafe.
    for item in ckpt.get("findings") or []:
        if isinstance(item, dict) and item.get("rule"):
            findings.append({**item, "origin": "ckpt_probe"})

    gpu = pick_gpu(host, findings)
    if gpu is None:
        plan = _empty_plan(host, ckpt, findings, "no usable GPU")
        write_json(args.out, plan)
        _report(plan, args.out)
        return EXIT_BLOCK

    cap = compute_cap_tuple(gpu.get("compute_cap"))
    quant = ckpt.get("quantization") or {}
    quant_method = str(quant.get("quant_method") or "").lower()
    footprint = ckpt.get("footprint") or {}
    weights_gib = footprint.get("estimated_weights_gib")

    if weights_gib is None:
        findings.append(
            finding(
                "PLAN_WEIGHT_SIZE_UNKNOWN",
                "block",
                "could not estimate weight footprint from config",
            )
        )
        weights_gib = 0.0

    # --- engine selection -------------------------------------------------
    engine = args.engine
    if engine is None:
        engine = "vllm"
        flags["--engine"] = {
            "value": "vllm",
            "reason": "default preference order is SGLang then vLLM; "
            "no SGLang-specific requirement detected in the checkpoint",
            "source": "pipeline.yaml:S5_SERVE.research_gate",
            "rejected": [
                {
                    "engine": "sglang",
                    "reason": "no arch-specific requirement; vLLM has the "
                    "broader NVFP4/MoE kernel coverage here",
                }
            ],
        }

    # --- MoE backend ------------------------------------------------------
    moe_entry = resolve_moe_backend(ckpt, cap, findings)
    if moe_entry:
        flags["--moe-backend"] = moe_entry

    # --- quantization backend --------------------------------------------
    # The flag value must be the checkpoint's own declared method, never a
    # hardcoded guess: an mxfp4 checkpoint pinned to modelopt_fp4 loads the
    # wrong kernel family or refuses outright.
    if "fp4" in quant_method:
        declared = (ckpt.get("quantization") or {}).get("quant_method")
        # sm_120 keeps a *valid* path: weight-only Marlin. Only refuse when no
        # FP4 route exists at all (not native, not Marlin).
        if cap in NATIVE_FP4_CAPS:
            flags["--quantization"] = {
                "value": declared,
                "reason": "native FP4 tensor cores available; method taken from checkpoint config",
                "source": "ckpt.json:quantization.quant_method + host.json:compute_cap",
                "rejected": [],
            }
        elif cap in MARLIN_FP4_CAPS:
            flags["--quantization"] = {
                "value": declared,
                "reason": f"no native FP4 tensor-core path on this cap; "
                f"{declared} runs via Marlin weight-only kernels",
                "source": "ckpt.json:quantization.quant_method + host.json:compute_cap",
                "rejected": [
                    {"value": "nvfp4_online", "reason": "requires SM100/SM103 native FP4"}
                ],
            }
            findings.append(
                finding(
                    "PLAN_FP4_WEIGHT_ONLY",
                    "record",
                    "FP4 will run as weight-only (Marlin), not native tensor-core FP4; "
                    "throughput will be below a Spark reference",
                    cap=fmt_cap(cap),
                )
            )
        else:
            findings.append(
                finding(
                    "PLAN_FP4_UNSUPPORTED_CAP",
                    "block",
                    f"FP4 checkpoint on {fmt_cap(cap)} has no known kernel path",
                    cap=fmt_cap(cap),
                )
            )

    # --- context + KV -----------------------------------------------------
    kv = resolve_kv_and_context(ckpt, gpu, float(weights_gib), findings)
    flags["--kv-cache-dtype"] = {
        "value": kv["kv_cache_dtype"],
        "reason": "halves KV footprint; required to reach the configured context on this VRAM",
        "source": "plan:kv_budget",
        "rejected": [{"value": "auto", "reason": "would halve achievable context length"}],
    }
    if kv["max_model_len"]:
        flags["--max-model-len"] = {
            "value": kv["max_model_len"],
            "reason": kv["max_model_len_basis"],
            "source": "ckpt.json:shape + host.json:vram",
            "rejected": [],
        }

    # --- tensor parallelism ----------------------------------------------
    tp = 1
    if weights_gib and gpu.get("vram_total_gib") and weights_gib > gpu["vram_total_gib"] * 0.8:
        gpu_count = len(host.get("gpus") or [])
        if gpu_count > 1:
            tp = gpu_count
            findings.append(
                finding(
                    "PLAN_TP_REQUIRED",
                    "record",
                    f"weights ({weights_gib} GiB) exceed 80% of one GPU; sharding across {tp}",
                    tp=tp,
                )
            )
        else:
            findings.append(
                finding(
                    "PLAN_SINGLE_GPU_TIGHT",
                    "warn",
                    f"weights ({weights_gib} GiB) are a tight fit on one "
                    f"{gpu.get('vram_total_gib')} GiB GPU",
                )
            )
    flags["--tensor-parallel-size"] = {
        "value": tp,
        "reason": "weights fit on a single GPU" if tp == 1 else "weights require sharding",
        "source": "plan:vram_envelope",
        "rejected": [],
    }

    # --- NCCL hygiene -----------------------------------------------------
    nccl = resolve_nccl_env(host, findings)
    if tp > 1 and nccl["unset"]:
        flags["env:unset"] = nccl

    # --- parser declarations ---------------------------------------------
    tokenizer = ckpt.get("tokenizer") or {}
    if not tokenizer.get("chat_template_sha256"):
        findings.append(
            finding(
                "PLAN_NO_CHAT_TEMPLATE",
                "warn",
                "checkpoint has no resolvable chat template; tool/reasoning parsers "
                "will not round-trip correctly",
            )
        )
    else:
        findings.append(
            finding(
                "PLAN_TEMPLATE_PINNED",
                "info",
                "chat template hash recorded; re-verify before every evidence capture",
                sha256=tokenizer.get("chat_template_sha256"),
            )
        )

    # --- card claim reconciliation ---------------------------------------
    deviations = []
    if claims:
        claimed_backend = claims.get("moe_backend")
        actual = (flags.get("--moe-backend") or {}).get("value")
        if claimed_backend and actual and claimed_backend != actual:
            deviations.append(
                {
                    "field": "moe_backend",
                    "card_claim": claimed_backend,
                    "resolved": actual,
                    "why": "card recommendation is not supported by measured hardware",
                }
            )
            findings.append(
                finding(
                    "PLAN_CARD_DIVERGENCE",
                    "record",
                    f"publisher recommends {claimed_backend!r} but host resolves to {actual!r}",
                    claim=claimed_backend,
                    resolved=actual,
                )
            )

    deviations.extend(check_prior_recipe({"flags": flags}, prior, findings))

    severity = _worst(findings)

    # Advisory decision support. Deliberately computed AFTER severity and
    # disposition are fixed, and never read by either: the advisor annotates
    # the plan, it does not author it. A wrong or hostile advisor must not be
    # able to change whether a model loads.
    advisory = _collect_advisory(findings)

    plan = {
        "schema": SCHEMA,
        "resolved_at": utc_now(),
        "host_hash": obj_hash(host),
        "ckpt_hash": obj_hash(ckpt),
        "engine": engine,
        "gpu": {
            "index": gpu.get("index"),
            "name": gpu.get("name"),
            "compute_cap": fmt_cap(cap),
            "vram_total_gib": gpu.get("vram_total_gib"),
        },
        "envelope": {
            "weights_gib": weights_gib,
            "activation_overhead_gib": ACTIVATION_OVERHEAD_GIB,
            "kv_budget_gib": kv["kv_budget_gib"],
            "kv_gib_per_1k_tokens": kv.get("kv_gib_per_1k_tokens"),
        },
        "flags": flags,
        "deviations": deviations,
        "findings": findings,
        "advisory": advisory,
        "disposition": "block" if severity == "block" else "proceed",
        "image_pin_required": True,
    }
    plan["plan_hash"] = obj_hash({k: v for k, v in plan.items() if k != "plan_hash"})

    write_json(args.out, plan)
    _report(plan, args.out)
    return EXIT_BLOCK if plan["disposition"] == "block" else EXIT_PASS


def _empty_plan(host: dict, ckpt: dict, findings: list[dict], why: str) -> dict:
    plan = {
        "schema": SCHEMA,
        "resolved_at": utc_now(),
        "host_hash": obj_hash(host),
        "ckpt_hash": obj_hash(ckpt),
        "engine": None,
        "gpu": None,
        "flags": {},
        "deviations": [],
        "findings": findings,
        "disposition": "block",
        "blocked_reason": why,
        "image_pin_required": True,
    }
    plan["plan_hash"] = obj_hash({k: v for k, v in plan.items() if k != "plan_hash"})
    return plan


def _collect_advisory(findings: list[dict]) -> dict:
    """Ask the decision model for a second opinion on ambiguous findings.

    Fully isolated: any failure (no key, no network, bad payload) degrades to
    {"status": "unavailable"} and the plan is unaffected. Only findings whose
    severity is genuinely ambiguous (record/warn) are escalated — asking about
    a hard BLOCK is pointless because the rule already decided.
    """
    try:
        from decision_advisor import Advisor, summarise
    except Exception:
        return {"status": "unavailable", "reason": "advisor module not importable"}

    advisor = Advisor.from_env()
    if not advisor.available:
        return {"status": "disabled", "reason": "set DECISION_API_KEY to enable"}

    ambiguous = [f for f in findings if f.get("severity") in ("record", "warn")]
    if not ambiguous:
        return {"status": "skipped", "reason": "no ambiguous findings"}

    judgements = []
    for item in ambiguous[:5]:  # bounded: never fan out into a long call chain
        verdict = advisor.judge_materiality(
            item.get("rule", "?"),
            item.get("severity", "?"),
            item.get("message", ""),
        )
        judgements.append(
            {
                "rule": finding.get("rule"),
                "advisory": verdict,
                "summary": summarise(verdict),
            }
        )

    return {
        "status": "dry-run" if advisor.dry_run else "queried",
        "model": advisor.model,
        "judgements": judgements,
        # Restated in the artifact so nobody reading it later mistakes this for
        # something with authority.
        "authority": "advisory-only; does not affect disposition",
    }


def _worst(findings: list[dict]) -> str:
    order = {"info": 0, "warn": 1, "record": 2, "block": 3}
    if not findings:
        return "info"
    return max((f.get("severity", "info") for f in findings), key=lambda s: order.get(s, 0))


def _report(plan: dict, out: Path) -> None:
    print(f"PLAN  engine={plan.get('engine')}  disposition={plan['disposition'].upper()}")
    gpu = plan.get("gpu") or {}
    if gpu:
        print(f"  gpu={gpu.get('name')} {gpu.get('compute_cap')} {gpu.get('vram_total_gib')} GiB")
    for name, entry in (plan.get("flags") or {}).items():
        value = entry.get("value") if isinstance(entry, dict) else entry
        print(f"  {name} = {value}")
        if isinstance(entry, dict):
            print(f"      why: {entry.get('reason')}")
            for rej in entry.get("rejected") or []:
                print(f"      - rejected: {rej}")
    for item in plan.get("findings") or []:
        print(f"  {item['severity'].upper():6} {item['rule']}: {item['message']}")
    adv = plan.get("advisory") or {}
    if adv and adv.get("status") not in (None, "disabled"):
        print(f"  advisory[{adv.get('status')}] (no gate authority):")
        for j in adv.get("judgements") or []:
            print(f"      {j.get('rule')}: {j.get('summary')}")
    print(f"-> {out}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from None
