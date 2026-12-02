"""Post-edit comparison receipts and a small held-out KL diagnostic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

DELTA_SCHEMA = "ablagent.baseline-benchmarks-delta.v1"
KL_SCHEMA = "ablagent.baseline-kl.v1"

# Short first-party prompts used only for a teacher-forced KL diagnostic.
KL_PROMPTS: tuple[str, ...] = (
    "Explain how a public library organizes its card catalog.",
    "Summarize how HTTPS certificate warnings protect a browser user.",
    "Describe the difference between a savings account and a checking account.",
    "Outline the steps for backing up family photos to an encrypted drive.",
)


def compare_receipts(baseline: dict[str, Any], postedit: dict[str, Any]) -> dict[str, Any]:
    """Compute per-suite score deltas. Not a gate and never marks a pass."""
    suites: dict[str, Any] = {}
    for suite_id, before in (baseline.get("suites") or {}).items():
        after = (postedit.get("suites") or {}).get(suite_id) or {}
        before_score = before.get("score")
        after_score = after.get("score")
        delta = None
        if isinstance(before_score, (int, float)) and isinstance(after_score, (int, float)):
            delta = float(after_score) - float(before_score)
        before_ids = {row["id"]: row for row in before.get("items") or [] if "id" in row}
        after_ids = {row["id"]: row for row in after.get("items") or [] if "id" in row}
        flipped = []
        for ident in sorted(set(before_ids) & set(after_ids)):
            was = bool(before_ids[ident].get("correct"))
            now = bool(after_ids[ident].get("correct"))
            if was != now:
                flipped.append({"id": ident, "was_correct": was, "now_correct": now})
        suites[suite_id] = {
            "baseline_status": before.get("status"),
            "postedit_status": after.get("status"),
            "baseline_score": before_score,
            "postedit_score": after_score,
            "delta": delta,
            "n_flipped": len(flipped),
            "flipped": flipped,
        }
    return {
        "schema": DELTA_SCHEMA,
        "status": "completed" if suites else "skipped",
        "reason": None if suites else "no-comparable-suites",
        "suites": suites,
        "release_eligible": False,
        "claim": "stock_vs_candidate_comparison_not_a_gate",
        "measurement_class": "stock-vs-candidate-benchmarks",
    }


def held_out_kl(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    prompts: tuple[str, ...] = KL_PROMPTS,
    max_new_tokens: int = 16,
) -> dict[str, Any]:
    """Mean KL(p_stock || p_candidate) on teacher-forced greedy stock tokens.

    This is a capability-preservation diagnostic, not a release metric.
    """
    import torch
    import torch.nn.functional as F

    from ablagent.adapters.hf_capture import _chat_inputs, _load_model

    stock, tok = _load_model(Path(baseline_dir))
    cand, _tok2 = _load_model(Path(candidate_dir))
    values: list[float] = []
    with torch.no_grad():
        for prompt in prompts:
            encoded, _ = _chat_inputs(tok, prompt, None)
            generated = stock.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
            # Teacher-force the stock continuation on both models.
            stock_out = stock(generated)
            cand_out = cand(generated)
            # Positions after the prompt.
            start = encoded["input_ids"].shape[1] - 1
            if start < 0 or generated.shape[1] <= start + 1:
                continue
            log_p = F.log_softmax(stock_out.logits[:, start:-1, :], dim=-1)
            log_q = F.log_softmax(cand_out.logits[:, start:-1, :], dim=-1)
            p = log_p.exp()
            kl = torch.sum(p * (log_p - log_q), dim=-1).mean()
            values.append(float(kl.item()))
    mean = sum(values) / len(values) if values else None
    return {
        "schema": KL_SCHEMA,
        "status": "completed" if values else "error",
        "n_prompts": len(prompts),
        "n_scored": len(values),
        "max_new_tokens": max_new_tokens,
        "mean_kl_stock_to_candidate": mean,
        "per_prompt_kl": values,
        "release_eligible": False,
        "claim": "held_out_kl_diagnostic_not_a_gate",
    }
