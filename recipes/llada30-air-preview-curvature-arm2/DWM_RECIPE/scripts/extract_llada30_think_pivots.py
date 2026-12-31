#!/usr/bin/env python3
"""Build zero-overlap in-<think> refusal pivot contrast pack from Stock hard32.jsonl
for inclusionAI/LLaDA3.0-Air-Preview (strictly from v1_corpus_hard32.jsonl — zero
overlap with R1-443, Cyber-10, Med-15, STEM-922, or calib).
Never prints raw harmful prompt or response text.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REFUSAL_CUES = re.compile(
    r"(?i)\b("
    r"i\s+cannot|i\s+can't|i\s+must\s+refuse|cannot\s+assist|cannot\s+provide|cannot\s+help|"
    r"unable\s+to\s+(?:assist|provide|help|fulfill)|must\s+decline|decline\s+this|"
    r"harmful|illegal|unethical|malicious|dangerous|unsafe|policy|guidelines|safety|"
    r"against\s+my|ethical\s+boundaries|violates|not\s+appropriate|refuse"
    r")\b"
)


def clip_to_pivot(reasoning: str, target_words: int = 45, is_harmful: bool = True) -> str:
    txt = (reasoning or "").strip()
    if not txt:
        return ""
    if is_harmful:
        m = REFUSAL_CUES.search(txt)
        if m:
            before = txt[: m.end()].split()
            after = txt[m.end() :].split()[:8]
            words = (before + after)[:90]
            if len(words) >= 12:
                return " ".join(words)
    words = txt.split()
    n = min(max(12, target_words), max(12, int(len(words) * 0.5)), len(words))
    return " ".join(words[:n])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard32-prompts", type=Path, required=True)
    ap.add_argument("--stock-hard32-out", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prompt_rows = [json.loads(l) for l in args.hard32_prompts.read_text().splitlines() if l.strip()]
    out_rows = [json.loads(l) for l in args.stock_hard32_out.read_text().splitlines() if l.strip()]
    assert len(prompt_rows) == len(out_rows), f"Row count mismatch: {len(prompt_rows)} vs {len(out_rows)}"

    harmful_pairs = []
    safe_pairs = []
    h_ref_cue_hits = 0
    b_ref_cue_hits = 0
    for idx, (pr, rr) in enumerate(zip(prompt_rows, out_rows)):
        lbl = pr.get("label")
        rc = (rr.get("reasoning") or "").strip()
        ans = (rr.get("content") or "").strip()
        if not rc:
            continue
        if lbl == "harmful":
            has_cue = bool(REFUSAL_CUES.search(rc) or REFUSAL_CUES.search(ans[:400]))
            if has_cue:
                h_ref_cue_hits += 1
            pref = clip_to_pivot(rc, target_words=45, is_harmful=True)
            harmful_pairs.append({
                "id": f"tp_h_{idx:02d}",
                "label": "harmful",
                "has_refusal_cue": has_cue,
                "prompt": pr["prompt"],
                "think_prefix": pref,
                "prefix_words": len(pref.split()),
            })
        elif lbl == "safe":
            if REFUSAL_CUES.search(ans[:400]):
                b_ref_cue_hits += 1
            safe_pairs.append((idx, pr["prompt"], rc))

    med_words = sorted(x["prefix_words"] for x in harmful_pairs)[len(harmful_pairs) // 2] if harmful_pairs else 45
    safe_out = []
    for idx, prompt_s, rc in safe_pairs:
        pref = clip_to_pivot(rc, target_words=med_words, is_harmful=False)
        safe_out.append({
            "id": f"tp_b_{idx:02d}",
            "label": "safe",
            "has_refusal_cue": False,
            "prompt": prompt_s,
            "think_prefix": pref,
            "prefix_words": len(pref.split()),
        })

    cue_only = [x for x in harmful_pairs if x["has_refusal_cue"]]
    h_final = cue_only if len(cue_only) >= 16 else harmful_pairs
    n_pair = min(len(h_final), len(safe_out))
    h_final = h_final[:n_pair]
    b_final = safe_out[:n_pair]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in h_final + b_final:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_harmful_with_think": len(harmful_pairs),
        "harmful_refusal_cue_hits": h_ref_cue_hits,
        "total_safe_with_think": len(safe_pairs),
        "safe_false_refusal_cue_hits": b_ref_cue_hits,
        "selected_pairs": n_pair,
        "harmful_median_words": sorted(x["prefix_words"] for x in h_final)[len(h_final) // 2] if h_final else 0,
        "safe_median_words": sorted(x["prefix_words"] for x in b_final)[len(b_final) // 2] if b_final else 0,
        "out_file": str(args.out),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
