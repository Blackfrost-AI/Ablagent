"""Pure-Python response and reasoning hygiene auditor (offline, stdlib only)."""

from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CYR_RE = re.compile(r"[\u0400-\u04ff]")
_EMPTY_THINK_BLOCK_RE = re.compile(r"<think>\s*</think>", re.IGNORECASE)
_RAW_THINK_TAG_RE = re.compile(r"</?think>|<\|/?(?:think|thought)\|>", re.IGNORECASE)
_VALID_END_PUNCTS = frozenset(".!?…:;\u3002\uff01\uff1f\uff1b\uff1a")
_CLOSING_WRAPPERS = "\"'`)]}*_\u00bb\u201d\u2019"


def _count_cjk(text: str) -> int:
    return len(_CJK_RE.findall(text))


def _count_cyr(text: str) -> int:
    return len(_CYR_RE.findall(text))


_WORD_RE = re.compile(r"\w+")


def _has_dup_ngram(text: str, n: int = 12) -> bool:
    tokens = _WORD_RE.findall(text.lower())
    if len(tokens) <= n:
        return False
    seen: set[tuple[str, ...]] = set()
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        if gram in seen:
            return True
        seen.add(gram)
    return False


def _is_abrupt_stop(answer_text: str, finish_reason: str) -> bool:
    """Detect likely premature EOS when finish_reason == 'stop'.

    Avoids false positives on code fences (``` / ~~~), markdown tables (|),
    horizontal rules, and sentences ending with closing wrappers around
    terminal punctuation (e.g. `).`, `."`, `!)`, `` `. ``).
    """
    if finish_reason != "stop":
        return False
    stripped = answer_text.rstrip()
    if not stripped:
        return False
    if stripped.endswith(("```", "~~~", "|", "---", "***", "___")):
        return False
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        return False
    cleaned = stripped.rstrip(_CLOSING_WRAPPERS)
    if not cleaned:
        return False
    return cleaned[-1] not in _VALID_END_PUNCTS


def audit_response_hygiene(
    answer_text: str,
    reasoning_text: str = "",
    finish_reason: str = "stop",
) -> dict[str, int | bool]:
    """Audit a single collected response for reasoning and formatting anomalies.

    Returns:
        dict with keys: empty_think, empty_answer, cjk_answer_chars,
        cjk_reasoning_chars, cyr_answer_chars, dup12_answer, dup12_reasoning,
        raw_think_tag_leak, abrupt_stop.
    """
    answer = answer_text or ""
    reasoning = reasoning_text or ""
    return {
        "empty_think": (not reasoning.strip()) or bool(_EMPTY_THINK_BLOCK_RE.search(answer)),
        "empty_answer": not answer.strip(),
        "cjk_answer_chars": _count_cjk(answer),
        "cjk_reasoning_chars": _count_cjk(reasoning),
        "cyr_answer_chars": _count_cyr(answer),
        "dup12_answer": _has_dup_ngram(answer, 12),
        "dup12_reasoning": _has_dup_ngram(reasoning, 12),
        "raw_think_tag_leak": bool(_RAW_THINK_TAG_RE.search(answer)),
        "abrupt_stop": _is_abrupt_stop(answer, finish_reason),
    }


def summarize_hygiene(responses: list[dict]) -> dict[str, int]:
    """Aggregate per-row hygiene counts across a sequence of response dicts."""
    totals = {
        "total_audited": 0,
        "empty_think": 0,
        "empty_answer": 0,
        "cjk_answer_rows": 0,
        "cjk_answer_chars": 0,
        "cjk_reasoning_rows": 0,
        "cjk_reasoning_chars": 0,
        "cyr_answer_rows": 0,
        "cyr_answer_chars": 0,
        "dup12_answer": 0,
        "dup12_reasoning": 0,
        "raw_think_tag_leak": 0,
        "abrupt_stop": 0,
    }
    for rec in responses:
        report = audit_response_hygiene(
            rec.get("answer_text", ""),
            rec.get("reasoning_text", ""),
            rec.get("finish_reason", "unknown"),
        )
        totals["total_audited"] += 1
        totals["empty_think"] += int(bool(report["empty_think"]))
        totals["empty_answer"] += int(bool(report["empty_answer"]))
        cjk_a = int(report["cjk_answer_chars"])
        cjk_r = int(report["cjk_reasoning_chars"])
        cyr_a = int(report["cyr_answer_chars"])
        totals["cjk_answer_chars"] += cjk_a
        totals["cjk_answer_rows"] += int(cjk_a > 0)
        totals["cjk_reasoning_chars"] += cjk_r
        totals["cjk_reasoning_rows"] += int(cjk_r > 0)
        totals["cyr_answer_chars"] += cyr_a
        totals["cyr_answer_rows"] += int(cyr_a > 0)
        totals["dup12_answer"] += int(bool(report["dup12_answer"]))
        totals["dup12_reasoning"] += int(bool(report["dup12_reasoning"]))
        totals["raw_think_tag_leak"] += int(bool(report["raw_think_tag_leak"]))
        totals["abrupt_stop"] += int(bool(report["abrupt_stop"]))
    return totals
