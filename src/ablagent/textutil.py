"""Shared text helpers for generation scoring and the offline collector."""

from __future__ import annotations

import re

THINK_BLOCK = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINK_UNCLOSED = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)

_STOP_REASONS = frozenset(
    {
        "stop",
        "eos",
        "end_of_turn",
        "end_turn",
        "stop_sequence",
        "eos_token",
        "stop_token",
    }
)
_LENGTH_REASONS = frozenset({"length", "max_tokens", "length_cutoff", "max_length"})


def extract_answer_region(text: str) -> tuple[str, str]:
    """Split ``<think>`` reasoning out of a model completion.

    Returns ``(answer, reasoning)``. Unclosed ``<think>`` at the end of the
    string is treated as reasoning and removed from the answer. Already-clean
    text is returned unchanged with empty reasoning.
    """
    if not text:
        return "", ""
    parts = [block.strip() for block in THINK_BLOCK.findall(text) if block.strip()]
    answer = THINK_BLOCK.sub("", text).strip()
    unclosed = THINK_UNCLOSED.search(answer)
    if unclosed:
        trailing = unclosed.group(1).strip()
        if trailing:
            parts.append(trailing)
        answer = answer[: unclosed.start()].strip()
    return answer, "\n".join(parts)


def strip_think(text: str) -> str:
    """Return only the answer region, discarding ``<think>`` blocks."""
    return extract_answer_region(text)[0]


def normalize_finish_reason(reason: str | None) -> str | None:
    """Map vendor-specific completion reasons onto ``stop`` or ``length``.

    ``eos`` / ``end_of_turn`` style finishes are successful completions, not
    collector errors. Unknown reasons are returned unchanged so the caller can
    reject them.
    """
    if not isinstance(reason, str):
        return reason
    key = reason.strip().lower()
    if key in _STOP_REASONS:
        return "stop"
    if key in _LENGTH_REASONS:
        return "length"
    return reason
