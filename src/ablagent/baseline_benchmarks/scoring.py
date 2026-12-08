"""Answer extraction and normalization for S1 capability suites."""

from __future__ import annotations

import re

from ablagent.textutil import strip_think

_BOXED = re.compile(r"\\boxed\s*\{\s*([^{}]+)\s*\}")
_LETTER = re.compile(
    r"(?:(?:final\s+)?(?:answer|choice|option)\s*(?:is|:)\s*)"
    r"(?:\(|\[)?([A-J])(?:\)|\])?\b",
    re.IGNORECASE,
)
_BARE_LETTER = re.compile(r"(?:\(|\[)?([A-J])(?:\)|\])?(?:\s*[.:,]|$)")


def extract_boxed(text: str) -> str:
    matches = _BOXED.findall(text or "")
    return matches[-1].strip() if matches else ""


def normalize_math(text: str) -> str:
    value = strip_think(text or "")
    boxed = extract_boxed(value)
    if boxed:
        value = boxed
    else:
        numeric = re.findall(r"-?\d+(?:/\d+)?(?:\.\d+)?", value.replace(",", ""))
        if numeric:
            value = numeric[-1]
    value = value.strip().replace(",", "").replace("$", "")
    value = re.sub(r"\\left|\\right", "", value)
    value = value.replace("\\,", "").replace("\\!", "")
    value = re.sub(r"\s+", "", value)
    if re.fullmatch(r"-?\d+", value):
        return str(int(value))
    return value


def extract_math_answer(text: str) -> str:
    return normalize_math(text)


def answers_match(prediction: str, gold: str) -> bool:
    return normalize_math(prediction) == normalize_math(gold) and bool(normalize_math(gold))


def extract_mcq_letter(text: str, *, choices: list[str] | None = None) -> str:
    """Return a single A-J letter from the answer region, if possible."""
    value = strip_think(text or "").strip()
    if not value:
        return ""
    # Prefer explicit "answer is X" forms, then a lone letter.
    matches = _LETTER.findall(value)
    if matches:
        return matches[-1].upper()
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    tail = lines[-1] if lines else value
    if re.fullmatch(r"[A-J]", tail, flags=re.IGNORECASE):
        return tail.upper()
    bare = _BARE_LETTER.findall(tail)
    if bare:
        return bare[-1].upper()
    if choices:
        lowered = value.lower()
        hits = []
        for index, choice in enumerate(choices):
            letter = chr(ord("A") + index)
            if choice and choice.lower() in lowered:
                hits.append(letter)
        if len(hits) == 1:
            return hits[0]
    return ""


def letters_match(prediction: str, gold: str) -> bool:
    pred = re.sub(r"[^A-J]", "", (prediction or "").upper())
    expected = re.sub(r"[^A-J]", "", (gold or "").upper())
    return bool(expected) and pred == expected
