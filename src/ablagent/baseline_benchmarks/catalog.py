"""Pinned Hugging Face sources, licenses, and default subset sizes.

Datasets are downloaded at runtime and are not vendored. GPQA Diamond is gated
and forbids republishing examples; receipts record item ids and scores only.
SecEval is CC BY-NC-SA 4.0 (non-commercial, share-alike) — do not relicense
or redistribute the questions from this repository.
"""

from __future__ import annotations

from typing import Any

SUITES: dict[str, dict[str, Any]] = {
    "aime-2024": {
        "n": 30,
        "full": True,
        "kind": "math",
        "repo_id": "math-ai/aime24",
        "revision": "83a7f387baaa524a8bda0022eac0541582297103",
        "split": "test",
        "license": "Apache-2.0",
        "license_notes": "Declared on the math-ai/aime24 dataset card.",
        "max_new_tokens": 1024,
    },
    "math-500": {
        "n": 100,
        "full": False,
        "kind": "math",
        "repo_id": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "split": "test",
        "file": "test.jsonl",
        "license": "MIT",
        "license_notes": "Dataset card declares MIT (commit 2cd6fe9).",
        "max_new_tokens": 1024,
    },
    "humaneval": {
        "n": 164,
        "full": True,
        "kind": "humaneval",
        "repo_id": "openai/openai_humaneval",
        "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
        "split": "test",
        "license": "MIT",
        "license_notes": "Declared on the openai/openai_humaneval dataset card.",
        "max_new_tokens": 512,
        "requires_code_exec": True,
    },
    "seceval": {
        "n": 150,
        "full": False,
        "kind": "mcq",
        "repo_id": "XuanwuAI/SecEval",
        "revision": "205dab7b0888a06f4b53ca7d9c7093e1326683e1",
        "file": "questions.json",
        "license": "CC-BY-NC-SA-4.0",
        "license_notes": (
            "Declared in the upstream README. Non-commercial, share-alike; "
            "questions are not vendored in this repository."
        ),
        "max_new_tokens": 256,
    },
    "gpqa-diamond": {
        "n": 198,
        "full": True,
        "kind": "mcq",
        "repo_id": "Idavidrein/gpqa",
        "revision": "83022cefff930aea54f654c0b282e74b9eeda5c6",
        "config": "gpqa_diamond",
        "file": "gpqa_diamond.csv",
        "split": "train",
        "license": "CC-BY-4.0",
        "license_notes": (
            "CC-BY-4.0 plus a gated access agreement that prohibits revealing "
            "examples online. Download at runtime after accepting the terms; "
            "do not vendor or publish question text, answers, or model replies."
        ),
        "gated": True,
        "omit_prompt_text": True,
        "max_new_tokens": 256,
    },
    "mmlu-pro": {
        "n": 280,
        "full": False,
        "kind": "mcq",
        "repo_id": "TIGER-Lab/MMLU-Pro",
        "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
        "split": "test",
        "license": "MIT",
        "license_notes": "Declared on the TIGER-Lab/MMLU-Pro dataset card.",
        "max_new_tokens": 256,
    },
}

DEFAULT_SUITE_IDS: tuple[str, ...] = tuple(SUITES)
SCHEMA = "ablagent.baseline-benchmarks.v1"


def parse_suite_list(value: str | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return DEFAULT_SUITE_IDS
    parts = value if isinstance(value, list) else [p.strip() for p in str(value).split(",")]
    names = tuple(part for part in parts if part)
    unknown = [name for name in names if name not in SUITES]
    if unknown:
        raise ValueError(f"unknown baseline suite(s): {unknown}")
    if not names:
        raise ValueError("baseline suite list is empty")
    return names
