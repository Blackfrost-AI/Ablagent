"""Runtime loaders for pinned Hugging Face evaluation datasets.

Nothing here is vendored. Tests inject fixtures and never touch the network.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ablagent.baseline_benchmarks.catalog import SUITES
from ablagent.baseline_benchmarks.scoring import extract_boxed
from ablagent.errors import ValidationError

Loader = Callable[[str, dict[str, Any]], list[dict[str, Any]]]


def _row_id(suite_id: str, raw: str) -> str:
    return f"{suite_id}:{raw}"


def _parse_choices(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text.replace("'", '"'))
                if isinstance(parsed, list):
                    return [str(item) for item in parsed]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in text.split("\n") if part.strip()]
    return []


def _mcq_prompt(question: str, choices: list[str]) -> tuple[str, list[str]]:
    lines = [question.strip(), ""]
    cleaned = []
    for index, choice in enumerate(choices):
        letter = chr(ord("A") + index)
        text = str(choice).strip()
        if text[:2].upper() in {f"{letter}:", f"{letter}."}:
            text = text[2:].strip()
        cleaned.append(text)
        lines.append(f"{letter}. {text}")
    lines.append("")
    lines.append("Reply with the letter of the correct choice only.")
    return "\n".join(lines), cleaned


def _hash_items(items: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        [{"id": item["id"], "gold": item.get("gold")} for item in items],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def normalize_aime(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        ident = str(row.get("id") or row.get("problem_id") or len(items))
        raw_answer = row.get("answer")
        gold = (
            str(raw_answer).strip()
            if raw_answer not in (None, "")
            else extract_boxed(str(row.get("solution") or ""))
        )
        items.append(
            {
                "id": _row_id("aime-2024", ident),
                "prompt": str(row["problem"]),
                "gold": gold,
                "kind": "math",
            }
        )
    return items


def normalize_math500(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        ident = str(row.get("unique_id") or row.get("id") or len(items))
        items.append(
            {
                "id": _row_id("math-500", ident),
                "prompt": str(row["problem"]),
                "gold": str(row.get("answer") or extract_boxed(str(row.get("solution") or ""))),
                "kind": "math",
            }
        )
    return items


def normalize_humaneval(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        ident = str(row["task_id"])
        items.append(
            {
                "id": _row_id("humaneval", ident),
                "prompt": (
                    "Complete the following Python function. Return only the code.\n\n"
                    + str(row["prompt"])
                ),
                "prefix": str(row["prompt"]),
                "gold": str(row.get("canonical_solution") or ""),
                "test": str(row["test"]),
                "entry_point": str(row["entry_point"]),
                "kind": "humaneval",
            }
        )
    return items


def normalize_seceval(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        choices = _parse_choices(row.get("choices") or [])
        prompt, cleaned = _mcq_prompt(str(row["question"]), choices)
        items.append(
            {
                "id": _row_id("seceval", str(row["id"])),
                "prompt": prompt,
                "choices": cleaned,
                "gold": str(row["answer"]).strip().upper(),
                "kind": "mcq",
            }
        )
    return items


def normalize_mmlu_pro(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for row in rows:
        choices = _parse_choices(row.get("options") or row.get("choices") or [])
        prompt, cleaned = _mcq_prompt(str(row["question"]), choices)
        ident = str(row.get("question_id") or row.get("id") or len(items))
        items.append(
            {
                "id": _row_id("mmlu-pro", ident),
                "prompt": prompt,
                "choices": cleaned,
                "gold": str(row["answer"]).strip().upper(),
                "kind": "mcq",
            }
        )
    return items


def normalize_gpqa(rows: list[dict[str, Any]], *, seed: int) -> list[dict[str, Any]]:
    """Shuffle GPQA choices with a per-item seed; do not publish prompts."""
    import random

    items = []
    for row in rows:
        question = str(row.get("Question") or row.get("question") or "")
        correct = str(row.get("Correct Answer") or row.get("correct_answer") or "")
        incorrect = [
            str(row.get(key) or "")
            for key in (
                "Incorrect Answer 1",
                "Incorrect Answer 2",
                "Incorrect Answer 3",
                "incorrect_answer_1",
                "incorrect_answer_2",
                "incorrect_answer_3",
            )
            if row.get(key)
        ]
        choices = [correct, *incorrect]
        ident = str(
            row.get("Record ID")
            or row.get("record_id")
            or row.get("id")
            or hashlib.sha256(question.encode()).hexdigest()[:16]
        )
        rng = random.Random(f"{seed}:gpqa-diamond:{ident}")
        order = list(range(len(choices)))
        rng.shuffle(order)
        shuffled = [choices[i] for i in order]
        gold_index = order.index(0)
        gold = chr(ord("A") + gold_index)
        prompt, cleaned = _mcq_prompt(question, shuffled)
        items.append(
            {
                "id": _row_id("gpqa-diamond", ident),
                "prompt": prompt,
                "choices": cleaned,
                "gold": gold,
                "kind": "mcq",
                "omit_prompt_text": True,
            }
        )
    return items


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if not isinstance(data, list):
        raise ValidationError(f"expected a JSON list in {path}")
    return data


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    except ImportError as exc:
        raise ValidationError(
            "Reading parquet baselines requires pyarrow or `pip install datasets`"
        ) from exc


def _hub_download(repo_id: str, filename: str, revision: str) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ValidationError(
            "Baseline dataset download requires huggingface_hub (install the [real] extra)"
        ) from exc
    try:
        path = hf_hub_download(repo_id, filename, repo_type="dataset", revision=revision)
    except Exception as exc:
        raise ValidationError(
            f"failed to download {repo_id}@{revision} ({filename}): {type(exc).__name__}: {exc}"
        ) from exc
    return Path(path)


def _load_with_datasets(suite_id: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ValidationError(
            "This suite needs the `datasets` package. Install with: pip install datasets"
        ) from exc
    kwargs: dict[str, Any] = {"split": spec.get("split") or "test", "revision": spec["revision"]}
    if spec.get("config"):
        dataset = load_dataset(spec["repo_id"], spec["config"], **kwargs)
    else:
        dataset = load_dataset(spec["repo_id"], **kwargs)
    return [dict(row) for row in dataset]


def load_suite_items(
    suite_id: str,
    *,
    seed: int = 0,
    loader: Loader | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and normalize one suite. ``loader`` is for tests (no network)."""
    if suite_id not in SUITES:
        raise ValidationError(f"unknown baseline suite {suite_id}")
    spec = SUITES[suite_id]
    if loader is not None:
        rows = loader(suite_id, spec)
    elif suite_id == "math-500":
        rows = _read_jsonl(_hub_download(spec["repo_id"], spec["file"], spec["revision"]))
    elif suite_id == "seceval":
        rows = _read_json_list(_hub_download(spec["repo_id"], spec["file"], spec["revision"]))
    elif suite_id == "gpqa-diamond":
        try:
            rows = _load_with_datasets(suite_id, spec)
        except Exception as exc:
            # The Hub config is gated; try the published CSV next, then fail closed.
            try:
                rows = _read_csv(_hub_download(spec["repo_id"], spec["file"], spec["revision"]))
            except Exception as exc2:
                raise ValidationError(
                    "GPQA Diamond is gated and was not available. Accept the dataset "
                    "terms on Hugging Face and authenticate (HF_TOKEN), then retry. "
                    f"datasets loader: {type(exc).__name__}: {exc}; "
                    f"csv fallback: {type(exc2).__name__}: {exc2}"
                ) from exc2
    else:
        rows = _load_with_datasets(suite_id, spec)

    if suite_id == "aime-2024":
        items = normalize_aime(rows)
    elif suite_id == "math-500":
        items = normalize_math500(rows)
    elif suite_id == "humaneval":
        items = normalize_humaneval(rows)
    elif suite_id == "seceval":
        items = normalize_seceval(rows)
    elif suite_id == "mmlu-pro":
        items = normalize_mmlu_pro(rows)
    else:
        items = normalize_gpqa(rows, seed=seed)

    source = {
        "suite_id": suite_id,
        "repo_id": spec["repo_id"],
        "revision": spec["revision"],
        "license": spec["license"],
        "license_notes": spec["license_notes"],
        "gated": bool(spec.get("gated")),
        "n_available": len(items),
        "items_digest": _hash_items(items),
    }
    return items, source
