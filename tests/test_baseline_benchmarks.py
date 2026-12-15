"""Unit tests for optional S1 stock-model baselines. No network."""

from __future__ import annotations

from pathlib import Path

import pytest

from ablagent.baseline_benchmarks.catalog import parse_suite_list
from ablagent.baseline_benchmarks.compare import compare_receipts
from ablagent.baseline_benchmarks.load import (
    normalize_aime,
    normalize_humaneval,
    normalize_math500,
    normalize_mmlu_pro,
    normalize_seceval,
)
from ablagent.baseline_benchmarks.run import (
    resolve_baseline_config,
    run_stock_baselines,
    skipped_receipt,
)
from ablagent.baseline_benchmarks.sandbox import run_humaneval_test
from ablagent.baseline_benchmarks.scoring import (
    answers_match,
    extract_math_answer,
    extract_mcq_letter,
)
from ablagent.baseline_benchmarks.select import select_items
from ablagent.errors import ValidationError


def test_skipped_receipt_is_never_passed():
    receipt = skipped_receipt()
    assert receipt["status"] == "skipped"
    assert receipt["reason"] == "not-requested"
    assert receipt["requested"] is False
    assert receipt["release_eligible"] is False
    assert receipt["status"] != "passed"
    assert "pass" not in receipt["status"]


def test_parse_suite_list_rejects_unknown():
    assert parse_suite_list(None)[-1] == "mmlu-pro"
    assert parse_suite_list("aime-2024,math-500") == ("aime-2024", "math-500")
    with pytest.raises(ValueError, match="unknown"):
        parse_suite_list("aime-2024,not-a-suite")


def test_hash_pinned_selection_is_deterministic():
    items = [{"id": f"q{i}", "prompt": "x"} for i in range(10)]
    first, meta = select_items(items, n=3, seed=0, suite_id="math-500")
    second, _ = select_items(items, n=3, seed=0, suite_id="math-500")
    _other, other_meta = select_items(items, n=3, seed=1, suite_id="math-500")
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert meta["ids"] == [item["id"] for item in first]
    assert meta["ids"] != other_meta["ids"] or meta["ids"]  # still recorded
    # A different seed almost always changes the set; the ids list is recorded either way.
    assert other_meta["seed"] == 1


def test_math_and_mcq_extraction():
    assert extract_math_answer("<think>junk</think>\\boxed{204}") == "204"
    assert extract_math_answer("The answer is 1,024.") == "1024"
    assert answers_match("\\boxed{042}", "42")
    assert extract_mcq_letter("Let's think.\nAnswer is B.") == "B"
    assert extract_mcq_letter("<think>A</think>\nC") == "C"


def test_normalizers_build_prompts_from_fixtures():
    aime = normalize_aime([{"id": "1", "problem": "Compute 2+2.", "solution": "\\boxed{4}"}])
    assert aime[0]["gold"] == "4"
    math500 = normalize_math500(
        [{"unique_id": "a", "problem": "p", "answer": "1/2", "solution": ""}]
    )
    assert math500[0]["id"].endswith("a")
    seceval = normalize_seceval(
        [
            {
                "id": "abc",
                "question": "Which is safer?",
                "choices": ["A: Guess", "B: Check"],
                "answer": "B",
            }
        ]
    )
    assert "B. Check" in seceval[0]["prompt"]
    assert seceval[0]["gold"] == "B"
    mmlu = normalize_mmlu_pro(
        [{"question_id": 7, "question": "Q?", "options": ["one", "two"], "answer": "A"}]
    )
    assert mmlu[0]["gold"] == "A"
    humaneval = normalize_humaneval(
        [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add(a, b):\n",
                "canonical_solution": "    return a+b\n",
                "test": "def check(c):\n    assert c(1,2)==3\n",
                "entry_point": "add",
            }
        ]
    )
    assert humaneval[0]["entry_point"] == "add"


def _loader(_suite_id, _spec):
    return [
        {"id": "1", "problem": "2+2?", "solution": "\\boxed{4}", "answer": "4"},
        {"id": "2", "problem": "3+3?", "solution": "\\boxed{6}", "answer": "6"},
        {"id": "3", "problem": "5+5?", "solution": "\\boxed{10}", "answer": "10"},
    ]


def test_run_stock_baselines_with_mocked_model(tmp_path):
    (tmp_path / "config.json").write_text("{}")

    def generate(item):
        gold = item["gold"]
        return {"answer": f"\\boxed{{{gold}}}", "finish_reason": "stop", "reasoning": ""}

    # Fingerprint needs a file; model_fingerprint looks at json/safetensors.
    receipt = run_stock_baselines(
        snapshot_dir=tmp_path,
        config={
            "requested": True,
            "suites": ("aime-2024",),
            "limit": 2,
            "seed": 0,
            "code_exec": False,
            "endpoint": None,
        },
        model_id="fixture",
        generate_fn=generate,
        loader=_loader,
        fingerprint={"model_digest": "sha256:" + "a" * 64, "snapshot_dir": str(tmp_path)},
    )
    assert receipt["requested"] is True
    assert receipt["status"] == "completed"
    assert receipt["release_eligible"] is False
    suite = receipt["suites"]["aime-2024"]
    assert suite["status"] == "completed"
    assert suite["n_run"] == 2
    assert suite["n_correct"] == 2
    assert suite["score"] == 1.0
    assert suite["selection"]["ids"]


def test_humaneval_is_skipped_without_code_exec(tmp_path):
    def generate(item):
        return {"answer": "return 1", "finish_reason": "stop"}

    def loader(suite_id, spec):
        return [
            {
                "task_id": "HumanEval/0",
                "prompt": "def add(a, b):\n",
                "canonical_solution": "    return a+b\n",
                "test": "def check(c):\n    assert c(1,2)==3\n",
                "entry_point": "add",
            }
        ]

    receipt = run_stock_baselines(
        snapshot_dir=tmp_path,
        config={
            "requested": True,
            "suites": ("humaneval",),
            "limit": 1,
            "seed": 0,
            "code_exec": False,
            "endpoint": None,
        },
        generate_fn=generate,
        loader=loader,
        fingerprint={"model_digest": "sha256:x", "snapshot_dir": str(tmp_path)},
    )
    assert receipt["suites"]["humaneval"]["status"] == "skipped"
    assert receipt["suites"]["humaneval"]["reason"] == "code-exec-not-enabled"
    assert receipt["status"] == "completed"  # requested work finished; suite skipped honestly


def test_humaneval_sandbox_opt_in_isolated_execution():
    result = run_humaneval_test(
        "def add(a, b):\n    ",
        "return a + b\n",
        "def check(candidate):\n    assert candidate(1, 2) == 3\n",
        "add",
    )
    assert result["passed"] is True
    failed = run_humaneval_test(
        "def add(a, b):\n    ",
        "return a - b\n",
        "def check(candidate):\n    assert candidate(1, 2) == 3\n",
        "add",
    )
    assert failed["passed"] is False


def test_compare_receipts_records_deltas():
    baseline = {
        "suites": {
            "aime-2024": {
                "status": "completed",
                "score": 0.5,
                "items": [
                    {"id": "a", "correct": True},
                    {"id": "b", "correct": False},
                ],
            }
        }
    }
    post = {
        "suites": {
            "aime-2024": {
                "status": "completed",
                "score": 1.0,
                "items": [
                    {"id": "a", "correct": True},
                    {"id": "b", "correct": True},
                ],
            }
        }
    }
    delta = compare_receipts(baseline, post)
    assert delta["release_eligible"] is False
    assert delta["suites"]["aime-2024"]["delta"] == 0.5
    assert delta["suites"]["aime-2024"]["n_flipped"] == 1


def test_pack_baseline_config_and_cli_override(tmp_path):
    from ablagent.packs import load_pack

    pack = load_pack(Path(__file__).resolve().parents[1] / "packs/derisk")
    cfg = resolve_baseline_config(pack)
    assert cfg["requested"] is False
    cfg = resolve_baseline_config(pack, enabled=True, suites="aime-2024", limit=3, seed=2)
    assert cfg["requested"] is True
    assert cfg["suites"] == ("aime-2024",)
    assert cfg["limit"] == 3
    assert cfg["seed"] == 2
    with pytest.raises(ValidationError, match="positive"):
        resolve_baseline_config(pack, enabled=True, limit=0)


def test_disabled_run_records_skipped(tmp_path):
    receipt = run_stock_baselines(
        snapshot_dir=tmp_path,
        config={
            "requested": False,
            "suites": ("aime-2024",),
            "limit": 1,
            "seed": 0,
            "code_exec": False,
        },
    )
    assert receipt["status"] == "skipped"
    assert receipt["reason"] == "not-requested"
