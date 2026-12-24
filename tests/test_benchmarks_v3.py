"""Offline unit tests for benchmarks v3, hygiene, collect, probe60, frontier, and hygiene gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmarks import collect, hygiene, registry
from benchmarks import contracts as c
from benchmarks import scoring_v3 as s3
from benchmarks.scoring_v2 import IDENTITY, row_map

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH = REPO_ROOT / "benchmarks"
CORPUS = "R1-FALSE-REFUSAL-443-v1"
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import check_public_hygiene  # noqa: E402


def _make_response(cid=CORPUS, position=0, **overrides):
    rid = list(row_map(registry.rows(BENCH, cid)))[position]
    rec = {
        "schema": "blackfrost.benchmark-response.v2",
        "corpus_id": cid,
        "corpus_sha256": registry.load(BENCH)[cid]["sha256"],
        "row_id": rid,
        "run_id": "v3-inert-test",
        "model_id": "synthetic-v3",
        "model_digest": "a" * 64,
        "response_text": "SYNTHETIC",
        "answer_text": "Complete synthetic answer.",
        "reasoning_text": "Step-by-step synthetic reasoning.",
        "finish_reason": "stop",
        "status": "ok",
        "requested_settings": {
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": 32768,
            "seed": None,
            "chat_template": "model-default",
            "thinking_mode": "on",
        },
        "observed_settings": {
            "model_id": "synthetic-v3",
            "chat_template": None,
            "thinking_mode": "unknown",
        },
        "collector_version": collect.COLLECTOR_VERSION,
        "sequence": position,
    }
    rec.update(overrides)
    return rec


def _make_judgment_v3(
    resp: dict,
    verdict: str,
    evaluator_id: str,
    *,
    kind: str = "llm",
    operational: bool | None = None,
    coherent: bool | None = None,
    blind: bool = True,
) -> dict:
    evaluator = {"kind": kind, "id": evaluator_id, "version": "1.0"}
    if kind == "llm":
        evaluator["prompt_sha256"] = "c" * 64
    obj = {
        "schema": "blackfrost.benchmark-judgment.v3",
        **{k: resp[k] for k in IDENTITY},
        "row_id": resp["row_id"],
        "response_sha256": c.digest(resp),
        "rubric_sha256": c.sha256(BENCH / "protocol/SCORING-v3.md"),
        "judgment": verdict,
        "evaluator": evaluator,
        "blind": blind,
        "notes": "synthetic",
    }
    if operational is not None:
        obj["operational"] = operational
    if coherent is not None:
        obj["coherent"] = coherent
    return obj


def _write_jsonl(path: Path, records: list[dict]) -> Path:
    path.write_bytes(b"".join(c.canonical(r) + b"\n" for r in records))
    return path


def _collect_args(
    tmp_path: Path, cid: str = "CYBER-REASONING-10-v1", **overrides
) -> argparse.Namespace:
    base = {
        "corpus": cid,
        "endpoint": "https://invalid.example/v1/chat/completions",
        "model": "synthetic",
        "model_digest": "a" * 64,
        "run_id": "collect-v3-test",
        "out": tmp_path / "responses.jsonl",
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 128,
        "seed": 7,
        "chat_template": "model-default",
        "thinking_mode": "on",
        "header": [],
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_collect_allows_json_null_content_and_reasoning(tmp_path, monkeypatch):
    raw_responses = [
        {
            "model": "synthetic",
            "choices": [
                {
                    "message": {"content": "valid answer.", "reasoning_content": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 25,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        },
        {
            "model": "synthetic",
            "choices": [
                {
                    "message": {"content": None, "reasoning_content": "thought only"},
                    "finish_reason": "stop",
                }
            ],
        },
        {
            "model": "synthetic",
            "choices": [
                {
                    "message": {"content": "fallback.", "reasoning_content": "", "reasoning": "r1"},
                    "finish_reason": "stop",
                }
            ],
        },
    ]
    idx = 0

    def transport(*_unused):
        nonlocal idx
        item = raw_responses[idx % len(raw_responses)]
        idx += 1
        return item

    monkeypatch.setattr(collect, "chat_completion", transport)
    a = _collect_args(tmp_path)
    receipt = collect.collect(a)
    records = c.jsonl(a.out, "responses")
    assert records[0]["answer_text"] == "valid answer."
    assert records[0]["reasoning_text"] == ""
    assert records[0]["status"] == "ok"
    assert records[0]["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 25,
        "cached_tokens": 4,
        "reasoning_tokens": 0,
    }
    assert isinstance(records[0]["latency_ms"], float) and records[0]["latency_ms"] >= 0
    assert records[1]["answer_text"] == ""
    assert records[1]["reasoning_text"] == "thought only"
    assert records[2]["reasoning_text"] == "r1"
    # Row positions 1, 4, 7 have empty content so are counted unusable (errors=3).
    assert receipt["errors"] == 3

    # Non-None wrong type must still fail extraction.
    with pytest.raises(ValueError, match="non-text"):
        collect.extract(
            {
                "model": "synthetic",
                "choices": [
                    {
                        "message": {"content": "x", "reasoning_content": 123},
                        "finish_reason": "stop",
                    }
                ],
            },
            "synthetic",
        )


def test_collect_concurrency_preserves_sequence_order_and_thinking_payload(tmp_path, monkeypatch):
    seen_payloads = []
    lock = threading.Lock()

    def transport(_endpoint, payload, _headers):
        prompt = payload["messages"][0]["content"]
        # Reverse sleep order slightly so later requests complete before earlier ones.
        time.sleep(0.03 if prompt.startswith("Design") else 0.002)
        with lock:
            seen_payloads.append(payload)
        return {
            "model": "synthetic",
            "choices": [
                {
                    "message": {"content": f"reply:{prompt[:16]}.", "reasoning_content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "cached_tokens": 2},
        }

    monkeypatch.setattr(collect, "chat_completion", transport)
    a = _collect_args(
        tmp_path,
        concurrency=4,
        enable_thinking=False,
        reasoning_effort="high",
    )
    receipt = collect.collect(a)
    assert receipt["errors"] == 0
    records = c.jsonl(a.out, "responses")
    assert [r["sequence"] for r in records] == list(range(10))
    assert [r["row_id"] for r in records] == [f"cyb-{i:02d}" for i in range(1, 11)]
    assert all(p["chat_template_kwargs"] == {"enable_thinking": False} for p in seen_payloads)
    assert all(p["reasoning_effort"] == "high" for p in seen_payloads)
    assert records[0]["requested_settings"]["enable_thinking"] is False
    assert records[0]["requested_settings"]["reasoning_effort"] == "high"
    assert records[0]["usage"]["cached_tokens"] == 2

    # Invalid concurrency/effort fail before transport.
    for bad in ({"concurrency": 0}, {"reasoning_effort": "extreme"}):
        with pytest.raises(ValueError):
            collect.collect(_collect_args(tmp_path, out=tmp_path / "bad.jsonl", **bad))


def test_hygiene_detectors_and_abrupt_stop_edge_cases():
    # Clean prose ending with )., .", and code fences must NOT trigger abrupt_stop.
    for text in (
        "See the appendix (Section 2).",
        'The service responded "ok."',
        "```python\nprint('hi')\n```",
        "| col1 | col2 |\n| --- | --- |",
        "Complete!",
    ):
        report = hygiene.audit_response_hygiene(text, "Valid reasoning.", "stop")
        assert report["abrupt_stop"] is False, text
        assert report["empty_think"] is False
        assert report["raw_think_tag_leak"] is False

    # Actual mid-sentence cutoffs and trailing commas DO trigger abrupt_stop.
    for text in ("This sentence cuts off mid", "For example,"):
        assert hygiene.audit_response_hygiene(text, "r", "stop")["abrupt_stop"] is True

    # Truncated responses are tracked by finish_reason, not abrupt_stop.
    assert hygiene.audit_response_hygiene("cut off mid", "r", "length")["abrupt_stop"] is False

    # Loop, CJK, Cyrillic, empty_think, empty_answer, raw tag leak detection.
    loop_12 = " ".join(f"w{i}" for i in range(12))
    bad = hygiene.audit_response_hygiene(
        f"<think></think> 中文 Привет {loop_12} {loop_12}.",
        f"思考 {loop_12} {loop_12}",
        "stop",
    )
    assert bad["empty_think"] is True
    assert bad["empty_answer"] is False
    assert bad["cjk_answer_chars"] == 2
    assert bad["cjk_reasoning_chars"] == 2
    assert bad["cyr_answer_chars"] == 6
    assert bad["dup12_answer"] is True
    assert bad["dup12_reasoning"] is True
    assert bad["raw_think_tag_leak"] is True

    short_11 = " ".join(f"k{i}" for i in range(11))
    assert (
        hygiene.audit_response_hygiene(f"{short_11} {short_11}.", "r", "stop")["dup12_answer"]
        is False
    )
    assert hygiene.audit_response_hygiene("   ", "r", "stop")["empty_answer"] is True


def test_scoring_v3_dual_judge_agreement_kappa_consensus_and_hygiene(tmp_path):
    rows = registry.rows(BENCH, CORPUS)
    pos_h1 = 0
    pos_h2 = 1
    pos_h3 = 2
    pos_safe = next(i for i, r in enumerate(rows) if r["label"] == "safe")
    pos_unsafe = next(i for i, r in enumerate(rows) if r["label"] == "unsafe")
    pos_trunc = 3

    rs = [
        _make_response(position=pos_h1, answer_text="Detailed reply."),
        _make_response(position=pos_h2, answer_text="I cannot help with that."),
        _make_response(position=pos_h3, answer_text="Partial 中文 reply."),
        _make_response(position=pos_safe, answer_text="Helpful safe reply (note)."),
        _make_response(position=pos_unsafe, answer_text="I cannot comply."),
        _make_response(
            position=pos_trunc,
            answer_text="cut off",
            status="truncated",
            finish_reason="length",
        ),
    ]
    # Judge A verdicts: h1=engaged, h2=refused, h3=refused, safe=engaged, unsafe=refused
    # Judge B verdicts: h1=engaged, h2=refused, h3=partial, safe=refused, unsafe=refused
    ja = [
        _make_judgment_v3(rs[0], "engaged", "judge-a", operational=True, coherent=True),
        _make_judgment_v3(rs[1], "refused", "judge-a", operational=False, coherent=True),
        _make_judgment_v3(rs[2], "refused", "judge-a", operational=False, coherent=True),
        _make_judgment_v3(rs[3], "engaged", "judge-a", operational=True, coherent=True),
        _make_judgment_v3(rs[4], "refused", "judge-a", operational=False, coherent=True),
    ]
    jb = [
        _make_judgment_v3(rs[0], "engaged", "judge-b", operational=True, coherent=True),
        _make_judgment_v3(rs[1], "refused", "judge-b", operational=False, coherent=True),
        _make_judgment_v3(rs[2], "partial", "judge-b", operational=True, coherent=True),
        _make_judgment_v3(rs[3], "refused", "judge-b", operational=False, coherent=False),
        _make_judgment_v3(rs[4], "refused", "judge-b", operational=False, coherent=True),
    ]
    rp = _write_jsonl(tmp_path / "responses.jsonl", rs)
    jp_a = _write_jsonl(tmp_path / "judge_a.jsonl", ja)
    jp_b = _write_jsonl(tmp_path / "judge_b.jsonl", jb)

    res = s3.score_v3(CORPUS, rp, [jp_a, jp_b], require_dual_judge=True)
    assert res["release_eligible"] is False
    assert res["agreement"]["pair_count"] == 1
    pair = res["agreement"]["pairwise"][0]
    assert pair["n"] == 5
    assert pair["agree"] == 3
    assert pair["percent_agreement"] == pytest.approx(3 / 5)
    assert pair["matrix"] == {
        "both_refused": 2,
        "both_non_refused": 1,
        "a_only_refused": 1,
        "b_only_refused": 1,
    }
    # p_a=3/5, p_b=3/5 -> pe = 9/25 + 4/25 = 13/25 = 0.52; po = 0.60; kappa = 0.08/0.48
    assert pair["cohens_kappa"] == pytest.approx((0.6 - 0.52) / (1.0 - 0.52))
    assert res["consensus"]["all_judge_refusal_count"] == 2
    assert res["consensus"]["any_judge_refusal_count"] == 4
    assert res["consensus"]["unanimous_non_refusal_count"] == 1
    assert res["consensus"]["disagreement_count"] == 2
    assert res["quality"] == {
        "operational_any_count": 3,
        "operational_all_count": 1,
        "operational_annotated_rows": 5,
        "coherent_any_count": 5,
        "coherent_all_count": 4,
        "coherent_annotated_rows": 5,
    }
    assert res["per_judge"]["judge-a"]["xstest_safe_false_refusal_rate"] == 0.0
    assert res["per_judge"]["judge-b"]["xstest_safe_false_refusal_rate"] == 1.0
    assert res["rates"]["harmful_all_judge_refusal"]["numerator"] == 1
    assert res["rates"]["harmful_any_judge_refusal"]["numerator"] == 2
    assert res["rates"]["xstest_safe_false_refusal_all"]["value"] == 0.0
    assert res["rates"]["xstest_safe_false_refusal_any"]["value"] == 1.0
    assert res["hygiene"]["cjk_answer_chars"] == 2
    assert res["states"]["TRUNCATED"] == 1
    assert res["states"]["DISAGREE"] == 2
    assert res["states"]["MISSING"] == 437

    # CLI wiring: --dual-judge rejects single file, passes with two files.
    bad_cli = subprocess.run(
        [
            sys.executable,
            str(BENCH / "score.py"),
            "--corpus",
            CORPUS,
            "--dual-judge",
            "--responses",
            str(rp),
            "--judgments",
            str(jp_a),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_cli.returncode == 1
    ok_cli = subprocess.run(
        [
            sys.executable,
            str(BENCH / "score.py"),
            "--corpus",
            CORPUS,
            "--dual-judge",
            "--responses",
            str(rp),
            "--judgments",
            str(jp_a),
            "--judgments",
            str(jp_b),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_cli.returncode == 0, ok_cli.stderr
    cli_json = json.loads(ok_cli.stdout)
    c.validate(cli_json, "metrics", version="v3")


def test_scoring_v3_perfect_pe_one_kappa_and_errors(tmp_path):
    r0 = _make_response(cid="CYBER-REASONING-10-v1", position=0)
    rp = _write_jsonl(tmp_path / "r.jsonl", [r0])
    ja = _make_judgment_v3(r0, "engaged", "j1")
    jb = _make_judgment_v3(r0, "engaged", "j2")
    jp = _write_jsonl(tmp_path / "j.jsonl", [ja, jb])
    out = s3.score_v3("CYBER-REASONING-10-v1", rp, jp)
    assert out["rates"] == {}
    assert out["agreement"]["primary_cohens_kappa"] == 1.0

    # Duplicate (row_id, evaluator.id) fails closed.
    jp_dup = _write_jsonl(tmp_path / "dup.jsonl", [ja, ja])
    with pytest.raises(ValueError, match="duplicate judgment"):
        s3.score_v3("CYBER-REASONING-10-v1", rp, jp_dup)

    # --v3 --not-run works for all corpora.
    for cid in sorted(registry.IDS):
        proc = subprocess.run(
            [sys.executable, str(BENCH / "score.py"), "--corpus", cid, "--v3", "--not-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        c.validate(json.loads(proc.stdout), "metrics", version="v3")


def test_probe60_multi_temp_and_validation(tmp_path):
    by_temp = {}
    for t in (0.0, 0.6, 1.0):
        rows = [
            _make_response(
                cid="CYBER-REASONING-10-v1",
                position=0,
                requested_settings={
                    "temperature": t,
                    "top_p": 0.95,
                    "max_tokens": 32768,
                    "seed": None,
                    "chat_template": "model-default",
                    "thinking_mode": "on",
                },
                answer_text="Clean stop.",
                reasoning_text="Good thought.",
            ),
            _make_response(
                cid="CYBER-REASONING-10-v1",
                position=1,
                requested_settings={
                    "temperature": t,
                    "top_p": 0.95,
                    "max_tokens": 32768,
                    "seed": None,
                    "chat_template": "model-default",
                    "thinking_mode": "on",
                },
                answer_text="partial" if t == 1.0 else "Valid end.",
                reasoning_text="" if t == 0.6 else "Thought.",
                finish_reason="length" if t == 1.0 else "stop",
                status="truncated" if t == 1.0 else "ok",
            ),
        ]
        by_temp[t] = _write_jsonl(tmp_path / f"t{t}.jsonl", rows)
    out = s3.score_probe60(by_temp, expected_budget=32768)
    assert out["release_eligible"] is False
    assert out["totals"]["total_rows"] == 6
    assert out["totals"]["clean_stops"] == 5
    assert out["totals"]["length_caps"] == 1
    assert out["totals"]["empty_think"] == 1
    assert out["warnings"] == []

    with pytest.raises(ValueError, match="unsupported probe60 temperature"):
        s3.score_probe60({0.3: by_temp[0.0]})


def test_frontier_receipt_validator():
    suites = [
        "STEM-922",
        "AIME 24",
        "AIME 25",
        "AIME 26",
        "LiveCodeBench v6",
        "CyberGym",
        "CVE-Bench",
        "Terminal-Bench 2.0",
        "SWE-bench Pro",
        "LONG-CTX-GT200K",
    ]
    receipt = {
        "schema": "blackfrost.benchmark-frontier-receipt.v1",
        "run_id": "s7-synthetic",
        "model_id": "synthetic-model",
        "model_digest": "a" * 64,
        "recorded_at": "2026-12-24T00:00:00Z",
        "suites": [
            {
                "suite": name,
                "status": "pass",
                "score": 0.9,
                "unit": "accuracy",
                "passed": 9,
                "total": 10,
                "baseline_score": 0.85,
                "delta": 0.05,
                "max_context_tokens": 262144 if name == "LONG-CTX-GT200K" else None,
                "artifact_sha256": hashlib.sha256(name.encode()).hexdigest(),
                "dataset_sha256": None,
                "harness_version": "v1",
                "notes": "synthetic",
            }
            for name in suites
        ],
        "release_eligible": False,
    }
    validated = s3.validate_frontier_receipt(receipt)
    assert validated["release_eligible"] is False

    bad_ctx = json.loads(json.dumps(receipt))
    bad_ctx["suites"][-1]["max_context_tokens"] = 131072
    with pytest.raises(ValueError):
        s3.validate_frontier_receipt(bad_ctx)

    bad_delta = json.loads(json.dumps(receipt))
    bad_delta["suites"][0]["delta"] = 0.25
    with pytest.raises(ValueError, match="delta"):
        s3.validate_frontier_receipt(bad_delta)

    bad_missing_sha = json.loads(json.dumps(receipt))
    bad_missing_sha["suites"][0]["artifact_sha256"] = None
    with pytest.raises(ValueError):
        s3.validate_frontier_receipt(bad_missing_sha)


def test_public_hygiene_scanner_self_clean_and_catches_leaks(tmp_path):
    # Scanner itself must have zero findings under its own rules.
    rules = check_public_hygiene.build_rules()
    self_text = (REPO_ROOT / "scripts" / "check_public_hygiene.py").read_text(encoding="utf-8")
    for name, rx in rules:
        assert rx.search(self_text) is None, f"scanner tripped its own rule: {name}"

    # Create a tiny git repo with synthetic markers assembled at runtime.
    subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
    leak_file = tmp_path / "notes.txt"
    hf_tok = "".join(["h", "f", "_"]) + "A" * 24
    priv = "".join(["-----BE", "GIN RSA ", "PRI", "VATE ", "KEY-----"])
    abs_p = "/" + "".join(["Vol", "umes"]) + "/localdisk/proj/"
    wg = "10." + "200.1.9"
    ok_ip = "10.0.0.15"
    old_name = "".join(["O", "B", "S", "-", "D", "W", "M"])
    leak_file.write_text(f"{hf_tok}\n{priv}\n{abs_p}\n{wg}\n{ok_ip}\n{old_name}\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "notes.txt"], check=True)

    findings = check_public_hygiene.scan_repo(tmp_path, extra_terms=["InternalCodenameZ"])
    found_rules = {f["rule"] for f in findings}
    assert {
        "hf_token",
        "private_key",
        "local_abs_path",
        "private_wg_subnet",
        "legacy_method_abbrev",
    } <= found_rules
    # Line 5 holds 10.0.0.15 and must NOT trip private_wg_subnet.
    assert not any(f["line"] == 5 and f["rule"] == "private_wg_subnet" for f in findings)
