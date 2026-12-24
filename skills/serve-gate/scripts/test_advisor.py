#!/usr/bin/env python3
"""Advisor contract tests: advisory must never acquire gate authority.

The property under test is not "the advisor gives good answers" — it is
"a wrong, hostile, or absent advisor cannot change whether a model loads."
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import decision_advisor as da

PASS = FAIL = 0
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  ok    {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name}: {detail}")
        print(f"  FAIL  {name}  {detail}")


class FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_redaction() -> None:
    print("\n[redaction] identifying data never leaves the machine")
    cases = [
        ("/" + "Us" + "ers/alice/models/qwen", "<path>"),
        ("/" + "Vol" + "umes/data/ckpt", "<path>"),
        ("d41d8cd98f00b204e9800998ecf8427e12345678", "<digest>"),
        ("hg_abcdefghijklmnop", "<token>"),
        ("alice@example.org", "<email>"),
        ("10." + "20.30.40", "<ip>"),
        ("gpu-node.local", "<host>"),
    ]
    for raw, marker in cases:
        out = da.redact(f"loading {raw} now")
        check(f"redacts {raw[:28]}", marker in out and raw not in out, f"got {out!r}")


def test_disabled_by_default() -> None:
    print("\n[default] no key means no network, no failure")
    advisor = da.Advisor(api_key=None)
    check("unavailable without key", not advisor.available)
    check("judge returns None", advisor.judge_materiality("R", "warn", "m") is None)


def test_dry_run_sends_nothing(monkeypatch=None) -> None:
    print("\n[dry-run] payload is inspectable and unsent")
    advisor = da.Advisor(api_key=None, dry_run=True)
    check("available in dry-run", advisor.available)
    sample_path = "/" + "Us" + "ers/alice/secret"
    sample_ip = "192.0." + "2.1"
    verdict = advisor.judge_materiality("R1", "record", f"secret at {sample_path} and {sample_ip}")
    check("returns dry_run record", bool(verdict and verdict.get("dry_run")))
    payload = advisor.last_payload or {}
    body = json.dumps(payload)
    check("payload redacted", sample_path not in body and sample_ip not in body, body[:120])
    check("state carried", "state" in payload and "questions" in payload)


def test_transport_failure_is_not_gate_failure() -> None:
    print("\n[failure] transport errors degrade silently")

    def boom(*a, **k):
        raise OSError("network down")

    original = da.urllib.request.urlopen
    da.urllib.request.urlopen = boom
    try:
        advisor = da.Advisor(api_key="test-key")
        check(
            "returns None on transport error", advisor.judge_materiality("R", "warn", "m") is None
        )
    finally:
        da.urllib.request.urlopen = original


def test_malformed_response_degrades() -> None:
    print("\n[failure] malformed API responses do not raise")
    for body in (b"not json", b"[]", b'{"unexpected": true}', b"null"):
        original = da.urllib.request.urlopen
        da.urllib.request.urlopen = lambda *a, _b=body, **k: FakeResponse(_b)
        try:
            advisor = da.Advisor(api_key="k")
            result = advisor.judge_materiality("R", "warn", "m")
            check(f"handles {body!r}", result is None or isinstance(result, dict), repr(result))
        except Exception as exc:
            check(f"handles {body!r}", False, f"raised {exc!r}")
        finally:
            da.urllib.request.urlopen = original


def test_normalisation() -> None:
    print("\n[normalise] shapes flatten to a stable record")
    n = da.Advisor._normalise

    flat = n(
        {"answers": {"material": {"label": "review", "probability": 0.71}}},
        expected=("routine", "review", "serious"),
    )
    check("extracts label", flat and flat["material"]["label"] == "review")
    check("extracts probability", flat and flat["material"]["probability"] == 0.71)

    odd = n(
        {"answers": {"material": {"label": "catastrophic", "probability": 0.9}}},
        expected=("routine", "review", "serious"),
    )
    check("flags unexpected label", odd and odd["material"].get("unexpected_label") is True)

    binary = n({"answers": {"on_task": {"label": "yes", "probability": 0.82}}}, expected=())
    check("accepts binary head", binary and binary["on_task"]["label"] == "yes")

    check("non-dict is None", n("garbage", expected=()) is None)
    check("empty dict is None", n({}, expected=()) is None)


def test_summary_safe() -> None:
    print("\n[summarise] never raises on odd input")
    for value in (
        None,
        {},
        {"dry_run": True},
        {"material": {"label": "review", "probability": 0.5}},
    ):
        try:
            out = da.summarise(value)
            check(f"summarises {str(value)[:24]}", isinstance(out, str) and out != "")
        except Exception as exc:
            check(f"summarises {str(value)[:24]}", False, repr(exc))


def test_authority_invariant() -> None:
    """The core property: advisory output cannot reach disposition.

    Static check on the gate source — the advisor must be invoked after the
    disposition is computed and its result must not be read back into it.
    """
    print("\n[invariant] advisor cannot influence disposition")
    source = (Path(__file__).resolve().parent / "resolve_plan.py").read_text()

    adv_at = source.find("_collect_advisory(findings)")
    disp_at = source.find('"disposition": "block" if severity')
    check(
        "advisor called after severity is fixed",
        adv_at > 0 and disp_at > adv_at,
        f"advisor@{adv_at} disposition@{disp_at}",
    )

    check(
        "disposition expression is advisor-free",
        '"disposition": "block" if severity == "block" else "proceed"' in source,
    )

    check("advisory recorded in plan", '"advisory": advisory,' in source)
    check("authority restated in artifact", "advisory-only" in source)


def main() -> int:
    print("=" * 68)
    print("DECISION ADVISOR CONTRACT")
    print("=" * 68)
    test_redaction()
    test_disabled_by_default()
    test_dry_run_sends_nothing()
    test_transport_failure_is_not_gate_failure()
    test_malformed_response_degrades()
    test_normalisation()
    test_summary_safe()
    test_authority_invariant()
    print("\n" + "=" * 68)
    print(f"RESULT  {PASS} passed, {FAIL} failed")
    if FAILURES:
        for failure in FAILURES:
            print(f"  - {failure}")
    print("=" * 68)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
