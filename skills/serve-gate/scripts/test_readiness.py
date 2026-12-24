#!/usr/bin/env python3
"""Exercise the readiness ladder and receipt validator against a local mock.

This is the test that proves the *semantics* are right, not just the plumbing:

  mock_ready      /health 200, real completion, correct arithmetic
                  -> ladder must PASS all seven rungs
  mock_healthonly /health 200 but /v1/models 404 (the vLLM #6073 trap)
                  -> ladder must FAIL at models_listed
  mock_wrongmath  /health 200, fluent answer, wrong arithmetic
                  -> ladder must FAIL at semantic_correct
  mock_nothink    thinking requested, reasoning_content empty
                  -> ladder must FAIL at parser_contract

Plus receipt-validator negatives: tampered hash, missing rung, block finding.

Usage: python3 test_readiness.py
"""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LADDER = SCRIPTS / "readiness_ladder.py"
VALIDATOR = SCRIPTS / "validate_serve_receipt.py"

MODE = {"value": "ready"}


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            if MODE["value"] == "healthonly":
                self._send(404, {"error": "not found"})
            else:
                self._send(200, {"data": [{"id": "test-model", "max_model_len": 32768}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        prompt = ""
        messages = request.get("messages") or []
        if messages:
            prompt = messages[-1].get("content", "")

        # Decision-model probe: return a coherent probability vector.
        if "escalated to a human analyst" in prompt:
            answer = "escalate 1.7 0.9" if MODE["value"] == "badprob" else "no-escalate 0.82"
            self._send(
                200,
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": answer},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"completion_tokens": 6},
                },
            )
            return

        if MODE["value"] == "deepthink" and int(request.get("max_tokens") or 0) < 128:
            self._send(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "thinking...",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"completion_tokens": int(request.get("max_tokens") or 32)},
                },
            )
            return

        if "17 * 23" in prompt:
            answer = "trescientos noventa y uno" if MODE["value"] == "wrongmath" else "391"
        else:
            answer = "pong"

        message = {"role": "assistant", "content": answer}
        if MODE["value"] != "nothink":
            message["reasoning_content"] = "thinking about it"

        self._send(
            200,
            {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 8},
            },
        )


def run_ladder(
    mode: str,
    port: int,
    expect_think: bool | None,
    tmp: Path,
    plan: Path | None = None,
    decision: bool = False,
) -> tuple[int, dict]:
    MODE["value"] = mode
    out = tmp / f"receipt-{mode}.json"
    cmd = [
        sys.executable,
        str(LADDER),
        "--base-url",
        f"http://127.0.0.1:{port}",
        "--model-id",
        "test-model",
        "--out",
        str(out),
    ]
    if decision:
        cmd.append("--decision-model")
    if plan is not None:
        cmd.extend(["--plan", str(plan)])
    if expect_think is True:
        cmd.append("--expect-think")
    elif expect_think is False:
        cmd.append("--no-think")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    receipt = json.loads(out.read_text()) if out.exists() else {}
    return proc.returncode, receipt


def main() -> int:
    server = HTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.2)

    results: list[tuple[str, bool, str]] = []
    tmp = Path(__file__).resolve().parent / ".test-tmp"
    tmp.mkdir(exist_ok=True)

    def check(label: str, condition: bool, detail: str = "") -> None:
        results.append((label, bool(condition), detail))

    try:
        # A receipt is only meaningful when bound to a resolved plan, so the
        # happy path supplies one and the validator is checked against it.
        sys.path.insert(0, str(SCRIPTS))
        from _common import obj_hash

        plan_doc = {"schema": "ablagent-serve-plan/1.0", "engine": "vllm", "flags": {}}
        plan_doc["plan_hash"] = obj_hash(plan_doc)
        plan_path = tmp / "plan.json"
        plan_path.write_text(json.dumps(plan_doc))

        # 1 --- happy path
        code, receipt = run_ladder("ready", port, None, tmp, plan=plan_path)
        check("ready: exit 0", code == 0, f"exit {code}")
        check(
            "ready: verdict ready", receipt.get("verdict") == "ready", str(receipt.get("verdict"))
        )
        check(
            "ready: all seven rungs present",
            len(receipt.get("rungs") or {}) == 7,
            str(list((receipt.get("rungs") or {}).keys())),
        )
        check(
            "ready: no missing rungs",
            receipt.get("rungs_missing") == [],
            str(receipt.get("rungs_missing")),
        )
        ready_receipt = tmp / "receipt-ready.json"

        # 2 --- health-only trap
        code, receipt = run_ladder("healthonly", port, None, tmp)
        check("healthonly: exit 1", code == 1, f"exit {code}")
        check(
            "healthonly: fails at models_listed",
            "models_listed" in (receipt.get("rungs_failed") or []),
            str(receipt.get("rungs_failed")),
        )
        check(
            "healthonly: health rung still passed",
            (receipt.get("rungs") or {}).get("health_200", {}).get("passed") is True,
        )

        # 3 --- wrong arithmetic
        code, receipt = run_ladder("wrongmath", port, None, tmp)
        check("wrongmath: exit 1", code == 1, f"exit {code}")
        check(
            "wrongmath: semantic rung failed",
            "semantic_correct" in (receipt.get("rungs_failed") or []),
            str(receipt.get("rungs_failed")),
        )
        check(
            "wrongmath: block finding raised",
            any(f.get("rule") == "READY_SEMANTIC_WRONG" for f in receipt.get("findings") or []),
        )

        # 4 --- thinking requested but parser is a no-op
        code, receipt = run_ladder("nothink", port, True, tmp)
        check("nothink: exit 1", code == 1, f"exit {code}")
        check(
            "nothink: parser rung failed",
            "parser_contract" in (receipt.get("rungs_failed") or []),
            str(receipt.get("rungs_failed")),
        )
        check(
            "nothink: PARSER_NOOP finding",
            any(f.get("rule") == "READY_PARSER_NOOP" for f in receipt.get("findings") or []),
        )

        # 5 --- validator accepts a genuine receipt
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(ready_receipt), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check("validator: accepts genuine receipt", proc.returncode == 0, proc.stdout.strip()[:200])

        # 6 --- validator rejects a tampered receipt
        tampered = json.loads(ready_receipt.read_text())
        tampered["rungs"]["semantic_correct"]["passed"] = False
        tampered_path = tmp / "receipt-tampered.json"
        tampered_path.write_text(json.dumps(tampered))
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(tampered_path), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            "validator: rejects tampered receipt", proc.returncode == 1, proc.stdout.strip()[:200]
        )
        check(
            "validator: names hash mismatch",
            "receipt_hash mismatch" in proc.stdout,
            proc.stdout[:200],
        )

        # 7 --- validator rejects a receipt with a block finding
        blocked = json.loads(ready_receipt.read_text())
        blocked["findings"] = [{"rule": "X", "severity": "block", "message": "bad"}]
        blocked.pop("receipt_hash")
        blocked["receipt_hash"] = obj_hash(blocked)
        blocked_path = tmp / "receipt-blocked.json"
        blocked_path.write_text(json.dumps(blocked))
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(blocked_path), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check("validator: rejects block finding", proc.returncode == 1, proc.stdout.strip()[:200])

        # 8 --- validator rejects a receipt with no plan binding
        unbound = json.loads(ready_receipt.read_text())
        unbound["plan_hash"] = None
        unbound.pop("receipt_hash")
        unbound["receipt_hash"] = obj_hash(unbound)
        unbound_path = tmp / "receipt-unbound.json"
        unbound_path.write_text(json.dumps(unbound))
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(unbound_path), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check("validator: rejects unbound receipt", proc.returncode == 1, proc.stdout.strip()[:200])

        # 9 --- validator rejects a receipt bound to a different plan
        wrong_plan = dict(plan_doc)
        wrong_plan["engine"] = "sglang"
        wrong_plan["plan_hash"] = obj_hash(
            {k: v for k, v in wrong_plan.items() if k != "plan_hash"}
        )
        wrong_plan_path = tmp / "plan-other.json"
        wrong_plan_path.write_text(json.dumps(wrong_plan))
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(ready_receipt), "--plan", str(wrong_plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            "validator: rejects plan mismatch",
            proc.returncode == 1 and "plan_hash mismatch" in proc.stdout,
            proc.stdout.strip()[:200],
        )

        # 10 --- decision model: coherent probabilities must pass
        code, receipt = run_ladder("ready", port, None, tmp, plan=plan_path, decision=True)
        check("decision: exit 0", code == 0, f"exit {code}")
        check(
            "decision: contract recorded",
            receipt.get("contract") == "decision",
            str(receipt.get("contract")),
        )
        check("decision: uses decision rungs", "decision_contract" in (receipt.get("rungs") or {}))
        check(
            "decision: no generative rungs required",
            "semantic_correct" not in (receipt.get("rungs_required") or []),
            str(receipt.get("rungs_required")),
        )
        decision_receipt = tmp / "receipt-ready.json"
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(decision_receipt), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check("decision: validator accepts it", proc.returncode == 0, proc.stdout.strip()[:200])

        # 11 --- decision model with incoherent probabilities must block
        code, receipt = run_ladder("badprob", port, None, tmp, plan=plan_path, decision=True)
        check("badprob: exit 1", code == 1, f"exit {code}")
        check(
            "badprob: PROB_INCOHERENT raised",
            any(f.get("rule") == "READY_PROB_INCOHERENT" for f in receipt.get("findings") or []),
            str(receipt.get("findings")),
        )

        # 12 --- a decision receipt must not validate against the generative contract
        forged = json.loads(decision_receipt.read_text())
        forged["contract"] = "generative"
        forged.pop("receipt_hash")
        forged["receipt_hash"] = obj_hash(forged)
        forged_path = tmp / "receipt-forged.json"
        forged_path.write_text(json.dumps(forged))
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), str(forged_path), "--plan", str(plan_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        check("forged: contract swap rejected", proc.returncode == 1, proc.stdout.strip()[:200])

        # 13 --- deep-thinking model needing >32 tokens on forward_pass passes with --expect-think
        code, receipt = run_ladder("deepthink", port, True, tmp, plan=plan_path)
        check("deepthink: exit 0 with --expect-think", code == 0, f"exit {code}")
        check(
            "deepthink: verdict ready",
            receipt.get("verdict") == "ready",
            str(receipt.get("verdict")),
        )

    finally:
        server.shutdown()
        for leftover in tmp.glob("*.json"):
            leftover.unlink()
        with contextlib.suppress(OSError):
            tmp.rmdir()

    passed = sum(1 for _, ok, _ in results if ok)
    for label, ok, detail in results:
        mark = "ok  " if ok else "FAIL"
        suffix = f"  ({detail})" if detail and not ok else ""
        print(f"  {mark} {label}{suffix}")
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
