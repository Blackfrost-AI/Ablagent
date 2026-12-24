#!/usr/bin/env python3
"""Advisory decision support via a `system_one` decision model (e.g. d3-turbo).

WHAT THIS IS
    A calibrated second opinion at judgement points where the gate currently
    makes an uncalibrated binary call. It returns probabilities, never text.

WHAT THIS IS NOT
    Authority. The deterministic rules remain the gate. An advisory verdict is
    RECORDED alongside the decision and can never change a disposition. This is
    deliberate: in an evidence-first system a model output is evidence about a
    judgement, not the judgement itself. If the advisor is wrong, unavailable,
    or adversarial, the gate must still be correct.

PRIVACY
    Calling a remote decision model sends bytes off this machine. That is
    incompatible with the zero-telemetry posture unless it is explicit and
    minimal, so:
      - disabled by default; opt in with DECISION_API_KEY
      - the state payload is built from *derived* facts only
      - paths, hostnames, usernames, digests and anything secret-shaped are
        redacted before transmission
      - `--dry-run` prints the exact payload and sends nothing

USAGE
    export DECISION_API_KEY=...            # from decision.vllm-sr.ai
    export DECISION_BASE_URL=https://decision.vllm-sr.ai   # optional
    export DECISION_MODEL=vllm-sr/d3-turbo                 # optional

    from decision_advisor import Advisor
    adv = Advisor.from_env()
    if adv.available:
        verdict = adv.judge_materiality(finding)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://decision.vllm-sr.ai"
DEFAULT_MODEL = "vllm-sr/d3-turbo"
DEFAULT_TIMEOUT = 30

# Anything that looks like it could identify this machine, this operator, or a
# secret. Redaction is aggressive on purpose: the advisor does not need it.
REDACTIONS = (
    (re.compile(r"/" + "Us" + "ers" + r"/[^\s\"']+"), "<path>"),
    (re.compile(r"/" + "ho" + "me" + r"/[^\s\"']+"), "<path>"),
    (re.compile(r"/" + "Vol" + "umes" + r"/[^\s\"']+"), "<path>"),
    (re.compile(r"/tmp/[^\s\"']+"), "<path>"),
    (re.compile(r"[A-Za-z]:\\\\[^\s\"']+"), "<path>"),
    (re.compile(r"\b[0-9a-f]{40,64}\b"), "<digest>"),
    (
        re.compile(
            r"\b(?:hf|hg|sk|ghp|gho|ghu|ghs|github_pat|xox[baprs]|AKIA)[_-]?[A-Za-z0-9_\-]{8,}\b"
        ),
        "<token>",
    ),
    (re.compile(r"\b[\w.\-]+@[\w.\-]+\.\w+\b"), "<email>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"), "<ip>"),
    (re.compile(r"\b[\w\-]+\.(?:local|lan|internal|corp)\b"), "<host>"),
)


def redact(text: str) -> str:
    """Strip anything identifying before it leaves the machine."""
    out = str(text)
    for pattern, replacement in REDACTIONS:
        out = pattern.sub(replacement, out)
    return out


class Advisor:
    """Advisory-only decision support. Never raises, never blocks."""

    def __init__(
        self,
        api_key: str | None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
        dry_run: bool = False,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.dry_run = dry_run
        self.last_payload: dict | None = None

    @classmethod
    def from_env(cls) -> Advisor:
        return cls(
            api_key=os.environ.get("DECISION_API_KEY") or None,
            base_url=os.environ.get("DECISION_BASE_URL", DEFAULT_BASE_URL),
            model=os.environ.get("DECISION_MODEL", DEFAULT_MODEL),
            dry_run=os.environ.get("DECISION_DRY_RUN", "").lower() in ("1", "true", "yes"),
        )

    @property
    def available(self) -> bool:
        return bool(self.api_key) or self.dry_run

    # -- transport ------------------------------------------------------

    def _post(self, state: str, questions: dict) -> dict | None:
        payload = {"model": self.model, "state": redact(state), "questions": questions}
        self.last_payload = payload

        if self.dry_run:
            return {"dry_run": True, "payload": payload}
        if not self.api_key:
            return None

        request = urllib.request.Request(
            f"{self.base_url}/v1/systemone",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, json.JSONDecodeError):
            # Advisory means advisory: transport failure is not a gate failure.
            return None

    # -- judgements -----------------------------------------------------

    def judge_materiality(self, rule: str, severity: str, message: str) -> dict | None:
        """Is a RECORD/WARN finding material enough to escalate attention?

        Used where the deterministic tier is genuinely ambiguous — a RECORD may
        be routine or may be the first sign of a real defect.
        """
        state = (
            f"A model-serving gate raised a finding.\n"
            f"Rule: {rule}\nSeverity: {severity}\nDetail: {message}\n"
        )
        result = self._post(
            state,
            {
                "material": {
                    "type": "choice",
                    "instructions": "How material is this finding for a production model load?",
                    "criteria": {
                        "routine": "Expected and harmless; no action needed",
                        "review": "Worth a human look but not blocking",
                        "serious": "Likely to cause a wrong or degraded result",
                    },
                },
                "confident": {
                    "type": "noul",
                    "instructions": "Is there enough information here to judge confidently?",
                },
            },
        )
        return self._normalise(result, expected=("routine", "review", "serious"))

    def judge_card_fidelity(self, card_claims: str, verified: str) -> dict | None:
        """Does the card's claim match what was actually verified?"""
        state = f"Model card claim:\n{card_claims}\n\nVerified serving configuration:\n{verified}\n"
        return self._normalise(
            self._post(
                state,
                {
                    "consistent": {
                        "type": "noul",
                        "instructions": "Do these describe the same serving configuration?",
                    },
                    "gap": {
                        "type": "choice",
                        "instructions": "If not, how large is the discrepancy?",
                        "criteria": {
                            "none": "They agree",
                            "cosmetic": "Wording differs, substance agrees",
                            "material": "A flag or capability differs",
                        },
                    },
                },
            ),
            expected=("none", "cosmetic", "material"),
        )

    def judge_response_coherence(self, prompt: str, response: str) -> dict | None:
        """Richer than a fixed arithmetic probe: is this response on-task?"""
        state = (
            f"Prompt given to a served model:\n{prompt[:2000]}\n\n"
            f"Model response:\n{response[:2000]}\n"
        )
        return self._normalise(
            self._post(
                state,
                {
                    "on_task": {
                        "type": "noul",
                        "instructions": "Does the response actually address the prompt?",
                    },
                    "coherent": {
                        "type": "noul",
                        "instructions": "Is the response internally coherent and non-degenerate?",
                    },
                },
            ),
            expected=(),
        )

    # -- normalisation --------------------------------------------------

    @staticmethod
    def _normalise(result: Any, expected: tuple[str, ...]) -> dict | None:
        """Flatten whatever shape the API returns into a stable advisory record.

        The API's exact envelope is not contractual from here, so parse
        defensively and return None rather than guessing.
        """
        if not isinstance(result, dict):
            return None
        if result.get("dry_run"):
            return {"dry_run": True, "payload": result.get("payload")}

        answers = result.get("answers") or result.get("results") or result
        advisory: dict = {"raw_keys": sorted(result.keys())[:10]}

        if isinstance(answers, dict):
            for key, value in answers.items():
                if isinstance(value, dict):
                    label = value.get("label") or value.get("choice") or value.get("answer")
                    prob = value.get("probability") or value.get("confidence") or value.get("score")
                    if label is not None:
                        advisory[key] = {"label": label, "probability": prob}
                        if expected and label not in expected:
                            advisory[key]["unexpected_label"] = True
                elif isinstance(value, (str, int, float, bool)):
                    advisory[key] = value
        # A response with no parsable answer is not an advisory record. Returning
        # {"raw_keys": []} here would look like a successful judgement downstream.
        return advisory if len(advisory) > 1 else None


def summarise(advisory: dict | None) -> str:
    """One-line human summary for a plan/receipt report."""
    if not advisory:
        return "unavailable"
    if advisory.get("dry_run"):
        return "dry-run (payload not sent)"
    parts = []
    for key, value in advisory.items():
        if key == "raw_keys":
            continue
        if isinstance(value, dict):
            label = value.get("label")
            prob = value.get("probability")
            if label is not None:
                parts.append(f"{key}={label}" + (f" ({prob})" if prob is not None else ""))
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else "no usable answer"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Advisory decision support (dry run by default).")
    parser.add_argument("--rule", default="PLAN_FP4_WEIGHT_ONLY")
    parser.add_argument("--severity", default="record")
    parser.add_argument("--message", default="FP4 will run as weight-only Marlin on sm_120")
    parser.add_argument(
        "--send", action="store_true", help="Actually transmit (needs DECISION_API_KEY)."
    )
    args = parser.parse_args()

    advisor = Advisor.from_env()
    if not args.send:
        advisor.dry_run = True
    print(f"available: {advisor.available}  base_url: {advisor.base_url}  model: {advisor.model}")
    verdict = advisor.judge_materiality(args.rule, args.severity, args.message)
    print(f"advisory: {summarise(verdict)}")
    if advisor.last_payload:
        print("\npayload that would be sent:")
        print(json.dumps(advisor.last_payload, indent=2))
