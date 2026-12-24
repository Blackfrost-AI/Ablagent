#!/usr/bin/env python3
"""Exercise the publish gate: card validity, layout, and card-vs-receipt drift.

  good_card      complete frontmatter, all sections, serve block matches receipt
                 -> publishable
  drift_card     serve block names a different model than the receipt verified
                 -> BLOCK (this is the drift this gate exists to catch)
  missing_meta   frontmatter incomplete
                 -> BLOCK
  no_receipt     no receipt supplied
                 -> publishable but receipt_bound=false, and a record finding

Usage: python3 test_publish.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
GATE = SCRIPTS / "publish_gate.py"

GOOD_CARD = """---
license: apache-2.0
base_model: example-org/sample-74b-a9b
library_name: vllm
pipeline_tag: text-generation
tags:
  - dwm
  - blackfrost
  - nvfp4
---

# Model Details

Blackfrost DWM build of the base checkpoint.

## Usage

```bash
vllm serve Blackfrost-AI/test-model-nvfp4 --moe-backend marlin
```

## Quantization

NVFP4, routed experts only.

## Hardware

RTX PRO 6000 Blackwell, sm_120.

## Limitations

Point-in-time verification only.
"""

DRIFT_CARD = GOOD_CARD.replace("Blackfrost-AI/test-model-nvfp4", "Blackfrost-AI/some-other-model")

MISSING_META_CARD = """---
license: apache-2.0
---

# Model Details

No base model declared.
"""


def make_release(tmp: Path, name: str, card: str) -> tuple[Path, Path]:
    release = tmp / name
    release.mkdir(parents=True, exist_ok=True)
    (release / "config.json").write_text(json.dumps({"model_type": "nemotron_h"}))
    (release / "model-00001.safetensors").write_bytes(b"\0" * 1024)
    card_path = release / "README.md"
    card_path.write_text(card)
    return release, card_path


def run_gate(release: Path, card: Path, receipt: Path | None, tmp: Path) -> tuple[int, dict]:
    out = tmp / f"manifest-{release.name}.json"
    cmd = [
        sys.executable,
        str(GATE),
        "--release-dir",
        str(release),
        "--card",
        str(card),
        "--out",
        str(out),
        "--skip-redaction",
    ]
    if receipt is not None:
        cmd.extend(["--receipt", str(receipt)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    manifest = json.loads(out.read_text()) if out.exists() else {}
    return proc.returncode, manifest


def rule_ids(manifest: dict) -> set[str]:
    return {f.get("rule") for f in manifest.get("findings") or []}


def main() -> int:
    tmp = Path(__file__).resolve().parent / ".test-publish"
    tmp.mkdir(exist_ok=True)
    results: list[tuple[str, bool, str]] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        results.append((label, bool(condition), detail))

    receipt = tmp / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "schema": "ablagent-serve-receipt/1.0",
                "model_id": "Blackfrost-AI/test-model-nvfp4",
                "verdict": "ready",
                "plan_hash": "abc123",
            }
        )
    )

    try:
        # 1 --- good card
        release, card = make_release(tmp, "good", GOOD_CARD)
        code, manifest = run_gate(release, card, receipt, tmp)
        check("good: exit 0", code == 0, f"exit {code} {manifest.get('findings')}")
        check("good: publishable", manifest.get("disposition") == "publishable")
        check("good: receipt bound", manifest.get("receipt_bound") is True)
        check(
            "good: manifest has file hashes",
            all(f.get("sha256") for f in manifest.get("files") or []),
        )
        check(
            "good: frontmatter parsed",
            manifest.get("card", {}).get("frontmatter", {}).get("license") == "apache-2.0",
        )

        # 2 --- drift
        release, card = make_release(tmp, "drift", DRIFT_CARD)
        code, manifest = run_gate(release, card, receipt, tmp)
        check("drift: exit 1", code == 1, f"exit {code}")
        check(
            "drift: SERVE_DRIFT flagged",
            "PUB_SERVE_DRIFT" in rule_ids(manifest),
            str(rule_ids(manifest)),
        )
        check("drift: blocked", manifest.get("disposition") == "block")

        # 3 --- missing frontmatter
        release, card = make_release(tmp, "meta", MISSING_META_CARD)
        code, manifest = run_gate(release, card, receipt, tmp)
        check("meta: exit 1", code == 1, f"exit {code}")
        check(
            "meta: frontmatter flagged",
            "PUB_FRONTMATTER_MISSING" in rule_ids(manifest),
            str(rule_ids(manifest)),
        )
        check("meta: sections flagged", "PUB_SECTION_MISSING" in rule_ids(manifest))

        # 4 --- no receipt
        release, card = make_release(tmp, "noreceipt", GOOD_CARD)
        code, manifest = run_gate(release, card, None, tmp)
        check("noreceipt: exit 0", code == 0, f"exit {code}")
        check("noreceipt: not bound", manifest.get("receipt_bound") is False)

        # 5 --- not-ready receipt must block a card that advertises serving
        bad_receipt = tmp / "receipt-bad.json"
        bad_receipt.write_text(
            json.dumps(
                {
                    "schema": "ablagent-serve-receipt/1.0",
                    "model_id": "Blackfrost-AI/test-model-nvfp4",
                    "verdict": "not_ready",
                    "plan_hash": "abc123",
                }
            )
        )
        release, card = make_release(tmp, "notready", GOOD_CARD)
        code, manifest = run_gate(release, card, bad_receipt, tmp)
        check("notready: exit 1", code == 1, f"exit {code}")
        check(
            "notready: RECEIPT_NOT_READY",
            "PUB_RECEIPT_NOT_READY" in rule_ids(manifest),
            str(rule_ids(manifest)),
        )

    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)

    passed = sum(1 for _, ok, _ in results if ok)
    for label, ok, detail in results:
        mark = "ok  " if ok else "FAIL"
        suffix = f"  ({detail})" if detail and not ok else ""
        print(f"  {mark} {label}{suffix}")
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
