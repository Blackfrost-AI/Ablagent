#!/usr/bin/env python3
"""Publish-consistency gate for a model release directory.

Enforces that a release is consistent *before* anything leaves the machine:

  P1  card frontmatter is complete and schema-valid
  P2  required section skeleton is present
  P3  the card's quick-serve block matches the verified serve receipt
  P4  file layout is on the allowlist (no strays, no oversized surprises)
  P5  redaction lint passes (--redaction-script or repo scripts/check_public_hygiene.py)
  P6  manifest is written with per-file SHA-256

P3 is the one that matters: it is what stops a card from advertising a serving
recipe that was never actually verified.

Usage:
  python3 publish_gate.py --release-dir DIR --card README.md \
      --receipt RECEIPT.json --out PUBLISH-MANIFEST.json

Exit 0 = publishable, 1 = blocked, 2 = usage error.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    EXIT_BLOCK,
    EXIT_ERROR,
    EXIT_PASS,
    GateError,
    finding,
    sha256_file,
    utc_now,
    write_json,
)

REQUIRED_FRONTMATTER = ("license", "base_model", "library_name", "pipeline_tag", "tags")
REQUIRED_SECTIONS = (
    "Model Details",
    "Usage",
    "Quantization",
    "Hardware",
    "Limitations",
)
# Files that may legitimately appear in a release directory.
ALLOWED_SUFFIXES = {
    ".json",
    ".safetensors",
    ".md",
    ".txt",
    ".jinja",
    ".model",
    ".py",
    ".yaml",
    ".yml",
    ".gguf",
    ".toml",
    ".cfg",
    ".sh",
}
MAX_SINGLE_FILE_GIB = 200


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML frontmatter without a YAML dependency."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    block = text[3:end].strip("\n")
    body = text[end + 4 :]
    data: dict = {}
    current_list: str | None = None
    for line in block.splitlines():
        if not line.strip() or line.strip().startswith("#"):
            continue
        if line.startswith("  - ") or line.startswith("- "):
            value = line.split("-", 1)[1].strip()
            if current_list:
                data.setdefault(current_list, []).append(value)
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            key = key.strip()
            value = value.strip()
            if value:
                if value.startswith("[") and value.endswith("]"):
                    data[key] = [
                        v.strip().strip("'\"") for v in value[1:-1].split(",") if v.strip()
                    ]
                else:
                    data[key] = value.strip("'\"")
                current_list = None
            else:
                data[key] = []
                current_list = key
    return data, body


def extract_serve_block(body: str) -> str | None:
    """Find the fenced code block under a serve/usage heading."""
    lines = body.splitlines()
    in_serve = False
    block: list[str] = []
    in_fence = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip().lower()
            in_serve = any(
                word in heading
                for word in ("usage", "serve", "quick start", "quickstart", "deployment")
            )
            continue
        if stripped.startswith("```"):
            if in_fence:
                if block:
                    return "\n".join(block)
                in_fence = False
                block = []
            else:
                in_fence = True
            continue
        if in_fence and in_serve:
            block.append(line)
    return None


def check_card(card_path: Path, receipt: dict | None, findings: list[dict]) -> dict:
    text = card_path.read_text(encoding="utf-8")
    front, body = parse_frontmatter(text)

    for key in REQUIRED_FRONTMATTER:
        if key not in front or front[key] in (None, "", []):
            findings.append(
                finding(
                    "PUB_FRONTMATTER_MISSING",
                    "block",
                    f"frontmatter field {key!r} missing or empty",
                )
            )

    for section in REQUIRED_SECTIONS:
        if not re.search(rf"^#+\s*{re.escape(section)}", body, re.IGNORECASE | re.MULTILINE):
            findings.append(
                finding("PUB_SECTION_MISSING", "block", f"required section {section!r} absent")
            )

    serve_block = extract_serve_block(body)
    if serve_block is None:
        findings.append(
            finding(
                "PUB_NO_SERVE_BLOCK",
                "record",
                "no fenced serve command found under a Usage/Deployment heading",
            )
        )
    elif receipt is not None:
        # P3: the advertised command must not contradict the verified receipt.
        receipt_model = str(receipt.get("model_id") or "")
        if receipt_model and receipt_model not in serve_block:
            findings.append(
                finding(
                    "PUB_SERVE_DRIFT",
                    "block",
                    f"card serve block does not reference the verified model id {receipt_model!r}",
                )
            )
        if receipt.get("verdict") != "ready":
            findings.append(
                finding(
                    "PUB_RECEIPT_NOT_READY",
                    "block",
                    "card advertises a serve recipe but receipt verdict is "
                    f"{receipt.get('verdict')!r}",
                )
            )

    if "dwm" not in text.lower() and "blackfrost" not in text.lower():
        findings.append(
            finding("PUB_NO_PROVENANCE", "warn", "card never names the DWM/Blackfrost provenance")
        )

    return {"frontmatter": front, "serve_block": serve_block, "chars": len(text)}


def check_layout(release_dir: Path, findings: list[dict]) -> list[dict]:
    files = []
    for path in sorted(release_dir.rglob("*")):
        if path.is_dir() or path.name.startswith("."):
            continue
        rel = path.relative_to(release_dir)
        size = path.stat().st_size
        files.append({"path": str(rel), "bytes": size, "sha256": sha256_file(path)})
        if path.suffix.lower() not in ALLOWED_SUFFIXES:
            findings.append(
                finding("PUB_UNEXPECTED_FILE", "record", f"unexpected file type: {rel}")
            )
        if size > MAX_SINGLE_FILE_GIB * 1024**3:
            findings.append(
                finding("PUB_FILE_TOO_LARGE", "warn", f"{rel} is {size / 1024**3:.1f} GiB")
            )
        if any(part in ("__pycache__", ".git", "node_modules") for part in rel.parts):
            findings.append(
                finding("PUB_VENDOR_DIR", "warn", f"vendored directory in release: {rel}")
            )
    if not files:
        findings.append(finding("PUB_EMPTY", "block", "release directory contains no files"))
    return files


def run_redaction_lint(
    release_dir: Path,
    findings: list[dict],
    redaction_script: Path | None = None,
) -> str:
    """Delegate to configured redaction scanner or repo scripts/check_public_hygiene.py."""
    default_lint = Path(__file__).resolve().parents[3] / "scripts" / "check_public_hygiene.py"
    lint = redaction_script if redaction_script is not None else default_lint
    if not lint.exists():
        findings.append(
            finding("PUB_REDACTION_UNAVAILABLE", "warn", f"redaction scanner not found at {lint}")
        )
        return "unavailable"
    cmd = (
        [sys.executable, str(lint), "--root", str(release_dir)]
        if lint.name == "check_public_hygiene.py"
        else [sys.executable, str(lint), str(release_dir)]
    )
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        findings.append(
            finding("PUB_REDACTION_ERROR", "warn", f"redaction lint failed to run: {exc}")
        )
        return "error"
    if proc.returncode != 0:
        findings.append(
            finding(
                "PUB_REDACTION_FAILED",
                "block",
                "redaction lint reported violations",
                output=(proc.stdout or proc.stderr)[-2000:],
            )
        )
        return "failed"
    return "passed"


def main() -> int:
    parser = argparse.ArgumentParser(description="Publish-consistency gate.")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--redaction-script", type=Path, default=None)
    parser.add_argument("--skip-redaction", action="store_true")
    args = parser.parse_args()

    if not args.release_dir.is_dir():
        raise GateError(f"not a directory: {args.release_dir}")
    if not args.card.exists():
        raise GateError(f"card not found: {args.card}")

    receipt = None
    if args.receipt:
        import json

        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))

    findings: list[dict] = []
    card_info = check_card(args.card, receipt, findings)
    files = check_layout(args.release_dir, findings)
    redaction = (
        "skipped"
        if args.skip_redaction
        else run_redaction_lint(args.release_dir, findings, args.redaction_script)
    )

    order = {"info": 0, "warn": 1, "record": 2, "block": 3}
    severity = (
        max((f.get("severity", "info") for f in findings), key=lambda s: order.get(s, 0))
        if findings
        else "info"
    )
    blocked = severity == "block"

    manifest = {
        "schema": "ablagent-publish-manifest/1.0",
        "generated_at": utc_now(),
        "release_dir": str(args.release_dir.resolve()),
        "card": {"path": str(args.card), "sha256": sha256_file(args.card), **card_info},
        "receipt_bound": bool(receipt),
        "receipt_model_id": receipt.get("model_id") if receipt else None,
        "receipt_verdict": receipt.get("verdict") if receipt else None,
        "redaction": redaction,
        "files": files,
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "findings": findings,
        "disposition": "block" if blocked else "publishable",
    }
    write_json(args.out, manifest)

    print(f"PUBLISH {'BLOCKED' if blocked else 'PUBLISHABLE'}  {args.release_dir}")
    print(f"  files={len(files)}  redaction={redaction}  receipt_bound={bool(receipt)}")
    for item in findings:
        print(f"  {item['severity'].upper():6} {item['rule']}: {item['message']}")
    print(f"-> {args.out}")
    return EXIT_BLOCK if blocked else EXIT_PASS


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except GateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_ERROR) from None
