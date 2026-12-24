#!/usr/bin/env python3
"""Public repository hygiene gate (stdlib only, zero forbidden literals).

Scans tracked files (`git ls-files`) for private keys, common credential token
shapes, absolute local filesystem paths, internal agent-workspace markers,
private overlay subnet patterns, and retired method naming. Detector patterns
are assembled dynamically at runtime so this script cleanly passes its own scan.
Findings report only `<path>:<line>: <rule>` and never echo matched contents.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 2 * 1024 * 1024
SKIP_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".pdf",
        ".npz",
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".pyc",
        ".whl",
        ".so",
        ".dylib",
    }
)

# Strictly limited to intentional synthetic unit-test fixtures (never docs/recipes/plans).
ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("tests/test_real_adapter.py", "openai_token"),
    }
)


def _join(*parts: str) -> str:
    return "".join(parts)


def build_rules(extra_terms: list[str] | None = None) -> list[tuple[str, re.Pattern[str]]]:
    """Assemble detection regexes dynamically with no sensitive literals in source."""
    begin_hdr = _join("BE", "GIN ")
    priv_ftr = _join("PRI", "VATE ", "KEY")
    gh_prefixes = [_join("gh", ch, "_") for ch in ("p", "o", "u", "s", "r")] + [
        _join("github", "_", "pat", "_")
    ]
    abs_roots = "|".join([_join("Us", "ers"), _join("ho", "me"), _join("Vol", "umes")])
    octet = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    nonzero_octet = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]\d?)"
    rules: list[tuple[str, re.Pattern[str]]] = [
        (
            "private_key",
            re.compile(rf"{begin_hdr}(?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?{priv_ftr}"),
        ),
        ("hf_token", re.compile(_join("h", "f", "_") + r"[A-Za-z0-9]{20,}")),
        ("github_token", re.compile(r"\b(?:" + "|".join(gh_prefixes) + r")[A-Za-z0-9_]{20,}")),
        (
            "openai_token",
            re.compile(r"\b" + _join("s", "k", "-") + r"(?:proj-)?[A-Za-z0-9_-]{24,}"),
        ),
        ("aws_access_key", re.compile(r"\b" + _join("A", "K", "I", "A") + r"[0-9A-Z]{16}\b")),
        ("local_abs_path", re.compile(rf"/(?:{abs_roots})/[A-Za-z0-9_.-]+/")),
        ("internal_agent_path", re.compile(r"\." + _join("agent", "_", "city"))),
        ("dated_home_dir", re.compile(_join("ho", "me", "-") + r"[0-9]{8}")),
        # Flags non-10.0.0.x RFC1918 10/8 overlay subnets (e.g. WireGuard/pod overlays)
        # while leaving generic 10.0.0.x research prompt examples alone.
        (
            "private_wg_subnet",
            re.compile(rf"\b10\.(?:{nonzero_octet}\.{octet}|0\.{nonzero_octet})\.{octet}\b"),
        ),
        (
            "private_192_168",
            re.compile(rf"\b192\.168\.{octet}\.{octet}\b"),
        ),
        (
            "private_172_subnet",
            re.compile(
                rf"\b172\.(?:16|1[89]|2[0-9]|3[01])\.{octet}\.{octet}\b"
                rf"|\b172\.17\.{nonzero_octet}\.{octet}\b"
            ),
        ),
        (
            "legacy_method_abbrev",
            re.compile(r"\b" + _join("O", "B", "S") + r"(?:[-_]DWM)?\b", re.IGNORECASE),
        ),
        (
            "legacy_method_prose",
            re.compile(
                _join("Opti", "mal ", "Bra", "in ")
                + r"(?:"
                + _join("Surg", "eon")
                + "|"
                + _join("Dam", "age")
                + ")",
                re.IGNORECASE,
            ),
        ),
        (
            "private_bf16_muse_slug",
            re.compile(
                _join("Blackfrost-Research/", "Muse-Glimmer-1.5-30B-DERISKED")
                + r"(?!-(?:NVFP4|FP8)\b)",
            ),
        ),
    ]
    for idx, term in enumerate(extra_terms or [], 1):
        cleaned = term.strip()
        if cleaned:
            rules.append((f"extra_term_{idx}", re.compile(re.escape(cleaned), re.IGNORECASE)))
    return rules


def _extra_terms_from_env(env_name: str) -> list[str]:
    raw = os.environ.get(env_name, "")
    return [part.strip() for part in raw.split(",") if part.strip()] if raw else []


def _tracked_files(root: Path) -> list[str]:
    out = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    return [entry.decode("utf-8", errors="surrogateescape") for entry in out.split(b"\0") if entry]


def scan_repo(root: Path = ROOT, *, extra_terms: list[str] | None = None) -> list[dict]:
    """Scan tracked text files in `root`; return list of `{path, line, rule}` dicts."""
    rules = build_rules(extra_terms)
    findings: list[dict] = []
    for rel in _tracked_files(root):
        path = root / rel
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() in SKIP_SUFFIXES:
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, pattern in rules:
                if (rel, rule_name) in ALLOWLIST:
                    continue
                if pattern.search(line):
                    findings.append({"path": rel, "line": lineno, "rule": rule_name})
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="git repository root")
    ap.add_argument("--json", action="store_true", help="emit JSON findings list")
    ap.add_argument(
        "--extra-terms-env",
        default="ABLAGENT_HYGIENE_EXTRA_TERMS",
        help="env var holding comma-separated private terms to check locally",
    )
    args = ap.parse_args()
    findings = scan_repo(
        args.root.resolve(),
        extra_terms=_extra_terms_from_env(args.extra_terms_env),
    )
    if args.json:
        print(json.dumps({"ok": not findings, "findings": findings}, indent=2, sort_keys=True))
    elif findings:
        print("PUBLIC HYGIENE: FAIL", file=sys.stderr)
        for item in findings:
            print(f"  - {item['path']}:{item['line']}: {item['rule']}", file=sys.stderr)
    else:
        print("PUBLIC HYGIENE: PASS — no excluded patterns detected")
    return 0 if not findings else 1


if __name__ == "__main__":
    raise SystemExit(main())
