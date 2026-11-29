#!/usr/bin/env python3
"""Fail-closed integrity verifier for qwen3.8-flash-next.

Checks, in order:
1. every PROVENANCE file_inventory entry exists and matches size+sha256;
2. pack identity in recipe.lock.json matches the recomputed digest;
3. no forbidden file type or private content pattern is present;
4. provenance/lock policy markers are intact.

Exit 0 only if every check passes. This verifies documentation integrity,
NOT a DWM transform or a release claim.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent

# DETECTOR-DEFINITIONS-BEGIN
PRIVATE_PATTERNS = [
    re.compile(r"\b10\.80\.10\.\d+\b"),
    re.compile(r"\b(?:10|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"/home/[A-Za-z0-9_.-]+"),
    re.compile(r"/Volumes/[A-Za-z0-9_.-]+"),
    re.compile(r"(?i)api[_-]?key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)@yourdomain\.example"),
    # Runtime-built marker (keeps detector sources out of the public text).
    re.compile(r"(?i)" + "|".join([".agent" + "_city", "craig" + "mac", "wire" + "guard"])),
]
# DETECTOR-DEFINITIONS-END
ALLOWED_ADDRS = re.compile(r"\b(?:127\.0\.0\.1|0\.0\.0\.0)\b")
FORBIDDEN_SUFFIXES = (".pt", ".npz", ".safetensors", ".gguf", ".bin", ".zip", ".DS_Store")


def fail(msg: str) -> None:
    print(f"VERIFY FAIL: {msg}")
    sys.exit(1)


def digest(files: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        if rel == "recipe.lock.json":
            continue
        h.update(rel.encode() + b"\0" + files[rel])
    return h.hexdigest()


def main() -> int:
    try:
        prov = json.loads((PACK / "PROVENANCE.json").read_text())
        lock = json.loads((PACK / "recipe.lock.json").read_text())
    except (OSError, json.JSONDecodeError) as e:
        fail(f"wrapper unreadable: {e}")

    expected_id = "qwen3.8-flash-next"
    if prov.get("recipe") != expected_id or lock.get("recipe_id") != expected_id:
        fail("recipe identity mismatch")
    if prov.get("origin", {}).get("kind") != "public_release_record":
        fail("origin.kind must be public_release_record")
    if prov.get("origin", {}).get("public_recipe_repository_exists") is not False:
        fail("public_recipe_repository_exists must be false")
    if prov.get("included_files_are_documentation_only") is not True:
        fail("documentation-only marker missing")
    if lock.get("method", {}).get("executable") is not False:
        fail("method must be marked non-executable")
    if lock.get("method", {}).get("status") != "withheld_by_public_sources":
        fail("method status marker wrong")

    entries = prov.get("file_inventory", [])
    if len(entries) < 5:
        fail("file_inventory too short")
    declared = {e["path"]: e for e in entries}
    if "recipe.lock.json" in declared:
        fail("recipe.lock.json must not be in file_inventory")

    actual: dict[str, bytes] = {}
    for p in sorted(PACK.rglob("*")):
        if p.is_file():
            rel = p.relative_to(PACK).as_posix()
            actual[rel] = p.read_bytes()
    # Wrapper files are self-referential and intentionally unmanifested.
    wrappers = {"recipe.lock.json", "PROVENANCE.json"}
    if set(actual) - set(declared) - wrappers:
        fail(f"unmanifested file(s): {sorted(set(actual) - set(declared) - wrappers)}")
    if set(declared) - set(actual):
        fail(f"missing file(s): {sorted(set(declared) - set(actual))}")

    for rel, e in declared.items():
        data = actual[rel]
        if len(data) != e["bytes"] or hashlib.sha256(data).hexdigest() != e["sha256"]:
            fail(f"size/sha256 mismatch for {rel}")
        if rel.endswith(FORBIDDEN_SUFFIXES) or "__MACOSX" in rel:
            fail(f"forbidden artifact type: {rel}")
    print(f"[ok] {len(declared)} manifest files match size+sha256")

    ident = digest(actual)
    if lock.get("pack_identity") != "sha256:" + ident:
        fail(f"pack identity mismatch: lock={lock.get('pack_identity')} actual=sha256:{ident}")
    print(f"[ok] pack identity sha256:{ident}")

    for rel, data in actual.items():
        # The verifier's own detector-definition block may contain marker
        # strings as inert regex source; skip only that delimited block.
        scan_lines = []
        in_defs = False
        for line in data.decode(errors="replace").splitlines():
            if line.strip() == "# DETECTOR-DEFINITIONS-BEGIN":
                in_defs = True
            if not in_defs:
                scan_lines.append(line)
            if line.strip() == "# DETECTOR-DEFINITIONS-END":
                in_defs = False
        text = "\n".join(scan_lines)
        for rx in PRIVATE_PATTERNS:
            for m in rx.finditer(text):
                hit = m.group(0).strip("'\"")
                if ALLOWED_ADDRS.fullmatch(hit):
                    continue
                fail(f"private pattern in {rel}: {rx.pattern!r} matched {m.group(0)!r}")
    print("[ok] no forbidden content patterns")

    print(f"VERIFY OK: {expected_id} documentation pack is intact and consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
