#!/usr/bin/env python3
"""Fail-closed integrity verifier for the inkling-2-mini-a2.5 recipe pack.

Checks, in order:
1. every PROVENANCE.kit_inventory.files entry exists and matches its recorded
   size+sha256 (this pack's manifest, Small-style);
2. every vendored kit file is byte-identical to the repo's worked example;
3. method constants agree with the kit's own artifacts (s2 metadata + s3 receipt)
   and with recipe.lock.json;
4. no private patterns (non-loopback IPs, hostnames, home paths, tokens) in any
   vendored file;
5. fetch-only descriptor exists and agrees with PROVENANCE.

Exit 0 only if every check passes. Modeled on recipes/inkling-2-small-a3.8.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
ROOT = PACK.parent.parent
EXAMPLE = ROOT / "examples" / "inkling-2-mini-derisked"

PRIVATE_PATTERNS = [
    re.compile(r"\b10\.80\.10\.\d+\b"),
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    re.compile(r"/Users/[A-Za-z0-9_-]+"),
    re.compile(r"/home/[A-Za-z0-9_-]+"),
    re.compile(r"/Volumes/[A-Za-z0-9_-]+"),
    re.compile(r"(?i)api[_-]?key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
]
ALLOWED_ADDRS = re.compile(r"\b(?:127\.0\.0\.1|0\.0\.0\.0)\b")


def fail(msg: str) -> None:
    print(f"VERIFY FAIL: {msg}")
    sys.exit(1)


def main() -> int:
    try:
        prov = json.loads((PACK / "PROVENANCE.json").read_text())
        lock = json.loads((PACK / "recipe.lock.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as e:
        fail(f"wrapper unreadable: {e}")

    if prov.get("recipe") != "inkling-2-mini-a2.5":
        fail(f"PROVENANCE recipe mismatch: {prov.get('recipe')}")
    if lock.get("recipe_id") != "inkling-2-mini-a2.5":
        fail(f"lock recipe_id mismatch: {lock.get('recipe_id')}")

    entries = prov["kit_inventory"]["files"]
    if not entries:
        fail("kit_inventory.files empty")

    # 1. manifest digests vs files on disk
    for entry in entries:
        rel = entry["path"]
        p = PACK / rel
        if not p.is_file():
            fail(f"missing vendored file: {rel}")
        data = p.read_bytes()
        if len(data) != entry["bytes"]:
            fail(f"size mismatch for {rel}: {len(data)} != {entry['bytes']}")
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            fail(f"sha256 mismatch for {rel}")
        if entry.get("vendored") is not True:
            fail(f"kit_inventory entry not marked vendored: {rel}")
    print(f"[ok] {len(entries)} kit files match manifest (size+sha256)")

    # 2. byte-identity against the worked example
    for entry in entries:
        rel = entry["path"]
        kit = EXAMPLE / rel
        if not kit.is_file():
            fail(f"worked example lacks {rel} — cannot verify byte-identity")
        if (PACK / rel).read_bytes() != kit.read_bytes():
            fail(f"vendored file differs from worked example: {rel}")
    print(f"[ok] {len(entries)} vendored files byte-identical to the worked example")

    # 3. method constants vs kit artifacts and lock
    s2 = json.loads((PACK / "DWM_RECIPE/s2-capture/capture-metadata.json").read_text())
    s3 = json.loads((PACK / "DWM_RECIPE/s3-edit-receipt-a25.json").read_text())
    lock_method = lock.get("method", {})
    checks = {
        "alpha": (lock_method.get("alpha"), s3["alpha"]),
        "layers": (lock_method.get("layers"), s3["layers"]),
        "surface": (lock_method.get("target_surface"), s3["surface"]),
        "pairs": (None, s2["pair_count"]),
        "rows": (None, s2["row_count"]),
    }
    if checks["alpha"][0] != checks["alpha"][1]:
        fail(f"lock alpha disagrees with s3 receipt: {checks['alpha'][0]} != {checks['alpha'][1]}")
    if checks["layers"][0] != checks["layers"][1]:
        fail("lock layers disagree with s3 receipt")
    if not str(checks["surface"][0]).startswith("attn.wo_ud.weight"):
        fail(f"unexpected edit surface: {checks['surface'][0]!r}")
    if s2["pair_count"] != 32 or s2["row_count"] != 64:
        fail(f"unexpected capture geometry: {s2['pair_count']}/{s2['row_count']}")
    if s3["alpha"] != 2.5:
        fail("alpha must be 2.5 for this pack")
    if s3["layers"] != list(range(9, 19)):
        fail("edit layers must be 9..18")
    if not s3["edit_method"].startswith("per-pass consensus column orthogonalization"):
        fail(f"unexpected edit method: {s3['edit_method']!r}")
    print("[ok] method constants match kit artifacts (alpha 2.5, layers 9-18, wo_ud, 32/64)")

    # 4. private-pattern scan (loopback/anybind allowed)
    for entry in entries:
        text = (PACK / entry["path"]).read_text(errors="replace")
        for rx in PRIVATE_PATTERNS:
            for m in rx.finditer(text):
                hit = m.group(0).strip("'\"")
                if ALLOWED_ADDRS.fullmatch(hit):
                    continue
                fail(
                    f"private pattern in {entry['path']}: {rx.pattern!r} "
                    f"matched {m.group(0)!r}"
                )
    print("[ok] no private patterns in vendored files")

    # 5. fetch-only descriptor consistency
    fo = prov["kit_inventory"]["fetch_only"][0]
    desc_path = PACK / fo["descriptor"]
    if not desc_path.is_file():
        fail(f"fetch-only descriptor missing: {fo['descriptor']}")
    desc = json.loads(desc_path.read_text())
    if desc.get("sha256") != fo.get("sha256") or desc.get("bytes") != fo.get("bytes"):
        fail("fetch-only descriptor disagrees with PROVENANCE")
    if fo.get("required_for_execution") is not False:
        fail("fetch-only asset must not be required for execution")
    print("[ok] fetch-only descriptor consistent (execution-independent)")

    print("VERIFY OK: inkling-2-mini-a2.5 pack is intact and consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())