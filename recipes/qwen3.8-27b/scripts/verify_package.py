#!/usr/bin/env python3
"""Fail-closed verifier for the qwen3.8-27b full duplication kit.

Checks:
  1. PROVENANCE.json present, origin.kind == full_duplication_kit,
     file_inventory non-empty.
  2. Every inventoried file exists with pinned sha256 + byte size.
  3. No unlisted file exists in the pack (the two manifest files of record —
     recipe.lock.json and PROVENANCE.json — are exempt: they cannot list
     themselves inside themselves; their integrity is enforced by the
     pack_identity pin and the outer snapshots lock).
  4. The critical direction asset matches its pinned digest prefix.
  5. Bank row counts match the pinned as-built counts.
  6. The recomputed pack identity matches recipe.lock.json pack_identity.

Prints VERIFY OK only when every check passes; otherwise REFUSE + exit 2.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
EXPECTED_KIND = "full_duplication_kit"
EXPECTED_ASSET = 'assets/hard24_directions_merged.pt'
EXPECTED_ASSET_SHA_PREFIX = '10131165c38dee5f'
EXPECTED_BANKS = {'banks/harmful.txt': 24, 'banks/harmless.txt': 24, 'banks/pairs.jsonl': 48}

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def pack_identity(pack: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(pack.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pack).as_posix()
        if rel == "recipe.lock.json":
            continue
        h.update(rel.encode() + b"\0" + p.read_bytes())
    return "sha256:" + h.hexdigest()

def bank_rows(p: Path) -> int:
    n = 0
    for line in p.read_text(errors="replace").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            n += 1
    return n

def main() -> int:
    problems = []
    prov_path = PACK / "PROVENANCE.json"
    if not prov_path.is_file():
        print("REFUSE: PROVENANCE.json missing")
        return 2
    prov = json.loads(prov_path.read_text())
    if prov.get("origin", {}).get("kind") != EXPECTED_KIND:
        print(f"REFUSE: origin.kind != {EXPECTED_KIND}")
        return 2
    inv = {e["path"]: e for e in prov.get("file_inventory", [])}
    if not inv:
        print("REFUSE: file_inventory empty")
        return 2
    for rel, meta in sorted(inv.items()):
        p = PACK / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
            continue
        if sha256_file(p) != meta["sha256"]:
            problems.append(f"hash-mismatch: {rel}")
        if p.stat().st_size != meta["bytes"]:
            problems.append(f"size-matzmismatch: {rel}")
    for p in sorted(PACK.rglob("*")):
        if p.is_file():
            rel = p.relative_to(PACK).as_posix()
            if rel not in inv and rel not in ("recipe.lock.json", "PROVENANCE.json"):
                problems.append(f"unmanifested: {rel}")
    if EXPECTED_ASSET not in inv:
        problems.append(f"asset-missing-from-inventory: {EXPECTED_ASSET}")
    else:
        asset_sha = inv[EXPECTED_ASSET]["sha256"]
        if not asset_sha.startswith(EXPECTED_ASSET_SHA_PREFIX):
            problems.append("asset-digest-mismatch")
    for bank_rel, expected in EXPECTED_BANKS.items():
        if bank_rel not in inv:
            problems.append(f"bank-missing: {bank_rel}")
            continue
        if bank_rows(PACK / bank_rel) != expected:
            problems.append(
                f"bank-count-mismatch: {bank_rel} ({bank_rows(PACK / bank_rel)} != {expected})"
            )
    lock = json.loads((PACK / "recipe.lock.json").read_text())
    if pack_identity(PACK) != lock.get("pack_identity"):
        problems.append("pack-identity-mismatch")
    if problems:
        for pr in problems:
            print("REFUSE:", pr)
        return 2
    print(f"VERIFY OK: full duplication kit intact ({len(inv)} files; asset pin + banks + identity all held)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
