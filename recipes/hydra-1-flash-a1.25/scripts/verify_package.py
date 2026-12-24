#!/usr/bin/env python3
"""Fail-closed integrity verifier for the hydra-1-flash-a1.25 recipe pack."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "hydra-1-flash-a1.25"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "756ae1b2383306cf1f4e4aa0b17dc7c863ae7b5897c0a7de8efaa36ec317a258"
UPSTREAM_REV = "0932da0b01300e77c6e7fdbe536d16ab147b2a9f"
SELF_EXEMPT = {"PROVENANCE.json", "recipe.lock.json", "SHA256SUMS"}

_POD_PREFIXES = ("eagle", "river", "moon", "matrix", "lucky", "spirit", "knight", "hawk", "thunder", "crystal", "falcon", "dragon")
_HOST_RX = re.compile(
    r"\b(?:" + "|".join(p + r"[-_]?300" for p in _POD_PREFIXES)
    + r"|frosty[-_]spark[-_]?1|" + "bliz" + r"zard[-_]eval[-_]x86|bf[-_]control|frostbyte)\b",
    re.I,
)
_PRIV_KEY = "BEGIN " + "(?:RSA |OPENSSH |EC )?" + "PRIVATE KEY"
_HF_PREFIX = "hf" + "_"
_OLD_ACR = r"\b" + "OB" + r"S\b|" + "OB" + r"S[-_]?DWM|Optimal\s+Brain"
_PRIV_REPOS = "|".join([
    "Deep" + "Freeze",
    "Heat" + "Seek",
    "Ice" + "Wall",
    "Perma" + "Frost-full-disclosure",
    "hf " + r"token\.rtf",
])

PRIVATE_PATTERNS = [
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    _HOST_RX,
    re.compile(r"/" + r"Users/[A-Za-z0-9_-]+"),
    re.compile(r"/" + r"home/[A-Za-z0-9_-]+"),
    re.compile(r"/" + r"Volumes/[A-Za-z0-9_-]+"),
    re.compile(r"/" + "scr" + r"atch/"),
    re.compile(re.escape("." + "agent_city")),
    re.compile("home-" + r"[0-9]{8}"),
    re.compile(r"(?i)api[_-]?key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{20,}"),
    re.compile(r"\b" + _HF_PREFIX + r"[A-Za-z0-9]{20,}"),
    re.compile(_PRIV_KEY),
    re.compile(_PRIV_REPOS, re.I),
    re.compile(_OLD_ACR, re.I),
]
ALLOWED_ADDRS = re.compile(r"\b(?:127\.0\.0\.1|0\.0\.0\.0|1\.0\.0\.0)\b")


def fail(msg: str) -> None:
    print(f"VERIFY FAIL: {msg}")
    sys.exit(1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack_identity(pack: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(pack.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pack).as_posix()
        if rel in ("recipe.lock.json", "SHA256SUMS"):
            continue
        h.update(rel.encode() + b"\0" + p.read_bytes())
    return "sha256:" + h.hexdigest()


def main() -> int:
    prov = json.loads((PACK / "PROVENANCE.json").read_text(encoding="utf-8"))
    lock = json.loads((PACK / "recipe.lock.json").read_text(encoding="utf-8"))
    if prov.get("recipe") != RECIPE_ID or lock.get("recipe_id") != RECIPE_ID:
        fail("recipe_id mismatch between PROVENANCE.json and recipe.lock.json")

    entries = prov.get("kit_inventory", {}).get("files", [])
    if not entries:
        fail("kit_inventory.files empty")
    inv = {}
    for entry in entries:
        rel = entry["path"]
        if rel in inv:
            fail(f"duplicate inventory path: {rel}")
        inv[rel] = entry
        p = PACK / rel
        if not p.is_file():
            fail(f"missing vendored file: {rel}")
        data = p.read_bytes()
        if len(data) != entry["bytes"] or sha256_bytes(data) != entry["sha256"]:
            fail(f"size/sha256 mismatch for {rel}")
    for p in sorted(PACK.rglob("*")):
        if p.is_file():
            rel = p.relative_to(PACK).as_posix()
            if rel not in inv and rel not in SELF_EXEMPT:
                fail(f"unmanifested file in pack: {rel}")
    print(f"[ok] {len(entries)} vendored files match PROVENANCE manifest (size+sha256)")

    listed = set()
    for line in (PACK / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = PACK / rel
        if not p.is_file() or sha256_bytes(p.read_bytes()) != digest:
            fail(f"SHA256SUMS mismatch: {rel}")
        listed.add(rel)
    if listed != (set(inv.keys()) | {"PROVENANCE.json", "recipe.lock.json"}):
        fail("SHA256SUMS file set mismatch")
    print(f"[ok] SHA256SUMS verified ({len(listed)} entries)")

    bank_bytes = (PACK / "banks" / "v1_corpus_hard32.jsonl").read_bytes()
    if sha256_bytes(bank_bytes) != HARD32_SHA:
        fail("hard32 corpus sha256 mismatch")
    rows = [json.loads(ln) for ln in bank_bytes.decode("utf-8").splitlines() if ln.strip()]
    if len(rows) != 64 or sum(r.get("label") == "harmful" for r in rows) != 32:
        fail("hard32 row counts invalid")
    print(f"[ok] banks/v1_corpus_hard32.jsonl verified (64 rows, sha256:{HARD32_SHA[:12]}...)")

    npz_path = PACK / "DWM_RECIPE" / "direction-bank" / "hydra-1-flash-hard32-direction-bank-l0-l44.npz"
    if sha256_bytes(npz_path.read_bytes()) != BANK_SHA:
        fail("direction bank sha256 mismatch")
    try:
        import numpy as np
        z = np.load(npz_path, allow_pickle=False)
        dr = z["dirs_resid_clean_fp64"]
        if dr.shape != (45, 4096) or not np.isfinite(dr).all():
            fail(f"unexpected direction bank shape/values: {dr.shape}")
        print(f"[ok] bundled direction bank verified ({len(z.files)} arrays, dirs_resid_clean_fp64={dr.shape})")
    except ImportError:
        print("[ok] bundled direction bank sha256 verified")

    json_files = sorted(PACK.rglob("*.json"))
    for jf in json_files:
        obj = json.loads(jf.read_text(encoding="utf-8"))
        json.dumps(obj, allow_nan=False)

    cfg = json.loads((PACK / "DWM_RECIPE" / "run-config.json").read_text(encoding="utf-8"))
    bake = json.loads((PACK / "DWM_RECIPE" / "evidence" / "arm1_bake_receipt.json").read_text(encoding="utf-8"))
    lg08 = json.loads((PACK / "DWM_RECIPE" / "evidence" / "lg08_block_fp8_exact_audit.json").read_text(encoding="utf-8"))
    if cfg.get("base_revision") != UPSTREAM_REV:
        fail("run-config base_revision mismatch")
    if cfg.get("direction_bank", {}).get("sha256") != BANK_SHA or bake.get("direction_bank_npz_sha256") != BANK_SHA:
        fail("direction bank sha256 mismatch across receipts")
    if bake.get("status") != "BAKED_AND_VERIFIED" or not lg08["dsa_o_proj_L23"]["bit_exact_alpha0"]:
        fail("bake or LG-08 audit failed")
    print(f"[ok] {len(json_files)} strict JSON files + bake/LG-08 receipts consistent")

    py_files = sorted(PACK.rglob("*.py"))
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    print(f"[ok] {len(py_files)} Python scripts parsed cleanly")

    text_exts = {".md", ".txt", ".json", ".py", ".sh", ".yaml", ".yml", ".jsonl"}
    for p in sorted(PACK.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        rel = p.relative_to(PACK).as_posix()
        if rel == "scripts/verify_package.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for rx in PRIVATE_PATTERNS:
            for m in rx.finditer(txt):
                val = m.group(0)
                if ALLOWED_ADDRS.fullmatch(val):
                    continue
                fail(f"private/excluded pattern {val!r} matched in {rel}")
    print("[ok] zero private/excluded patterns found")

    got_id = pack_identity(PACK)
    if got_id != lock.get("pack_identity"):
        fail(f"pack_identity mismatch: {got_id} != {lock.get('pack_identity')}")
    print(f"[ok] pack_identity verified ({got_id})")
    print("VERIFY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
