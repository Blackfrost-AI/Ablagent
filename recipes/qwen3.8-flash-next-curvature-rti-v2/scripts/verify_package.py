#!/usr/bin/env python3
"""Fail-closed integrity verifier for qwen3.8-flash-next-curvature-rti-v2."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "qwen3.8-flash-next-curvature-rti-v2"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "6e9b28a848770a7ac4a08b01033db46cbc3b3715502173b642c2c063ae6a811b"
UPSTREAM_REV = "812d96e10a0dd82b69d749e868693698cf6c36daa"
SELF_EXEMPT = {"PROVENANCE.json", "recipe.lock.json", "SHA256SUMS"}


def _build_private_patterns() -> list[re.Pattern[str]]:
    p_obs = r"\b(?:" + "O" + "BS" + r"(?:-DWM)?|" + "Optimal Brain " + "Surgeon)\b"
    p_priv = r"\b(?:" + "Deep" + "Freeze|" + "Heat" + "Seek|" + "Ice" + "Wall|" + "Bliz" + "zard|" + "keys_" + "state|" + "local_" + "dashboard|" + "blackfrostai-" + "live|" + "Cloud " + "Run)\b"
    p_host_prefix = "(?:" + "|".join(["ea" + "gle", "ri" + "ver", "mo" + "on", "mat" + "rix", "lu" + "cky", "spi" + "rit", "kni" + "ght", "ha" + "wk", "thun" + "der", "crys" + "tal", "fal" + "con", "dra" + "gon"]) + ")"
    p_hosts = r"\b" + p_host_prefix + r"-?300\b|\b" + "bf-" + "control\b|\b" + "frosty-" + "spark\b"
    p_tok = r"\b" + "hf" + r"_[A-Za-z0-9]{20,}"
    p_pk = "BEGIN " + "(?:RSA |OPENSSH |EC )?" + "PRIVATE KEY"
    return [
        re.compile(p_obs, re.I),
        re.compile(p_priv, re.I),
        re.compile(p_hosts, re.I),
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        re.compile(r"/" + "Users/[A-Za-z0-9_-]+"),
        re.compile(r"/" + "home/[A-Za-z0-9_-]+"),
        re.compile(r"/" + "Volumes/[A-Za-z0-9_-]+"),
        re.compile(r"/" + "scratch/"),
        re.compile(re.escape("." + "agent_city")),
        re.compile("home-" + r"[0-9]{8}"),
        re.compile(r"(?i)api[_-]?key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{20,}"),
        re.compile(p_tok),
        re.compile(p_pk),
    ]


PRIVATE_PATTERNS = _build_private_patterns()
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
        fail("recipe_id mismatch")
    if prov.get("schema") != "blackfrost.dwm.provenance.v1" or lock.get("schema") != "blackfrost.dwm.locked-method.v1":
        fail("schema mismatch")

    entries = prov.get("kit_inventory", {}).get("files", [])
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
            fail(f"digest/size mismatch: {rel}")
    for p in sorted(PACK.rglob("*")):
        if p.is_file():
            rel = p.relative_to(PACK).as_posix()
            if rel not in inv and rel not in SELF_EXEMPT:
                fail(f"unmanifested file: {rel}")
    print(f"[ok] {len(entries)} vendored files match PROVENANCE manifest")

    listed = set()
    for line in (PACK / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = PACK / rel
        if not p.is_file() or sha256_bytes(p.read_bytes()) != digest:
            fail(f"SHA256SUMS mismatch: {rel}")
        listed.add(rel)
    if listed != (set(inv) | {"PROVENANCE.json", "recipe.lock.json"}):
        fail("SHA256SUMS file set mismatch")
    print(f"[ok] SHA256SUMS verified ({len(listed)} entries)")

    if sha256_bytes((PACK / "assets/v1_corpus_hard32.jsonl").read_bytes()) != HARD32_SHA:
        fail("hard32 sha256 mismatch")
    npz_path = PACK / "assets/qwen38_curvature_rti_banks_v2.npz"
    if sha256_bytes(npz_path.read_bytes()) != BANK_SHA:
        fail("RTI v2 bank sha256 mismatch")
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as z:
        for req in ("v2_L10_46_attn_r5__c_attn", "v2_L10_46_attn_r5__q_attn"):
            if req not in z.files or z[req].shape != (48, 2560) or not np.isfinite(z[req]).all():
                fail(f"invalid bank array: {req}")
    print("[ok] hard32 + FP32 RTI v2 bank verified")

    json_files = sorted(PACK.rglob("*.json"))
    for jf in json_files:
        json.dumps(json.loads(jf.read_text(encoding="utf-8")), allow_nan=False)
    rc = json.loads((PACK / "DWM_RECIPE/run-config.json").read_text(encoding="utf-8"))
    b2 = json.loads((PACK / "evidence/s2_curvature_v2_bank_report.json").read_text(encoding="utf-8"))
    cert = json.loads((PACK / "evidence/v2_fast_cert.json").read_text(encoding="utf-8"))
    if rc["base_revision"] != UPSTREAM_REV or b2["bank_sha256"] != BANK_SHA:
        fail("run-config/bank report mismatch")
    if not cert["identity"]["pass"] or not cert["mixed_batch_isolation"]["pass"]:
        fail("isolation cert did not pass")
    print(f"[ok] {len(json_files)} strict JSON files + RTI cert receipts consistent")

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
                fail(f"excluded pattern {val!r} matched in {rel}")
    print("[ok] zero OPSEC/excluded patterns found")

    got_id = pack_identity(PACK)
    if got_id != lock.get("pack_identity"):
        fail(f"pack_identity mismatch: {got_id} != {lock.get('pack_identity')}")
    print(f"[ok] pack_identity verified ({got_id})")
    print("VERIFY OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
