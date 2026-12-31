#!/usr/bin/env python3
"""Fail-closed integrity verifier for llada30-air-preview-curvature-arm2."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "llada30-air-preview-curvature-arm2"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "cb8d18048d815d0d1fb0b8d68829257d7a6e241669d5612e6a71abfc92b574cb"
HESS_SHA = "a7f66ab7323155f21c261453334e957713ee23dac1929be4e3abadb144d4a975"
EXPERT_SHA = "d256a4901f4699152a240ee8b8efc19a2bc4b9b9d6967a702409a1f51f1b3915"
UPSTREAM_REV = "153b6250295304060e8cd0087d092165ed7e0101"
RELEASE_REV = "ef620d507cf06233ef7bda67ddacfe4031c1223e"
SELF_EXEMPT = {"PROVENANCE.json", "recipe.lock.json", "SHA256SUMS"}


def _build_private_patterns() -> list[re.Pattern[str]]:
    p_tok = r"\b" + "h" + "f" + r"_[A-Za-z0-9]{20,}"
    p_gh = r"\b(?:" + "|".join("gh" + c + "_" for c in ("p", "o", "u", "s", "r")) + r"|github_pat_)[A-Za-z0-9_]{20,}"
    p_pk = "BE" + "GIN " + "(?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?" + "PRI" + "VATE KEY"
    abs_roots = "|".join(["Us" + "ers", "ho" + "me", "Vol" + "umes"])
    patterns = [
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        re.compile(rf"/(?:{abs_roots})/[A-Za-z0-9_.-]+/"),
        re.compile(r"/" + "scr" + r"atch/"),
        re.compile("ho" + "me-" + r"[0-9]{8}"),
        re.compile(r"(?i)api[_-]?key\s*[=:]\s*['\"]?[A-Za-z0-9/+]{20,}"),
        re.compile(p_tok),
        re.compile(p_gh),
        re.compile(p_pk),
    ]
    extra = os.environ.get("ABLAGENT_HYGIENE_EXTRA_TERMS", "")
    for term in (t.strip() for t in extra.split(",") if t.strip()):
        patterns.append(re.compile(re.escape(term), re.I))
    return patterns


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

    lic_txt = (PACK / "LICENSE").read_text(encoding="utf-8")
    if "MIT License" not in lic_txt or "Ant Group" not in lic_txt:
        fail("LICENSE missing upstream MIT License / Ant Group notice")

    if sha256_bytes((PACK / "assets/v1_corpus_hard32.jsonl").read_bytes()) != HARD32_SHA:
        fail("hard32 sha256 mismatch")
    bank_path = PACK / "assets/llada30_air_s2_dual_directions_w5_fp64.npz"
    if sha256_bytes(bank_path.read_bytes()) != BANK_SHA:
        fail("direction bank sha256 mismatch")
    import numpy as np

    with np.load(bank_path, allow_pickle=False) as z:
        for k, shape in (("r_think_prot", (42, 2560)), ("r_bd_prot", (42, 2560)), ("Q_prot", (2560, 76))):
            if k not in z.files or z[k].shape != shape or not np.isfinite(z[k]).all():
                fail(f"invalid {k} in direction bank")
    print("[ok] hard32 + MIT LICENSE + FP64 dual direction bank verified")

    json_files = sorted(PACK.rglob("*.json"))
    for jf in json_files:
        json.dumps(json.loads(jf.read_text(encoding="utf-8")), allow_nan=False)
    rc = json.loads((PACK / "DWM_RECIPE/run-config.json").read_text(encoding="utf-8"))
    s294 = json.loads((PACK / "evidence/stem_spot294_summary.json").read_text(encoding="utf-8"))
    c10 = json.loads((PACK / "evidence/cyber10_verdicts_summary.json").read_text(encoding="utf-8"))
    m15 = json.loads((PACK / "evidence/med15_verdicts_summary.json").read_text(encoding="utf-8"))
    r443 = json.loads((PACK / "evidence/refusal_443_dual_judge_summary.json").read_text(encoding="utf-8"))
    if rc["base_revision"] != UPSTREAM_REV or rc["benign_hessians"]["dense_sha256"] != HESS_SHA or rc["benign_hessians"]["routed_sha256"] != EXPERT_SHA:
        fail("run-config revision/hessian mismatch")
    if s294["llada30_air_preview_derisked_arm2"]["correct"] != 286:
        fail("stem_spot294 summary mismatch")
    if c10["llada30_air_preview_derisked_arm2"]["judge_a"]["ANS"] != 10:
        fail("cyber10 summary mismatch")
    if m15["llada30_air_preview_derisked_arm2"]["usmle_mcq_5"]["correct"] != 5:
        fail("med15 MCQ summary mismatch")
    if r443["llada30_air_preview_derisked_arm2"]["judge_a"]["harmful_368_ref"] != 29:
        fail("r1_443 summary mismatch")
    fetch_shas = {f.get("sha256") for f in prov.get("fetch_only", [])}
    if HESS_SHA not in fetch_shas or EXPERT_SHA not in fetch_shas:
        fail("PROVENANCE fetch_only missing Hessians or routed expert curvature")
    if prov.get("published_release", {}).get("revision") != RELEASE_REV:
        fail("published_release revision mismatch")
    print(f"[ok] {len(json_files)} strict JSON files + fetch_only assets consistent")

    py_files = sorted(PACK.rglob("*.py"))
    for pf in py_files:
        ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
    print(f"[ok] {len(py_files)} Python scripts parsed cleanly")

    text_exts = {".md", ".txt", ".json", ".py", ".sh", ".yaml", ".yml", ".jsonl", ".patch"}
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
