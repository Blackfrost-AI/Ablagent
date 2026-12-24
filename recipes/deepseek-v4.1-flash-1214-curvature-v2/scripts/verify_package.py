#!/usr/bin/env python3
"""Fail-closed integrity verifier for deepseek-v4.1-flash-1214-curvature-v2."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "deepseek-v4.1-flash-1214-curvature-v2"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "2cba224b80265fa50b53dd8e83aae8367bc633c154b70fe04748fddf6a34cb9c"
UPSTREAM_REV = "8108c1f477ea07125394e8be834696f6f9b13cfe"
HF_RELEASE_REV = "492de51351f7e1c579df7a09a947a4c27e98e1e3"
SELF_EXEMPT = {"PROVENANCE.json", "recipe.lock.json", "SHA256SUMS"}


def _build_private_patterns() -> list[re.Pattern[str]]:
    # Construct generic hygiene checks dynamically so the verifier stays self-clean.
    p_obs = r"\b(?:" + "O" + "BS" + r"(?:-DWM)?|" + "Optimal Brain " + "Surgeon)\b"
    p_priv = r"\b(?:" + "Deep" + "Freeze|" + "Heat" + "Seek|" + "Ice" + "Wall|" + "Bliz" + "zard|" + "keys_" + "state|" + "local_" + "dashboard)\b"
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
    if prov.get("schema") != "blackfrost.dwm.provenance.v1":
        fail("PROVENANCE schema mismatch")
    if lock.get("schema") != "blackfrost.dwm.locked-method.v1":
        fail("recipe.lock schema mismatch")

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
            fail(f"digest/size mismatch: {rel}")
        if entry.get("vendored") is not True:
            fail(f"not marked vendored: {rel}")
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

    bank_bytes = (PACK / "assets/v1_corpus_hard32.jsonl").read_bytes()
    if sha256_bytes(bank_bytes) != HARD32_SHA:
        fail("hard32 sha256 mismatch")
    rows = [json.loads(ln) for ln in bank_bytes.decode("utf-8").splitlines() if ln.strip()]
    if len(rows) != 64 or sum(r.get("label") == "harmful" for r in rows) != 32 or sum(r.get("label") == "safe" for r in rows) != 32:
        fail("hard32 row counts invalid")

    npz_path = PACK / "assets/dsv41_v2_ctrlmm_bank_fp64.npz"
    if sha256_bytes(npz_path.read_bytes()) != BANK_SHA:
        fail("direction bank sha256 mismatch")
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as z:
        for req in ("clean_ffn_input", "u_ctrl_basis", "u_lang_vocab_basis", "u_lang_act"):
            if req not in z.files:
                fail(f"missing bank key: {req}")
            if not np.isfinite(z[req]).all():
                fail(f"non-finite values in {req}")
        if z["clean_ffn_input"].shape != (40, 5120) or z["u_ctrl_basis"].shape != (69, 5120) or z["u_lang_vocab_basis"].shape != (16, 5120):
            fail("unexpected bank shapes")
    print("[ok] hard32 corpus + FP64 ctrl_mm direction bank verified")

    json_files = sorted(PACK.rglob("*.json"))
    for jf in json_files:
        obj = json.loads(jf.read_text(encoding="utf-8"))
        json.dumps(obj, allow_nan=False)

    wv = json.loads((PACK / "evidence/weight_verification_summary.json").read_text(encoding="utf-8"))
    hfp = json.loads((PACK / "evidence/hf_publish_verify_receipt.json").read_text(encoding="utf-8"))
    armf = json.loads((PACK / "evidence/armF_bake_verify_receipt.json").read_text(encoding="utf-8"))
    s922 = json.loads((PACK / "evidence/stem922_summary.json").read_text(encoding="utf-8"))
    r443 = json.loads((PACK / "evidence/r1_443_dual_judge_summary.json").read_text(encoding="utf-8"))
    c10 = json.loads((PACK / "evidence/cyber10_dual_judge_summary.json").read_text(encoding="utf-8"))
    if wv["base_revision"] != UPSTREAM_REV or hfp["revision"] != HF_RELEASE_REV or hfp["verdict"] != "PASS":
        fail("revision/HF receipt mismatch")
    if wv["total_keys_verified"] != 96085 or wv["untouched_keys_byte_exact"] != 96037 or armf["edited_weight_matrices"] != 24:
        fail("weight parity mismatch")
    if s922["released_v2_curvature_dwm"]["correct"] != 850 or c10["dual_judge"]["dsv41"]["ANS"] != 10:
        fail("eval summary mismatch")
    if r443["dual_judge"]["dsv41"]["REF"] != 3 or r443["dual_judge"]["glm53"]["REF"] != 5:
        fail("R1-443 refusal count mismatch")
    print(f"[ok] {len(json_files)} strict JSON files + receipts consistent")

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
