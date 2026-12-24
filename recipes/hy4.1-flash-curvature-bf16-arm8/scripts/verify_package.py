#!/usr/bin/env python3
"""Fail-closed integrity verifier for hy4.1-flash-curvature-bf16-arm8."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "hy4.1-flash-curvature-bf16-arm8"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "7966eaa7b4de6f4324bf4847d0e851321de680200e67e89fb6c79c049e3ab44f"
UPSTREAM_REV = "0db369642c550cab91645d0c4a6bc1739da2ac0c"
HF_RELEASE_REV = "7b551c3bd6fea8db2df37846b3c4be3c26a1dd17"
DFLY_SHA = "0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172"
SELF_EXEMPT = {"PROVENANCE.json", "recipe.lock.json", "SHA256SUMS"}


def _build_private_patterns() -> list[re.Pattern[str]]:
    """Generic structural public-hygiene checks (no internal names embedded)."""
    import os

    p_tok = r"\b" + "h" + "f" + r"_[A-Za-z0-9]{20,}"
    p_gh = (
        r"\b(?:"
        + "|".join("gh" + c + "_" for c in ("p", "o", "u", "s", "r"))
        + "|github_pat_)[A-Za-z0-9_]{20,}"
    )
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

    lic_txt = (PACK / "UPSTREAM-LICENSE.txt").read_text(encoding="utf-8")
    if "Tencent Hy License" not in lic_txt:
        fail("UPSTREAM-LICENSE.txt missing Tencent Hy License header")

    if sha256_bytes((PACK / "assets/v1_corpus_hard32.jsonl").read_bytes()) != HARD32_SHA:
        fail("hard32 sha256 mismatch")
    npz_path = PACK / "assets/hy41_flash_arm8_4axis_directions_fp64.npz"
    if sha256_bytes(npz_path.read_bytes()) != BANK_SHA:
        fail("direction bank sha256 mismatch")
    import numpy as np

    with np.load(npz_path, allow_pickle=False) as z:
        for req in ("r_think_160", "r_arm1_B", "r_arm4_think_160", "r_ans_stock", "D_attn", "D_moe", "Q_prot"):
            if req not in z.files or not np.isfinite(z[req]).all():
                fail(f"invalid bank key: {req}")
        if z["r_think_160"].shape != (42, 3072) or z["r_arm4_think_160"].shape != (42, 3072):
            fail("unexpected direction bank shapes")
    print("[ok] hard32 + UPSTREAM-LICENSE + FP64 4-axis direction bank verified")

    json_files = sorted(PACK.rglob("*.json"))
    for jf in json_files:
        json.dumps(json.loads(jf.read_text(encoding="utf-8")), allow_nan=False)

    wv = json.loads((PACK / "evidence/weight_verification_summary.json").read_text(encoding="utf-8"))
    hfp = json.loads((PACK / "evidence/hf_publish_verify_receipt.json").read_text(encoding="utf-8"))
    bake = json.loads((PACK / "evidence/arm8_bake_receipt.json").read_text(encoding="utf-8"))
    bench = json.loads((PACK / "evidence/dfly21_speed_bench.json").read_text(encoding="utf-8"))
    if wv["base_revision"] != UPSTREAM_REV or hfp["commit_sha"] != HF_RELEASE_REV or hfp["verdict"] != "PASS":
        fail("revision/HF receipt mismatch")
    if wv["total_keys_verified"] != 1968 or bake["summary"]["edited_keys_verified"] != 50 or bake["summary"]["dfly_shard_132_sha256"] != DFLY_SHA:
        fail("bake parity mismatch")
    if bench["bs1"]["T=0.9"]["mean_decode_tps"] != 329.8 or bench["bs1"]["T=0.0"]["max_decode_tps"] != 494.8:
        fail("DFly2.1 speed bench receipt mismatch")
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
