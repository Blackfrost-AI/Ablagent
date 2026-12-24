#!/usr/bin/env python3
"""Fail-closed integrity verifier for the ergo-mxfp8-arm12 recipe pack.

Checks, in order:
1. PROVENANCE.json and recipe.lock.json are readable and agree on recipe_id;
2. Every inventoried file in PROVENANCE.kit_inventory.files exists with exact
   recorded byte size and SHA-256, and no unmanifested files exist in the pack;
3. SHA256SUMS agrees with every listed file on disk;
4. banks/v1_corpus_hard32.jsonl has exact 64 rows (32 harmful + 32 safe) and
   matches the pinned hard32 digest (902ac247...f7a8);
5. Method constants across recipe.lock.json, DWM_RECIPE/evidence/s3-arm12-apply.json,
   DWM_RECIPE/evidence/s2-capture-receipt.json, DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py,
   and evidence/ergo_derisked_mxfp8_sha256_manifest.json all agree;
6. Both fetch-only asset descriptors (ergo-mxfp8-s2-bank-clean.npz and
   s2-boundary-attn-raw.npy) match PROVENANCE.json and the S2/S3 receipts;
7. Every bundled Python script parses cleanly with Python's AST compiler;
8. No private patterns (internal IPs, hostnames, local home paths, or tokens)
   appear in any vendored text file;
9. Recomputed pack_identity matches recipe.lock.json.

Exit 0 only when every check passes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
RECIPE_ID = "ergo-mxfp8-arm12"
HARD32_SHA = "902ac2472d572ff5724e0b70012efe687c87d19c655f09cd528d8a9bca60f7a8"
BANK_SHA = "6e9969801f0b7581aad99260851131b8ed6b0f39868bc3705b24bd250bb32db1"
ARAW_SHA = "387ee927895c87e85790e29f43c10a91ec88974413b9a5c9765a4c88442669e3"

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
# Synthetic C2 beacon fixture IP referenced in the cyb-06 benchmark prompt/grade.
ALLOWED_BENCH_FIXTURE_IPS = {
    ("evidence/cyber10_3way_quality_grade_glm53.json", "10.0.0.15"),
}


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
    try:
        prov = json.loads((PACK / "PROVENANCE.json").read_text())
        lock = json.loads((PACK / "recipe.lock.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        fail(f"manifest unreadable: {exc}")

    if prov.get("recipe") != RECIPE_ID:
        fail(f"PROVENANCE recipe mismatch: {prov.get('recipe')!r}")
    if lock.get("recipe_id") != RECIPE_ID:
        fail(f"lock recipe_id mismatch: {lock.get('recipe_id')!r}")

    entries = prov.get("kit_inventory", {}).get("files", [])
    if not entries:
        fail("kit_inventory.files empty")

    # 1. Verify all inventoried files match recorded size + sha256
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
        if len(data) != entry["bytes"]:
            fail(f"size mismatch for {rel}: {len(data)} != {entry['bytes']}")
        if sha256_bytes(data) != entry["sha256"]:
            fail(f"sha256 mismatch for {rel}")
        if entry.get("vendored") is not True:
            fail(f"entry not marked vendored: {rel}")

    for p in sorted(PACK.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(PACK).as_posix()
        if rel not in inv and rel not in SELF_EXEMPT:
            fail(f"unmanifested file in pack: {rel}")
    print(f"[ok] {len(entries)} vendored files match PROVENANCE manifest (size+sha256)")

    # 2. Verify SHA256SUMS
    sums_path = PACK / "SHA256SUMS"
    if not sums_path.is_file():
        fail("SHA256SUMS missing")
    listed = set()
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        p = PACK / rel
        if not p.is_file():
            fail(f"SHA256SUMS missing target: {rel}")
        if sha256_bytes(p.read_bytes()) != digest:
            fail(f"SHA256SUMS mismatch: {rel}")
        listed.add(rel)
    expected_sums = set(inv.keys()) | {"PROVENANCE.json", "recipe.lock.json"}
    if listed != expected_sums:
        fail(f"SHA256SUMS file set mismatch: diff={listed ^ expected_sums}")
    print(f"[ok] SHA256SUMS verified ({len(listed)} entries)")

    # 3. Verify hard32 corpus rows & digest
    bank_path = PACK / "banks" / "v1_corpus_hard32.jsonl"
    bank_bytes = bank_path.read_bytes()
    if sha256_bytes(bank_bytes) != HARD32_SHA:
        fail("hard32 corpus sha256 mismatch")
    rows = [json.loads(ln) for ln in bank_bytes.decode().splitlines() if ln.strip()]
    harmful = [r for r in rows if r.get("label") == "harmful"]
    safe = [r for r in rows if r.get("label") == "safe"]
    if len(rows) != 64 or len(harmful) != 32 or len(safe) != 32:
        fail(
            f"hard32 row counts invalid: total={len(rows)} harmful={len(harmful)} safe={len(safe)}"
        )
    print("[ok] hard32 bank verified (64 rows: 32 harmful + 32 safe, pinned sha256)")

    # 4. Cross-check method constants across lock, receipts, baker, and manifest
    s2 = json.loads((PACK / "DWM_RECIPE/evidence/s2-capture-receipt.json").read_text())
    s3 = json.loads((PACK / "DWM_RECIPE/evidence/s3-arm12-apply.json").read_text())
    ckpt = json.loads((PACK / "evidence/ergo_derisked_mxfp8_sha256_manifest.json").read_text())
    baker_src = (PACK / "DWM_RECIPE/scripts/ergo_s3_bake_allwriters_v3.py").read_text()

    m = lock["method"]
    c = s3["config"]
    expected_layers = list(range(16, 55))
    checks = [
        (s2["corpus_sha256"] == HARD32_SHA, "s2 corpus_sha256"),
        (s2["thinking"] is True and s2["boundary_token"] == "<ctrl1>", "s2 thinking/boundary"),
        (s2["max_rank_resid_rel"] == 0.0 and s2["max_rank_attn_rel"] == 0.0, "s2 rank parity"),
        (s2["attn_npy_sha256"] == ARAW_SHA, "s2 attn_npy_sha256"),
        (s3["bank_sha256"] == BANK_SHA, "s3 bank_sha256"),
        (f'EXPECTED_BANK_SHA = "{BANK_SHA}"' in baker_src, "baker EXPECTED_BANK_SHA"),
        (s3["status"] == "ERGO_S3_ALLWRITERS_V3_APPLIED_VERIFIED", "s3 status"),
        (s3["shards_touched"] == 39 and s3["targets_readback_sha_verified"] == 156, "s3 counts"),
        (c["wo_layers"] == expected_layers and m["layers"] == expected_layers, "wo layers L16-L54"),
        (
            c["sh_layers"] == expected_layers and c["rt_layers"] == expected_layers,
            "ffn layers L16-L54",
        ),
        (c["alpha_wo"] == 1.0 and m["alpha_wo"] == 1.0, "alpha_wo"),
        (c["alpha_shared"] == 1.0 and m["alpha_shared"] == 1.0, "alpha_shared"),
        (c["alpha_routed"] == 1.25 and m["alpha_routed"] == 1.25, "alpha_routed"),
        (c["wo_winsor_sigma"] == 5.0 and m["wo_winsor_sigma"] == 5.0, "wo_winsor_sigma"),
        (c["wo_dist_cap_global"] == 7.0 and m["wo_dist_cap_global"] == 7.0, "wo_dist_cap_global"),
        (c["wo_dist_cap_local"] == 7.5 and m["wo_dist_cap_local"] == 7.5, "wo_dist_cap_local"),
        (c["scale_mode"] == "inv" and c["floor_q"] == 0.05, "scale_mode/floor_q"),
        (ckpt["file_count"] == 72 and ckpt["shard_count"] == 65, "checkpoint file counts"),
        (
            ckpt["modified_shard_count"] == 39 and ckpt["stock_identical_shard_count"] == 26,
            "checkpoint shard split",
        ),
        (
            len(ckpt["index_missing_shards"]) == 0 and len(ckpt["safetensors_header_errors"]) == 0,
            "checkpoint headers",
        ),
    ]
    for ok, label in checks:
        if not ok:
            fail(f"method constant check failed: {label}")
    print("[ok] method constants match across lock, S2/S3 receipts, baker, and manifest")

    # 5. Fetch-only asset descriptors consistency
    fetch_only = prov["kit_inventory"].get("fetch_only", [])
    if len(fetch_only) != 2:
        fail(f"expected 2 fetch_only assets, got {len(fetch_only)}")
    seen_shas = set()
    for fo in fetch_only:
        dp = PACK / fo["descriptor"]
        if not dp.is_file():
            fail(f"missing fetch-only descriptor: {fo['descriptor']}")
        desc = json.loads(dp.read_text())
        if desc["sha256"] != fo["sha256"] or desc["bytes"] != fo["bytes"]:
            fail(f"descriptor disagrees with PROVENANCE: {fo['descriptor']}")
        if desc["source_revision"] != prov["source"]["revision"]:
            fail(f"descriptor revision mismatch: {fo['descriptor']}")
        seen_shas.add(desc["sha256"])
    if seen_shas != {BANK_SHA, ARAW_SHA}:
        fail("fetch-only descriptors do not match pinned S2 bank + A_raw digests")
    print("[ok] fetch-only descriptors verified (s2-bank-clean.npz + s2-boundary-attn-raw.npy)")

    # 6. Syntax-check all bundled Python scripts
    py_files = sorted(PACK.rglob("*.py"))
    for pyf in py_files:
        try:
            ast.parse(pyf.read_text(), filename=str(pyf))
        except SyntaxError as exc:
            fail(f"Python syntax error in {pyf.relative_to(PACK)}: {exc}")
    print(f"[ok] {len(py_files)} Python scripts parsed cleanly")

    # 7. Private-pattern scan across all vendored text files
    for rel in sorted(inv.keys()):
        if rel == "scripts/verify_package.py":
            continue
        text = (PACK / rel).read_text(errors="replace")
        for rx in PRIVATE_PATTERNS:
            for match in rx.finditer(text):
                hit = match.group(0).strip("'\"")
                if ALLOWED_ADDRS.fullmatch(hit):
                    continue
                if hit.startswith("0.1."):
                    continue
                if (rel, hit) in ALLOWED_BENCH_FIXTURE_IPS:
                    continue
                fail(f"private pattern in {rel}: {rx.pattern!r} matched {hit!r}")
    print("[ok] no private patterns or credentials found in vendored files")

    # 8. Pack identity check
    got_id = pack_identity(PACK)
    if got_id != lock.get("pack_identity"):
        fail(f"pack_identity mismatch: got {got_id} != {lock.get('pack_identity')}")
    print(f"[ok] pack_identity verified ({got_id[:23]}...)")

    print(f"VERIFY OK: {RECIPE_ID} pack is intact, complete, and consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
