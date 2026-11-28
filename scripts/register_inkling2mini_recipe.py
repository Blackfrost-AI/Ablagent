#!/usr/bin/env python3
"""Register recipes/inkling-2-mini-a2.5 in catalog.json + snapshots.lock.json.

Builds the two registry entries programmatically from the pack's actual files
(no hand-transcription of digests). Mirrors the inkling-2-small-a3.8 entries.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "recipes"
PACK = RECIPES / "inkling-2-mini-a2.5"


def fail(msg: str) -> None:
    print(f"REGISTER FAIL: {msg}")
    sys.exit(1)


def main() -> int:
    prov = json.loads((PACK / "PROVENANCE.json").read_text())
    lock = json.loads((PACK / "recipe.lock.json").read_text())
    src = prov["source"]
    method = lock["method"]
    pack_id = "inkling-2-mini-a2.5"
    hf_repo = src["repository"].replace("https://huggingface.co/", "")
    hf_rev = src["revision"]

    # pack file manifest (all files under the pack dir, excluding the wrappers we
    # are about to regenerate; wrappers themselves are hashed at the end)
    pack_files = sorted(
        p for p in PACK.rglob("*") if p.is_file() and "scripts" not in str(p.relative_to(PACK)).split("/")[:1]
    )
    # include everything except assets/ descriptors regenerated later? No — registry
    # must cover the whole pack. Build the full list first, write wrappers, then
    # re-hash wrappers in a second pass below.

    # 1. catalog entry
    catalog_path = RECIPES / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    if any(r["id"] == pack_id for r in catalog["recipes"]):
        print("catalog already has inkling-2-mini-a2.5 — updating in place")
        catalog["recipes"] = [r for r in catalog["recipes"] if r["id"] != pack_id]
    catalog["recipes"].append(
        {
            "id": pack_id,
            "method_summary": (
                "Inkling-2-Mini hard32 capture (32 pairs / 64 rows), per-pass "
                "consensus column orthogonalization on attn.wo_ud.weight layers "
                "9-18, alpha 2.5 one-pass edit, BF16 arithmetic, W4A8 NVFP4 "
                "quantization; loop-battery capture receipts and 443-eval "
                "evidence vendored; raw-capture.npz fetch-only."
            ),
            "name": "Inkling-2-Mini DWM alpha 2.5",
            "origin": {
                "commit": hf_rev,
                "github_detected_license": None,
                "license_tag": src.get("license_tag", "other"),
                "platform": "huggingface",
                "repository": hf_repo,
                "url": f"https://huggingface.co/{hf_repo}",
                "vendoring_note": (
                    "Kit vendored from the pinned HF revision via the repo's worked "
                    "example (byte-identical); no redactions needed — all vendored "
                    "files were already sanitised; raw-capture.npz fetch-only; "
                    "weights not redistributed."
                ),
                "visibility_at_import": "public",
            },
            "path": f"recipes/{pack_id}",
            "snapshot_files": None,  # filled by second pass
            "snapshot_identity": None,
            "start": f"recipes/{pack_id}/README.md",
            "verify": ["python3", "scripts/verify_package.py"],
            "version": "1.0.0",
        }
    )
    # keep alphabetical by id like the existing list
    catalog["recipes"] = sorted(catalog["recipes"], key=lambda r: r["id"])
    catalog_path.write_text(json.dumps(catalog, indent=2) + "\n")
    print(f"catalog entry appended ({len(catalog['recipes'])} recipes)")

    # 2. snapshots.lock.json entry
    snapshots_path = RECIPES / "snapshots.lock.json"
    snapshots = json.loads(snapshots_path.read_text())
    if any(r["id"] == pack_id for r in snapshots["recipes"]):
        snapshots["recipes"] = [r for r in snapshots["recipes"] if r["id"] != pack_id]

    def file_entries() -> list[dict]:
        out = []
        for p in sorted(PACK.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(PACK))
            data = p.read_bytes()
            out.append(
                {
                    "path": rel,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        return out

    files = file_entries()
    identity = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode()
    ).hexdigest()

    def finalize() -> None:
        files_now = file_entries()
        identity_now = hashlib.sha256(
            json.dumps(files_now, sort_keys=True).encode()
        ).hexdigest()
        snapshots["recipes"] = [
            r for r in snapshots["recipes"] if r["id"] != pack_id
        ]
        snapshots["recipes"].append(
            {
                "id": pack_id,
                "identity": f"sha256:{identity_now}",
                "origin_commit": hf_rev,
                "path": f"recipes/{pack_id}",
                "files": files_now,
            }
        )
        snapshots["recipes"] = sorted(snapshots["recipes"], key=lambda r: r["id"])
        snapshots_path.write_text(json.dumps(snapshots, indent=2) + "\n")
        # also finalize catalog counts
        catalog2 = json.loads(catalog_path.read_text())
        for r in catalog2["recipes"]:
            if r["id"] == pack_id:
                r["snapshot_files"] = len(files_now)
                r["snapshot_identity"] = f"sha256:{identity_now}"
        catalog_path.write_text(json.dumps(catalog2, indent=2) + "\n")
        print(f"snapshots.lock entry finalized ({len(files_now)} files, identity sha256:{identity_now[:12]}…)")

    # two-pass: registry hashes include the wrappers themselves once written
    finalize()
    print("DONE: catalog.json + snapshots.lock.json updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())