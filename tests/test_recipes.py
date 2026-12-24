"""Tests for unified recipe catalog, lockfile, identity, and package verifier."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import verify_all_recipes  # noqa: E402


def test_verify_all_recipes_strict_passes():
    report = verify_all_recipes.verify_all_recipes(REPO_ROOT, strict=True)
    assert report["ok"] is True, report["errors"]
    assert report["recipes_checked"] == 20
    assert all(r["ok"] and r["verify_returncode"] == 0 for r in report["recipes"])


def test_verify_all_recipes_detects_tamper_and_legacy_rule_on_new_pack(tmp_path):
    pack = tmp_path / "recipes" / "new-synthetic-pack"
    pack.mkdir(parents=True)
    payload = b'{"ok": true}\n'
    (pack / "README.md").write_bytes(payload)
    file_entry = {
        "path": "README.md",
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    # Deliberately use compact JSON (legacy rule) on a brand-new pack id.
    bad_identity = hashlib.sha256(
        json.dumps([file_entry], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (tmp_path / "recipes" / "catalog.json").write_text(
        json.dumps(
            {
                "recipes": [
                    {
                        "id": "new-synthetic-pack",
                        "path": "recipes/new-synthetic-pack",
                        "snapshot_files": 1,
                        "snapshot_identity": f"sha256:{bad_identity}",
                        "verify": [sys.executable, "-c", "print('ok')"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "recipes" / "snapshots.lock.json").write_text(
        json.dumps(
            {
                "recipes": [
                    {
                        "id": "new-synthetic-pack",
                        "path": "recipes/new-synthetic-pack",
                        "identity": f"sha256:{bad_identity}",
                        "files": [file_entry],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    bad_report = verify_all_recipes.verify_all_recipes(tmp_path, strict=True)
    assert bad_report["ok"] is False
    assert any("canonical-sorted-json" in e for e in bad_report["errors"])

    # Switch to canonical identity and confirm PASS.
    good_identity = hashlib.sha256(
        json.dumps([file_entry], sort_keys=True).encode("utf-8")
    ).hexdigest()
    for fname, field in (
        ("catalog.json", "snapshot_identity"),
        ("snapshots.lock.json", "identity"),
    ):
        p = tmp_path / "recipes" / fname
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["recipes"][0][field] = f"sha256:{good_identity}"
        p.write_text(json.dumps(obj), encoding="utf-8")

    ok_report = verify_all_recipes.verify_all_recipes(tmp_path, strict=True)
    assert ok_report["ok"] is True, ok_report["errors"]

    # Extra unlisted file fails --strict.
    (pack / "extra.txt").write_text("stray\n", encoding="utf-8")
    stray_report = verify_all_recipes.verify_all_recipes(tmp_path, strict=True)
    assert stray_report["ok"] is False
    assert any("unlisted files" in e for e in stray_report["errors"])
