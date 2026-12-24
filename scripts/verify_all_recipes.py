#!/usr/bin/env python3
"""Verify every recipe pack in recipes/catalog.json and recipes/snapshots.lock.json.

Read-only offline verifier: validates catalog/lock parity, confined paths,
per-file byte sizes and SHA-256 digests, snapshot identity (supporting the
three historical identity conventions for pinned legacy packs and enforcing
canonical json.dumps(files, sort_keys=True) for new packs), and executes each
pack's configured verify command without writing bytecode into recipes/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Historical identity rules pinned to the legacy packs originally imported
# under those conventions. Any new pack must use the canonical rule:
#   sha256(json.dumps(files, sort_keys=True).encode("utf-8"))
LEGACY_COMPACT_JSON_IDS = frozenset(
    {
        "glm-5.3-bf16-a2.2",
        "glm-5.3-flash-a2.8",
        "inkling-2-small-a3.8",
        "qwen-9b-class",
        "qwen3.6-35b-a3b",
    }
)
LEGACY_NUL_BYTES_IDS = frozenset(
    {
        "qwen3.8-2.4t-a95b",
        "qwen3.8-27b",
        "qwen3.8-flash-next",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _confined(base: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
        raise ValueError(f"invalid relative path: {rel!r}")
    resolved = (base / rel).resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"path escapes root: {rel!r}")
    return resolved


def _compute_identity(pack_id: str, pack_dir: Path, files: list[dict]) -> tuple[str, str]:
    if pack_id in LEGACY_COMPACT_JSON_IDS:
        digest = hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return f"sha256:{digest}", "legacy-compact-json"
    if pack_id in LEGACY_NUL_BYTES_IDS:
        h = hashlib.sha256()
        for p in sorted(pack_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(pack_dir).as_posix()
            if rel == "recipe.lock.json":
                continue
            h.update(rel.encode("utf-8") + b"\0" + p.read_bytes())
        return f"sha256:{h.hexdigest()}", "legacy-nul-bytes"
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    return f"sha256:{digest}", "canonical-sorted-json"


def _resolve_verify_command(
    verify: list[str], repo_root: Path, pack_dir: Path
) -> tuple[list[str], Path]:
    if (
        not isinstance(verify, list)
        or not verify
        or not all(isinstance(x, str) and x for x in verify)
    ):
        raise ValueError(f"invalid verify command: {verify!r}")
    cmd = list(verify)
    if cmd[0] in {"python3", "python"}:
        cmd[0] = sys.executable
    cwd = repo_root if any(arg.startswith("recipes/") for arg in cmd[1:]) else pack_dir
    return cmd, cwd


def verify_all_recipes(root: Path = ROOT, *, strict: bool = False) -> dict:
    """Verify catalog, lockfile, digests, identities, and verify scripts."""
    recipes_root = root / "recipes"
    catalog = json.loads((recipes_root / "catalog.json").read_text(encoding="utf-8"))
    lock = json.loads((recipes_root / "snapshots.lock.json").read_text(encoding="utf-8"))

    cat_map: dict[str, dict] = {}
    errors: list[str] = []
    for entry in catalog.get("recipes", []):
        rid = entry.get("id")
        if not isinstance(rid, str) or not rid or rid in cat_map:
            errors.append(f"invalid or duplicate catalog recipe id: {rid!r}")
            continue
        cat_map[rid] = entry

    lock_map: dict[str, dict] = {}
    for entry in lock.get("recipes", []):
        rid = entry.get("id")
        if not isinstance(rid, str) or not rid or rid in lock_map:
            errors.append(f"invalid or duplicate lock recipe id: {rid!r}")
            continue
        lock_map[rid] = entry

    missing_in_lock = sorted(set(cat_map) - set(lock_map))
    if missing_in_lock:
        errors.append(f"catalog entries missing from snapshots.lock.json: {missing_in_lock}")
    extra_in_lock = sorted(set(lock_map) - set(cat_map))
    if strict and extra_in_lock:
        errors.append(f"snapshots.lock.json entries missing from catalog.json: {extra_in_lock}")

    if strict:
        disk_dirs = sorted(
            p.name for p in recipes_root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        extra_dirs = sorted(set(disk_dirs) - set(cat_map))
        if extra_dirs:
            errors.append(f"unregistered directories under recipes/: {extra_dirs}")

    results: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="ablagent-pycache-") as pycache_dir:
        run_env = os.environ.copy()
        run_env["PYTHONDONTWRITEBYTECODE"] = "1"
        run_env["PYTHONPYCACHEPREFIX"] = pycache_dir

        for rid in sorted(cat_map):
            cat_entry = cat_map[rid]
            lock_entry = lock_map.get(rid)
            pack_errors: list[str] = []
            pack_rel = cat_entry.get("path") or (lock_entry.get("path") if lock_entry else None)
            if not pack_rel:
                pack_errors.append(f"{rid}: missing pack path")
                results.append(
                    {"id": rid, "ok": False, "errors": pack_errors, "verify_returncode": None}
                )
                errors.extend(pack_errors)
                continue
            try:
                pack_dir = _confined(root, pack_rel)
            except ValueError as exc:
                pack_errors.append(f"{rid}: {exc}")
                results.append(
                    {"id": rid, "ok": False, "errors": pack_errors, "verify_returncode": None}
                )
                errors.extend(pack_errors)
                continue
            if not pack_dir.is_dir():
                pack_errors.append(f"{rid}: pack directory missing: {pack_rel}")
                results.append(
                    {"id": rid, "ok": False, "errors": pack_errors, "verify_returncode": None}
                )
                errors.extend(pack_errors)
                continue

            identity_mode = None
            checked_files = 0
            if lock_entry is not None:
                if lock_entry.get("path") != pack_rel:
                    pack_errors.append(
                        f"{rid}: path mismatch catalog={pack_rel!r} lock={lock_entry.get('path')!r}"
                    )
                files = lock_entry.get("files", [])
                if not isinstance(files, list) or not files:
                    pack_errors.append(f"{rid}: empty or invalid lock files list")
                else:
                    if cat_entry.get("snapshot_files") != len(files):
                        pack_errors.append(
                            f"{rid}: snapshot_files mismatch "
                            f"catalog={cat_entry.get('snapshot_files')} lock={len(files)}"
                        )
                    locked_paths: set[str] = set()
                    for fmeta in files:
                        rel = fmeta.get("path")
                        if not isinstance(rel, str) or rel in locked_paths:
                            pack_errors.append(f"{rid}: invalid or duplicate locked path {rel!r}")
                            continue
                        locked_paths.add(rel)
                        try:
                            fpath = _confined(pack_dir, rel)
                        except ValueError as exc:
                            pack_errors.append(f"{rid}: {exc}")
                            continue
                        if not fpath.is_file():
                            pack_errors.append(f"{rid}: missing locked file {rel}")
                            continue
                        size = fpath.stat().st_size
                        if size != fmeta.get("bytes"):
                            pack_errors.append(
                                f"{rid}: byte size mismatch {rel}: "
                                f"disk={size} lock={fmeta.get('bytes')}"
                            )
                        digest = _sha256_file(fpath)
                        if digest != fmeta.get("sha256"):
                            pack_errors.append(
                                f"{rid}: sha256 mismatch {rel}: "
                                f"disk={digest} lock={fmeta.get('sha256')}"
                            )
                        checked_files += 1
                    if strict:
                        disk_files = {
                            p.relative_to(pack_dir).as_posix()
                            for p in pack_dir.rglob("*")
                            if p.is_file() and "__pycache__" not in p.parts
                        }
                        extra_files = sorted(disk_files - locked_paths)
                        if extra_files:
                            pack_errors.append(f"{rid}: unlisted files on disk: {extra_files}")
                    computed_id, identity_mode = _compute_identity(rid, pack_dir, files)
                    lock_id = lock_entry.get("identity")
                    cat_id = cat_entry.get("snapshot_identity")
                    if cat_id != lock_id:
                        pack_errors.append(
                            f"{rid}: catalog snapshot_identity {cat_id!r} != lock {lock_id!r}"
                        )
                    if computed_id != lock_id:
                        pack_errors.append(
                            f"{rid}: computed identity ({identity_mode}) "
                            f"{computed_id!r} != lock {lock_id!r}"
                        )

            verify_rc = None
            verify_cmd = cat_entry.get("verify")
            if verify_cmd is not None:
                try:
                    cmd, cwd = _resolve_verify_command(verify_cmd, root, pack_dir)
                    proc = subprocess.run(
                        cmd,
                        cwd=cwd,
                        env=run_env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                    verify_rc = proc.returncode
                    if proc.returncode != 0:
                        detail = (proc.stderr or proc.stdout).strip().splitlines()
                        hint = detail[0][:160] if detail else "no output"
                        pack_errors.append(
                            f"{rid}: verify command exited {proc.returncode}: {hint}"
                        )
                except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                    pack_errors.append(f"{rid}: verify command failed: {exc}")
            elif strict:
                pack_errors.append(f"{rid}: missing verify command in catalog")

            results.append(
                {
                    "id": rid,
                    "ok": not pack_errors,
                    "files_checked": checked_files,
                    "identity_mode": identity_mode,
                    "verify_returncode": verify_rc,
                    "errors": pack_errors,
                }
            )
            errors.extend(pack_errors)

    return {
        "ok": not errors,
        "strict": strict,
        "recipes_checked": len(results),
        "recipes": results,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT, help="repository root directory")
    ap.add_argument("--strict", action="store_true", help="enforce no extra dirs/files/lock rows")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    args = ap.parse_args()
    report = verify_all_recipes(args.root.resolve(), strict=args.strict)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif report["ok"]:
        print(f"RECIPES VERIFY: PASS — {report['recipes_checked']} packs verified")
        for r in report["recipes"]:
            print(
                f"  [ok] {r['id']} ({r['files_checked']} files, "
                f"mode={r['identity_mode']}, verify_rc={r['verify_returncode']})"
            )
    else:
        print("RECIPES VERIFY: FAIL", file=sys.stderr)
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
