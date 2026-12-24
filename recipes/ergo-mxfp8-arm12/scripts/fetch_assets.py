#!/usr/bin/env python3
"""Fetch and SHA-256-verify the two fetch-only S2 assets for ergo-mxfp8-arm12.

Requires approved Hugging Face access (e.g. `huggingface-cli login` or HF_TOKEN)
to the manually gated `Blackfrost-Research/Ergo-DERISKED-MXFP8` repository.
Users without gated HF access can reproduce both arrays from scratch via Path A
in RUNBOOK.md using ungated `Amazon-FMR/Ergo-mxfp8`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
ASSET_DESCRIPTORS = [
    PACK / "assets" / "ergo-mxfp8-s2-bank-clean.asset.json",
    PACK / "assets" / "s2-boundary-attn-raw.asset.json",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download and SHA-256-verify fetch-only S2 assets for ergo-mxfp8-arm12."
    )
    ap.add_argument(
        "--dest",
        type=Path,
        required=True,
        help="Destination directory outside this immutable recipe pack.",
    )
    args = ap.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "ERROR: install huggingface_hub (`pip install huggingface-hub`) first.", file=sys.stderr
        )
        return 1

    dest = args.dest.resolve()
    if PACK.resolve() in (dest, *dest.parents):
        print(
            f"REFUSE: --dest ({dest}) must be outside the immutable recipe pack ({PACK}).",
            file=sys.stderr,
        )
        return 2
    dest.mkdir(parents=True, exist_ok=True)

    for desc_path in ASSET_DESCRIPTORS:
        desc = json.loads(desc_path.read_text())
        repo = desc["hf_release"]
        rev = desc["source_revision"]
        hf_path = desc["hf_path"]
        expected_sha = desc["sha256"]
        expected_bytes = desc["bytes"]
        out_path = dest / desc["asset"]

        if out_path.is_file():
            if out_path.stat().st_size == expected_bytes and sha256_file(out_path) == expected_sha:
                print(f"[ok] already verified: {out_path}")
                continue
            print(f"[warn] existing file digest mismatch; re-fetching {out_path}")

        print(f"[fetch] {repo}@{rev[:8]}:{hf_path} ({expected_bytes:,} B) ...")
        cached = Path(hf_hub_download(repo_id=repo, filename=hf_path, revision=rev))
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        shutil.copyfile(cached, tmp_path)
        got_bytes = tmp_path.stat().st_size
        got_sha = sha256_file(tmp_path)
        if got_bytes != expected_bytes or got_sha != expected_sha:
            tmp_path.unlink(missing_ok=True)
            print(
                f"VERIFY FAIL for {desc['asset']}: "
                f"bytes {got_bytes} != {expected_bytes} or sha256 {got_sha} != {expected_sha}",
                file=sys.stderr,
            )
            return 2
        tmp_path.replace(out_path)
        print(f"[ok] verified {out_path} (sha256:{got_sha[:16]}...)")

    print("FETCH OK: all ergo-mxfp8-arm12 direction assets downloaded and SHA-256 verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
