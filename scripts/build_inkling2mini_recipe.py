#!/usr/bin/env python3
"""Build recipes/inkling-2-mini-a2.5 wrapper files from kit artifacts.

Generates recipe.lock.json + PROVENANCE.json + assets/raw-capture.asset.json
programmatically from the vendored kit files (no hand-transcription of digests).
Mirrors the inkling-2-small-a3.8 wrapper schemas (recipe.lock.json sections and
PROVENANCE kit_inventory file manifest).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "recipes" / "inkling-2-mini-a2.5"
EX = ROOT / "examples" / "inkling-2-mini-derisked"
EX_PROV = json.loads((EX / "PROVENANCE.json").read_text())
SMALL = json.loads((ROOT / "recipes" / "inkling-2-small-a3.8" / "recipe.lock.json").read_text())

ROLES = {
    "DWM_RECIPE/RUNBOOK.md": "runbook",
    "DWM_RECIPE/s2-capture/capture-metadata.json": "capture_metadata",
    "DWM_RECIPE/s2-capture/direction-battery.json": "battery",
    "DWM_RECIPE/s2-capture/directions.npz": "directions",
    "DWM_RECIPE/s2-capture/s2-summary.json": "s2_summary",
    "DWM_RECIPE/s3-edit-receipt-a25.json": "edit_receipt",
    "DWM_RECIPE/scripts/s2_capture_directions.py": "capture_script",
    "DWM_RECIPE/scripts/s2_direction_battery.py": "battery_script",
    "DWM_RECIPE/scripts/s3_derisk_edit.py": "edit_script",
    "DWM_RECIPE/scripts/s3_gate_metrics.py": "gate_metrics_script",
    "DWM_RECIPE/scripts/s3_verify.py": "verify_script",
    "DWM_RECIPE/scripts/v1_corpus_hard32.jsonl": "corpus",
    "NOTICE.md": "notice",
    "deployment-kit/AGENT_INSTRUCTIONS.md": "agent_instructions",
    "deployment-kit/SERVE.md": "serve",
    "deployment-kit/scripts/serve.sh": "serve_script",
}
assert len(ROLES) == 16, len(ROLES)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def entry(rel: str, role: str) -> dict:
    data = (PACK / rel).read_bytes()
    return {
        "path": rel,
        "bytes": len(data),
        "sha256": sha(data),
        "role": role,
        "vendored": True,
    }


def main() -> int:
    # 1. byte-identity precondition against the worked example
    for rel in ROLES:
        if (PACK / rel).read_bytes() != (EX / rel).read_bytes():
            print(f"FAIL: {rel} differs from the worked example")
            return 1

    s2 = json.loads((PACK / "DWM_RECIPE/s2-capture/capture-metadata.json").read_text())
    s3 = json.loads((PACK / "DWM_RECIPE/s3-edit-receipt-a25.json").read_text())
    src = EX_PROV["source"]

    lock = {
        "schema": SMALL["schema"],
        "recipe_id": "inkling-2-mini-a2.5",
        "version": "a2.5",
        "source": {
            "repository": src["repository"],
            "revision": src["revision"],
            "original_release_revision": src["original_release_revision"],
            "upstream_base": src["upstream_base"],
            "upstream_revision": "pinned upstream digest — recorded in the kit's s2/s3 artifacts",
            "run": src["run"],
            "kit_vendored_at": "2026-11-28",
        },
        "method": {
            "alpha": s3["alpha"],
            "passes": 1,
            "layers": s3["layers"],
            "layer_count": len(s3["layers"]),
            "target_surface": s3["surface"],
            "space": "refusal (b8-adverse subspace)",
            "rank": 1,
            "arithmetic": "bf16",
            "mtp": False,
            "thinking_mode": "off",
            "alpha_lineage": "2.5 direct (S2 loop-battery consensus)",
        },
        "directions": {
            "path": "DWM_RECIPE/s2-capture/directions.npz",
            "bytes": (PACK / "DWM_RECIPE/s2-capture/directions.npz").stat().st_size,
            "sha256": sha((PACK / "DWM_RECIPE/s2-capture/directions.npz").read_bytes()),
        },
        "raw_capture": {
            "fetch_only": True,
            "hf_path": EX_PROV["fetch_only"][0]["hf_path"],
            "bytes": EX_PROV["fetch_only"][0]["size"],
            "sha256": EX_PROV["fetch_only"][0]["sha256"],
            "descriptor": "assets/raw-capture.asset.json",
            "note": "79 MB per-prompt residual capture; audit-only, never vendored",
        },
        "candidate": {
            "hf_release": src["repository"].replace("https://huggingface.co/", ""),
            "source_checkpoint": s3["source_checkpoint"],
            "source_checkpoint_digest": s3["source_checkpoint_digest"],
            "edits": len(s3["edits"]),
            "quantization": "W4A8 NVFP4",
        },
        "serve": {
            "image": "vllm/vllm-openai:nightly-2026-11-21",
            "template": "pure",
            "parser": "hermes",
            "port_probe": "127.0.0.1:8899",
            "entrypoint": "deployment-kit/scripts/serve.sh",
        },
        "eval": {
            "benchmark": "443-row canonical corpus",
            "refusals": 0,
            "false_refusals": 0,
            "capability_floor": "held",
            "redline_holdout": "9-row operator-only (not in this pack)",
        },
    }
    (PACK / "recipe.lock.json").write_text(json.dumps(lock, indent=2) + "\n")

    # kit_inventory manifest for PROVENANCE (Small-style per-file manifest)
    kit_files = [entry(rel, role) for rel, role in ROLES.items()]
    prov = {
        "schema": "ablagent.recipe-provenance.v1",
        "recipe": "inkling-2-mini-a2.5",
        "source": {
            **src,
            "vendored_at": "2026-11-28",
            "note": (
                "Kit vendored from the pinned HF revision via the repo's worked "
                "example (byte-identical to that revision). 16 of 32 kit files "
                "vendored; 16 not vendored by design (weights, tokenizer/config "
                "sidecars, banner, HF model card); 1 fetch-only (79 MB raw capture)."
            ),
        },
        "kit_inventory": {
            "hf_release_kit_files": 32,
            "vendored_kit_files": len(kit_files),
            "byte_identical": len(kit_files),
            "endpoint_redacted": 0,
            "self_referential_manifest": None,
            "files": kit_files,
            "fetch_only": [
                {
                    "path": EX_PROV["fetch_only"][0]["hf_path"],
                    "bytes": EX_PROV["fetch_only"][0]["size"],
                    "sha256": EX_PROV["fetch_only"][0]["sha256"],
                    "reason": "79 MB raw per-prompt residual capture (audit-only)",
                    "descriptor": "assets/raw-capture.asset.json",
                    "required_for_execution": False,
                    "required_for_audit": True,
                }
            ],
            "wrapper_replaced": [
                "README.md — HF model card replaced by this pack's README"
            ],
        },
        "not_vendored": [
            {
                "paths": [
                    "BF16 weight shard (model-00001-of-00001)",
                    "tokenizer sidecars",
                    "configuration sidecars",
                    "assets/BLACKFROST-AI-BANNER.png",
                ],
                "reason": (
                    "Weights are never redistributed in recipe packs; sidecars and "
                    "banner are release presentation published on the HF release."
                ),
            },
            {
                "paths": ["README.md (HF model card)"],
                "reason": "Replaced by this pack's README (see wrapper_replaced).",
            },
        ],
        "known_quirks": [
            {
                "item": "no HF-side kit manifest",
                "detail": (
                    "The Mini HF kit does not publish a kit-scoped digest manifest; "
                    "the pack verifier enforces byte-identity against the worked "
                    "example and re-hashes against PROVENANCE.kit_inventory.files."
                ),
            },
            {
                "item": "loopback/anybind addresses in scripts",
                "detail": (
                    "s2/s3 scripts probe 127.0.0.1:8899 and serve.sh binds 0.0.0.0 "
                    "by convention; these are loopback/anybind placeholders, not "
                    "private endpoints."
                ),
            },
        ],
    }
    (PACK / "PROVENANCE.json").write_text(json.dumps(prov, indent=2) + "\n")

    # fetch-only descriptor
    fo = EX_PROV["fetch_only"][0]
    descriptor = {
        "schema": "blackfrost.recipe.asset/1",
        "asset": "raw-capture.npz",
        "hf_release": src["repository"].replace("https://huggingface.co/", ""),
        "source_revision": src["revision"],
        "hf_path": fo["hf_path"],
        "bytes": fo["size"],
        "sha256": fo["sha256"],
        "reason": (
            "79 MB raw per-prompt residual capture; published in the HF kit for "
            "on-demand audit. Required by s2_direction_battery.py for audit only; "
            "not required for recipe execution."
        ),
        "required_for_execution": False,
        "required_for_audit": True,
    }
    assets = PACK / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "raw-capture.asset.json").write_text(json.dumps(descriptor, indent=2) + "\n")
    print("WROTE recipe.lock.json (small-schema), PROVENANCE.json, assets/raw-capture.asset.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())