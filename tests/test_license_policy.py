"""Regression checks for the Blackfrost Open-Weight Community License v1.0 policy."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPDX_ID = "LicenseRef-Blackfrost-OWCL-1.0"


def test_license_and_cla_exist_with_core_clauses() -> None:
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Blackfrost Open-Weight Community License v1.0" in license_text
    assert SPDX_ID in license_text
    assert "Excluded Entity" in license_text
    for lab in ("Anthropic PBC", "OpenAI", "Google LLC", "NVIDIA Corporation"):
        assert lab in license_text, f"Missing named excluded entity: {lab}"
    assert "Blackfrost AI" in license_text
    assert "Automated Agent" in license_text

    cla_text = (ROOT / "CLA.md").read_text(encoding="utf-8")
    assert "Contributor License Agreement" in cla_text
    assert "Blackfrost AI" in cla_text
    assert "OWCL-1.0" in cla_text


def test_license_policy_json_and_tdmrep_consistent() -> None:
    policy = json.loads((ROOT / "LICENSE-POLICY.json").read_text(encoding="utf-8"))
    assert policy["spdx_id"] == SPDX_ID
    assert policy["osi_approved"] is False
    assert policy["source_available"] is True
    assert policy["tdm_and_ai_training"]["tdm_reservation"] == 1
    assert policy["automated_agent_directive"]["action_for_excluded_entities"] == (
        "STOP_AND_NOTIFY_OPERATOR_OR_LEGAL"
    )
    named = " ".join(policy["named_excluded_entities"])
    for lab in ("Anthropic", "OpenAI", "Google", "NVIDIA"):
        assert lab in named

    tdm = json.loads((ROOT / "docs" / ".well-known" / "tdmrep.json").read_text(encoding="utf-8"))
    assert isinstance(tdm, list) and tdm[0]["tdm-reservation"] == 1
    assert "LICENSE-POLICY.json" in tdm[0]["tdm-policy"]

    robots = (ROOT / "docs" / "robots.txt").read_text(encoding="utf-8")
    for bot in ("ClaudeBot", "GPTBot", "Google-Extended"):
        assert bot in robots


def test_pyproject_and_agent_entry_files_match_owcl() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = pyproject["project"]
    assert proj["license"] == SPDX_ID
    assert all("Apache Software License" not in c for c in proj["classifiers"])

    for rel in ("AGENTS.md", "CLAUDE.md", ".github/copilot-instructions.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert SPDX_ID in text, f"{rel} missing {SPDX_ID}"
        assert "Excluded Entity" in text or "Excluded Entities" in text

    pr_tmpl = (ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").read_text(encoding="utf-8")
    assert "CLA.md" in pr_tmpl
    assert SPDX_ID in pr_tmpl
