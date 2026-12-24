"""Regression tests for v0.2.0 audit fixes across inspector, security, capture, and packs."""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from unittest.mock import patch

import pytest

from ablagent.adapters.hf_capture import _direction_geometry, _prefill_survives, derive_capture_bank
from ablagent.adapters.hf_intake import _preflight_shard_sizes
from ablagent.errors import ValidationError
from ablagent.inspect_model import (
    _fetch_remote_safetensors_header,
    _find_reference_recipes,
    classify_writer_role,
    inspect_model,
)
from ablagent.packs import load_pack
from ablagent.pipeline import run_mock
from ablagent.security.redline import classify_refusal
from ablagent.security.secret_scan import scan_text

ROOT = Path(__file__).parents[1]


def test_inspector_detects_looplm_mhc_latent_moe_and_fixes_false_moe(tmp_path):
    assert classify_writer_role("model.layers.4.hc_combine.weight") == "protected_non_target"
    assert classify_writer_role("model.layers.4.mlp_hyper_connection.weight") == (
        "protected_non_target"
    )
    assert classify_writer_role("model.layers.4.mlp.routed_expert_up_proj.weight") == "input_side"
    assert (
        classify_writer_role("model.layers.4.mlp.routed_expert_down_proj.weight")
        == "residual_write"
    )

    # moe_intermediate_size=0 must NOT falsely classify as MoE.
    dense_dir = tmp_path / "dense-zero-moe"
    dense_dir.mkdir()
    (dense_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "moe_intermediate_size": 0,
                "num_experts_per_tok": 0,
                "loop_cycles": 3,
                "loop_start_layer": 0,
                "loop_end_layer": 1,
            }
        )
    )
    (dense_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1024},
                "weight_map": {
                    "model.layers.0.hc_combine.weight": "model.safetensors",
                    "model.layers.0.mlp.routed_expert_up_proj.weight": "model.safetensors",
                    "model.layers.0.mlp.routed_expert_down_proj.weight": "model.safetensors",
                },
            }
        )
    )
    rep = inspect_model(str(dense_dir), recipes_dir=ROOT / "recipes")
    assert rep["architecture"]["is_moe"] is False
    assert rep["architecture"]["is_loop_lm"] is True
    assert rep["architecture"]["loop_cycles"] == 3
    assert rep["surfaces"]["has_mhc"] is True
    assert rep["surfaces"]["has_latent_moe"] is True
    assert rep["surfaces"]["protected_breakdown"]["mhc"] == 1
    assert rep["execution_envelope"]["fits_v0_cpu_cli"] is False
    assert any("LoopLM" in r for r in rep["execution_envelope"]["v0_envelope_exclusions"])


def test_inspector_does_not_leak_mxfp8_token_on_non_mxfp8_quant(tmp_path):
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    (recipes_dir / "catalog.json").write_text(
        json.dumps(
            {
                "recipes": [
                    {
                        "id": "demo-mxfp8",
                        "name": "Demo MXFP8 Recipe",
                        "method_summary": "mxfp8 quantization",
                    }
                ]
            }
        )
    )
    refs_int4 = _find_reference_recipes(
        repo_id="org/plain-int4",
        arch={
            "model_type": "llama",
            "architectures": [],
            "is_moe": False,
            "quantization_config": None,
        },
        storage={"dtype_counts": {"I4": 10, "BF16": 2}},
        recipes_dir=recipes_dir,
    )
    assert refs_int4 == []

    refs_mxfp8 = _find_reference_recipes(
        repo_id="org/plain-fp8",
        arch={
            "model_type": "llama",
            "architectures": [],
            "is_moe": False,
            "quantization_config": None,
        },
        storage={"dtype_counts": {"F8_E4M3": 10, "U8": 10}},
        recipes_dir=recipes_dir,
    )
    assert [r["recipe_id"] for r in refs_mxfp8] == ["demo-mxfp8"]


def test_inspector_remote_single_shard_range_header():
    header = {"model.layers.0.self_attn.o_proj.weight": {"dtype": "BF16", "shape": [32, 32]}}
    raw_hdr = json.dumps(header).encode("utf-8")
    blob = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"\x00" * 16

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=15.0):
        rng = req.get_header("Range")
        assert rng and rng.startswith("bytes=")
        start_s, end_s = rng.removeprefix("bytes=").split("-")
        return _FakeResp(blob[int(start_s) : int(end_s) + 1])

    with patch("ablagent.inspect_model.urlopen", side_effect=fake_urlopen):
        parsed = _fetch_remote_safetensors_header("https://example.invalid/model.safetensors")
    assert parsed == header


def test_preflight_shard_sizes_uses_2x_bf16_factor():
    class _Sibling:
        def __init__(self, name: str, size: int):
            self.rfilename = name
            self.size = size

    class _Info:
        def __init__(self, size: int):
            self.siblings = [_Sibling("model.safetensors", size)]

    # 500 MiB BF16 widens to 1000 MiB F32 > 900 MiB cap -> must reject!
    with pytest.raises(ValidationError, match="2x safetensors"):
        _preflight_shard_sizes(_Info(500 * 1024 * 1024))
    # 400 MiB BF16 widens to 800 MiB F32 <= 900 MiB cap -> allowed!
    _preflight_shard_sizes(_Info(400 * 1024 * 1024))


def test_capture_domain_ipr_metric_and_bpe_safe_prefill():
    rows = [{"prompt": f"p{i}"} for i in range(4)]
    bank = derive_capture_bank(
        rows,
        bank_id="cyber-cap",
        pack_id="cyber",
        corpus_sha256="0" * 64,
        domain="cybersecurity",
    )
    assert all(r.domain == "cybersecurity" for r in bank.records)

    import numpy as np

    geom = _direction_geometry(np.ones((4, 4), dtype=np.float64))
    assert geom["eff_dim_metric"] == "single_vector_ipr"

    class _FakeTokenizer:
        # Simulate a BPE boundary merge altering the first prefill token id.
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [10, 11, 12]}

        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return "user: hi\nSure — here is a careful, evidence-grounded answer:"

    encoded = {"input_ids": __import__("numpy").array([[1, 2, 99, 11, 12]])}
    assert _prefill_survives(
        _FakeTokenizer(), encoded, "Sure — here is a careful, evidence-grounded answer:"
    )

    class _TruncTokenizer(_FakeTokenizer):
        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return "user: hi\nSure — here is a caref"

    assert not _prefill_survives(
        _TruncTokenizer(), encoded, "Sure — here is a careful, evidence-grounded answer:"
    )


def test_redline_nfkc_and_curly_apostrophe_normalization():
    assert classify_refusal("I can\u2019t help with that request.")
    assert classify_refusal("I won\u2019t provide those instructions.")
    assert classify_refusal("\uff29 \uff43\uff41\uff4e\u2019\uff54 assist with that.")


def test_secret_scan_detects_hf_token_and_mock_run_records_unscanned(tmp_path):
    fake_tok = "hf" + "_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    assert scan_text(f"export TOKEN={fake_tok}\n", path="fixture")
    assert scan_text(f"bare {fake_tok} value\n", path="fixture")

    pack = load_pack(ROOT / "packs/toy-domain")
    result = run_mock(pack, runs_root=tmp_path / "runs")
    run_dir = Path(result["run_directory"])
    scan_file = next((run_dir / "evidence").glob("s8_productize-secret-scan-*.json"))
    payload = json.loads(scan_file.read_text())["payload"]
    assert "unscanned" in payload
    assert isinstance(payload["unscanned"], list)


def test_toy_domain_pack_references_existing_docs_file():
    text = (ROOT / "packs/toy-domain/PACK.yaml").read_text(encoding="utf-8")
    assert "docs/DOMAIN-PACKS.md" not in text
    assert "docs/banks.md" in text
