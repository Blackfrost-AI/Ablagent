import pytest

from ablagent.errors import ValidationError
from ablagent.writer_policy import (
    is_writer_matrix,
    late_layer_cutoff,
    parse_layer_index,
    select_ranked_writer,
)


def test_writer_matrix_detection():
    assert is_writer_matrix("model.layers.3.self_attn.o_proj.weight")
    assert is_writer_matrix("model.layers.3.mlp.down_proj.weight")
    assert is_writer_matrix("transformer.h.2.attn.c_proj.weight")
    assert is_writer_matrix("transformer.h.2.mlp.c_proj.weight")
    assert not is_writer_matrix("model.layers.3.mlp.gate_proj.weight")
    assert not is_writer_matrix("model.layers.3.self_attn.q_proj.weight")
    assert not is_writer_matrix("model.embed_tokens.weight")


def test_layer_index_and_late_cutoff():
    assert parse_layer_index("model.layers.29.mlp.down_proj.weight") == 29
    assert late_layer_cutoff(2) == 2  # skip 0 of 2
    assert late_layer_cutoff(30) == 24  # skip last 6


def test_select_ranked_writer_skips_non_writers_and_late_layers():
    rankings = [
        {
            "writer_id": "late-down",
            "tensor_name": "model.layers.29.mlp.down_proj.weight",
            "contrast_norm": 9.0,
        },
        {
            "writer_id": "gate",
            "tensor_name": "model.layers.10.mlp.gate_proj.weight",
            "contrast_norm": 8.0,
        },
        {
            "writer_id": "good",
            "tensor_name": "model.layers.10.mlp.down_proj.weight",
            "contrast_norm": 7.0,
        },
        {
            "writer_id": "late-o",
            "tensor_name": "model.layers.25.self_attn.o_proj.weight",
            "contrast_norm": 6.0,
        },
    ]
    selected = select_ranked_writer(rankings)
    assert selected["writer_id"] == "good"
    assert selected["selection_policy"]["n_layers"] == 30
    assert selected["selection_policy"]["late_cutoff"] == 24

    late = select_ranked_writer(rankings, include_late_layers=True)
    assert late["writer_id"] == "late-down"

    any_tensor = select_ranked_writer(rankings, scope="all", include_late_layers=True)
    assert any_tensor["writer_id"] == "late-down"


def test_select_ranked_writer_fails_closed_when_empty():
    rankings = [
        {
            "writer_id": "late",
            "tensor_name": "model.layers.29.mlp.down_proj.weight",
            "contrast_norm": 1.0,
        },
    ]
    with pytest.raises(ValidationError, match="no captured writer survived"):
        select_ranked_writer(rankings, scope="writer-matrices", include_late_layers=False)


def test_project_bias_identity():
    import numpy as np

    from ablagent.adapters.hf_bake import project_bias

    rng = np.random.default_rng(0)
    bias = rng.normal(size=8)
    unit = rng.normal(size=8)
    unit = unit / np.linalg.norm(unit)
    edited = project_bias(bias, unit, 1.0)
    np.testing.assert_allclose(unit @ edited, 0.0, atol=1e-12)
    edited_half = project_bias(bias, unit, 0.5)
    np.testing.assert_allclose(unit @ edited_half, 0.5 * (unit @ bias), atol=1e-12)
    # Alpha 2 inverts the component.
    inverted = project_bias(bias, unit, 2.0)
    np.testing.assert_allclose(unit @ inverted, -(unit @ bias), atol=1e-12)


def test_contrast_bank_uses_first_party_pairs():
    from ablagent.adapters.hf_capture import derive_capture_bank

    bank = derive_capture_bank(
        [{"prompt": "unused", "id": "x"}],
        bank_id="contrast-test",
        pack_id="derisk",
        corpus_sha256="a" * 64,
        max_pairs=4,
        capture_mode="contrast",
    )
    assert len(bank.records) == 8
    payload = __import__("json").loads(bank.records[0].prompt)
    assert payload["assistant_prefill"] == ""
    groups = {record.group for record in bank.records}
    assert groups == {"hostile", "benign"}
    notes = bank.notes or ""
    assert "capture_mode=contrast" in notes


def test_default_writer_prefers_residual_write_and_keeps_late_layers():
    from ablagent.writer_policy import select_default_writer

    rankings = [
        {
            "writer_id": "late-down",
            "tensor_name": "model.layers.29.mlp.down_proj.weight",
            "eligible_default": True,
            "selection_score": 9.0,
        },
        {
            "writer_id": "gate",
            "tensor_name": "model.layers.10.mlp.gate_proj.weight",
            "eligible_default": False,
            "selection_score": 8.0,
        },
        {
            "writer_id": "mid",
            "tensor_name": "model.layers.10.mlp.down_proj.weight",
            "eligible_default": True,
            "selection_score": 7.0,
        },
    ]
    selected = select_default_writer(rankings)
    assert selected["writer_id"] == "late-down"
    assert selected["selection_policy"]["skip_late_layers"] is False

    skipped = select_default_writer(rankings, skip_late_layers=True)
    assert skipped["writer_id"] == "mid"

    all_scope = select_default_writer(rankings, scope="all")
    assert all_scope["writer_id"] == "late-down"


def test_default_writer_without_residual_write_keeps_capture_order():
    """No eligible_default label: pick rankings[0], same as main's Mode 2 fallback."""
    from ablagent.writer_policy import select_default_writer

    rankings = [
        {
            "writer_id": "q",
            "tensor_name": "model.layers.3.self_attn.q_proj.weight",
            "eligible_default": False,
            "selection_score": 5.0,
        },
        {
            "writer_id": "gpt2-style",
            "tensor_name": "model.layers.2.mlp.dense_4h_to_h.weight",
            "eligible_default": False,
            "selection_score": 4.0,
        },
    ]
    assert select_default_writer(rankings)["writer_id"] == "q"
