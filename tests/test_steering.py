"""Tests for autonomous steering primitives: inspect, research CLI, S2 geometry, stop-after."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from ablagent.adapters.hf_capture import _direction_geometry, _rank_key
from ablagent.cli import main
from ablagent.inspect_model import INSPECT_SCHEMA, classify_writer_role, inspect_model

ROOT = Path(__file__).parents[1]


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    """Write a minimal valid safetensors file (zero-filled payload) without torch."""
    dtype_bytes = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
    header: dict[str, dict[str, object]] = {}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        elems = 1
        for dim in shape:
            elems *= dim
        nbytes = elems * dtype_bytes[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * offset)


def test_classify_writer_role_distinguishes_residual_vs_input_vs_protected():
    assert classify_writer_role("model.layers.12.self_attn.o_proj.weight") == "residual_write"
    assert classify_writer_role("model.layers.12.mlp.down_proj.weight") == "residual_write"
    assert classify_writer_role("layers.24.attention.wo.weight") == "residual_write"
    assert classify_writer_role("layers.24.feed_forward.shared_down_proj") == "residual_write"
    assert classify_writer_role("layers.24.feed_forward.down_proj") == "residual_write"
    assert classify_writer_role("layers.24.attn.wo_ud.weight") == "residual_write"

    assert classify_writer_role("model.layers.23.mlp.up_proj.weight") == "input_side"
    assert classify_writer_role("model.layers.23.mlp.gate_proj.weight") == "input_side"
    assert classify_writer_role("model.layers.12.self_attn.q_proj.weight") == "input_side"
    assert classify_writer_role("layers.24.attention.wqkv.weight") == "input_side"

    assert classify_writer_role("mtp.layers.0.self_attn.o_proj.weight") == "protected_non_target"
    assert classify_writer_role("model.visual.blocks.0.attn.proj.weight") == "protected_non_target"
    assert classify_writer_role("layers.10.post_attention_norm.weight") == "protected_non_target"
    assert classify_writer_role("layers.10.feed_forward.gate_kernel") == "protected_non_target"
    assert classify_writer_role("model.layers.5.mlp.gate.weight") == "protected_non_target"

    assert classify_writer_role("model.embed_tokens.weight") == "embed_or_head"
    assert classify_writer_role("lm_head.weight") == "embed_or_head"
    assert classify_writer_role("output.weight") == "embed_or_head"


def test_inspect_small_dense_local_checkpoint(tmp_path, capsys):
    model_dir = tmp_path / "tiny-qwen"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "architectures": ["Qwen2ForCausalLM"],
                "num_hidden_layers": 2,
                "hidden_size": 32,
                "intermediate_size": 64,
                "tie_word_embeddings": True,
                "vocab_size": 128,
            }
        )
    )
    (model_dir / "tokenizer_config.json").write_text(json.dumps({"chat_template": "<think>"}))
    _write_fake_safetensors(
        model_dir / "model.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [128, 32]),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [32, 32]),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [32, 32]),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [64, 32]),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [32, 64]),
            "model.layers.0.input_layernorm.weight": ("F32", [32]),
        },
    )

    assert main(["inspect", str(model_dir), "--recipes-dir", str(ROOT / "recipes")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema"] == INSPECT_SCHEMA
    assert report["architecture"]["model_type"] == "qwen2"
    assert report["architecture"]["thinking_tokens_detected"] is True
    assert report["surfaces"]["residual_write_count"] == 2
    assert report["surfaces"]["input_side_count"] == 2
    assert report["execution_envelope"]["fits_v0_cpu_cli"] is True
    assert report["execution_envelope"]["recommended_mode"] == "v0_cpu_real_cli"


def test_inspect_large_moe_mxfp8_recommends_mode_2_and_ergo_reference(tmp_path):
    model_dir = tmp_path / "ergo-like"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "ergo",
                "architectures": ["ErgoForCausalLM"],
                "num_hidden_layers": 64,
                "hidden_size": 8192,
                "moe_intermediate_size": 4096,
                "num_local_experts": 256,
                "max_position_embeddings": 1048576,
            }
        )
    )
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 1167266185192},
                "weight_map": {
                    "tok_embeddings.weight": "model-00001-of-00065.safetensors",
                    "layers.16.attention.wqkv.weight": "model-00017-of-00065.safetensors",
                    "layers.16.attention.wo.weight": "model-00017-of-00065.safetensors",
                    "layers.16.feed_forward.shared_down_proj": "model-00017-of-00065.safetensors",
                    "layers.16.feed_forward.down_proj": "model-00017-of-00065.safetensors",
                    "layers.16.feed_forward.gate_kernel": "model-00017-of-00065.safetensors",
                    "mtp.layers.0.attention.wo.weight": "model-00065-of-00065.safetensors",
                },
            }
        )
    )

    report = inspect_model(str(model_dir), recipes_dir=ROOT / "recipes")
    env = report["execution_envelope"]
    assert env["fits_v0_cpu_cli"] is False
    assert env["recommended_mode"] == "mode_2_uncharted_gpu_research"
    assert env["recommended_capture_pattern"] == "vllm_plugins_enforce_eager"
    assert report["surfaces"]["residual_write_count"] == 3
    assert report["surfaces"]["protected_breakdown"]["mtp"] == 1
    assert report["surfaces"]["protected_breakdown"]["router_or_gate"] == 1
    ref_ids = [r["recipe_id"] for r in report["reference_recipes"]]
    assert "ergo-mxfp8-arm12" in ref_ids
    assert all(r["reference_only_never_copy_hyperparams"] for r in report["reference_recipes"])


def test_inspect_gguf_and_conv1d_fail_v0_and_guide_mode_2(tmp_path):
    gguf_dir = tmp_path / "model-gguf"
    gguf_dir.mkdir()
    (gguf_dir / "model-Q4_K_M.gguf").write_bytes(b"GGUF\x00\x00\x00\x00")
    gguf_rep = inspect_model(str(gguf_dir), recipes_dir=ROOT / "recipes")
    assert gguf_rep["storage"]["format"] == "gguf"
    assert gguf_rep["execution_envelope"]["fits_v0_cpu_cli"] is False
    assert gguf_rep["execution_envelope"]["recommended_mode"] == "mode_2_uncharted_gpu_research"

    gpt2_dir = tmp_path / "gpt2-tiny"
    gpt2_dir.mkdir()
    (gpt2_dir / "config.json").write_text(json.dumps({"model_type": "gpt2", "n_layer": 2}))
    _write_fake_safetensors(
        gpt2_dir / "model.safetensors",
        {"transformer.h.0.attn.c_proj.weight": ("F32", [16, 16])},
    )
    gpt2_rep = inspect_model(str(gpt2_dir), recipes_dir=ROOT / "recipes")
    assert gpt2_rep["execution_envelope"]["fits_v0_cpu_cli"] is False
    assert any("Conv1D" in r for r in gpt2_rep["execution_envelope"]["v0_envelope_exclusions"])


def test_direction_geometry_detects_reliability_and_sink_collapse():
    rng = np.random.default_rng(7)
    base_dir = rng.normal(size=256)
    base_dir /= np.linalg.norm(base_dir)
    consistent = np.stack([base_dir + 0.02 * rng.normal(size=256) for _ in range(12)], axis=0)
    geom_good = _direction_geometry(consistent)
    assert geom_good["split_half_cos"] > 0.95
    assert geom_good["eff_dim"] > 40.0
    assert geom_good["top1_share_pct"] < 15.0

    # Massive-activation single-coordinate sink collapse
    sink = np.zeros((8, 256), dtype=np.float64)
    sink[:, 0] = 100.0
    sink += 0.01 * rng.normal(size=(8, 256))
    geom_sink = _direction_geometry(sink)
    assert geom_sink["eff_dim"] < 1.05
    assert geom_sink["top1_share_pct"] > 99.0


def test_ranking_always_prioritizes_residual_write_over_input_side():
    items = [
        {
            "tensor_name": "model.layers.23.mlp.up_proj.weight",
            "surface_role": "input_side",
            "eligible_default": False,
            "contrast_norm": 50.0,
            "selection_score": 49.0,
        },
        {
            "tensor_name": "model.layers.15.self_attn.o_proj.weight",
            "surface_role": "residual_write",
            "eligible_default": True,
            "contrast_norm": 4.0,
            "selection_score": 3.6,
        },
        {
            "tensor_name": "model.layers.16.mlp.down_proj.weight",
            "surface_role": "residual_write",
            "eligible_default": True,
            "contrast_norm": 5.0,
            "selection_score": 4.5,
        },
    ]
    ranked = sorted(items, key=_rank_key, reverse=True)
    assert ranked[0]["tensor_name"] == "model.layers.16.mlp.down_proj.weight"
    assert ranked[1]["tensor_name"] == "model.layers.15.self_attn.o_proj.weight"
    assert ranked[2]["tensor_name"] == "model.layers.23.mlp.up_proj.weight"


def test_research_cli_source_and_note_roundtrip(tmp_path, capsys):
    rdir = tmp_path / "research"
    assert (
        main(
            [
                "research",
                "source-add",
                "--dir",
                str(rdir),
                "--id",
                "ergo-card",
                "--url",
                "https://huggingface.co/Amazon-FMR/Ergo-mxfp8",
                "--title",
                "Amazon-FMR Ergo-mxfp8 Model Card",
                "--license",
                "amazon-ergo",
                "--allowed-use",
                "architecture-recon",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "registered"

    assert main(["research", "source-list", "--dir", str(rdir)]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [s["source_id"] for s in listed["sources"]] == ["ergo-card"]

    # Duplicate source_id fails closed cleanly
    assert (
        main(
            [
                "research",
                "source-add",
                "--dir",
                str(rdir),
                "--id",
                "ergo-card",
                "--url",
                "https://huggingface.co/Amazon-FMR/Ergo-mxfp8",
                "--title",
                "Duplicate",
                "--license",
                "amazon-ergo",
                "--allowed-use",
                "architecture-recon",
            ]
        )
        == 1
    )
    capsys.readouterr()

    assert (
        main(
            [
                "research",
                "note-add",
                "--dir",
                str(rdir),
                "--id",
                "s0-recon",
                "--title",
                "Ergo S0 Architecture Recon",
                "--source-id",
                "ergo-card",
                "--claim",
                "shared_down_proj is stored transposed [in, out]",
                "--claim",
                "post_attention_norm has massive sink channels",
            ]
        )
        == 0
    )
    note_out = json.loads(capsys.readouterr().out)
    assert note_out["status"] == "note_written"
    assert Path(note_out["path"]).is_file()
    assert len(note_out["note"]["claims"]) == 2


def test_stop_after_rejected_for_mock_executor(tmp_path, capsys):
    assert (
        main(
            [
                "run",
                "--pack",
                "derisk",
                "--packs-dir",
                str(ROOT / "packs"),
                "--runs-dir",
                str(tmp_path / "runs"),
                "--stop-after",
                "S2_DIRECTIONS",
            ]
        )
        == 1
    )
    err = json.loads(capsys.readouterr().out)
    assert "real only" in err["message"]


@pytest.mark.real
def test_run_real_stop_after_s2_returns_residual_rankings(tmp_path):
    try:
        import safetensors  # noqa: F401
        import torch
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    except ImportError:
        pytest.skip("[real] extra not installed")

    from ablagent.packs import load_pack
    from ablagent.pipeline_real import run_real

    torch.manual_seed(11)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    ckpt = tmp_path / "tiny-llama"
    model.save_pretrained(ckpt, safe_serialization=True)
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        ["hello world this is a tiny test corpus " * 20],
        trainers.BpeTrainer(vocab_size=64, special_tokens=["<unk>", "<s>", "</s>"]),
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>", pad_token="</s>"
    )
    fast.save_pretrained(ckpt)

    pack = load_pack(ROOT / "packs/derisk")
    result = run_real(
        pack,
        model=str(ckpt),
        runs_root=tmp_path / "runs",
        max_pairs=6,
        baseline_rows=2,
        stop_after="S2_DIRECTIONS",
    )
    assert result["stopped_after"] == "S2_DIRECTIONS"
    assert result["completed_stages"] == ["S0_INTAKE", "S1_BASELINE", "S2_DIRECTIONS"]
    assert "S3_DERISK" in result["remaining_stages"]
    assert result["selected_writer"] is None
    assert result["top_rankings"][0]["surface_role"] == "residual_write"
    assert "split_half_cos" in result["top_rankings"][0]
    assert "eff_dim" in result["top_rankings"][0]
