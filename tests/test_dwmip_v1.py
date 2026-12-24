"""Tests for additive DWMIP v1 contracts and schema export checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError as PydanticValidationError

from ablagent.canonical import read_json
from ablagent.identity import SiteCoordinate
from ablagent.interventions import BoundDirection
from ablagent.v1_contracts import (
    CodecVerificationSpec,
    CompositeInterventionSpecV1,
    CurvatureStatSpec,
    InterventionSpecV1,
    ProtectedSubspaceSpec,
)
from scripts.export_schemas import CONTRACTS, V1_CONTRACTS, check_schemas

DIGEST_A = "sha256:" + "a" * 64
DIGEST_B = "sha256:" + "b" * 64
DIGEST_C = "sha256:" + "c" * 64
ROOT = Path(__file__).parents[1]


def _bound_direction(site_id: str = "l0-o-site", writer_id: str = "l0-o-writer") -> BoundDirection:
    return BoundDirection(
        candidate_id="cand-0",
        baseline_digest=DIGEST_A,
        graph_digest=DIGEST_B,
        coordinate=SiteCoordinate(site_id=site_id, logical_layer=0),
        space_id="space-out",
        capture_bank={
            "bank_id": "bank-0",
            "version": "v0",
            "role": "capture",
            "visibility": "public",
            "manifest_digest": DIGEST_A,
            "records_digest": DIGEST_B,
            "count": 8,
        },
        writer_id=writer_id,
        tensor_name="model.layers.0.self_attn.o_proj.weight",
        dtype="float32",
        shape=(4, 8),
        source_algorithm_id="hf.contrast.unit.v0",
        source_vector_digest=DIGEST_C,
        unit_vector=(1.0, 0.0, 0.0, 0.0),
    )


def test_v0_and_v1_schemas_both_match_runtime_contracts():
    v0_dir = ROOT / "spec/dwmip/v0/schema"
    v1_dir = ROOT / "spec/dwmip/v1/schema"
    assert len(CONTRACTS) == 32
    assert len(V1_CONTRACTS) == 5
    assert check_schemas(v0_dir, CONTRACTS) == []
    assert check_schemas(v1_dir, V1_CONTRACTS) == []
    for name, model in V1_CONTRACTS.items():
        assert read_json(v1_dir / f"{name}.schema.json") == model.model_json_schema(
            mode="validation"
        )


def test_curvature_intervention_v1_accepts_alpha_up_to_16_and_validates_invariants():
    direction = _bound_direction()
    curv = CurvatureStatSpec(
        input_dim=8,
        n_tokens=64,
        trace=12.5,
        damping_rho=10.0,
        hessian_mode="full_fp64",
        calibration_bank_digest=DIGEST_A,
        artifact_digest=DIGEST_B,
    )
    prot = ProtectedSubspaceSpec(
        basis_dim=2,
        protected_classes=("control_tokens", "cjk_cyrillic_svd"),
        winsor_sigma=5.0,
        max_leak=1e-14,
        raw_to_clean_cos=0.98,
        basis_digest=DIGEST_C,
    )
    codec = CodecVerificationSpec(
        codec_id="mxfp8_e4m3_ue8m0_1x32",
        grown_blocks=3,
        shrunk_blocks=0,
        nonfinite_count=0,
        alpha0_bit_exact=True,
        rel_fro_pct=1.2,
        benign_energy_ratio=0.14,
    )
    spec = InterventionSpecV1(
        method="curvature_weighted",
        direction=direction,
        alpha=6.0,
        norm_restore="none",
        damping_rho=10.0,
        curvature_stat=curv,
        protected_subspace=prot,
        codec_verification=codec,
    )
    assert spec.alpha == 6.0
    assert spec.schema_version == "dwmip.intervention.v1"

    # Reject alpha > 16.0.
    with pytest.raises(PydanticValidationError):
        InterventionSpecV1(
            method="curvature_weighted",
            direction=direction,
            alpha=16.5,
            curvature_stat=curv,
        )

    # Reject curvature_weighted without curvature_stat.
    with pytest.raises(PydanticValidationError, match="curvature_stat"):
        InterventionSpecV1(method="curvature_weighted", direction=direction, alpha=2.0)

    # Reject mismatched hessian_mode for routed_diagonal_curvature.
    with pytest.raises(PydanticValidationError, match="diagonal_swiglu"):
        InterventionSpecV1(
            method="routed_diagonal_curvature",
            direction=direction,
            alpha=2.0,
            curvature_stat=curv,
        )

    # Reject codec violations.
    with pytest.raises(PydanticValidationError):
        CodecVerificationSpec(
            codec_id="mxfp8",
            grown_blocks=0,
            shrunk_blocks=1,
            nonfinite_count=0,
            alpha0_bit_exact=True,
            rel_fro_pct=0.0,
            benign_energy_ratio=1.0,
        )
    with pytest.raises(PydanticValidationError):
        CodecVerificationSpec(
            codec_id="mxfp8",
            grown_blocks=0,
            shrunk_blocks=0,
            nonfinite_count=1,
            alpha0_bit_exact=True,
            rel_fro_pct=0.0,
            benign_energy_ratio=1.0,
        )
    with pytest.raises(PydanticValidationError):
        CodecVerificationSpec(
            codec_id="mxfp8",
            grown_blocks=0,
            shrunk_blocks=0,
            nonfinite_count=0,
            alpha0_bit_exact=False,
            rel_fro_pct=0.0,
            benign_energy_ratio=1.0,
        )

    # Reject protected-subspace leak >= 1e-12.
    with pytest.raises(PydanticValidationError):
        ProtectedSubspaceSpec(
            basis_dim=1,
            protected_classes=("control_tokens",),
            winsor_sigma=5.0,
            max_leak=1e-11,
            raw_to_clean_cos=0.99,
            basis_digest=DIGEST_C,
        )


def test_composite_intervention_v1_rejects_duplicate_targets():
    d0 = _bound_direction(site_id="s0", writer_id="w0")
    d1 = _bound_direction(site_id="s1", writer_id="w1")
    i0 = InterventionSpecV1(method="euclidean_rank_one", direction=d0, alpha=1.0)
    i1 = InterventionSpecV1(method="output_hessian_rti", direction=d1, alpha=2.5)
    batch = CompositeInterventionSpecV1(
        batch_id="batch-0",
        shared_group="layers-0-1",
        interventions=(i0, i1),
        untouched_subsystem_hashes={"mtp": DIGEST_A, "vit": DIGEST_B, "loop_gate": DIGEST_C},
    )
    assert len(batch.interventions) == 2

    with pytest.raises(PydanticValidationError, match="duplicate target"):
        CompositeInterventionSpecV1(batch_id="dup", interventions=(i0, i0))
