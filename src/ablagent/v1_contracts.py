"""Additive DWMIP v1 contracts for Curvature-Weighted DWM and quantized codecs.

The 32 frozen DWMIP v0 contracts and schemas under ``spec/dwmip/v0/`` remain
completely unchanged. DWMIP v1 reuses ``BoundDirection`` directly and adds
strict, schema-validated contracts for curvature statistics, protected-subspace
projection, format-aware codec verification, widened intervention parameters,
and ordered multi-writer composite batches.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ablagent.contracts import Contract, Digest, Identifier
from ablagent.interventions import BoundDirection

ProtectedClass = Literal["control_tokens", "multimodal_spans", "cjk_cyrillic_svd"]
InterventionMethodV1 = Literal[
    "euclidean_rank_one",
    "curvature_weighted",
    "routed_diagonal_curvature",
    "output_hessian_rti",
]
NormRestoreMode = Literal["none", "row", "frobenius"]


class CurvatureStatSpec(Contract):
    """Provenance and conditioning receipt for a benign curvature matrix."""

    schema_version: Literal["dwmip.curvature-stat.v1"] = "dwmip.curvature-stat.v1"
    input_dim: int = Field(gt=0, le=1_000_000)
    n_tokens: int = Field(ge=1)
    trace: float = Field(ge=0.0, allow_inf_nan=False)
    damping_rho: float = Field(ge=0.0, allow_inf_nan=False)
    hessian_mode: Literal["full_fp64", "diagonal_swiglu"]
    calibration_bank_digest: Digest
    artifact_digest: Digest


class ProtectedSubspaceSpec(Contract):
    """Protected-subspace orthogonalization receipt (machine-precision leakage bound)."""

    schema_version: Literal["dwmip.subspace-projection.v1"] = "dwmip.subspace-projection.v1"
    basis_dim: int = Field(ge=0, le=4096)
    protected_classes: tuple[ProtectedClass, ...] = ()
    winsor_sigma: float = Field(ge=0.0, allow_inf_nan=False)
    max_leak: float = Field(ge=0.0, lt=1e-12, allow_inf_nan=False)
    raw_to_clean_cos: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False)
    basis_digest: Digest

    @model_validator(mode="after")
    def classes_consistent(self):
        if len(set(self.protected_classes)) != len(self.protected_classes):
            raise ValueError("protected_classes must not contain duplicates")
        if self.basis_dim > 0 and not self.protected_classes:
            raise ValueError("non-empty protected basis must declare at least one protected_class")
        return self


class CodecVerificationSpec(Contract):
    """Format-aware quantized codec verification receipt with hard safety invariants."""

    schema_version: Literal["dwmip.codec-verification.v1"] = "dwmip.codec-verification.v1"
    codec_id: Identifier
    grown_blocks: int = Field(ge=0)
    shrunk_blocks: Literal[0] = 0
    nonfinite_count: Literal[0] = 0
    alpha0_bit_exact: Literal[True] = True
    rel_fro_pct: float = Field(ge=0.0, allow_inf_nan=False)
    benign_energy_ratio: float = Field(ge=0.0, allow_inf_nan=False)


class InterventionSpecV1(Contract):
    """DWMIP v1 single-writer intervention supporting curvature-weighted edits."""

    schema_version: Literal["dwmip.intervention.v1"] = "dwmip.intervention.v1"
    method: InterventionMethodV1
    direction: BoundDirection
    alpha: float = Field(ge=0.0, le=16.0, allow_inf_nan=False)
    norm_restore: NormRestoreMode = "none"
    damping_rho: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    curvature_stat: CurvatureStatSpec | None = None
    protected_subspace: ProtectedSubspaceSpec | None = None
    codec_verification: CodecVerificationSpec | None = None

    @model_validator(mode="after")
    def method_consistency(self):
        if self.method in {"curvature_weighted", "routed_diagonal_curvature"}:
            if self.curvature_stat is None:
                raise ValueError(f"method {self.method!r} requires curvature_stat")
            if self.curvature_stat.input_dim != self.direction.shape[1]:
                raise ValueError(
                    "curvature_stat.input_dim must match direction writer input dimension"
                )
            expected_mode = (
                "diagonal_swiglu" if self.method == "routed_diagonal_curvature" else "full_fp64"
            )
            if self.curvature_stat.hessian_mode != expected_mode:
                raise ValueError(f"method {self.method!r} requires hessian_mode={expected_mode!r}")
        if (
            self.damping_rho is not None
            and self.curvature_stat is not None
            and abs(self.damping_rho - self.curvature_stat.damping_rho) > 1e-12
        ):
            raise ValueError("damping_rho must match curvature_stat.damping_rho")
        return self


class CompositeInterventionSpecV1(Contract):
    """Ordered multi-layer / multi-writer DWMIP v1 edit batch."""

    schema_version: Literal["dwmip.composite-intervention.v1"] = "dwmip.composite-intervention.v1"
    batch_id: Identifier
    shared_group: Identifier | None = None
    interventions: tuple[InterventionSpecV1, ...] = Field(min_length=1, max_length=1024)
    untouched_subsystem_hashes: dict[Identifier, Digest] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique_targets(self):
        seen: set[tuple[str, str]] = set()
        for item in self.interventions:
            key = (item.direction.writer_id, item.direction.coordinate.site_id)
            if key in seen:
                raise ValueError(
                    f"duplicate target writer/site in composite batch: {key[0]}@{key[1]}"
                )
            seen.add(key)
        return self
