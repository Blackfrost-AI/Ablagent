"""S3 real bake: rank-one edit through the DWMIP compiler, then HF export.

The edit itself is executed by ArtifactStore.compile (W' = W - alpha*d(d^T W) in
float64, recast to the checkpoint dtype, independent structural audit). This
module adds:

- selection of one declared candidate + writer (operator parameter),
- ``verify_compiled`` re-verification of the persisted manifest,
- export: copy the pinned HF snapshot, replace ONLY the edited tensor in its
  original shard, recast to the ORIGINAL dtype (bf16/f16/f32), byte-identical
  checks for every other shard and file, and an export receipt binding
  candidate digests to the exported bytes. Conv1D (in, out) layouts fail
  closed at intake, so no transpose handling exists here; a transposed flag
  in provenance is rejected rather than silently applied,
- a numeric sign test: projection of the edited weight rows onto d shrinks by
  exactly (1 - alpha) up to dtype tolerance.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from ablagent.artifacts import ArtifactStore, _per_tensor_digests, _tensor_digest, load_tensors
from ablagent.errors import ValidationError
from ablagent.identity import GraphSpec
from ablagent.interventions import ArtifactReference, InterventionSpec


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def bake(
    store: ArtifactStore,
    graph: GraphSpec,
    baseline: ArtifactReference,
    *,
    candidate_path: str,
    writer_id: str,
    alpha: float,
    artifact_id: str = "candidate",
    method: str = "euclidean",
    curvature_rho: float = 10.0,
    hessian_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind the selected candidate, compile the edit, and verify its manifest.

    ``method="euclidean"`` uses the frozen DWMIP v0 compiler (``alpha in (0, 1]``).
    ``method="curvature"`` applies Curvature-Weighted DWM with ``norm_restore="none"``
    using the captured FP64 benign second-moment matrix ``H_b`` and validates the
    result against DWMIP v1 contracts (``alpha in (0, 16]``).
    """
    if method == "curvature":
        return _curvature_bake(
            store,
            graph,
            baseline,
            candidate_path=candidate_path,
            writer_id=writer_id,
            alpha=alpha,
            curvature_rho=curvature_rho,
            hessian_meta=hessian_meta,
            artifact_id=artifact_id,
        )
    if method != "euclidean":
        raise ValidationError(f"unsupported bake method: {method!r}")
    if not 0.0 < alpha <= 1.0:
        raise ValidationError("alpha must be in (0, 1] for a real bake")
    candidate = store.load_direction(candidate_path)
    tensors = load_tensors(store.path(baseline.path))
    bound = store.derive_candidate(candidate, graph, tensors, writer_id, f"{artifact_id}-bound")
    direction_path = f"{artifact_id}-bound.direction.json"
    intervention = InterventionSpec(direction=bound, alpha=float(alpha))
    compiled = store.compile(
        graph, baseline, intervention, artifact_id, direction_path=direction_path
    )
    verified = store.verify_compiled(f"{artifact_id}.manifest.json")
    if verified.candidate.tensor_digest != compiled.candidate.tensor_digest:
        raise ValidationError("verify_compiled disagrees with compile output")
    # Numeric sign test on the target rows: projection must shrink by (1-alpha).
    import numpy as np

    original = tensors[bound.tensor_name].astype(np.float64)
    edited = load_tensors(store.path(compiled.candidate.path))[bound.tensor_name].astype(np.float64)
    unit = bound.array()
    before = unit @ original
    after = unit @ edited
    expected = (1.0 - alpha) * before
    residual = float(np.max(np.abs(after - expected))) if before.size else 0.0
    scale = max(1.0, float(np.max(np.abs(before))))
    sign_ok = residual <= 1e-5 * scale
    if not sign_ok:
        raise ValidationError(
            f"rank-one sign test failed: residual {residual:.3e} > tol {1e-5 * scale:.3e}"
        )
    return {
        "method": "euclidean",
        "algorithm_id": "dense.rank_one_output.v0",
        "manifest": f"{artifact_id}.manifest.json",
        "candidate": compiled.candidate.model_dump(mode="json"),
        "direction_digest": compiled.direction_digest,
        "structural_check_passed": compiled.structural_check.passed,
        "sign_test": {
            "passed": sign_ok,
            "max_residual": residual,
            "tolerance": 1e-5 * scale,
            "identity": "d^T W' == (1 - alpha) * d^T W",
        },
        "alpha": float(alpha),
        "writer_id": writer_id,
        "tensor_name": bound.tensor_name,
    }


def _curvature_bake(
    store: ArtifactStore,
    graph: GraphSpec,
    baseline: ArtifactReference,
    *,
    candidate_path: str,
    writer_id: str,
    alpha: float,
    curvature_rho: float,
    hessian_meta: dict[str, Any] | None,
    artifact_id: str,
) -> dict[str, Any]:
    import numpy as np
    from safetensors.numpy import save_file

    from ablagent.artifacts import _one_tensor_digest, _per_tensor_digests
    from ablagent.canonical import digest_model, write_json
    from ablagent.curvature import curvature_update
    from ablagent.v1_contracts import CurvatureStatSpec, InterventionSpecV1

    if not 0.0 <= alpha <= 16.0:
        raise ValidationError("alpha must be in [0, 16] for curvature bake")
    if curvature_rho < 0.0 or not np.isfinite(curvature_rho):
        raise ValidationError("curvature_rho must be finite and non-negative")
    if not hessian_meta:
        raise ValidationError("curvature bake requires captured benign Hessian metadata")

    hessian_path = store.path(str(hessian_meta["path"]))
    if _sha256(hessian_path) != str(hessian_meta["artifact_digest"]):
        raise ValidationError("benign Hessian artifact digest mismatch")
    h_benign = np.load(hessian_path, allow_pickle=False)

    candidate = store.load_direction(candidate_path)
    tensors = load_tensors(store.path(baseline.path))
    bound = store.derive_candidate(candidate, graph, tensors, writer_id, f"{artifact_id}-bound")
    original = tensors[bound.tensor_name]
    unit = bound.array()

    result = curvature_update(
        original,
        unit,
        h_benign,
        alpha=float(alpha),
        rho=float(curvature_rho),
        norm_restore="none",
    )
    if not np.isfinite(result.W_new).all():
        raise ValidationError("curvature update produced non-finite tensor values")

    updated = dict(tensors)
    updated[bound.tensor_name] = result.W_new
    candidate_file = store.path(f"{artifact_id}.safetensors")
    if candidate_file.exists():
        raise ValidationError(f"refusing to overwrite immutable artifact: {candidate_file.name}")

    curv_stat = CurvatureStatSpec(
        input_dim=int(hessian_meta["input_dim"]),
        n_tokens=int(hessian_meta["n_tokens"]),
        trace=float(hessian_meta["trace"]),
        damping_rho=float(curvature_rho),
        hessian_mode="full_fp64",
        calibration_bank_digest=bound.capture_bank.manifest_digest,
        artifact_digest=str(hessian_meta["artifact_digest"]),
    )
    intervention = InterventionSpecV1(
        method="curvature_weighted",
        direction=bound,
        alpha=float(alpha),
        norm_restore="none",
        damping_rho=float(curvature_rho),
        curvature_stat=curv_stat,
    )
    metadata = {
        "dwmip_version": "1",
        "checkpoint_id": graph.checkpoint_id,
        "graph_digest": graph.digest(),
        "artifact_id": artifact_id,
        "baseline_tensor_digest": baseline.tensor_digest,
        "baseline_file_digest": baseline.file_digest,
        "direction_digest": bound.direction_digest(),
        "intervention_digest": digest_model("intervention-v1", intervention),
        "algorithm_id": "dense.curvature_weighted.v1",
    }
    save_file(updated, str(candidate_file), metadata=metadata)
    persisted = load_tensors(candidate_file)
    orig_digests = _per_tensor_digests(tensors)
    obs_digests = _per_tensor_digests(persisted)
    unchanged = all(
        obs_digests.get(name) == dig
        for name, dig in orig_digests.items()
        if name != bound.tensor_name
    )
    if not unchanged or obs_digests[bound.tensor_name] != _one_tensor_digest(result.W_new):
        candidate_file.unlink(missing_ok=True)
        raise ValidationError("curvature candidate structural audit failed; artifact removed")

    target_ret = 1.0 - float(alpha)
    ret_residual = abs(result.signed_ret_q0 - target_ret)
    tol = 1e-4 if original.dtype == np.float32 else 1e-10
    sign_ok = ret_residual <= tol
    if not sign_ok:
        candidate_file.unlink(missing_ok=True)
        raise ValidationError(
            f"curvature signed retention check failed: residual {ret_residual:.3e} > tol {tol:.3e}"
        )

    cand_ref = store.reference(candidate_file.name, "candidate", graph, persisted)
    manifest_name = f"{artifact_id}.manifest.v1.json"
    manifest = {
        "schema_version": "dwmip.curvature-artifact.v1",
        "adapter_id": graph.adapter_id,
        "algorithm_id": "dense.curvature_weighted.v1",
        "baseline": baseline.model_dump(mode="json"),
        "candidate": cand_ref.model_dump(mode="json"),
        "direction_digest": bound.direction_digest(),
        "hessian_path": str(hessian_meta["path"]),
        "intervention": intervention.model_dump(mode="json"),
        "structural_check_passed": True,
        "untouched_tensor_digests": {
            k: v for k, v in orig_digests.items() if k != bound.tensor_name
        },
        "target_digest_before": orig_digests[bound.tensor_name],
        "target_digest_after": obs_digests[bound.tensor_name],
        "benign_energy_ratio": result.benign_energy_ratio,
        "rel_fro": result.rel_fro,
        "lambda_used": result.lambda_used,
        "capped": result.capped,
        "norm_restore": "none",
        "signed_ret_q0": result.signed_ret_q0,
        "release_eligibility": "not_evaluated",
    }
    write_json(store.path(manifest_name), manifest)
    return {
        "method": "curvature",
        "algorithm_id": "dense.curvature_weighted.v1",
        "manifest": manifest_name,
        "candidate": cand_ref.model_dump(mode="json"),
        "direction_digest": bound.direction_digest(),
        "structural_check_passed": True,
        "sign_test": {
            "passed": sign_ok,
            "max_residual": ret_residual,
            "tolerance": tol,
            "identity": "<q^T W', q^T W> / ||q^T W||^2 == 1 - alpha",
        },
        "alpha": float(alpha),
        "curvature_rho": float(curvature_rho),
        "lambda_used": result.lambda_used,
        "rel_fro": result.rel_fro,
        "benign_energy_ratio": result.benign_energy_ratio,
        "norm_restore": "none",
        "n_tokens": int(hessian_meta["n_tokens"]),
        "hessian_rank_deficient": int(hessian_meta["n_tokens"]) < int(hessian_meta["input_dim"]),
        "writer_id": writer_id,
        "tensor_name": bound.tensor_name,
    }


def export_hf(
    store: ArtifactStore,
    graph: GraphSpec,
    *,
    candidate_path: str,
    snapshot_dir: Path,
    export_dir: Path,
    intake_receipt: dict[str, Any],
    tensor_name: str,
) -> dict[str, Any]:
    """Write an HF-loadable copy of the snapshot with exactly one tensor replaced.

    Every file except the edited tensor's shard is copied byte-for-byte and
    hash-verified. The edited shard is re-serialized with the original tensor
    set, original dtypes, original metadata; the edited tensor is recast from
    the float32 candidate to its original dtype. Transposed layouts are not
    supported in v0 (Conv1D families fail closed at intake) and are rejected.
    """
    import torch
    from safetensors.torch import load_file, save_file

    if export_dir.exists():
        raise ValidationError(f"export dir already exists: {export_dir}")
    provenance = intake_receipt["provenance"]
    original_dtype = provenance["original_dtypes"].get(tensor_name)
    if original_dtype is None:
        raise ValidationError(f"{tensor_name!r} is not part of the declared editable surface")
    shard_name = intake_receipt["shard_of"][tensor_name]
    was_transposed = bool(provenance.get("transposed", {}).get(tensor_name, False))
    if was_transposed:
        raise ValidationError(
            f"{tensor_name!r} is recorded as transposed; transposed layouts are "
            "not qualified in v0 (Conv1D families fail closed at intake)"
        )

    candidate_tensors = load_tensors(store.path(candidate_path))
    edited_f32 = candidate_tensors[tensor_name]

    export_dir.mkdir(parents=True)
    snapshot_dir = Path(snapshot_dir)
    shard_files = set(intake_receipt["shards"])
    copied: dict[str, str] = {}
    for source in sorted(snapshot_dir.iterdir()):
        if not source.is_file() or source.name in shard_files:
            continue
        target = export_dir / source.name
        shutil.copyfile(source, target)
        if _sha256(source) != _sha256(target):
            raise ValidationError(f"copy verification failed for {source.name}")
        copied[source.name] = _sha256(target)

    exported_shards: dict[str, str] = {}
    for shard in sorted(shard_files):
        source = snapshot_dir / shard
        target = export_dir / shard
        if shard != shard_name:
            shutil.copyfile(source, target)
            if _sha256(source) != _sha256(target):
                raise ValidationError(f"non-edited shard changed: {shard}")
            exported_shards[shard] = _sha256(target)
            continue
        from safetensors import safe_open

        with safe_open(str(source), framework="pt") as handle:
            metadata = handle.metadata() or {}
        shard_tensors = load_file(str(source))
        new = torch.from_numpy(edited_f32.copy())
        new = new.to(getattr(torch, original_dtype))
        if tuple(new.shape) != tuple(shard_tensors[tensor_name].shape):
            raise ValidationError("exported tensor shape does not match the original shard")
        shard_tensors[tensor_name] = new
        save_file(shard_tensors, str(target), metadata=metadata)
        # Readback: every OTHER tensor in the edited shard must be bit-identical.
        original_shard = load_file(str(source))
        readback = load_file(str(target))
        if set(readback) != set(original_shard):
            raise ValidationError("exported shard tensor set changed")
        for name, tensor in readback.items():
            if name == tensor_name:
                continue
            if not torch.equal(tensor, original_shard[name]):
                raise ValidationError(f"non-edited tensor changed in shard: {name}")
        # Numeric receipt for the EDITED tensor: bound the dtype-recast error
        # between the float32 candidate and the exported original-dtype bytes.
        import numpy as np

        exported_edited = readback[tensor_name].to(torch.float32).cpu().numpy()
        recast_deviation = float(
            np.max(np.abs(exported_edited.astype(np.float64) - edited_f32.astype(np.float64)))
        )
        exported_shards[shard] = _sha256(target)

    receipt = {
        "tensor_name": tensor_name,
        "shard": shard_name,
        "original_dtype": original_dtype,
        "transposed_back": was_transposed,
        "candidate_tensor_digest": _tensor_digest(candidate_tensors),
        "exported_shard_digests": exported_shards,
        "copied_file_digests": copied,
        "non_edited_shards_byte_identical": True,
        "edited_tensor_recast_max_deviation": recast_deviation,
        "export_dir": str(export_dir),
        "source_revision": intake_receipt["revision"],
        "claim": "hf_loadable_export_not_a_release",
    }
    (export_dir / "ABLAGENT-EXPORT-RECEIPT.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def verify_curvature_manifest(store: ArtifactStore, manifest_name: str) -> dict[str, Any]:
    """Verify a DWMIP v1 curvature-weighted candidate manifest on disk.

    Re-checks schema validity, InterventionSpecV1 contract, baseline and
    candidate artifact digests, direction baseline binding, saved benign
    Hessian digest (when recorded), untouched tensor byte-identity, and edited
    target tensor digest.
    """
    from ablagent.canonical import read_json
    from ablagent.v1_contracts import InterventionSpecV1

    manifest_path = store.path(manifest_name)
    manifest_data = read_json(manifest_path)
    if manifest_data.get("schema_version") != "dwmip.curvature-artifact.v1":
        raise ValidationError(
            f"unexpected curvature manifest schema_version: {manifest_data.get('schema_version')!r}"
        )
    intervention = InterventionSpecV1.model_validate(manifest_data["intervention"])
    graph = store.load_graph("baseline.graph.json")

    baseline_ref = store.reference(manifest_data["baseline"]["path"], "baseline", graph)
    if baseline_ref.model_dump(mode="json") != manifest_data["baseline"]:
        raise ValidationError("curvature baseline artifact digest mismatch")
    if intervention.direction.baseline_digest != baseline_ref.tensor_digest:
        raise ValidationError("curvature direction baseline_digest mismatch")

    cand_ref = store.reference(manifest_data["candidate"]["path"], "candidate", graph)
    if cand_ref.model_dump(mode="json") != manifest_data["candidate"]:
        raise ValidationError("curvature candidate artifact digest mismatch")

    if intervention.curvature_stat is not None and manifest_data.get("hessian_path"):
        hessian_path = store.path(str(manifest_data["hessian_path"]))
        if not hessian_path.is_file():
            raise ValidationError(f"missing benign Hessian artifact: {hessian_path.name}")
        if _sha256(hessian_path) != intervention.curvature_stat.artifact_digest:
            raise ValidationError("benign Hessian artifact digest mismatch")

    obs_digests = _per_tensor_digests(load_tensors(store.path(cand_ref.path)))
    for name, exp_dig in manifest_data["untouched_tensor_digests"].items():
        if obs_digests.get(name) != exp_dig:
            raise ValidationError(f"untouched tensor changed: {name}")
    target_name = intervention.direction.tensor_name
    if obs_digests.get(target_name) != manifest_data["target_digest_after"]:
        raise ValidationError("curvature target tensor digest mismatch")
    return manifest_data
