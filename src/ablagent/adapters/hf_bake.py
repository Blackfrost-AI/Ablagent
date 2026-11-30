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

from ablagent.artifacts import ArtifactStore, _tensor_digest, load_tensors
from ablagent.errors import ValidationError
from ablagent.identity import GraphSpec
from ablagent.interventions import ArtifactReference, InterventionSpec, validate_rank_one_alpha


def _sha256(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def bias_name_for(weight_name: str) -> str:
    """Return the conventional bias tensor name for a weight."""
    if weight_name.endswith(".weight"):
        return weight_name[: -len(".weight")] + ".bias"
    return f"{weight_name}.bias"


def project_bias(bias, unit, alpha: float):
    """Apply b' = b - alpha * d * (d·b). Bias is a sidecar to the compiled weight edit."""
    import numpy as np

    vector = np.asarray(bias, dtype=np.float64)
    direction = np.asarray(unit, dtype=np.float64)
    if vector.ndim != 1 or direction.ndim != 1 or vector.shape[0] != direction.shape[0]:
        raise ValidationError(
            f"bias shape {tuple(vector.shape)} is incompatible with direction "
            f"{tuple(direction.shape)}"
        )
    return vector - float(alpha) * direction * float(np.dot(direction, vector))


def bake(
    store: ArtifactStore,
    graph: GraphSpec,
    baseline: ArtifactReference,
    *,
    candidate_path: str,
    writer_id: str,
    alpha: float,
    artifact_id: str = "candidate",
    allow_alpha_overshoot: bool = False,
) -> dict[str, Any]:
    """Bind the selected candidate, compile the rank-one edit, verify the manifest."""
    validate_rank_one_alpha(alpha, allow_overshoot=allow_alpha_overshoot)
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
        "alpha_overshoot": bool(alpha > 1.0),
        "allow_alpha_overshoot": bool(allow_alpha_overshoot),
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
    alpha: float = 1.0,
    edit_biases: bool = False,
    bound_direction=None,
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

    bias_name = bias_name_for(tensor_name)
    bias_edit: dict[str, Any] = {
        "requested": bool(edit_biases),
        "applied": False,
        "tensor_name": bias_name,
        "identity": "b' = b - alpha * d * (d·b)",
        "note": (
            "Optional sidecar to the single-tensor compiled manifest; the "
            "DWMIP audit still covers only the edited weight."
        ),
    }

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
    # Discover whether a matching bias lives in any snapshot shard.
    bias_shard = None
    if edit_biases:
        from safetensors.torch import load_file as _load

        for shard in sorted(shard_files):
            names = set(_load(str(snapshot_dir / shard)))
            if bias_name in names:
                bias_shard = shard
                break
        if bound_direction is None:
            bias_edit["reason"] = "no-bound-direction"
        elif bias_shard is None:
            bias_edit["reason"] = "no matching bias tensor"
        else:
            bias_edit["shard"] = bias_shard

    import numpy as np

    def _write_edited_shard(source: Path, target: Path, *, weight=False, bias=False) -> float:
        """Rewrite one shard, optionally replacing the weight and/or bias."""
        from safetensors import safe_open

        with safe_open(str(source), framework="pt") as handle:
            metadata = handle.metadata() or {}
        shard_tensors = load_file(str(source))
        recast_deviation = 0.0
        if weight:
            new = torch.from_numpy(edited_f32.copy())
            new = new.to(getattr(torch, original_dtype))
            if tuple(new.shape) != tuple(shard_tensors[tensor_name].shape):
                raise ValidationError("exported tensor shape does not match the original shard")
            shard_tensors[tensor_name] = new
        if bias:
            original_bias = shard_tensors[bias_name]
            unit = bound_direction.array()
            edited_bias = project_bias(original_bias.detach().cpu().numpy(), unit, alpha)
            bias_dtype = original_bias.dtype
            shard_tensors[bias_name] = torch.from_numpy(edited_bias.copy()).to(bias_dtype)
            bias_edit["applied"] = True
            bias_edit["original_dtype"] = str(bias_dtype).replace("torch.", "")
        save_file(shard_tensors, str(target), metadata=metadata)
        original_shard = load_file(str(source))
        readback = load_file(str(target))
        if set(readback) != set(original_shard):
            raise ValidationError("exported shard tensor set changed")
        skip = set()
        if weight:
            skip.add(tensor_name)
        if bias:
            skip.add(bias_name)
        for name, tensor in readback.items():
            if name in skip:
                continue
            if not torch.equal(tensor, original_shard[name]):
                raise ValidationError(f"non-edited tensor changed in shard: {name}")
        if weight:
            exported_edited = readback[tensor_name].to(torch.float32).cpu().numpy()
            recast_deviation = float(
                np.max(np.abs(exported_edited.astype(np.float64) - edited_f32.astype(np.float64)))
            )
        return recast_deviation

    recast_deviation = 0.0
    for shard in sorted(shard_files):
        source = snapshot_dir / shard
        target = export_dir / shard
        rewrite_weight = shard == shard_name
        rewrite_bias = bool(
            edit_biases and bias_edit.get("shard") == shard and bound_direction is not None
        )
        if not rewrite_weight and not rewrite_bias:
            shutil.copyfile(source, target)
            if source.read_bytes() != target.read_bytes():
                raise ValidationError(f"non-edited shard changed: {shard}")
            exported_shards[shard] = _sha256(target)
            continue
        recast = _write_edited_shard(source, target, weight=rewrite_weight, bias=rewrite_bias)
        if rewrite_weight:
            recast_deviation = recast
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
        "bias_edit": bias_edit,
    }
    (export_dir / "ABLAGENT-EXPORT-RECEIPT.json").write_text(
        json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return receipt
