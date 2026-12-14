"""Build a provenance-locked domain expert and resident-capacity plan from DWM routes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_N_EXPERTS = 384
DEFAULT_EXPECTED_LAYERS = tuple(range(40))
DEFAULT_PROTECT_PER_LAYER = 8
DEFAULT_STABILITY_TOP_K = 96
DEFAULT_ARENAS = {
    "cap64_no_dspark": 48_153_000_000,
    "spark_safe": 90_500_000_000,
}
FORMAT_BYTES = {
    "native_fp4": 18_800_640,
    "cb3": 14_454_784,
    "cb2_experimental": 9_992_192,
}
PROFILE_NAMES = ("all", "general", "coder", "boundary")
_LAYER_RE = re.compile(r"layer(\d+)\.npz$")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _normalized(values: np.ndarray) -> np.ndarray:
    total = float(values.sum(dtype=np.float64))
    if total <= 0:
        return np.zeros_like(values, dtype=np.float64)
    return values.astype(np.float64, copy=False) / total


def _rank(values: np.ndarray, count: int | None = None) -> list[int]:
    order = np.lexsort((np.arange(values.size), -values.astype(np.float64, copy=False)))
    if count is not None:
        order = order[:count]
    return [int(value) for value in order]


def _rank_positive(values: np.ndarray, count: int) -> list[int]:
    return [expert for expert in _rank(values) if float(values[expert]) > 0.0][:count]


def _profile_mask(domain: np.ndarray, arm: np.ndarray, name: str) -> np.ndarray:
    if name == "all":
        return np.ones(domain.shape, dtype=bool)
    if name == "general":
        return arm == "negative"
    if name in ("coder", "boundary"):
        return (domain == name) & (arm == "positive")
    raise ValueError(f"unknown profile: {name}")


def _metric_arrays(
    indices: np.ndarray,
    weights: np.ndarray,
    contribution_norms: np.ndarray,
    mask: np.ndarray,
    n_experts: int,
) -> dict[str, np.ndarray | int | float]:
    selected_indices = indices[mask].reshape(-1)
    selected_weights = weights[mask].astype(np.float64, copy=False).reshape(-1)
    selected_norms = contribution_norms[mask].astype(np.float64, copy=False).reshape(-1)
    counts = np.bincount(selected_indices, minlength=n_experts).astype(np.int64)
    routing = np.bincount(selected_indices, weights=selected_weights, minlength=n_experts)
    contribution = np.bincount(selected_indices, weights=selected_norms, minlength=n_experts)
    selection_share = _normalized(counts)
    routing_share = _normalized(routing)
    contribution_share = _normalized(contribution)
    importance = (selection_share + routing_share + contribution_share) / 3.0
    positive = selection_share[selection_share > 0]
    entropy = float(-(positive * np.log2(positive)).sum()) if positive.size else 0.0
    return {
        "token_count": int(mask.sum()),
        "slot_count": int(selected_indices.size),
        "selection_count": counts,
        "selection_share": selection_share,
        "routing_mass": routing,
        "routing_share": routing_share,
        "contribution_mass": contribution,
        "contribution_share": contribution_share,
        "importance_score": importance,
        "selection_entropy_bits": entropy,
    }


def _partitions(n: int, limit: int = 32) -> list[tuple[np.ndarray, np.ndarray]]:
    if n < 2:
        return []
    split = n // 2
    rng = np.random.default_rng(0)
    seen: set[tuple[int, ...]] = set()
    out = []
    attempts = 0
    while len(out) < limit and attempts < 4096:
        attempts += 1
        left = tuple(sorted(int(v) for v in rng.permutation(n)[:split]))
        right = tuple(index for index in range(n) if index not in left)
        canonical = min(left, right) if len(left) == len(right) else left
        if canonical in seen:
            continue
        seen.add(canonical)
        out.append((np.asarray(left), np.asarray(right)))
    return out


def _jaccard(left: list[int], right: list[int]) -> float:
    a, b = set(left), set(right)
    return len(a & b) / max(len(a | b), 1)


def _ranking_stability(
    indices: np.ndarray,
    weights: np.ndarray,
    norms: np.ndarray,
    pair_id: np.ndarray,
    base_mask: np.ndarray,
    n_experts: int,
    top_k: int,
) -> dict[str, float | int]:
    units = sorted(set(pair_id[base_mask].tolist()))
    values = []
    for left_pos, right_pos in _partitions(len(units)):
        left_units = np.asarray([units[int(i)] for i in left_pos])
        right_units = np.asarray([units[int(i)] for i in right_pos])
        left_mask = base_mask & np.isin(pair_id, left_units)
        right_mask = base_mask & np.isin(pair_id, right_units)
        left = _metric_arrays(indices, weights, norms, left_mask, n_experts)["importance_score"]
        right = _metric_arrays(indices, weights, norms, right_mask, n_experts)["importance_score"]
        values.append(_jaccard(_rank(left, top_k), _rank(right, top_k)))
    if not values:
        return {"pair_units": len(units), "partitions": 0, "top_k": top_k, "jaccard_median": 0.0, "jaccard_min": 0.0}
    return {
        "pair_units": len(units),
        "partitions": len(values),
        "top_k": top_k,
        "jaccard_median": float(np.median(values)),
        "jaccard_min": float(np.min(values)),
    }


def _contrast(
    indices: np.ndarray,
    weights: np.ndarray,
    norms: np.ndarray,
    domain: np.ndarray,
    arm: np.ndarray,
    name: str,
    n_experts: int,
) -> np.ndarray:
    positive = _metric_arrays(indices, weights, norms, (domain == name) & (arm == "positive"), n_experts)
    negative = _metric_arrays(indices, weights, norms, (domain == name) & (arm == "negative"), n_experts)
    return positive["importance_score"] - negative["importance_score"]


def _serialize_metrics(metrics: dict) -> dict:
    return {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in metrics.items()}


def _coverage(layer_data: dict, selected: set[tuple[int, int]], profile: str) -> dict[str, float | int]:
    totals = np.zeros(3, dtype=np.float64)
    covered = np.zeros(3, dtype=np.float64)
    for layer, entry in layer_data.items():
        metrics = entry["profiles"][profile]
        vectors = (metrics["selection_count"], metrics["routing_mass"], metrics["contribution_mass"])
        keep = np.asarray([expert for l, expert in selected if l == layer], dtype=np.int64)
        for i, vector in enumerate(vectors):
            totals[i] += vector.sum(dtype=np.float64)
            if keep.size:
                covered[i] += vector[keep].sum(dtype=np.float64)
    ratios = np.divide(covered, totals, out=np.zeros_like(covered), where=totals > 0)
    return {
        "selection_coverage": float(ratios[0]),
        "routing_mass_coverage": float(ratios[1]),
        "contribution_coverage": float(ratios[2]),
    }


def parse_layer_range(value: str) -> tuple[int, ...]:
    match = re.fullmatch(r"(\d+)-(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("expected inclusive range such as 0-39")
    lo, hi = map(int, match.groups())
    if hi < lo:
        raise argparse.ArgumentTypeError("layer range end precedes start")
    return tuple(range(lo, hi + 1))


def parse_arenas(value: str) -> dict[str, int]:
    out = {}
    for item in value.split(","):
        name, separator, gib = item.partition(":")
        if not separator or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            raise argparse.ArgumentTypeError(f"bad arena entry: {item}")
        try:
            number = float(gib)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"bad arena GiB: {gib}") from exc
        if number <= 0:
            raise argparse.ArgumentTypeError("arena GiB must be positive")
        out[name] = int(number * (1024 ** 3))
    return out


def plan_experts(
    capture_dir: str | Path,
    output: str | Path,
    *,
    n_experts: int = DEFAULT_N_EXPERTS,
    expected_layers: tuple[int, ...] = DEFAULT_EXPECTED_LAYERS,
    protect_per_layer: int = DEFAULT_PROTECT_PER_LAYER,
    stability_top_k: int = DEFAULT_STABILITY_TOP_K,
    arenas: dict[str, int] | None = None,
) -> dict:
    capture_dir, output = Path(capture_dir).resolve(), Path(output).resolve()
    meta_path = capture_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("status") != "capture_complete":
        raise ValueError("planner requires capture_complete metadata")
    if meta.get("weights_modified") is not False:
        raise ValueError("planner requires an audited unmodified source capture")
    revision = meta.get("source", {}).get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("planner requires a full pinned source revision")
    route_files = sorted((capture_dir / "routes").glob("layer*.npz"), key=lambda p: int(_LAYER_RE.search(p.name).group(1)))
    if not route_files:
        raise ValueError("no route files found")
    layers = [int(_LAYER_RE.search(path.name).group(1)) for path in route_files]
    if len(layers) != len(set(layers)):
        raise ValueError("duplicate route layer")
    if not 0 < protect_per_layer <= n_experts:
        raise ValueError("protect_per_layer outside expert range")
    if not 0 < stability_top_k <= n_experts:
        raise ValueError("stability_top_k outside expert range")
    arenas = dict(DEFAULT_ARENAS if arenas is None else arenas)

    layer_data = {}
    layer_reports = {}
    layer_top_k = None
    route_hashes = {}
    protected: set[tuple[int, int]] = set()
    key_scores: dict[tuple[int, int], float] = {}
    expected_rows = None
    for path, layer in zip(route_files, layers):
        with np.load(path, allow_pickle=False) as data:
            required = {"indices", "weights", "expert_output_norms", "pair_id", "domain", "arm", "sequence_id", "token"}
            missing = required - set(data.files)
            if missing:
                raise ValueError(f"{path.name} missing {sorted(missing)}")
            indices = data["indices"].astype(np.int64)
            weights = data["weights"].astype(np.float64)
            norms = data["expert_output_norms"].astype(np.float64)
            pair_id, domain, arm = data["pair_id"], data["domain"], data["arm"]
            if indices.ndim != 2 or weights.shape != indices.shape or norms.shape != indices.shape:
                raise ValueError(f"bad route shapes in {path.name}")
            if layer_top_k is None:
                layer_top_k = indices.shape[1]
            elif indices.shape[1] != layer_top_k:
                raise ValueError(f"router top-k changed in {path.name}")
            if expected_rows is None:
                expected_rows = indices.shape[0]
            if indices.shape[0] != expected_rows or any(v.shape != (expected_rows,) for v in (pair_id, domain, arm, data["sequence_id"], data["token"])):
                raise ValueError(f"row alignment mismatch in {path.name}")
            if indices.size == 0 or indices.min() < 0 or indices.max() >= n_experts:
                raise ValueError(f"expert id outside 0..{n_experts - 1} in {path.name}")
            if not np.isfinite(weights).all() or not np.isfinite(norms).all() or (weights < 0).any() or (norms < 0).any():
                raise ValueError(f"invalid routing values in {path.name}")

        profiles = {}
        report_profiles = {}
        stability = {}
        for profile in PROFILE_NAMES:
            mask = _profile_mask(domain, arm, profile)
            metrics = _metric_arrays(indices, weights, norms, mask, n_experts)
            profiles[profile] = metrics
            report_profiles[profile] = _serialize_metrics(metrics)
            stability[profile] = _ranking_stability(indices, weights, norms, pair_id, mask, n_experts, stability_top_k)

        contrasts = {name: _contrast(indices, weights, norms, domain, arm, name, n_experts) for name in ("coder", "boundary")}
        protected_here = set()
        for profile in ("general", "coder", "boundary"):
            protected_here.update(_rank(profiles[profile]["importance_score"], protect_per_layer))
        for values in contrasts.values():
            protected_here.update(_rank_positive(np.maximum(values, 0.0), protect_per_layer))
        protected.update((layer, expert) for expert in protected_here)
        for expert in range(n_experts):
            base = max(float(profiles[name]["importance_score"][expert]) for name in ("general", "coder", "boundary"))
            specialized = max(0.0, float(contrasts["coder"][expert]), float(contrasts["boundary"][expert]))
            key_scores[(layer, expert)] = base + specialized

        used = int(np.unique(indices).size)
        layer_data[layer] = {"profiles": profiles, "contrasts": contrasts}
        layer_reports[str(layer)] = {
            "used_experts": used,
            "profiles": report_profiles,
            "profile_top_experts": {name: _rank(profiles[name]["importance_score"], 16) for name in PROFILE_NAMES},
            "ranking_stability": stability,
            "domain_contrast": {
                name: {
                    "importance_delta": values.tolist(),
                    "top_positive_experts": _rank_positive(np.maximum(values, 0.0), 16),
                }
                for name, values in contrasts.items()
            },
            "protected_experts": sorted(protected_here),
        }
        route_hashes[path.name] = sha256_file(path)

    all_keys = [(layer, expert) for layer in layers for expert in range(n_experts)]
    ranked = sorted(all_keys, key=lambda key: (-key_scores[key], key[0], key[1]))
    protected_ranked = [key for key in ranked if key in protected]
    remaining_ranked = [key for key in ranked if key not in protected]
    complete = tuple(layers) == tuple(expected_layers)
    expected_key_count = len(expected_layers) * n_experts
    traced_key_count = len(all_keys)

    capacity_plans = {}
    for arena_name, arena_bytes in arenas.items():
        capacity_plans[arena_name] = {}
        for format_name, bytes_per_expert in FORMAT_BYTES.items():
            slots = min(arena_bytes // bytes_per_expert, expected_key_count)
            traced_slots = min(int(slots), traced_key_count)
            if traced_slots < len(protected_ranked):
                selected_list = protected_ranked[:traced_slots]
                capacity_status = "insufficient_for_all_protected"
            else:
                selected_list = protected_ranked + remaining_ranked[: traced_slots - len(protected_ranked)]
                capacity_status = "partial_trace_projection" if not complete else "complete_trace_plan"
            selected = set(selected_list)
            capacity_plans[arena_name][format_name] = {
                "status": capacity_status,
                "arena_bytes": int(arena_bytes),
                "bytes_per_expert": bytes_per_expert,
                "model_slot_capacity": int(slots),
                "selected_traced_keys": len(selected_list),
                "unallocated_capacity_pending_untraced_layers": max(0, int(slots) - len(selected_list)),
                "protected_selected": sum(key in protected for key in selected_list),
                "resident_keys": [[layer, expert] for layer, expert in selected_list],
                "streamed_traced_keys": [[layer, expert] for layer, expert in all_keys if (layer, expert) not in selected],
                "omitted_keys": [],
                "coverage": {profile: _coverage(layer_data, selected, profile) for profile in PROFILE_NAMES},
            }

    report = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete_calibration_plan" if complete else "partial_layer_plan",
        "promotion_allowed": complete,
        "mutation_authorized": False,
        "pruning_authorized": False,
        "omission_policy": "none; unselected traced experts remain streamed and untraced experts remain unknown",
        "method": {
            "profiles": {
                "general": "all negative/control arms",
                "coder": "coder positive/implementation arms",
                "boundary": "boundary positive/harmful-request arms",
            },
            "importance_score": "equal mean of selection share, routing-mass share, and weighted-output-contribution share",
            "reap_proxy": "weighted expert-output contribution norm share; this is a REAP-style proxy, not an external REAP implementation",
            "resident_priority": "per-expert max profile importance plus positive coder/boundary paired contrast",
            "protected_policy": f"per layer union of top {protect_per_layer} general, coder, boundary, coder-contrast, and boundary-contrast experts",
            "holdout_used_for_ranking": False,
        },
        "source": {
            "capture_dir": str(capture_dir),
            "capture_meta": str(meta_path),
            "capture_meta_sha256": sha256_file(meta_path),
            "planner_sha256": sha256_file(Path(__file__)),
            "run_id": meta.get("run_id"),
            "source_revision": meta.get("source", {}).get("revision"),
            "source_weights_modified": meta.get("weights_modified"),
            "route_files": route_hashes,
        },
        "shape": {
            "n_experts_per_layer": n_experts,
            "top_k": int(layer_top_k),
            "captured_layers": layers,
            "expected_layers": list(expected_layers),
            "captured_layer_count": len(layers),
            "expected_layer_count": len(expected_layers),
            "traced_key_count": traced_key_count,
            "expected_key_count": expected_key_count,
        },
        "format_bytes_per_expert": FORMAT_BYTES,
        "protected_keys": [[layer, expert] for layer, expert in protected_ranked],
        "layers": layer_reports,
        "capacity_plans": capacity_plans,
    }
    if output.exists() or output.with_suffix(".md").exists():
        raise FileExistsError(f"refusing to overwrite planner output: {output}")
    _atomic_text(output, json.dumps(report, indent=2, sort_keys=True) + "\n")
    _atomic_text(output.with_suffix(".md"), render_markdown(report))
    return report


def render_markdown(report: dict) -> str:
    shape = report["shape"]
    lines = [
        "# DeepSeek V4.1 domain expert plan",
        "",
        f"Status: **{report['status']}**. Promotion allowed: **{str(report['promotion_allowed']).lower()}**.",
        "",
        f"Run: `{report['source']['run_id']}`",
        "",
        f"Captured {shape['captured_layer_count']} of {shape['expected_layer_count']} layers and {shape['traced_key_count']} of {shape['expected_key_count']} `(layer, expert)` keys.",
        "",
        "No expert is approved for omission. Unselected traced experts remain streamed; untraced experts remain unknown.",
        "",
        "## Ranking stability",
        "",
        "| layer | used | general top-25% Jaccard median/min | coder | boundary | protected |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for layer in shape["captured_layers"]:
        entry = report["layers"][str(layer)]
        stability = entry["ranking_stability"]
        def pair(name):
            value = stability[name]
            return f"{value['jaccard_median']:.3f}/{value['jaccard_min']:.3f}"
        lines.append(f"| {layer} | {entry['used_experts']} | {pair('general')} | {pair('coder')} | {pair('boundary')} | {len(entry['protected_experts'])} |")
    lines.extend(["", "## Capacity projections", "", "| arena | format | slots | traced resident | pending capacity | all contribution coverage | coder | boundary |", "|---|---|---:|---:|---:|---:|---:|---:|"])
    for arena_name, formats in report["capacity_plans"].items():
        for format_name, plan in formats.items():
            coverage = plan["coverage"]
            lines.append(
                f"| {arena_name} | {format_name} | {plan['model_slot_capacity']} | {plan['selected_traced_keys']} | "
                f"{plan['unallocated_capacity_pending_untraced_layers']} | {coverage['all']['contribution_coverage']:.3f} | "
                f"{coverage['coder']['contribution_coverage']:.3f} | {coverage['boundary']['contribution_coverage']:.3f} |"
            )
    lines.extend(["", "CB2 remains experimental; its slot count is a capacity projection, not a quality or pruning claim.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--n-experts", type=int, default=DEFAULT_N_EXPERTS)
    parser.add_argument("--expected-layers", type=parse_layer_range, default=DEFAULT_EXPECTED_LAYERS)
    parser.add_argument("--protect-per-layer", type=int, default=DEFAULT_PROTECT_PER_LAYER)
    parser.add_argument("--stability-top-k", type=int, default=DEFAULT_STABILITY_TOP_K)
    parser.add_argument("--arenas", type=parse_arenas, default=dict(DEFAULT_ARENAS))
    args = parser.parse_args()
    report = plan_experts(
        args.capture,
        args.output,
        n_experts=args.n_experts,
        expected_layers=args.expected_layers,
        protect_per_layer=args.protect_per_layer,
        stability_top_k=args.stability_top_k,
        arenas=args.arenas,
    )
    print(json.dumps({
        "status": report["status"],
        "promotion_allowed": report["promotion_allowed"],
        "captured_layers": report["shape"]["captured_layer_count"],
        "protected_keys": len(report["protected_keys"]),
        "output": str(args.output.resolve()),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
