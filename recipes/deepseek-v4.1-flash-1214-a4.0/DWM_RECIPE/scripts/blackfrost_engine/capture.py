"""Validation and analysis for paired, layer-streamed DWM captures."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np

SITES = ("attn_input", "ffn_input", "layer_end_mean")
ARMS = ("positive", "negative")
_SAFE_KEY = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_json(value) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_pair_records(records: Iterable[dict]) -> list[dict]:
    """Validate and return a canonical sequence list with exactly two arms per pair."""
    out = []
    ids = set()
    pairs: dict[tuple[str, str], set[str]] = {}
    for position, raw in enumerate(records):
        if not isinstance(raw, dict):
            raise ValueError(f"record {position} is not an object")
        missing = {"id", "pair_id", "domain", "arm", "text"} - set(raw)
        if missing:
            raise ValueError(f"record {position} missing {sorted(missing)}")
        record = {key: raw[key] for key in raw}
        for key in ("id", "pair_id", "domain", "arm", "text"):
            if not isinstance(record[key], str) or not record[key]:
                raise ValueError(f"record {position} has invalid {key}")
        if record["id"] in ids:
            raise ValueError(f"duplicate sequence id: {record['id']}")
        ids.add(record["id"])
        if record["arm"] not in ARMS:
            raise ValueError(f"record {record['id']} has invalid arm {record['arm']}")
        for key in ("pair_id", "domain"):
            if not _SAFE_KEY.fullmatch(record[key]):
                raise ValueError(f"record {record['id']} has unsafe {key}: {record[key]}")
        pair = (record["domain"], record["pair_id"])
        arms = pairs.setdefault(pair, set())
        if record["arm"] in arms:
            raise ValueError(f"duplicate {record['arm']} arm for {pair}")
        arms.add(record["arm"])
        out.append(record)
    if not out:
        raise ValueError("paired corpus is empty")
    bad = {pair: sorted(arms) for pair, arms in pairs.items() if arms != set(ARMS)}
    if bad:
        raise ValueError(f"incomplete pairs: {bad}")
    domain_counts: dict[str, int] = {}
    for domain, _pair_id in pairs:
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
    too_small = {domain: count for domain, count in domain_counts.items() if count < 2}
    if too_small:
        raise ValueError(f"each domain needs at least two pairs: {too_small}")
    return out


def cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numer = np.einsum("ij,ij->i", left, right, dtype=np.float64)
    denom = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)


def analyze_domain_site(pair_deltas: np.ndarray) -> dict[str, np.ndarray]:
    """Analyze pair deltas shaped [pair, layer, hidden] using float64 means."""
    if pair_deltas.ndim != 3 or pair_deltas.shape[0] < 2:
        raise ValueError(f"bad pair delta shape: {pair_deltas.shape}")
    if not np.isfinite(pair_deltas).all():
        raise ValueError("pair deltas contain non-finite values")
    delta = pair_deltas.astype(np.float64, copy=False).mean(axis=0)
    norms = np.linalg.norm(delta, axis=1)
    valid = norms > 1e-12
    directions = np.zeros_like(delta)
    directions[valid] = delta[valid] / norms[valid, None]
    split = pair_deltas.shape[0] // 2
    if split == 0 or split == pair_deltas.shape[0]:
        raise ValueError("cannot form split halves")
    rng = np.random.default_rng(0)
    partitions = []
    seen = set()
    target = min(32, max(1, 2 ** pair_deltas.shape[0]))
    attempts = 0
    while len(partitions) < target and attempts < 4096:
        attempts += 1
        left = tuple(sorted(rng.permutation(pair_deltas.shape[0])[:split].tolist()))
        right = tuple(index for index in range(pair_deltas.shape[0]) if index not in left)
        canonical = min(left, right) if len(left) == len(right) else left
        if canonical in seen:
            continue
        seen.add(canonical)
        first = pair_deltas[list(left)].astype(np.float64, copy=False).mean(axis=0)
        second = pair_deltas[list(right)].astype(np.float64, copy=False).mean(axis=0)
        partitions.append(cosine_rows(first, second))
    split_samples = np.stack(partitions)
    split_half = np.median(split_samples, axis=0)
    centered = pair_deltas.astype(np.float64, copy=False) - delta[None, :, :]
    scatter = np.sqrt(np.mean(np.sum(centered * centered, axis=2), axis=0))
    effect = norms / np.maximum(scatter, 1e-12)
    adjacent = cosine_rows(directions[:-1], directions[1:]) if len(directions) > 1 else np.empty(0)
    return {
        "direction": directions.astype(np.float32),
        "valid_mask": valid.astype(np.uint8),
        "mean_delta": delta.astype(np.float32),
        "difference_norm": norms.astype(np.float32),
        "split_half_cosine": split_half.astype(np.float32),
        "split_half_cosines": split_samples.astype(np.float32),
        "split_half_cosine_min": split_samples.min(axis=0).astype(np.float32),
        "effect_size": effect.astype(np.float32),
        "adjacent_cosine": adjacent.astype(np.float32),
    }


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def analyze_capture(run_dir: str | Path, output: str | Path) -> dict:
    """Build a direction bank and report from completed per-layer capture files."""
    run_dir, output = Path(run_dir), Path(output)
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    records = validate_pair_records(meta["corpus_records"])
    layer_files = sorted(
        (run_dir / "activations").glob("layer*.npz"),
        key=lambda path: int(path.stem.removeprefix("layer")),
    )
    if not layer_files:
        raise ValueError("no activation layers found")
    layers = [int(path.stem.removeprefix("layer")) for path in layer_files]
    sequence_ids = [record["id"] for record in records]
    by_layer: dict[str, list[np.ndarray]] = {site: [] for site in SITES}
    layer_hashes = {}
    for path in layer_files:
        with np.load(path, allow_pickle=False) as data:
            observed_ids = data["sequence_id"].tolist()
            if observed_ids != sequence_ids:
                raise ValueError(f"sequence order mismatch in {path}")
            for site in SITES:
                values = data[site].astype(np.float32)
                if values.shape[0] != len(records) or values.ndim != 2:
                    raise ValueError(f"bad {site} shape in {path}: {values.shape}")
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite {site} values in {path}")
                by_layer[site].append(values)
        layer_hashes[path.name] = sha256_file(path)

    domains = sorted({record["domain"] for record in records})
    arrays: dict[str, np.ndarray] = {"layers": np.asarray(layers, dtype=np.int16)}
    report_domains = {}
    domain_directions = {}
    for domain in domains:
        pair_ids = sorted({record["pair_id"] for record in records if record["domain"] == domain})
        report_domains[domain] = {"pair_count": len(pair_ids), "sites": {}}
        site_directions = {}
        for site in SITES:
            layer_values = np.stack(by_layer[site], axis=1)  # [sequence, layer, hidden]
            deltas = []
            for pair_id in pair_ids:
                positions = {
                    record["arm"]: index
                    for index, record in enumerate(records)
                    if record["domain"] == domain and record["pair_id"] == pair_id
                }
                deltas.append(layer_values[positions["positive"]] - layer_values[positions["negative"]])
            pair_deltas = np.stack(deltas).astype(np.float32)
            stats = analyze_domain_site(pair_deltas)
            prefix = f"{domain}__{site}"
            arrays[f"pair_deltas__{prefix}"] = pair_deltas
            for name, value in stats.items():
                arrays[f"{name}__{prefix}"] = value
            site_directions[site] = stats["direction"]
            domain_directions[(domain, site)] = stats["direction"]
            direction_norms = np.linalg.norm(stats["direction"], axis=1)
            valid = stats["valid_mask"].astype(bool)
            report_domains[domain]["sites"][site] = {
                "difference_norm": stats["difference_norm"].tolist(),
                "effect_size": stats["effect_size"].tolist(),
                "split_half_cosine_median": stats["split_half_cosine"].tolist(),
                "split_half_cosine_min": stats["split_half_cosine_min"].tolist(),
                "split_half_partitions": int(stats["split_half_cosines"].shape[0]),
                "adjacent_cosine": stats["adjacent_cosine"].tolist(),
                "split_half_cosine": stats["split_half_cosine"].tolist(),
                "valid_mask": valid.tolist(),
                "valid_layers": int(valid.sum()),
                "direction_norm_min_valid": float(direction_norms[valid].min()) if valid.any() else 0.0,
                "direction_norm_max_valid": float(direction_norms[valid].max()) if valid.any() else 0.0,
            }
        for left, right in (("layer_end_mean", "attn_input"), ("layer_end_mean", "ffn_input"), ("attn_input", "ffn_input")):
            values = cosine_rows(site_directions[left], site_directions[right]).astype(np.float32)
            arrays[f"site_cosine__{domain}__{left}__{right}"] = values
            report_domains[domain].setdefault("site_cosines", {})[f"{left}__{right}"] = values.tolist()

    domain_cosines = {}
    for left_index, left in enumerate(domains):
        for right in domains[left_index + 1:]:
            key = f"{left}__{right}"
            domain_cosines[key] = {}
            for site in SITES:
                values = cosine_rows(domain_directions[(left, site)], domain_directions[(right, site)]).astype(np.float32)
                arrays[f"domain_cosine__{left}__{right}__{site}"] = values
                domain_cosines[key][site] = values.tolist()

    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite direction bank: {output}")
    _atomic_npz(output, arrays)
    report = {
        "schema_version": 1,
        "status": "captured_analyzed_prototype",
        "method": "paired positive-minus-negative final-prefill-token directions",
        "source_meta": str(meta_path.resolve()),
        "source_meta_sha256": sha256_file(meta_path),
        "capture_layers": layers,
        "capture_files": layer_hashes,
        "domains": report_domains,
        "domain_cosines": domain_cosines,
        "direction_bank": str(output),
        "direction_bank_sha256": sha256_file(output),
        "weights_modified": False,
    }
    _atomic_json(output.with_suffix(".json"), report)
    return report
