"""Deterministic, hash-pinned subset selection."""

from __future__ import annotations

import hashlib
from typing import Any


def select_items(
    items: list[dict[str, Any]],
    *,
    n: int,
    seed: int,
    suite_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sort by sha256(seed:suite:id), then take the first ``n`` items."""
    if n < 1:
        raise ValueError("subset size must be at least 1")

    def key(item: dict[str, Any]) -> tuple[str, str]:
        ident = str(item["id"])
        digest = hashlib.sha256(f"{seed}:{suite_id}:{ident}".encode()).hexdigest()
        return digest, ident

    ranked = sorted(items, key=key)
    chosen = ranked[: min(n, len(ranked))]
    meta = {
        "seed": seed,
        "algorithm": "sha256(seed:suite_id:id) lexicographic sort, take first n",
        "n_requested": n,
        "n_available": len(items),
        "n_selected": len(chosen),
        "ids": [str(item["id"]) for item in chosen],
    }
    return chosen, meta
