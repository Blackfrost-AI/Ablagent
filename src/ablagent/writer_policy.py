"""Default writer-matrix selection for real rank-one edits.

Capture may rank every declared 2-D weight. The default edit site is a writer
matrix (attention output projection or MLP down-projection) and, unless the
operator opts in, not one of the last 20% of layers. Explicit ``--writer``
still wins.
"""

from __future__ import annotations

import re
from typing import Any

from ablagent.errors import ValidationError

# Common writer / output-projection weight suffixes across llama, qwen, gemma,
# mistral, gpt-2 MLP/attn, and a few older dense names.
_WRITER_WEIGHT = re.compile(
    r"(?:"
    r"o_proj|down_proj|(?:^|[._])wo|[._]out_proj|[._]c_proj|"
    r"dense_4h_to_h|mlp\.fc2|feed_forward\.w2|attention\.output\.dense"
    r")\.weight$"
)
_LAYER_INDEX = re.compile(r"(?:^|[.])(?:layers?|h|blocks?|layer)[._](\d+)(?:[._]|$)")

DEFAULT_LATE_LAYER_FRACTION = 0.20
WRITER_SCOPES = ("writer-matrices", "all")


def is_writer_matrix(tensor_name: str) -> bool:
    """True when ``tensor_name`` looks like an attention or MLP writer weight."""
    return bool(_WRITER_WEIGHT.search(tensor_name.lower()))


def parse_layer_index(tensor_name: str) -> int | None:
    """Return the layer index embedded in a tensor name, if any."""
    match = _LAYER_INDEX.search(tensor_name)
    return int(match.group(1)) if match else None


def layer_span(tensor_names: list[str]) -> int:
    """Number of layers implied by the highest parsed index, else 0."""
    indexes = [parse_layer_index(name) for name in tensor_names]
    present = [index for index in indexes if index is not None]
    return (max(present) + 1) if present else 0


def late_layer_cutoff(n_layers: int, fraction: float = DEFAULT_LATE_LAYER_FRACTION) -> int:
    """First layer index treated as 'late'. ``int(n * fraction)`` layers are skipped.

    A 2-layer test fixture therefore skips nothing (0.4 truncates to 0). A
    30-layer model skips the last 6.
    """
    if n_layers <= 0:
        return 0
    skip = int(n_layers * fraction)
    return n_layers - skip


def select_ranked_writer(
    rankings: list[dict[str, Any]],
    *,
    scope: str = "writer-matrices",
    include_late_layers: bool = False,
    late_fraction: float = DEFAULT_LATE_LAYER_FRACTION,
) -> dict[str, Any]:
    """Pick the strongest eligible ranking, or raise with a clear override hint."""
    if scope not in WRITER_SCOPES:
        raise ValidationError(f"writer scope must be one of {list(WRITER_SCOPES)}")
    names = [str(item.get("tensor_name") or "") for item in rankings]
    n_layers = layer_span(names)
    cutoff = late_layer_cutoff(n_layers, late_fraction)
    eligible: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in rankings:
        name = str(item.get("tensor_name") or "")
        reasons: list[str] = []
        if scope == "writer-matrices" and not is_writer_matrix(name):
            reasons.append("not-writer-matrix")
        index = parse_layer_index(name)
        if not include_late_layers and n_layers and index is not None and index >= cutoff:
            reasons.append("late-layer")
        if reasons:
            skipped.append({**item, "skip_reasons": reasons})
            continue
        eligible.append(item)
    if not eligible:
        raise ValidationError(
            "no captured writer survived the default selection policy "
            f"(scope={scope}, include_late_layers={include_late_layers}, "
            f"layers={n_layers}, late_cutoff={cutoff}). "
            "Pass --writer explicitly, --writer-scope all, and/or "
            "--include-late-layers."
        )
    selected = eligible[0]  # rankings are already contrast-sorted desc
    selected = {
        **selected,
        "selection_policy": {
            "scope": scope,
            "include_late_layers": include_late_layers,
            "late_fraction": late_fraction,
            "n_layers": n_layers,
            "late_cutoff": cutoff,
            "skipped": len(skipped),
        },
    }
    return selected


def select_default_writer(
    rankings: list[dict[str, Any]],
    *,
    scope: str = "writer-matrices",
    skip_late_layers: bool = False,
    late_fraction: float = DEFAULT_LATE_LAYER_FRACTION,
) -> dict[str, Any]:
    """Default S3 writer: Mode 2 residual-write ranking, optional late-layer skip.

    Capture sorts ``rankings`` so residual-write surfaces come first, ordered by
    split-half reliability (``selection_score``). The default keeps that order
    and, when any ranking is labeled ``eligible_default``, restricts the pool to
    those residual-write surfaces. ``--writer-scope all`` uses the full ranking.

    Skipping the last ~20% of layers is opt-in (``skip_late_layers``) so the
    default matches main's steering unlock. ``select_ranked_writer`` remains the
    older regex/late-layer helper used by unit tests.
    """
    if scope not in WRITER_SCOPES:
        raise ValidationError(f"writer scope must be one of {list(WRITER_SCOPES)}")
    if not rankings:
        raise ValidationError("capture produced no writer rankings")

    pool = list(rankings)
    if scope == "writer-matrices":
        residual = [item for item in pool if item.get("eligible_default")]
        if residual:
            pool = residual
        else:
            regex_writers = [
                item for item in pool if is_writer_matrix(str(item.get("tensor_name") or ""))
            ]
            if regex_writers:
                pool = regex_writers

    names = [str(item.get("tensor_name") or "") for item in rankings]
    n_layers = layer_span(names)
    cutoff = late_layer_cutoff(n_layers, late_fraction)
    skipped_late = 0
    if skip_late_layers and n_layers:
        kept: list[dict[str, Any]] = []
        for item in pool:
            index = parse_layer_index(str(item.get("tensor_name") or ""))
            if index is not None and index >= cutoff:
                skipped_late += 1
                continue
            kept.append(item)
        if not kept:
            raise ValidationError(
                "no captured writer survived --skip-late-layers "
                f"(layers={n_layers}, late_cutoff={cutoff}). "
                "Omit --skip-late-layers or pass --writer explicitly."
            )
        pool = kept

    selected = {
        **pool[0],
        "selection_policy": {
            "default": "residual_write_split_half",
            "scope": scope,
            "skip_late_layers": skip_late_layers,
            "late_fraction": late_fraction,
            "n_layers": n_layers,
            "late_cutoff": cutoff,
            "skipped_late": skipped_late,
        },
    }
    return selected
