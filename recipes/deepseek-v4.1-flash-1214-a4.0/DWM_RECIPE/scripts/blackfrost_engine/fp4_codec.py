"""DeepSeek native packed FP4 + UE8M0 codec primitives.

This module models the checkpoint representation, not CB3. Packed bytes hold
two E2M1 grid codes along K and each group of 32 logical K values has one
UE8M0 power-of-two scale.
"""

from __future__ import annotations

from typing import Any

import numpy as np


FP4_GRID = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
GROUP_SIZE = 32


class FP4CodecError(RuntimeError):
    pass


def unpack_codes(packed: np.ndarray) -> np.ndarray:
    if packed.ndim != 2:
        raise FP4CodecError(f"packed weight must be rank 2, got {packed.shape}")
    raw = np.ascontiguousarray(packed).view(np.uint8)
    codes = np.empty((raw.shape[0], raw.shape[1] * 2), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = raw >> 4
    return codes


def pack_codes(codes: np.ndarray, *, output_dtype: Any = np.int8) -> np.ndarray:
    codes = np.asarray(codes)
    if codes.ndim != 2 or codes.shape[1] % 2:
        raise FP4CodecError(f"FP4 codes must be rank 2 with even K, got {codes.shape}")
    if np.any(codes < 0) or np.any(codes > 15):
        raise FP4CodecError("FP4 codes must be in 0..15")
    codes = codes.astype(np.uint8, copy=False)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return np.ascontiguousarray(packed).view(output_dtype)


def ue8m0_to_float(scales: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(scales).view(np.uint8)
    # Official weight scales are finite UE8M0 powers of two with bias 127.
    return np.exp2(raw.astype(np.float32) - np.float32(127.0))


def _validate_shapes(packed: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
    if packed.ndim != 2 or scales.ndim != 2:
        raise FP4CodecError(f"packed/scales must be rank 2, got {packed.shape} and {scales.shape}")
    rows, logical_k = packed.shape[0], packed.shape[1] * 2
    if scales.shape != (rows, logical_k // GROUP_SIZE) or logical_k % GROUP_SIZE:
        raise FP4CodecError(
            f"scale shape {scales.shape} does not match logical weight {(rows, logical_k)}"
        )
    return rows, logical_k


def decode_fp4(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    _, logical_k = _validate_shapes(packed, scales)
    codes = unpack_codes(packed)
    scale_values = np.repeat(ue8m0_to_float(scales), GROUP_SIZE, axis=1)
    if scale_values.shape[1] != logical_k:
        raise FP4CodecError("expanded scale shape mismatch")
    return FP4_GRID[codes] * scale_values


def encode_fp4_frozen_scales(
    values: np.ndarray,
    scales: np.ndarray,
    *,
    original_codes: np.ndarray | None = None,
    output_dtype: Any = np.int8,
    row_chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32 values onto the existing UE8M0 scale grid.

    `original_codes` is an explicit alpha-zero tie breaker. It preserves the
    two encodings of zero and any equal-distance grid choice without affecting
    a non-tied edit. Rows are processed in bounded chunks so an expert matrix
    never creates an `[N, K, 16]` full-matrix temporary.
    """
    values = np.asarray(values, dtype=np.float32)
    scales = np.asarray(scales)
    if values.ndim != 2 or values.shape[1] % GROUP_SIZE:
        raise FP4CodecError(f"values must be rank 2 with K divisible by 32, got {values.shape}")
    if scales.shape != (values.shape[0], values.shape[1] // GROUP_SIZE):
        raise FP4CodecError(f"scale shape {scales.shape} does not match values {values.shape}")
    if row_chunk < 1:
        raise FP4CodecError("row_chunk must be positive")
    expanded = np.repeat(ue8m0_to_float(scales), GROUP_SIZE, axis=1)
    if np.any(expanded == 0) or not np.isfinite(expanded).all():
        raise FP4CodecError("UE8M0 weight scales must be finite and nonzero")
    if original_codes is not None:
        original_codes = np.asarray(original_codes, dtype=np.uint8)
        if original_codes.shape != values.shape or np.any(original_codes > 15):
            raise FP4CodecError("original code shape/range mismatch")
    codes = np.empty(values.shape, dtype=np.uint8)
    for start in range(0, values.shape[0], row_chunk):
        stop = min(start + row_chunk, values.shape[0])
        normalized = values[start:stop] / expanded[start:stop]
        errors = np.abs(normalized[..., None] - FP4_GRID)
        selected = errors.argmin(axis=-1).astype(np.uint8)
        if original_codes is not None:
            original = original_codes[start:stop]
            original_error = np.take_along_axis(errors, original[..., None], axis=-1)[..., 0]
            best_error = np.take_along_axis(errors, selected[..., None], axis=-1)[..., 0]
            tied = original_error == best_error
            selected[tied] = original[tied]
        codes[start:stop] = selected
    return pack_codes(codes, output_dtype=output_dtype), codes


def relative_l2(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    denom = np.linalg.norm(left)
    return float(np.linalg.norm(left - right) / denom) if denom else float(np.linalg.norm(right))


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denom) if denom else float("nan")
