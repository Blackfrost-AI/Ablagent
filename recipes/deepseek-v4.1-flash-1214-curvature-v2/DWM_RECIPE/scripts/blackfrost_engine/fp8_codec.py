"""DeepSeek V4.1 native E4M3FN + UE8M0 block-FP8 codec.

The checkpoint stores one E4M3FN code per weight and one unsigned E8M0
power-of-two scale per 32x32 block.  This is specific to the producer layout
declared by ``deepseek-ai/DeepSeek-V4.1-Flash``; it is not the 128x128 BF16
scale layout used by other FP8 checkpoints.
"""

from __future__ import annotations

from typing import Any

import numpy as np


BLOCK_SIZE = 32


class FP8CodecError(RuntimeError):
    pass


def _build_e4m3fn_codebook() -> np.ndarray:
    values = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exponent = (code >> 3) & 0x0F
        mantissa = code & 0x07
        if exponent == 0:
            value = np.float32(mantissa) * np.float32(2.0 ** -9)
        elif exponent == 0x0F and mantissa == 0x07:
            value = np.float32(np.nan)
        else:
            value = np.float32(1.0 + mantissa / 8.0) * np.float32(2.0 ** (exponent - 7))
        values[code] = np.float32(sign) * value
    return values


E4M3FN_CODEBOOK = _build_e4m3fn_codebook()
_FINITE_CODES = np.flatnonzero(np.isfinite(E4M3FN_CODEBOOK)).astype(np.uint8)
_SORT_ORDER = np.argsort(E4M3FN_CODEBOOK[_FINITE_CODES], kind="stable")
_SORTED_CODES = _FINITE_CODES[_SORT_ORDER]
_SORTED_VALUES = E4M3FN_CODEBOOK[_SORTED_CODES]


def ue8m0_to_float(scales: np.ndarray) -> np.ndarray:
    raw = np.ascontiguousarray(scales).view(np.uint8)
    return np.exp2(raw.astype(np.float32) - np.float32(127.0))


def _validate_shapes(codes: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
    if codes.ndim != 2 or scales.ndim != 2:
        raise FP8CodecError(f"codes/scales must be rank 2, got {codes.shape} and {scales.shape}")
    rows, cols = codes.shape
    expected = ((rows + BLOCK_SIZE - 1) // BLOCK_SIZE,
                (cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    if scales.shape != expected:
        raise FP8CodecError(f"scale shape {scales.shape} does not match weight {codes.shape}")
    return rows, cols


def _expanded_scales(scales: np.ndarray, rows: int, cols: int) -> np.ndarray:
    values = ue8m0_to_float(scales)
    if np.any(values == 0) or not np.isfinite(values).all():
        raise FP8CodecError("UE8M0 weight scales must be finite and nonzero")
    return np.repeat(np.repeat(values, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)[:rows, :cols]


def decode_fp8_block(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    codes = np.ascontiguousarray(codes).view(np.uint8)
    scales = np.asarray(scales)
    rows, cols = _validate_shapes(codes, scales)
    values = E4M3FN_CODEBOOK[codes]
    if not np.isfinite(values).all():
        raise FP8CodecError("E4M3FN weight contains a NaN code")
    return values * _expanded_scales(scales, rows, cols)


def _nearest_e4m3fn_codes(values: np.ndarray, original_codes: np.ndarray | None) -> np.ndarray:
    flat = values.reshape(-1)
    positions = np.searchsorted(_SORTED_VALUES, flat, side="left")
    lower = np.clip(positions - 1, 0, len(_SORTED_VALUES) - 1)
    upper = np.clip(positions, 0, len(_SORTED_VALUES) - 1)
    lower_error = np.abs(flat - _SORTED_VALUES[lower])
    upper_error = np.abs(flat - _SORTED_VALUES[upper])
    choose_upper = upper_error < lower_error
    selected = _SORTED_CODES[np.where(choose_upper, upper, lower)].copy()
    best_error = np.where(choose_upper, upper_error, lower_error)
    if original_codes is not None:
        original = np.ascontiguousarray(original_codes).view(np.uint8).reshape(-1)
        original_values = E4M3FN_CODEBOOK[original]
        if not np.isfinite(original_values).all():
            raise FP8CodecError("original E4M3FN codes contain NaN")
        tied = np.abs(flat - original_values) == best_error
        selected[tied] = original[tied]
    return selected.reshape(values.shape)


def encode_fp8_frozen_scales(
    values: np.ndarray,
    scales: np.ndarray,
    *,
    original_codes: np.ndarray | None = None,
    output_dtype: Any = np.uint8,
    row_chunk: int = 64,
) -> np.ndarray:
    """Quantize FP32 values onto the existing 32x32 UE8M0 scale grid.

    Keeping the original code on an equal-distance tie makes alpha-zero
    round trips byte exact, including the two signed-zero encodings. Rows are
    bounded so encoding a full ``wo_b`` does not allocate a tensor-by-codebook
    temporary.
    """
    values = np.asarray(values, dtype=np.float32)
    scales = np.asarray(scales)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise FP8CodecError("values must be one finite rank-2 matrix")
    rows, cols = values.shape
    _validate_shapes(np.empty((rows, cols), dtype=np.uint8), scales)
    if row_chunk < 1:
        raise FP8CodecError("row_chunk must be positive")
    if original_codes is not None:
        original_codes = np.ascontiguousarray(original_codes).view(np.uint8)
        if original_codes.shape != values.shape:
            raise FP8CodecError("original code shape mismatch")
    scale_values = _expanded_scales(scales, rows, cols)
    encoded = np.empty(values.shape, dtype=np.uint8)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        normalized = values[start:stop] / scale_values[start:stop]
        original = None if original_codes is None else original_codes[start:stop]
        encoded[start:stop] = _nearest_e4m3fn_codes(normalized, original)
    return encoded.view(output_dtype)


def encode_ue8m0_block_scales(
    values: np.ndarray,
    *,
    minimum_scales: np.ndarray | None = None,
) -> np.ndarray:
    """Choose covering UE8M0 scales, optionally preserving existing scale floors."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise FP8CodecError("values must be one finite rank-2 matrix")
    rows, cols = values.shape
    row_blocks = (rows + BLOCK_SIZE - 1) // BLOCK_SIZE
    col_blocks = (cols + BLOCK_SIZE - 1) // BLOCK_SIZE
    scales = np.empty((row_blocks, col_blocks), dtype=np.uint8)
    for row_block in range(row_blocks):
        row_start = row_block * BLOCK_SIZE
        row_stop = min(row_start + BLOCK_SIZE, rows)
        for col_block in range(col_blocks):
            col_start = col_block * BLOCK_SIZE
            col_stop = min(col_start + BLOCK_SIZE, cols)
            amax = float(np.max(np.abs(values[row_start:row_stop, col_start:col_stop])))
            if amax == 0.0:
                biased = 0
            else:
                exponent = int(np.ceil(np.log2(amax / 448.0)))
                biased = exponent + 127
                if biased < 0 or biased > 254:
                    raise FP8CodecError(f"block scale exponent is outside finite UE8M0: {exponent}")
            scales[row_block, col_block] = biased
    if minimum_scales is not None:
        minimum_scales = np.ascontiguousarray(minimum_scales).view(np.uint8)
        if minimum_scales.shape != scales.shape:
            raise FP8CodecError(
                f"minimum scale shape {minimum_scales.shape} does not match {scales.shape}"
            )
        scales = np.maximum(scales, minimum_scales)
    return scales


def encode_fp8_dynamic_scales(
    values: np.ndarray,
    *,
    original_codes: np.ndarray | None = None,
    minimum_scales: np.ndarray | None = None,
    output_dtype: Any = np.uint8,
    row_chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    scales = encode_ue8m0_block_scales(values, minimum_scales=minimum_scales)
    codes = encode_fp8_frozen_scales(
        values,
        scales,
        original_codes=original_codes,
        output_dtype=output_dtype,
        row_chunk=row_chunk,
    )
    return codes, scales
