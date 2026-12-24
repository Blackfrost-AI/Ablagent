"""Format-aware scale-preserving quantized tensor codecs (pure NumPy).

Zero GPU required for CPU qualification and unit testing. Enforces:
- ``shrunk_blocks == 0`` (preserve-or-grow block scales)
- ``nonfinite_count == 0`` (strict rejection of NaN/Inf codes and scales)
- exact ``alpha = 0`` round-trip bit-identity (including signed zeros ``+0.0`` / ``-0.0``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ablagent.errors import ValidationError

_UE8M0_BIAS = 127
_E4M3FN_MAX = 448.0


class CodecError(ValidationError):
    """Raised when quantized codes, scales, or round-trip invariants are violated."""


@dataclass(frozen=True)
class CodecAuditResult:
    """Audit summary for a codec encode or round-trip verification call."""

    codec_id: str
    grown_blocks: int
    shrunk_blocks: int
    nonfinite_count: int
    rel_l2_error: float
    max_abs_error: float
    alpha0_bit_exact: bool


@runtime_checkable
class TensorCodec(Protocol):
    """Protocol for format-aware block-scaled quantized weight codecs."""

    name: str
    block_shape: tuple[int, int]

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray: ...

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]: ...

    def verify_roundtrip(self, codes: np.ndarray, scales: np.ndarray) -> CodecAuditResult: ...


def _build_e4m3fn_codebook_fp64() -> np.ndarray:
    values = np.empty(256, dtype=np.float64)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0:
            mag = float(man) * (2.0**-9)
        elif exp == 0x0F and man == 0x07:
            mag = float("nan")
        else:
            mag = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        values[code] = sign * mag
    return values


E4M3FN_CODEBOOK_FP64 = _build_e4m3fn_codebook_fp64()
_FINITE_CODES = np.flatnonzero(np.isfinite(E4M3FN_CODEBOOK_FP64)).astype(np.uint8)
_SORT_ORDER = np.argsort(E4M3FN_CODEBOOK_FP64[_FINITE_CODES], kind="stable")
_SORTED_CODES = _FINITE_CODES[_SORT_ORDER]
_SORTED_VALUES = E4M3FN_CODEBOOK_FP64[_SORTED_CODES]


def _nearest_e4m3fn_codes(values_f64: np.ndarray, orig_codes: np.ndarray | None) -> np.ndarray:
    flat = values_f64.reshape(-1)
    pos = np.searchsorted(_SORTED_VALUES, flat, side="left")
    lo = np.clip(pos - 1, 0, len(_SORTED_VALUES) - 1)
    hi = np.clip(pos, 0, len(_SORTED_VALUES) - 1)
    lo_err = np.abs(flat - _SORTED_VALUES[lo])
    hi_err = np.abs(flat - _SORTED_VALUES[hi])
    choose_hi = hi_err < lo_err
    selected = _SORTED_CODES[np.where(choose_hi, hi, lo)].copy()
    best_err = np.where(choose_hi, hi_err, lo_err)
    if orig_codes is not None:
        orig_arr = np.ascontiguousarray(orig_codes).view(np.uint8)
        if orig_arr.shape != values_f64.shape:
            raise CodecError(
                f"orig_codes shape {orig_arr.shape} != values shape {values_f64.shape}"
            )
        orig = orig_arr.reshape(-1)
        orig_vals = E4M3FN_CODEBOOK_FP64[orig]
        if not np.isfinite(orig_vals).all():
            raise CodecError("orig_codes contain E4M3FN NaN byte (0x7F/0xFF)")
        # Preserve original code on ties (including +0.0 vs -0.0) for bit-exact alpha=0.
        tied = np.abs(flat - orig_vals) <= best_err
        selected[tied] = orig[tied]
    return selected.reshape(values_f64.shape)


def _error_metrics(ref: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = rec - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0.0 else 0.0
    return rel_l2, max_abs


def _check_ue8m0_scales(scales_u8: np.ndarray) -> None:
    if np.any(scales_u8 == 255):
        raise CodecError("UE8M0 scales contain NaN byte (255)")


def _check_e4m3_codes(codes_u8: np.ndarray) -> None:
    vals = E4M3FN_CODEBOOK_FP64[codes_u8]
    if not np.isfinite(vals).all():
        raise CodecError("E4M3FN codes contain NaN byte (0x7F/0xFF)")


class MXFP8Block32Codec:
    """OCP MXFP8 codec: ``F8_E4M3`` weights with ``[1, 32]`` ``U8`` ``UE8M0`` scales.

    Uses ``mse_opt`` preserve-or-grow scale updates by default: a ``+1`` scale
    exponent jump is accepted only when block MSE strictly improves versus the
    original scale exponent. Guarantees ``shrunk_blocks == 0``,
    ``nonfinite_count == 0``, and exact ``alpha = 0`` bit-identity.
    """

    name: str = "mxfp8_e4m3_ue8m0_1x32"
    block_shape: tuple[int, int] = (1, 32)

    def _validate_shapes(self, codes: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
        if codes.ndim != 2 or scales.ndim != 2:
            raise CodecError(f"expected 2D codes and scales, got {codes.shape}, {scales.shape}")
        m, k = codes.shape
        if k % 32 != 0:
            raise CodecError(f"K={k} must be divisible by 32 for MXFP8 [1, 32]")
        expected = (m, k // 32)
        if scales.shape != expected:
            raise CodecError(f"scale shape {scales.shape} != expected {expected}")
        return m, k

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        scales_u8 = np.ascontiguousarray(scales).view(np.uint8)
        self._validate_shapes(codes_u8, scales_u8)
        _check_ue8m0_scales(scales_u8)
        _check_e4m3_codes(codes_u8)
        vals = E4M3FN_CODEBOOK_FP64[codes_u8]
        s_f64 = np.exp2(scales_u8.astype(np.float64) - float(_UE8M0_BIAS))
        return vals * np.repeat(s_f64, 32, axis=1)

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
        row_chunk: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        vals = np.asarray(values, dtype=np.float64)
        orig_s = np.ascontiguousarray(orig_scales).view(np.uint8)
        if vals.ndim != 2:
            raise CodecError(f"values must be 2D, got shape {vals.shape}")
        nonfinite_in = int(np.sum(~np.isfinite(vals)))
        if nonfinite_in != 0:
            raise CodecError(f"values contain {nonfinite_in} non-finite element(s)")
        m, k = vals.shape
        if k % 32 != 0 or orig_s.shape != (m, k // 32):
            raise CodecError(f"shape mismatch: values={vals.shape}, orig_scales={orig_s.shape}")
        _check_ue8m0_scales(orig_s)

        blk = vals.reshape(m, k // 32, 32)
        amax = np.max(np.abs(blk), axis=2)
        zero_mask = amax == 0.0
        safe_amax = np.where(zero_mask, 1.0, amax)
        req_exp = np.ceil(np.log2(safe_amax / _E4M3FN_MAX)).astype(np.int32)
        req_biased = np.where(zero_mask, np.int32(0), req_exp + np.int32(_UE8M0_BIAS))
        if int(req_biased.max()) > 254:
            raise CodecError(f"required UE8M0 scale exceeds 254: max={int(req_biased.max())}")
        req_biased = np.maximum(np.int32(0), req_biased)
        new_scales = np.maximum(orig_s, req_biased.astype(np.uint8))
        if mse_opt:
            step1 = new_scales.astype(np.int32) == (orig_s.astype(np.int32) + 1)
            if np.any(step1):
                idx_m, idx_b = np.nonzero(step1)
                sub_blk = blk[idx_m, idx_b]
                s0 = np.exp2(orig_s[idx_m, idx_b].astype(np.float64) - float(_UE8M0_BIAS))[:, None]
                s1 = s0 * 2.0
                c0 = _nearest_e4m3fn_codes(np.clip(sub_blk / s0, -_E4M3FN_MAX, _E4M3FN_MAX), None)
                c1 = _nearest_e4m3fn_codes(np.clip(sub_blk / s1, -_E4M3FN_MAX, _E4M3FN_MAX), None)
                q0 = E4M3FN_CODEBOOK_FP64[c0] * s0
                q1 = E4M3FN_CODEBOOK_FP64[c1] * s1
                mse0 = np.sum((sub_blk - q0) ** 2, axis=1)
                mse1 = np.sum((sub_blk - q1) ** 2, axis=1)
                keep0 = mse0 <= mse1
                new_scales[idx_m[keep0], idx_b[keep0]] = orig_s[idx_m[keep0], idx_b[keep0]]

        grown = int(np.sum(new_scales > orig_s))
        shrunk = int(np.sum(new_scales < orig_s))
        if shrunk != 0:
            raise CodecError(f"preserve-or-grow invariant broken: shrunk_blocks={shrunk}")

        s_f64 = np.exp2(new_scales.astype(np.float64) - float(_UE8M0_BIAS))
        codes_out = np.empty((m, k), dtype=np.uint8)
        for r0 in range(0, m, row_chunk):
            r1 = min(r0 + row_chunk, m)
            s_exp = np.repeat(s_f64[r0:r1], 32, axis=1)
            normed = np.clip(vals[r0:r1] / s_exp, -_E4M3FN_MAX, _E4M3FN_MAX)
            orig_slice = None if orig_codes is None else orig_codes[r0:r1]
            codes_out[r0:r1] = _nearest_e4m3fn_codes(normed, orig_slice)

        rec = self.decode_fp64(codes_out, new_scales)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"encoded output contains {nonfinite_out} non-finite element(s)")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_codes is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_scales, orig_s)
            and np.array_equal(codes_out, np.ascontiguousarray(orig_codes).view(np.uint8))
        )
        return (
            codes_out,
            new_scales,
            CodecAuditResult(
                codec_id=self.name,
                grown_blocks=grown,
                shrunk_blocks=shrunk,
                nonfinite_count=nonfinite_out,
                rel_l2_error=rel_l2,
                max_abs_error=max_abs,
                alpha0_bit_exact=bit_exact,
            ),
        )

    def verify_roundtrip(self, codes: np.ndarray, scales: np.ndarray) -> CodecAuditResult:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        scales_u8 = np.ascontiguousarray(scales).view(np.uint8)
        decoded = self.decode_fp64(codes_u8, scales_u8)
        _rt_c, _rt_s, audit = self.encode(decoded, scales_u8, orig_codes=codes_u8, mse_opt=True)
        if not audit.alpha0_bit_exact:
            raise CodecError(f"{self.name} alpha=0 round-trip was not bit-exact")
        return audit


class FP8Block32x32Codec:
    """Blockwise FP8 codec: ``F8_E4M3`` weights with ``[32, 32]`` scales.

    Supports both ``uint8`` ``UE8M0`` exponent scales (bias 127, NaN=255) and
    ``float32`` positive block scales (``preserve_or_grow_v1``). Guarantees
    ``shrunk_blocks == 0``, ``nonfinite_count == 0``, and exact ``alpha = 0``
    bit-identity (including signed zeros).
    """

    name: str = "fp8_e4m3_block_32x32"
    block_shape: tuple[int, int] = (32, 32)

    def _validate_shapes(self, codes: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
        if codes.ndim != 2 or scales.ndim != 2:
            raise CodecError(f"expected 2D codes and scales, got {codes.shape}, {scales.shape}")
        m, k = codes.shape
        if m % 32 != 0 or k % 32 != 0:
            raise CodecError(f"shape ({m}, {k}) must be divisible by 32 along both axes")
        expected = (m // 32, k // 32)
        if scales.shape != expected:
            raise CodecError(f"scale shape {scales.shape} != expected {expected}")
        return m, k

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        self._validate_shapes(codes_u8, scales)
        _check_e4m3_codes(codes_u8)
        vals = E4M3FN_CODEBOOK_FP64[codes_u8]
        if scales.dtype == np.uint8:
            _check_ue8m0_scales(scales)
            s_f64 = np.exp2(scales.astype(np.float64) - float(_UE8M0_BIAS))
        elif scales.dtype in (np.float32, np.float64):
            s_f64 = np.asarray(scales, dtype=np.float64)
            if not np.isfinite(s_f64).all() or np.any(s_f64 <= 0.0):
                raise CodecError("float block scales must be finite and strictly positive")
        else:
            raise CodecError(f"unsupported scale dtype {scales.dtype}; expected uint8 or float32")
        s_exp = np.repeat(np.repeat(s_f64, 32, axis=0), 32, axis=1)
        return vals * s_exp

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        vals = np.asarray(values, dtype=np.float64)
        if vals.ndim != 2:
            raise CodecError(f"values must be 2D, got shape {vals.shape}")
        nonfinite_in = int(np.sum(~np.isfinite(vals)))
        if nonfinite_in != 0:
            raise CodecError(f"values contain {nonfinite_in} non-finite element(s)")
        m, k = vals.shape
        if m % 32 != 0 or k % 32 != 0:
            raise CodecError(f"shape ({m}, {k}) must be divisible by 32 along both axes")
        if orig_scales.shape != (m // 32, k // 32):
            raise CodecError(f"scale shape {orig_scales.shape} != expected {(m // 32, k // 32)}")

        blk = (
            vals.reshape(m // 32, 32, k // 32, 32)
            .transpose(0, 2, 1, 3)
            .reshape(m // 32, k // 32, 1024)
        )
        amax = np.max(np.abs(blk), axis=2)

        if orig_scales.dtype == np.uint8:
            orig_s = np.ascontiguousarray(orig_scales).view(np.uint8)
            _check_ue8m0_scales(orig_s)
            zero_mask = amax == 0.0
            safe_amax = np.where(zero_mask, 1.0, amax)
            req_exp = np.ceil(np.log2(safe_amax / _E4M3FN_MAX)).astype(np.int32)
            req_biased = np.where(zero_mask, np.int32(0), req_exp + np.int32(_UE8M0_BIAS))
            if int(req_biased.max()) > 254:
                raise CodecError(f"required UE8M0 scale exceeds 254: max={int(req_biased.max())}")
            req_biased = np.maximum(np.int32(0), req_biased)
            new_scales = np.maximum(orig_s, req_biased.astype(np.uint8))
            if mse_opt:
                step1 = new_scales.astype(np.int32) == (orig_s.astype(np.int32) + 1)
                if np.any(step1):
                    idx_r, idx_c = np.nonzero(step1)
                    sub_blk = blk[idx_r, idx_c]
                    s0 = np.exp2(orig_s[idx_r, idx_c].astype(np.float64) - float(_UE8M0_BIAS))[
                        :, None
                    ]
                    s1 = s0 * 2.0
                    c0 = _nearest_e4m3fn_codes(
                        np.clip(sub_blk / s0, -_E4M3FN_MAX, _E4M3FN_MAX), None
                    )
                    c1 = _nearest_e4m3fn_codes(
                        np.clip(sub_blk / s1, -_E4M3FN_MAX, _E4M3FN_MAX), None
                    )
                    q0 = E4M3FN_CODEBOOK_FP64[c0] * s0
                    q1 = E4M3FN_CODEBOOK_FP64[c1] * s1
                    mse0 = np.sum((sub_blk - q0) ** 2, axis=1)
                    mse1 = np.sum((sub_blk - q1) ** 2, axis=1)
                    keep0 = mse0 <= mse1
                    new_scales[idx_r[keep0], idx_c[keep0]] = orig_s[idx_r[keep0], idx_c[keep0]]
            grown = int(np.sum(new_scales > orig_s))
            shrunk = int(np.sum(new_scales < orig_s))
            s_f64 = np.exp2(new_scales.astype(np.float64) - float(_UE8M0_BIAS))
        elif orig_scales.dtype in (np.float32, np.float64):
            orig_s = np.ascontiguousarray(orig_scales)
            orig_s64 = orig_s.astype(np.float64)
            if not np.isfinite(orig_s64).all() or np.any(orig_s64 <= 0.0):
                raise CodecError("float block scales must be finite and strictly positive")
            req_s64 = amax / _E4M3FN_MAX
            # preserve_or_grow_v1: keep exact original scale bit-pattern unless growth required.
            grow_mask = req_s64 > orig_s64
            new_scales = np.where(grow_mask, req_s64.astype(orig_s.dtype), orig_s)
            if np.any(new_scales < orig_s):
                # Float32 rounding edge case: bump up one ULP if cast rounded below orig.
                new_scales = np.maximum(new_scales, orig_s)
            grown = int(np.sum(new_scales > orig_s))
            shrunk = int(np.sum(new_scales < orig_s))
            s_f64 = new_scales.astype(np.float64)
        else:
            raise CodecError(
                f"unsupported scale dtype {orig_scales.dtype}; expected uint8 or float32"
            )

        if shrunk != 0:
            raise CodecError(f"preserve-or-grow invariant broken: shrunk_blocks={shrunk}")

        s_exp = np.repeat(np.repeat(s_f64, 32, axis=0), 32, axis=1)
        normed = np.clip(vals / s_exp, -_E4M3FN_MAX, _E4M3FN_MAX)
        codes_out = _nearest_e4m3fn_codes(normed, orig_codes)
        rec = self.decode_fp64(codes_out, new_scales)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"encoded output contains {nonfinite_out} non-finite element(s)")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_codes is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_scales, orig_s)
            and np.array_equal(codes_out, np.ascontiguousarray(orig_codes).view(np.uint8))
        )
        return (
            codes_out,
            new_scales,
            CodecAuditResult(
                codec_id=self.name,
                grown_blocks=grown,
                shrunk_blocks=shrunk,
                nonfinite_count=nonfinite_out,
                rel_l2_error=rel_l2,
                max_abs_error=max_abs,
                alpha0_bit_exact=bit_exact,
            ),
        )

    def verify_roundtrip(self, codes: np.ndarray, scales: np.ndarray) -> CodecAuditResult:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        decoded = self.decode_fp64(codes_u8, scales)
        _rt_c, _rt_s, audit = self.encode(decoded, scales, orig_codes=codes_u8, mse_opt=True)
        if not audit.alpha0_bit_exact:
            raise CodecError(f"{self.name} alpha=0 round-trip was not bit-exact")
        return audit


def run_codec_self_test() -> dict[str, Any]:
    """Verify preserve-or-grow, mse_opt, and alpha=0 bit-identity on both codecs."""
    rng = np.random.default_rng(42)
    m, k = 64, 128
    orig_codes = rng.choice(_FINITE_CODES, size=(m, k)).astype(np.uint8)
    orig_codes[0, :16] = 0x00  # +0.0
    orig_codes[0, 16:32] = 0x80  # -0.0

    # MXFP8 [1, 32] UE8M0
    mx = MXFP8Block32Codec()
    s_mx = rng.integers(110, 117, size=(m, k // 32), dtype=np.uint8)
    rt_mx = mx.verify_roundtrip(orig_codes, s_mx)

    c_edge = orig_codes.copy()
    c_edge[7, 0] = 0x7E  # +448.0
    dec_edge = mx.decode_fp64(c_edge, s_mx)
    nudge = dec_edge.copy()
    nudge[7, 0] *= 1.005  # 450.24 -> raw grows, mse_opt keeps original scale
    _, _, a_std = mx.encode(nudge, s_mx, orig_codes=c_edge, mse_opt=False)
    _, _, a_mse = mx.encode(nudge, s_mx, orig_codes=c_edge, mse_opt=True)
    mx_mse_ok = bool(
        a_std.grown_blocks == 1 and a_mse.grown_blocks == 0 and a_mse.shrunk_blocks == 0
    )

    # FP8 [32, 32] UE8M0 & float32
    fp8 = FP8Block32x32Codec()
    s_u8 = rng.integers(110, 117, size=(m // 32, k // 32), dtype=np.uint8)
    rt_fp8_u8 = fp8.verify_roundtrip(orig_codes, s_u8)
    s_f32 = rng.uniform(0.01, 0.25, size=(m // 32, k // 32)).astype(np.float32)
    rt_fp8_f32 = fp8.verify_roundtrip(orig_codes, s_f32)

    checks = {
        "mxfp8_1x32_alpha0_bit_exact": rt_mx.alpha0_bit_exact,
        "mxfp8_1x32_mse_opt_prevents_spurious_growth": mx_mse_ok,
        "fp8_32x32_ue8m0_alpha0_bit_exact": rt_fp8_u8.alpha0_bit_exact,
        "fp8_32x32_f32_alpha0_bit_exact": rt_fp8_f32.alpha0_bit_exact,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "codecs": {
            mx.name: {"alpha0_bit_exact": rt_mx.alpha0_bit_exact, "mse_opt_ok": mx_mse_ok},
            f"{fp8.name}:ue8m0": {"alpha0_bit_exact": rt_fp8_u8.alpha0_bit_exact},
            f"{fp8.name}:float32": {"alpha0_bit_exact": rt_fp8_f32.alpha0_bit_exact},
        },
    }
