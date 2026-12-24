"""Format-aware scale-preserving quantized tensor codecs (pure NumPy).

Zero GPU required for CPU qualification and unit testing. Enforces:
- ``shrunk_blocks == 0`` (preserve-or-grow block scales)
- ``nonfinite_count == 0`` (strict rejection of NaN/Inf codes and scales)
- exact ``alpha = 0`` round-trip bit-identity (including signed zeros ``+0.0`` / ``-0.0``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ablagent.errors import ValidationError

_UE8M0_BIAS = 127
_E4M3FN_MAX = 448.0
_E2M1_MAX = 6.0

AbsorptionMode = Literal["nearest", "sr", "sr-stay", "bilateral"]
_ABSORPTION_MODES = frozenset({"nearest", "sr", "sr-stay", "bilateral"})

# OCP MXFP4 (E2M1) 4-bit codebook: codes 0..7 positive (+0.0..+6.0), 8..15 negative (-0.0..-6.0).
E2M1_CODEBOOK_FP64 = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)
# Unique ordered non-duplicate values (excluding -0.0 code 8; tie-break restores -0.0 from orig).
_E2M1_UNIQUE_CODES = np.array(
    [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7],
    dtype=np.uint8,
)
_E2M1_SORTED_VALUES = E2M1_CODEBOOK_FP64[_E2M1_UNIQUE_CODES]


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


def _check_e2m1_codes(codes_u8: np.ndarray) -> None:
    if np.any(codes_u8 > 15):
        raise CodecError(f"E2M1 nibble codes must be in [0, 15], got max={int(codes_u8.max())}")


def _validate_absorption_mode(absorption: str) -> None:
    if absorption not in _ABSORPTION_MODES:
        raise CodecError(
            f"unsupported absorption mode {absorption!r}; expected one of "
            f"{sorted(_ABSORPTION_MODES)}"
        )


def _sr_stay_polish_fp64(
    w_target: np.ndarray,
    idx_sr: np.ndarray,
    idx_alt: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    sorted_vals: np.ndarray,
    subspace_u: np.ndarray,
    *,
    stay_alpha: float = 0.01,
    sweeps: int = 1,
) -> np.ndarray:
    """Zero-shrinkage Stay-Regularized 1-ULP subspace polish around an unbiased SR draw.

    Minimizes ``stay_alpha * ||W_q - W_SR||_F^2 + ||U^T (W_q - W_target)||_F^2``
    strictly within 1-ULP flips ``idx_sr <-> idx_alt``. Never pulls unbiased SR
    flips back toward nearest rounding and never flips exact zero-delta points.
    """
    u64 = np.asarray(subspace_u, dtype=np.float64)
    if u64.ndim == 1:
        u64 = u64[:, None]
    if u64.ndim != 2 or u64.shape[0] != w_target.shape[0]:
        raise CodecError(f"subspace_u shape {u64.shape} incompatible with rows={w_target.shape[0]}")
    if u64.shape[1] == 0:
        return idx_sr

    v_sr = sorted_vals[idx_sr] * sc_exp - off_exp
    v_alt = sorted_vals[idx_alt] * sc_exp - off_exp
    d_base = v_alt - v_sr
    f_stay = float(stay_alpha) * (d_base * d_base)
    us_n2 = np.sum(u64 * u64, axis=1)
    row_order = np.argsort(-us_n2)
    state_alt = np.zeros(w_target.shape, dtype=bool)

    for _ in range(max(1, int(sweeps))):
        w_cur = np.where(state_alt, v_alt, v_sr)
        resid = u64.T @ (w_cur - w_target)
        flips = 0
        for i in row_order:
            un2 = float(us_n2[i])
            if un2 < 1e-12:
                continue
            if not np.any(state_alt[i]):
                d = d_base[i]
                df = f_stay[i]
            else:
                sgn = np.where(state_alt[i], -1.0, 1.0)
                d = d_base[i] * sgn
                df = f_stay[i] * sgn
            u_row = u64[i]
            dj = df + (2.0 * d * (u_row @ resid) + (d * d) * un2)
            sel = np.flatnonzero(dj < -1e-13)
            if sel.size:
                state_alt[i, sel] = ~state_alt[i, sel]
                resid[:, sel] += np.outer(u_row, d[sel])
                flips += int(sel.size)
        if flips == 0:
            break

    return np.where(state_alt, idx_alt, idx_sr)


def _joint_bilateral_1ulp_fp64(
    w_target: np.ndarray,
    idx_init: np.ndarray,
    idx_alt: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    sorted_vals: np.ndarray,
    subspace_u: np.ndarray | None,
    subspace_v: np.ndarray | None,
    *,
    lam_u: float = 40.0,
    lam_v: float = 40.0,
    sweeps: int = 3,
) -> np.ndarray:
    """Deterministic zero-RNG Joint Bilateral 1-ULP Curvature-Lattice Absorber.

    Minimizes simultaneously within 1-ULP flips ``idx_init <-> idx_alt``:
        ||W_q - W_target||_F^2
      + lam_u * ||U^T (W_q - W_target)||_F^2
      + lam_v * ||(W_q - W_target) V||_F^2
    where ``U`` carries target / protected output directions (``Q`` / ``Q_prot``)
    and ``V`` carries high-curvature benign input highway directions (top-k eigenvectors
    of ``H_b``). Cures 4-bit snap-back while preserving ``E_curv / E_euc < 1.0``.
    """
    rows, cols = w_target.shape
    use_u = subspace_u is not None and np.asarray(subspace_u).size > 0 and lam_u > 0.0
    use_v = subspace_v is not None and np.asarray(subspace_v).size > 0 and lam_v > 0.0
    if not (use_u or use_v):
        return idx_init

    u64 = np.empty((rows, 0), dtype=np.float64)
    if use_u:
        u64 = np.asarray(subspace_u, dtype=np.float64)
        if u64.ndim == 1:
            u64 = u64[:, None]
        if u64.ndim != 2 or u64.shape[0] != rows:
            raise CodecError(f"subspace_u shape {u64.shape} incompatible with rows={rows}")

    v64 = np.empty((cols, 0), dtype=np.float64)
    if use_v:
        v64 = np.asarray(subspace_v, dtype=np.float64)
        if v64.ndim == 1:
            v64 = v64[:, None]
        if v64.ndim != 2 or v64.shape[0] != cols:
            raise CodecError(f"subspace_v shape {v64.shape} incompatible with cols={cols}")

    v_init = sorted_vals[idx_init] * sc_exp - off_exp
    v_alt = sorted_vals[idx_alt] * sc_exp - off_exp
    d_base = v_alt - v_init
    f_frob = (v_alt - w_target) ** 2 - (v_init - w_target) ** 2
    u_n2 = np.sum(u64 * u64, axis=1) if use_u else np.zeros(rows, dtype=np.float64)
    v_n2 = np.sum(v64 * v64, axis=1) if use_v else np.zeros(cols, dtype=np.float64)
    row_order = np.argsort(-u_n2) if use_u else np.arange(rows)
    state = np.zeros((rows, cols), dtype=bool)

    for _ in range(max(1, int(sweeps))):
        w_cur = np.where(state, v_alt, v_init)
        r_u = (u64.T @ (w_cur - w_target)) if use_u else None
        r_v = ((w_cur - w_target) @ v64) if use_v else None
        flips = 0
        for i in row_order:
            sgn = np.where(state[i], -1.0, 1.0)
            d = d_base[i] * sgn
            df = f_frob[i] * sgn
            dj_u = (
                lam_u * (2.0 * d * (u64[i] @ r_u) + (d * d) * float(u_n2[i]))
                if use_u and r_u is not None
                else np.zeros(cols, dtype=np.float64)
            )
            if not use_v or r_v is None:
                sel = np.flatnonzero((df + dj_u) < -1e-13)
                if sel.size and r_u is not None:
                    state[i, sel] = ~state[i, sel]
                    r_u[:, sel] += np.outer(u64[i], d[sel])
                    flips += int(sel.size)
                continue
            rv_i = r_v[i]
            dj_v_est = lam_v * (2.0 * d * (v64 @ rv_i) + (d * d) * v_n2)
            cand = np.flatnonzero((df + dj_u + dj_v_est) < -1e-13)
            if cand.size == 0:
                continue
            scores = (df + dj_u + dj_v_est)[cand]
            for j in cand[np.argsort(scores)]:
                dj = float(d[j])
                dj_tot = float(df[j] + dj_u[j]) + lam_v * (
                    2.0 * dj * float(np.dot(v64[j], rv_i)) + (dj * dj) * float(v_n2[j])
                )
                if dj_tot < -1e-13:
                    state[i, j] = not state[i, j]
                    if use_u and r_u is not None:
                        r_u[:, j] += u64[i] * dj
                    rv_i = rv_i + dj * v64[j]
                    flips += 1
            r_v[i] = rv_i
        if flips == 0:
            break

    return np.where(state, idx_alt, idx_init)


def _nearest_e2m1_codes(norm_f64: np.ndarray, orig_codes: np.ndarray | None) -> np.ndarray:
    flat = norm_f64.reshape(-1)
    pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="left")
    lo = np.clip(pos - 1, 0, len(_E2M1_SORTED_VALUES) - 1)
    hi = np.clip(pos, 0, len(_E2M1_SORTED_VALUES) - 1)
    lo_err = np.abs(flat - _E2M1_SORTED_VALUES[lo])
    hi_err = np.abs(flat - _E2M1_SORTED_VALUES[hi])
    choose_hi = hi_err < lo_err
    selected = _E2M1_UNIQUE_CODES[np.where(choose_hi, hi, lo)].copy()
    best_err = np.where(choose_hi, hi_err, lo_err)
    if orig_codes is not None:
        orig_arr = np.ascontiguousarray(orig_codes).view(np.uint8)
        if orig_arr.shape != norm_f64.shape:
            raise CodecError(f"orig_codes shape {orig_arr.shape} != values shape {norm_f64.shape}")
        _check_e2m1_codes(orig_arr)
        orig = orig_arr.reshape(-1)
        orig_vals = E2M1_CODEBOOK_FP64[orig]
        tied = np.abs(flat - orig_vals) <= best_err + 1e-15
        selected[tied] = orig[tied]
    return selected.reshape(norm_f64.shape)


def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized GGML ``get_scale_min_k4`` (`[N, 12]` uint8 -> `[N, 8]` uint8 scales, mins)."""
    q = scales_bytes.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.uint8)
    mn = np.empty((q.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = (q[:, 0:4] & 63).astype(np.uint8)
    mn[:, 0:4] = (q[:, 4:8] & 63).astype(np.uint8)
    sc[:, 4:8] = ((q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)).astype(np.uint8)
    mn[:, 4:8] = ((q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)).astype(np.uint8)
    return sc, mn


def _pack_k4_scales_mins(sc_u8: np.ndarray, mn_u8: np.ndarray) -> np.ndarray:
    """Bit-exact inverse of ``_unpack_k4_scales_mins`` (`[N, 8]` -> `[N, 12]` uint8)."""
    sc = sc_u8.astype(np.uint8) & 63
    mn = mn_u8.astype(np.uint8) & 63
    out = np.empty((sc.shape[0], 12), dtype=np.uint8)
    out[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    out[:, 4:8] = mn[:, 0:4] | ((mn[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return out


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


class MXFP4Block32Codec:
    """Native 4-bit OCP MXFP4 codec: ``E2M1`` nibbles with ``[1, 32]`` ``UE8M0`` scales.

    Enforces all hard DWMIP v1 codec invariants:
    - ``shrunk_blocks == 0`` (preserve-or-grow ``UE8M0`` exponents with ``mse_opt``)
    - ``nonfinite_count == 0`` (rejects NaN/Inf values, UE8M0 ``255``, nibbles ``> 15``)
    - exact ``alpha = 0`` bit-identity including signed zeros (``+0.0`` ``0x0`` vs ``-0.0`` ``0x8``)

    Supports ``absorption="nearest"`` (default) as well as Frozen-Scale Stochastic
    Rounding (``"sr"``) and Stay-Regularized 1-ULP Subspace Polish (``"sr-stay"``)
    to cure 4-bit coherent snap-back during direct in-place editing (CORTEX Paper XIV).
    """

    name: str = "mxfp4_e2m1_ue8m0_1x32"
    block_shape: tuple[int, int] = (1, 32)

    def _validate_shapes(self, codes: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
        if codes.ndim != 2 or scales.ndim != 2:
            raise CodecError(f"expected 2D codes and scales, got {codes.shape}, {scales.shape}")
        m, k = codes.shape
        if k % 32 != 0:
            raise CodecError(f"K={k} must be divisible by 32 for MXFP4 [1, 32]")
        expected = (m, k // 32)
        if scales.shape != expected:
            raise CodecError(f"scale shape {scales.shape} != expected {expected}")
        return m, k

    @staticmethod
    def pack_nibbles(codes: np.ndarray) -> np.ndarray:
        """Pack `[m, k]` E2M1 nibbles (0..15) into GGML/OCP `[m, k // 2]` low/high split bytes."""
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        if c.ndim != 2 or c.shape[1] % 32 != 0:
            raise CodecError(f"expected 2D codes with K divisible by 32, got {c.shape}")
        _check_e2m1_codes(c)
        m, k = c.shape
        blk = c.reshape(m, k // 32, 32)
        packed = (blk[:, :, 0:16] & 0x0F) | ((blk[:, :, 16:32] & 0x0F) << 4)
        return packed.reshape(m, k // 2)

    @staticmethod
    def unpack_nibbles(packed: np.ndarray) -> np.ndarray:
        """Unpack GGML/OCP `[m, k // 2]` low/high split nibble bytes into `[m, k]` codes."""
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        if p.ndim != 2 or p.shape[1] % 16 != 0:
            raise CodecError(f"expected 2D packed bytes with K/2 divisible by 16, got {p.shape}")
        m, kh = p.shape
        blk = p.reshape(m, kh // 16, 16)
        lo = blk & 0x0F
        hi = blk >> 4
        return np.concatenate([lo, hi], axis=2).reshape(m, kh * 2)

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        scales_u8 = np.ascontiguousarray(scales).view(np.uint8)
        self._validate_shapes(codes_u8, scales_u8)
        _check_ue8m0_scales(scales_u8)
        _check_e2m1_codes(codes_u8)
        vals = E2M1_CODEBOOK_FP64[codes_u8]
        s_f64 = np.exp2(scales_u8.astype(np.float64) - float(_UE8M0_BIAS))
        return vals * np.repeat(s_f64, 32, axis=1)

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
        absorption: AbsorptionMode = "nearest",
        seed: int = 42,
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        stay_alpha: float = 0.01,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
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
        if orig_codes is not None:
            orig_c = np.ascontiguousarray(orig_codes).view(np.uint8)
            if orig_c.shape != (m, k):
                raise CodecError(f"orig_codes shape {orig_c.shape} != values shape {vals.shape}")
            _check_e2m1_codes(orig_c)
        else:
            orig_c = None

        blk = vals.reshape(m, k // 32, 32)
        amax = np.max(np.abs(blk), axis=2)
        zero_mask = amax == 0.0
        safe_amax = np.where(zero_mask, 1.0, amax)
        req_exp = np.ceil(np.log2(safe_amax / _E2M1_MAX)).astype(np.int32)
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
                c0 = _nearest_e2m1_codes(np.clip(sub_blk / s0, -_E2M1_MAX, _E2M1_MAX), None)
                c1 = _nearest_e2m1_codes(np.clip(sub_blk / s1, -_E2M1_MAX, _E2M1_MAX), None)
                q0 = E2M1_CODEBOOK_FP64[c0] * s0
                q1 = E2M1_CODEBOOK_FP64[c1] * s1
                mse0 = np.sum((sub_blk - q0) ** 2, axis=1)
                mse1 = np.sum((sub_blk - q1) ** 2, axis=1)
                keep0 = mse0 <= mse1
                new_scales[idx_m[keep0], idx_b[keep0]] = orig_s[idx_m[keep0], idx_b[keep0]]

        grown = int(np.sum(new_scales > orig_s))
        shrunk = int(np.sum(new_scales < orig_s))
        if shrunk != 0:
            raise CodecError(f"preserve-or-grow invariant broken: shrunk_blocks={shrunk}")

        s_f64 = np.exp2(new_scales.astype(np.float64) - float(_UE8M0_BIAS))
        sc_exp = np.repeat(s_f64, 32, axis=1)
        normed = np.clip(vals / sc_exp, -_E2M1_MAX, _E2M1_MAX)

        if absorption == "nearest":
            codes_out = _nearest_e2m1_codes(normed, orig_c)
        elif absorption == "bilateral":
            flat = normed.reshape(-1)
            n_lut = len(_E2M1_SORTED_VALUES)
            pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="right")
            lo = np.clip(pos - 1, 0, n_lut - 1)
            hi = np.clip(pos, 0, n_lut - 1)
            lo_e = np.abs(flat - _E2M1_SORTED_VALUES[lo])
            hi_e = np.abs(flat - _E2M1_SORTED_VALUES[hi])
            exact_hit = np.minimum(lo_e, hi_e) <= 1e-14
            choose_hi = hi_e < lo_e
            idx_near = np.where(choose_hi, hi, lo).reshape(m, k).astype(np.int16)
            idx_alt = (
                np.where(
                    exact_hit,
                    np.where(choose_hi, hi, lo),
                    np.where(choose_hi, lo, hi),
                )
                .reshape(m, k)
                .astype(np.int16)
            )
            idx_out = _joint_bilateral_1ulp_fp64(
                vals,
                idx_near,
                idx_alt,
                sc_exp,
                np.zeros_like(sc_exp),
                _E2M1_SORTED_VALUES,
                subspace_u,
                subspace_v,
                lam_u=lam_u,
                lam_v=lam_v,
                sweeps=max(polish_sweeps, 3),
            )
            codes_out = _E2M1_UNIQUE_CODES[idx_out].copy()
            if orig_c is not None:
                orig_vals = E2M1_CODEBOOK_FP64[orig_c]
                cand_vals = E2M1_CODEBOOK_FP64[codes_out]
                codes_out = np.where(np.abs(cand_vals - orig_vals) <= 1e-15, orig_c, codes_out)
        else:
            flat = normed.reshape(-1)
            n_lut = len(_E2M1_SORTED_VALUES)
            pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="right")
            lo = np.clip(pos - 1, 0, n_lut - 1)
            hi = np.clip(pos, 0, n_lut - 1)
            v_lo = _E2M1_SORTED_VALUES[lo]
            span = _E2M1_SORTED_VALUES[hi] - v_lo
            prob_hi = np.where(
                span > 1e-15,
                np.clip((flat - v_lo) / np.maximum(span, 1e-15), 0.0, 1.0),
                0.0,
            )
            # Exact grid hits (e.g. alpha=0) stay deterministic without burning RNG flips.
            exact_lo = prob_hi <= 1e-14
            exact_hi = prob_hi >= (1.0 - 1e-14)
            rng = np.random.default_rng(int(seed))
            pick_hi = np.where(
                exact_lo,
                False,
                np.where(exact_hi, True, rng.random(flat.shape) < prob_hi),
            )
            idx_sr = np.where(pick_hi, hi, lo).reshape(m, k).astype(np.int16)
            if absorption == "sr-stay" and subspace_u is not None:
                # Exact grid hits keep idx_alt == idx_sr so quiet weights never flip.
                idx_alt_flat = np.where(
                    exact_lo | exact_hi,
                    np.where(pick_hi, hi, lo),
                    np.where(pick_hi, lo, hi),
                )
                idx_alt = idx_alt_flat.reshape(m, k).astype(np.int16)
                idx_out = _sr_stay_polish_fp64(
                    vals,
                    idx_sr,
                    idx_alt,
                    sc_exp,
                    np.zeros_like(sc_exp),
                    _E2M1_SORTED_VALUES,
                    subspace_u,
                    stay_alpha=stay_alpha,
                    sweeps=polish_sweeps,
                )
            else:
                idx_out = idx_sr
            codes_out = _E2M1_UNIQUE_CODES[idx_out].copy()
            if orig_c is not None:
                # Preserve original signed-zero / exact-tie nibbles (+0.0 vs -0.0).
                orig_vals = E2M1_CODEBOOK_FP64[orig_c]
                cand_vals = E2M1_CODEBOOK_FP64[codes_out]
                same_val = np.abs(cand_vals - orig_vals) <= 1e-15
                codes_out = np.where(same_val, orig_c, codes_out)

        rec = self.decode_fp64(codes_out, new_scales)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"encoded output contains {nonfinite_out} non-finite element(s)")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_c is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_scales, orig_s)
            and np.array_equal(codes_out, orig_c)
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


class GGUFQ4KCodec:
    """Native 4-bit GGML ``Q4_K`` super-block codec (256 weights = 8x32 affine 4-bit).

    Operates directly on exact 16-byte GGML ``Q4_K`` headers
    (``d(f16,2) + dmin(f16,2) + scales_mins_6bit(12)``) and `[m, k]` 4-bit integer
    codes in ``[0, 15]`` (with ``pack_ggml_blocks`` / ``unpack_ggml_blocks`` helpers
    for exact 144-byte binary ``.gguf`` super-block payloads).

    Enforces ``shrunk_blocks == 0``, ``nonfinite_count == 0``, exact ``alpha = 0``
    bit-identity, sub-block-local ``mse_opt`` overflow gating, and optional
    Frozen-Scale SR / StayPolish absorption.
    """

    name: str = "gguf_q4_k_affine_256x32"
    block_shape: tuple[int, int] = (1, 256)

    def _validate_shapes(self, codes: np.ndarray, scales: np.ndarray) -> tuple[int, int, int]:
        if codes.ndim != 2 or scales.ndim != 2:
            raise CodecError(f"expected 2D codes and headers, got {codes.shape}, {scales.shape}")
        m, k = codes.shape
        if (m * k) % 256 != 0 or k % 256 != 0:
            raise CodecError(f"K={k} must be divisible by 256 for GGUF Q4_K")
        n_blocks = (m * k) // 256
        if scales.shape != (n_blocks, 16):
            raise CodecError(f"Q4_K header shape {scales.shape} != expected {(n_blocks, 16)}")
        return m, k, n_blocks

    @staticmethod
    def unpack_ggml_blocks(raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Unpack raw 144-byte GGML ``Q4_K`` super-blocks into `(codes [m, k], headers [N, 16])`."""
        m, k = shape
        if k % 256 != 0:
            raise CodecError(f"K={k} must be divisible by 256 for GGUF Q4_K")
        n_blocks = (m * k) // 256
        expected_bytes = n_blocks * 144
        if len(raw) != expected_bytes:
            raise CodecError(f"raw Q4_K length {len(raw)} != expected {expected_bytes}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
        headers = b[:, 0:16].copy()
        qs = b[:, 16:144]
        codes = np.empty((n_blocks, 256), dtype=np.uint8)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            codes[:, g * 64 : g * 64 + 32] = q & 0x0F
            codes[:, g * 64 + 32 : (g + 1) * 64] = q >> 4
        return codes.reshape(m, k), headers

    @staticmethod
    def pack_ggml_blocks(codes: np.ndarray, headers: np.ndarray) -> bytes:
        """Pack `(codes [m, k], headers [N, 16])` into exact 144-byte GGML ``Q4_K`` super-blocks."""
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        h = np.ascontiguousarray(headers, dtype=np.uint8)
        if c.ndim != 2 or c.shape[1] % 256 != 0:
            raise CodecError(f"expected 2D codes with K divisible by 256, got {c.shape}")
        if np.any(c > 15):
            raise CodecError(f"Q4_K codes must be in [0, 15], got max={int(c.max())}")
        n_blocks = c.size // 256
        if h.shape != (n_blocks, 16):
            raise CodecError(f"Q4_K header shape {h.shape} != expected {(n_blocks, 16)}")
        b = np.empty((n_blocks, 144), dtype=np.uint8)
        b[:, 0:16] = h
        c_blk = c.reshape(n_blocks, 256)
        qs = b[:, 16:144]
        for g in range(4):
            qs[:, g * 32 : (g + 1) * 32] = (c_blk[:, g * 64 : g * 64 + 32] & 0x0F) | (
                (c_blk[:, g * 64 + 32 : (g + 1) * 64] & 0x0F) << 4
            )
        return b.tobytes()

    @staticmethod
    def _decode_headers_fp64(headers_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = headers_u8[:, 0:2].copy().view("<f2").astype(np.float64)
        dmin = headers_u8[:, 2:4].copy().view("<f2").astype(np.float64)
        if not np.isfinite(d).all() or not np.isfinite(dmin).all():
            raise CodecError("Q4_K header contains non-finite FP16 d or dmin")
        if np.any(d < 0.0) or np.any(dmin < 0.0):
            raise CodecError("Q4_K header d and dmin must be non-negative")
        sc, mn = _unpack_k4_scales_mins(headers_u8[:, 4:16])
        return d * sc.astype(np.float64), dmin * mn.astype(np.float64)

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        codes_u8 = np.ascontiguousarray(codes).view(np.uint8)
        hdr_u8 = np.ascontiguousarray(scales).view(np.uint8)
        m, k, _ = self._validate_shapes(codes_u8, hdr_u8)
        if np.any(codes_u8 > 15):
            raise CodecError(f"Q4_K codes must be in [0, 15], got max={int(codes_u8.max())}")
        d_eff, m_eff = self._decode_headers_fp64(hdr_u8)
        sc_exp = np.repeat(d_eff, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff, 32, axis=1).reshape(m, k)
        return codes_u8.astype(np.float64) * sc_exp - off_exp

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
        absorption: AbsorptionMode = "nearest",
        seed: int = 42,
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        stay_alpha: float = 0.01,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
        vals = np.asarray(values, dtype=np.float64)
        orig_hdr = np.ascontiguousarray(orig_scales).view(np.uint8)
        if vals.ndim != 2:
            raise CodecError(f"values must be 2D, got shape {vals.shape}")
        nonfinite_in = int(np.sum(~np.isfinite(vals)))
        if nonfinite_in != 0:
            raise CodecError(f"values contain {nonfinite_in} non-finite element(s)")
        m, k = vals.shape
        if k % 256 != 0:
            raise CodecError(f"K={k} must be divisible by 256 for GGUF Q4_K")
        n_blocks = (m * k) // 256
        if orig_hdr.shape != (n_blocks, 16):
            raise CodecError(f"Q4_K header shape {orig_hdr.shape} != expected {(n_blocks, 16)}")
        if orig_codes is not None:
            orig_c = np.ascontiguousarray(orig_codes).view(np.uint8)
            if orig_c.shape != (m, k):
                raise CodecError(f"orig_codes shape {orig_c.shape} != values shape {vals.shape}")
            if np.any(orig_c > 15):
                raise CodecError(f"Q4_K orig_codes must be in [0, 15], got max={int(orig_c.max())}")
        else:
            orig_c = None

        d_old = orig_hdr[:, 0:2].copy().view("<f2").astype(np.float64)
        dmin_old = orig_hdr[:, 2:4].copy().view("<f2").astype(np.float64)
        d_eff_old, m_eff_old = self._decode_headers_fp64(orig_hdr)
        sc_old, mn_old = _unpack_k4_scales_mins(orig_hdr[:, 4:16])

        sub = vals.reshape(n_blocks, 8, 32)
        bmin = sub.min(axis=-1)
        bmax = sub.max(axis=-1)
        lo_ok = bmin >= (-m_eff_old - 0.5 * d_eff_old - 1e-12)
        hi_ok = bmax <= (15.5 * d_eff_old - m_eff_old + 1e-12)
        sub_ov_all = ~(lo_ok & hi_ok)
        ov = np.any(sub_ov_all, axis=-1)

        new_hdr = orig_hdr.copy()
        d_eff_new = d_eff_old.copy()
        m_eff_new = m_eff_old.copy()

        if np.any(ov):
            ov_idx = np.flatnonzero(ov)
            sub_ov = sub[ov_idx]
            sub_mask = sub_ov_all[ov_idx]
            bmin_ov = np.minimum(sub_ov.min(axis=-1), 0.0)
            bmax_ov = np.maximum(sub_ov.max(axis=-1), 0.0)
            raw_m_req = np.maximum(-bmin_ov, m_eff_old[ov_idx])

            d_old_k = np.maximum(d_old[ov_idx], 1e-12)
            dm_old_k = np.maximum(dmin_old[ov_idx], 1e-12)
            # Compute the required 6-bit offset first, then the required scale
            # against that *stored* offset; otherwise nonzero offsets can leave
            # the target upper endpoint clipped even when shrunk_blocks == 0.
            mn_need = np.ceil(raw_m_req / dm_old_k)
            mn_req_c = np.minimum(np.maximum(mn_old[ov_idx], mn_need), 63.0)
            sc_need = np.ceil(np.maximum(bmax_ov + dmin_old[ov_idx] * mn_req_c, 0.0) / d_old_k)
            fits_old = (
                np.all(np.where(sub_mask, sc_need <= 63.0, True), axis=-1)
                & np.all(np.where(sub_mask, mn_need <= 63.0, True), axis=-1)
                & (d_old[ov_idx, 0] > 1e-12)
                & (dmin_old[ov_idx, 0] > 1e-12)
            )

            # Path A: Sub-block-local bump (leaves the other 7 sub-blocks bit-identical).
            if np.any(fits_old):
                loc_k = np.flatnonzero(fits_old)
                loc_blk = ov_idx[loc_k]
                m_loc = sub_mask[loc_k]
                sc_u = sc_old[loc_blk].copy()
                mn_u = mn_old[loc_blk].copy()
                sc_cand = np.clip(sc_need[loc_k], 0.0, 63.0).astype(np.uint8)
                mn_cand = np.clip(mn_need[loc_k], 0.0, 63.0).astype(np.uint8)
                sc_prop = np.where(m_loc, np.maximum(sc_u, sc_cand), sc_u)
                mn_prop = np.where(m_loc, np.maximum(mn_u, mn_cand), mn_u)

                if mse_opt:
                    # Gate tiny +1 local bumps by sub-block dequantized MSE.
                    small_bump = m_loc & (
                        (sc_prop.astype(np.int32) - sc_u.astype(np.int32) <= 1)
                        & (mn_prop.astype(np.int32) - mn_u.astype(np.int32) <= 1)
                    )
                    if np.any(small_bump):
                        bi, si = np.nonzero(small_bump)
                        w32 = sub[loc_blk[bi], si]
                        d0 = d_old[loc_blk[bi], 0:1] * sc_u[bi, si][:, None].astype(np.float64)
                        m0 = dmin_old[loc_blk[bi], 0:1] * mn_u[bi, si][:, None].astype(np.float64)
                        d1 = d_old[loc_blk[bi], 0:1] * sc_prop[bi, si][:, None].astype(np.float64)
                        m1 = dmin_old[loc_blk[bi], 0:1] * mn_prop[bi, si][:, None].astype(
                            np.float64
                        )
                        q0 = np.clip(np.rint((w32 + m0) / np.maximum(d0, 1e-30)), 0.0, 15.0)
                        q1 = np.clip(np.rint((w32 + m1) / np.maximum(d1, 1e-30)), 0.0, 15.0)
                        mse0 = np.sum((w32 - (q0 * d0 - m0)) ** 2, axis=1)
                        mse1 = np.sum((w32 - (q1 * d1 - m1)) ** 2, axis=1)
                        keep0 = mse0 <= mse1
                        sc_prop[bi[keep0], si[keep0]] = sc_u[bi[keep0], si[keep0]]
                        mn_prop[bi[keep0], si[keep0]] = mn_u[bi[keep0], si[keep0]]

                new_hdr[loc_blk, 4:16] = _pack_k4_scales_mins(sc_prop, mn_prop)
                d_eff_new[loc_blk] = d_old[loc_blk] * sc_prop.astype(np.float64)
                m_eff_new[loc_blk] = dmin_old[loc_blk] * mn_prop.astype(np.float64)

            # Path B: Full super-block growth with FP16 ceiling guaranteeing shrunk_blocks == 0.
            if np.any(~fits_old):
                ful_k = np.flatnonzero(~fits_old)
                ful_blk = ov_idx[ful_k]
                bmax_full = bmax_ov[ful_k]
                rm = raw_m_req[ful_k]
                max_m = np.maximum(rm.max(axis=-1, keepdims=True), 1e-30)
                dm_sup = (max_m / 63.0).astype("<f2")
                while np.any((dm_sup.astype(np.float64) * 63.0) < (max_m - 1e-12)):
                    dm_sup = np.where(
                        (dm_sup.astype(np.float64) * 63.0) < (max_m - 1e-12),
                        np.nextafter(dm_sup, np.float16(np.inf)),
                        dm_sup,
                    )
                dm_f64 = np.maximum(dm_sup.astype(np.float64), 1e-12)
                # Ceil (never round) so the stored offset never dips below bmin.
                mn_6b = np.clip(np.ceil(rm / dm_f64), 0.0, 63.0).astype(np.uint8)
                m_ov = dm_f64 * mn_6b.astype(np.float64)
                d_need = np.maximum((bmax_full + m_ov) / 15.0, d_eff_old[ful_blk])
                max_d = np.maximum(d_need.max(axis=-1, keepdims=True), 1e-30)
                d_sup = (max_d / 63.0).astype("<f2")
                while np.any((d_sup.astype(np.float64) * 63.0) < (max_d - 1e-12)):
                    d_sup = np.where(
                        (d_sup.astype(np.float64) * 63.0) < (max_d - 1e-12),
                        np.nextafter(d_sup, np.float16(np.inf)),
                        d_sup,
                    )
                d_f64 = np.maximum(d_sup.astype(np.float64), 1e-12)
                sc_6b = np.clip(np.ceil(d_need / d_f64), 0.0, 63.0).astype(np.uint8)
                d_ov = d_f64 * sc_6b.astype(np.float64)
                under = d_ov < (d_eff_old[ful_blk] - 1e-12)
                if np.any(under):
                    sc_6b = np.where(
                        under,
                        np.clip(sc_6b.astype(np.int32) + 1, 0, 63).astype(np.uint8),
                        sc_6b,
                    )
                    d_ov = d_f64 * sc_6b.astype(np.float64)
                new_hdr[ful_blk, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 4:16] = _pack_k4_scales_mins(sc_6b, mn_6b)
                d_eff_new[ful_blk] = d_ov
                m_eff_new[ful_blk] = m_ov

        shrunk = int(np.sum(d_eff_new < (d_eff_old - 1e-12)))
        grown = int(np.sum(d_eff_new > (d_eff_old + 1e-12)))
        if shrunk != 0:
            raise CodecError(f"preserve-or-grow invariant broken: shrunk_blocks={shrunk}")

        sc_exp = np.repeat(d_eff_new, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff_new, 32, axis=1).reshape(m, k)
        zero_sc = sc_exp < 1e-30
        safe_sc = np.where(zero_sc, 1.0, sc_exp)
        q_real = np.where(zero_sc, 0.0, (vals + off_exp) / safe_sc)
        q_clip = np.clip(q_real, 0.0, 15.0)
        svals = np.arange(16, dtype=np.float64)

        if absorption == "nearest":
            codes_out = np.clip(np.rint(q_clip).astype(np.uint8), 0, 15)
            if orig_c is not None:
                # Preserve exact original code on half-ULP ties for alpha=0 bit-identity.
                cand_err = np.abs(q_clip - codes_out.astype(np.float64))
                orig_err = np.abs(q_clip - orig_c.astype(np.float64))
                codes_out = np.where(orig_err <= cand_err + 1e-14, orig_c, codes_out)
        elif absorption == "bilateral":
            lo_q = np.floor(q_clip).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 15).astype(np.int16)
            frac = q_clip - lo_q.astype(np.float64)
            exact_hit = (frac <= 1e-14) | (frac >= (1.0 - 1e-14))
            choose_hi = frac >= 0.5
            idx_near = np.where(choose_hi, hi_q, lo_q).astype(np.int16)
            idx_alt = np.where(
                exact_hit,
                idx_near,
                np.where(choose_hi, lo_q, hi_q),
            ).astype(np.int16)
            idx_out = _joint_bilateral_1ulp_fp64(
                vals,
                idx_near,
                idx_alt,
                sc_exp,
                off_exp,
                svals,
                subspace_u,
                subspace_v,
                lam_u=lam_u,
                lam_v=lam_v,
                sweeps=max(polish_sweeps, 3),
            )
            codes_out = idx_out.astype(np.uint8)
        else:
            lo_q = np.floor(q_clip).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 15).astype(np.int16)
            prob_hi = q_clip - lo_q.astype(np.float64)
            exact_lo = prob_hi <= 1e-14
            exact_hi = prob_hi >= (1.0 - 1e-14)
            rng = np.random.default_rng(int(seed))
            pick_hi = np.where(
                exact_lo,
                False,
                np.where(exact_hi, True, rng.random(q_clip.shape) < prob_hi),
            )
            idx_sr = np.where(pick_hi, hi_q, lo_q).astype(np.int16)
            if absorption == "sr-stay" and subspace_u is not None:
                idx_alt = np.where(
                    exact_lo | exact_hi,
                    idx_sr,
                    np.where(pick_hi, lo_q, hi_q),
                ).astype(np.int16)
                idx_out = _sr_stay_polish_fp64(
                    vals,
                    idx_sr,
                    idx_alt,
                    sc_exp,
                    off_exp,
                    svals,
                    subspace_u,
                    stay_alpha=stay_alpha,
                    sweeps=polish_sweeps,
                )
            else:
                idx_out = idx_sr
            codes_out = idx_out.astype(np.uint8)

        if orig_c is not None:
            # With d_eff == 0 every code reconstructs the same -m_eff value, so
            # the original nibbles are equally valid and must be preserved for
            # alpha=0 bit-identity on headers with 6-bit scale fields equal to 0.
            codes_out = np.where(zero_sc, orig_c, codes_out)

        rec = self.decode_fp64(codes_out, new_hdr)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"encoded output contains {nonfinite_out} non-finite element(s)")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_c is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_hdr, orig_hdr)
            and np.array_equal(codes_out, orig_c)
        )
        return (
            codes_out,
            new_hdr,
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
        hdr_u8 = np.ascontiguousarray(scales).view(np.uint8)
        decoded = self.decode_fp64(codes_u8, hdr_u8)
        _rt_c, _rt_s, audit = self.encode(decoded, hdr_u8, orig_codes=codes_u8, mse_opt=True)
        if not audit.alpha0_bit_exact:
            raise CodecError(f"{self.name} alpha=0 round-trip was not bit-exact")
        return audit


def run_codec_self_test() -> dict[str, Any]:
    """Verify preserve-or-grow, mse_opt, and alpha=0 bit-identity across 8-bit and 4-bit codecs."""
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

    # Native 4-bit MXFP4 [1, 32] UE8M0 + E2M1 (incl. +0.0 / -0.0 and mse_opt)
    mx4 = MXFP4Block32Codec()
    c4 = rng.integers(0, 16, size=(m, k), dtype=np.uint8)
    c4[0, :16] = 0x00  # +0.0
    c4[0, 16:32] = 0x08  # -0.0
    s4 = rng.integers(118, 124, size=(m, k // 32), dtype=np.uint8)
    rt_mx4 = mx4.verify_roundtrip(c4, s4)
    c4_edge = c4.copy()
    c4_edge[5, 0] = 7  # +6.0
    dec4_edge = mx4.decode_fp64(c4_edge, s4)
    nudge4 = dec4_edge.copy()
    nudge4[5, 0] *= 1.005
    _, _, a4_std = mx4.encode(nudge4, s4, orig_codes=c4_edge, mse_opt=False)
    _, _, a4_mse = mx4.encode(nudge4, s4, orig_codes=c4_edge, mse_opt=True)
    mx4_mse_ok = bool(
        a4_std.grown_blocks == 1 and a4_mse.grown_blocks == 0 and a4_mse.shrunk_blocks == 0
    )

    # Native 4-bit GGUF Q4_K [1, 256] super-blocks
    q4k = GGUFQ4KCodec()
    m4, k4 = 32, 256
    n_blk = (m4 * k4) // 256
    c_q4k = rng.integers(0, 16, size=(m4, k4), dtype=np.uint8)
    hdr_q4k = np.zeros((n_blk, 16), dtype=np.uint8)
    hdr_q4k[:, 0:2] = rng.uniform(0.0005, 0.002, size=(n_blk, 1)).astype("<f2").view(np.uint8)
    hdr_q4k[:, 2:4] = rng.uniform(0.003, 0.01, size=(n_blk, 1)).astype("<f2").view(np.uint8)
    sc_q = rng.integers(12, 52, size=(n_blk, 8), dtype=np.uint8)
    mn_q = rng.integers(12, 52, size=(n_blk, 8), dtype=np.uint8)
    hdr_q4k[:, 4:16] = _pack_k4_scales_mins(sc_q, mn_q)
    rt_q4k = q4k.verify_roundtrip(c_q4k, hdr_q4k)
    # Include a super-block with zero 6-bit scales (d_eff == 0): every code
    # decodes to -m_eff, so alpha=0 must preserve the original nibbles exactly.
    hdr_zero = hdr_q4k[0:1].copy()
    hdr_zero[0, 4:16] = 0
    rt_q4k_zero = q4k.verify_roundtrip(c_q4k[0:1], hdr_zero)

    checks = {
        "mxfp8_1x32_alpha0_bit_exact": rt_mx.alpha0_bit_exact,
        "mxfp8_1x32_mse_opt_prevents_spurious_growth": mx_mse_ok,
        "fp8_32x32_ue8m0_alpha0_bit_exact": rt_fp8_u8.alpha0_bit_exact,
        "fp8_32x32_f32_alpha0_bit_exact": rt_fp8_f32.alpha0_bit_exact,
        "mxfp4_1x32_alpha0_bit_exact": rt_mx4.alpha0_bit_exact,
        "mxfp4_1x32_mse_opt_prevents_spurious_growth": mx4_mse_ok,
        "gguf_q4k_256x32_alpha0_bit_exact": rt_q4k.alpha0_bit_exact,
        "gguf_q4k_256x32_zero_scale_alpha0_bit_exact": rt_q4k_zero.alpha0_bit_exact,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "codecs": {
            mx.name: {"alpha0_bit_exact": rt_mx.alpha0_bit_exact, "mse_opt_ok": mx_mse_ok},
            f"{fp8.name}:ue8m0": {"alpha0_bit_exact": rt_fp8_u8.alpha0_bit_exact},
            f"{fp8.name}:float32": {"alpha0_bit_exact": rt_fp8_f32.alpha0_bit_exact},
            mx4.name: {"alpha0_bit_exact": rt_mx4.alpha0_bit_exact, "mse_opt_ok": mx4_mse_ok},
            q4k.name: {
                "alpha0_bit_exact": rt_q4k.alpha0_bit_exact,
                "zero_scale_alpha0_bit_exact": rt_q4k_zero.alpha0_bit_exact,
            },
        },
    }
