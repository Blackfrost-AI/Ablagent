#!/usr/bin/env python3
"""Exact OCP MXFP8 (E4M3FN + [1, 32] UE8M0) Codec for zai-org/GLM-5.4.

Verified directly against zai-org/GLM-5.4 @ cd20088dd857fdd2f08cf7a040e7d82a1133e32c:
  - Weight tensor:  F8_E4M3 [M, K] (K divisible by 32)
  - Scale tensor:   U8      [M, K // 32]  (unsigned E8M0 exponent, bias 127, NaN=255)
  - Exact decode:   W_f32[m, k] = E4M3FN(codes[m, k]) * 2^(int32(scales[m, k // 32]) - 127)
  - Exact encode:   preserve_or_grow UE8M0 scales (`new_scale = max(orig_scale, req_scale)`),
                    nearest finite E4M3FN code with equal-distance tie-breaking to `orig_codes`
                    so `alpha=0` round-trip is 100% bit-exact (including signed zeros).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

BLOCK_K = 32


class MXFP8CodecError(RuntimeError):
    pass


def _build_e4m3fn_codebook() -> np.ndarray:
    values = np.empty(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        man = code & 0x07
        if exp == 0:
            val = np.float32(man) * np.float32(2.0**-9)
        elif exp == 0x0F and man == 0x07:
            val = np.float32(np.nan)
        else:
            val = np.float32(1.0 + man / 8.0) * np.float32(2.0 ** (exp - 7))
        values[code] = np.float32(sign) * val
    return values


E4M3FN_CODEBOOK = _build_e4m3fn_codebook()
_FINITE_CODES = np.flatnonzero(np.isfinite(E4M3FN_CODEBOOK)).astype(np.uint8)
_SORT_ORDER = np.argsort(E4M3FN_CODEBOOK[_FINITE_CODES], kind="stable")
_SORTED_CODES = _FINITE_CODES[_SORT_ORDER]
_SORTED_VALUES = E4M3FN_CODEBOOK[_SORTED_CODES]


def _validate_shapes_np(codes: np.ndarray, scales: np.ndarray) -> tuple[int, int]:
    if codes.ndim != 2 or scales.ndim != 2:
        raise MXFP8CodecError(f"Expected 2D codes/scales, got {codes.shape} and {scales.shape}")
    M, K = codes.shape
    if K % BLOCK_K != 0:
        raise MXFP8CodecError(f"K={K} must be divisible by {BLOCK_K}")
    exp = (M, K // BLOCK_K)
    if scales.shape != exp:
        raise MXFP8CodecError(f"Scale shape {scales.shape} != expected {exp} for weight {codes.shape}")
    return M, K


def decode_mxfp8_1x32_np(codes_u8: np.ndarray, scales_u8: np.ndarray) -> np.ndarray:
    codes = np.ascontiguousarray(codes_u8).view(np.uint8)
    scales = np.ascontiguousarray(scales_u8).view(np.uint8)
    _validate_shapes_np(codes, scales)
    if np.any(scales == 255):
        raise MXFP8CodecError("UE8M0 scales contain NaN byte (255)")
    vals = E4M3FN_CODEBOOK[codes]
    if not np.isfinite(vals).all():
        raise MXFP8CodecError("E4M3FN codes contain NaN byte")
    s_f32 = np.exp2(scales.astype(np.float32) - np.float32(127.0))
    return vals * np.repeat(s_f32, BLOCK_K, axis=1)


def _nearest_e4m3fn_codes_np(values: np.ndarray, orig_codes: np.ndarray | None) -> np.ndarray:
    flat = values.reshape(-1)
    pos = np.searchsorted(_SORTED_VALUES, flat, side="left")
    lo = np.clip(pos - 1, 0, len(_SORTED_VALUES) - 1)
    hi = np.clip(pos, 0, len(_SORTED_VALUES) - 1)
    lo_err = np.abs(flat - _SORTED_VALUES[lo])
    hi_err = np.abs(flat - _SORTED_VALUES[hi])
    choose_hi = hi_err < lo_err
    selected = _SORTED_CODES[np.where(choose_hi, hi, lo)].copy()
    best_err = np.where(choose_hi, hi_err, lo_err)
    if orig_codes is not None:
        orig = np.ascontiguousarray(orig_codes).view(np.uint8).reshape(-1)
        orig_vals = E4M3FN_CODEBOOK[orig]
        if not np.isfinite(orig_vals).all():
            raise MXFP8CodecError("orig_codes contain NaN")
        tied = np.abs(flat - orig_vals) == best_err
        selected[tied] = orig[tied]
    return selected.reshape(values.shape)


def encode_mxfp8_1x32_preserve_or_grow_np(
    values_f32: np.ndarray,
    orig_scales_u8: np.ndarray,
    *,
    orig_codes_u8: np.ndarray | None = None,
    mse_opt: bool = False,
    row_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Encode FP32 [M, K] -> (codes_u8 [M, K], scales_u8 [M, K//32], grown_blocks, shrunk_blocks).

    When `mse_opt=True`, candidate `+1` UE8M0 scale growths are accepted only when block MSE at
    `orig_scale + 1` is strictly lower than block MSE at `orig_scale`, eliminating spurious 2x
    scale jumps on blocks sitting at 448.0 while strictly preserving `shrunk == 0` and exact
    `alpha=0` bit-identity.
    """
    vals = np.asarray(values_f32, dtype=np.float32)
    orig_s = np.ascontiguousarray(orig_scales_u8).view(np.uint8)
    if vals.ndim != 2 or not np.isfinite(vals).all():
        raise MXFP8CodecError("values_f32 must be finite 2D array")
    M, K = vals.shape
    if K % BLOCK_K != 0 or orig_s.shape != (M, K // BLOCK_K):
        raise MXFP8CodecError(f"Shape mismatch: vals={vals.shape}, orig_scales={orig_s.shape}")
    if np.any(orig_s == 255):
        raise MXFP8CodecError("orig_scales contain NaN byte (255)")

    blk = vals.reshape(M, K // BLOCK_K, BLOCK_K)
    amax = np.max(np.abs(blk), axis=2)
    zero_mask = amax == 0.0
    safe_amax = np.where(zero_mask, np.float32(1.0), amax)
    req_exp = np.ceil(np.log2(safe_amax / np.float32(448.0))).astype(np.int32)
    req_biased = np.where(zero_mask, np.int32(0), req_exp + np.int32(127))
    if int(req_biased.min()) < 0 or int(req_biased.max()) > 254:
        raise MXFP8CodecError(
            f"Required UE8M0 scale outside finite [0, 254]: [{int(req_biased.min())}, {int(req_biased.max())}]"
        )
    new_scales = np.maximum(orig_s, req_biased.astype(np.uint8))
    if mse_opt:
        step1 = new_scales == (orig_s.astype(np.int32) + 1)
        if np.any(step1):
            idx_m, idx_b = np.nonzero(step1)
            sub_blk = blk[idx_m, idx_b]
            s0 = np.exp2(orig_s[idx_m, idx_b].astype(np.float32) - np.float32(127.0))[:, None]
            s1 = s0 * np.float32(2.0)
            c0 = _nearest_e4m3fn_codes_np(np.clip(sub_blk / s0, -448.0, 448.0), None)
            c1 = _nearest_e4m3fn_codes_np(np.clip(sub_blk / s1, -448.0, 448.0), None)
            q0 = E4M3FN_CODEBOOK[c0] * s0
            q1 = E4M3FN_CODEBOOK[c1] * s1
            mse0 = np.sum((sub_blk - q0) ** 2, axis=1)
            mse1 = np.sum((sub_blk - q1) ** 2, axis=1)
            keep0 = mse0 <= mse1
            new_scales[idx_m[keep0], idx_b[keep0]] = orig_s[idx_m[keep0], idx_b[keep0]]
    grown = int(np.sum(new_scales > orig_s))
    shrunk = int(np.sum(new_scales < orig_s))
    if shrunk != 0:
        raise MXFP8CodecError(f"Invariant broken: shrunk_blocks={shrunk}")

    s_f32 = np.exp2(new_scales.astype(np.float32) - np.float32(127.0))
    codes = np.empty((M, K), dtype=np.uint8)
    for r0 in range(0, M, row_chunk):
        r1 = min(r0 + row_chunk, M)
        s_exp = np.repeat(s_f32[r0:r1], BLOCK_K, axis=1)
        normed = np.clip(vals[r0:r1] / s_exp, np.float32(-448.0), np.float32(448.0))
        orig_slice = None if orig_codes_u8 is None else orig_codes_u8[r0:r1]
        codes[r0:r1] = _nearest_e4m3fn_codes_np(normed, orig_slice)
    return codes, new_scales, grown, shrunk


@torch.no_grad()
def decode_mxfp8_1x32_torch(codes: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Fast GPU/CPU decode of [M, K] E4M3FN (or uint8) + [M, K//32] uint8 UE8M0 -> FP32."""
    M, K = codes.shape
    assert K % BLOCK_K == 0 and tuple(scales_u8.shape) == (M, K // BLOCK_K)
    w_f32 = codes.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    s_f32 = torch.exp2(scales_u8.to(torch.float32) - 127.0)
    return w_f32 * s_f32.repeat_interleave(BLOCK_K, dim=1)


@torch.no_grad()
def encode_mxfp8_1x32_preserve_or_grow_torch(
    w_f32: torch.Tensor,
    orig_scales_u8: torch.Tensor,
    *,
    orig_codes: torch.Tensor | None = None,
    mse_opt: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Fast vectorized GPU/CPU preserve-or-grow MXFP8 [1,32] UE8M0 encoder.

    Returns (codes_fp8 [M, K] float8_e4m3fn, new_scales_u8 [M, K//32] uint8, grown, shrunk).
    When `orig_codes` is provided, exact equal-distance ties preserve `orig_codes` bytes
    (guarantees 100% bit-exact alpha=0 round-trip on GPU too).
    When `mse_opt=True`, candidate `+1` UE8M0 scale growths are accepted only if block MSE at
    `orig_scale + 1` is strictly lower than block MSE at `orig_scale`.
    """
    M, K = w_f32.shape
    assert K % BLOCK_K == 0 and tuple(orig_scales_u8.shape) == (M, K // BLOCK_K)
    orig_u8 = orig_scales_u8.to(torch.uint8)
    blk = w_f32.reshape(M, K // BLOCK_K, BLOCK_K)
    amax = blk.abs().amax(dim=2)
    zero_mask = amax == 0.0
    safe_amax = torch.where(zero_mask, torch.ones_like(amax), amax)
    exp_i32 = torch.ceil(torch.log2(safe_amax / 448.0)).to(torch.int32)
    req_biased = torch.where(zero_mask, torch.zeros_like(exp_i32), exp_i32 + 127)
    if int(req_biased.min().item()) < 0 or int(req_biased.max().item()) > 254:
        raise MXFP8CodecError(
            f"UE8M0 scale outside [0,254]: [{int(req_biased.min().item())}, {int(req_biased.max().item())}]"
        )
    new_scales = torch.maximum(orig_u8, req_biased.to(torch.uint8))
    if mse_opt:
        step1 = new_scales.to(torch.int32) == (orig_u8.to(torch.int32) + 1)
        if step1.any():
            s0_f32 = torch.exp2(orig_u8.to(torch.float32) - 127.0).unsqueeze(-1)
            s1_f32 = s0_f32 * 2.0
            q0 = (blk / s0_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * s0_f32
            q1 = (blk / s1_f32).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * s1_f32
            mse0 = ((blk - q0) ** 2).sum(dim=2)
            mse1 = ((blk - q1) ** 2).sum(dim=2)
            keep0 = step1 & (mse0 <= mse1)
            new_scales = torch.where(keep0, orig_u8, new_scales)
    grown = int((new_scales > orig_u8).sum().item())
    shrunk = int((new_scales < orig_u8).sum().item())
    if shrunk != 0:
        raise MXFP8CodecError(f"UE8M0 shrink invariant failed: shrunk={shrunk}")

    s_f32 = torch.exp2(new_scales.to(torch.float32) - 127.0)
    normed = (w_f32 / s_f32.repeat_interleave(BLOCK_K, dim=1)).clamp(-448.0, 448.0)
    codes_fp8 = normed.to(torch.float8_e4m3fn)

    if orig_codes is not None:
        orig_fp8 = orig_codes.contiguous().view(torch.float8_e4m3fn)
        new_err = (normed - codes_fp8.to(torch.float32)).abs()
        orig_err = (normed - orig_fp8.to(torch.float32)).abs()
        keep_orig = orig_err <= new_err
        out_u8 = torch.where(keep_orig, orig_fp8.view(torch.uint8), codes_fp8.view(torch.uint8))
        codes_fp8 = out_u8.view(torch.float8_e4m3fn)

    return codes_fp8, new_scales, grown, shrunk


def _self_test() -> int:
    rng = np.random.default_rng(42)
    M, K = 128, 256
    # Random valid E4M3FN codes including both +0.0 (0x00) and -0.0 (0x80), excluding NaN (0x7f, 0xff)
    valid = _FINITE_CODES
    orig_codes = rng.choice(valid, size=(M, K)).astype(np.uint8)
    orig_codes[0, :16] = 0x00
    orig_codes[0, 16:32] = 0x80
    orig_scales = rng.integers(110, 117, size=(M, K // BLOCK_K), dtype=np.uint8)

    # 1. Exact CPU <-> Torch decode parity
    dec_np = decode_mxfp8_1x32_np(orig_codes, orig_scales)
    dec_pt = decode_mxfp8_1x32_torch(torch.from_numpy(orig_codes), torch.from_numpy(orig_scales)).numpy()
    assert np.array_equal(dec_np, dec_pt), "CPU vs Torch MXFP8 decode mismatch!"

    # 2. Exact alpha=0 round-trip bit-identity on CPU AND Torch (including -0.0 / +0.0)
    rt_c_np, rt_s_np, g_np, sh_np = encode_mxfp8_1x32_preserve_or_grow_np(
        dec_np, orig_scales, orig_codes_u8=orig_codes
    )
    assert g_np == 0 and sh_np == 0
    assert np.array_equal(rt_s_np, orig_scales)
    assert np.array_equal(rt_c_np, orig_codes), "CPU alpha=0 round-trip not bit-exact!"

    rt_c_pt, rt_s_pt, g_pt, sh_pt = encode_mxfp8_1x32_preserve_or_grow_torch(
        torch.from_numpy(dec_pt), torch.from_numpy(orig_scales), orig_codes=torch.from_numpy(orig_codes)
    )
    assert g_pt == 0 and sh_pt == 0
    assert torch.equal(rt_s_pt, torch.from_numpy(orig_scales))
    assert torch.equal(rt_c_pt.view(torch.uint8), torch.from_numpy(orig_codes)), "Torch alpha=0 round-trip not bit-exact!"

    # 3. Preserve-or-grow test under large positive/negative perturbation
    pert = dec_np.copy()
    pert[5, :32] *= 3.0  # forces exponent +2 on block (5, 0)
    pert[6, :32] *= 0.01  # must NOT shrink scale on block (6, 0)
    c2_np, s2_np, g2_np, sh2_np = encode_mxfp8_1x32_preserve_or_grow_np(pert, orig_scales, orig_codes_u8=orig_codes)
    c2_pt, s2_pt, g2_pt, sh2_pt = encode_mxfp8_1x32_preserve_or_grow_torch(
        torch.from_numpy(pert), torch.from_numpy(orig_scales), orig_codes=torch.from_numpy(orig_codes)
    )
    assert sh2_np == 0 and sh2_pt == 0
    assert g2_np == 1 and g2_pt == 1
    assert s2_np[5, 0] > orig_scales[5, 0] and s2_np[6, 0] == orig_scales[6, 0]
    assert np.array_equal(s2_np, s2_pt.numpy())
    # Reconstructed error small (< 7% E4M3 relative precision)
    rec = decode_mxfp8_1x32_np(c2_np, s2_np)
    rel_err = float(np.linalg.norm(rec - pert) / np.linalg.norm(pert))
    assert rel_err < 0.03, f"Unexpected MXFP8 quantization rel_err={rel_err}"

    # 4. MSE-optimal preserve-or-grow test: tiny nudge above 448 must NOT grow scale, alpha=0 bit-exact!
    rt_cm_pt, rt_sm_pt, gm_pt, shm_pt = encode_mxfp8_1x32_preserve_or_grow_torch(
        torch.from_numpy(dec_pt), torch.from_numpy(orig_scales), orig_codes=torch.from_numpy(orig_codes), mse_opt=True
    )
    assert gm_pt == 0 and shm_pt == 0 and torch.equal(rt_sm_pt, torch.from_numpy(orig_scales))
    assert torch.equal(rt_cm_pt.view(torch.uint8), torch.from_numpy(orig_codes)), "mse_opt alpha=0 not bit-exact!"

    c_edge = orig_codes.copy()
    c_edge[7, 0] = 0x7E  # +448.0 exact max in E4M3FN
    dec_edge = decode_mxfp8_1x32_np(c_edge, orig_scales)
    nudge = dec_edge.copy()
    nudge[7, 0] *= np.float32(1.005)  # 450.24 -> std grows, mse_opt keeps scale!
    _, s_std, g_std, _ = encode_mxfp8_1x32_preserve_or_grow_np(nudge, orig_scales, orig_codes_u8=c_edge, mse_opt=False)
    _, s_mse_np, g_mse_np, sh_mse_np = encode_mxfp8_1x32_preserve_or_grow_np(nudge, orig_scales, orig_codes_u8=c_edge, mse_opt=True)
    _, s_mse_pt, g_mse_pt, sh_mse_pt = encode_mxfp8_1x32_preserve_or_grow_torch(
        torch.from_numpy(nudge), torch.from_numpy(orig_scales), orig_codes=torch.from_numpy(c_edge), mse_opt=True
    )
    assert g_std == 1 and g_mse_np == 0 and g_mse_pt == 0 and sh_mse_np == 0 and sh_mse_pt == 0
    assert np.array_equal(s_mse_np, s_mse_pt.numpy())

    print(
        f"MXFP8_1X32_CODEC_SELF_TEST_PASS: M={M} K={K} alpha0_bit_exact=True "
        f"grown={g2_np} shrunk={sh2_np} pert_rel_err={rel_err:.5f} mse_opt_edge_pass=True"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
