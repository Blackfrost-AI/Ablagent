"""Tests for pure NumPy format-aware scale-preserving quantized codecs."""

from __future__ import annotations

import numpy as np
import pytest

from ablagent.codecs import (
    _FINITE_CODES,
    CodecError,
    FP8Block32x32Codec,
    MXFP8Block32Codec,
    TensorCodec,
    run_codec_self_test,
)


def test_codec_protocol_and_self_test():
    mx = MXFP8Block32Codec()
    fp8 = FP8Block32x32Codec()
    assert isinstance(mx, TensorCodec)
    assert isinstance(fp8, TensorCodec)
    assert mx.block_shape == (1, 32)
    assert fp8.block_shape == (32, 32)
    report = run_codec_self_test()
    assert report["passed"] is True
    assert all(report["checks"].values())


def test_mxfp8_1x32_alpha0_bit_exact_and_mse_opt_and_no_shrink():
    rng = np.random.default_rng(12)
    m, k = 64, 128
    codes = rng.choice(_FINITE_CODES, size=(m, k)).astype(np.uint8)
    codes[0, :16] = 0x00  # +0.0
    codes[0, 16:32] = 0x80  # -0.0
    scales = rng.integers(110, 118, size=(m, k // 32), dtype=np.uint8)

    codec = MXFP8Block32Codec()
    audit_rt = codec.verify_roundtrip(codes, scales)
    assert audit_rt.alpha0_bit_exact is True
    assert audit_rt.grown_blocks == 0
    assert audit_rt.shrunk_blocks == 0
    assert audit_rt.nonfinite_count == 0
    assert audit_rt.rel_l2_error == 0.0

    # Large growth allowed, shrinkage forbidden.
    dec = codec.decode_fp64(codes, scales)
    pert = dec.copy()
    pert[3, :32] *= 4.0
    pert[4, :32] *= 0.01
    c2, s2, a2 = codec.encode(pert, scales, orig_codes=codes, mse_opt=True)
    assert a2.shrunk_blocks == 0
    assert a2.grown_blocks == 1
    assert a2.nonfinite_count == 0
    assert s2[3, 0] > scales[3, 0]
    assert s2[4, 0] == scales[4, 0]
    rec = codec.decode_fp64(c2, s2)
    assert float(np.linalg.norm(rec - pert) / np.linalg.norm(pert)) < 0.03

    # mse_opt blocks spurious +1 jump on small nudge past 448.
    edge_codes = codes.copy()
    edge_codes[5, 0] = 0x7E  # +448.0
    edge_vals = codec.decode_fp64(edge_codes, scales)
    nudge = edge_vals.copy()
    nudge[5, 0] *= 1.005
    _, s_raw, a_raw = codec.encode(nudge, scales, orig_codes=edge_codes, mse_opt=False)
    _, s_opt, a_opt = codec.encode(nudge, scales, orig_codes=edge_codes, mse_opt=True)
    assert a_raw.grown_blocks == 1 and s_raw[5, 0] == scales[5, 0] + 1
    assert a_opt.grown_blocks == 0 and s_opt[5, 0] == scales[5, 0]


def test_fp8_32x32_ue8m0_and_float32_preserve_or_grow():
    rng = np.random.default_rng(17)
    m, k = 64, 96
    codes = rng.choice(_FINITE_CODES, size=(m, k)).astype(np.uint8)
    codes[0, :8] = 0x00
    codes[0, 8:16] = 0x80
    codec = FP8Block32x32Codec()

    # UE8M0 scales
    s_u8 = rng.integers(112, 118, size=(m // 32, k // 32), dtype=np.uint8)
    rt_u8 = codec.verify_roundtrip(codes, s_u8)
    assert rt_u8.alpha0_bit_exact is True
    dec_u8 = codec.decode_fp64(codes, s_u8)
    pert_u8 = dec_u8.copy()
    pert_u8[:32, :32] *= 4.0
    pert_u8[32:, 64:] *= 0.01
    _, s_u8_new, a_u8 = codec.encode(pert_u8, s_u8, orig_codes=codes)
    assert a_u8.shrunk_blocks == 0 and a_u8.grown_blocks == 1
    assert s_u8_new[0, 0] > s_u8[0, 0] and s_u8_new[1, 2] == s_u8[1, 2]

    # float32 scales (preserve_or_grow_v1)
    s_f32 = rng.uniform(0.02, 0.2, size=(m // 32, k // 32)).astype(np.float32)
    rt_f32 = codec.verify_roundtrip(codes, s_f32)
    assert rt_f32.alpha0_bit_exact is True
    dec_f32 = codec.decode_fp64(codes, s_f32)
    pert_f32 = dec_f32.copy()
    pert_f32[:32, :32] *= 3.0
    pert_f32[32:, 64:] *= 0.05
    _, s_f32_new, a_f32 = codec.encode(pert_f32, s_f32, orig_codes=codes)
    assert s_f32_new.dtype == np.float32
    assert a_f32.shrunk_blocks == 0 and a_f32.grown_blocks == 1
    assert s_f32_new[0, 0] > s_f32[0, 0] and s_f32_new[1, 2] == s_f32[1, 2]


def test_codecs_reject_nan_and_bad_shapes():
    mx = MXFP8Block32Codec()
    codes = np.zeros((32, 64), dtype=np.uint8)
    scales = np.full((32, 2), 127, dtype=np.uint8)
    bad_codes = codes.copy()
    bad_codes[0, 0] = 0x7F  # E4M3FN NaN
    with pytest.raises(CodecError, match="NaN"):
        mx.decode_fp64(bad_codes, scales)
    bad_scales = scales.copy()
    bad_scales[0, 0] = 255  # UE8M0 NaN
    with pytest.raises(CodecError, match="NaN"):
        mx.decode_fp64(codes, bad_scales)
    with pytest.raises(CodecError, match="divisible by 32"):
        mx.decode_fp64(np.zeros((32, 30), dtype=np.uint8), np.zeros((32, 1), dtype=np.uint8))

    dec = mx.decode_fp64(codes, scales)
    dec[0, 0] = np.inf
    with pytest.raises(CodecError, match="non-finite"):
        mx.encode(dec, scales)

    fp8 = FP8Block32x32Codec()
    with pytest.raises(CodecError, match="divisible by 32"):
        fp8.decode_fp64(np.zeros((30, 32), dtype=np.uint8), np.ones((1, 1), dtype=np.float32))
    with pytest.raises(CodecError, match="strictly positive"):
        fp8.decode_fp64(np.zeros((32, 32), dtype=np.uint8), np.zeros((1, 1), dtype=np.float32))
