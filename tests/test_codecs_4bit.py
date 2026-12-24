"""Tests for native 4-bit scale-preserving codecs (MXFP4 & GGUF Q4_K) + Curvature DWM bridge."""

from __future__ import annotations

import numpy as np
import pytest

from ablagent.codecs import (
    CodecError,
    GGUFQ4KCodec,
    MXFP4Block32Codec,
    TensorCodec,
    _pack_k4_scales_mins,
    run_codec_self_test,
)
from ablagent.curvature import (
    curvature_update,
    orth_basis,
    routed_diagonal_curvature_update,
)
from ablagent.v1_contracts import CodecVerificationSpec


def _make_q4k_fixture(m: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_blk = (m * k) // 256
    codes = rng.integers(0, 16, size=(m, k), dtype=np.uint8)
    hdr = np.zeros((n_blk, 16), dtype=np.uint8)
    hdr[:, 0:2] = rng.uniform(0.0004, 0.0015, size=(n_blk, 1)).astype("<f2").view(np.uint8)
    hdr[:, 2:4] = rng.uniform(0.003, 0.010, size=(n_blk, 1)).astype("<f2").view(np.uint8)
    sc = rng.integers(12, 50, size=(n_blk, 8), dtype=np.uint8)
    mn = rng.integers(12, 50, size=(n_blk, 8), dtype=np.uint8)
    hdr[:, 4:16] = _pack_k4_scales_mins(sc, mn)
    return codes, hdr


def test_4bit_codecs_satisfy_protocol_and_self_test():
    mx4 = MXFP4Block32Codec()
    q4k = GGUFQ4KCodec()
    assert isinstance(mx4, TensorCodec)
    assert isinstance(q4k, TensorCodec)
    assert mx4.block_shape == (1, 32)
    assert q4k.block_shape == (1, 256)
    report = run_codec_self_test()
    assert report["passed"] is True
    assert report["checks"]["mxfp4_1x32_alpha0_bit_exact"] is True
    assert report["checks"]["mxfp4_1x32_mse_opt_prevents_spurious_growth"] is True
    assert report["checks"]["gguf_q4k_256x32_alpha0_bit_exact"] is True


@pytest.mark.parametrize("absorption", ["nearest", "sr", "sr-stay", "bilateral"])
def test_mxfp4_alpha0_bit_exact_signed_zeros_and_nibble_packing(absorption: str):
    rng = np.random.default_rng(101)
    m, k = 64, 128
    codes = rng.integers(0, 16, size=(m, k), dtype=np.uint8)
    codes[0, :16] = 0x00  # +0.0
    codes[0, 16:32] = 0x08  # -0.0
    scales = rng.integers(116, 124, size=(m, k // 32), dtype=np.uint8)

    codec = MXFP4Block32Codec()
    packed = codec.pack_nibbles(codes)
    assert packed.shape == (m, k // 2)
    assert np.array_equal(codec.unpack_nibbles(packed), codes)

    dec = codec.decode_fp64(codes, scales)
    q_sub = orth_basis([rng.standard_normal(m), rng.standard_normal(m)])
    c_out, s_out, audit = codec.encode(
        dec,
        scales,
        orig_codes=codes,
        mse_opt=True,
        absorption=absorption,  # type: ignore[arg-type]
        subspace_u=q_sub,
    )
    assert audit.alpha0_bit_exact is True
    assert audit.shrunk_blocks == 0
    assert audit.grown_blocks == 0
    assert audit.nonfinite_count == 0
    assert np.array_equal(c_out, codes)
    assert np.array_equal(s_out, scales)


@pytest.mark.parametrize("absorption", ["nearest", "sr", "sr-stay", "bilateral"])
def test_q4k_alpha0_bit_exact_and_ggml_144b_pack_roundtrip(absorption: str):
    m, k = 64, 256
    codes, hdr = _make_q4k_fixture(m, k, seed=202)
    codec = GGUFQ4KCodec()

    raw = codec.pack_ggml_blocks(codes, hdr)
    assert len(raw) == ((m * k) // 256) * 144
    codes2, hdr2 = codec.unpack_ggml_blocks(raw, (m, k))
    assert np.array_equal(codes2, codes)
    assert np.array_equal(hdr2, hdr)

    dec = codec.decode_fp64(codes, hdr)
    rng = np.random.default_rng(203)
    q_sub = orth_basis([rng.standard_normal(m)])
    c_out, h_out, audit = codec.encode(
        dec,
        hdr,
        orig_codes=codes,
        mse_opt=True,
        absorption=absorption,  # type: ignore[arg-type]
        subspace_u=q_sub,
    )
    assert audit.alpha0_bit_exact is True
    assert audit.shrunk_blocks == 0
    assert audit.grown_blocks == 0
    assert audit.nonfinite_count == 0
    assert np.array_equal(c_out, codes)
    assert np.array_equal(h_out, hdr)


def test_4bit_codecs_preserve_or_grow_and_reject_invalid_inputs():
    mx4 = MXFP4Block32Codec()
    codes = np.zeros((32, 64), dtype=np.uint8)
    scales = np.full((32, 2), 120, dtype=np.uint8)

    bad_c = codes.copy()
    bad_c[0, 0] = 16
    with pytest.raises(CodecError, match="nibble"):
        mx4.decode_fp64(bad_c, scales)
    bad_s = scales.copy()
    bad_s[0, 0] = 255
    with pytest.raises(CodecError, match="NaN"):
        mx4.decode_fp64(codes, bad_s)
    with pytest.raises(CodecError, match="divisible by 32"):
        mx4.decode_fp64(np.zeros((8, 30), dtype=np.uint8), np.zeros((8, 1), dtype=np.uint8))
    with pytest.raises(CodecError, match="absorption"):
        mx4.encode(np.zeros((32, 64)), scales, absorption="invalid")  # type: ignore[arg-type]

    # Large growth allowed; tiny shrink strictly forbidden.
    rng = np.random.default_rng(303)
    c4 = rng.integers(1, 8, size=(32, 64), dtype=np.uint8)
    dec = mx4.decode_fp64(c4, scales)
    pert = dec.copy()
    pert[0, :32] *= 4.0
    pert[1, :32] *= 0.01
    _, s_new, a_new = mx4.encode(pert, scales, orig_codes=c4, mse_opt=True)
    assert a_new.shrunk_blocks == 0
    assert a_new.grown_blocks == 1
    assert s_new[0, 0] > scales[0, 0]
    assert s_new[1, 0] == scales[1, 0]

    # GGUF Q4_K Path B super-block growth guarantees shrunk_blocks == 0.
    q4k = GGUFQ4KCodec()
    cq, hq = _make_q4k_fixture(16, 256, seed=304)
    dec_q = q4k.decode_fp64(cq, hq)
    pert_q = dec_q.copy()
    pert_q[0, :32] *= 5.0
    pert_q[1, :32] *= 0.01
    _, _, aq = q4k.encode(pert_q, hq, orig_codes=cq, mse_opt=True)
    assert aq.shrunk_blocks == 0
    assert aq.grown_blocks >= 1
    assert aq.nonfinite_count == 0
    with pytest.raises(CodecError, match="divisible by 256"):
        q4k.decode_fp64(np.zeros((8, 128), dtype=np.uint8), np.zeros((4, 16), dtype=np.uint8))


@pytest.mark.parametrize("codec_kind", ["mxfp4", "q4k"])
@pytest.mark.parametrize("alpha", [1.0, 2.0])
def test_curvature_weighted_dwm_native_4bit_cures_snapback(codec_kind: str, alpha: float):
    """Proves Curvature-Weighted DWM survives native 4-bit MXFP4 & Q4_K with e_rat < 1.0."""
    rng = np.random.default_rng(404 + (0 if codec_kind == "mxfp4" else 50))
    m, k = 1024, 512
    w_gauss = rng.standard_normal((m, k)) * 0.04

    if codec_kind == "mxfp4":
        codec: MXFP4Block32Codec | GGUFQ4KCodec = MXFP4Block32Codec()
        amax_mx = np.abs(w_gauss.reshape(m, k // 32, 32)).max(axis=2)
        s0 = np.clip(
            np.ceil(np.log2(np.maximum(amax_mx, 1e-12) / 6.0)).astype(np.int32) + 127,
            1,
            254,
        ).astype(np.uint8)
        orig_c, orig_s, _ = codec.encode(w_gauss, s0, mse_opt=False, absorption="nearest")
    else:
        codec = GGUFQ4KCodec()
        nb = (m * k) // 256
        sub = w_gauss.reshape(nb, 8, 32)
        bmin = np.minimum(sub.min(axis=-1), 0.0)
        bmax = np.maximum(sub.max(axis=-1), 0.0)
        raw_d = (bmax - bmin) / 15.0
        raw_m = -bmin
        d_sup = np.maximum(raw_d.max(axis=-1, keepdims=True) / 63.0, 1e-8).astype("<f2")
        dm_sup = np.maximum(raw_m.max(axis=-1, keepdims=True) / 63.0, 1e-8).astype("<f2")
        sc_q = np.clip(np.round(raw_d / d_sup.astype(np.float64)), 0, 63).astype(np.uint8)
        mn_q = np.clip(np.round(raw_m / dm_sup.astype(np.float64)), 0, 63).astype(np.uint8)
        h0 = np.zeros((nb, 16), dtype=np.uint8)
        h0[:, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
        h0[:, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
        h0[:, 4:16] = _pack_k4_scales_mins(sc_q, mn_q)
        orig_c, orig_s, _ = codec.encode(w_gauss, h0, mse_opt=False, absorption="nearest")

    w0 = codec.decode_fp64(orig_c, orig_s)

    # Anisotropic benign input Hessian (200x highway vs quiet contrast) + 16-D Q_prot.
    eig_basis, _ = np.linalg.qr(rng.standard_normal((k, k)))
    eigs = np.concatenate([np.full(16, 40.0), np.full(k - 16, 0.2)])
    h_b = (eig_basis * eigs) @ eig_basis.T
    h_b = 0.5 * (h_b + h_b.T)
    v_highways = eig_basis[:, :16]

    q_prot = orth_basis([rng.standard_normal(m) for _ in range(16)])
    q_dir = orth_basis([rng.standard_normal(m)], q_prot=q_prot)

    # Exact continuous FP64 Curvature-Weighted DWM target (norm_restore="none").
    curv = curvature_update(w0, q_dir, h_b, alpha=alpha, rho=5.0, norm_restore="none")
    dw_ideal = curv.W_new - w0
    q0 = q_dir[:, 0]
    proj0 = q0 @ w0
    proj0_norm2 = float(np.dot(proj0, proj0))

    def _signed_ret(w_cand: np.ndarray) -> float:
        return float(np.dot(q0 @ w_cand, proj0) / proj0_norm2)

    def _benign_ratio(w_cand: np.ndarray) -> float:
        dw_c = w_cand - w0
        dw_euc = -alpha * (q_dir @ (q_dir.T @ w0))
        e_c = float(np.sum((dw_c @ h_b) * dw_c))
        e_euc = float(np.sum((dw_euc @ h_b) * dw_euc))
        return e_c / max(e_euc, 1e-18)

    # 1. Naive nearest rounding suffers massive 4-bit coherent snap-back (>65% - 99% erased!).
    cn, sn, an = codec.encode(curv.W_new, orig_s, orig_codes=orig_c, absorption="nearest")
    wn = codec.decode_fp64(cn, sn)
    ret_near = _signed_ret(wn)
    expected_ret = 1.0 - alpha  # 0.0 at alpha=1.0, -1.0 at alpha=2.0

    # 2. Frozen-Scale SR-Stay cures snap-back completely.
    cp, sp, ast = codec.encode(
        curv.W_new,
        orig_s,
        orig_codes=orig_c,
        absorption="sr-stay",
        seed=42,
        subspace_u=q_dir,
        stay_alpha=0.01,
        polish_sweeps=1,
    )
    wp = codec.decode_fp64(cp, sp)
    ret_stay = _signed_ret(wp)

    # 3. Deterministic Joint Bilateral 1-ULP cures snap-back AND keeps benign highways clean!
    cb, sb, ab = codec.encode(
        curv.W_new,
        orig_s,
        orig_codes=orig_c,
        absorption="bilateral",
        subspace_u=q_dir,
        subspace_v=v_highways,
        lam_u=40.0,
        lam_v=40.0,
        polish_sweeps=3,
    )
    wb = codec.decode_fp64(cb, sb)
    ret_bilat = _signed_ret(wb)

    assert an.shrunk_blocks == 0 and ast.shrunk_blocks == 0 and ab.shrunk_blocks == 0
    assert abs(ret_near - expected_ret) > 0.25 * alpha
    assert abs(ret_stay - expected_ret) < 0.05
    assert abs(ret_bilat - expected_ret) < 0.05

    ideal_q = q0 @ dw_ideal
    bilat_q = q0 @ (wb - w0)
    cos_q = float(
        np.dot(bilat_q, ideal_q) / (np.linalg.norm(bilat_q) * np.linalg.norm(ideal_q) + 1e-18)
    )
    assert cos_q > 0.99

    # Joint Bilateral slashes benign highway error > 10x vs isotropic SR and keeps e_rat < 1.0!
    hw_sr = float(np.sum(((wp - curv.W_new) @ v_highways) ** 2))
    hw_bi = float(np.sum(((wb - curv.W_new) @ v_highways) ** 2))
    assert hw_bi < hw_sr * 0.05
    e_rat = _benign_ratio(wb)
    assert e_rat < 0.85

    spec = CodecVerificationSpec(
        codec_id=ab.codec_id,
        grown_blocks=ab.grown_blocks,
        shrunk_blocks=ab.shrunk_blocks,  # type: ignore[arg-type]
        nonfinite_count=ab.nonfinite_count,  # type: ignore[arg-type]
        alpha0_bit_exact=True,
        rel_fro_pct=round(100.0 * float(np.linalg.norm(wb - w0) / np.linalg.norm(w0)), 4),
        benign_energy_ratio=round(e_rat, 6),
    )
    assert spec.codec_id == codec.name


@pytest.mark.parametrize("absorption", ["nearest", "sr", "sr-stay", "bilateral"])
def test_q4k_zero_6bit_scale_preserves_original_nibbles(absorption: str):
    """d_eff == 0 decodes every code to -m_eff; alpha=0 must keep original nibbles."""
    codec = GGUFQ4KCodec()
    hdr = np.zeros((1, 16), dtype=np.uint8)
    hdr[0, 0:2] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8).copy()
    hdr[0, 2:4] = np.frombuffer(np.float16(0.5).tobytes(), dtype=np.uint8).copy()
    sc = np.array([[10, 0, 10, 10, 10, 10, 10, 10]], dtype=np.uint8)
    mn = np.full((1, 8), 5, dtype=np.uint8)
    hdr[0, 4:16] = _pack_k4_scales_mins(sc, mn)[0]
    codes = np.zeros((1, 256), dtype=np.uint8)
    codes[0, 32:64] = 7
    dec = codec.decode_fp64(codes, hdr)
    c_out, h_out, audit = codec.encode(
        dec,
        hdr,
        orig_codes=codes,
        mse_opt=True,
        absorption=absorption,  # type: ignore[arg-type]
    )
    assert audit.alpha0_bit_exact is True
    assert audit.shrunk_blocks == 0
    assert np.array_equal(c_out, codes)
    assert np.array_equal(h_out, hdr)
    assert codec.verify_roundtrip(codes, hdr).alpha0_bit_exact is True


def test_q4k_offset_aware_scale_growth_and_path_b_ceiling():
    """Scale growth must account for the stored offset so targets stay representable."""
    codec = GGUFQ4KCodec()
    d = np.frombuffer(np.float16(2.0**-10).tobytes(), dtype=np.uint8).copy()
    hdr = np.zeros((1, 16), dtype=np.uint8)
    hdr[0, 0:2] = d
    hdr[0, 2:4] = d
    hdr[0, 4:16] = np.array([1, 0, 0, 0, 63, 0, 0, 0, 0x30, 0x30, 0x30, 0x30], dtype=np.uint8)
    orig_codes = np.full((1, 256), 15, dtype=np.uint8)
    target = np.zeros((1, 256), dtype=np.float64)
    _, h_out, audit = codec.encode(
        target, hdr, orig_codes=orig_codes, mse_opt=False, absorption="nearest"
    )
    assert audit.shrunk_blocks == 0
    assert audit.max_abs_error <= 1e-12
    d_eff, m_eff = codec._decode_headers_fp64(h_out)
    d_eff = np.repeat(d_eff, 32, axis=1)
    m_eff = np.repeat(m_eff, 32, axis=1)
    assert np.all(target >= -m_eff - 1e-12)
    assert np.all(target <= 15.0 * d_eff - m_eff + 1e-12)

    # Path B: stored offset must not round down below the target minimum.
    dmin = np.frombuffer(np.float16(2.0**-10).tobytes(), dtype=np.uint8).copy()
    hdr2 = np.zeros((1, 16), dtype=np.uint8)
    hdr2[0, 0:2] = np.frombuffer(np.float16(0.001).tobytes(), dtype=np.uint8).copy()
    hdr2[0, 2:4] = dmin
    hdr2[0, 4:16] = np.full(12, 0x3F, dtype=np.uint8)
    target2 = np.zeros((1, 256), dtype=np.float64)
    target2[0, 0] = -0.0008
    target2[0, 1] = 20.0
    _, h2, a2 = codec.encode(target2, hdr2, mse_opt=False, absorption="nearest")
    d_eff2, m_eff2 = codec._decode_headers_fp64(h2)
    d_eff2 = np.repeat(d_eff2, 32, axis=1)
    m_eff2 = np.repeat(m_eff2, 32, axis=1)
    q = (target2 + m_eff2) / np.maximum(d_eff2, 1e-30)
    assert a2.shrunk_blocks == 0
    assert float(q.max()) <= 15.0 + 1e-9
    assert float(q.min()) >= -1e-9


def test_routed_diagonal_curvature_native_mxfp4_expert():
    """Proves routed MoE experts stored in native MXFP4 can be edited in-place directly."""
    rng = np.random.default_rng(505)
    m, k = 512, 256
    codec = MXFP4Block32Codec()
    orig_c = rng.integers(0, 16, size=(m, k), dtype=np.uint8)
    orig_s = rng.integers(120, 123, size=(m, k // 32), dtype=np.uint8)
    w0 = codec.decode_fp64(orig_c, orig_s)

    q_dir = orth_basis([rng.standard_normal(m)])
    h_diag = np.full(k, 0.05, dtype=np.float64)
    h_diag[:16] = 100.0
    res = routed_diagonal_curvature_update(w0, q_dir, h_diag, n_tokens=64, alpha=1.0, rho=1.0)

    c_near, s_near, _ = codec.encode(res.W_new, orig_s, orig_codes=orig_c, absorption="nearest")
    c_stay, s_stay, a_stay = codec.encode(
        res.W_new,
        orig_s,
        orig_codes=orig_c,
        absorption="sr-stay",
        seed=7,
        subspace_u=q_dir,
    )
    w_near = codec.decode_fp64(c_near, s_near)
    w_stay = codec.decode_fp64(c_stay, s_stay)
    q0 = q_dir[:, 0]
    proj0 = q0 @ w0
    p2 = float(np.dot(proj0, proj0))
    ret_near = float(np.dot(q0 @ w_near, proj0) / p2)
    ret_stay = float(np.dot(q0 @ w_stay, proj0) / p2)
    assert a_stay.shrunk_blocks == 0
    assert abs(ret_near) > 0.30
    assert abs(ret_stay) < 0.05
