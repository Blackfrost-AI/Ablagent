"""Tests for Curvature-Weighted DWM engine (pure NumPy FP64 invariants)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ablagent.cli import main
from ablagent.curvature import (
    BenignHessianAccumulator,
    CurvatureUpdateResult,
    curvature_update,
    orth_basis,
    project_orthogonal,
    routed_diagonal_curvature_update,
    run_curvature_self_test,
    safe_dinv_dir,
    solve_damped_cholesky,
)
from ablagent.errors import ValidationError


def test_self_test_passes_all_six_invariants():
    report = run_curvature_self_test()
    assert report["passed"] is True
    assert set(report["checks"]) == {
        "alpha0_bit_exact",
        "isotropic_recovers_euclidean",
        "benign_energy_reduction",
        "mgs_protected_subspace_orthogonality",
        "routed_diagonal_shrinkage_stability",
        "tikhonov_pd_fallback",
    }
    assert all(report["checks"].values())
    assert report["telemetry"]["mgs_max_leak"] < 1e-13
    assert report["telemetry"]["benign_energy_ratio"] < 0.25


def test_cli_curvature_self_test(capsys):
    assert main(["curvature-self-test"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "ablagent.curvature-self-test.v1"
    assert payload["passed"] is True
    assert payload["curvature"]["passed"] is True
    assert payload["codecs"]["passed"] is True


def test_hessian_accumulator_streaming_matches_batch_and_guards_min_tokens():
    rng = np.random.default_rng(1)
    x1 = rng.standard_normal((12, 16))
    x2 = rng.standard_normal((20, 16))
    acc = BenignHessianAccumulator(16)
    assert acc.trace == 0.0
    acc.update(x1)
    acc.update(x2)
    acc.assert_minimum_tokens(32)
    with pytest.raises(ValidationError, match="insufficient"):
        acc.assert_minimum_tokens(33)

    h = acc.finalize()
    full = np.concatenate([x1, x2], axis=0)
    expected = (full.T @ full) / float(full.shape[0])
    assert np.allclose(h, expected, atol=1e-13)
    assert np.array_equal(h, h.T)
    diag = acc.diagnostics()
    assert diag["n_tokens"] == 32
    assert diag["is_psd"] is True
    assert abs(diag["trace"] - float(np.trace(expected))) < 1e-12


def test_hessian_accumulator_rejects_bad_inputs():
    acc = BenignHessianAccumulator(8)
    with pytest.raises(ValidationError, match="0 tokens"):
        acc.finalize()
    with pytest.raises(ValidationError, match="last dim"):
        acc.update(np.zeros((4, 7)))
    bad = np.zeros((2, 8))
    bad[0, 0] = np.nan
    with pytest.raises(ValidationError, match="non-finite"):
        acc.update(bad)


def test_solve_damped_cholesky_fallback_and_exact_lambda():
    h = np.eye(8, dtype=np.float64)
    h[0, 0] = -0.4  # mean_diag = 6.6 / 8 = 0.825; rho = 0.25 -> base = 0.20625 < 0.4
    chol, lam = solve_damped_cholesky(h, rho=0.25, fallback_multipliers=(1.0, 2.0, 5.0, 10.0))
    assert lam == pytest.approx(0.25 * (6.6 / 8.0) * 2.0)
    assert np.allclose(chol @ chol.T, h + lam * np.eye(8), atol=1e-12)

    # Exhausting fallback multipliers raises RuntimeError.
    h_neg = -10.0 * np.eye(4, dtype=np.float64)
    with pytest.raises(RuntimeError, match="Cholesky failed"):
        solve_damped_cholesky(h_neg, rho=1.0, fallback_multipliers=(1.0, 2.0))


def test_curvature_update_rank2_isotropic_and_cap_and_norm_restore():
    rng = np.random.default_rng(3)
    w = rng.standard_normal((32, 48))
    w[0, 0] = -0.0
    q = orth_basis([rng.standard_normal(32), rng.standard_normal(32)])

    res0 = curvature_update(w, q, np.eye(48), alpha=0.0, rho=5.0)
    assert isinstance(res0, CurvatureUpdateResult)
    assert res0.W_new.tobytes() == w.tobytes()
    assert res0.rel_fro == 0.0 and res0.benign_energy_ratio == 1.0

    # Rank-2 isotropic limit matches exact Euclidean rank-2 edit.
    res_iso = curvature_update(w, q, np.eye(48), alpha=2.5, rho=5.0)
    w_euc = w - 2.5 * (q @ (q.T @ w))
    assert np.allclose(res_iso.W_new, w_euc, atol=1e-12)
    assert res_iso.benign_energy_ratio == pytest.approx(1.0, abs=1e-12)
    assert res_iso.signed_ret_q0 == pytest.approx(-1.5, abs=1e-12)

    # cap_rel_fro bounds the update norm.
    res_cap = curvature_update(w, q, np.eye(48), alpha=4.0, rho=5.0, cap_rel_fro=0.05)
    assert res_cap.capped is True
    assert res_cap.rel_fro == pytest.approx(0.05, abs=1e-10)
    assert res_cap.alpha_eff < 4.0

    # norm_restore preserves row or Frobenius norms.
    res_row = curvature_update(w, q, np.eye(48), alpha=1.0, rho=5.0, norm_restore="row")
    assert np.allclose(np.linalg.norm(res_row.W_new, axis=1), np.linalg.norm(w, axis=1), atol=1e-12)
    res_fro = curvature_update(w, q, np.eye(48), alpha=1.0, rho=5.0, norm_restore="frobenius")
    assert np.linalg.norm(res_fro.W_new) == pytest.approx(np.linalg.norm(w), rel=1e-12)


def test_routed_diagonal_curvature_shrinkage_and_float32_support():
    rng = np.random.default_rng(5)
    w = rng.standard_normal((24, 32)).astype(np.float32)
    q = orth_basis([rng.standard_normal(24)])
    h_diag = np.full(32, 0.005, dtype=np.float64)
    h_diag[:4] = 200.0

    r_zero_alpha = routed_diagonal_curvature_update(w, q, h_diag, n_tokens=4, alpha=0.0, rho=1.0)
    assert r_zero_alpha.W_new.dtype == np.float32
    assert r_zero_alpha.W_new.tobytes() == w.tobytes()

    r_empty = routed_diagonal_curvature_update(w, q, h_diag, n_tokens=0, alpha=1.0, rho=1.0)
    w_euc = (w.astype(np.float64) - (q @ (q.T @ w.astype(np.float64)))).astype(np.float32)
    assert np.array_equal(r_empty.W_new, w_euc)

    r_rare = routed_diagonal_curvature_update(
        w, q, h_diag, n_tokens=2, alpha=1.5, rho=0.5, min_tokens=16, cap_rel_fro=0.2
    )
    assert r_rare.W_new.dtype == np.float32
    assert np.isfinite(r_rare.W_new).all()
    assert r_rare.rel_fro <= 0.2 + 1e-6


def test_safe_dinv_dir_and_project_orthogonal_leak_bound():
    rng = np.random.default_rng(9)
    r = rng.standard_normal(64)
    d = np.abs(rng.standard_normal(64)) + 0.05
    d[0] = 1e-9  # tiny scale channel must be floored, not blow up
    q_prot = orth_basis([rng.standard_normal(64), rng.standard_normal(64), rng.standard_normal(64)])

    out = safe_dinv_dir(r, d, floor_q=0.05, winsor_sigma=5.0, q_prot=q_prot)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-12)
    assert float(np.max(np.abs(q_prot.T @ out))) < 1e-13

    # Also handles non-orthogonal columns in Q_prot.
    raw_prot = rng.standard_normal((64, 4))
    clean, leak = project_orthogonal(rng.standard_normal(64) * 50.0, raw_prot)
    assert leak < 1e-12
    assert float(np.max(np.abs(orth_basis(raw_prot.T).T @ clean)) / np.linalg.norm(clean)) < 1e-12
