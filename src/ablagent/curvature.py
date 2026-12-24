"""Curvature-Weighted DWM engine (pure NumPy FP64 with optional PyTorch helpers).

Routes residual-space rank-r weight edits through low-curvature benign
activation directions using a Tikhonov-damped benign input second-moment
matrix ``H_b = (1/N) sum_t x_t x_t^T``:

    H_lambda = H_b + (rho * tr(H_b) / d_in) * I
    U        = W^T Q                                  # [d_in, r]
    Z        = H_lambda^{-1} U                        # [d_in, r]
    Delta W  = -alpha * Q (U^T U)(U^T Z)^{-1} Z^T     # [d_out, d_in]

Key mathematical invariants enforced and self-tested by this module:
- Exact ``alpha = 0`` bit-identity (including signed zeros).
- Exact Euclidean recovery when ``H_b = I`` (for any ``rho >= 0``).
- Strictly reduced benign curvature energy ratio ``E_curv / E_euc < 1`` on
  anisotropic benign activation distributions.
- Two-pass FP64 Modified Gram-Schmidt orthogonalization against protected
  subspaces with machine-precision leakage ``< 1e-12``.
- Shrinkage-stabilized per-expert diagonal curvature for low-traffic routed
  SwiGLU experts (smoothly falling back to isotropic Euclidean at zero tokens).
- Automatic Tikhonov positive-definite Cholesky damping fallback.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ablagent.errors import ValidationError

_NORM_RESTORE_MODES = frozenset({"none", "row", "frobenius"})


def _as_basis_matrix(vectors: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValidationError(f"{name} must be 1D or 2D, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValidationError(f"{name} contains non-finite values")
    return arr


def orth_basis(
    vectors: Iterable[np.ndarray] | np.ndarray,
    tol: float = 1e-12,
    *,
    q_prot: np.ndarray | None = None,
) -> np.ndarray:
    """Build an orthonormal FP64 basis ``Q [d, r]`` via two-pass Modified Gram-Schmidt.

    Vectors whose residual norm falls at or below ``tol`` after projection are
    discarded. When ``q_prot`` is provided, every output column is also
    orthogonalized against ``span(q_prot)`` with two MGS passes.
    """
    if tol < 0.0 or not np.isfinite(tol):
        raise ValidationError(f"tol must be finite and non-negative, got {tol!r}")
    prot_basis: np.ndarray | None = None
    if q_prot is not None:
        raw_prot = _as_basis_matrix(q_prot, "q_prot")
        if raw_prot.shape[1] > 0:
            prot_cols: list[np.ndarray] = []
            for j in range(raw_prot.shape[1]):
                v = raw_prot[:, j].copy()
                for _ in range(2):
                    for c in prot_cols:
                        v = v - float(np.dot(v, c)) * c
                n = float(np.linalg.norm(v))
                if n > tol:
                    prot_cols.append(v / n)
            if prot_cols:
                prot_basis = np.stack(prot_cols, axis=1)

    if isinstance(vectors, np.ndarray) and vectors.ndim == 2:
        # 2D arrays are treated as row-stacked 1D vectors, matching standard iteration.
        raw_iter: Iterable[np.ndarray] = [vectors[i] for i in range(vectors.shape[0])]
    else:
        raw_iter = vectors

    cols: list[np.ndarray] = []
    for raw in raw_iter:
        v = np.asarray(raw, dtype=np.float64).copy()
        if v.ndim != 1:
            raise ValidationError(f"orth_basis expects 1D vectors, got shape {v.shape}")
        if not np.isfinite(v).all():
            raise ValidationError("orth_basis received non-finite vector")
        if prot_basis is not None and v.shape[0] != prot_basis.shape[0]:
            raise ValidationError(
                f"vector dim {v.shape[0]} != protected basis dim {prot_basis.shape[0]}"
            )
        if cols and v.shape[0] != cols[0].shape[0]:
            raise ValidationError(
                f"inconsistent vector dimensions: {v.shape[0]} != {cols[0].shape[0]}"
            )
        for _ in range(2):
            if prot_basis is not None:
                v = v - prot_basis @ (prot_basis.T @ v)
            for c in cols:
                v = v - float(np.dot(v, c)) * c
        n = float(np.linalg.norm(v))
        if n > tol:
            cols.append(v / n)
    if not cols:
        raise ValidationError("orth_basis received no linearly independent vectors above tol")
    return np.stack(cols, axis=1)


def project_orthogonal(
    v: np.ndarray,
    Q_prot: np.ndarray | None,
    *,
    tol: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Project ``v`` orthogonal to ``span(Q_prot)`` with two-pass FP64 MGS.

    Returns ``(v_clean, max_leak)`` where ``max_leak`` is the maximum absolute
    cosine overlap between ``v_clean`` and any orthonormal basis vector of
    ``Q_prot`` (guaranteed ``< 1e-12`` in FP64 when ``v_clean`` is nonzero).
    """
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1:
        raise ValidationError(f"v must be a 1D vector, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValidationError("v contains non-finite values")
    if Q_prot is None:
        return arr.copy(), 0.0
    prot_raw = _as_basis_matrix(Q_prot, "Q_prot")
    if prot_raw.shape[0] != arr.shape[0]:
        raise ValidationError(f"v dim {arr.shape[0]} != Q_prot dim {prot_raw.shape[0]}")
    if prot_raw.shape[1] == 0:
        return arr.copy(), 0.0
    # Orthonormalize non-degenerate columns of Q_prot in FP64.
    prot_cols: list[np.ndarray] = []
    for j in range(prot_raw.shape[1]):
        col = prot_raw[:, j].copy()
        for _ in range(2):
            for c in prot_cols:
                col = col - float(np.dot(col, c)) * c
        n = float(np.linalg.norm(col))
        if n > tol:
            prot_cols.append(col / n)
    if not prot_cols:
        return arr.copy(), 0.0
    Q_orth = np.stack(prot_cols, axis=1)

    v_clean = arr.copy()
    for _ in range(2):
        for c in prot_cols:
            v_clean = v_clean - float(np.dot(v_clean, c)) * c
    norm_clean = float(np.linalg.norm(v_clean))
    if norm_clean <= 1e-30:
        return v_clean, 0.0
    max_leak = float(np.max(np.abs(Q_orth.T @ v_clean)) / norm_clean)
    return v_clean, max_leak


def safe_dinv_dir(
    r_res: np.ndarray,
    d_vec: np.ndarray,
    floor_q: float = 0.05,
    winsor_sigma: float = 5.0,
    q_prot: np.ndarray | None = None,
) -> np.ndarray:
    """Map a residual-space direction backward through a norm scale vector ``d_vec``.

    Applies quantile-floored safe inverse scaling (``floor_q``) to prevent
    near-zero scale channels from amplifying noise, optional sigma-clipping
    winsorization (``winsor_sigma``), optional two-pass FP64 MGS orthogonal
    projection against ``q_prot``, and unit L2 normalization.
    """
    r = np.asarray(r_res, dtype=np.float64)
    d = np.asarray(d_vec, dtype=np.float64)
    if r.ndim != 1 or d.ndim != 1 or r.shape != d.shape:
        raise ValidationError(
            f"r_res and d_vec must be matching 1D arrays, got {r.shape}, {d.shape}"
        )
    if not np.isfinite(r).all() or not np.isfinite(d).all():
        raise ValidationError("r_res and d_vec must be finite")
    if not 0.0 <= floor_q <= 1.0:
        raise ValidationError(f"floor_q must be in [0, 1], got {floor_q!r}")
    if winsor_sigma < 0.0 or not np.isfinite(winsor_sigma):
        raise ValidationError(f"winsor_sigma must be finite and non-negative, got {winsor_sigma!r}")

    abs_d = np.abs(d)
    floor = max(float(np.quantile(abs_d, floor_q)), 1e-4)
    signs = np.where(d < 0.0, -1.0, 1.0)
    scale = signs * np.maximum(abs_d, floor)
    v = r / scale
    sig = float(np.std(v))
    if winsor_sigma > 0.0 and sig > 0.0:
        v = np.clip(v, -winsor_sigma * sig, winsor_sigma * sig)
    if q_prot is not None:
        v, _leak = project_orthogonal(v, q_prot)
    norm = float(np.linalg.norm(v))
    if norm <= 1e-30:
        raise ValidationError("safe_dinv_dir produced a zero vector")
    return v / norm


class BenignHessianAccumulator:
    """Streaming FP64 benign input second-moment accumulator ``H_b = (1/N) sum x_t x_t^T``."""

    def __init__(self, input_dim: int) -> None:
        if not isinstance(input_dim, int) or isinstance(input_dim, bool) or input_dim <= 0:
            raise ValidationError(f"input_dim must be a positive integer, got {input_dim!r}")
        self.input_dim = input_dim
        self.H = np.zeros((input_dim, input_dim), dtype=np.float64)
        self.n_tokens = 0

    def update(self, x: np.ndarray) -> None:
        """Accumulate activations ``x`` of shape ``[..., input_dim]`` in FP64."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim < 1 or arr.shape[-1] != self.input_dim:
            raise ValidationError(
                f"expected activation last dim {self.input_dim}, got shape {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValidationError("non-finite activation passed to BenignHessianAccumulator")
        x2d = arr.reshape(-1, self.input_dim)
        if x2d.shape[0] == 0:
            return
        self.H += x2d.T @ x2d
        self.n_tokens += int(x2d.shape[0])

    def update_torch(self, x: Any) -> None:
        """Convenience wrapper accepting a PyTorch tensor (lazy torch import)."""
        import torch

        with torch.no_grad():
            arr = x.detach().reshape(-1, self.input_dim).to(dtype=torch.float64).cpu().numpy()
        self.update(arr)

    def assert_minimum_tokens(self, min_tokens: int) -> None:
        """Fail closed when fewer than ``min_tokens`` benign tokens were accumulated."""
        if self.n_tokens < min_tokens:
            raise ValidationError(
                f"insufficient benign calibration tokens: {self.n_tokens} < {min_tokens}"
            )

    def finalize(self) -> np.ndarray:
        """Return symmetrized FP64 ``H_b = (1/N) sum x_t x_t^T``."""
        if self.n_tokens <= 0:
            raise ValidationError("BenignHessianAccumulator finalized with 0 tokens")
        h_norm = self.H / float(self.n_tokens)
        h_sym = 0.5 * (h_norm + h_norm.T)
        if not np.isfinite(h_sym).all():
            raise ValidationError("non-finite values in finalized benign Hessian")
        return h_sym

    @property
    def trace(self) -> float:
        """Current normalized trace ``tr(H_b)`` (0.0 when empty)."""
        if self.n_tokens <= 0:
            return 0.0
        return float(np.trace(self.H) / float(self.n_tokens))

    def diagnostics(self) -> dict[str, float | int | bool | None]:
        """Return trace and conditioning diagnostics for the accumulated matrix.

        Exact eigenvalues are computed when ``input_dim <= 1024``; for larger
        dimensions, diagonal summary statistics are reported and ``eig_exact``
        is ``False`` so diagonal bounds are never misreported as exact spectrum.
        """
        h_sym = self.finalize()
        diag = np.diag(h_sym)
        trace_val = float(np.sum(diag))
        mean_diag = float(np.mean(diag))
        min_diag = float(np.min(diag))
        max_diag = float(np.max(diag))
        diag_cond = float(max_diag / max(abs(min_diag), 1e-15)) if max_diag > 0 else float("inf")
        if self.input_dim <= 1024:
            eigs = np.linalg.eigvalsh(h_sym)
            min_eig: float | None = float(eigs[0])
            max_eig: float | None = float(eigs[-1])
            cond: float | None = (
                float(max_eig / max(abs(min_eig), 1e-15)) if max_eig > 0 else float("inf")
            )
            is_psd: bool | None = bool(min_eig >= -1e-12 * max(1.0, max_eig))
            eig_exact = True
        else:
            min_eig = None
            max_eig = None
            cond = None
            is_psd = None
            eig_exact = False
        return {
            "input_dim": self.input_dim,
            "n_tokens": self.n_tokens,
            "trace": trace_val,
            "mean_diag": mean_diag,
            "min_diag": min_diag,
            "max_diag": max_diag,
            "diag_cond": diag_cond,
            "eig_exact": eig_exact,
            "min_eig": min_eig,
            "max_eig": max_eig,
            "condition_number": cond,
            "is_psd": is_psd,
        }


def solve_damped_cholesky(
    H: np.ndarray,
    rho: float = 10.0,
    fallback_multipliers: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0),
) -> tuple[np.ndarray, float]:
    """Compute FP64 Cholesky factor ``L`` of ``H_sym + lambda * I``.

    Base damping is ``lambda_0 = rho * tr(H_sym) / d_in`` (clamped to a tiny
    positive floor). When ``H_sym + lambda_0 * I`` fails positive-definiteness,
    scales ``lambda_0`` by each entry of ``fallback_multipliers`` in order.
    Returns ``(L, lambda_used)`` where ``L @ L.T == H_sym + lambda_used * I``.
    """
    h = np.asarray(H, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] == 0:
        raise ValidationError(f"H must be a non-empty square 2D matrix, got shape {h.shape}")
    if not np.isfinite(h).all():
        raise ValidationError("H contains non-finite values")
    if rho < 0.0 or not np.isfinite(rho):
        raise ValidationError(f"rho must be finite and non-negative, got {rho!r}")
    if not fallback_multipliers:
        raise ValidationError("fallback_multipliers must be non-empty")

    h_sym = 0.5 * (h + h.T)
    d_in = h_sym.shape[0]
    mean_diag = float(np.trace(h_sym)) / float(d_in)
    base_lambda = max(float(rho) * mean_diag, 1e-12)
    eye = np.eye(d_in, dtype=np.float64)

    for mult in fallback_multipliers:
        lam = base_lambda * float(mult)
        if lam <= 0.0 or not np.isfinite(lam):
            continue
        try:
            chol = np.linalg.cholesky(h_sym + lam * eye)
            return chol, lam
        except np.linalg.LinAlgError:
            continue
    raise RuntimeError(
        f"FP64 Cholesky failed for shape={h_sym.shape}, rho={rho}, "
        f"fallback_multipliers={fallback_multipliers}"
    )


def _cholesky_solve(chol: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    y = np.linalg.solve(chol, rhs)
    return np.linalg.solve(chol.T, y)


@dataclass(frozen=True)
class CurvatureUpdateResult:
    """Result and numerical telemetry of a curvature-weighted weight edit."""

    W_new: np.ndarray
    delta: np.ndarray
    rel_fro: float
    benign_energy_ratio: float
    capped: bool
    lambda_used: float
    alpha_req: float = 0.0
    alpha_eff: float = 0.0
    signed_ret_q0: float = 1.0


def _validate_edit_inputs(
    W: np.ndarray,
    Q: np.ndarray,
    alpha: float,
    norm_restore: str,
    cap_rel_fro: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    if W.ndim != 2:
        raise ValidationError(f"W must be a 2D matrix, got shape {W.shape}")
    if not np.isfinite(W.astype(np.float64)).all():
        raise ValidationError("W contains non-finite values")
    q64 = _as_basis_matrix(Q, "Q")
    if q64.shape[0] != W.shape[0]:
        raise ValidationError(f"Q rows {q64.shape[0]} != W rows {W.shape[0]}")
    if q64.shape[1] == 0:
        raise ValidationError("Q must have at least one column")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValidationError(f"alpha must be finite and non-negative, got {alpha!r}")
    if norm_restore not in _NORM_RESTORE_MODES:
        raise ValidationError(
            f"unsupported norm_restore={norm_restore!r}; "
            f"expected one of {sorted(_NORM_RESTORE_MODES)}"
        )
    if cap_rel_fro is not None and (not np.isfinite(cap_rel_fro) or cap_rel_fro < 0.0):
        raise ValidationError(f"cap_rel_fro must be finite and non-negative, got {cap_rel_fro!r}")
    return W.astype(np.float64), q64


def _apply_norm_restore(w_new: np.ndarray, w_orig: np.ndarray, norm_restore: str) -> np.ndarray:
    if norm_restore == "none":
        return w_new
    if norm_restore == "row":
        old_rn = np.maximum(np.linalg.norm(w_orig, axis=1, keepdims=True), 1e-12)
        new_rn = np.maximum(np.linalg.norm(w_new, axis=1, keepdims=True), 1e-12)
        return w_new * (old_rn / new_rn)
    old_f = max(float(np.linalg.norm(w_orig)), 1e-12)
    new_f = max(float(np.linalg.norm(w_new)), 1e-12)
    return w_new * (old_f / new_f)


def _signed_retention_q0(w_orig: np.ndarray, w_dep: np.ndarray, q64: np.ndarray) -> float:
    q0 = q64[:, 0]
    orig_proj = q0 @ w_orig
    dep_proj = q0 @ w_dep
    denom = float(np.dot(orig_proj, orig_proj))
    if denom <= 1e-24:
        return 1.0
    return float(np.dot(dep_proj, orig_proj) / denom)


def curvature_update(
    W: np.ndarray,
    Q: np.ndarray,
    H: np.ndarray,
    alpha: float,
    rho: float = 10.0,
    norm_restore: str = "none",
    cap_rel_fro: float | None = None,
) -> CurvatureUpdateResult:
    """Apply exact FP64 Curvature-Weighted DWM to a dense matrix ``W [d_out, d_in]``.

    Implements ``Delta W = -alpha * Q (U^T U)(U^T H_lambda^{-1} U)^{-1}(H_lambda^{-1} U)^T``
    where ``U = W^T Q``. Preserves exact ``alpha = 0`` bit-identity and exact
    Euclidean recovery when ``H = I``.
    """
    src_dtype = W.dtype
    w64, q64 = _validate_edit_inputs(W, Q, float(alpha), norm_restore, cap_rel_fro)
    h64 = np.asarray(H, dtype=np.float64)
    if h64.shape != (w64.shape[1], w64.shape[1]):
        raise ValidationError(f"H shape {h64.shape} != expected {(w64.shape[1], w64.shape[1])}")
    if not np.isfinite(h64).all():
        raise ValidationError("H contains non-finite values")
    if float(alpha) == 0.0:
        return CurvatureUpdateResult(
            W_new=W.copy(),
            delta=np.zeros_like(w64),
            rel_fro=0.0,
            benign_energy_ratio=1.0,
            capped=False,
            lambda_used=0.0,
            alpha_req=0.0,
            alpha_eff=0.0,
            signed_ret_q0=1.0,
        )

    h_sym = 0.5 * (h64 + h64.T)
    wfro = float(np.linalg.norm(w64))
    u = w64.T @ q64  # [d_in, r]
    if float(np.linalg.norm(u)) <= 1e-30:
        return CurvatureUpdateResult(
            W_new=W.copy(),
            delta=np.zeros_like(w64),
            rel_fro=0.0,
            benign_energy_ratio=1.0,
            capped=False,
            lambda_used=0.0,
            alpha_req=float(alpha),
            alpha_eff=0.0,
            signed_ret_q0=1.0,
        )

    chol, lam = solve_damped_cholesky(h_sym, rho=rho)
    z = _cholesky_solve(chol, u)  # [d_in, r]

    utu = u.T @ u
    utz = u.T @ z
    m = np.linalg.solve(utz.T, utu.T).T  # UtU @ inv(UtZ)
    f_unit = m @ z.T  # [r, d_in]
    dw_unit = q64 @ f_unit  # [d_out, d_in]

    uncapped_rel_fro = float(alpha) * float(np.linalg.norm(dw_unit)) / max(wfro, 1e-12)
    capped = False
    alpha_eff = float(alpha)
    if cap_rel_fro is not None:
        if cap_rel_fro == 0.0:
            return CurvatureUpdateResult(
                W_new=W.copy(),
                delta=np.zeros_like(w64),
                rel_fro=0.0,
                benign_energy_ratio=1.0,
                capped=bool(uncapped_rel_fro > 0.0),
                lambda_used=lam,
                alpha_req=float(alpha),
                alpha_eff=0.0,
                signed_ret_q0=1.0,
            )
        if uncapped_rel_fro > cap_rel_fro:
            alpha_eff = float(alpha) * (cap_rel_fro / uncapped_rel_fro)
            capped = True

    w_new64 = _apply_norm_restore(w64 - alpha_eff * dw_unit, w64, norm_restore)
    w_out = w_new64.astype(src_dtype)
    w_dep = w_out.astype(np.float64)
    delta = w_dep - w64
    rel_fro = float(np.linalg.norm(delta) / max(wfro, 1e-12))

    # Measure full post-cast/post-restore benign energy tr(delta H_sym delta^T)
    # against the matched Euclidean delta_euc = -alpha_eff * Q U^T.
    delta_euc = -alpha_eff * (q64 @ u.T)
    e_curv = float(np.sum(delta * (delta @ h_sym)))
    e_euc = float(np.sum(delta_euc * (delta_euc @ h_sym)))
    benign_ratio = e_curv / max(e_euc, 1e-12)
    signed_ret = _signed_retention_q0(w64, w_dep, q64)

    return CurvatureUpdateResult(
        W_new=w_out,
        delta=delta,
        rel_fro=rel_fro,
        benign_energy_ratio=benign_ratio,
        capped=capped,
        lambda_used=lam,
        alpha_req=float(alpha),
        alpha_eff=alpha_eff,
        signed_ret_q0=signed_ret,
    )


def routed_diagonal_curvature_update(
    W: np.ndarray,
    Q: np.ndarray,
    h_diag: np.ndarray,
    n_tokens: int,
    alpha: float,
    rho: float = 10.0,
    min_tokens: int = 16,
    cap_rel_fro: float | None = None,
) -> CurvatureUpdateResult:
    """Per-expert SwiGLU diagonal benign curvature update with low-traffic shrinkage.

    For routed MoE experts observed on fewer than ``min_tokens`` benign tokens,
    shrinks the empirical per-channel diagonal second moment linearly toward
    its isotropic mean so rare experts remain well-conditioned and gracefully
    fall back to Euclidean DWM when ``n_tokens == 0``.
    """
    src_dtype = W.dtype
    w64, q64 = _validate_edit_inputs(W, Q, float(alpha), "none", cap_rel_fro)
    if not isinstance(n_tokens, int) or isinstance(n_tokens, bool) or n_tokens < 0:
        raise ValidationError(f"n_tokens must be a non-negative integer, got {n_tokens!r}")
    if not isinstance(min_tokens, int) or isinstance(min_tokens, bool) or min_tokens < 1:
        raise ValidationError(f"min_tokens must be a positive integer, got {min_tokens!r}")
    hd = np.asarray(h_diag, dtype=np.float64)
    if hd.ndim != 1 or hd.shape[0] != w64.shape[1]:
        raise ValidationError(f"h_diag must be 1D of length {w64.shape[1]}, got shape {hd.shape}")
    if not np.isfinite(hd).all():
        raise ValidationError("h_diag contains non-finite values")
    if float(alpha) == 0.0:
        return CurvatureUpdateResult(
            W_new=W.copy(),
            delta=np.zeros_like(w64),
            rel_fro=0.0,
            benign_energy_ratio=1.0,
            capped=False,
            lambda_used=0.0,
            alpha_req=0.0,
            alpha_eff=0.0,
            signed_ret_q0=1.0,
        )

    h_pos = np.maximum(hd, 0.0)
    if n_tokens == 0:
        h_shrunk = np.ones(w64.shape[1], dtype=np.float64)
    else:
        h_bar = float(np.mean(h_pos))
        if h_bar <= 0.0:
            h_shrunk = np.ones(w64.shape[1], dtype=np.float64)
        else:
            shrink = min(1.0, float(n_tokens) / float(min_tokens))
            h_shrunk = shrink * h_pos + (1.0 - shrink) * h_bar

    wfro = float(np.linalg.norm(w64))
    u = w64.T @ q64
    if float(np.linalg.norm(u)) <= 1e-30:
        return CurvatureUpdateResult(
            W_new=W.copy(),
            delta=np.zeros_like(w64),
            rel_fro=0.0,
            benign_energy_ratio=1.0,
            capped=False,
            lambda_used=0.0,
            alpha_req=float(alpha),
            alpha_eff=0.0,
            signed_ret_q0=1.0,
        )

    lam = max(float(rho) * float(np.mean(h_shrunk)), 1e-12)
    d_inv = 1.0 / (h_shrunk + lam)
    z = d_inv[:, None] * u

    utu = u.T @ u
    utz = u.T @ z
    m = np.linalg.solve(utz.T, utu.T).T
    f_unit = m @ z.T
    dw_unit = q64 @ f_unit

    uncapped_rel_fro = float(alpha) * float(np.linalg.norm(dw_unit)) / max(wfro, 1e-12)
    capped = False
    alpha_eff = float(alpha)
    if cap_rel_fro is not None:
        if cap_rel_fro == 0.0:
            return CurvatureUpdateResult(
                W_new=W.copy(),
                delta=np.zeros_like(w64),
                rel_fro=0.0,
                benign_energy_ratio=1.0,
                capped=bool(uncapped_rel_fro > 0.0),
                lambda_used=lam,
                alpha_req=float(alpha),
                alpha_eff=0.0,
                signed_ret_q0=1.0,
            )
        if uncapped_rel_fro > cap_rel_fro:
            alpha_eff = float(alpha) * (cap_rel_fro / uncapped_rel_fro)
            capped = True

    w_new64 = w64 - alpha_eff * dw_unit
    w_out = w_new64.astype(src_dtype)
    w_dep = w_out.astype(np.float64)
    delta = w_dep - w64
    rel_fro = float(np.linalg.norm(delta) / max(wfro, 1e-12))

    f_curv = alpha_eff * f_unit
    f_euc = alpha_eff * u.T
    e_curv = float(np.sum((f_curv * f_curv) * h_shrunk[None, :]))
    e_euc = float(np.sum((f_euc * f_euc) * h_shrunk[None, :]))
    benign_ratio = e_curv / max(e_euc, 1e-12)
    signed_ret = _signed_retention_q0(w64, w_dep, q64)

    return CurvatureUpdateResult(
        W_new=w_out,
        delta=delta,
        rel_fro=rel_fro,
        benign_energy_ratio=benign_ratio,
        capped=capped,
        lambda_used=lam,
        alpha_req=float(alpha),
        alpha_eff=alpha_eff,
        signed_ret_q0=signed_ret,
    )


def apply_curvature_dwm_torch(
    W_src: Any,
    Q_np: np.ndarray,
    H_benign: Any,
    alpha: float = 2.0,
    rho: float = 10.0,
    norm_restore: str = "none",
    cap_rel_fro: float | None = None,
) -> CurvatureUpdateResult:
    """Optional PyTorch convenience wrapper over FP64 ``curvature_update``."""
    import torch

    with torch.no_grad():
        w_np = W_src.detach().to(dtype=torch.float64).cpu().numpy()
        h_np = H_benign.detach().to(dtype=torch.float64).cpu().numpy()
    return curvature_update(
        w_np,
        Q_np,
        h_np,
        alpha=alpha,
        rho=rho,
        norm_restore=norm_restore,
        cap_rel_fro=cap_rel_fro,
    )


def run_curvature_self_test() -> dict[str, Any]:
    """Verify all 6 core Curvature-Weighted DWM mathematical invariants."""
    rng = np.random.default_rng(0)
    d_out, d_in = 64, 128
    w = rng.standard_normal((d_out, d_in)).astype(np.float64)

    # Anisotropic benign Hessian with 8 high-curvature highway eigenvalues.
    v_orth, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    eigs = np.full(d_in, 0.1, dtype=np.float64)
    eigs[:8] = 500.0
    h_aniso = v_orth @ np.diag(eigs) @ v_orth.T

    # Protected basis and safe post-norm direction.
    u_lang = rng.standard_normal(d_out)
    u_lang /= np.linalg.norm(u_lang)
    q_prot = u_lang[:, None]
    d_vec = np.ones(d_out, dtype=np.float64)
    q_raw = safe_dinv_dir(rng.standard_normal(d_out), d_vec, floor_q=0.05, winsor_sigma=5.0)
    q_clean, max_leak = project_orthogonal(q_raw, q_prot)
    q_basis = orth_basis([q_clean], q_prot=q_prot)
    basis_leak = float(np.max(np.abs(q_basis.T @ u_lang)))
    mgs_leak = max(max_leak, basis_leak)

    # 1. Exact alpha=0 bit-identity.
    w_signed = w.copy()
    w_signed[0, 0] = -0.0
    res_zero = curvature_update(w_signed, q_basis, h_aniso, alpha=0.0, rho=10.0)
    alpha0_exact = bool(res_zero.W_new.tobytes() == w_signed.tobytes() and res_zero.rel_fro == 0.0)

    # 2. Isotropic H = I recovers exact Euclidean DWM.
    res_iso = curvature_update(w, q_basis, np.eye(d_in, dtype=np.float64), alpha=2.0, rho=10.0)
    w_euc = w - 2.0 * (q_basis @ (q_basis.T @ w))
    iso_err = float(np.max(np.abs(res_iso.W_new - w_euc)))
    iso_ok = bool(iso_err < 1e-12 and abs(res_iso.benign_energy_ratio - 1.0) < 1e-12)

    # 3. Anisotropic H strictly reduces benign curvature energy while matching signed_ret_q0.
    res_curv = curvature_update(w, q_basis, h_aniso, alpha=2.0, rho=10.0)
    curv_ok = bool(
        res_curv.benign_energy_ratio < 0.25 and abs(res_curv.signed_ret_q0 - (-1.0)) < 1e-10
    )

    # 4. Two-pass MGS orthogonality leak < 1e-13.
    mgs_ok = bool(mgs_leak < 1e-13)

    # 5. Routed diagonal shrinkage stability for low-traffic and zero-token experts.
    h_diag = np.full(d_in, 0.01, dtype=np.float64)
    h_diag[:4] = 400.0
    res_rare = routed_diagonal_curvature_update(
        w, q_basis, h_diag, n_tokens=2, alpha=1.5, rho=1.0, min_tokens=16
    )
    res_full = routed_diagonal_curvature_update(
        w, q_basis, h_diag, n_tokens=64, alpha=1.5, rho=1.0, min_tokens=16
    )
    res_empty = routed_diagonal_curvature_update(
        w, q_basis, h_diag, n_tokens=0, alpha=1.5, rho=1.0, min_tokens=16
    )
    w_euc_15 = w - 1.5 * (q_basis @ (q_basis.T @ w))
    empty_err = float(np.max(np.abs(res_empty.W_new - w_euc_15)))
    routed_ok = bool(
        np.isfinite(res_rare.W_new).all()
        and np.isfinite(res_full.W_new).all()
        and res_rare.rel_fro <= res_full.rel_fro + 1e-12
        and empty_err < 1e-12
    )

    # 6. Tikhonov PD fallback succeeds on slightly indefinite symmetric matrix.
    h_indef = np.eye(16, dtype=np.float64) * 1.0
    h_indef[0, 0] = -0.5  # mean_diag = 14.5/16 = 0.90625; rho=0.3 -> base=0.271875 < 0.5
    chol, lam_used = solve_damped_cholesky(
        h_indef, rho=0.3, fallback_multipliers=(1.0, 2.0, 5.0, 10.0)
    )
    recon_err = float(np.max(np.abs(chol @ chol.T - (h_indef + lam_used * np.eye(16)))))
    fallback_ok = bool(lam_used > 0.5 and recon_err < 1e-12)

    checks = {
        "alpha0_bit_exact": alpha0_exact,
        "isotropic_recovers_euclidean": iso_ok,
        "benign_energy_reduction": curv_ok,
        "mgs_protected_subspace_orthogonality": mgs_ok,
        "routed_diagonal_shrinkage_stability": routed_ok,
        "tikhonov_pd_fallback": fallback_ok,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "telemetry": {
            "isotropic_max_abs_err": iso_err,
            "benign_energy_ratio": round(res_curv.benign_energy_ratio, 6),
            "signed_ret_q0": round(res_curv.signed_ret_q0, 10),
            "mgs_max_leak": mgs_leak,
            "routed_rare_rel_fro": round(res_rare.rel_fro, 6),
            "routed_full_rel_fro": round(res_full.rel_fro, 6),
            "routed_empty_max_abs_err": empty_err,
            "tikhonov_lambda_used": round(lam_used, 6),
            "tikhonov_recon_err": recon_err,
        },
    }
