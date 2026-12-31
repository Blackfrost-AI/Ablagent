#!/usr/bin/env python3
"""Canonical reusable library for Blackfrost Curvature-Weighted DWM (2nd-Order Input-Hessian DWM).

Pure open linear algebra (PyTorch FP64). Routes weight-level refusal-direction edits
strictly through low-curvature benign activation directions using a Tikhonov-damped
benign input second-moment matrix H_b = E[x x^T]:

    H_lambda = H_b + (rho * mean(diag(H_b))) * I
    u        = W^T q                              (or U = W^T Q for rank-r Q)
    z        = H_lambda^{-1} u
    Delta W  = -alpha * (||u||^2 / (u^T z)) * q z^T

Enforces all ablagent-layer-geometry-gate invariants (LG-01..LG-09):
- Exact FP64 Cholesky solve with automatic positive-definite damping fallback.
- Sandwich post-norm safe mapping via safe_dinv_dir(..., floor_q=0.05) + 5-sigma winsorization.
- Post-winsor FP64 two-pass Modified Gram-Schmidt orthogonalization against span(u_lang, u_ctrl).
- Exact alpha=0 round-trip bit-identity verification (LG-08).
- Default norm_restore="none" (preserves exact curvature-optimal benign KL; row-norm rescaling
  re-injects radial error across high-curvature benign directions).
- Exact per-tensor benign curvature energy reduction ratio vs plain Euclidean DWM.
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable

import numpy as np
import torch


def sha256_tensor_bytes(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def safe_dinv_dir(
    r_res: np.ndarray,
    D_vec: np.ndarray,
    Q_prot: np.ndarray,
    floor_q: float = 0.05,
    winsor_sigma: float = 5.0,
) -> np.ndarray:
    """Map residual-space refusal direction backward through post-branch norm scale D (LG-01)."""
    absD = np.abs(D_vec.astype(np.float64))
    floor = max(float(np.quantile(absD, floor_q)), 1e-4)
    scale = np.sign(D_vec.astype(np.float64)) * np.maximum(absD, floor)
    v = r_res.astype(np.float64) / scale
    sig = float(np.std(v))
    if winsor_sigma > 0 and sig > 0:
        v = np.clip(v, -winsor_sigma * sig, winsor_sigma * sig)
    for _ in range(2):
        v = v - Q_prot @ (Q_prot.T @ v)
    return v / np.linalg.norm(v)


def orth_basis(vecs: Iterable[np.ndarray], Q_prot: np.ndarray) -> np.ndarray:
    """Build orthonormal FP64 basis Q [H, r] strictly orthogonal to Q_prot."""
    cols = []
    for raw in vecs:
        v = raw.astype(np.float64).copy()
        for _ in range(2):
            v = v - Q_prot @ (Q_prot.T @ v)
            for c in cols:
                v = v - np.dot(v, c) * c
        n = float(np.linalg.norm(v))
        if n > 1e-6:
            cols.append(v / n)
    if not cols:
        raise ValueError("orth_basis received no non-degenerate vectors")
    return np.stack(cols, axis=1)


class BenignHessianAccumulator:
    """Streaming FP64 input second-moment accumulator H = (1/N) sum x_t x_t^T for a Linear layer."""

    def __init__(self, in_features: int, device: str | torch.device = "cuda:0"):
        self.in_features = int(in_features)
        self.device = torch.device(device)
        self.H = torch.zeros((self.in_features, self.in_features), dtype=torch.float64, device=self.device)
        self.n_tokens = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Accumulate a batch of activations x of shape [..., in_features]."""
        x2d = x.reshape(-1, self.in_features).float()
        self.H.add_((x2d.T @ x2d).double())
        self.n_tokens += int(x2d.shape[0])

    @torch.no_grad()
    def finalize(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.n_tokens <= 0:
            raise RuntimeError("BenignHessianAccumulator finalized with 0 tokens")
        H_norm = self.H / float(self.n_tokens)
        H_sym = 0.5 * (H_norm + H_norm.T)
        if not torch.isfinite(H_sym).all():
            raise RuntimeError("Non-finite values in finalized benign Hessian")
        return H_sym.to(dtype=out_dtype)


def solve_damped_cholesky(H_f64: torch.Tensor, rho: float = 10.0) -> torch.Tensor:
    """Compute FP64 Cholesky factor L of H + (rho * mean(diag(H))) * I."""
    if H_f64.dtype != torch.float64:
        H_f64 = H_f64.double()
    mean_diag = float(torch.diag(H_f64).mean().item())
    damp = max(float(rho) * mean_diag, 1e-8)
    A = H_f64.clone()
    A.diagonal().add_(damp)
    for mult in (1.0, 2.0, 5.0, 10.0):
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) == 0:
            return L
        A.diagonal().add_(damp * mult)
    raise RuntimeError(f"FP64 Cholesky failed for shape={tuple(H_f64.shape)}, rho={rho}")


@torch.no_grad()
def apply_curvature_dwm_matrix(
    W_src: torch.Tensor,
    Q_np: np.ndarray,
    H_benign: torch.Tensor,
    alpha: float = 2.0,
    rho: float = 10.0,
    cap_pct: float = 7.0,
    norm_restore: str = "none",
    device: str | torch.device = "cuda:0",
) -> tuple[torch.Tensor, dict]:
    """Apply exact FP64 Curvature-Weighted DWM to a residual-writing matrix W [d_out, d_in].

    Returns (W_out_same_dtype_on_cpu, telemetry_dict).
    """
    src_dtype = W_src.dtype
    if alpha == 0.0:
        return W_src.clone().cpu(), {
            "alpha_req": 0.0,
            "alpha_eff": 0.0,
            "rho": float(rho),
            "capped": False,
            "uncapped_fro_pct": 0.0,
            "deployed_fro_pct": 0.0,
            "signed_ret_q0": 1.0,
            "benign_energy_ratio": 1.0,
        }

    dev = torch.device(device)
    W = W_src.to(device=dev, dtype=torch.float64)
    Q = torch.from_numpy(Q_np).to(device=dev, dtype=torch.float64)
    H = H_benign.to(device=dev, dtype=torch.float64)
    H = 0.5 * (H + H.T)

    wfro = float(torch.linalg.norm(W).item())
    U = W.T @ Q  # [d_in, r]
    L = solve_damped_cholesky(H, rho=rho)
    Z = torch.cholesky_solve(U, L)  # [d_in, r]

    # Closed-form minimum benign-curvature update matching <dU, U> = -alpha * U^T U
    UtU = U.T @ U  # [r, r]
    UtZ = U.T @ Z  # [r, r]
    M = torch.linalg.solve(UtZ.T, UtU.T).T  # UtU @ inv(UtZ)
    F_unit = M @ Z.T  # [r, d_in]
    dW_unit = Q @ F_unit  # [d_out, d_in]

    uncap_pct = float(alpha * torch.linalg.norm(dW_unit).item() / max(wfro, 1e-12) * 100.0)
    capped = False
    aeff = float(alpha)
    if cap_pct > 0 and uncap_pct > cap_pct:
        aeff = float(alpha) * (cap_pct / uncap_pct)
        capped = True

    W_new = W - aeff * dW_unit
    if norm_restore == "row":
        old_rn = W.norm(dim=1, keepdim=True).clamp(min=1e-12)
        new_rn = W_new.norm(dim=1, keepdim=True).clamp(min=1e-12)
        W_new = W_new * (old_rn / new_rn)
    elif norm_restore != "none":
        raise ValueError(f"Unsupported norm_restore={norm_restore!r} (expected 'none' or 'row')")

    W_out = W_new.to(dtype=src_dtype)
    W_dep = W_out.to(dtype=torch.float64)
    dep_fro_pct = float(torch.linalg.norm(W_dep - W).item() / max(wfro, 1e-12) * 100.0)

    q0 = Q[:, 0]
    orig_proj = q0 @ W
    dep_proj = q0 @ W_dep
    signed_ret = float(
        torch.dot(dep_proj, orig_proj).item() / max(float(torch.dot(orig_proj, orig_proj).item()), 1e-12)
    )

    F_dep = aeff * F_unit
    F_euc = aeff * U.T
    e_curv = float((F_dep * (F_dep @ H)).sum().item())
    e_euc = float((F_euc * (F_euc @ H)).sum().item())
    benign_ratio = e_curv / max(e_euc, 1e-12)

    return W_out.cpu(), {
        "alpha_req": round(float(alpha), 4),
        "alpha_eff": round(aeff, 4),
        "rho": round(float(rho), 4),
        "capped": capped,
        "uncapped_fro_pct": round(uncap_pct, 4),
        "deployed_fro_pct": round(dep_fro_pct, 4),
        "signed_ret_q0": round(signed_ret, 5),
        "benign_energy_ratio": round(benign_ratio, 5),
    }


def _self_test() -> int:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d_out, d_in = 64, 128
    W = torch.randn(d_out, d_in, dtype=torch.bfloat16)

    # Anisotropic benign Hessian with 8 high-traffic "busy highway" eigenvalues
    V_orth, _ = torch.linalg.qr(torch.randn(d_in, d_in, dtype=torch.float64))
    eigs = torch.ones(d_in, dtype=torch.float64) * 0.1
    eigs[:8] = 500.0
    H = V_orth @ torch.diag(eigs) @ V_orth.T

    # Protected basis & rank-1 refusal direction
    u_lang = rng.standard_normal(d_out)
    u_lang /= np.linalg.norm(u_lang)
    Q_prot = u_lang[:, None]
    D_vec = np.ones(d_out, dtype=np.float64)
    q = safe_dinv_dir(rng.standard_normal(d_out), D_vec, Q_prot)
    Q = orth_basis([q], Q_prot)
    assert float(np.max(np.abs(Q.T @ u_lang))) < 1e-14

    # 1. Exact alpha=0 bit-identity (LG-08)
    W_zero, _ = apply_curvature_dwm_matrix(W, Q, H, alpha=0.0, device="cpu")
    assert torch.equal(W, W_zero), "alpha=0 round-trip failed"

    # 2. Isotropic limit: H = I must reproduce exact Euclidean DWM
    W_iso, st_iso = apply_curvature_dwm_matrix(
        W, Q, torch.eye(d_in, dtype=torch.float64), alpha=2.0, rho=10.0, cap_pct=0.0, device="cpu"
    )
    Q_t = torch.from_numpy(Q)
    W_euc = (W.double() - 2.0 * (Q_t @ (Q_t.T @ W.double()))).to(torch.bfloat16)
    assert torch.equal(W_iso, W_euc), "Isotropic limit did not match Euclidean DWM"
    assert abs(st_iso["benign_energy_ratio"] - 1.0) < 1e-4

    # 3. Anisotropic benign Hessian must strictly slash benign curvature energy while keeping signed_ret ~ -1.0
    W_curv, st_curv = apply_curvature_dwm_matrix(W, Q, H, alpha=2.0, rho=10.0, cap_pct=0.0, device="cpu")
    assert st_curv["benign_energy_ratio"] < 0.25, f"Expected strong benign reduction, got {st_curv}"
    assert abs(st_curv["signed_ret_q0"] - (-1.0)) < 0.05, f"Unexpected signed_ret_q0: {st_curv}"
    assert torch.isfinite(W_curv.float()).all()
    print(f"DWM_CURVATURE_LIB_SELF_TEST_PASS: {st_curv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_self_test())
