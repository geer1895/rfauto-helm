"""Non-conjugate bilinear additive Roussopoulos functional & Dual-Absolute Gate (Iron Rules 1 & 2).

Permanently replaces fractional Schwinger functional (which divides by zero at high-Q
transmission zeros). Requires BOTH small variational correction AND bounded global
field residual to close the orthogonal-cancellation blind spot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.config import GateConfig
from rfauto_helm.solver.bilin import bilin_dot


@dataclass(slots=True)
class RoussopoulosGateResult:
    """Evaluation result for a single (j, i) port entry or worst-case multi-port block."""

    accepted: bool
    s_direct: complex
    s_roussopoulos: complex
    variational_correction_abs: float
    rel_field_residual: float
    rejection_reason: str | None = None


def evaluate_roussopoulos_from_residual(
    b_i: np.ndarray,
    b_j: np.ndarray,
    x_tilde_i: np.ndarray,
    y_tilde_j: np.ndarray,
    r_i: np.ndarray,
    config: GateConfig | None = None,
) -> RoussopoulosGateResult:
    """Evaluate additive Roussopoulos functional & Dual-Absolute Gate from precomputed residual.

    Used by zero-SpMV semi-affine reduced-basis verification (`r_i = b_i - sum_q theta_q U_q y`).
    Strictly uses non-conjugate `bilin_dot`.
    """
    cfg = config or GateConfig()
    b_i_vec = np.asarray(b_i, dtype=np.complex128)
    b_j_vec = np.asarray(b_j, dtype=np.complex128)
    x_vec = np.asarray(x_tilde_i, dtype=np.complex128)
    y_vec = np.asarray(y_tilde_j, dtype=np.complex128)
    r_vec = np.asarray(r_i, dtype=np.complex128)

    b_norm = float(np.linalg.norm(b_i_vec))
    r_norm = float(np.linalg.norm(r_vec))
    rel_res = r_norm / b_norm if b_norm > 0.0 else r_norm

    s_direct = bilin_dot(b_j_vec, x_vec)
    var_corr = bilin_dot(y_vec, r_vec)
    s_rouss = s_direct + var_corr
    var_corr_abs = abs(var_corr)

    pass_var = var_corr_abs <= cfg.tau_abs
    pass_res = rel_res <= cfg.tau_res

    if pass_var and pass_res:
        return RoussopoulosGateResult(
            accepted=True,
            s_direct=s_direct,
            s_roussopoulos=s_rouss,
            variational_correction_abs=var_corr_abs,
            rel_field_residual=rel_res,
            rejection_reason=None,
        )

    reasons: list[str] = []
    if not pass_var:
        reasons.append(f"variational_abs={var_corr_abs:.3e} > tau_abs={cfg.tau_abs:.3e}")
    if not pass_res:
        reasons.append(f"rel_residual={rel_res:.3e} > tau_res={cfg.tau_res:.3e}")

    return RoussopoulosGateResult(
        accepted=False,
        s_direct=s_direct,
        s_roussopoulos=s_rouss,
        variational_correction_abs=var_corr_abs,
        rel_field_residual=rel_res,
        rejection_reason="; ".join(reasons),
    )


def evaluate_roussopoulos_gate(
    A: sparse.spmatrix | np.ndarray,
    b_i: np.ndarray,
    b_j: np.ndarray,
    x_tilde_i: np.ndarray,
    y_tilde_j: np.ndarray,
    config: GateConfig | None = None,
) -> RoussopoulosGateResult:
    """Evaluate additive Roussopoulos functional and Dual-Absolute Gate.

    J_R(x_tilde_i, y_tilde_j) = b_j^T x_tilde_i + y_tilde_j^T (b_i - A x_tilde_i)

    For reciprocal systems (A^T = A), caller may pass y_tilde_j = x_tilde_j (zero extra solve).
    For non-reciprocal systems (A^T != A), y_tilde_j MUST approximate the transposed adjoint
    solution A^T y_j = b_j.
    """
    b_i_vec = np.asarray(b_i, dtype=np.complex128)
    x_vec = np.asarray(x_tilde_i, dtype=np.complex128)
    r_i = b_i_vec - (A @ x_vec)
    return evaluate_roussopoulos_from_residual(b_i_vec, b_j, x_vec, y_tilde_j, r_i, config=config)
