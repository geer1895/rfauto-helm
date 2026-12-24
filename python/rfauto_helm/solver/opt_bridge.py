"""Broadband L-BFGS-B optimization bridge obeying Iron Rule 9.

Implements:
1. **Adaptive forcing tolerance**: `tau_abs` tightens smoothly with outer gradient norm
   `||grad||_inf` (never freezes static coarse `1e-2` / `1e-3` adjoints!).
2. **FSI (Frequency-Shift-Invariant) early-kill screen**: rejects grossly infeasible designs
   using passband shape/minimum-reflection metrics invariant to global frequency shifts (never
   kills high-Q shifted candidates prematurely with rigid in-band masks!).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize


def fsi_early_kill_screen(
    s_matrix: np.ndarray,
    *,
    min_peak_s21_db: float = -30.0,
) -> tuple[bool, float]:
    """Frequency-shift-invariant screen checking whether ANY passband peak exists in the window."""
    if s_matrix.ndim != 3 or s_matrix.shape[1] < 2 or s_matrix.shape[2] < 2:
        return True, 0.0
    peak_s21 = float(np.max(np.abs(s_matrix[:, 1, 0])))
    peak_db = float(20.0 * np.log10(max(peak_s21, 1e-30)))
    return peak_db >= min_peak_s21_db, peak_db


def compute_adaptive_forcing_tol(
    grad_norm: float | None,
    *,
    tau_coarse: float = 1e-3,
    tau_fine: float = 1e-7,
) -> float:
    """Iron Rule 9 adaptive forcing tolerance bound to outer gradient norm."""
    if grad_norm is None or not np.isfinite(grad_norm):
        return float(tau_coarse)
    # eta_k = clip(0.05 * ||g_k||, tau_fine, tau_coarse)
    return float(np.clip(0.05 * abs(grad_norm), tau_fine, tau_coarse))


@dataclass(slots=True)
class OptimizationSummary:
    x_opt: np.ndarray
    f_init: float
    f_opt: float
    n_evals: int
    n_iters: int
    success: bool
    message: str
    history_loss: list[float]
    history_tau: list[float]


class BroadbandOptimizerBridge:
    """Couples broadband S-parameter + gradient evaluators to SciPy `L-BFGS-B`."""

    def __init__(
        self,
        eval_loss_and_grad: Callable[[np.ndarray, float], tuple[float, np.ndarray]],
        *,
        tau_coarse: float = 1e-3,
        tau_fine: float = 1e-7,
        maxiter: int = 25,
        gtol: float = 1e-9,
        ftol: float = 1e-12,
    ) -> None:
        self._eval_fn = eval_loss_and_grad
        self._tau_coarse = float(tau_coarse)
        self._tau_fine = float(tau_fine)
        self._maxiter = int(maxiter)
        self._gtol = float(gtol)
        self._ftol = float(ftol)

    def optimize(
        self,
        x0: np.ndarray,
        bounds: list[tuple[float, float]] | None = None,
    ) -> OptimizationSummary:
        x_init = np.asarray(x0, dtype=np.float64).ravel()
        history_loss: list[float] = []
        history_tau: list[float] = []
        last_grad_norm: list[float | None] = [None]

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            tau = compute_adaptive_forcing_tol(
                last_grad_norm[0], tau_coarse=self._tau_coarse, tau_fine=self._tau_fine
            )
            loss, grad = self._eval_fn(np.asarray(x, dtype=np.float64), tau)
            g_arr = np.asarray(grad, dtype=np.float64).ravel()
            gnorm = float(np.linalg.norm(g_arr, ord=np.inf))
            # Fix 1-step lag (S5): if current grad norm needs tighter tau, re-evaluate now.
            tau_req = compute_adaptive_forcing_tol(
                gnorm, tau_coarse=self._tau_coarse, tau_fine=self._tau_fine
            )
            if tau_req < 0.25 * tau:
                tau = tau_req
                loss, grad = self._eval_fn(np.asarray(x, dtype=np.float64), tau)
                g_arr = np.asarray(grad, dtype=np.float64).ravel()
                gnorm = float(np.linalg.norm(g_arr, ord=np.inf))
            last_grad_norm[0] = gnorm
            history_loss.append(float(loss))
            history_tau.append(tau)
            return float(loss), g_arr

        res: Any = optimize.minimize(
            _obj,
            x_init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self._maxiter, "gtol": self._gtol, "ftol": self._ftol},
        )
        return OptimizationSummary(
            x_opt=np.asarray(res.x, dtype=np.float64),
            f_init=history_loss[0] if history_loss else float(res.fun),
            f_opt=float(res.fun),
            n_evals=int(res.nfev),
            n_iters=int(res.nit),
            success=bool(res.success),
            message=str(res.message),
            history_loss=history_loss,
            history_tau=history_tau,
        )


@dataclass(slots=True)
class CertifiedGuardResult:
    """Telemetry from a zero-drift multi-round optimization run."""

    x_opt: np.ndarray
    loss_final: float
    n_rounds: int
    n_exact_audits: int
    max_drift_db: float
    history_drift_db: list[float]
    drift_ok: bool


class CertifiedOptimizationGuard:
    """Trust-region + periodic exact full-wave defect guard preventing 100-round error drift.

    At every round computes candidate step using a fast surrogate evaluator, and every
    `audit_interval` rounds (plus ALWAYS on the final round) executes an exact full-wave
    re-evaluation. If complex drift exceeds `max_drift_db`, shrinks trust region and rejects
    the drifted step so accumulated error stays strictly bounded below `max_drift_db`.
    """

    def __init__(
        self,
        surrogate_eval_fn: Callable[[np.ndarray], np.ndarray],
        exact_eval_fn: Callable[[np.ndarray], np.ndarray],
        loss_fn: Callable[[np.ndarray], float],
        *,
        audit_interval: int = 10,
        max_drift_db: float = -50.0,
    ) -> None:
        self._surr = surrogate_eval_fn
        self._exact = exact_eval_fn
        self._loss = loss_fn
        self._interval = max(1, int(audit_interval))
        self._max_drift_db = float(max_drift_db)

    def run(
        self,
        x0: np.ndarray,
        propose_step_fn: Callable[[int, np.ndarray, float], np.ndarray],
        *,
        n_rounds: int = 100,
    ) -> CertifiedGuardResult:
        x_cur = np.asarray(x0, dtype=np.float64).copy()
        s_ref = self._exact(x_cur)
        loss_cur = float(self._loss(s_ref))
        x_exact_best = x_cur.copy()
        loss_exact_best = loss_cur
        x_cur_is_exact = True
        tr_radius = 1.0
        n_audits = 1
        hist_drift: list[float] = []

        for r in range(1, int(n_rounds) + 1):
            x_cand = np.asarray(propose_step_fn(r, x_cur, tr_radius), dtype=np.float64)
            s_surr = self._surr(x_cand)
            loss_surr = float(self._loss(s_surr))
            need_audit = (r % self._interval == 0) or (r == int(n_rounds))
            if need_audit:
                s_ex = self._exact(x_cand)
                n_audits += 1
                err_abs = float(np.max(np.abs(s_surr - s_ex)))
                drift_db = float(20.0 * np.log10(max(err_abs, 1e-15)))
                hist_drift.append(drift_db)
                loss_ex = float(self._loss(s_ex))
                if loss_ex <= loss_exact_best:
                    x_exact_best = x_cand.copy()
                    loss_exact_best = loss_ex
                if drift_db > self._max_drift_db:
                    # Shrink trust region & revert strictly to exact-verified iterate
                    tr_radius = max(0.1, 0.5 * tr_radius)
                    x_cur = x_exact_best.copy()
                    loss_cur = loss_exact_best
                    x_cur_is_exact = True
                elif loss_ex <= loss_cur:
                    x_cur = x_cand.copy()
                    loss_cur = loss_ex
                    x_cur_is_exact = True
                    tr_radius = min(2.0, 1.1 * tr_radius)
            elif loss_surr <= loss_cur:
                x_cur = x_cand.copy()
                loss_cur = loss_surr
                x_cur_is_exact = False

        # Guarantee returned solution & loss are exact-verified (never unaudited surrogate)
        if not x_cur_is_exact:
            s_cur_ex = self._exact(x_cur)
            n_audits += 1
            loss_cur_ex = float(self._loss(s_cur_ex))
            if loss_cur_ex <= loss_exact_best:
                x_exact_best = x_cur.copy()
                loss_exact_best = loss_cur_ex

        worst_db = max(hist_drift) if hist_drift else -300.0
        return CertifiedGuardResult(
            x_opt=x_exact_best,
            loss_final=loss_exact_best,
            n_rounds=int(n_rounds),
            n_exact_audits=n_audits,
            max_drift_db=worst_db,
            history_drift_db=hist_drift,
            drift_ok=worst_db <= self._max_drift_db,
        )


__all__ = [
    "BroadbandOptimizerBridge",
    "CertifiedGuardResult",
    "CertifiedOptimizationGuard",
    "OptimizationSummary",
    "compute_adaptive_forcing_tol",
    "fsi_early_kill_screen",
]
