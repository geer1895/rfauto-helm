"""Opt-in adjoint-driven Monte Carlo manufacturing tolerance & yield engine.

Evaluates 1,000+ parameter perturbations in milliseconds using exact first-order adjoint
sensitivities `dS/dtheta`, computes `p5/p50/p95` response quantiles and pass-rate yield,
and optionally verifies worst-case corners with exact full solves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class YieldReport:
    """Manufacturing tolerance Monte Carlo summary with optional verified worst-case corners."""

    n_samples: int
    yield_rate: float
    p5_metric: np.ndarray
    p50_metric: np.ndarray
    p95_metric: np.ndarray
    worst_corner_params: np.ndarray
    worst_corner_pred: np.ndarray
    worst_corner_exact: np.ndarray | None
    max_corner_error: float | None


class ToleranceYieldEngine:
    """Fast linearized adjoint MC yield predictor with exact corner verification."""

    def __init__(
        self,
        s_nominal: np.ndarray,
        ds_dtheta: np.ndarray,
        theta_nominal: np.ndarray,
        theta_sigma: np.ndarray,
    ) -> None:
        """Initialize with nominal S `(n_f, n_p, n_p)` and Jacobian `(n_param, n_f, n_p, n_p)`."""
        self.s_nom = np.asarray(s_nominal, dtype=np.complex128)
        self.jac = np.asarray(ds_dtheta, dtype=np.complex128)
        self.theta0 = np.asarray(theta_nominal, dtype=np.float64).ravel()
        self.sigma = np.asarray(theta_sigma, dtype=np.float64).ravel()
        if self.jac.shape != (self.theta0.size, *self.s_nom.shape):
            raise ValueError(
                f"Expected ds_dtheta shape {(self.theta0.size, *self.s_nom.shape)}, "
                f"got {self.jac.shape}"
            )

    def run_monte_carlo(
        self,
        *,
        n_samples: int = 1000,
        seed: int = 0,
        spec_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        metric_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        exact_eval_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> YieldReport:
        """Draw Gaussian parameter perturbations and compute vectorized yield & percentiles.

        - `metric_fn(S_batch)` maps `(n_s, n_f, n_p, n_p)` -> `(n_s, n_f)` real metric
          (defaults to `20*log10(|S_21|)` when `n_p >= 2`, else `20*log10(|S_11|)`).
        - `spec_fn(metric_batch)` maps `(n_s, n_f)` -> `(n_s,)` bool pass/fail mask
          (defaults to always True).
        - If `exact_eval_fn(theta)` is supplied, re-evaluates the worst predicted corner exactly.
        """
        rng = np.random.default_rng(int(seed))
        dtheta = rng.normal(0.0, 1.0, size=(int(n_samples), self.theta0.size)) * self.sigma
        # Vectorized tensor contraction: (n_s, P) x (P, F*M*N) -> (n_s, F, M, N)
        f_dim, p_dim, q_dim = self.s_nom.shape
        jac_flat = self.jac.reshape(self.theta0.size, -1)
        s_batch = self.s_nom.reshape(1, -1) + dtheta @ jac_flat
        s_batch = s_batch.reshape(int(n_samples), f_dim, p_dim, q_dim)

        if metric_fn is None:
            r_idx, c_idx = (1, 0) if p_dim >= 2 and q_dim >= 1 else (0, 0)
            metrics = 20.0 * np.log10(np.maximum(np.abs(s_batch[:, :, r_idx, c_idx]), 1e-15))
        else:
            metrics = np.asarray(metric_fn(s_batch), dtype=np.float64)

        if spec_fn is None:
            passed = np.ones(int(n_samples), dtype=bool)
        else:
            passed = np.asarray(spec_fn(metrics), dtype=bool).ravel()

        p5 = np.percentile(metrics, 5.0, axis=0)
        p50 = np.percentile(metrics, 50.0, axis=0)
        p95 = np.percentile(metrics, 95.0, axis=0)

        # Pick worst-case corner maximizing deviation from nominal metric
        nom_m = (
            20.0 * np.log10(np.maximum(np.abs(self.s_nom[:, 1, 0]), 1e-15))
            if (metric_fn is None and p_dim >= 2)
            else p50
        )
        dev = np.max(np.abs(metrics - nom_m[np.newaxis, :]), axis=1)
        worst_idx = int(np.argmax(dev))
        worst_theta = self.theta0 + dtheta[worst_idx]
        worst_pred = s_batch[worst_idx]

        worst_exact: np.ndarray | None = None
        max_err: float | None = None
        if exact_eval_fn is not None:
            worst_exact = np.asarray(exact_eval_fn(worst_theta), dtype=np.complex128)
            max_err = float(np.max(np.abs(worst_exact - worst_pred)))

        return YieldReport(
            n_samples=int(n_samples),
            yield_rate=float(np.mean(passed)),
            p5_metric=p5,
            p50_metric=p50,
            p95_metric=p95,
            worst_corner_params=worst_theta,
            worst_corner_pred=worst_pred,
            worst_corner_exact=worst_exact,
            max_corner_error=max_err,
        )


__all__ = ["ToleranceYieldEngine", "YieldReport"]
