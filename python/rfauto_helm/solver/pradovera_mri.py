"""Real-axis Pradovera Minimal Rational Interpolation (MRI) & pole extraction.

Strictly operates on the real frequency axis (Complex-Detour is permanently banned).
Uses a shared barycentric denominator across all compressed snapshot modes (Block-AAA /
Loewner SVD) so resonant poles and deep transmission zeros are captured simultaneously
without dividing by zero or tracking nonlinear eigenvalue homotopies.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg

from rfauto_helm.solver.ortho import adaptive_cholesky_qr


class PradoveraMRI:
    """Real-axis barycentric rational interpolator over multi-port field snapshots."""

    def __init__(self, *, max_support_m: int = 24, svd_tol: float = 1e-13) -> None:
        self._max_support_m = max(3, int(max_support_m))
        self._svd_tol = float(svd_tol)
        self._f_min: float = 0.0
        self._f_max: float = 1.0
        self._u_nodes: np.ndarray = np.empty(0, dtype=np.float64)
        self._f_nodes: np.ndarray = np.empty(0, dtype=np.float64)
        self._weights: np.ndarray = np.empty(0, dtype=np.complex128)
        self._Q: np.ndarray = np.empty((0, 0), dtype=np.complex128)
        self._coeffs: np.ndarray = np.empty((0, 0, 0), dtype=np.complex128)
        self._n_dof: int = 0
        self._n_rhs: int = 0

    @property
    def is_fitted(self) -> bool:
        return self._u_nodes.size > 0

    def _norm_f(self, freq_hz: float | np.ndarray) -> np.ndarray:
        span = max(self._f_max - self._f_min, 1e-30)
        return (2.0 * (np.asarray(freq_hz, dtype=np.float64) - self._f_min) / span) - 1.0

    def _denorm_u(self, u: np.ndarray) -> np.ndarray:
        span = max(self._f_max - self._f_min, 1e-30)
        return self._f_min + 0.5 * (u + 1.0) * span

    def fit(self, freqs_hz: np.ndarray, snapshots: list[np.ndarray]) -> None:
        """Fit shared barycentric rational interpolant to anchor snapshots.

        Parameters
        ----------
        freqs_hz : (K,) real frequencies in Hz (must be unique).
        snapshots : list of K arrays each of shape `(N,)` or `(N, P)`.
        """
        f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
        k_pts = int(f_arr.size)
        if k_pts == 0 or len(snapshots) != k_pts:
            raise ValueError("freqs_hz and snapshots must be non-empty with equal length")

        # Sort anchors by ascending frequency for deterministic behavior
        order = np.argsort(f_arr)
        f_sorted = f_arr[order]
        snaps_2d: list[np.ndarray] = []
        for idx in order:
            s = np.asarray(snapshots[int(idx)], dtype=np.complex128)
            if s.ndim == 1:
                s = s[:, np.newaxis]
            snaps_2d.append(s)

        self._n_dof, self._n_rhs = snaps_2d[0].shape
        self._f_min = float(f_sorted[0])
        self._f_max = float(f_sorted[-1]) if k_pts > 1 else float(f_sorted[0] + 1.0)
        u_all = self._norm_f(f_sorted)

        # Compress all snapshots into a single thin orthonormal basis Q (low-cost barycentric ops)
        big = np.hstack(snaps_2d)  # (N, K * P)
        # Drop near-zero norm columns before CholeskyQR
        cn = np.linalg.norm(big, axis=0)
        max_cn = max(float(np.max(cn)), 1e-30)
        nz = cn > 1e-14 * max_cn
        if not np.any(nz):
            self._Q = np.zeros((self._n_dof, 1), dtype=np.complex128)
            self._coeffs = np.zeros((k_pts, 1, self._n_rhs), dtype=np.complex128)
            self._u_nodes = u_all
            self._f_nodes = f_sorted
            self._weights = np.ones(k_pts, dtype=np.complex128)
            return

        big_nz = big[:, nz]
        if big_nz.shape[0] < big_nz.shape[1]:
            Q, _ = np.linalg.qr(big_nz, mode="reduced")
        else:
            Q, _, _ = adaptive_cholesky_qr(big_nz)
        r = int(Q.shape[1])
        # Project each anchor snapshot to (r, P)
        proj = np.empty((k_pts, r, self._n_rhs), dtype=np.complex128)
        for m, s in enumerate(snaps_2d):
            proj[m] = Q.conj().T @ s

        self._Q = Q
        self._f_nodes = f_sorted
        self._u_nodes = u_all
        self._coeffs = proj

        if k_pts <= 2:
            self._weights = np.ones(k_pts, dtype=np.complex128)
            return

        # Real-axis AAA / MRI: use all points if small, else greedily select support subset.
        if k_pts <= 4:
            # Pure polynomial/linear barycentric weights (Chebyshev/Lagrange exactness on few pts)
            w = np.ones(k_pts, dtype=np.complex128)
            for j in range(k_pts):
                diffs = u_all[j] - np.delete(u_all, j)
                w[j] = 1.0 / np.prod(diffs)
            w = w / max(float(np.linalg.norm(w)), 1e-30)
            self._weights = w
            return

        # Build Loewner matrix using split support (even indices) vs test (odd indices)
        supp_idx = list(range(0, k_pts, 2))
        test_idx = [i for i in range(k_pts) if i not in supp_idx]
        if len(supp_idx) > self._max_support_m:
            pick = np.linspace(0, k_pts - 1, self._max_support_m, dtype=int)
            supp_idx = sorted({int(x) for x in pick})
            test_idx = [i for i in range(k_pts) if i not in supp_idx]

        # Ensure enough test points; if too few, use leave-one-out minimal rational weights.
        if len(test_idx) < 2:
            w = np.ones(k_pts, dtype=np.complex128)
            for j in range(k_pts):
                diffs = u_all[j] - np.delete(u_all, j)
                w[j] = 1.0 / np.prod(diffs)
            self._weights = w / max(float(np.linalg.norm(w)), 1e-30)
            return

        # Construct block Loewner matrix L_{(t,mode), s} = (f_t - f_s) / (u_t - u_s)
        m_s = len(supp_idx)
        m_t = len(test_idx)
        u_s = u_all[supp_idx]
        u_t = u_all[test_idx]
        c_s = proj[supp_idx].reshape(m_s, -1)  # (m_s, r*P)
        c_t = proj[test_idx].reshape(m_t, -1)  # (m_t, r*P)
        n_modes = c_s.shape[1]

        # Keep top energy modes (up to 16) to keep SVD compact and well-scaled
        if n_modes > 16:
            energy = np.sum(np.abs(c_s) ** 2, axis=0) + np.sum(np.abs(c_t) ** 2, axis=0)
            top_cols = np.argsort(energy)[-16:]
            c_s_use = c_s[:, top_cols]
            c_t_use = c_t[:, top_cols]
        else:
            c_s_use = c_s
            c_t_use = c_t

        denom = u_t[:, np.newaxis] - u_s[np.newaxis, :]  # (m_t, m_s)
        loew_blocks: list[np.ndarray] = []
        for col in range(c_s_use.shape[1]):
            loew_blocks.append((c_t_use[:, col : col + 1] - c_s_use[np.newaxis, :, col]) / denom)
        L = np.vstack(loew_blocks)  # (m_t * n_modes, m_s)

        _, _, vh = linalg.svd(L, full_matrices=False, check_finite=False)
        w_s = vh[-1, :].conj()
        if float(np.linalg.norm(w_s)) <= self._svd_tol or not np.all(np.isfinite(w_s)):
            w_s = np.ones(m_s, dtype=np.complex128) / np.sqrt(m_s)

        self._u_nodes = u_s
        self._f_nodes = f_sorted[supp_idx]
        self._coeffs = proj[supp_idx]
        self._weights = w_s

    def predict(self, freq_hz: float) -> np.ndarray:
        """Evaluate the barycentric rational draft at a real frequency in Hz."""
        if not self.is_fitted:
            raise RuntimeError("PradoveraMRI.fit() must be called before predict().")

        u = float(self._norm_f(freq_hz))
        diffs = u - self._u_nodes
        exact_idx = np.nonzero(np.abs(diffs) <= 1e-14)[0]
        if exact_idx.size > 0:
            c_hat = self._coeffs[int(exact_idx[0])]
            return self._Q @ c_hat

        kern = self._weights / diffs  # (m,)
        den = complex(np.sum(kern))
        if abs(den) <= 1e-30 or not np.isfinite(den):
            nearest = int(np.argmin(np.abs(diffs)))
            return self._Q @ self._coeffs[nearest]
        num = np.tensordot(kern, self._coeffs, axes=([0], [0]))  # (r, P)
        return self._Q @ (num / den)

    def extract_poles(self) -> np.ndarray:
        """Extract finite rational denominator poles in Hz via Arrowhead generalized eigenproblem.

        Used ONLY as a hint for pole-aware greedy anchor scheduling on the real frequency axis
        (never for nonlinear homotopy pole-tracking).
        """
        m = int(self._u_nodes.size)
        if m < 2:
            return np.empty(0, dtype=np.float64)

        E = np.eye(m + 1, dtype=np.complex128)
        E[0, 0] = 0.0
        B = np.zeros((m + 1, m + 1), dtype=np.complex128)
        B[0, 1:] = self._weights
        B[1:, 0] = 1.0
        np.fill_diagonal(B[1:, 1:], self._u_nodes)

        try:
            evals = linalg.eigvals(B, E, check_finite=False)
        except linalg.LinAlgError:
            return np.empty(0, dtype=np.float64)
        finite = evals[np.isfinite(evals) & (np.abs(evals) < 1e6)]
        return self._denorm_u(finite)
