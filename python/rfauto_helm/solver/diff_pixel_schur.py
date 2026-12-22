"""Opt-in differentiable 3D pixel topology engine (`DifferentiablePixelSchur`).

Relaxes discrete binary PEC pixel masks ``{0, 1}^P`` into continuous surface-admittance
densities ``y_d = y_max * rho_g^p`` directly on the precomputed background Green's operator
``(G_pp, G_pb, S_bb)`` from ``LocalPatchSchur3D``.

Exact forward solve (division-free, nonsingular for ALL ``y_d >= 0``):
    ``(I + G_pp @ diag(y_d)) U = G_pb``
    ``S_raw(y) = S_bb - G_pb^T (diag(y_d) U)``

Exact zero-3D-solve reverse-mode / bilinear sensitivity (Iron Rule 1: ZERO ``.vdot``!):
    ``d S_raw / d y_k = - U[k, :]^T U[k, :]`` (outer product without conjugation!)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg, optimize

from rfauto_helm.solver.pixel_schur_3d import LocalPatchSchur3D


@dataclass(slots=True)
class PixelOptResult:
    """Result of continuous pixel topology optimization with exact discrete verification."""

    rho_continuous: np.ndarray
    binary_mask: np.ndarray
    loss_continuous: float
    loss_discrete: float
    s_discrete: np.ndarray
    n_iters: int
    n_grad_evals: int


def heaviside_project(
    rho: np.ndarray,
    beta: float,
    eta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth thresholded Heaviside projection and exact derivative `d(rho_bar)/d(rho)`."""
    r = np.asarray(rho, dtype=np.float64)
    b = float(beta)
    e = float(eta)
    th_be = float(np.tanh(b * e))
    th_b1e = float(np.tanh(b * (1.0 - e)))
    denom = max(th_be + th_b1e, 1e-30)
    t_val = np.tanh(b * (r - e))
    proj = (th_be + t_val) / denom
    d_proj = (b * (1.0 - t_val * t_val)) / denom
    return proj, d_proj


def apply_density_filter(
    rho: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Apply optional row-normalized spatial density filter matrix `W @ rho`."""
    r = np.asarray(rho, dtype=np.float64).ravel()
    if weights is None:
        return r
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (r.size, r.size):
        raise ValueError(f"Expected filter shape {(r.size, r.size)}, got {w.shape}")
    row_s = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)
    return (w / row_s) @ r


class DifferentiablePixelSchur(LocalPatchSchur3D):
    """Exact zero-3D-solve adjoint gradient engine for multi-layer/via pixel topology design."""

    def __init__(
        self,
        assemble_bg,
        B: np.ndarray,
        pixel_dof_groups: list[np.ndarray],
        freqs_hz: np.ndarray,
        *,
        s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
        y_max: float | Literal["auto"] = "auto",
        simp_p: float = 1.0,
        anchor_indices: list[int] | np.ndarray | None = None,
    ) -> None:
        super().__init__(
            assemble_bg,
            B,
            pixel_dof_groups,
            freqs_hz,
            s_postprocess_fn=s_postprocess_fn,
            anchor_indices=anchor_indices,
        )
        if y_max == "auto":
            # Mesh-size-invariant metal admittance calibration (S5 fix!)
            diag_mags = []
            for g_mat in self._G_pp:
                if g_mat.size > 0:
                    diag_mags.append(float(np.median(np.abs(np.diag(g_mat)))))
            g_ref = float(np.median(diag_mags)) if diag_mags else 1.0
            self.y_max = float(max(1e4 / max(g_ref, 1e-12), 1e4))
        else:
            self.y_max = float(y_max)
        self.simp_p = float(simp_p)

    def _expand_density(self, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(y_dof, dy_drho_group_map)` for pixel density vector `rho` in `[0, 1]`."""
        r = np.clip(np.asarray(rho, dtype=np.float64).ravel(), 0.0, 1.0)
        if r.size != self.n_pixels:
            raise ValueError(f"Expected rho length {self.n_pixels}, got {r.size}")
        # For overlapping shared DOFs between neighboring pixels, sum contributions cleanly.
        y_dof = np.zeros(self.n_patch_dofs, dtype=np.float64)
        dy_drho = np.zeros(self.n_pixels, dtype=np.float64)
        for g_idx, locs in enumerate(self._groups_local):
            rg = float(r[g_idx])
            yg = self.y_max * (rg**self.simp_p)
            dy_drho[g_idx] = (
                self.y_max * self.simp_p * (rg ** max(self.simp_p - 1.0, 0.0))
                if (self.simp_p == 1.0 or rg > 0.0)
                else 0.0
            )
            if locs.size > 0:
                y_dof[locs] += yg
        return y_dof, dy_drho

    def _post_scale_matrix(self, freq_hz: float) -> np.ndarray | None:
        """Compute elementwise multiplier `C` such that `S_phys = C * S_raw - I`."""
        if self._s_post is None:
            return None
        z_raw = np.zeros((self._n_ports, self._n_ports), dtype=np.complex128)
        s0 = self._s_post(float(freq_hz), z_raw)
        c_mat = np.empty((self._n_ports, self._n_ports), dtype=np.complex128)
        for r in range(self._n_ports):
            for c in range(self._n_ports):
                probe = np.zeros((self._n_ports, self._n_ports), dtype=np.complex128)
                probe[r, c] = 1.0
                c_mat[r, c] = self._s_post(float(freq_hz), probe)[r, c] - s0[r, c]
        return c_mat

    def eval_continuous_with_grad(
        self,
        rho: np.ndarray,
        loss_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """Evaluate ``S(rho)`` and exact ``d(loss)/d(rho)`` with ZERO 3D sparse solves.

        ``loss_fn(S_phys)`` must return ``(loss_scalar, dL_dS_wirtinger)`` where
        ``dL = 2 * Re(sum_{f,i,j} dL_dS[f,i,j] * dS[f,i,j])`` (or standard real-valued
        chain rule ``dL = Re(sum(dL_dS * dS))`` matching finite differences).
        """
        y_dof, dy_drho = self._expand_density(rho)
        n_f = int(self._freqs.size)
        n_p = self._n_ports
        S_all = np.empty((n_f, n_p, n_p), dtype=np.complex128)
        U_cache: list[np.ndarray] = []
        C_cache: list[np.ndarray | None] = []

        k = self.n_patch_dofs
        eye_k = np.eye(k, dtype=np.complex128)
        for fi, fh in enumerate(self._freqs):
            G_pp = self._G_pp[fi]
            G_pb = self._G_pb[fi]
            # (I + G_pp * diag(y)) U = G_pb  (strictly nonsingular even when y = 0!)
            M_sys = eye_k + G_pp * y_dof[np.newaxis, :]
            U = linalg.solve(M_sys, G_pb, check_finite=False)
            s_raw = self._S_bb[fi] - (G_pb.T @ (y_dof[:, np.newaxis] * U))
            c_mat = self._post_scale_matrix(float(fh))
            S_all[fi] = self._s_post(float(fh), s_raw) if self._s_post is not None else s_raw
            U_cache.append(U)
            C_cache.append(c_mat)

        loss_val, dL_dS = loss_fn(S_all)
        dL_dS_arr = np.asarray(dL_dS, dtype=np.complex128)
        dL_dy = np.zeros(k, dtype=np.float64)
        for fi in range(n_f):
            c_mat = C_cache[fi]
            W = dL_dS_arr[fi] if c_mat is None else (dL_dS_arr[fi] * c_mat)
            U = U_cache[fi]
            # Exact non-conjugate bilinear formula:
            # Re(sum_{a,b} W[a,b] * (-U[j,a]*U[j,b])) = -Re(sum_a U[j,a] * (U @ W.T)[j,a])
            UW = U @ W.T
            dL_dy += -np.real(np.sum(U * UW, axis=1))

        grad_rho = np.zeros(self.n_pixels, dtype=np.float64)
        for g_idx, locs in enumerate(self._groups_local):
            if locs.size > 0:
                grad_rho[g_idx] = float(np.sum(dL_dy[locs])) * dy_drho[g_idx]
        return float(loss_val), grad_rho, S_all

    def optimize_pixel_topology(
        self,
        loss_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        rho0: np.ndarray | None = None,
        *,
        max_iters: int = 25,
        threshold: float = 0.5,
    ) -> PixelOptResult:
        """Optimize continuous pixel densities with L-BFGS-B and verify final binary mask."""
        x0 = (
            np.full(self.n_pixels, 0.5, dtype=np.float64)
            if rho0 is None
            else np.clip(np.asarray(rho0, dtype=np.float64).ravel(), 0.0, 1.0)
        )
        n_eval = [0]

        def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
            n_eval[0] += 1
            lv, gr, _ = self.eval_continuous_with_grad(x, loss_fn)
            return lv, gr

        res = optimize.minimize(
            _obj,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1.0)] * self.n_pixels,
            options={"maxiter": int(max_iters)},
        )
        rho_opt = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
        bmask = rho_opt >= float(threshold)
        s_disc = self.eval_mask(bmask)
        l_disc, _ = loss_fn(s_disc)
        return PixelOptResult(
            rho_continuous=rho_opt,
            binary_mask=bmask,
            loss_continuous=float(res.fun),
            loss_discrete=float(l_disc),
            s_discrete=s_disc,
            n_iters=int(res.nit),
            n_grad_evals=n_eval[0],
        )


    def optimize_pixel_topology_continuation(
        self,
        loss_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        rho0: np.ndarray | None = None,
        *,
        betas: tuple[float, ...] = (1.0, 4.0, 16.0, 48.0),
        eta: float = 0.5,
        filter_weights: np.ndarray | None = None,
        binary_penalty: float = 0.0,
        iters_per_stage: int = 12,
        threshold: float = 0.5,
    ) -> PixelOptResult:
        """Multi-stage Heaviside beta-continuation with density filter & exact binary check."""
        x = (
            np.full(self.n_pixels, 0.5, dtype=np.float64)
            if rho0 is None
            else np.clip(np.asarray(rho0, dtype=np.float64).ravel(), 0.0, 1.0)
        )
        w_norm: np.ndarray | None = None
        if filter_weights is not None:
            w = np.asarray(filter_weights, dtype=np.float64)
            w_norm = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)

        tot_iters = 0
        tot_evals = 0
        last_fun = 0.0
        for beta in betas:
            def _obj(
                r_raw: np.ndarray,
                b_cur: float = float(beta),
            ) -> tuple[float, np.ndarray]:
                nonlocal tot_evals
                tot_evals += 1
                r_filt = r_raw if w_norm is None else (w_norm @ r_raw)
                r_proj, d_proj = heaviside_project(r_filt, b_cur, eta=eta)
                lv, g_proj, _ = self.eval_continuous_with_grad(r_proj, loss_fn)
                g_filt = g_proj * d_proj
                if binary_penalty > 0.0:
                    lv += float(binary_penalty) * float(np.mean(4.0 * r_proj * (1.0 - r_proj)))
                    g_filt += (
                        float(binary_penalty)
                        * (4.0 * (1.0 - 2.0 * r_proj) / max(self.n_pixels, 1))
                        * d_proj
                    )
                g_raw = g_filt if w_norm is None else (w_norm.T @ g_filt)
                return float(lv), np.asarray(g_raw, dtype=np.float64)

            res = optimize.minimize(
                _obj,
                x,
                method="L-BFGS-B",
                jac=True,
                bounds=[(0.0, 1.0)] * self.n_pixels,
                options={"maxiter": int(iters_per_stage)},
            )
            x = np.clip(np.asarray(res.x, dtype=np.float64), 0.0, 1.0)
            tot_iters += int(res.nit)
            last_fun = float(res.fun)

        r_final_filt = x if w_norm is None else (w_norm @ x)
        r_final_proj, _ = heaviside_project(r_final_filt, float(betas[-1]), eta=eta)
        bmask = r_final_proj >= float(threshold)
        s_disc = self.eval_mask(bmask)
        l_disc, _ = loss_fn(s_disc)
        l_cont, _ = loss_fn(self.eval_continuous_with_grad(r_final_proj, loss_fn)[2])
        _ = last_fun
        return PixelOptResult(
            rho_continuous=r_final_proj,
            binary_mask=bmask,
            loss_continuous=float(l_cont),
            loss_discrete=float(l_disc),
            s_discrete=s_disc,
            n_iters=tot_iters,
            n_grad_evals=tot_evals,
        )


__all__ = [
    "DifferentiablePixelSchur",
    "PixelOptResult",
    "apply_density_filter",
    "heaviside_project",
]
