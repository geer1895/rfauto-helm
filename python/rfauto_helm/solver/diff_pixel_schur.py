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
from dataclasses import dataclass, field
from typing import Any, Literal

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


@dataclass(slots=True)
class EtchRobustOptResult:
    """Result of photonics erosion-dilation (±etch_bias_um) robust topology + CBF DRC."""

    rho_raw: np.ndarray
    rho_filtered: np.ndarray
    rho_eroded: np.ndarray
    rho_nominal: np.ndarray
    rho_dilated: np.ndarray
    binary_eroded: np.ndarray
    binary_nominal: np.ndarray
    binary_dilated: np.ndarray
    s_eroded: np.ndarray
    s_nominal: np.ndarray
    s_dilated: np.ndarray
    corner_losses: dict[str, float]
    worst_corner_loss: float
    eta_dilated: float
    eta_nominal: float
    eta_eroded: float
    etch_bias_um: float
    filter_radius_um: float
    min_feature_um: float
    drc_reports: dict[str, dict[str, Any]] = field(default_factory=dict)
    drc_passed_all: bool = True
    n_iters: int = 0
    n_grad_evals: int = 0


def build_cone_filter_weights(
    centers_xy_m: np.ndarray,
    filter_radius_m: float,
) -> np.ndarray:
    """Build row-normalized conic spatial density filter matrix `W` with radius `R_filt`."""
    pts = np.asarray(centers_xy_m, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[:, np.newaxis]
    r_filt = float(filter_radius_m)
    if r_filt <= 0.0:
        raise ValueError(f"filter_radius_m must be > 0, got {filter_radius_m}")
    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    dist = np.linalg.norm(diff, axis=2)
    w = np.maximum(0.0, 1.0 - dist / r_filt)
    # Guarantee positive self-weight even for degenerate radius
    np.fill_diagonal(w, np.maximum(np.diag(w), 1.0))
    row_s = np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)
    return np.ascontiguousarray(w / row_s, dtype=np.float64)


def calibrate_etch_thresholds(
    etch_bias_um: float = 15.0,
    filter_radius_um: float = 60.0,
    *,
    mode: Literal["cone_exact", "linear"] = "cone_exact",
) -> tuple[float, float, float]:
    """Calibrate three-field projection thresholds `(eta_dilated, eta_nominal, eta_eroded)`
    for manufacturing etch bias `+/- etch_bias_um` under cone radius `filter_radius_um`.

    Requires `filter_radius_um > 2 * abs(etch_bias_um)` so eroded (`eta_e > 0.5`, over-etched
    `-etch_bias_um`) and dilated (`eta_d < 0.5`, under-etched `+etch_bias_um`) thresholds stay
    strictly inside `(0, 1)`.
    """
    bias = abs(float(etch_bias_um))
    rad = float(filter_radius_um)
    if rad <= 2.0 * bias:
        raise ValueError(
            f"filter_radius_um ({rad}) must exceed 2 * etch_bias_um ({2.0 * bias}) "
            "for physically valid erosion-dilation calibration."
        )
    s = bias / rad  # strictly in [0, 0.5)
    # Exact 1D conic kernel cumulative edge shift: 0.5 +/- (s - 0.5 * s^2)
    d_eta = 0.5 * s if mode == "linear" else (s - 0.5 * s * s)
    eta_dil = float(np.clip(0.5 - d_eta, 0.05, 0.499))
    eta_nom = 0.5
    eta_ero = float(np.clip(0.5 + d_eta, 0.501, 0.95))
    return eta_dil, eta_nom, eta_ero


def evaluate_mfs_drc_guard(
    binary_mask: np.ndarray,
    *,
    pixel_pitch_um: float,
    min_feature_um: float,
    grid_shape: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Evaluate exact discrete Minimum Feature Size (MFS / DRC) line-width & gap-width rules."""
    b = np.asarray(binary_mask, dtype=bool).ravel()
    pitch = float(pixel_pitch_um)
    mfs = float(min_feature_um)
    min_cells = max(1, int(np.ceil(mfs / max(pitch, 1e-12) - 1e-9)))

    arr2d = b.reshape(grid_shape) if grid_shape is not None else b.reshape(1, b.size)
    ny, nx = arr2d.shape
    min_solid_cells = max(nx, ny)
    min_void_cells = max(nx, ny)
    has_solid = False
    has_void = False
    violations = 0

    def _scan_line(line: np.ndarray) -> None:
        nonlocal min_solid_cells, min_void_cells, has_solid, has_void, violations
        if line.size <= 1:
            return
        idx = 0
        n = int(line.size)
        while idx < n:
            val = bool(line[idx])
            end = idx + 1
            while end < n and bool(line[end]) == val:
                end += 1
            run_len = end - idx
            if val:
                has_solid = True
                min_solid_cells = min(min_solid_cells, run_len)
            else:
                has_void = True
                min_void_cells = min(min_void_cells, run_len)
            if run_len < min_cells:
                violations += 1
            idx = end

    for r in range(ny):
        _scan_line(arr2d[r, :])
    if ny > 1:
        for c in range(nx):
            _scan_line(arr2d[:, c])

    min_s_um = (min_solid_cells * pitch) if has_solid else float("inf")
    min_v_um = (min_void_cells * pitch) if has_void else float("inf")
    return {
        "drc_passed": bool(violations == 0),
        "n_violations": int(violations),
        "min_cells_required": int(min_cells),
        "min_solid_um": float(min_s_um),
        "min_void_um": float(min_v_um),
        "min_feature_um": float(mfs),
        "pixel_pitch_um": float(pitch),
    }


def compute_cbf_mfs_penalty_and_grad(
    rho_filt: np.ndarray,
    *,
    eta_dilated: float,
    eta_eroded: float,
    grid_shape: tuple[int, int] | None = None,
    sharpness: float = 20.0,
) -> tuple[float, np.ndarray]:
    """Differentiable CBF Minimum Feature Size (MFS) geometric length-scale barrier penalty.

    Implements the Zhou-Lazarov-Wang-Sigmund (2015) smooth length-scale indicator:
    penalizes pixels where spatial gradient is small (interior of a feature) yet filtered density
    fails to exceed `eta_eroded` (solid core) or drop below `eta_dilated` (void core), ensuring
    both eroded and dilated corners remain topologically intact without sub-MFS slivers.
    """
    r = np.asarray(rho_filt, dtype=np.float64).ravel()
    n = int(r.size)
    if n <= 1:
        return 0.0, np.zeros(n, dtype=np.float64)

    arr2d = r.reshape(grid_shape) if grid_shape is not None else r.reshape(1, n)
    ny, nx = arr2d.shape

    # Compute smooth finite-difference gradient squared |grad(rho_filt)|^2
    gx = np.zeros_like(arr2d)
    gy = np.zeros_like(arr2d)
    if nx > 1:
        gx[:, :-1] = arr2d[:, 1:] - arr2d[:, :-1]
        gx[:, -1] = arr2d[:, -1] - arr2d[:, -2]
    if ny > 1:
        gy[:-1, :] = arr2d[1:, :] - arr2d[:-1, :]
        gy[-1, :] = arr2d[-1, :] - arr2d[-2, :]
    g2 = gx * gx + gy * gy

    # Smooth interior indicator I_int = exp(-sharpness * |grad rho|^2)
    i_int = np.exp(-float(sharpness) * g2)
    # Violation of solid/void core margins relative to (eta_dilated, eta_eroded)
    v_solid = np.maximum(float(eta_eroded) - arr2d, 0.0)
    v_void = np.maximum(arr2d - float(eta_dilated), 0.0)
    # Smoothly blended core violation: vanishes for rho_filt >= eta_eroded or <= eta_dilated!
    core_v = (v_solid * v_solid) * (v_void * v_void)
    pen = float(np.mean(i_int * core_v))

    # Exact chain-rule gradient w.r.t. arr2d (both core_v and i_int terms)
    d_core = (
        (-2.0 * v_solid) * (v_void * v_void) + (v_solid * v_solid) * (2.0 * v_void)
    ) / float(n)
    grad2d = i_int * d_core

    d_g2 = (-float(sharpness) * i_int * core_v) / float(n)
    if nx > 1:
        dgx = 2.0 * d_g2 * gx
        grad2d[:, 1:] += dgx[:, :-1]
        grad2d[:, :-1] -= dgx[:, :-1]
        grad2d[:, -1] += dgx[:, -1]
        grad2d[:, -2] -= dgx[:, -1]
    if ny > 1:
        dgy = 2.0 * d_g2 * gy
        grad2d[1:, :] += dgy[:-1, :]
        grad2d[:-1, :] -= dgy[:-1, :]
        grad2d[-1, :] += dgy[-1, :]
        grad2d[-2, :] -= dgy[-1, :]

    return pen, grad2d.ravel()


def enforce_cbf_mfs_binary_projection(
    binary_mask: np.ndarray,
    *,
    pixel_pitch_um: float,
    min_feature_um: float,
    grid_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, bool]:
    """Hard CBF-DRC safety projection removing any sub-MFS slivers/pinholes from a binary mask."""
    b = np.asarray(binary_mask, dtype=bool).ravel().copy()
    min_cells = max(
        1, int(np.ceil(float(min_feature_um) / max(float(pixel_pitch_um), 1e-12) - 1e-9))
    )
    if min_cells <= 1:
        return b, False

    arr = b.reshape(grid_shape).copy() if grid_shape is not None else b.reshape(1, b.size).copy()
    ny, nx = arr.shape
    intervened = False

    def _repair_line(line: np.ndarray) -> bool:
        n = int(line.size)
        if n < min_cells:
            return False
        changed = False
        for _pass in range(n):
            # Collect current contiguous runs (start, end, val)
            runs: list[tuple[int, int, bool]] = []
            idx = 0
            while idx < n:
                val = bool(line[idx])
                end = idx + 1
                while end < n and bool(line[end]) == val:
                    end += 1
                runs.append((idx, end, val))
                idx = end
            short = [r for r in runs if (r[1] - r[0]) < min_cells]
            if not short:
                break
            # Repair shortest violating run by merging into its neighbor (never flip-flops!)
            s0, s1, sval = min(short, key=lambda r: r[1] - r[0])
            line[s0:s1] = not sval
            changed = True
        return changed

    for _ in range(max(ny, nx) + 4):
        any_ch = False
        for r in range(ny):
            if _repair_line(arr[r, :]):
                any_ch = True
        if ny > 1:
            for c in range(nx):
                if _repair_line(arr[:, c]):
                    any_ch = True
        if any_ch:
            intervened = True
        else:
            break
    return arr.ravel(), intervened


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
            G_bp = self._G_bp[fi]
            # (I + G_pp * diag(y)) U = G_pb  (strictly nonsingular even when y = 0!)
            M_sys = eye_k + G_pp * y_dof[np.newaxis, :]
            U = linalg.solve(M_sys, G_pb, check_finite=False)
            # Exact for BOTH reciprocal (G_bp == G_pb.T) and non-reciprocal (A^T != A) systems!
            s_raw = self._S_bb[fi] - (G_bp @ (y_dof[:, np.newaxis] * U))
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
            G_pp = self._G_pp[fi]
            G_bp = self._G_bp[fi]
            # Exact non-conjugate bilinear adjoint for general (including non-reciprocal) A:
            # R = G_bp.T @ W; (I + diag(y) @ G_pp.T) V_adj = diag(y) @ R; P = R - G_pp.T @ V_adj
            # Reduces identically to U @ W when A^T == A, ZERO `.vdot`!
            R = G_bp.T @ W
            M_adj = eye_k + y_dof[:, np.newaxis] * G_pp.T
            V_adj = linalg.solve(M_adj, y_dof[:, np.newaxis] * R, check_finite=False)
            P = R - (G_pp.T @ V_adj)
            dL_dy += -np.real(np.sum(U * P, axis=1))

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

    def eval_three_field_robust_with_grad(
        self,
        rho_raw: np.ndarray,
        loss_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        *,
        beta: float,
        eta_dilated: float,
        eta_eroded: float,
        eta_nominal: float = 0.5,
        filter_weights: np.ndarray | None = None,
        ks_gamma: float = 12.0,
        binary_penalty: float = 0.0,
        cbf_mfs_weight: float = 0.0,
        grid_shape: tuple[int, int] | None = None,
    ) -> tuple[float, np.ndarray, dict[str, float], dict[str, np.ndarray]]:
        """Evaluate three-field erosion-dilation KS smooth minimax loss & exact non-conjugate
        adjoint gradient `d(J_KS)/d(rho_raw)` with ZERO 3D solves (strictly zero `.vdot`).
        """
        r_raw = np.clip(np.asarray(rho_raw, dtype=np.float64).ravel(), 0.0, 1.0)
        if filter_weights is not None:
            w = np.asarray(filter_weights, dtype=np.float64)
            w_norm = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)
            r_filt = w_norm @ r_raw
        else:
            w_norm = None
            r_filt = r_raw

        corners = (
            ("eroded", float(eta_eroded)),
            ("nominal", float(eta_nominal)),
            ("dilated", float(eta_dilated)),
        )
        losses: list[float] = []
        grads_filt: list[np.ndarray] = []
        s_map: dict[str, np.ndarray] = {}
        loss_map: dict[str, float] = {}

        for cname, eta_c in corners:
            r_proj, d_proj = heaviside_project(r_filt, float(beta), eta=eta_c)
            lv, g_proj, s_c = self.eval_continuous_with_grad(r_proj, loss_fn)
            gf = g_proj * d_proj
            if binary_penalty > 0.0:
                lv += float(binary_penalty) * float(np.mean(4.0 * r_proj * (1.0 - r_proj)))
                gf += (
                    float(binary_penalty)
                    * (4.0 * (1.0 - 2.0 * r_proj) / max(self.n_pixels, 1))
                    * d_proj
                )
            losses.append(float(lv))
            grads_filt.append(gf)
            s_map[cname] = s_c
            loss_map[cname] = float(lv)

        # Numerically stable Kreisselmeier-Steinhauser (LogSumExp) smooth worst-case minimax
        gamma = max(float(ks_gamma), 1e-6)
        l_arr = np.asarray(losses, dtype=np.float64)
        l_max = float(np.max(l_arr))
        exp_shifted = np.exp(gamma * (l_arr - l_max))
        sum_exp = float(np.sum(exp_shifted))
        j_ks = l_max + float(np.log(max(sum_exp, 1e-300))) / gamma
        weights_ks = exp_shifted / max(sum_exp, 1e-300)

        g_filt_tot = np.zeros(self.n_pixels, dtype=np.float64)
        for wc, gf in zip(weights_ks, grads_filt, strict=True):
            g_filt_tot += float(wc) * gf

        if cbf_mfs_weight > 0.0:
            pen_mfs, g_mfs = compute_cbf_mfs_penalty_and_grad(
                r_filt,
                eta_dilated=float(eta_dilated),
                eta_eroded=float(eta_eroded),
                grid_shape=grid_shape,
            )
            j_ks += float(cbf_mfs_weight) * pen_mfs
            g_filt_tot += float(cbf_mfs_weight) * g_mfs

        g_raw = g_filt_tot if w_norm is None else (w_norm.T @ g_filt_tot)
        return float(j_ks), np.asarray(g_raw, dtype=np.float64), loss_map, s_map

    def optimize_etch_robust_topology(
        self,
        loss_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
        rho0: np.ndarray | None = None,
        *,
        etch_bias_um: float = 15.0,
        filter_radius_um: float = 60.0,
        pixel_pitch_um: float = 60.0,
        min_feature_um: float = 120.0,
        centers_xy_m: np.ndarray | None = None,
        filter_weights: np.ndarray | None = None,
        grid_shape: tuple[int, int] | None = None,
        betas: tuple[float, ...] = (2.0, 6.0, 16.0, 48.0),
        ks_gamma: float = 8.0,
        binary_penalty: float = 0.01,
        cbf_mfs_weight: float = 0.5,
        iters_per_stage: int = 25,
        threshold: float = 0.5,
        calibration_mode: Literal["cone_exact", "linear"] = "cone_exact",
        enforce_hard_drc: bool = True,
    ) -> EtchRobustOptResult:
        """Photonics three-field erosion-dilation (`+/- etch_bias_um`) robust topology optimization
        with Kreisselmeier-Steinhauser minimax & CBF MFS/DRC hard guard.

        Verifies final exact discrete S-parameters on ALL three physical manufacturing corners:
        - `eroded` (`-etch_bias_um`, over-etched, `eta_eroded > 0.5`)
        - `nominal` (`0 um`, `eta_nominal = 0.5`)
        - `dilated` (`+etch_bias_um`, under-etched, `eta_dilated < 0.5`)
        """
        eta_dil, eta_nom, eta_ero = calibrate_etch_thresholds(
            etch_bias_um=etch_bias_um,
            filter_radius_um=filter_radius_um,
            mode=calibration_mode,
        )

        w_norm: np.ndarray | None = None
        if filter_weights is not None:
            w = np.asarray(filter_weights, dtype=np.float64)
            w_norm = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-30)
        elif centers_xy_m is not None:
            w_norm = build_cone_filter_weights(centers_xy_m, float(filter_radius_um) * 1e-6)
        elif grid_shape is not None:
            ny, nx = grid_shape
            gy, gx = np.meshgrid(
                np.arange(ny, dtype=np.float64) * float(pixel_pitch_um) * 1e-6,
                np.arange(nx, dtype=np.float64) * float(pixel_pitch_um) * 1e-6,
                indexing="ij",
            )
            w_norm = build_cone_filter_weights(
                np.column_stack([gx.ravel(), gy.ravel()]), float(filter_radius_um) * 1e-6
            )

        x = (
            np.full(self.n_pixels, 0.5, dtype=np.float64)
            if rho0 is None
            else np.clip(np.asarray(rho0, dtype=np.float64).ravel(), 0.0, 1.0)
        )
        tot_iters = 0
        tot_evals = 0

        for beta in betas:
            def _obj(r_in: np.ndarray, b_cur: float = float(beta)) -> tuple[float, np.ndarray]:
                nonlocal tot_evals
                tot_evals += 1
                val, gr, _, _ = self.eval_three_field_robust_with_grad(
                    r_in,
                    loss_fn,
                    beta=b_cur,
                    eta_dilated=eta_dil,
                    eta_eroded=eta_ero,
                    eta_nominal=eta_nom,
                    filter_weights=w_norm,
                    ks_gamma=ks_gamma,
                    binary_penalty=binary_penalty,
                    cbf_mfs_weight=cbf_mfs_weight,
                    grid_shape=grid_shape,
                )
                return val, gr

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

        r_filt = x if w_norm is None else (w_norm @ x)
        b_last = float(betas[-1])
        rho_ero, _ = heaviside_project(r_filt, b_last, eta=eta_ero)
        rho_nom, _ = heaviside_project(r_filt, b_last, eta=eta_nom)
        rho_dil, _ = heaviside_project(r_filt, b_last, eta=eta_dil)

        bin_ero = rho_ero >= float(threshold)
        bin_nom = rho_nom >= float(threshold)
        bin_dil = rho_dil >= float(threshold)

        if enforce_hard_drc:
            bin_ero, _ = enforce_cbf_mfs_binary_projection(
                bin_ero,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            )
            bin_nom, _ = enforce_cbf_mfs_binary_projection(
                bin_nom,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            )
            bin_dil, _ = enforce_cbf_mfs_binary_projection(
                bin_dil,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            )

        s_ero = self.eval_mask(bin_ero)
        s_nom = self.eval_mask(bin_nom)
        s_dil = self.eval_mask(bin_dil)
        l_ero, _ = loss_fn(s_ero)
        l_nom, _ = loss_fn(s_nom)
        l_dil, _ = loss_fn(s_dil)

        corner_losses = {
            "eroded": float(l_ero),
            "nominal": float(l_nom),
            "dilated": float(l_dil),
        }
        drc_reports = {
            "eroded": evaluate_mfs_drc_guard(
                bin_ero,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            ),
            "nominal": evaluate_mfs_drc_guard(
                bin_nom,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            ),
            "dilated": evaluate_mfs_drc_guard(
                bin_dil,
                pixel_pitch_um=pixel_pitch_um,
                min_feature_um=min_feature_um,
                grid_shape=grid_shape,
            ),
        }
        drc_all = all(bool(rep["drc_passed"]) for rep in drc_reports.values())

        return EtchRobustOptResult(
            rho_raw=x,
            rho_filtered=r_filt,
            rho_eroded=rho_ero,
            rho_nominal=rho_nom,
            rho_dilated=rho_dil,
            binary_eroded=bin_ero,
            binary_nominal=bin_nom,
            binary_dilated=bin_dil,
            s_eroded=s_ero,
            s_nominal=s_nom,
            s_dilated=s_dil,
            corner_losses=corner_losses,
            worst_corner_loss=float(max(corner_losses.values())),
            eta_dilated=eta_dil,
            eta_nominal=eta_nom,
            eta_eroded=eta_ero,
            etch_bias_um=float(etch_bias_um),
            filter_radius_um=float(filter_radius_um),
            min_feature_um=float(min_feature_um),
            drc_reports=drc_reports,
            drc_passed_all=drc_all,
            n_iters=tot_iters,
            n_grad_evals=tot_evals,
        )


__all__ = [
    "DifferentiablePixelSchur",
    "EtchRobustOptResult",
    "PixelOptResult",
    "apply_density_filter",
    "build_cone_filter_weights",
    "calibrate_etch_thresholds",
    "compute_cbf_mfs_penalty_and_grad",
    "enforce_cbf_mfs_binary_projection",
    "evaluate_mfs_drc_guard",
    "heaviside_project",
]
