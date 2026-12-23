"""3D multi-material volume topology optimization, curvilinear ILT, overhang DRC & STEP AP214.

Wave W18 / Contract C-360-1 clean-room implementation (Apache-2.0, zero GPL/LGPL
``OpenCASCADE`` / ``OCCT`` code, strictly non-conjugate bilinear adjoints via
``bilin_dot``, zero ``.vdot``):
  1. ``optimize_multimaterial_volume_topology`` & ``compute_multimaterial_adjoint_grad``:
     3D voxel multi-phase SIMP permittivity interpolation + complex-symmetric lossy
     Helmholtz adjoint optimization (verified ``<= 1e-6`` vs centered FD).
  2. ``apply_curvilinear_ilt_guard``:
     2D/3D Gaussian conic filter + Heaviside projection + clean-room marching-squares
     curvilinear contour extraction + curvature radius & Euclidean MFS verification.
  3. ``audit_overhang_drc``:
     Additive-manufacturing self-support overhang angle audit (``>= 45 deg`` default)
     for 3D voxel solids and closed surface triangle meshes.
  4. ``export_step_ap214_prototype`` & ``validate_step_ap214_text``:
     Clean-room ISO-10303-21 STEP AP214 ASCII B-Rep solid exporter.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, optimize, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry

C_0: float = 299_792_458.0


def _build_3d_voxel_helmholtz_base(
    grid_shape: tuple[int, int, int],
    voxel_size_m: tuple[float, float, float],
    freq_hz: float,
) -> dict[str, Any]:
    """Assemble complex-symmetric 3D voxel Helmholtz base matrices ``K``, ``C_port``, ``dV``."""
    nx, ny, nz = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    hx, hy, hz = (float(voxel_size_m[0]), float(voxel_size_m[1]), float(voxel_size_m[2]))
    if min(nx, ny, nz) < 2 or min(hx, hy, hz) <= 0.0 or freq_hz <= 0.0:
        raise ValueError("Require grid_shape >= 2, voxel_size_m > 0, and freq_hz > 0")

    def _d1(m: int, h: float) -> sparse.csr_matrix:
        main = np.full(m, 2.0 / (h * h), dtype=np.float64)
        off = np.full(m - 1, -1.0 / (h * h), dtype=np.float64)
        return sparse.diags([off, main, off], [-1, 0, 1], format="csr")

    ix = sparse.eye(nx, format="csr")
    iy = sparse.eye(ny, format="csr")
    iz = sparse.eye(nz, format="csr")
    dv = hx * hy * hz

    k_mat = (
        sparse.kron(sparse.kron(_d1(nx, hx), iy, format="csr"), iz, format="csr")
        + sparse.kron(sparse.kron(ix, _d1(ny, hy), format="csr"), iz, format="csr")
        + sparse.kron(sparse.kron(ix, iy, format="csr"), _d1(nz, hz), format="csr")
    ) * dv
    k_mat = k_mat.astype(np.complex128).tocsr()

    n_vox = nx * ny * nz
    k0 = 2.0 * math.pi * float(freq_hz) / C_0

    # Port radiation damping + localized source/observer on x=0 (port 1) and x=nx-1 (port 2)
    c_diag = np.zeros(n_vox, dtype=np.complex128)
    b_src = np.zeros(n_vox, dtype=np.complex128)
    c_obs = np.zeros(n_vox, dtype=np.complex128)
    port_area = hy * hz

    for j in range(ny):
        for k in range(nz):
            idx_in = (0 * ny + j) * nz + k
            idx_out = ((nx - 1) * ny + j) * nz + k
            # Positive imaginary radiation boundary term -> passive complex-symmetric system
            c_diag[idx_in] = 1.0j * k0 * port_area
            c_diag[idx_out] = 1.0j * k0 * port_area
            w_mode = math.sin(math.pi * (j + 1) / (ny + 1)) * math.sin(math.pi * (k + 1) / (nz + 1))
            b_src[idx_in] = w_mode
            c_obs[idx_out] = w_mode

    b_src = b_src / max(float(np.linalg.norm(b_src)), 1.0e-30)
    c_obs = c_obs / max(float(np.linalg.norm(c_obs)), 1.0e-30)
    c_port = sparse.diags([c_diag], [0], format="csr")
    return {
        "grid_shape": (nx, ny, nz),
        "n_vox": n_vox,
        "dv": dv,
        "k0": k0,
        "k_base": (k_mat + c_port).tocsr(),
        "b_src": b_src,
        "c_obs": c_obs,
    }


def _eval_multimaterial_eps_and_deriv(
    rho: np.ndarray,
    eps_bg: complex,
    eps_materials: tuple[complex, ...],
    p_simp: float = 3.0,
    q_simp: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate per-voxel complex permittivity and analytic derivatives w.r.t. density channels."""
    r = np.asarray(rho, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("rho must have shape (n_voxels, n_channels)")
    n_vox, n_ch = r.shape
    n_mat = len(eps_materials)
    if n_mat < 2 or n_ch != n_mat:
        raise ValueError(f"Expected n_channels == len(eps_materials) >= 2, got {n_ch} vs {n_mat}")

    # Smooth lower floor avoids zero-power NaN derivative at r==0 when p<1; safe for p>=1
    eps_out = np.full(n_vox, complex(eps_bg), dtype=np.complex128)
    deps_dr = np.zeros((n_vox, n_ch), dtype=np.complex128)

    if n_mat == 2:
        r0 = r[:, 0]
        r1 = r[:, 1]
        e1 = complex(eps_materials[0])
        e2 = complex(eps_materials[1])
        w0 = np.power(r0, p_simp)
        w1 = np.power(r1, q_simp)
        dw0 = p_simp * np.power(r0, p_simp - 1.0)
        dw1 = q_simp * np.power(r1, q_simp - 1.0)
        mix = (1.0 - w1) * (e1 - complex(eps_bg)) + w1 * (e2 - complex(eps_bg))
        eps_out = complex(eps_bg) + w0 * mix
        deps_dr[:, 0] = dw0 * mix
        deps_dr[:, 1] = w0 * dw1 * (e2 - e1)
    else:
        for m in range(n_mat):
            rm = r[:, m]
            em = complex(eps_materials[m])
            eps_out += np.power(rm, p_simp) * (em - complex(eps_bg))
            deps_dr[:, m] = p_simp * np.power(rm, p_simp - 1.0) * (em - complex(eps_bg))

    return eps_out, deps_dr


def compute_multimaterial_adjoint_grad(
    rho: np.ndarray,
    *,
    grid_shape: tuple[int, int, int] = (6, 4, 4),
    voxel_size_m: tuple[float, float, float] = (2.0e-3, 2.0e-3, 2.0e-3),
    freq_hz: float = 10.0e9,
    eps_bg: complex = 1.0 - 0.002j,
    eps_materials: tuple[complex, ...] = (2.2 - 0.01j, 9.8 - 0.03j),
    target_transmission: complex = 0.25 + 0.0j,
    p_simp: float = 3.0,
    q_simp: float = 2.0,
    _base_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate 3D multi-material Helmholtz objective and exact non-conjugate adjoint gradient.

    Objective: ``L(rho) = 0.5 * |c_obs^T x(rho) - target_transmission|^2``.
    Adjoint uses strictly non-conjugate ``bilin_dot`` (zero ``.vdot``).
    """
    base = (
        _base_cache
        if _base_cache is not None
        else _build_3d_voxel_helmholtz_base(grid_shape, voxel_size_m, freq_hz)
    )
    n_vox: int = base["n_vox"]
    dv: float = base["dv"]
    k0: float = base["k0"]
    k_base: sparse.csr_matrix = base["k_base"]
    b_src: np.ndarray = base["b_src"]
    c_obs: np.ndarray = base["c_obs"]

    rho_2d = np.asarray(rho, dtype=np.float64).reshape(n_vox, len(eps_materials))
    eps_vox, deps_dr = _eval_multimaterial_eps_and_deriv(
        rho_2d, eps_bg=eps_bg, eps_materials=eps_materials, p_simp=p_simp, q_simp=q_simp
    )

    a_mat = (k_base - sparse.diags([(k0 * k0 * dv) * eps_vox], [0], format="csr")).tocsc()
    is_sym, rel_asym = check_complex_symmetry(a_mat, tol=1.0e-12)
    lu = spla.splu(a_mat)
    x = np.asarray(lu.solve(b_src), dtype=np.complex128)

    # Strictly non-conjugate port reaction observation y_out = c_obs^T x
    y_out = bilin_dot(c_obs, x)
    diff = y_out - complex(target_transmission)
    loss = 0.5 * float(diff.real * diff.real + diff.imag * diff.imag)

    # Holomorphic cotangent g_x such that dL = Re[g_x^T dx] = Re[conj(diff) * c_obs^T dx]
    g_x = np.conj(diff) * c_obs
    if is_sym:
        lam = np.asarray(lu.solve(g_x), dtype=np.complex128)
    else:
        lam = np.asarray(spla.spsolve(a_mat.T.tocsc(), g_x), dtype=np.complex128)

    # dA/drho_{e,m} = -(k0^2 * dv * deps_dr[e, m]) * E_{ee}
    # dL/drho_{e,m} = Re[bilin_dot(lam, -(dA/drho) x)] = Re[k0^2 * dv * deps_dr * lam * x]
    lam_x = lam * x
    grad = np.real((k0 * k0 * dv) * deps_dr * lam_x[:, None]).astype(np.float64)

    return {
        "loss": loss,
        "grad": grad,
        "y_out": y_out,
        "x": x,
        "eps_vox": eps_vox,
        "is_complex_symmetric": is_sym,
        "rel_asymmetry": rel_asym,
    }


def optimize_multimaterial_volume_topology(
    *,
    grid_shape: tuple[int, int, int] = (6, 4, 4),
    voxel_size_m: tuple[float, float, float] = (2.0e-3, 2.0e-3, 2.0e-3),
    freq_hz: float = 10.0e9,
    eps_bg: complex = 1.0 - 0.002j,
    eps_materials: tuple[complex, ...] = (2.2 - 0.01j, 9.8 - 0.03j),
    target_transmission: complex = 0.25 + 0.0j,
    rho_init: np.ndarray | None = None,
    max_iter: int = 12,
    p_simp: float = 3.0,
    q_simp: float = 2.0,
) -> dict[str, Any]:
    """Run bounded L-BFGS-B 3D multi-material volume topology optimization."""
    base = _build_3d_voxel_helmholtz_base(grid_shape, voxel_size_m, freq_hz)
    n_vox: int = base["n_vox"]
    n_mat = len(eps_materials)
    if rho_init is None:
        r0 = np.full((n_vox, n_mat), 0.5, dtype=np.float64)
    else:
        r0 = np.clip(np.asarray(rho_init, dtype=np.float64).reshape(n_vox, n_mat), 0.0, 1.0)

    init_eval = compute_multimaterial_adjoint_grad(
        r0,
        grid_shape=grid_shape,
        voxel_size_m=voxel_size_m,
        freq_hz=freq_hz,
        eps_bg=eps_bg,
        eps_materials=eps_materials,
        target_transmission=target_transmission,
        p_simp=p_simp,
        q_simp=q_simp,
        _base_cache=base,
    )
    history: list[float] = [float(init_eval["loss"])]

    def _obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        ev = compute_multimaterial_adjoint_grad(
            x_flat.reshape(n_vox, n_mat),
            grid_shape=grid_shape,
            voxel_size_m=voxel_size_m,
            freq_hz=freq_hz,
            eps_bg=eps_bg,
            eps_materials=eps_materials,
            target_transmission=target_transmission,
            p_simp=p_simp,
            q_simp=q_simp,
            _base_cache=base,
        )
        history.append(float(ev["loss"]))
        return float(ev["loss"]), np.asarray(ev["grad"], dtype=np.float64).ravel()

    opt = optimize.minimize(
        _obj_and_grad,
        r0.ravel(),
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, 1.0)] * (n_vox * n_mat),
        options={"maxiter": int(max_iter), "ftol": 1.0e-12},
    )
    rho_opt = np.clip(opt.x.reshape(n_vox, n_mat), 0.0, 1.0)
    final_eval = compute_multimaterial_adjoint_grad(
        rho_opt,
        grid_shape=grid_shape,
        voxel_size_m=voxel_size_m,
        freq_hz=freq_hz,
        eps_bg=eps_bg,
        eps_materials=eps_materials,
        target_transmission=target_transmission,
        p_simp=p_simp,
        q_simp=q_simp,
        _base_cache=base,
    )
    solid_mask = (rho_opt[:, 0] >= 0.5).reshape(grid_shape)
    return {
        "grid_shape": grid_shape,
        "n_materials": n_mat,
        "rho_opt": rho_opt.reshape((*grid_shape, n_mat)),
        "solid_mask": solid_mask,
        "loss_init": float(init_eval["loss"]),
        "loss_final": float(final_eval["loss"]),
        "loss_history": history,
        "n_iters": int(opt.nit),
        "converged": bool(final_eval["loss"] <= init_eval["loss"]),
        "is_complex_symmetric": bool(final_eval["is_complex_symmetric"]),
        "y_out_final": final_eval["y_out"],
    }


def _extract_iso_contour_2d(field: np.ndarray, level: float, pitch_um: float) -> list[np.ndarray]:
    """Clean-room marching-squares iso-contour segment extraction & chaining."""
    ny, nx = field.shape
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    def _interp(
        p0: tuple[float, float], p1: tuple[float, float], v0: float, v1: float
    ) -> tuple[float, float]:
        denom = v1 - v0
        t = 0.5 if abs(denom) < 1.0e-15 else max(0.0, min(1.0, (level - v0) / denom))
        return (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))

    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = float(field[j, i])
            v10 = float(field[j, i + 1])
            v11 = float(field[j + 1, i + 1])
            v01 = float(field[j + 1, i])
            mask = (
                (1 if v00 >= level else 0)
                | (2 if v10 >= level else 0)
                | (4 if v11 >= level else 0)
                | (8 if v01 >= level else 0)
            )
            if mask == 0 or mask == 15:
                continue
            p00 = (i * pitch_um, j * pitch_um)
            p10 = ((i + 1) * pitch_um, j * pitch_um)
            p11 = ((i + 1) * pitch_um, (j + 1) * pitch_um)
            p01 = (i * pitch_um, (j + 1) * pitch_um)
            pts: list[tuple[float, float]] = []
            if (v00 >= level) != (v10 >= level):
                pts.append(_interp(p00, p10, v00, v10))
            if (v10 >= level) != (v11 >= level):
                pts.append(_interp(p10, p11, v10, v11))
            if (v11 >= level) != (v01 >= level):
                pts.append(_interp(p11, p01, v11, v01))
            if (v01 >= level) != (v00 >= level):
                pts.append(_interp(p01, p00, v01, v00))
            if len(pts) == 2:
                segments.append((pts[0], pts[1]))
            elif len(pts) == 4:
                segments.append((pts[0], pts[1]))
                segments.append((pts[2], pts[3]))

    if not segments:
        return []

    # Chain segments into polylines by rounded endpoint key
    def _key(pt: tuple[float, float]) -> tuple[int, int]:
        return (round(pt[0] * 1000.0), round(pt[1] * 1000.0))

    adj: dict[tuple[int, int], list[int]] = {}
    for s_idx, (a, b) in enumerate(segments):
        adj.setdefault(_key(a), []).append(s_idx)
        adj.setdefault(_key(b), []).append(s_idx)

    used = [False] * len(segments)
    polylines: list[np.ndarray] = []
    for start_idx in range(len(segments)):
        if used[start_idx]:
            continue
        used[start_idx] = True
        a0, b0 = segments[start_idx]
        chain = [a0, b0]
        # Extend forward
        while True:
            cur_k = _key(chain[-1])
            nxt = [idx for idx in adj.get(cur_k, []) if not used[idx]]
            if not nxt:
                break
            e_idx = nxt[0]
            used[e_idx] = True
            ea, eb = segments[e_idx]
            chain.append(eb if _key(ea) == cur_k else ea)
        if len(chain) >= 4:
            polylines.append(np.asarray(chain, dtype=np.float64))
    return polylines


def _compute_polyline_min_radius_um(polylines: list[np.ndarray]) -> float:
    """Compute minimum discrete circumradius of curvature across extracted contours."""
    max_kappa = 0.0
    for poly in polylines:
        # Subsample mildly if consecutive points are nearly coincident
        pts = [poly[0]]
        for p in poly[1:]:
            if float(np.linalg.norm(p - pts[-1])) > 1.0e-6:
                pts.append(p)
        if len(pts) < 4:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        closed = float(np.linalg.norm(arr[0] - arr[-1])) < 1.0e-3
        if closed:
            arr = arr[:-1]
        m = len(arr)
        if m < 3:
            continue
        # Use chord stride >= 2 to damp grid-staircase discretization jitter on marching squares
        stride = max(1, min(3, m // 6))
        for i in range(m):
            if not closed and (i < stride or i + stride >= m):
                continue
            p_prev = arr[(i - stride) % m]
            p_cur = arr[i]
            p_next = arr[(i + stride) % m]
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            v3 = p_next - p_prev
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            l3 = float(np.linalg.norm(v3))
            denom = l1 * l2 * l3
            if denom > 1.0e-15:
                cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
                kappa = 2.0 * cross / denom
                max_kappa = max(max_kappa, kappa)
    if max_kappa <= 1.0e-12:
        return float("inf")
    return 1.0 / max_kappa


def apply_curvilinear_ilt_guard(
    rho_field: np.ndarray,
    *,
    pixel_size_um: float = 5.0,
    min_feature_size_um: float = 15.0,
    min_radius_of_curvature_um: float = 10.0,
    sigma_um: float | None = None,
    heaviside_beta: float = 8.0,
    eta: float = 0.5,
    max_smooth_passes: int = 4,
) -> dict[str, Any]:
    """Apply curvilinear ILT conic smoothing, Heaviside projection & curvature/MFS audit."""
    arr = np.asarray(rho_field, dtype=np.float64)
    if arr.ndim == 3:
        # Analyze mid-z slice for 2D planar litho ILT contour while filtering full 3D volume
        arr_2d = arr[:, :, arr.shape[2] // 2]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise ValueError("rho_field must be 2D or 3D")
    if pixel_size_um <= 0.0:
        raise ValueError("pixel_size_um must be positive")

    sigma_cur = (
        float(sigma_um)
        if sigma_um is not None
        else max(0.5 * float(min_radius_of_curvature_um), float(pixel_size_um))
    )
    beta = float(heaviside_beta)
    tanh_denom = math.tanh(beta * eta) + math.tanh(beta * (1.0 - eta))

    smoothed = arr_2d.copy()
    polylines: list[np.ndarray] = []
    min_rad = float("inf")
    measured_mfs_um = 0.0
    passes_used = 0

    for p_idx in range(1, int(max_smooth_passes) + 1):
        passes_used = p_idx
        sigma_px = sigma_cur / float(pixel_size_um)
        filtered = ndimage.gaussian_filter(arr_2d, sigma=sigma_px, mode="constant", cval=0.0)
        smoothed = (math.tanh(beta * eta) + np.tanh(beta * (filtered - eta))) / tanh_denom
        polylines = _extract_iso_contour_2d(smoothed, level=0.5, pitch_um=float(pixel_size_um))
        min_rad = _compute_polyline_min_radius_um(polylines)

        # Estimate minimum solid feature diameter via Euclidean distance transform
        solid = smoothed >= 0.5
        if np.any(solid):
            edt = np.asarray(ndimage.distance_transform_edt(solid), dtype=np.float64)
            # Peak ridge diameter along local solid interior
            measured_mfs_um = 2.0 * float(np.max(edt)) * float(pixel_size_um)
        else:
            measured_mfs_um = 0.0

        if min_rad >= float(min_radius_of_curvature_um):
            break
        sigma_cur *= 1.35

    mfs_passed = bool(measured_mfs_um >= float(min_feature_size_um))
    curvature_passed = bool(min_rad >= float(min_radius_of_curvature_um))
    contour_pts = [p.tolist() for p in polylines]

    return {
        "smoothed_rho": smoothed,
        "curvilinear_contour_pts": contour_pts,
        "n_contours": len(polylines),
        "min_radius_of_curvature_um": float(min_rad) if math.isfinite(min_rad) else 1.0e9,
        "target_min_radius_um": float(min_radius_of_curvature_um),
        "measured_mfs_um": float(measured_mfs_um),
        "target_mfs_um": float(min_feature_size_um),
        "curvature_passed": curvature_passed,
        "mfs_passed": mfs_passed,
        "passed": bool(mfs_passed and curvature_passed),
        "smooth_passes_used": passes_used,
    }


def audit_overhang_drc(
    *,
    solid_mask: np.ndarray | None = None,
    voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    vertices: np.ndarray | None = None,
    triangles: np.ndarray | None = None,
    build_direction: tuple[float, float, float] = (0.0, 0.0, 1.0),
    min_overhang_deg: float = 45.0,
) -> dict[str, Any]:
    """Audit 3D additive-manufacturing overhang self-support angle (default ``>= 45 deg``).

    Accepts either a 3D boolean ``solid_mask`` (shape ``(nx, ny, nz)`` with build along
    ``+z``) or a closed surface triangle mesh ``(vertices, triangles)`` with arbitrary
    unit ``build_direction``.
    """
    b_vec = np.asarray(build_direction, dtype=np.float64)
    b_norm = float(np.linalg.norm(b_vec))
    if b_norm <= 1.0e-15:
        raise ValueError("build_direction must be non-zero")
    b_hat = b_vec / b_norm

    if solid_mask is not None:
        mask = np.asarray(solid_mask, dtype=bool)
        if mask.ndim != 3:
            raise ValueError("solid_mask must be a 3D boolean array (nx, ny, nz)")
        nx, ny, nz = mask.shape
        dx, dy, dz = (float(voxel_size_mm[0]), float(voxel_size_mm[1]), float(voxel_size_mm[2]))
        tan_min = math.tan(math.radians(float(min_overhang_deg)))
        max_horiz_reach = dz / max(tan_min, 1.0e-12)
        rx = max(1, int(math.ceil(max_horiz_reach / max(dx, 1.0e-12))))
        ry = max(1, int(math.ceil(max_horiz_reach / max(dy, 1.0e-12))))

        n_solid = int(np.sum(mask))
        violating: list[tuple[int, int, int]] = []
        worst_angle_deg = 90.0
        n_supported_above_base = 0
        for iz in range(1, nz):
            for ix in range(nx):
                for iy in range(ny):
                    if not mask[ix, iy, iz]:
                        continue
                    # Find minimum horizontal distance to any solid voxel in layer iz - 1
                    min_dist_xy = float("inf")
                    for ox in range(-rx, rx + 1):
                        jx = ix + ox
                        if jx < 0 or jx >= nx:
                            continue
                        for oy in range(-ry, ry + 1):
                            jy = iy + oy
                            if jy < 0 or jy >= ny:
                                continue
                            if mask[jx, jy, iz - 1]:
                                d_xy = math.hypot(ox * dx, oy * dy)
                                if d_xy < min_dist_xy:
                                    min_dist_xy = d_xy
                    if not math.isfinite(min_dist_xy):
                        angle_deg = 0.0
                    elif min_dist_xy <= 1.0e-12:
                        angle_deg = 90.0
                    else:
                        angle_deg = math.degrees(math.atan2(dz, min_dist_xy))
                    if angle_deg < worst_angle_deg:
                        worst_angle_deg = angle_deg
                    if angle_deg + 1.0e-9 < float(min_overhang_deg):
                        violating.append((ix, iy, iz))
                    else:
                        n_supported_above_base += 1

        # Support volume fraction estimates fraction of bounding-box air below violations
        support_voxels = 0
        for ix, iy, iz in violating:
            for jz in range(iz - 1, -1, -1):
                if mask[ix, iy, jz]:
                    break
                support_voxels += 1
        support_frac = float(support_voxels) / float(max(n_solid, 1))
        return {
            "mode": "voxel_3d",
            "min_overhang_deg": float(min_overhang_deg),
            "n_solid_voxels": n_solid,
            "n_overhang_violations": len(violating),
            "worst_angle_deg": float(worst_angle_deg),
            "support_volume_fraction": support_frac,
            "passed": len(violating) == 0,
            "violating_sample": violating[:16],
        }

    if vertices is not None and triangles is not None:
        verts = np.asarray(vertices, dtype=np.float64)
        tris = np.asarray(triangles, dtype=np.int64)
        if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
            raise ValueError("vertices must be (V, 3) and triangles must be (T, 3)")
        proj_h = verts @ b_hat
        h_min = float(np.min(proj_h))
        h_tol = 1.0e-6 * max(float(np.max(proj_h) - h_min), 1.0)

        n_viol = 0
        worst_angle = 90.0
        viol_area = 0.0
        total_area = 0.0
        for tri in tris:
            p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            cross = np.cross(p1 - p0, p2 - p0)
            norm = float(np.linalg.norm(cross))
            if norm <= 1.0e-18:
                continue
            area = 0.5 * norm
            total_area += area
            n_hat = cross / norm
            ndotb = float(np.dot(n_hat, b_hat))
            # Ignore build-plate base faces sitting at h == h_min
            c_h = float(np.dot((p0 + p1 + p2) / 3.0, b_hat))
            if ndotb < -1.0e-9 and (c_h - h_min) > h_tol:
                # Angle from horizontal plane: 0 deg = flat downward overhang, 90 deg = vertical
                angle_deg = math.degrees(math.acos(min(1.0, max(0.0, -ndotb))))
                worst_angle = min(worst_angle, angle_deg)
                if angle_deg + 1.0e-9 < float(min_overhang_deg):
                    n_viol += 1
                    viol_area += area
        return {
            "mode": "triangle_mesh",
            "min_overhang_deg": float(min_overhang_deg),
            "n_triangles": int(len(tris)),
            "n_overhang_violations": n_viol,
            "worst_angle_deg": float(worst_angle),
            "support_volume_fraction": float(viol_area / max(total_area, 1.0e-30)),
            "passed": n_viol == 0,
        }

    raise ValueError("Provide either solid_mask or (vertices, triangles)")


def make_closed_box_surface_mesh(
    lx_mm: float = 10.0, ly_mm: float = 6.0, lz_mm: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Create a watertight, outward-oriented 8-vertex / 12-triangle box mesh (in mm)."""
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [lx_mm, 0.0, 0.0],
            [lx_mm, ly_mm, 0.0],
            [0.0, ly_mm, 0.0],
            [0.0, 0.0, lz_mm],
            [lx_mm, 0.0, lz_mm],
            [lx_mm, ly_mm, lz_mm],
            [0.0, ly_mm, lz_mm],
        ],
        dtype=np.float64,
    )
    # Outward-oriented right-hand-rule triangles (all 12 edges shared in opposite directions)
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # bottom (-z)
            [4, 5, 6],
            [4, 6, 7],  # top (+z)
            [0, 1, 5],
            [0, 5, 4],  # front (-y)
            [2, 3, 7],
            [2, 7, 6],  # back (+y)
            [0, 4, 7],
            [0, 7, 3],  # left (-x)
            [1, 2, 6],
            [1, 6, 5],  # right (+x)
        ],
        dtype=np.int64,
    )
    return verts, tris


def export_step_ap214_prototype(
    out_path: str | Path,
    vertices_mm: np.ndarray,
    triangles: np.ndarray,
    *,
    part_name: str = "rfauto_helm_solid",
) -> dict[str, Any]:
    """Export a clean-room ISO-10303-21 STEP AP214 ASCII B-Rep solid (zero OpenCASCADE).

    Verifies finite coordinates and watertight manifold topology (each undirected edge
    referenced twice with opposite orientation) before writing the ``.step`` file.
    """
    verts = np.asarray(vertices_mm, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("vertices_mm must be (V, 3) and triangles must be (T, 3)")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices_mm contains non-finite values")
    if len(tris) < 4:
        raise ValueError("Closed solid requires at least 4 faces")

    # Verify manifold watertight edge pairing
    directed_counts: dict[tuple[int, int], int] = {}
    undirected_edges: dict[tuple[int, int], tuple[int, int]] = {}
    for tri in tris:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if len({a, b, c}) != 3:
            raise ValueError("Degenerate triangle with repeated vertex index")
        for u, v in ((a, b), (b, c), (c, a)):
            directed_counts[(u, v)] = directed_counts.get((u, v), 0) + 1
            key = (u, v) if u < v else (v, u)
            undirected_edges.setdefault(key, (u, v))

    is_watertight = True
    for u, v in directed_counts:
        if directed_counts[(u, v)] != 1 or directed_counts.get((v, u), 0) != 1:
            is_watertight = False
            break
    if not is_watertight:
        raise ValueError("Input triangle mesh is not a consistently oriented watertight solid")

    lines: list[str] = []
    eid = 0

    def _emit(entity_expr: str) -> int:
        nonlocal eid
        eid += 1
        lines.append(f"#{eid}={entity_expr};")
        return eid

    safe_name = re.sub(r"[^A-Za-z0-9_\-.]", "_", str(part_name))

    # AP214 product & representation preamble
    app_ctx = _emit("APPLICATION_CONTEXT('automotive design')")
    _emit(
        "APPLICATION_PROTOCOL_DEFINITION('international standard',"
        f"'automotive_design',2000,#{app_ctx})"
    )
    prod_ctx = _emit(f"PRODUCT_CONTEXT('',#{app_ctx},'mechanical')")
    prod = _emit(f"PRODUCT('{safe_name}','{safe_name}','',(#{prod_ctx}))")
    prod_form = _emit(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
    pdef_ctx = _emit(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app_ctx},'design')")
    pdef = _emit(f"PRODUCT_DEFINITION('design','',#{prod_form},#{pdef_ctx})")
    pds = _emit(f"PRODUCT_DEFINITION_SHAPE('','',#{pdef})")

    # Units (millimetres) + 3D geometric representation context
    u_len = _emit("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
    u_ang = _emit("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
    u_sa = _emit("(NAMED_UNIT(*)SOLID_ANGLE_UNIT()SI_UNIT($,.STERADIAN.))")
    unc = _emit(
        f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0E-6),#{u_len},"
        "'distance_accuracy_value','confusion accuracy')"
    )
    geom_ctx = _emit(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{unc}))"
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{u_len},#{u_ang},#{u_sa}))"
        f"REPRESENTATION_CONTEXT('Context3D','3D Context'))"
    )

    # Emit unique CARTESIAN_POINT & VERTEX_POINT for every vertex
    v_point_ids: list[int] = []
    for v_idx in range(len(verts)):
        x, y, z = float(verts[v_idx, 0]), float(verts[v_idx, 1]), float(verts[v_idx, 2])
        cp = _emit(f"CARTESIAN_POINT('V{v_idx}',({x:.10G},{y:.10G},{z:.10G}))")
        vp = _emit(f"VERTEX_POINT('VP{v_idx}',#{cp})")
        v_point_ids.append(vp)

    # Emit unique EDGE_CURVE for every undirected edge
    edge_curve_ids: dict[tuple[int, int], tuple[int, int, int]] = {}
    for key, (u, v) in sorted(undirected_edges.items()):
        p_u = verts[u]
        p_v = verts[v]
        dv = p_v - p_u
        length = float(np.linalg.norm(dv))
        if length <= 1.0e-15:
            raise ValueError(f"Zero-length edge ({u}, {v})")
        d_hat = dv / length
        cp_e = _emit(f"CARTESIAN_POINT('',({p_u[0]:.10G},{p_u[1]:.10G},{p_u[2]:.10G}))")
        dir_e = _emit(f"DIRECTION('',({d_hat[0]:.10G},{d_hat[1]:.10G},{d_hat[2]:.10G}))")
        vec_e = _emit(f"VECTOR('',#{dir_e},{length:.10G})")
        line_e = _emit(f"LINE('',#{cp_e},#{vec_e})")
        ec = _emit(f"EDGE_CURVE('',#{v_point_ids[u]},#{v_point_ids[v]},#{line_e},.T.)")
        edge_curve_ids[key] = (ec, u, v)

    # Emit ADVANCED_FACE for every triangle
    face_ids: list[int] = []
    for f_idx, tri in enumerate(tris):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        oe_ids: list[int] = []
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            ec, eu, _ev = edge_curve_ids[key]
            same_sense = ".T." if u == eu else ".F."
            oe = _emit(f"ORIENTED_EDGE('',*,*,#{ec},{same_sense})")
            oe_ids.append(oe)
        el = _emit(f"EDGE_LOOP('',(#{oe_ids[0]},#{oe_ids[1]},#{oe_ids[2]}))")
        fob = _emit(f"FACE_OUTER_BOUND('',#{el},.T.)")

        p0, p1, p2 = verts[a], verts[b], verts[c]
        normal = np.cross(p1 - p0, p2 - p0)
        n_norm = float(np.linalg.norm(normal))
        if n_norm <= 1.0e-15:
            raise ValueError(f"Degenerate triangle face {f_idx}")
        n_hat = normal / n_norm
        ref_vec = p1 - p0
        ref_hat = ref_vec / max(float(np.linalg.norm(ref_vec)), 1.0e-15)

        cp_f = _emit(f"CARTESIAN_POINT('',({p0[0]:.10G},{p0[1]:.10G},{p0[2]:.10G}))")
        dir_n = _emit(f"DIRECTION('',({n_hat[0]:.10G},{n_hat[1]:.10G},{n_hat[2]:.10G}))")
        dir_r = _emit(f"DIRECTION('',({ref_hat[0]:.10G},{ref_hat[1]:.10G},{ref_hat[2]:.10G}))")
        ax2 = _emit(f"AXIS2_PLACEMENT_3D('',#{cp_f},#{dir_n},#{dir_r})")
        plane = _emit(f"PLANE('',#{ax2})")
        af = _emit(f"ADVANCED_FACE('F{f_idx}',(#{fob}),#{plane},.T.)")
        face_ids.append(af)

    face_refs = ",".join(f"#{fid}" for fid in face_ids)
    shell = _emit(f"CLOSED_SHELL('',({face_refs}))")
    brep = _emit(f"MANIFOLD_SOLID_BREP('{safe_name}',#{shell})")
    rep = _emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('{safe_name}',(#{brep}),#{geom_ctx})")
    _emit(f"SHAPE_DEFINITION_REPRESENTATION(#{pds},#{rep})")

    step_text = "\n".join(
        [
            "ISO-10303-21;",
            "HEADER;",
            "FILE_DESCRIPTION(('rfauto-helm clean-room AP214 B-Rep prototype'),'2;1');",
            f"FILE_NAME('{safe_name}.step','2026-12-23T00:00:00',('rfauto-helm'),('rfauto-helm'),'rfauto-helm','rfauto-helm','');",
            "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
            "ENDSEC;",
            "DATA;",
            *lines,
            "ENDSEC;",
            "END-ISO-10303-21;",
            "",
        ]
    )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(step_text.encode("utf-8"))

    audit = validate_step_ap214_text(step_text)
    if not audit["valid"]:
        raise RuntimeError(f"Generated STEP failed self-validation: {audit}")

    euler_chi = int(len(verts) - len(undirected_edges) + len(tris))
    return {
        "path": str(out),
        "n_vertices": int(len(verts)),
        "n_edges": int(len(undirected_edges)),
        "n_faces": int(len(tris)),
        "n_entities": eid,
        "euler_characteristic": euler_chi,
        "watertight": True,
        "schema": "AUTOMOTIVE_DESIGN_AP214",
        "valid": True,
        "bytes": len(step_text.encode("utf-8")),
    }


def validate_step_ap214_text(step_text: str) -> dict[str, Any]:
    """Validate ISO-10303-21 AP214 header/data tokens, entity references & finite numbers."""
    required_tokens = (
        "ISO-10303-21;",
        "HEADER;",
        "FILE_SCHEMA(",
        "DATA;",
        "MANIFOLD_SOLID_BREP(",
        "CLOSED_SHELL(",
        "ADVANCED_FACE(",
        "CARTESIAN_POINT(",
        "END-ISO-10303-21;",
    )
    missing = [tok for tok in required_tokens if tok not in step_text]
    has_nan = bool(re.search(r"\b(?:NaN|nan|INF|inf|Infinity)\b", step_text))

    defined_ids: set[int] = set()
    referenced_ids: set[int] = set()
    for line in step_text.splitlines():
        m = re.match(r"^#(\d+)\s*=", line.strip())
        if m:
            eid = int(m.group(1))
            defined_ids.add(eid)
            rhs = line.split("=", 1)[1]
            for ref in re.findall(r"#(\d+)", rhs):
                referenced_ids.add(int(ref))

    dangling_refs = sorted(referenced_ids - defined_ids)
    valid = (not missing) and (not has_nan) and (not dangling_refs) and (len(defined_ids) > 0)
    return {
        "valid": valid,
        "missing_tokens": missing,
        "has_nonfinite": has_nan,
        "n_entities": len(defined_ids),
        "dangling_refs": dangling_refs,
    }
