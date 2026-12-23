"""Full-chain 6-link non-conjugate bilinear adjoint sensitivity suite (W12 / v3.0.0a1).

Implements exact discrete adjoint differentiation across all 6 physical/solver chains while
strictly enforcing Iron Rules 1 & 9 (non-conjugate bilinear transpose `A^T`, NEVER Hermitian
`A^H`, ZERO conjugate inner products on bilinear reactions, ZERO finite-difference Jacobians):

1. Port excitation & observation derivatives (`dB/dtheta`, `dC/dtheta`, `dD/dtheta`) with
   explicit omitted-port-term error audit.
2. Curved isoparametric 10-node `P2` geometry shape derivatives
   (`d(J^{-1})/dtheta = -J^{-1} dJ J^{-1}`) and statically condensed `p=3` H(curl)
   unsymmetric Schur-complement derivatives (`dA_cond = dA_ee - dA_ei A_ii^{-1} A_ie
   + A_ei A_ii^{-1} dA_ii A_ii^{-1} A_ie - A_ei A_ii^{-1} dA_ie`),
   fully supporting non-reciprocal Polder ferrite tensors.
3. SIBC surface-impedance conductor adjoints (`dS/dsigma`, `dS/dRq`, `dS/dr_huray`) with exact
   forward-mode tangent differentiation of the 64-layer Gradient roughness Riccati cascade.
4. Far-field radiation intensity & directivity (`D`, `D_dBi`) adjoint via exact linear Huygens
   7-pt Dunavant NTFF operator `E_ff = L_ff X` and holomorphic Wirtinger gradient `A^T lam = g_X`.
5. Steady-state coupled Electro-Thermal adjoint (`A X = B -> Q(X, theta) -> K_th T = Q + b_rob`),
   solving real `K_th^T lam_T = dJ/dT` followed by non-conjugate `A^T lam_E = g_{Q,X}`.
6. Nonlinear Harmonic Balance steady-state adjoint reusing exact analytic conversion-matrix
   Jacobians (`J_HB^T lam_HB = dphi/dx`, ZERO FD Jacobians) for both single-port and multi-port HB.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.active.circuit_cosim import (
    HarmonicBalanceSolver,
    MultiPortHarmonicBalanceSolver,
)
from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.curved_tet_p2 import (
    _norm_c9,
    _p2_geom_grad_shape,
    _ref_p2_tet_basis_and_curl,
)
from rfauto_helm.fem.materials import (
    EPS0_F_PER_M,
    MU0_H_PER_M,
    CausalHurayConductor,
    GradientRoughnessConductor,
    resolve_roughness_model,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_p3 import (
    _KEAST_11_PTS,
    _KEAST_11_WTS,
    _eval_p3_basis_and_curl,
    _norm_p3_t9,
    extract_tet_p3_skeleton_dofs,
)
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES
from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS, ETA0_OHM
from rfauto_helm.multiphysics.electro_thermal import (
    assemble_thermal_robin_bc_p1,
    assemble_thermal_tet_p1,
)
from rfauto_helm.radiation.huygens_ntff_3d import _lookup_huygens_tri_owners
from rfauto_helm.solver.adjoint import compute_s_sensitivities_audited
from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry


def _solve_transposed_nonconj(
    A: sparse.spmatrix | np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    """Solve non-conjugate transposed linear system `A^T x = rhs` (NEVER `A^H`)."""
    r_arr = np.asarray(rhs, dtype=np.complex128)
    if sparse.issparse(A):
        A_sp: sparse.spmatrix = A
        sol = spla.spsolve(A_sp.T.tocsc(), r_arr)
    else:
        sol = np.linalg.solve(np.asarray(A, dtype=np.complex128).T, r_arr)
    return np.asarray(sol, dtype=np.complex128)


# ============================================================================
# Link 1: Port Excitation & Observation Derivative Adjoint (dB/dtheta, dC/dtheta)
# ============================================================================


def compute_port_excitation_adjoint(
    A: sparse.spmatrix | np.ndarray,
    B: np.ndarray,
    C_obs: np.ndarray,
    X_fwd: np.ndarray,
    dA_dtheta: sparse.spmatrix | np.ndarray,
    *,
    dB_dtheta: np.ndarray | None = None,
    dC_dtheta: np.ndarray | None = None,
    dD_dtheta: np.ndarray | None = None,
    obs_scale: np.ndarray | complex | None = None,
    d_obs_scale_dtheta: np.ndarray | complex | None = None,
    symmetry_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute exact full-term `dS/dtheta` including `dB/dtheta`, `dC/dtheta`, `dD/dtheta`.

    Evaluates:
        `S(theta) = D(theta) + diag(obs_scale(theta)) @ (C_obs(theta)^T X(theta))`
    where `A(theta) X(theta) = B(theta)`, using strictly non-conjugate bilinear transpose `A^T`.
    Also computes `dS_without_port_terms` (omitting `dB`, `dC`, `dD`, `d_obs_scale`) so callers
    can audit the exact magnitude of port-derivative contributions.
    """
    full_res = compute_s_sensitivities_audited(
        A,
        B,
        C_obs,
        X_fwd,
        dA_dtheta,
        dB_dtheta=dB_dtheta,
        dC_dtheta=dC_dtheta,
        symmetry_tol=symmetry_tol,
    )
    omit_res = compute_s_sensitivities_audited(
        A,
        B,
        C_obs,
        X_fwd,
        dA_dtheta,
        dB_dtheta=None,
        dC_dtheta=None,
        Y_adj=full_res["Y_adj"],
        symmetry_tol=symmetry_tol,
    )

    C_mat = np.asarray(C_obs, dtype=np.complex128)
    X_mat = np.asarray(X_fwd, dtype=np.complex128)
    if C_mat.ndim == 1:
        C_mat = C_mat[:, np.newaxis]
    if X_mat.ndim == 1:
        X_mat = X_mat[:, np.newaxis]
    s_raw = C_mat.T @ X_mat

    dS_full = np.asarray(full_res["dS"], dtype=np.complex128).copy()
    dS_omit = np.asarray(omit_res["dS"], dtype=np.complex128).copy()

    if obs_scale is not None:
        sc = np.asarray(obs_scale, dtype=np.complex128)
        if sc.ndim == 0:
            dS_full = sc * dS_full
            dS_omit = sc * dS_omit
        else:
            dS_full = sc.ravel()[:, np.newaxis] * dS_full
            dS_omit = sc.ravel()[:, np.newaxis] * dS_omit

    if d_obs_scale_dtheta is not None:
        dsc = np.asarray(d_obs_scale_dtheta, dtype=np.complex128)
        if dsc.ndim == 0:
            dS_full = dS_full + dsc * s_raw
        else:
            dS_full = dS_full + dsc.ravel()[:, np.newaxis] * s_raw

    if dD_dtheta is not None:
        dS_full = dS_full + np.asarray(dD_dtheta, dtype=np.complex128).reshape(dS_full.shape)

    port_diff = float(np.linalg.norm(dS_full - dS_omit))
    full_norm = max(float(np.linalg.norm(dS_full)), 1e-30)
    return {
        "dS": dS_full,
        "dS_without_port_terms": dS_omit,
        "port_term_abs_diff": port_diff,
        "port_term_rel_diff": port_diff / full_norm,
        "is_reciprocal": bool(full_res["is_reciprocal"]),
        "rel_asymmetry": float(full_res["rel_asymmetry"]),
        "used_reciprocal_shortcut": bool(full_res["used_reciprocal_shortcut"]),
        "used_transposed_adjoint": bool(full_res["used_transposed_adjoint"]),
        "Y_adj": full_res["Y_adj"],
    }


# ============================================================================
# Link 2A: Curved Isoparametric 10-node P2 Geometry Adjoint
# ============================================================================


def assemble_curved_p2_shape_deriv_csr(
    verts10: np.ndarray,
    tets10: np.ndarray,
    d_verts10: np.ndarray | None = None,
    *,
    eps_tensor: float | complex | np.ndarray = 1.0,
    inv_mu_tensor: float | complex | np.ndarray = 1.0,
    d_eps_tensor: float | complex | np.ndarray | None = None,
    d_inv_mu_tensor: float | complex | np.ndarray | None = None,
    strict_positive_det: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, int]:
    """Assemble exact analytic `(dK/dtheta, dM/dtheta)` on curved 10-node `P2` tetrahedra.

    Uses exact 3x3 Jacobian calculus at all 11 Keast quadrature points:
    `d(J^{-1})/dtheta = -J^{-1} (dJ/dtheta) J^{-1}`, `d(|det J|)/dtheta = |det J| tr(J^{-1} dJ)`.
    Supports isotropic, diagonal anisotropic, and full 9-scalar non-reciprocal tensors.
    """
    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    n_t = int(t10.shape[0])
    dv10 = (
        np.zeros_like(v10)
        if d_verts10 is None
        else np.asarray(d_verts10, dtype=np.float64)
    )
    if dv10.shape != v10.shape:
        raise ValueError(f"d_verts10 shape {dv10.shape} != verts10 shape {v10.shape}")

    _, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(t10[:, :4])

    def _to_t33(val: float | complex | np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(val, dtype=np.complex128)
        if arr.ndim == 0:
            out = np.zeros((n_t, 3, 3), dtype=np.complex128)
            out[:, 0, 0] = arr
            out[:, 1, 1] = arr
            out[:, 2, 2] = arr
            return out
        if arr.ndim == 1 and arr.shape[0] == n_t:
            out = np.zeros((n_t, 3, 3), dtype=np.complex128)
            out[:, 0, 0] = arr
            out[:, 1, 1] = arr
            out[:, 2, 2] = arr
            return out
        if arr.shape == (n_t, 3):
            out = np.zeros((n_t, 3, 3), dtype=np.complex128)
            out[:, 0, 0] = arr[:, 0]
            out[:, 1, 1] = arr[:, 1]
            out[:, 2, 2] = arr[:, 2]
            return out
        return _norm_c9(arr, n_t, name).reshape(n_t, 3, 3)

    eps_33 = _to_t33(eps_tensor, "eps_tensor")
    imu_33 = _to_t33(inv_mu_tensor, "inv_mu_tensor")
    d_eps_33 = (
        _to_t33(d_eps_tensor, "d_eps_tensor")
        if d_eps_tensor is not None
        else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )
    d_imu_33 = (
        _to_t33(d_inv_mu_tensor, "d_inv_mu_tensor")
        if d_inv_mu_tensor is not None
        else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )

    dN = _p2_geom_grad_shape(_KEAST_11_PTS)
    ii, jj = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    dk_vals: list[np.ndarray] = []
    dm_vals: list[np.ndarray] = []

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]
        dcoords = dv10[nd]
        e1 = coords[1] - coords[0]
        e2 = coords[2] - coords[0]
        e3 = coords[3] - coords[0]
        det_lin = float(np.dot(e1, np.cross(e2, e3)))
        phi_hat, curl_hat = _ref_p2_tet_basis_and_curl(_KEAST_11_PTS, nd[:4], elem_signs[e])

        imu_e = imu_33[e]
        eps_e = eps_33[e]
        dimu_e = d_imu_33[e]
        deps_e = d_eps_33[e]
        has_dimu = bool(np.any(dimu_e != 0.0))
        has_deps = bool(np.any(deps_e != 0.0))

        dK_loc = np.zeros((20, 20), dtype=np.complex128)
        dM_loc = np.zeros((20, 20), dtype=np.complex128)
        for q in range(len(_KEAST_11_WTS)):
            J = coords.T @ dN[q]
            dJ = dcoords.T @ dN[q]
            det_j = float(np.linalg.det(J))
            abs_det = abs(det_j)
            if abs_det <= 1e-30 or det_j * det_lin <= 0.0:
                raise ValueError(f"Inverted or degenerate curved tet {e} (det J={det_j})")
            if strict_positive_det and det_j <= 0.0:
                raise ValueError(f"Negative det J={det_j} in curved tet {e}")

            J_inv = np.linalg.inv(J)
            tr_ji_dj = float(np.trace(J_inv @ dJ))
            dJ_inv = -(J_inv @ dJ @ J_inv)

            wq = float(_KEAST_11_WTS[q]) * (abs_det / 6.0)
            dwq = wq * tr_ji_dj

            phi_p = phi_hat[:, q, :] @ J_inv
            dphi_p = phi_hat[:, q, :] @ dJ_inv
            curl_p = (curl_hat[:, q, :] @ J.T) / det_j
            dcurl_p = (curl_hat[:, q, :] @ dJ.T) / det_j - tr_ji_dj * curl_p

            # Strictly non-conjugate bilinear differentiation (zero conjugation)
            dK_loc += (
                dwq * (curl_p @ imu_e @ curl_p.T)
                + wq * (dcurl_p @ imu_e @ curl_p.T + curl_p @ imu_e @ dcurl_p.T)
            )
            if has_dimu:
                dK_loc += wq * (curl_p @ dimu_e @ curl_p.T)

            dM_loc += (
                dwq * (phi_p @ eps_e @ phi_p.T)
                + wq * (dphi_p @ eps_e @ phi_p.T + phi_p @ eps_e @ dphi_p.T)
            )
            if has_deps:
                dM_loc += wq * (phi_p @ deps_e @ phi_p.T)

        gd = elem_dofs[e]
        rows.append(gd[ii_f])
        cols.append(gd[jj_f])
        dk_vals.append(dK_loc.ravel())
        dm_vals.append(dM_loc.ravel())

    r_all = np.concatenate(rows)
    c_all = np.concatenate(cols)
    dK = sparse.csr_matrix(
        (np.concatenate(dk_vals), (r_all, c_all)), shape=(n_dofs, n_dofs), dtype=np.complex128
    )
    dM = sparse.csr_matrix(
        (np.concatenate(dm_vals), (r_all, c_all)), shape=(n_dofs, n_dofs), dtype=np.complex128
    )
    dK.sum_duplicates()
    dM.sum_duplicates()
    return dK, dM, elem_dofs, elem_signs, n_dofs


def compute_curved_p2_adjoint(
    verts10: np.ndarray,
    tets10: np.ndarray,
    k0: float,
    free_dofs: np.ndarray,
    A_free: sparse.spmatrix | np.ndarray,
    B_free: np.ndarray,
    C_free: np.ndarray,
    X_free: np.ndarray,
    *,
    d_verts10: np.ndarray | None = None,
    eps_tensor: float | complex | np.ndarray = 1.0,
    inv_mu_tensor: float | complex | np.ndarray = 1.0,
    d_eps_tensor: float | complex | np.ndarray | None = None,
    d_inv_mu_tensor: float | complex | np.ndarray | None = None,
    dA_extra_free: sparse.spmatrix | np.ndarray | None = None,
    dB_free: np.ndarray | None = None,
    dC_free: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact non-conjugate adjoint `dS/dtheta` on a curved 10-node `P2` FEM system."""
    dK_full, dM_full, _, _, _ = assemble_curved_p2_shape_deriv_csr(
        verts10,
        tets10,
        d_verts10,
        eps_tensor=eps_tensor,
        inv_mu_tensor=inv_mu_tensor,
        d_eps_tensor=d_eps_tensor,
        d_inv_mu_tensor=d_inv_mu_tensor,
    )
    fd = np.asarray(free_dofs, dtype=np.int64).ravel()
    dA_full = (dK_full - (float(k0) ** 2) * dM_full).tocsr()
    dA_free = dA_full[fd, :][:, fd].tocsr()
    if dA_extra_free is not None:
        dA_free = (dA_free + dA_extra_free).tocsr()
    res = compute_s_sensitivities_audited(
        A_free,
        B_free,
        C_free,
        X_free,
        dA_free,
        dB_dtheta=dB_free,
        dC_dtheta=dC_free,
    )
    res["dA_free"] = dA_free
    return res


# ============================================================================
# Link 2B: Statically Condensed p=3 H(curl) Unsymmetric Schur Adjoint
# ============================================================================


def _eval_p3_basis_and_curl_deriv(
    bary: np.ndarray,
    grad_l: np.ndarray,
    d_grad_l: np.ndarray,
    nodes: np.ndarray,
    signs_edge: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact `(phi, curl_p, d_phi, d_curl_p)` for 44-DOF `p=3` H(curl) tet basis."""
    phi, curl_p = _eval_p3_basis_and_curl(bary, grad_l, nodes, signs_edge)
    # phi is strictly linear in grad_l -> d_phi = phi(d_grad_l)!
    d_phi, _ = _eval_p3_basis_and_curl(bary, d_grad_l, nodes, signs_edge)

    n_q = int(bary.shape[0])
    n_skel = 38
    n_loc = 44
    d_curl = np.zeros((n_loc, n_q, 3), dtype=np.float64)

    def _dcross(a: np.ndarray, da: np.ndarray, b: np.ndarray, db: np.ndarray) -> np.ndarray:
        return np.cross(da, b) + np.cross(a, db)

    # 1. Edge modes (order-1 Whitney has non-zero curl; order-2/3 gradient bubbles have zero curl)
    for loc, (a, b) in enumerate(LOCAL_EDGES):
        s = float(signs_edge[loc])
        d_curl[loc] = 2.0 * s * _dcross(grad_l[a], d_grad_l[a], grad_l[b], d_grad_l[b])

    # 2. Face modes
    for fl, (a, b, c) in enumerate(LOCAL_FACES):
        i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nodes[k]))
        l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
        g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
        dg0, dg1, dg2 = d_grad_l[i0], d_grad_l[i1], d_grad_l[i2]
        t1 = l1 * g2 - l2 * g1
        dt1 = l1 * dg2 - l2 * dg1
        t2 = l2 * g0 - l0 * g2
        dt2 = l2 * dg0 - l0 * dg2
        dg12 = _dcross(g1, dg1, g2, dg2)
        dg20 = _dcross(g2, dg2, g0, dg0)

        idx2 = 18 + 2 * fl
        d_curl[idx2] = _dcross(g0, dg0, t1, dt1) + 2.0 * l0 * dg12
        d_curl[idx2 + 1] = _dcross(g1, dg1, t2, dt2) + 2.0 * l1 * dg20

        idx3 = 26 + 3 * fl
        d_curl[idx3 + 1] = 2.0 * l0 * _dcross(g0, dg0, t1, dt1) + 2.0 * (l0 * l0) * dg12
        d_curl[idx3 + 2] = 2.0 * l1 * _dcross(g1, dg1, t2, dt2) + 2.0 * (l1 * l1) * dg20

    # 3. 6 interior bubbles
    l0, l1, l2, l3 = bary[:, 0:1], bary[:, 1:2], bary[:, 2:3], bary[:, 3:4]
    g0, g1, g2, g3 = grad_l[0], grad_l[1], grad_l[2], grad_l[3]
    dg0, dg1, dg2, dg3 = d_grad_l[0], d_grad_l[1], d_grad_l[2], d_grad_l[3]
    bub_specs = [
        (
            g0,
            dg0,
            l2 * l3 * g1 + l1 * l3 * g2 + l1 * l2 * g3,
            l2 * l3 * dg1 + l1 * l3 * dg2 + l1 * l2 * dg3,
        ),
        (
            g1,
            dg1,
            l2 * l3 * g0 + l0 * l3 * g2 + l0 * l2 * g3,
            l2 * l3 * dg0 + l0 * l3 * dg2 + l0 * l2 * dg3,
        ),
        (
            g2,
            dg2,
            l1 * l3 * g0 + l0 * l3 * g1 + l0 * l1 * g3,
            l1 * l3 * dg0 + l0 * l3 * dg1 + l0 * l1 * dg3,
        ),
        (
            g3,
            dg3,
            l1 * l2 * g0 + l0 * l2 * g1 + l0 * l1 * g2,
            l1 * l2 * dg0 + l0 * l2 * dg1 + l0 * l1 * dg2,
        ),
    ]
    for bi, (vec, dvec, gscal, dgscal) in enumerate(bub_specs):
        d_curl[n_skel + bi] = _dcross(gscal, dgscal, vec, dvec)

    g_prod = l1 * l2 * l3 * g0 + l0 * l2 * l3 * g1 + l0 * l1 * l3 * g2 + l0 * l1 * l2 * g3
    dg_prod = l1 * l2 * l3 * dg0 + l0 * l2 * l3 * dg1 + l0 * l1 * l3 * dg2 + l0 * l1 * l2 * dg3
    d_curl[n_skel + 4] = _dcross(g_prod, dg_prod, g0 - g1, dg0 - dg1)
    d_curl[n_skel + 5] = _dcross(g_prod, dg_prod, g1 - g2, dg1 - dg2)
    return phi, curl_p, d_phi, d_curl


def assemble_p3_condensed_deriv_csr(
    vertices: np.ndarray,
    tets: np.ndarray,
    k0: float,
    *,
    eps_tensor: float | complex | np.ndarray = 1.0,
    inv_mu_tensor: float | complex | np.ndarray = 1.0,
    d_vertices: np.ndarray | None = None,
    d_eps_tensor: float | complex | np.ndarray | None = None,
    d_inv_mu_tensor: float | complex | np.ndarray | None = None,
) -> sparse.csr_matrix:
    """Assemble exact analytic derivative `dA_condensed / dtheta` for statically condensed `p=3`.

    Differentiates the exact unsymmetric element Schur complement:
        `dA_cond = dA_ee - dA_ei A_ii^{-1} A_ie`
        `          + A_ei A_ii^{-1} dA_ii A_ii^{-1} A_ie - A_ei A_ii^{-1} dA_ie`
    without assuming symmetry `A_ei = A_ie^T` (exact for non-reciprocal Polder ferrite!).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    dverts = (
        np.zeros_like(verts)
        if d_vertices is None
        else np.asarray(d_vertices, dtype=np.float64)
    )
    if dverts.shape != verts.shape:
        raise ValueError(f"d_vertices shape {dverts.shape} != vertices shape {verts.shape}")

    _, _, elem_dofs, elem_signs, n_skel = extract_tet_p3_skeleton_dofs(tets_a)

    def _to_t33(val: float | complex | np.ndarray, name: str) -> np.ndarray:
        arr = np.asarray(val, dtype=np.complex128)
        if arr.ndim == 0:
            out = np.zeros((n_t, 3, 3), dtype=np.complex128)
            out[:, 0, 0] = arr
            out[:, 1, 1] = arr
            out[:, 2, 2] = arr
            return out
        if arr.ndim == 1 and arr.shape[0] == n_t:
            out = np.zeros((n_t, 3, 3), dtype=np.complex128)
            out[:, 0, 0] = arr
            out[:, 1, 1] = arr
            out[:, 2, 2] = arr
            return out
        return _norm_p3_t9(arr, n_t, name).reshape(n_t, 3, 3)

    eps_33 = _to_t33(eps_tensor, "eps_tensor")
    imu_33 = _to_t33(inv_mu_tensor, "inv_mu_tensor")
    d_eps_33 = (
        _to_t33(d_eps_tensor, "d_eps_tensor")
        if d_eps_tensor is not None
        else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )
    d_imu_33 = (
        _to_t33(d_inv_mu_tensor, "d_inv_mu_tensor")
        if d_inv_mu_tensor is not None
        else np.zeros((n_t, 3, 3), dtype=np.complex128)
    )

    k0_sq = float(k0) ** 2
    ii, jj = np.meshgrid(np.arange(38), np.arange(38), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    for e in range(n_t):
        nd = tets_a[e]
        vs = verts[nd]
        dvs = dverts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        dmat = np.zeros((4, 4), dtype=np.float64)
        dmat[:, 1:] = dvs

        mat_inv = np.linalg.inv(mat)
        vol = abs(float(np.linalg.det(mat))) / 6.0
        tr_m = float(np.trace(mat_inv @ dmat))
        dvol = vol * tr_m
        dmat_inv = -(mat_inv @ dmat @ mat_inv)

        grad_l = mat_inv[1:, :].T
        d_grad_l = dmat_inv[1:, :].T
        phi, curl_p, d_phi, d_curl = _eval_p3_basis_and_curl_deriv(
            _KEAST_11_PTS, grad_l, d_grad_l, nd, elem_signs[e]
        )

        wq = _KEAST_11_WTS * vol
        dwq = _KEAST_11_WTS * dvol
        imu_e = imu_33[e]
        eps_e = eps_33[e]
        dimu_e = d_imu_33[e]
        deps_e = d_eps_33[e]

        K_loc = np.einsum("q,ab,iqa,jqb->ij", wq, imu_e, curl_p, curl_p, optimize=True)
        M_loc = np.einsum("q,ab,iqa,jqb->ij", wq, eps_e, phi, phi, optimize=True)
        A_loc = K_loc - k0_sq * M_loc

        dK_loc = (
            np.einsum("q,ab,iqa,jqb->ij", dwq, imu_e, curl_p, curl_p, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, imu_e, d_curl, curl_p, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, imu_e, curl_p, d_curl, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, dimu_e, curl_p, curl_p, optimize=True)
        )
        dM_loc = (
            np.einsum("q,ab,iqa,jqb->ij", dwq, eps_e, phi, phi, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, eps_e, d_phi, phi, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, eps_e, phi, d_phi, optimize=True)
            + np.einsum("q,ab,iqa,jqb->ij", wq, deps_e, phi, phi, optimize=True)
        )
        dA_loc = dK_loc - k0_sq * dM_loc

        A_ei = A_loc[:38, 38:]
        A_ie = A_loc[38:, :38]
        A_ii = A_loc[38:, 38:]
        dA_ee = dA_loc[:38, :38]
        dA_ei = dA_loc[:38, 38:]
        dA_ie = dA_loc[38:, :38]
        dA_ii = dA_loc[38:, 38:]

        try:
            A_ii_inv = np.linalg.inv(A_ii)
        except np.linalg.LinAlgError:
            A_ii_inv = np.linalg.pinv(A_ii, rcond=1e-12)

        L_ei = A_ei @ A_ii_inv
        R_ie = A_ii_inv @ A_ie
        dA_cc = dA_ee - (dA_ei @ R_ie) + (L_ei @ dA_ii @ R_ie) - (L_ei @ dA_ie)

        gd = elem_dofs[e]
        rows.append(gd[ii_f])
        cols.append(gd[jj_f])
        vals.append(dA_cc.ravel())

    dA_glob = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_skel, n_skel),
        dtype=np.complex128,
    )
    dA_glob.sum_duplicates()
    return dA_glob


def compute_p3_condensed_adjoint(
    vertices: np.ndarray,
    tets: np.ndarray,
    k0: float,
    free_dofs: np.ndarray,
    A_free: sparse.spmatrix | np.ndarray,
    B_free: np.ndarray,
    C_free: np.ndarray,
    X_free: np.ndarray,
    *,
    eps_tensor: float | complex | np.ndarray = 1.0,
    inv_mu_tensor: float | complex | np.ndarray = 1.0,
    d_vertices: np.ndarray | None = None,
    d_eps_tensor: float | complex | np.ndarray | None = None,
    d_inv_mu_tensor: float | complex | np.ndarray | None = None,
    dA_extra_free: sparse.spmatrix | np.ndarray | None = None,
    dB_free: np.ndarray | None = None,
    dC_free: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact non-conjugate adjoint `dS/dtheta` on a statically condensed `p=3` system."""
    dA_full = assemble_p3_condensed_deriv_csr(
        vertices,
        tets,
        k0,
        eps_tensor=eps_tensor,
        inv_mu_tensor=inv_mu_tensor,
        d_vertices=d_vertices,
        d_eps_tensor=d_eps_tensor,
        d_inv_mu_tensor=d_inv_mu_tensor,
    )
    fd = np.asarray(free_dofs, dtype=np.int64).ravel()
    dA_free = dA_full[fd, :][:, fd].tocsr()
    if dA_extra_free is not None:
        dA_free = (dA_free + dA_extra_free).tocsr()
    res = compute_s_sensitivities_audited(
        A_free,
        B_free,
        C_free,
        X_free,
        dA_free,
        dB_dtheta=dB_free,
        dC_dtheta=dC_free,
    )
    res["dA_free"] = dA_free
    return res


# ============================================================================
# Link 3: SIBC Conductor Surface-Impedance Adjoint (dS/dsigma, dS/dRq, dS/dr_h)
# ============================================================================


def eval_gradient_sibc_coeff_and_deriv(
    model: GradientRoughnessConductor,
    freq_hz: float,
    param: Literal["sigma_s_per_m", "rq_m"],
) -> tuple[complex, complex]:
    """Exact forward-mode analytic tangent `(c_sibc, dc_sibc/dparam)` for Gradient roughness."""
    f = max(float(freq_hz), 1.0)
    sig0 = float(model.sigma_s_per_m)
    rq = float(model.rq_m)
    if sig0 <= 0.0 or rq < 0.0:
        raise ValueError("GradientRoughnessConductor requires sigma_s_per_m > 0 and rq_m >= 0")

    d_sig_flag = 1.0 if param == "sigma_s_per_m" else 0.0
    d_rq_flag = 1.0 if param == "rq_m" else 0.0

    omega = 2.0 * math.pi * f
    jwmu = complex(0.0, omega * MU0_H_PER_M)
    jweps = complex(0.0, omega * EPS0_F_PER_M)
    adm_bulk = complex(sig0, 0.0) + jweps
    z_smooth = cmath.sqrt(jwmu / adm_bulk)
    if z_smooth.real < 0.0:
        z_smooth = -z_smooth
    # d(sqrt(jwmu / adm)) / d(sig0) = -0.5 * z_smooth / adm_bulk
    dz_smooth = (-0.5 * z_smooth / adm_bulk) * d_sig_flag

    if rq <= 1e-15:
        z_s = z_smooth
        dz_s = dz_smooth
    else:
        half_l = 3.5 * rq
        dhalf_l = 3.5 * d_rq_flag
        n_lay = max(int(model.n_layers), 16)
        dx = (2.0 * half_l) / float(n_lay)
        ddx = (2.0 * dhalf_l) / float(n_lay)
        inv_s2 = 1.0 / math.sqrt(2.0)

        z_cur = z_smooth
        dz_cur = dz_smooth
        for k in range(n_lay):
            # Normalized coordinate u_k is strictly independent of rq!
            u_k = (-3.5 + (k + 0.5) * (7.0 / float(n_lay))) * inv_s2
            erfc_u = math.erfc(u_k)
            sig_k = 0.5 * sig0 * erfc_u
            dsig_k = 0.5 * erfc_u * d_sig_flag
            adm_k = complex(sig_k, 0.0) + jweps
            gam_k = cmath.sqrt(jwmu * adm_k)
            if gam_k.real < 0.0:
                gam_k = -gam_k
            dgam_k = (0.5 * gam_k / adm_k) * dsig_k

            eta_k = cmath.sqrt(jwmu / adm_k)
            if eta_k.real < 0.0:
                eta_k = -eta_k
            deta_k = (-0.5 * eta_k / adm_k) * dsig_k

            arg = gam_k * dx
            darg = dgam_k * dx + gam_k * ddx
            if arg.real > 25.0:
                th = complex(1.0, 0.0)
                dth = complex(0.0, 0.0)
            else:
                th = cmath.tanh(arg)
                dth = (1.0 - th * th) * darg

            num = eta_k * (z_cur + eta_k * th)
            dnum = deta_k * (z_cur + eta_k * th) + eta_k * (
                dz_cur + deta_k * th + eta_k * dth
            )
            den = eta_k + z_cur * th
            dden = deta_k + dz_cur * th + z_cur * dth
            z_cur = num / den
            dz_cur = (dnum * den - num * dden) / (den * den)

        z_s = z_cur
        dz_s = dz_cur

    if model.thickness_m is not None and model.thickness_m > 0.0:
        t_m = float(model.thickness_m)
        delta = model.skin_depth_m(f)
        ddelta = (-0.5 * delta / sig0) * d_sig_flag
        arg_t = complex(1.0, 1.0) * (t_m / max(delta, 1e-30))
        darg_t = complex(1.0, 1.0) * (-t_m * ddelta / max(delta * delta, 1e-60))
        if arg_t.real < 20.0:
            sh = cmath.sinh(arg_t)
            ch = cmath.cosh(arg_t)
            coth_t = ch / sh
            dcoth_t = -(1.0 / (sh * sh)) * darg_t
            dz_s = dz_s * coth_t + z_s * dcoth_t
            z_s = z_s * coth_t

    if model.double_sided:
        z_s = 0.5 * z_s
        dz_s = 0.5 * dz_s

    c_val = (1j * omega * MU0_H_PER_M) / z_s
    dc_val = -(c_val / z_s) * dz_s
    return complex(c_val), complex(dc_val)


def eval_sibc_coeff_and_deriv(
    conductor_model: Any,
    freq_hz: float,
    param: str,
) -> tuple[complex, complex]:
    """Evaluate `(c_sibc, dc_sibc/dparam)` analytically for Gradient/Huray/Leontovich models."""
    cond = resolve_roughness_model(conductor_model)
    if cond is None:
        raise ValueError("conductor_model cannot be None")
    f = max(float(freq_hz), 1.0)
    omega = 2.0 * math.pi * f

    if isinstance(cond, GradientRoughnessConductor) and param in ("sigma_s_per_m", "rq_m"):
        return eval_gradient_sibc_coeff_and_deriv(
            cond,
            f,
            "sigma_s_per_m" if param == "sigma_s_per_m" else "rq_m",
        )

    if isinstance(cond, CausalHurayConductor):
        sig = max(float(cond.sigma_s_per_m), 1.0)
        a = float(cond.huray_radius_m)
        n_sp = float(cond.huray_n_spheres)
        a_tile = float(cond.huray_tile_area_m2)
        delta = cond.skin_depth_m(f)
        rs = 1.0 / (sig * delta)
        z_s = complex(rs, rs)
        if param == "sigma_s_per_m":
            ddelta = -0.5 * delta / sig
            dz_s = -0.5 * z_s / sig
            da = 0.0
        elif param == "huray_radius_m":
            ddelta = 0.0
            dz_s = 0.0j
            da = 1.0
        else:
            raise ValueError(f"Unsupported CausalHurayConductor parameter {param!r}")

        if cond.thickness_m is not None and cond.thickness_m > 0.0:
            t_m = float(cond.thickness_m)
            arg_t = complex(1.0, 1.0) * (t_m / max(delta, 1e-30))
            darg_t = complex(1.0, 1.0) * (-t_m * ddelta / max(delta * delta, 1e-60))
            if arg_t.real < 20.0:
                sh = cmath.sinh(arg_t)
                ch = cmath.cosh(arg_t)
                coth_t = ch / sh
                dcoth_t = -(1.0 / (sh * sh)) * darg_t
                dz_s = dz_s * coth_t + z_s * dcoth_t
                z_s = z_s * coth_t

        if a > 0.0 and n_sp > 0.0 and a_tile > 0.0:
            area_ratio = (n_sp * 4.0 * math.pi * a * a) / max(a_tile, 1e-30)
            d_area_ratio = ((n_sp * 8.0 * math.pi * a) / max(a_tile, 1e-30)) * da
            u = delta / max(2.0 * a, 1e-30)
            du = (ddelta * (2.0 * a) - delta * (2.0 * da)) / max(4.0 * a * a, 1e-60)
            denom = 1.0 + complex(1.0, 1.0) * u
            ddenom = complex(1.0, 1.0) * du
            k_huray = 1.0 + 1.5 * area_ratio / denom
            dk_huray = 1.5 * (d_area_ratio * denom - area_ratio * ddenom) / (denom * denom)
            dz_s = dz_s * k_huray + z_s * dk_huray
            z_s = z_s * k_huray

        if cond.double_sided:
            z_s = 0.5 * z_s
            dz_s = 0.5 * dz_s

        c_val = (1j * omega * MU0_H_PER_M) / z_s
        dc_val = -(c_val / z_s) * dz_s
        return complex(c_val), complex(dc_val)

    # Smooth LeontovichSIBC analytic derivative for sigma_s_per_m
    if param == "sigma_s_per_m":
        c_val = complex(cond.eval_sibc_coeff(f))
        sig_attr = getattr(cond, "_model", cond)
        sig_v = float(getattr(sig_attr, "sigma_s_per_m", 5.8e7))
        return c_val, complex(0.5 * c_val / sig_v)
    raise ValueError(f"Unsupported conductor parameter {param!r} for {type(cond).__name__}")


def compute_sibc_conductor_adjoint(
    A_free: sparse.spmatrix | np.ndarray,
    M_sibc_free: sparse.spmatrix | np.ndarray,
    B_free: np.ndarray,
    C_free: np.ndarray,
    X_free: np.ndarray,
    conductor_model: Any,
    freq_hz: float,
    param: str,
    *,
    obs_scale: np.ndarray | complex | None = None,
) -> dict[str, Any]:
    """Compute non-conjugate SIBC adjoint `dS/dparam` (sigma, rq_m, or huray_radius_m)."""
    c_val, dc_val = eval_sibc_coeff_and_deriv(conductor_model, freq_hz, param)
    dA_free = dc_val * M_sibc_free
    res = compute_s_sensitivities_audited(A_free, B_free, C_free, X_free, dA_free)
    dS = np.asarray(res["dS"], dtype=np.complex128)
    if obs_scale is not None:
        sc = np.asarray(obs_scale, dtype=np.complex128)
        dS = (sc * dS) if sc.ndim == 0 else (sc.ravel()[:, np.newaxis] * dS)
    res["dS"] = dS
    res["c_sibc"] = c_val
    res["dc_sibc_dparam"] = dc_val
    res["param"] = param
    return res


# ============================================================================
# Link 4: Far-Field Radiation Intensity & Directivity Adjoint (Huygens NTFF)
# ============================================================================


def assemble_huygens_farfield_operators_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    inv_mu_diag: np.ndarray,
    free_dofs: np.ndarray,
    huygens_tris: np.ndarray,
    freq_hz: float,
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
    *,
    quadrature_order: int = 7,
    outward_center: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build exact linear Huygens NTFF matrices `(L_theta, L_phi)` mapping `X_free -> (E_th, E_ph)`.

    Uses the exact same 7-pt Dunavant `p=2` extraction & far-field radiation integral as
    `extract_huygens_currents_p2` + `evaluate_huygens_farfield` (zero approximation!).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    ht = np.asarray(huygens_tris, dtype=np.int64)
    imu_a = np.asarray(inv_mu_diag, dtype=np.complex128)
    fd = np.asarray(free_dofs, dtype=np.int64).ravel()
    th = np.asarray(theta_rad, dtype=np.float64).ravel()
    ph = np.asarray(phi_rad, dtype=np.float64).ravel()

    n_free = int(fd.size)
    n_ang = int(th.size)
    n_dofs_full = int(np.max(elem_dofs)) + 1 if elem_dofs.size > 0 else n_free
    full_to_free = np.full(n_dofs_full, -1, dtype=np.int64)
    full_to_free[fd] = np.arange(n_free, dtype=np.int64)

    if quadrature_order == 7:
        q_pts = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
        q_wts = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    elif quadrature_order == 1:
        q_pts = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        q_wts = np.array([1.0], dtype=np.float64)
    else:
        raise ValueError(f"quadrature_order must be 7 or 1, got {quadrature_order}")
    n_q = int(q_wts.size)

    omega = 2.0 * np.pi * float(freq_hz)
    k0 = omega / C0_M_PER_S
    h_pref = -1.0 / (1j * omega * MU0_H_PER_M)
    ff_pref = -1j * k0 / (4.0 * np.pi)

    ct, st = np.cos(th), np.sin(th)
    cp, sp = np.cos(ph), np.sin(ph)
    r_hat = np.column_stack([st * cp, st * sp, ct])  # (n_ang, 3)
    th_hat = np.column_stack([ct * cp, ct * sp, -st])
    ph_hat = np.column_stack([-sp, cp, np.zeros_like(cp)])

    owners = _lookup_huygens_tri_owners(tets_a, ht)
    box_cen = (
        np.asarray(outward_center, dtype=np.float64).ravel()
        if outward_center is not None
        else verts[ht].mean(axis=(0, 1))
    )

    L_th = np.zeros((n_ang, n_free), dtype=np.complex128)
    L_ph = np.zeros((n_ang, n_free), dtype=np.complex128)

    for ti in range(ht.shape[0]):
        e_own = int(owners[ti])
        if e_own < 0:
            continue
        tri = ht[ti]
        nd = tets_a[e_own]
        vs = verts[nd]
        gset = {int(tri[0]), int(tri[1]), int(tri[2])}
        f_loc = [k for k in range(4) if int(nd[k]) in gset]
        if len(f_loc) != 3:
            continue
        p0, p1, p2 = vs[f_loc[0]], vs[f_loc[1]], vs[f_loc[2]]
        cen = (p0 + p1 + p2) / 3.0
        nv = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nv))
        if nl <= 1e-24:
            continue
        unit_n = nv / nl
        if float(np.dot(unit_n, cen - box_cen)) < 0.0:
            unit_n = -unit_n
        tri_area = 0.5 * nl

        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        grad_l = np.linalg.inv(mat)[1:, :].T

        bary = np.zeros((n_q, 4), dtype=np.float64)
        bary[:, f_loc[0]] = q_pts[:, 0]
        bary[:, f_loc[1]] = q_pts[:, 1]
        bary[:, f_loc[2]] = q_pts[:, 2]

        # Build (20, n_q, 3) physical basis E and curl E on this face
        phi_e = np.zeros((20, n_q, 3), dtype=np.float64)
        curl_e = np.zeros((20, n_q, 3), dtype=np.float64)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            s = float(elem_signs[e_own, loc])
            phi_e[loc] = s * (bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a])
            curl_e[loc] = (2.0 * s) * np.cross(grad_l[a], grad_l[b])[np.newaxis, :]
            i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
            phi_e[6 + loc] = bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
            l0 = bary[:, i0 : i0 + 1]
            l1 = bary[:, i1 : i1 + 1]
            l2 = bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            t1 = l1 * g2 - l2 * g1
            t2 = l2 * g0 - l0 * g2
            phi_e[12 + 2 * fl] = l0 * t1
            phi_e[12 + 2 * fl + 1] = l1 * t2
            g12 = np.cross(g1, g2)[np.newaxis, :]
            g20 = np.cross(g2, g0)[np.newaxis, :]
            curl_e[12 + 2 * fl] = np.cross(g0, t1) + 2.0 * l0 * g12
            curl_e[12 + 2 * fl + 1] = np.cross(g1, t2) + 2.0 * l1 * g20

        imu_e = imu_a[e_own]
        h_basis = h_pref * (curl_e * imu_e)  # (20, n_q, 3) complex128
        # Equivalent currents per DOF: J_s = n x H_tan = n x H, M_s = -n x E_tan = -n x E
        n_bcast = unit_n[np.newaxis, np.newaxis, :]
        J_basis = np.cross(n_bcast, h_basis)  # (20, n_q, 3)
        M_basis = -np.cross(n_bcast, phi_e)  # (20, n_q, 3)

        pos_q = q_pts[:, 0:1] * p0 + q_pts[:, 1:2] * p1 + q_pts[:, 2:3] * p2  # (n_q, 3)
        w_q = q_wts * tri_area  # (n_q,)
        phase_aq = np.exp(1j * k0 * (r_hat @ pos_q.T)) * w_q[np.newaxis, :]  # (n_ang, n_q)

        # Contract quadrature points -> (n_ang, 20, 3)
        N_loc = np.einsum("aq,dqc->adc", phase_aq, J_basis, optimize=True)
        L_loc = np.einsum("aq,dqc->adc", phase_aq, M_basis, optimize=True)

        eth_loc = ff_pref * (
            np.einsum("ac,adc->ad", ph_hat, L_loc, optimize=True)
            + ETA0_OHM * np.einsum("ac,adc->ad", th_hat, N_loc, optimize=True)
        )
        eph_loc = ff_pref * (
            -np.einsum("ac,adc->ad", th_hat, L_loc, optimize=True)
            + ETA0_OHM * np.einsum("ac,adc->ad", ph_hat, N_loc, optimize=True)
        )

        gd = elem_dofs[e_own]
        f_idx = full_to_free[gd]
        keep = f_idx >= 0
        if np.any(keep):
            L_th[:, f_idx[keep]] += eth_loc[:, keep]
            L_ph[:, f_idx[keep]] += eph_loc[:, keep]

    return {
        "L_theta": L_th,
        "L_phi": L_ph,
        "theta_rad": th,
        "phi_rad": ph,
    }


def compute_farfield_directivity_adjoint(
    A_free: sparse.spmatrix | np.ndarray,
    X_free: np.ndarray,
    dA_free: sparse.spmatrix | np.ndarray,
    L_theta: np.ndarray,
    L_phi: np.ndarray,
    solid_angle_weights: np.ndarray,
    target_angle_idx: int,
    *,
    dB_free: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact non-conjugate adjoint for far-field radiation intensity & directivity.

    Uses exact holomorphic Wirtinger gradient `g_X = dJ/dX` (with `X^*` fixed), solves ONE
    non-conjugate transposed system `A^T lam = g_X` (NEVER `A^H`), and contracts via
    `dJ/dtheta = 2 * Re(bilin_dot(lam, dB - dA X))`.
    """
    x_vec = np.asarray(X_free, dtype=np.complex128).ravel()
    L_th = np.asarray(L_theta, dtype=np.complex128)
    L_ph = np.asarray(L_phi, dtype=np.complex128)
    w_om = np.asarray(solid_angle_weights, dtype=np.float64).ravel()
    idx0 = int(target_angle_idx)

    e_th = L_th @ x_vec
    e_ph = L_ph @ x_vec
    u_all = (np.abs(e_th) ** 2 + np.abs(e_ph) ** 2) / (2.0 * ETA0_OHM)
    u0 = float(u_all[idx0])
    p_rad = float(np.sum(w_om * u_all))
    d_lin = (4.0 * np.pi * u0) / max(p_rad, 1e-30)
    d_dbi = float(10.0 * np.log10(max(d_lin, 1e-30)))

    # Holomorphic Wirtinger gradients (strictly non-conjugate L^T, conjugating only scalar E_ff!)
    inv_2eta = 1.0 / (2.0 * ETA0_OHM)
    g_u0 = inv_2eta * (np.conj(e_th[idx0]) * L_th[idx0, :] + np.conj(e_ph[idx0]) * L_ph[idx0, :])
    g_prad = inv_2eta * (
        L_th.T @ (w_om * np.conj(e_th)) + L_ph.T @ (w_om * np.conj(e_ph))
    )
    g_dlin = (4.0 * np.pi / max(p_rad, 1e-30)) * g_u0 - (d_lin / max(p_rad, 1e-30)) * g_prad

    # Solve non-conjugate transposed adjoint systems A^T lam = g (batched 2 RHS)
    is_sym, rel_asym = check_complex_symmetry(A_free)
    rhs_pair = np.column_stack([g_u0, g_dlin])
    lam_pair = _solve_transposed_nonconj(A_free, rhs_pair)
    lam_u0 = lam_pair[:, 0]
    lam_dlin = lam_pair[:, 1]

    res_deriv = -(dA_free @ x_vec)
    if dB_free is not None:
        res_deriv = res_deriv + np.asarray(dB_free, dtype=np.complex128).ravel()

    du0_dtheta = float(2.0 * np.real(bilin_dot(lam_u0, res_deriv)))
    ddlin_dtheta = float(2.0 * np.real(bilin_dot(lam_dlin, res_deriv)))
    ddbi_dtheta = float((10.0 / (math.log(10.0) * max(d_lin, 1e-30))) * ddlin_dtheta)

    return {
        "u_target": u0,
        "p_rad_ff": p_rad,
        "directivity_linear": d_lin,
        "directivity_dbi": d_dbi,
        "d_u_target_dtheta": du0_dtheta,
        "d_directivity_linear_dtheta": ddlin_dtheta,
        "d_directivity_dbi_dtheta": ddbi_dtheta,
        "is_reciprocal": bool(is_sym),
        "rel_asymmetry": float(rel_asym),
        "used_transposed_adjoint": True,
    }


# ============================================================================
# Link 5: Steady-State Electro-Thermal Coupled Adjoint
# ============================================================================


def _build_p2_tet_loss_matrices(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    freq_hz: float,
    *,
    field_power_scale: float = 1.0,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build 20x20 real symmetric element dielectric-loss matrices `W_e` (`P_e = X_e^H W_e X_e`)."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    eps_a = np.asarray(eps_diag, dtype=np.complex128)
    n_t = int(tets_a.shape[0])
    omega = 2.0 * np.pi * float(freq_hz)

    s5 = float(np.sqrt(5.0))
    a_k = (5.0 + 3.0 * s5) / 20.0
    b_k = (5.0 - s5) / 20.0
    pts_k = np.array(
        [[a_k, b_k, b_k, b_k], [b_k, a_k, b_k, b_k], [b_k, b_k, a_k, b_k], [b_k, b_k, b_k, a_k]],
        dtype=np.float64,
    )

    pref = 0.5 * omega * EPS0_F_PER_M * float(field_power_scale)
    W_list: list[np.ndarray] = []
    vols = np.zeros(n_t, dtype=np.float64)

    for e in range(n_t):
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        vols[e] = vol
        eps_loss = np.maximum(-np.imag(eps_a[e]), 0.0)
        if eps_loss.ndim == 0:
            eps_loss_3 = np.full(3, float(eps_loss), dtype=np.float64)
        else:
            eps_loss_3 = np.asarray(eps_loss, dtype=np.float64).ravel()[:3]
        if vol <= 1e-36 or float(np.max(eps_loss_3)) <= 1e-30:
            W_list.append(np.zeros((20, 20), dtype=np.float64))
            continue

        grad_l = np.linalg.inv(mat)[1:, :].T
        phi_q = np.zeros((4, 20, 3), dtype=np.float64)
        for q in range(4):
            bary = pts_k[q]
            for loc, (a, b) in enumerate(LOCAL_EDGES):
                s = float(elem_signs[e, loc])
                phi_q[q, loc] = s * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
                i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
                phi_q[q, 6 + loc] = bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0]
            for fl, (a, b, c) in enumerate(LOCAL_FACES):
                i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
                l0, l1, l2 = bary[i0], bary[i1], bary[i2]
                g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
                phi_q[q, 12 + 2 * fl] = l0 * (l1 * g2 - l2 * g1)
                phi_q[q, 12 + 2 * fl + 1] = l1 * (l2 * g0 - l0 * g2)
        W_e = (pref * 0.25 * vol) * np.einsum(
            "qic,c,qjc->ij", phi_q, eps_loss_3, phi_q, optimize=True
        )
        W_list.append(W_e)
    return W_list, vols


def compute_electro_thermal_adjoint(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    free_em_dofs: np.ndarray,
    A_em_free: sparse.spmatrix | np.ndarray,
    X_em_free: np.ndarray,
    eps_diag: np.ndarray,
    freq_hz: float,
    k_thermal: np.ndarray,
    *,
    dA_em_free: sparse.spmatrix | np.ndarray | None = None,
    dB_em_free: np.ndarray | None = None,
    d_eps_loss_diag: np.ndarray | None = None,
    d_k_thermal: np.ndarray | None = None,
    d_h_conv: float | np.ndarray | None = None,
    dirichlet_nodes: np.ndarray | None = None,
    conv_tris: np.ndarray | None = None,
    h_conv: float | np.ndarray = 0.0,
    t_ambient_c: float = 25.0,
    field_power_scale: float = 1.0,
    objective: Literal["mean_temp", "logsumexp_hotspot"] = "logsumexp_hotspot",
    hotspot_beta: float = 0.5,
) -> dict[str, Any]:
    """Compute exact steady-state coupled Electro-Thermal adjoint `dJ(T)/dtheta`.

    Couples:
      1. EM solve `A(theta) X = B(theta)`
      2. Volumetric dielectric Joule heat `Q_i(X, theta) = sum_{e ni i} (1/4) X_e^H W_e(theta) X_e`
      3. P1 steady-state conduction + Robin convection `K_th(theta) (T - T_amb) = Q(X, theta)`
    Adjoint solves real `K_th^T lam_T = dJ/dT` and non-conjugate `A^T lam_E = g_{Q,X}`.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    fd_em = np.asarray(free_em_dofs, dtype=np.int64).ravel()
    x_em = np.asarray(X_em_free, dtype=np.complex128).ravel()
    eps_a = np.asarray(eps_diag, dtype=np.complex128)
    kt = np.asarray(k_thermal, dtype=np.float64).ravel()
    n_v = int(verts.shape[0])
    n_t = int(tets_a.shape[0])
    n_dofs_full = int(np.max(elem_dofs)) + 1 if elem_dofs.size > 0 else int(fd_em.size)

    sol_full = np.zeros(n_dofs_full, dtype=np.complex128)
    n_phys_free = int(fd_em.size)
    if x_em.size < n_phys_free:
        raise ValueError(f"X_em_free size {x_em.size} < free_em_dofs size {n_phys_free}")
    sol_full[fd_em] = x_em[:n_phys_free]

    # 1. Exact element loss matrices W_e and nodal thermal load Q
    W_list, vols = _build_p2_tet_loss_matrices(
        verts, tets_a, elem_signs, eps_a, freq_hz, field_power_scale=field_power_scale
    )
    q_nodal = np.zeros(n_v, dtype=np.float64)
    p_diel_total = 0.0
    for e in range(n_t):
        xe = sol_full[elem_dofs[e]]
        p_e = float(np.real(np.sum(np.conj(xe) * (W_list[e] @ xe))))
        p_diel_total += p_e
        q_nodal[tets_a[e]] += 0.25 * p_e

    # 2. Steady-state P1 thermal forward solve in dT = T - T_ambient
    K_cond, _ = assemble_thermal_tet_p1(verts, tets_a, kt, np.zeros(n_t, dtype=np.float64))
    K_tot = K_cond
    if conv_tris is not None and np.asarray(conv_tris).shape[0] > 0:
        K_rob, _ = assemble_thermal_robin_bc_p1(
            verts, np.asarray(conv_tris, dtype=np.int64), h_conv, t_ambient_c=t_ambient_c
        )
        K_tot = (K_tot + K_rob).tocsr()

    d_mask = np.zeros(n_v, dtype=bool)
    if dirichlet_nodes is not None and np.asarray(dirichlet_nodes).size > 0:
        d_mask[np.asarray(dirichlet_nodes, dtype=np.int64).ravel()] = True
    free_th = np.flatnonzero(~d_mask)

    dT_nodes = np.zeros(n_v, dtype=np.float64)
    K_ff = K_tot[free_th, :][:, free_th].tocsc()
    if free_th.size > 0:
        dT_nodes[free_th] = np.asarray(spla.spsolve(K_ff, q_nodal[free_th]), dtype=np.float64)
    T_nodes = float(t_ambient_c) + dT_nodes

    # 3. Objective J(T) and exact dJ/dT
    if objective == "mean_temp":
        j_val = float(np.mean(T_nodes))
        dJ_dT = np.full(n_v, 1.0 / max(n_v, 1), dtype=np.float64)
    elif objective == "logsumexp_hotspot":
        b = float(hotspot_beta)
        t_max = float(np.max(T_nodes))
        exps = np.exp(b * (T_nodes - t_max))
        sum_e = float(np.sum(exps))
        j_val = t_max + (math.log(sum_e) / b)
        dJ_dT = exps / sum_e
    else:
        raise ValueError(f"Unknown thermal objective {objective!r}")

    # 4. Thermal adjoint solve: K_ff^T lam_T = (dJ/dT)_f
    lam_T = np.zeros(n_v, dtype=np.float64)
    if free_th.size > 0:
        lam_T[free_th] = np.asarray(spla.spsolve(K_ff.T.tocsc(), dJ_dT[free_th]), dtype=np.float64)

    # 5. Direct thermal parameter terms: lam_T^T (dQ/dtheta|_X - dK_th/dtheta dT)
    direct_term = 0.0
    if d_eps_loss_diag is not None:
        # Construct derivative loss matrices dW_e using positive-signed d(-Im(eps_r))/dtheta
        d_loss_arr = np.asarray(d_eps_loss_diag, dtype=np.float64)
        # Reuse helper by passing -1j * d_loss where positive, handling signed entries cleanly
        pos_part = np.maximum(d_loss_arr, 0.0)
        neg_part = np.maximum(-d_loss_arr, 0.0)
        W_pos, _ = _build_p2_tet_loss_matrices(
            verts, tets_a, elem_signs, -1j * pos_part, freq_hz, field_power_scale=field_power_scale
        )
        W_neg, _ = _build_p2_tet_loss_matrices(
            verts, tets_a, elem_signs, -1j * neg_part, freq_hz, field_power_scale=field_power_scale
        )
        dq_nodal = np.zeros(n_v, dtype=np.float64)
        for e in range(n_t):
            xe = sol_full[elem_dofs[e]]
            dW_e = W_pos[e] - W_neg[e]
            dp_e = float(np.real(np.sum(np.conj(xe) * (dW_e @ xe))))
            dq_nodal[tets_a[e]] += 0.25 * dp_e
        direct_term += float(np.dot(lam_T[free_th], dq_nodal[free_th]))

    if d_k_thermal is not None:
        dkt = np.asarray(d_k_thermal, dtype=np.float64).ravel()
        dK_cond, _ = assemble_thermal_tet_p1(verts, tets_a, dkt, np.zeros(n_t, dtype=np.float64))
        dK_ff = dK_cond[free_th, :][:, free_th]
        direct_term -= float(np.dot(lam_T[free_th], dK_ff @ dT_nodes[free_th]))

    if d_h_conv is not None and conv_tris is not None and np.asarray(conv_tris).shape[0] > 0:
        dK_rob, _ = assemble_thermal_robin_bc_p1(
            verts,
            np.asarray(conv_tris, dtype=np.int64),
            d_h_conv,
            t_ambient_c=t_ambient_c,
        )
        dK_r_ff = dK_rob[free_th, :][:, free_th]
        direct_term -= float(np.dot(lam_T[free_th], dK_r_ff @ dT_nodes[free_th]))

    # 6. Coupled EM Wirtinger adjoint RHS g_{Q,X} and non-conjugate solve A^T lam_E = g_{Q,X}
    g_full = np.zeros(n_dofs_full, dtype=np.complex128)
    for e in range(n_t):
        lam_e = 0.25 * float(np.sum(lam_T[tets_a[e]]))
        if abs(lam_e) <= 1e-30:
            continue
        gd = elem_dofs[e]
        xe_conj = np.conj(sol_full[gd])
        g_full[gd] += lam_e * (W_list[e] @ xe_conj)
    g_em_free = np.zeros(x_em.size, dtype=np.complex128)
    g_em_free[:n_phys_free] = g_full[fd_em]

    is_sym, rel_asym = check_complex_symmetry(A_em_free)
    em_term = 0.0
    lam_E = np.zeros_like(x_em)
    if dA_em_free is not None or dB_em_free is not None:
        lam_E = _solve_transposed_nonconj(A_em_free, g_em_free)
        res_deriv = np.zeros_like(x_em)
        if dA_em_free is not None:
            res_deriv = res_deriv - (dA_em_free @ x_em)
        if dB_em_free is not None:
            res_deriv = res_deriv + np.asarray(dB_em_free, dtype=np.complex128).ravel()
        em_term = float(2.0 * np.real(bilin_dot(lam_E, res_deriv)))

    return {
        "objective_value": j_val,
        "dJ_dtheta": float(direct_term + em_term),
        "direct_thermal_term": float(direct_term),
        "coupled_em_term": float(em_term),
        "t_nodes_c": T_nodes,
        "max_temp_c": float(np.max(T_nodes)),
        "p_dielectric_w": float(p_diel_total),
        "lam_thermal": lam_T,
        "lam_em": lam_E,
        "is_reciprocal": bool(is_sym),
        "rel_asymmetry": float(rel_asym),
        "used_transposed_adjoint": True,
        "tet_volumes_m3": vols,
    }


# ============================================================================
# Link 6: Harmonic Balance Nonlinear Steady-State Adjoint (Zero FD Jacobian!)
# ============================================================================


def compute_harmonic_balance_adjoint(
    solver: HarmonicBalanceSolver,
    v_harmonics: np.ndarray,
    y_em_harmonics: np.ndarray,
    i_src_harmonics: np.ndarray,
    *,
    dy_em_dtheta: np.ndarray | None = None,
    di_src_dtheta: np.ndarray | None = None,
    objective: Literal["p_out_w", "p_out_dbm", "v1_mag_sq", "hd3_dbc"] = "p_out_w",
    custom_dphi_dx: Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray, float]]
    | None = None,
) -> dict[str, Any]:
    """Compute exact nonlinear Harmonic Balance sensitivity `dphi/dtheta` using analytic `J_HB^T`.

    Reuses `solver._residual_and_jacobian` (exact FFT conversion-matrix Jacobian, ZERO FD!),
    solves `J_HB^T lam_HB = dphi/dx`, and returns `dphi_dtheta - lam_HB^T (dR/dtheta)`.
    """
    Y_em = np.asarray(y_em_harmonics, dtype=np.complex128).ravel()
    I_src = np.asarray(i_src_harmonics, dtype=np.complex128).ravel()
    V_h_in = np.asarray(v_harmonics, dtype=np.complex128).ravel()
    x_star = solver._pack(V_h_in)

    r_vec, J_hb, V_h, _I_h = solver._residual_and_jacobian(x_star, Y_em, I_src)
    dY = (
        np.zeros_like(Y_em)
        if dy_em_dtheta is None
        else np.asarray(dy_em_dtheta, dtype=np.complex128).ravel()
    )
    dI = (
        np.zeros_like(I_src)
        if di_src_dtheta is None
        else np.asarray(di_src_dtheta, dtype=np.complex128).ravel()
    )

    dim = int(x_star.size)
    dphi_dx = np.zeros(dim, dtype=np.float64)
    dphi_dtheta = 0.0

    if custom_dphi_dx is not None:
        phi_val, dphi_dx, dphi_dtheta = custom_dphi_dx(x_star, Y_em)
    elif objective == "v1_mag_sq":
        phi_val = float(x_star[1] ** 2 + x_star[2] ** 2)
        dphi_dx[1] = 2.0 * float(x_star[1])
        dphi_dx[2] = 2.0 * float(x_star[2])
    elif objective in ("p_out_w", "p_out_dbm"):
        g1 = float(Y_em[1].real)
        dg1 = float(dY[1].real)
        v1_sq = float(x_star[1] ** 2 + x_star[2] ** 2)
        p_out_w = 0.5 * g1 * v1_sq
        dp_dx = np.zeros(dim, dtype=np.float64)
        dp_dx[1] = g1 * float(x_star[1])
        dp_dx[2] = g1 * float(x_star[2])
        dp_dtheta = 0.5 * dg1 * v1_sq
        if objective == "p_out_w":
            phi_val = p_out_w
            dphi_dx = dp_dx
            dphi_dtheta = dp_dtheta
        else:
            phi_val = float(10.0 * math.log10(max(p_out_w, 1e-30) * 1e3))
            scale_db = 10.0 / (math.log(10.0) * max(p_out_w, 1e-30))
            dphi_dx = scale_db * dp_dx
            dphi_dtheta = scale_db * dp_dtheta
    elif objective == "hd3_dbc":
        if solver.H < 3:
            raise ValueError("hd3_dbc objective requires n_harmonics >= 3")
        v1_sq = float(x_star[1] ** 2 + x_star[2] ** 2)
        v3_sq = float(x_star[5] ** 2 + x_star[6] ** 2)
        phi_val = float(10.0 * math.log10(max(v3_sq, 1e-30) / max(v1_sq, 1e-30)))
        c10 = 10.0 / math.log(10.0)
        dphi_dx[1] = -c10 * (2.0 * float(x_star[1]) / max(v1_sq, 1e-30))
        dphi_dx[2] = -c10 * (2.0 * float(x_star[2]) / max(v1_sq, 1e-30))
        dphi_dx[5] = c10 * (2.0 * float(x_star[5]) / max(v3_sq, 1e-30))
        dphi_dx[6] = c10 * (2.0 * float(x_star[6]) / max(v3_sq, 1e-30))
    else:
        raise ValueError(f"Unknown HB objective {objective!r}")

    lam_hb = np.asarray(linalg.solve(J_hb.T, dphi_dx, check_finite=False), dtype=np.float64)
    dR_dtheta = solver._pack(dY * V_h - dI)
    dphi_total = float(dphi_dtheta - float(np.dot(lam_hb, dR_dtheta)))

    return {
        "objective_value": float(phi_val),
        "dphi_dtheta": dphi_total,
        "direct_term": float(dphi_dtheta),
        "adjoint_term": float(-np.dot(lam_hb, dR_dtheta)),
        "lam_hb": lam_hb,
        "residual_norm": float(np.linalg.norm(r_vec)),
        "jacobian_mode": "analytic_conversion_matrix",
    }


def compute_multiport_hb_adjoint(
    solver: MultiPortHarmonicBalanceSolver,
    v_harmonics: np.ndarray,
    y_em_harmonics: np.ndarray,
    i_src_harmonics: np.ndarray,
    *,
    dy_em_dtheta: np.ndarray | None = None,
    di_src_dtheta: np.ndarray | None = None,
    port_index: int = 0,
    harmonic_index: int = 1,
) -> dict[str, Any]:
    """Compute exact multi-port HB adjoint `d(|V[p, h]|^2)/dtheta` using analytic block Jacobian."""
    Y_em = np.asarray(y_em_harmonics, dtype=np.complex128)
    I_src = np.asarray(i_src_harmonics, dtype=np.complex128)
    V_in = np.asarray(v_harmonics, dtype=np.complex128)
    x_star = solver.pack(V_in)
    r_vec, J_hb, V_ph, _, _ = solver.eval_residual_and_analytic_jacobian(x_star, Y_em, I_src)

    dY = (
        np.zeros_like(Y_em)
        if dy_em_dtheta is None
        else np.asarray(dy_em_dtheta, dtype=np.complex128)
    )
    dI = (
        np.zeros_like(I_src)
        if di_src_dtheta is None
        else np.asarray(di_src_dtheta, dtype=np.complex128)
    )
    p = int(port_index)
    h = int(harmonic_index)
    base = p * solver.K
    dphi_dx = np.zeros_like(x_star)
    if h == 0:
        phi_val = float(x_star[base] ** 2)
        dphi_dx[base] = 2.0 * float(x_star[base])
    else:
        idx_re = base + 2 * h - 1
        idx_im = base + 2 * h
        phi_val = float(x_star[idx_re] ** 2 + x_star[idx_im] ** 2)
        dphi_dx[idx_re] = 2.0 * float(x_star[idx_re])
        dphi_dx[idx_im] = 2.0 * float(x_star[idx_im])

    lam_hb = np.asarray(linalg.solve(J_hb.T, dphi_dx, check_finite=False), dtype=np.float64)
    dR_ph = np.empty_like(V_ph)
    for hh in range(solver.H + 1):
        dR_ph[:, hh] = dY[hh] @ V_ph[:, hh] - dI[:, hh]
    dR_dtheta = solver.pack(dR_ph)
    dphi_total = float(-np.dot(lam_hb, dR_dtheta))
    return {
        "objective_value": phi_val,
        "dphi_dtheta": dphi_total,
        "lam_hb": lam_hb,
        "residual_norm": float(np.linalg.norm(r_vec)),
        "jacobian_mode": "analytic_conversion_matrix",
    }


__all__ = [
    "assemble_curved_p2_shape_deriv_csr",
    "assemble_huygens_farfield_operators_p2",
    "assemble_p3_condensed_deriv_csr",
    "compute_curved_p2_adjoint",
    "compute_electro_thermal_adjoint",
    "compute_farfield_directivity_adjoint",
    "compute_harmonic_balance_adjoint",
    "compute_multiport_hb_adjoint",
    "compute_p3_condensed_adjoint",
    "compute_port_excitation_adjoint",
    "compute_sibc_conductor_adjoint",
    "eval_gradient_sibc_coeff_and_deriv",
    "eval_sibc_coeff_and_deriv",
]
