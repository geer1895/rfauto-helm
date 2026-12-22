"""Opt-in same-mesh bidirectional Electro-Thermal-ALE coupling (`ElectroThermalCoupler`).

Pairs the pure-Rust ``P1`` steady-state thermal conduction + Robin convection kernel
(verified ``<= 1e-12`` against the NumPy/SciPy FP64 golden reference) with automatic 3D ``p=2``
EM volumetric dielectric + SIBC surface Joule loss projection, ``ale_cbf_morph_vertices``
thermal expansion (`min_det_ratio >= 0.25`), dielectric ``tau_eps`` drift, bidirectional
fixed-point convergence of resonance shift ``Delta f0(T)`` & cold pre-distortion ``-Delta f0(T)``,
a thermo-elastic structural stress hook, and §9.1 ``thermal_drift.json`` export — ZERO remeshing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.ale_cbf import ale_cbf_morph_vertices

EPS0_F_PER_M = 8.8541878128e-12
MU0_H_PER_M = 4.0 * np.pi * 1e-7


class ThermalStressHook(Protocol):
    """Optional structural thermo-elastic stress callback protocol."""

    def __call__(
        self,
        vertices_ref: np.ndarray,
        vertices_morphed: np.ndarray,
        delta_t_nodes_c: np.ndarray,
    ) -> dict[str, Any]: ...


@dataclass(slots=True)
class ThermoElasticStressSummary:
    """Linear thermo-elastic stress proxy (`E * alpha_CTE * max_dT`) when no FEA hook is given."""

    max_thermal_strain: float
    von_mises_proxy_mpa: float
    youngs_modulus_gpa: float
    source: str = "linear_thermo_elastic_proxy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_thermal_strain": float(self.max_thermal_strain),
            "von_mises_proxy_mpa": float(self.von_mises_proxy_mpa),
            "youngs_modulus_gpa": float(self.youngs_modulus_gpa),
            "source": self.source,
        }


def assemble_thermal_tet_p1_reference(
    vertices: np.ndarray,
    tets: np.ndarray,
    k_thermal: np.ndarray,
    q_vol: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Pure NumPy/SciPy FP64 golden reference for ``assemble_thermal_tet_p1_csr``."""
    verts = np.asarray(vertices, dtype=np.float64)
    t = np.asarray(tets, dtype=np.int64)
    kt = np.asarray(k_thermal, dtype=np.float64).ravel()
    qv = np.asarray(q_vol, dtype=np.float64).ravel()
    n_v = int(verts.shape[0])
    n_t = int(t.shape[0])

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs = np.zeros(n_v, dtype=np.float64)
    for e in range(n_t):
        nd = t[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        k_loc = (kt[e] * vol) * (grad_l @ grad_l.T)
        for i in range(4):
            gi = int(nd[i])
            rhs[gi] += 0.25 * qv[e] * vol
            for j in range(4):
                rows.append(gi)
                cols.append(int(nd[j]))
                vals.append(float(k_loc[i, j]))
    K = sparse.csr_matrix((vals, (rows, cols)), shape=(n_v, n_v), dtype=np.float64)
    K.sum_duplicates()
    return K, rhs


def assemble_thermal_tet_p1(
    vertices: np.ndarray,
    tets: np.ndarray,
    k_thermal: np.ndarray,
    q_vol: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble ``P1`` thermal stiffness CSR + load vector using Rust ``helm_core`` if built."""
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    t = np.ascontiguousarray(tets, dtype=np.int64)
    kt = np.ascontiguousarray(k_thermal, dtype=np.float64).ravel()
    qv = np.ascontiguousarray(q_vol, dtype=np.float64).ravel()
    try:
        from rfauto_helm import _helm_core

        if hasattr(_helm_core, "assemble_thermal_tet_p1_csr"):
            out = _helm_core.assemble_thermal_tet_p1_csr(v, t, kt, qv)
            n_v = int(v.shape[0])
            K = sparse.csr_matrix((out["data"], out["indices"], out["indptr"]), shape=(n_v, n_v))
            return K, np.asarray(out["rhs"], dtype=np.float64)
    except ImportError:
        pass
    return assemble_thermal_tet_p1_reference(v, t, kt, qv)


def assemble_thermal_robin_bc_p1_reference(
    vertices: np.ndarray,
    conv_tris: np.ndarray,
    h_conv: float | np.ndarray,
    *,
    t_ambient_c: float = 25.0,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Pure NumPy/SciPy FP64 golden reference for Robin convection boundary `(K_rob, b_rob)`."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(conv_tris, dtype=np.int64)
    n_v = int(verts.shape[0])
    n_tr = int(tris.shape[0])
    if n_tr == 0:
        return sparse.csr_matrix((n_v, n_v), dtype=np.float64), np.zeros(n_v, dtype=np.float64)
    h_arr = (
        np.full(n_tr, float(h_conv), dtype=np.float64)
        if np.ndim(h_conv) == 0
        else np.asarray(h_conv, dtype=np.float64).ravel()
    )
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs = np.zeros(n_v, dtype=np.float64)
    for ti in range(n_tr):
        nd = tris[ti]
        p0, p1, p2 = verts[nd[0]], verts[nd[1]], verts[nd[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        h = max(float(h_arr[ti]), 0.0)
        if area <= 1e-30 or h <= 0.0:
            continue
        k_off = h * area / 12.0
        k_diag = 2.0 * k_off
        b_n = h * float(t_ambient_c) * area / 3.0
        for i in range(3):
            gi = int(nd[i])
            rhs[gi] += b_n
            for j in range(3):
                rows.append(gi)
                cols.append(int(nd[j]))
                vals.append(k_diag if i == j else k_off)
    K_rob = sparse.csr_matrix((vals, (rows, cols)), shape=(n_v, n_v), dtype=np.float64)
    K_rob.sum_duplicates()
    return K_rob, rhs


def assemble_thermal_robin_bc_p1(
    vertices: np.ndarray,
    conv_tris: np.ndarray,
    h_conv: float | np.ndarray,
    *,
    t_ambient_c: float = 25.0,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble Robin convection `(K_rob, b_rob)` via Rust `thermal_cpu.rs` (`<= 1e-12` parity)."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris = np.ascontiguousarray(conv_tris, dtype=np.int64)
    n_v = int(verts.shape[0])
    n_tr = int(tris.shape[0])
    if n_tr == 0:
        return sparse.csr_matrix((n_v, n_v), dtype=np.float64), np.zeros(n_v, dtype=np.float64)
    h_arr = (
        np.full(n_tr, float(h_conv), dtype=np.float64)
        if np.ndim(h_conv) == 0
        else np.ascontiguousarray(h_conv, dtype=np.float64).ravel()
    )
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_thermal_robin_bc_p1_rs", None)
            if rs_fn is not None:
                out = rs_fn(verts, tris, h_arr, float(t_ambient_c))
                K_rob = sparse.csr_matrix(
                    (out["data"], out["indices"], out["indptr"]),
                    shape=(n_v, n_v),
                    dtype=np.float64,
                )
                return K_rob, np.asarray(out["rhs"], dtype=np.float64)
        except ImportError:
            pass
    return assemble_thermal_robin_bc_p1_reference(verts, tris, h_arr, t_ambient_c=t_ambient_c)


def solve_steady_state_thermal(
    vertices: np.ndarray,
    tets: np.ndarray,
    k_thermal: np.ndarray,
    q_vol: np.ndarray,
    dirichlet_nodes: np.ndarray | None = None,
    *,
    t_ambient_c: float = 25.0,
    conv_tris: np.ndarray | None = None,
    h_conv: float | np.ndarray = 0.0,
    q_surface_rhs: np.ndarray | None = None,
    use_rust: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `-div(k_th grad T) = q_vol + q_surf` with Dirichlet and/or Robin convection BCs."""
    K, rhs = assemble_thermal_tet_p1(vertices, tets, k_thermal, q_vol)
    n_v = int(vertices.shape[0])
    rhs_tot = rhs.copy()
    if q_surface_rhs is not None:
        rhs_tot += np.asarray(q_surface_rhs, dtype=np.float64).ravel()

    # In relative dT = T - t_ambient_c coordinates, Robin adds K_rob to LHS and 0 to RHS
    if conv_tris is not None and np.asarray(conv_tris).shape[0] > 0:
        K_rob, _ = assemble_thermal_robin_bc_p1(
            vertices, conv_tris, h_conv, t_ambient_c=t_ambient_c, use_rust=use_rust
        )
        K = (K + K_rob).tocsr()

    d_mask = np.zeros(n_v, dtype=bool)
    if dirichlet_nodes is not None and np.asarray(dirichlet_nodes).size > 0:
        d_mask[np.asarray(dirichlet_nodes, dtype=np.int64).ravel()] = True
    free = np.flatnonzero(~d_mask)
    T_node = np.full(n_v, float(t_ambient_c), dtype=np.float64)
    if free.size > 0:
        K_ff = K[free, :][:, free].tocsc()
        dT = spla.spsolve(K_ff, rhs_tot[free])
        T_node[free] = float(t_ambient_c) + np.asarray(dT, dtype=np.float64)
    T_tet = T_node[np.asarray(tets, dtype=np.int64)].mean(axis=1)
    return T_node, T_tet


def compute_waveport_field_power_scale(
    p_in_watts: float,
    freq_hz: float,
    port_beta_rad_per_m: float,
) -> float:
    """Exact Poynting-theorem `|E_phys|^2 / |x|^2` scale for `mesh_solver_3d` unit-RHS fields.

    For a unit-RHS solve `(K - k0^2 M + j beta M_port) x = b_p` where `int |e_mode|^2 dS = 1`,
    incident power `P_in = 0.5 * (beta / (omega * mu0)) * |a_inc|^2` implies
    `E_phys = (2 j beta * a_inc) * x`, so `|E_phys|^2 = (8 * P_in * omega * mu0 * beta) * |x|^2`.
    """
    omega = 2.0 * np.pi * float(freq_hz)
    return 8.0 * float(p_in_watts) * omega * MU0_H_PER_M * max(float(port_beta_rad_per_m), 1e-12)


def project_em_losses_p2_to_thermal(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol_full: np.ndarray,
    freq_hz: float,
    *,
    p_in_watts: float = 10.0,
    sibc_tris: np.ndarray | None = None,
    sibc_sigma_s_per_m: float = 5.8e7,
    field_power_scale: float | None = None,
    port_beta_rad_per_m: float | None = None,
) -> dict[str, Any]:
    """Project 3D `p=2` dielectric volume loss & SIBC surface Joule loss onto `P1` thermal loads.

    - Dielectric loss density: `q_vol[e] = 0.5 * omega * EPS0 * max(-Im(eps_r[e]), 0) * <|E|^2>_e`
    - SIBC Joule heat flux: `q_s[t] = 0.5 * R_s * <|H_t|^2>_t`, `R_s = sqrt(omega * MU0 / 2 sigma)`
      projected to P1 nodes as `(area_t / 3) * q_s[t]`.
    """
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES as _LF
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES as _LE
    from rfauto_helm.radiation.huygens_ntff_3d import extract_huygens_currents_p2

    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    eps_a = np.asarray(eps_diag, dtype=np.complex128)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
    n_v = int(verts.shape[0])
    n_t = int(tets_a.shape[0])
    omega = 2.0 * np.pi * float(freq_hz)

    # 1. Compute unscaled per-tet dielectric dissipated power via 4-pt symmetric Keast rule
    s5 = float(np.sqrt(5.0))
    a_k = (5.0 + 3.0 * s5) / 20.0
    b_k = (5.0 - s5) / 20.0
    pts_k = np.array(
        [[a_k, b_k, b_k, b_k], [b_k, a_k, b_k, b_k], [b_k, b_k, a_k, b_k], [b_k, b_k, b_k, a_k]],
        dtype=np.float64,
    )
    q_vol_raw = np.zeros(n_t, dtype=np.float64)
    tet_vols = np.zeros(n_t, dtype=np.float64)
    for e in range(n_t):
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        tet_vols[e] = vol
        eps_loss = np.maximum(-np.imag(eps_a[e]), 0.0)
        if vol <= 1e-36 or float(np.max(eps_loss)) <= 1e-30:
            continue
        grad_l = np.linalg.inv(mat)[1:, :].T
        w = sol_c[elem_dofs[e]]
        e_sq_avg = np.zeros(3, dtype=np.float64)
        for q in range(4):
            bary = pts_k[q]
            ev = np.zeros(3, dtype=np.complex128)
            for loc, (a, b) in enumerate(_LE):
                s = float(elem_signs[e, loc])
                ev += w[loc] * s * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
                i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
                ev += w[6 + loc] * (bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0])
            for fl, (a, b, c) in enumerate(_LF):
                i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
                l0, l1, l2 = bary[i0], bary[i1], bary[i2]
                g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
                ev += w[12 + 2 * fl] * (l0 * (l1 * g2 - l2 * g1))
                ev += w[12 + 2 * fl + 1] * (l1 * (l2 * g0 - l0 * g2))
            e_sq_avg += 0.25 * (np.abs(ev) ** 2)
        q_vol_raw[e] = 0.5 * omega * EPS0_F_PER_M * float(np.sum(eps_loss * e_sq_avg))

    # 2. Compute unscaled SIBC wall Joule heat via Rust-accelerated 7-pt Dunavant H_tan extraction
    q_surf_raw = np.zeros(n_v, dtype=np.float64)
    p_sibc_raw = 0.0
    r_s = float(np.sqrt(omega * MU0_H_PER_M / max(2.0 * float(sibc_sigma_s_per_m), 1e-12)))
    if sibc_tris is not None and np.asarray(sibc_tris).shape[0] > 0:
        st = np.asarray(sibc_tris, dtype=np.int64)
        _, _, wts_s, _, h_tan = extract_huygens_currents_p2(
            verts,
            tets_a,
            elem_dofs,
            elem_signs,
            inv_mu_diag,
            sol_c,
            st,
            freq_hz,
            quadrature_order=7,
            use_rust=True,
        )
        n_st = int(st.shape[0])
        h_sq = np.sum(np.abs(h_tan) ** 2, axis=1).reshape(n_st, 7)
        w_s7 = wts_s.reshape(n_st, 7)
        tri_power = 0.5 * r_s * np.sum(w_s7 * h_sq, axis=1)
        p_sibc_raw = float(np.sum(tri_power))
        for ti in range(n_st):
            p_node = float(tri_power[ti]) / 3.0
            q_surf_raw[int(st[ti, 0])] += p_node
            q_surf_raw[int(st[ti, 1])] += p_node
            q_surf_raw[int(st[ti, 2])] += p_node

    # Scale field power via explicit override, exact waveport Poynting theorem, or 0.5 W unit ref
    if field_power_scale is not None:
        p_scale = float(field_power_scale)
    elif port_beta_rad_per_m is not None:
        p_scale = compute_waveport_field_power_scale(p_in_watts, freq_hz, port_beta_rad_per_m)
    else:
        p_scale = float(p_in_watts) / 0.5
    q_vol = q_vol_raw * p_scale
    q_surf = q_surf_raw * p_scale
    p_diel_w = float(np.sum(q_vol * tet_vols))
    p_sibc_w = float(p_sibc_raw * p_scale)
    return {
        "q_vol_w_per_m3": q_vol,
        "q_surface_rhs_w": q_surf,
        "p_dielectric_w": p_diel_w,
        "p_sibc_w": p_sibc_w,
        "p_total_dissipated_w": p_diel_w + p_sibc_w,
        "r_surface_ohm": r_s,
    }


@dataclass(slots=True)
class ElectroThermalResult:
    """Result of one coupled EM-loss -> steady-state thermal -> ALE-CBF drift step."""

    t_nodes_c: np.ndarray
    t_tets_c: np.ndarray
    max_delta_t_c: float
    vertices_morphed: np.ndarray
    ale_scale: float
    min_det_ratio: float
    eps_r_shifted: np.ndarray
    stress_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class EMThermalFixedPointResult:
    """Converged two-way EM <-> Thermal <-> ALE fixed-point drift & cold pre-distortion."""

    converged: bool
    n_iters: int
    p_in_watts: float
    t_ambient_c: float
    f0_cold_hz: float
    f0_hot_hz: float
    delta_f0_hz: float
    cold_predistortion_hz: float
    cold_target_freq_hz: float
    cold_scale_factor: float
    max_delta_t_c: float
    min_det_ratio: float
    p_dissipated_w: float
    p_dielectric_w: float
    p_sibc_w: float
    history: list[dict[str, float]]
    stress_summary: dict[str, Any]
    vertices_hot: np.ndarray
    t_nodes_c: np.ndarray

    def to_thermal_drift_payload(self) -> dict[str, Any]:
        """Serialize to §9.1 `.rfpack.zip` `thermal_drift.json` contract payload."""
        return {
            "schema_version": "1.0",
            "converged": bool(self.converged),
            "n_iters": int(self.n_iters),
            "p_in_watts": float(self.p_in_watts),
            "t_ambient_c": float(self.t_ambient_c),
            "max_delta_t_c": float(self.max_delta_t_c),
            "f0_cold_hz": float(self.f0_cold_hz),
            "f0_hot_hz": float(self.f0_hot_hz),
            "delta_f0_hz": float(self.delta_f0_hz),
            "delta_f0_mhz": float(self.delta_f0_hz * 1e-6),
            "cold_predistortion_hz": float(self.cold_predistortion_hz),
            "cold_predistortion_mhz": float(self.cold_predistortion_hz * 1e-6),
            "cold_target_freq_hz": float(self.cold_target_freq_hz),
            "cold_scale_factor": float(self.cold_scale_factor),
            "min_det_ratio": float(self.min_det_ratio),
            "p_dissipated_w": float(self.p_dissipated_w),
            "p_dielectric_w": float(self.p_dielectric_w),
            "p_sibc_w": float(self.p_sibc_w),
            "stress_summary": dict(self.stress_summary),
            "history": list(self.history),
        }


class ElectroThermalCoupler:
    """Same-mesh electro-thermal-mechanical coupling with guaranteed positive ALE Jacobians."""

    def __init__(
        self,
        *,
        alpha_cte_per_c: float = 1.7e-5,
        tau_eps_per_c: float = -4.0e-5,
        t_ambient_c: float = 25.0,
        youngs_modulus_gpa: float = 117.0,
        stress_hook: ThermalStressHook | None = None,
    ) -> None:
        self.alpha_cte = float(alpha_cte_per_c)
        self.tau_eps = float(tau_eps_per_c)
        self.t_ambient_c = float(t_ambient_c)
        self.youngs_modulus_gpa = float(youngs_modulus_gpa)
        self.stress_hook = stress_hook

    def _eval_stress(
        self, v0: np.ndarray, v_new: np.ndarray, dT_node: np.ndarray
    ) -> dict[str, Any]:
        if self.stress_hook is not None:
            return dict(self.stress_hook(v0, v_new, dT_node))
        max_dt = float(np.max(np.abs(dT_node))) if dT_node.size > 0 else 0.0
        strain = abs(self.alpha_cte) * max_dt
        vm_mpa = self.youngs_modulus_gpa * 1e3 * strain
        return ThermoElasticStressSummary(
            max_thermal_strain=strain,
            von_mises_proxy_mpa=vm_mpa,
            youngs_modulus_gpa=self.youngs_modulus_gpa,
        ).to_dict()

    def run_coupled_step(
        self,
        vertices_ref: np.ndarray,
        tets: np.ndarray,
        eps_r_ref: np.ndarray,
        k_thermal: np.ndarray,
        q_vol: np.ndarray,
        dirichlet_nodes: np.ndarray | None = None,
        *,
        anchor_point: np.ndarray | None = None,
        min_det_ratio: float = 0.5,
        conv_tris: np.ndarray | None = None,
        h_conv: float | np.ndarray = 0.0,
        q_surface_rhs: np.ndarray | None = None,
    ) -> ElectroThermalResult:
        """Compute thermal rise, CBF-guarded thermal expansion, and temperature-shifted eps_r."""
        v0 = np.asarray(vertices_ref, dtype=np.float64)
        T_node, T_tet = solve_steady_state_thermal(
            v0,
            tets,
            k_thermal,
            q_vol,
            dirichlet_nodes,
            t_ambient_c=self.t_ambient_c,
            conv_tris=conv_tris,
            h_conv=h_conv,
            q_surface_rhs=q_surface_rhs,
        )
        dT_node = T_node - self.t_ambient_c
        dT_tet = T_tet - self.t_ambient_c
        ref_pt = v0.mean(axis=0) if anchor_point is None else np.asarray(anchor_point)
        raw_disp = (v0 - ref_pt[np.newaxis, :]) * (self.alpha_cte * dT_node[:, np.newaxis])
        v_new, scale, min_r = ale_cbf_morph_vertices(
            v0, tets, raw_disp, rigid_mask=None, min_det_ratio=min_det_ratio
        )
        eps_shift = np.asarray(eps_r_ref, dtype=np.complex128) * (1.0 + self.tau_eps * dT_tet)
        stress = self._eval_stress(v0, v_new, dT_node)
        return ElectroThermalResult(
            t_nodes_c=T_node,
            t_tets_c=T_tet,
            max_delta_t_c=float(np.max(np.abs(dT_node))),
            vertices_morphed=v_new,
            ale_scale=scale,
            min_det_ratio=min_r,
            eps_r_shifted=eps_shift,
            stress_summary=stress,
        )

    def run_fixed_point_em_thermal_ale(
        self,
        em_eval_fn: Callable[
            [np.ndarray, np.ndarray], tuple[float, np.ndarray, np.ndarray, np.ndarray]
        ],
        vertices_ref: np.ndarray,
        tets: np.ndarray,
        elem_dofs: np.ndarray,
        elem_signs: np.ndarray,
        k_thermal: np.ndarray,
        *,
        p_in_watts: float = 50.0,
        dirichlet_nodes: np.ndarray | None = None,
        conv_tris: np.ndarray | None = None,
        h_conv: float | np.ndarray = 25.0,
        sibc_tris: np.ndarray | None = None,
        sibc_sigma_s_per_m: float = 5.8e7,
        anchor_point: np.ndarray | None = None,
        min_det_ratio: float = 0.25,
        max_iters: int = 8,
        tol_rel_f0: float = 1e-5,
        relaxation: float = 0.85,
        field_power_scale: float | None = None,
        port_beta_rad_per_m: float | None = None,
    ) -> EMThermalFixedPointResult:
        """Run bidirectional EM -> Thermal (Robin/Dirichlet) -> ALE-CBF + tau_eps -> EM loop.

        `em_eval_fn(verts_cur, dT_tets)` returns `(f0_hz, sol_full_at_f0, eps_diag, inv_mu_diag)`
        evaluated on the current morphed vertices & temperature shift `dT_tets`.
        """
        v0 = np.asarray(vertices_ref, dtype=np.float64)
        n_t = int(tets.shape[0])
        n_v = int(v0.shape[0])
        ref_pt = v0.mean(axis=0) if anchor_point is None else np.asarray(anchor_point)

        # Cold baseline evaluation at T = T_ambient
        dT_tets = np.zeros(n_t, dtype=np.float64)
        dT_nodes = np.zeros(n_v, dtype=np.float64)
        v_cur = v0.copy()
        f0_cold, sol_cur, eps_cur, imu_cur = em_eval_fn(v_cur, dT_tets)

        history: list[dict[str, float]] = []
        converged = False
        f0_cur = float(f0_cold)
        prev_df0 = 0.0
        min_det_seen = 1.0
        losses: dict[str, Any] = {
            "p_dielectric_w": 0.0,
            "p_sibc_w": 0.0,
            "p_total_dissipated_w": 0.0,
        }

        for it in range(1, max(1, int(max_iters)) + 1):
            losses = project_em_losses_p2_to_thermal(
                v_cur,
                tets,
                elem_dofs,
                elem_signs,
                eps_cur,
                imu_cur,
                sol_cur,
                f0_cur,
                p_in_watts=p_in_watts,
                sibc_tris=sibc_tris,
                sibc_sigma_s_per_m=sibc_sigma_s_per_m,
                field_power_scale=field_power_scale,
                port_beta_rad_per_m=port_beta_rad_per_m,
            )
            T_node_new, T_tet_new = solve_steady_state_thermal(
                v0,
                tets,
                k_thermal,
                losses["q_vol_w_per_m3"],
                dirichlet_nodes,
                t_ambient_c=self.t_ambient_c,
                conv_tris=conv_tris,
                h_conv=h_conv,
                q_surface_rhs=losses["q_surface_rhs_w"],
            )
            # Under-relaxed fixed-point update guarantees monotone contraction at high power
            w_r = float(np.clip(relaxation, 0.1, 1.0)) if it > 1 else 1.0
            dT_nodes = (1.0 - w_r) * dT_nodes + w_r * (T_node_new - self.t_ambient_c)
            dT_tets = (1.0 - w_r) * dT_tets + w_r * (T_tet_new - self.t_ambient_c)

            raw_disp = (v0 - ref_pt[np.newaxis, :]) * (self.alpha_cte * dT_nodes[:, np.newaxis])
            v_cur, _scale, min_r = ale_cbf_morph_vertices(
                v0, tets, raw_disp, rigid_mask=None, min_det_ratio=min_det_ratio
            )
            min_det_seen = min(min_det_seen, float(min_r))

            f0_cur, sol_cur, eps_cur, imu_cur = em_eval_fn(v_cur, dT_tets)
            df0 = float(f0_cur - f0_cold)
            step_rel = abs(df0 - prev_df0) / max(abs(f0_cold), 1.0)
            max_dt = float(np.max(np.abs(dT_nodes)))
            history.append(
                {
                    "iter": float(it),
                    "f0_hz": float(f0_cur),
                    "delta_f0_hz": df0,
                    "max_delta_t_c": max_dt,
                    "p_dissipated_w": float(losses["p_total_dissipated_w"]),
                    "step_rel_f0": step_rel,
                    "min_det_ratio": float(min_r),
                }
            )
            prev_df0 = df0
            if it >= 2 and step_rel <= float(tol_rel_f0):
                converged = True
                break

        delta_f0 = float(f0_cur - f0_cold)
        cold_predist = -delta_f0
        cold_target = float(f0_cold + cold_predist)
        cold_scale = float(f0_cold / max(f0_cold + delta_f0, 1.0))
        stress = self._eval_stress(v0, v_cur, dT_nodes)
        return EMThermalFixedPointResult(
            converged=converged,
            n_iters=len(history),
            p_in_watts=float(p_in_watts),
            t_ambient_c=self.t_ambient_c,
            f0_cold_hz=float(f0_cold),
            f0_hot_hz=float(f0_cur),
            delta_f0_hz=delta_f0,
            cold_predistortion_hz=cold_predist,
            cold_target_freq_hz=cold_target,
            cold_scale_factor=cold_scale,
            max_delta_t_c=float(np.max(np.abs(dT_nodes))),
            min_det_ratio=min_det_seen,
            p_dissipated_w=float(losses["p_total_dissipated_w"]),
            p_dielectric_w=float(losses["p_dielectric_w"]),
            p_sibc_w=float(losses["p_sibc_w"]),
            history=history,
            stress_summary=stress,
            vertices_hot=v_cur,
            t_nodes_c=self.t_ambient_c + dT_nodes,
        )


__all__ = [
    "EMThermalFixedPointResult",
    "ElectroThermalCoupler",
    "ElectroThermalResult",
    "ThermalStressHook",
    "ThermoElasticStressSummary",
    "assemble_thermal_robin_bc_p1",
    "assemble_thermal_robin_bc_p1_reference",
    "assemble_thermal_tet_p1",
    "assemble_thermal_tet_p1_reference",
    "compute_waveport_field_power_scale",
    "project_em_losses_p2_to_thermal",
    "solve_steady_state_thermal",
]
