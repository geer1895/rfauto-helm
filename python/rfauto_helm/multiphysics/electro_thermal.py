"""Opt-in same-mesh Electro-Thermal-ALE coupling (`ElectroThermalCoupler`).

Pairs the pure-Rust ``P1`` steady-state thermal conduction kernel (verified ``<= 1e-12`` against
the NumPy/SciPy FP64 golden reference) with ``ale_cbf_morph_vertices`` thermal expansion and
dielectric ``tau_eps`` drift — ZERO remeshing required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.ale_cbf import ale_cbf_morph_vertices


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
        grad_l = np.linalg.inv(mat)[1:, :].T  # (4, 3)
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


def solve_steady_state_thermal(
    vertices: np.ndarray,
    tets: np.ndarray,
    k_thermal: np.ndarray,
    q_vol: np.ndarray,
    dirichlet_nodes: np.ndarray,
    *,
    t_ambient_c: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``-div(k_th grad T) = q_vol`` with fixed ``T = t_ambient_c`` on ``dirichlet_nodes``."""
    K, rhs = assemble_thermal_tet_p1(vertices, tets, k_thermal, q_vol)
    n_v = int(vertices.shape[0])
    d_mask = np.zeros(n_v, dtype=bool)
    d_mask[np.asarray(dirichlet_nodes, dtype=np.int64).ravel()] = True
    free = np.flatnonzero(~d_mask)
    T_node = np.full(n_v, float(t_ambient_c), dtype=np.float64)
    if free.size > 0:
        K_ff = K[free, :][:, free].tocsc()
        dT = spla.spsolve(K_ff, rhs[free])
        T_node[free] = float(t_ambient_c) + np.asarray(dT, dtype=np.float64)
    T_tet = T_node[np.asarray(tets, dtype=np.int64)].mean(axis=1)
    return T_node, T_tet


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


class ElectroThermalCoupler:
    """Same-mesh electro-thermal-mechanical coupling with guaranteed positive ALE Jacobians."""

    def __init__(
        self,
        *,
        alpha_cte_per_c: float = 1.7e-5,
        tau_eps_per_c: float = -4.0e-5,
        t_ambient_c: float = 25.0,
    ) -> None:
        self.alpha_cte = float(alpha_cte_per_c)
        self.tau_eps = float(tau_eps_per_c)
        self.t_ambient_c = float(t_ambient_c)

    def run_coupled_step(
        self,
        vertices_ref: np.ndarray,
        tets: np.ndarray,
        eps_r_ref: np.ndarray,
        k_thermal: np.ndarray,
        q_vol: np.ndarray,
        dirichlet_nodes: np.ndarray,
        *,
        anchor_point: np.ndarray | None = None,
        min_det_ratio: float = 0.5,
    ) -> ElectroThermalResult:
        """Compute thermal rise, CBF-guarded thermal expansion, and temperature-shifted eps_r."""
        v0 = np.asarray(vertices_ref, dtype=np.float64)
        T_node, T_tet = solve_steady_state_thermal(
            v0, tets, k_thermal, q_vol, dirichlet_nodes, t_ambient_c=self.t_ambient_c
        )
        dT_node = T_node - self.t_ambient_c
        dT_tet = T_tet - self.t_ambient_c
        ref_pt = v0.mean(axis=0) if anchor_point is None else np.asarray(anchor_point)
        raw_disp = (v0 - ref_pt[np.newaxis, :]) * (self.alpha_cte * dT_node[:, np.newaxis])
        v_new, scale, min_r = ale_cbf_morph_vertices(
            v0, tets, raw_disp, rigid_mask=None, min_det_ratio=min_det_ratio
        )
        eps_shift = np.asarray(eps_r_ref, dtype=np.complex128) * (1.0 + self.tau_eps * dT_tet)
        return ElectroThermalResult(
            t_nodes_c=T_node,
            t_tets_c=T_tet,
            max_delta_t_c=float(np.max(np.abs(dT_node))),
            vertices_morphed=v_new,
            ale_scale=scale,
            min_det_ratio=min_r,
            eps_r_shifted=eps_shift,
        )


__all__ = [
    "ElectroThermalCoupler",
    "ElectroThermalResult",
    "assemble_thermal_tet_p1",
    "assemble_thermal_tet_p1_reference",
    "solve_steady_state_thermal",
]
