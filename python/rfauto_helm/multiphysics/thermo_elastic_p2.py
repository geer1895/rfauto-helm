"""Clean-room 3D 10-node quadratic (`P2`) linear thermo-elastic structural FEA.

Replaces 0D `E * alpha * dT` proxies with full 3D `P2` elasticity + thermal eigenstrain
assembled in GIL-free `rayon`-parallel Rust (`thermo_elastic_p2.rs`, verified `<= 1e-13`
against the pure-NumPy Voigt FP64 golden reference), producing true 3D displacements,
von Mises stress, area-weighted surface RMS deformation (`surface_rms_um` for Ruze loss),
and §15.1 `multiphysics_stress.json` payloads.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.curved_tet_p2 import (
    _p2_geom_grad_shape,
    build_p2_curved_geometry_nodes,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_p3 import _KEAST_11_PTS, _KEAST_11_WTS
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES


def _p2_shape_values(bary: np.ndarray) -> np.ndarray:
    """Evaluate 10 quadratic `P2` Lagrange shape functions at barycentric points `(n_q, 4)`."""
    n_q = int(bary.shape[0])
    n_val = np.zeros((n_q, 10), dtype=np.float64)
    for k in range(4):
        lk = bary[:, k]
        n_val[:, k] = lk * (2.0 * lk - 1.0)
    for loc, (a, b) in enumerate(LOCAL_EDGES):
        n_val[:, 4 + loc] = 4.0 * bary[:, a] * bary[:, b]
    return n_val


def _isotropic_voigt_d(youngs_pa: float, poisson: float) -> np.ndarray:
    """Build exact 6x6 isotropic linear elasticity matrix `D` in Voigt `[xx,yy,zz,xy,yz,zx]`."""
    mu = float(youngs_pa) / (2.0 * (1.0 + float(poisson)))
    lam = (float(youngs_pa) * float(poisson)) / (
        (1.0 + float(poisson)) * (1.0 - 2.0 * float(poisson))
    )
    D = np.zeros((6, 6), dtype=np.float64)
    D[0:3, 0:3] = lam
    D[0, 0] = D[1, 1] = D[2, 2] = lam + 2.0 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def _expand_scalar_or_array(val: float | np.ndarray, n: int, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), dtype=np.float64)
    flat = arr.ravel()
    if flat.size != n:
        raise ValueError(f"{name} length {flat.size} != expected {n}")
    return np.ascontiguousarray(flat, dtype=np.float64)


def interpolate_p1_to_p2_nodal_field(
    tets10: np.ndarray,
    values_p1: np.ndarray,
    n_verts10: int,
) -> np.ndarray:
    """Lift a P1 corner-node scalar field (e.g. `delta_t_c`) linearly to all `P2` mid-edge nodes."""
    v1 = np.asarray(values_p1, dtype=np.float64).ravel()
    if v1.size == n_verts10:
        return np.ascontiguousarray(v1, dtype=np.float64)
    out = np.zeros(n_verts10, dtype=np.float64)
    out[: v1.size] = v1
    t10 = np.asarray(tets10, dtype=np.int64)
    for e in range(t10.shape[0]):
        nd = t10[e]
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            mid_id = int(nd[4 + loc])
            out[mid_id] = 0.5 * (out[int(nd[a])] + out[int(nd[b])])
    return out


def assemble_thermo_elastic_p2_gold_ref(
    verts10: np.ndarray,
    tets10: np.ndarray,
    youngs_pa: float | np.ndarray,
    poisson: float | np.ndarray,
    alpha_cte: float | np.ndarray,
    delta_t_nodes: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Pure-NumPy FP64 Voigt `B^T D B` golden reference for 3D 10-node `P2` thermo-elasticity."""
    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    n_v = int(v10.shape[0])
    n_t = int(t10.shape[0])
    n_dofs = 3 * n_v

    e_arr = _expand_scalar_or_array(youngs_pa, n_t, "youngs_pa")
    nu_arr = _expand_scalar_or_array(poisson, n_t, "poisson")
    a_arr = _expand_scalar_or_array(alpha_cte, n_t, "alpha_cte")
    dt_arr = _expand_scalar_or_array(delta_t_nodes, n_v, "delta_t_nodes")

    n_q_vals = _p2_shape_values(_KEAST_11_PTS)  # (11, 10)
    dn_q_vals = _p2_geom_grad_shape(_KEAST_11_PTS)  # (11, 10, 3)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    rhs = np.zeros(n_dofs, dtype=np.float64)
    ii, jj = np.meshgrid(np.arange(30), np.arange(30), indexing="ij")
    ii_f, jj_f = ii.ravel(), jj.ravel()
    eps_unit = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]
        dt_loc = dt_arr[nd]
        D_e = _isotropic_voigt_d(float(e_arr[e]), float(nu_arr[e]))
        K_loc = np.zeros((30, 30), dtype=np.float64)
        f_loc = np.zeros(30, dtype=np.float64)
        for q in range(len(_KEAST_11_WTS)):
            J = coords.T @ dn_q_vals[q]
            det_j = float(np.linalg.det(J))
            if abs(det_j) <= 1e-36:
                raise ValueError(f"Degenerate P2 tetrahedron {e}")
            J_inv = np.linalg.inv(J)
            g = dn_q_vals[q] @ J_inv  # (10, 3) physical gradients J^{-T} dn_q
            wq = float(_KEAST_11_WTS[q]) * (abs(det_j) / 6.0)

            B = np.zeros((6, 30), dtype=np.float64)
            for a in range(10):
                gx, gy, gz = float(g[a, 0]), float(g[a, 1]), float(g[a, 2])
                c = 3 * a
                B[0, c] = gx
                B[1, c + 1] = gy
                B[2, c + 2] = gz
                B[3, c] = gy
                B[3, c + 1] = gx
                B[4, c + 1] = gz
                B[4, c + 2] = gy
                B[5, c] = gz
                B[5, c + 2] = gx

            dt_q = float(np.dot(n_q_vals[q], dt_loc))
            eps_th = (float(a_arr[e]) * dt_q) * eps_unit
            K_loc += wq * (B.T @ D_e @ B)
            f_loc += wq * (B.T @ (D_e @ eps_th))

        gd = np.empty(30, dtype=np.int64)
        for a in range(10):
            gd[3 * a] = 3 * int(nd[a])
            gd[3 * a + 1] = 3 * int(nd[a]) + 1
            gd[3 * a + 2] = 3 * int(nd[a]) + 2
        rows.append(gd[ii_f])
        cols.append(gd[jj_f])
        vals.append(K_loc.ravel())
        rhs[gd] += f_loc

    K = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_dofs, n_dofs),
        dtype=np.float64,
    )
    K.sum_duplicates()
    return K, rhs


def assemble_thermo_elastic_p2(
    verts10: np.ndarray,
    tets10: np.ndarray,
    youngs_pa: float | np.ndarray,
    poisson: float | np.ndarray,
    alpha_cte: float | np.ndarray,
    delta_t_nodes: np.ndarray,
    *,
    use_rust: bool = True,
) -> tuple[sparse.csr_matrix, np.ndarray, str]:
    """Assemble 3D 10-node `P2` thermo-elastic `(K_el, f_th)` using Rust `rayon` when built."""
    v10 = np.ascontiguousarray(verts10, dtype=np.float64)
    t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    n_v = int(v10.shape[0])
    n_t = int(t10.shape[0])
    e_arr = _expand_scalar_or_array(youngs_pa, n_t, "youngs_pa")
    nu_arr = _expand_scalar_or_array(poisson, n_t, "poisson")
    a_arr = _expand_scalar_or_array(alpha_cte, n_t, "alpha_cte")
    dt_arr = _expand_scalar_or_array(delta_t_nodes, n_v, "delta_t_nodes")

    if use_rust and n_t > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_thermo_elastic_p2_csr_rs", None)
            if rs_fn is not None:
                out = rs_fn(v10, t10, e_arr, nu_arr, a_arr, dt_arr)
                n_dofs = int(out["n_dofs"])
                K_rs = sparse.csr_matrix(
                    (out["data"], out["indices"], out["indptr"]),
                    shape=(n_dofs, n_dofs),
                    dtype=np.float64,
                )
                return K_rs, np.asarray(out["rhs"], dtype=np.float64), "rust_rayon"
        except ImportError:
            pass

    K_py, rhs_py = assemble_thermo_elastic_p2_gold_ref(v10, t10, e_arr, nu_arr, a_arr, dt_arr)
    return K_py, rhs_py, "python_ref"


def eval_thermo_elastic_p2_stress(
    verts10: np.ndarray,
    tets10: np.ndarray,
    youngs_pa: float | np.ndarray,
    poisson: float | np.ndarray,
    alpha_cte: float | np.ndarray,
    delta_t_nodes: np.ndarray,
    u_dofs: np.ndarray,
    *,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Evaluate exact per-element Cauchy stress (Voigt Pa) and von Mises stress (MPa)."""
    v10 = np.ascontiguousarray(verts10, dtype=np.float64)
    t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    n_v = int(v10.shape[0])
    n_t = int(t10.shape[0])
    e_arr = _expand_scalar_or_array(youngs_pa, n_t, "youngs_pa")
    nu_arr = _expand_scalar_or_array(poisson, n_t, "poisson")
    a_arr = _expand_scalar_or_array(alpha_cte, n_t, "alpha_cte")
    dt_arr = _expand_scalar_or_array(delta_t_nodes, n_v, "delta_t_nodes")
    u_arr = np.ascontiguousarray(u_dofs, dtype=np.float64).ravel()

    if use_rust and n_t > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "eval_thermo_elastic_p2_stress_rs", None)
            if rs_fn is not None:
                out = rs_fn(v10, t10, e_arr, nu_arr, a_arr, dt_arr, u_arr)
                return {
                    "stress_voigt_pa": np.asarray(out["stress_voigt_pa"], dtype=np.float64),
                    "von_mises_centroid_mpa": np.asarray(
                        out["von_mises_centroid_mpa"], dtype=np.float64
                    ),
                    "von_mises_elem_max_mpa": np.asarray(
                        out["von_mises_elem_max_mpa"], dtype=np.float64
                    ),
                    "von_mises_max_mpa": float(out["von_mises_max_mpa"]),
                }
        except ImportError:
            pass

    # Pure-Python fallback
    s5 = float(np.sqrt(5.0))
    ak = (5.0 + 3.0 * s5) / 20.0
    bk = (5.0 - s5) / 20.0
    eval_pts = np.array(
        [
            [0.25, 0.25, 0.25, 0.25],
            [ak, bk, bk, bk],
            [bk, ak, bk, bk],
            [bk, bk, ak, bk],
            [bk, bk, bk, ak],
        ],
        dtype=np.float64,
    )
    n_pts = _p2_shape_values(eval_pts)
    dn_pts = _p2_geom_grad_shape(eval_pts)
    sig_cen = np.zeros((n_t, 6), dtype=np.float64)
    vm_cen = np.zeros(n_t, dtype=np.float64)
    vm_emax = np.zeros(n_t, dtype=np.float64)
    eps_unit = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for e in range(n_t):
        nd = t10[e]
        coords = v10[nd]
        dt_loc = dt_arr[nd]
        u_loc = u_arr.reshape(n_v, 3)[nd]
        D_e = _isotropic_voigt_d(float(e_arr[e]), float(nu_arr[e]))
        m_vm = 0.0
        for pi in range(5):
            J = coords.T @ dn_pts[pi]
            g = dn_pts[pi] @ np.linalg.inv(J)
            exx = float(np.dot(g[:, 0], u_loc[:, 0]))
            eyy = float(np.dot(g[:, 1], u_loc[:, 1]))
            ezz = float(np.dot(g[:, 2], u_loc[:, 2]))
            gxy = float(np.dot(g[:, 1], u_loc[:, 0]) + np.dot(g[:, 0], u_loc[:, 1]))
            gyz = float(np.dot(g[:, 2], u_loc[:, 1]) + np.dot(g[:, 1], u_loc[:, 2]))
            gzx = float(np.dot(g[:, 2], u_loc[:, 0]) + np.dot(g[:, 0], u_loc[:, 2]))
            dt_p = float(np.dot(n_pts[pi], dt_loc))
            eps_tot = np.array([exx, eyy, ezz, gxy, gyz, gzx])
            eps_mech = eps_tot - (float(a_arr[e]) * dt_p) * eps_unit
            sig = D_e @ eps_mech
            vm_mpa = (
                float(
                    np.sqrt(
                        0.5
                        * (
                            (sig[0] - sig[1]) ** 2
                            + (sig[1] - sig[2]) ** 2
                            + (sig[2] - sig[0]) ** 2
                            + 6.0 * (sig[3] ** 2 + sig[4] ** 2 + sig[5] ** 2)
                        )
                    )
                )
                * 1e-6
            )
            if pi == 0:
                sig_cen[e] = sig
                vm_cen[e] = vm_mpa
            if vm_mpa > m_vm:
                m_vm = vm_mpa
        vm_emax[e] = m_vm

    return {
        "stress_voigt_pa": sig_cen,
        "von_mises_centroid_mpa": vm_cen,
        "von_mises_elem_max_mpa": vm_emax,
        "von_mises_max_mpa": float(np.max(vm_emax)) if n_t > 0 else 0.0,
    }


def _extract_exterior_tris(tets4: np.ndarray) -> np.ndarray:
    """Return all boundary triangles belonging to exactly one tetrahedron."""
    face_counts: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for e in range(tets4.shape[0]):
        nd = tets4[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            key = tuple(sorted(tri))
            face_counts[(key[0], key[1], key[2])].append(e)
    ext = [list(k) for k, owners in face_counts.items() if len(owners) == 1]
    return np.asarray(ext, dtype=np.int64) if ext else np.zeros((0, 3), dtype=np.int64)


def _compute_surface_rms_um(
    verts: np.ndarray,
    u_nodes_m: np.ndarray,
    surface_tris: np.ndarray,
) -> tuple[float, float]:
    """Compute area-weighted surface normal RMS & total displacement RMS in micrometers."""
    if surface_tris.shape[0] == 0:
        u_mag = np.linalg.norm(u_nodes_m, axis=1)
        rms = float(np.sqrt(np.mean(u_mag**2))) * 1e6 if u_mag.size > 0 else 0.0
        return rms, rms

    tot_area = 0.0
    int_un_sq = 0.0
    int_u_sq = 0.0
    for ti in range(surface_tris.shape[0]):
        i0, i1, i2 = int(surface_tris[ti, 0]), int(surface_tris[ti, 1]), int(surface_tris[ti, 2])
        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        nv = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nv))
        if nl <= 1e-24:
            continue
        area = 0.5 * nl
        n_hat = nv / nl
        u_tri = u_nodes_m[[i0, i1, i2]]
        un = u_tri @ n_hat
        tot_area += area
        int_un_sq += area * float(np.mean(un**2))
        int_u_sq += area * float(np.mean(np.sum(u_tri**2, axis=1)))

    if tot_area <= 1e-30:
        return 0.0, 0.0
    return (
        float(np.sqrt(int_un_sq / tot_area)) * 1e6,
        float(np.sqrt(int_u_sq / tot_area)) * 1e6,
    )


def _build_minimal_rigid_body_constraint_matrix(
    verts10: np.ndarray,
    n_corner: int,
) -> tuple[sparse.csr_matrix, int]:
    """Build exact 6-row statically determinate zero-reaction rigid-body constraint matrix `R`.

    Selects 3 well-separated non-collinear corner nodes `(p0, p1, p2)` with orthonormal basis
    `(e1, e2, e3)` and enforces:
      `u(p0) = 0`, `u(p1) . e2 = 0`, `u(p1) . e3 = 0`, `u(p2) . e3 = 0`.
    Free uniform thermal expansion `u(x) = alpha * dT * (x - p0)` satisfies `R u == 0` identically!
    """
    n_v = int(verts10.shape[0])
    n_dofs = 3 * n_v
    vc = verts10[:n_corner]
    i0 = 0
    p0 = vc[i0]
    d1 = np.linalg.norm(vc - p0[np.newaxis, :], axis=1)
    i1 = int(np.argmax(d1))
    e1_vec = vc[i1] - p0
    e1 = e1_vec / max(float(np.linalg.norm(e1_vec)), 1e-30)

    # Pick i2 maximizing perpendicular distance from line (p0, p1)
    rel = vc - p0[np.newaxis, :]
    cross_n = np.linalg.norm(np.cross(rel, e1[np.newaxis, :]), axis=1)
    i2 = int(np.argmax(cross_n))
    if float(cross_n[i2]) <= 1e-18:
        raise ValueError("All mesh vertices are collinear; cannot constrain rigid-body motion")
    e3_vec = np.cross(e1, vc[i2] - p0)
    e3 = e3_vec / float(np.linalg.norm(e3_vec))
    e2 = np.cross(e3, e1)

    rows: list[int] = [0, 1, 2]
    cols: list[int] = [3 * i0, 3 * i0 + 1, 3 * i0 + 2]
    vals: list[float] = [1.0, 1.0, 1.0]
    for c in range(3):
        rows.append(3)
        cols.append(3 * i1 + c)
        vals.append(float(e2[c]))
        rows.append(4)
        cols.append(3 * i1 + c)
        vals.append(float(e3[c]))
        rows.append(5)
        cols.append(3 * i2 + c)
        vals.append(float(e3[c]))

    R = sparse.csr_matrix((vals, (rows, cols)), shape=(6, n_dofs), dtype=np.float64)
    return R, i0


@dataclass(slots=True)
class ThermoElasticP2Result:
    """Full 3D `P2` thermo-elastic structural FEA solution and §15.1 stress metrics."""

    verts10: np.ndarray
    tets10: np.ndarray
    displacement_nodes_m: np.ndarray  # (n_verts10, 3)
    displacement_corners_m: np.ndarray  # (n_corners, 3)
    stress_voigt_pa: np.ndarray  # (n_tets, 6)
    von_mises_centroid_mpa: np.ndarray
    von_mises_elem_max_mpa: np.ndarray
    von_mises_max_mpa: float
    max_displacement_um: float
    surface_rms_um: float
    surface_total_rms_um: float
    t_max_c: float
    yield_strength_mpa: float
    safety_factor: float
    freq_hz: float
    delta_f0_hz: float
    thermal_mode: Literal["steady", "transient", "radiation", "cht"]
    converged: bool
    backend: str
    anchor_node: int = 0

    def to_multiphysics_stress_payload(
        self,
        *,
        delta_f0_hz: float | None = None,
        freq_hz: float | None = None,
        thermal_mode: Literal["steady", "transient", "radiation", "cht"] | None = None,
    ) -> dict[str, Any]:
        """Serialize to §15.1 + W13 `.rfpack.zip` `multiphysics_stress.json` contract payload."""
        return {
            "schema_version": "1.0",
            "t_max_c": float(self.t_max_c),
            "von_mises_max_mpa": float(self.von_mises_max_mpa),
            "max_displacement_um": float(self.max_displacement_um),
            "surface_rms_um": float(self.surface_rms_um),
            "delta_f0_hz": float(self.delta_f0_hz if delta_f0_hz is None else delta_f0_hz),
            "converged": bool(self.converged),
            "freq_hz": float(self.freq_hz if freq_hz is None else freq_hz),
            "yield_strength_mpa": float(self.yield_strength_mpa),
            "safety_factor": float(self.safety_factor),
            "thermal_mode": str(self.thermal_mode if thermal_mode is None else thermal_mode),
            "source": "3d_p2_thermo_elastic_fea",
            "backend": str(self.backend),
        }


def solve_thermo_elastic_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    delta_t_nodes_c: np.ndarray,
    *,
    youngs_modulus_pa: float | np.ndarray = 117.0e9,
    poisson_ratio: float | np.ndarray = 0.34,
    alpha_cte_per_c: float | np.ndarray = 1.7e-5,
    yield_strength_mpa: float = 210.0,
    fixed_nodes: np.ndarray | None = None,
    dirichlet_dofs: np.ndarray | None = None,
    dirichlet_values: np.ndarray | None = None,
    surface_tris: np.ndarray | None = None,
    t_ambient_c: float = 25.0,
    freq_hz: float = 10.0e9,
    delta_f0_hz: float = 0.0,
    thermal_mode: Literal["steady", "transient", "radiation", "cht"] = "steady",
    verts10: np.ndarray | None = None,
    tets10: np.ndarray | None = None,
    use_rust: bool = True,
) -> ThermoElasticP2Result:
    """Solve 3D 10-node `P2` linear thermo-elastic structural FEA on a tetrahedral mesh.

    Supports arbitrary Dirichlet displacement constraints (`fixed_nodes` or `dirichlet_dofs`);
    when neither is supplied, applies exact statically determinate 6-DOF rigid-body constraints
    so uniform thermal expansion produces zero artificial stress (`< 1e-9 MPa`).
    """
    v4 = np.asarray(vertices, dtype=np.float64)
    t4 = np.asarray(tets, dtype=np.int64)
    n_corner = int(v4.shape[0])

    if verts10 is not None and tets10 is not None:
        v10 = np.ascontiguousarray(verts10, dtype=np.float64)
        t10 = np.ascontiguousarray(tets10, dtype=np.int64)
    else:
        v10, t10 = build_p2_curved_geometry_nodes(v4, t4)

    n_v10 = int(v10.shape[0])
    n_dofs = 3 * n_v10
    dt10 = interpolate_p1_to_p2_nodal_field(t10, delta_t_nodes_c, n_v10)

    K_el, f_th, backend = assemble_thermo_elastic_p2(
        v10,
        t10,
        youngs_modulus_pa,
        poisson_ratio,
        alpha_cte_per_c,
        dt10,
        use_rust=use_rust,
    )

    fixed_dof_map: dict[int, float] = {}
    if fixed_nodes is not None and np.asarray(fixed_nodes).size > 0:
        for gn in np.asarray(fixed_nodes, dtype=np.int64).ravel():
            gni = int(gn)
            fixed_dof_map[3 * gni] = 0.0
            fixed_dof_map[3 * gni + 1] = 0.0
            fixed_dof_map[3 * gni + 2] = 0.0
    if dirichlet_dofs is not None and np.asarray(dirichlet_dofs).size > 0:
        dd = np.asarray(dirichlet_dofs, dtype=np.int64).ravel()
        dv = (
            np.zeros(dd.size, dtype=np.float64)
            if dirichlet_values is None
            else np.asarray(dirichlet_values, dtype=np.float64).ravel()
        )
        for idx, val in zip(dd, dv, strict=True):
            fixed_dof_map[int(idx)] = float(val)

    anchor_node = 0
    if not fixed_dof_map:
        # Statically determinate 6-DOF bordered Lagrange-multiplier rigid-body elimination
        R_rb, anchor_node = _build_minimal_rigid_body_constraint_matrix(v10, n_corner)
        k_scale = max(float(np.mean(np.abs(K_el.diagonal()))), 1.0)
        R_s = k_scale * R_rb
        zero6 = sparse.csr_matrix((6, 6), dtype=np.float64)
        aug = sparse.bmat([[K_el, R_s.T], [R_s, zero6]], format="csc")
        rhs_aug = np.concatenate([f_th, np.zeros(6, dtype=np.float64)])
        sol_aug = np.asarray(spla.spsolve(aug, rhs_aug), dtype=np.float64)
        u_dofs = sol_aug[:n_dofs]
    else:
        u_dofs = np.zeros(n_dofs, dtype=np.float64)
        fixed_mask = np.zeros(n_dofs, dtype=bool)
        for di, dv_i in fixed_dof_map.items():
            fixed_mask[di] = True
            u_dofs[di] = dv_i
        free = np.flatnonzero(~fixed_mask)
        if free.size > 0:
            rhs_mod = f_th - K_el @ u_dofs
            K_ff = K_el[free, :][:, free].tocsc()
            u_dofs[free] = np.asarray(spla.spsolve(K_ff, rhs_mod[free]), dtype=np.float64)

    converged = bool(np.all(np.isfinite(u_dofs)))
    stress = eval_thermo_elastic_p2_stress(
        v10,
        t10,
        youngs_modulus_pa,
        poisson_ratio,
        alpha_cte_per_c,
        dt10,
        u_dofs,
        use_rust=use_rust,
    )

    u_nodes = u_dofs.reshape(n_v10, 3)
    u_corners = u_nodes[:n_corner]
    max_disp_um = float(np.max(np.linalg.norm(u_nodes, axis=1))) * 1e6 if n_v10 > 0 else 0.0
    s_tris = (
        np.asarray(surface_tris, dtype=np.int64)
        if surface_tris is not None
        else _extract_exterior_tris(t4)
    )
    surf_rms_um, surf_tot_rms_um = _compute_surface_rms_um(v4, u_corners, s_tris)
    vm_max = float(stress["von_mises_max_mpa"])
    y_mpa = float(yield_strength_mpa)
    sf = float(min(y_mpa / max(vm_max, 1e-12), 1.0e6))
    t_max_c = float(t_ambient_c + float(np.max(dt10))) if dt10.size > 0 else float(t_ambient_c)

    return ThermoElasticP2Result(
        verts10=v10,
        tets10=t10,
        displacement_nodes_m=u_nodes,
        displacement_corners_m=u_corners,
        stress_voigt_pa=stress["stress_voigt_pa"],
        von_mises_centroid_mpa=stress["von_mises_centroid_mpa"],
        von_mises_elem_max_mpa=stress["von_mises_elem_max_mpa"],
        von_mises_max_mpa=vm_max,
        max_displacement_um=max_disp_um,
        surface_rms_um=surf_rms_um,
        surface_total_rms_um=surf_tot_rms_um,
        t_max_c=t_max_c,
        yield_strength_mpa=y_mpa,
        safety_factor=sf,
        freq_hz=float(freq_hz),
        delta_f0_hz=float(delta_f0_hz),
        thermal_mode=thermal_mode,
        converged=converged,
        backend=backend,
        anchor_node=anchor_node,
    )


__all__ = [
    "ThermoElasticP2Result",
    "assemble_thermo_elastic_p2",
    "assemble_thermo_elastic_p2_gold_ref",
    "eval_thermo_elastic_p2_stress",
    "interpolate_p1_to_p2_nodal_field",
    "solve_thermo_elastic_p2",
]
