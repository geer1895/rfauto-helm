"""General 2D arbitrary-cross-section `p=2` `H(curl) x H^1` vector wave-port eigenmode solver.

Matches the exact tangential trace space of the 3D 20-DOF hierarchical `p=2` Nedelec tetrahedron:
- 8 vector basis functions per triangle:
  * 3 order-1 Whitney edge modes `w_ab^(0) = sgn * (L_a grad L_b - L_b grad L_a)`
  * 3 order-2 gradient edge modes `w_uv^(1) = L_u grad L_v + L_v grad L_u` (`curl_t = 0`)
  * 2 order-2 face modes (`i < j < k`):
      `f_1 = L_i (L_j grad L_k - L_k grad L_j)`, `f_2 = L_j (L_k grad L_i - L_i grad L_k)`
- 6 `P2` scalar Lagrange modes per triangle for axial `e_z`:
  * 3 vertex modes `L_a (2 L_a - 1)` + 3 edge-midpoint modes `4 L_a L_b`.

Uses the exact 7-point positive-weight Dunavant degree-5 rule (exact for all degree-4 products).
Strictly non-conjugate bilinear normalization `int (e_t . g_t) dS = 1` (ZERO `.vdot`, Iron Rule 1).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS
from rfauto_helm.solver.bilin import bilin_dot

MU0_H_PER_M = 4.0e-7 * np.pi
_LOCAL_TRI_EDGES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 0))


@dataclass(slots=True, frozen=True)
class PortImpedanceInfo:
    """Modal characteristic impedance metrics computed from 2D `p=2` port eigenfields."""

    z_pi_ohm: complex | None
    z_pv_ohm: complex | None
    z_vi_ohm: complex | None
    power_w: float
    current_a: complex | None
    voltage_v: complex | None
    n_conductor_islands: int
    z0_recommended_ohm: float | None
    z_consistency_rel: float | None = None


def _cross2d(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass(slots=True)
class PortMode2DFEM:
    """Computed `p=2` 2D vector wave-port mode on an arbitrary planar triangular port mesh."""

    freq_hz: float
    beta: complex
    eps_eff: complex
    u_hat: np.ndarray  # (3,)
    v_hat: np.ndarray  # (3,)
    n_hat: np.ndarray  # (3,)
    origin: np.ndarray  # (3,)
    local_verts_2d: np.ndarray  # (n_pv, 2)
    local_tris: np.ndarray  # (n_pt, 3)
    tri_vec_dofs: np.ndarray  # (n_pt, 8)
    tri_edge_signs: np.ndarray  # (n_pt, 3)
    tri_sca_dofs: np.ndarray  # (n_pt, 6)
    tri_inv_mu_r: np.ndarray  # (n_pt,) complex128
    e_t_full: np.ndarray  # (n_vec,) complex128
    e_z_full: np.ndarray  # (n_sca,) complex128
    tri_lookup: dict[tuple[int, int, int], int]

    def _eval_on_tri(
        self,
        local_ti: int,
        bary: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate tangential `(e_t, g_t)` 3D vectors at `(n_q, 3)` barycentric points on a tri."""
        tri = self.local_tris[local_ti]
        uv = self.local_verts_2d[tri]  # (3, 2)
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = uv
        grad_l = np.linalg.inv(mat)[1:, :].T  # (3, 2)
        n_q = int(bary.shape[0])

        et_2d = np.zeros((n_q, 2), dtype=np.complex128)
        gz_2d = np.zeros((n_q, 2), dtype=np.complex128)
        vd = self.tri_vec_dofs[local_ti]
        sd = self.tri_sca_dofs[local_ti]

        # 3 order-1 + 3 order-2 edge modes
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            sgn = float(self.tri_edge_signs[local_ti, loc])
            et_2d += (self.e_t_full[int(vd[loc])] * sgn) * (
                bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a]
            )
            i0, i1 = (a, b) if sgn > 0.0 else (b, a)
            et_2d += self.e_t_full[int(vd[3 + loc])] * (
                bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
            )

        # 2 order-2 face modes (vertices sorted by local_tris global-aligned id)
        trip = sorted((0, 1, 2), key=lambda k: int(tri[k]))
        i0, i1, i2 = trip[0], trip[1], trip[2]
        l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
        g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
        et_2d += self.e_t_full[int(vd[6])] * (l0 * (l1 * g2 - l2 * g1))
        et_2d += self.e_t_full[int(vd[7])] * (l1 * (l2 * g0 - l0 * g2))

        # Gradient of P2 scalar axial mode `e_z`
        for k in range(3):
            gz_2d += (
                self.e_z_full[int(sd[k])]
                * (4.0 * bary[:, k : k + 1] - 1.0)
                * grad_l[k][np.newaxis, :]
            )
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            gz_2d += self.e_z_full[int(sd[3 + loc])] * (
                4.0 * (bary[:, b : b + 1] * grad_l[a] + bary[:, a : a + 1] * grad_l[b])
            )

        imu = self.tri_inv_mu_r[local_ti]
        gt_2d = imu * (et_2d + gz_2d)
        et_3d = et_2d[:, 0:1] * self.u_hat + et_2d[:, 1:2] * self.v_hat
        gt_3d = gt_2d[:, 0:1] * self.u_hat + gt_2d[:, 1:2] * self.v_hat
        return et_3d, gt_3d


def _build_port_frame(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute deterministic orthonormal planar frame `(origin, u_hat, v_hat, n_hat)`."""
    origin = pts.mean(axis=0)
    centered = pts - origin
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n_hat = np.asarray(vt[2], dtype=np.float64).copy()
    n_hat = n_hat / max(float(np.linalg.norm(n_hat)), 1e-30)
    ax = int(np.argmax(np.abs(n_hat)))
    if n_hat[ax] < 0.0:
        n_hat = -n_hat
    if abs(n_hat[ax]) > 1.0 - 1e-10:
        n_hat = np.zeros(3, dtype=np.float64)
        n_hat[ax] = 1.0
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(n_hat[0]) < 0.9 else np.array(
        [0.0, 1.0, 0.0], dtype=np.float64
    )
    u_hat = ref - float(np.dot(ref, n_hat)) * n_hat
    u_hat = u_hat / max(float(np.linalg.norm(u_hat)), 1e-30)
    v_hat = np.cross(n_hat, u_hat)
    v_hat = v_hat / max(float(np.linalg.norm(v_hat)), 1e-30)
    return origin, u_hat, v_hat, n_hat


@dataclass(slots=True)
class _Port2DAssembly:
    """Frequency-independent 2D `p=2` mixed `H(curl) x H^1` waveport operators."""

    S_tt: sparse.csr_matrix
    T_tt: sparse.csr_matrix
    M_tt: sparse.csr_matrix
    B_tz: sparse.csr_matrix
    S_zz: sparse.csr_matrix
    T_zz: sparse.csr_matrix
    free_v: np.ndarray
    free_s: np.ndarray
    n_vec: int
    n_sca: int
    eps_t: np.ndarray
    imu_t: np.ndarray
    local_to_global: np.ndarray
    uv: np.ndarray
    local_tris: np.ndarray
    tri_vec_dofs: np.ndarray
    tri_edge_signs: np.ndarray
    tri_sca_dofs: np.ndarray
    tri_lookup: dict[tuple[int, int, int], int]
    origin: np.ndarray
    u_hat: np.ndarray
    v_hat: np.ndarray
    n_hat: np.ndarray
    n_pec_edges: int
    pec_edge_flags: np.ndarray
    edge_local_pairs: tuple[tuple[int, int], ...]
    outer_rim_bc: Literal["pec", "pmc", "abc"] = "pec"
    uv6: np.ndarray | None = None
    local_tris6: np.ndarray | None = None


def extract_curved_port_edge_midpoints(
    verts10: np.ndarray,
    tets10: np.ndarray,
    port_tris: np.ndarray,
) -> np.ndarray:
    """Extract 3D curved edge midpoints `(n_pt, 3, 3)` for edges `[(0,1), (1,2), (2,0)]`."""
    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    tris = np.asarray(port_tris, dtype=np.int64)
    # Standard 10-node tet local edge -> midpoint index (4..9) matching curved_tet_p2.py
    tet_edges = ((0, 1, 4), (0, 2, 5), (0, 3, 6), (1, 2, 7), (1, 3, 8), (2, 3, 9))
    edge_mid_id: dict[tuple[int, int], int] = {}
    for row in t10:
        for a, b, m in tet_edges:
            va, vb = int(row[a]), int(row[b])
            key = (va, vb) if va < vb else (vb, va)
            if key not in edge_mid_id:
                edge_mid_id[key] = int(row[m])
    n_pt = int(tris.shape[0])
    mids = np.empty((n_pt, 3, 3), dtype=np.float64)
    for ti in range(n_pt):
        for loc, (ea, eb) in enumerate(_LOCAL_TRI_EDGES):
            va, vb = int(tris[ti, ea]), int(tris[ti, eb])
            key = (va, vb) if va < vb else (vb, va)
            mid_idx = edge_mid_id.get(key)
            if mid_idx is not None:
                mids[ti, loc] = v10[mid_idx]
            else:
                mids[ti, loc] = 0.5 * (v10[va] + v10[vb])
    return mids


def coax_bessel_cutoffs(
    r_inner_m: float,
    r_outer_m: float,
    *,
    eps_r: float = 1.0,
    mu_r: float = 1.0,
    max_m: int = 2,
    max_p: int = 2,
) -> list[dict[str, Any]]:
    """Exact analytical coaxial `TE_{m,p}` / `TM_{m,p}` cutoffs via Bessel roots.

    Strictly for external standard coaxial waveports (`T-08`).
    """
    from scipy.optimize import brentq
    from scipy.special import jv, jvp, yv, yvp

    a = float(r_inner_m)
    b = float(r_outer_m)
    if a <= 0.0 or b <= a:
        raise ValueError(f"Coax radii must satisfy 0 < r_inner < r_outer, got a={a}, b={b}")
    ratio = b / a
    c_med = C0_M_PER_S / float(np.sqrt(max(float(eps_r) * float(mu_r), 1.0e-12)))

    modes: list[dict[str, Any]] = [
        {"kind": "TEM", "m": 0, "p": 0, "kc_rad_per_m": 0.0, "fc_hz": 0.0}
    ]

    def _find_roots(fn: Any, x_max: float, n_roots: int) -> list[float]:
        xs = np.linspace(1.0e-3, x_max, 2500)
        vals = fn(xs)
        roots: list[float] = []
        for i in range(xs.size - 1):
            v0, v1 = float(vals[i]), float(vals[i + 1])
            if not (np.isfinite(v0) and np.isfinite(v1)):
                continue
            if v0 * v1 < 0.0:
                r = float(brentq(fn, float(xs[i]), float(xs[i + 1]), xtol=1.0e-13, rtol=1.0e-13))
                roots.append(r)
                if len(roots) >= n_roots:
                    break
        return roots

    x_upper = max(12.0, (max_m + max_p + 2.5) * np.pi / max(ratio - 1.0, 0.25))
    for m in range(0, max_m + 1):
        # TE_{m,p}: J_m'(x) Y_m'(x*b/a) - J_m'(x*b/a) Y_m'(x) = 0
        def _te_eq(x: Any, _m: int = m) -> Any:
            return jvp(_m, x) * yvp(_m, x * ratio) - jvp(_m, x * ratio) * yvp(_m, x)

        for p_idx, x_r in enumerate(_find_roots(_te_eq, x_upper, max_p), start=1):
            kc = x_r / a
            modes.append(
                {
                    "kind": "TE",
                    "m": m,
                    "p": p_idx,
                    "kc_rad_per_m": float(kc),
                    "fc_hz": float(kc * c_med / (2.0 * np.pi)),
                }
            )
        # TM_{m,p}: J_m(x) Y_m(x*b/a) - J_m(x*b/a) Y_m(x) = 0
        def _tm_eq(x: Any, _m: int = m) -> Any:
            return jv(_m, x) * yv(_m, x * ratio) - jv(_m, x * ratio) * yv(_m, x)

        for p_idx, x_r in enumerate(_find_roots(_tm_eq, x_upper, max_p), start=1):
            kc = x_r / a
            modes.append(
                {
                    "kind": "TM",
                    "m": m,
                    "p": p_idx,
                    "kc_rad_per_m": float(kc),
                    "fc_hz": float(kc * c_med / (2.0 * np.pi)),
                }
            )
    modes.sort(key=lambda item: float(item["fc_hz"]))
    return modes


def assemble_curved_coax_tem_rhs_p2(
    verts10: np.ndarray,
    tets10: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    n_dofs: int,
    tri_to_tet: dict[tuple[int, int, int], int],
    port_tris: np.ndarray,
    *,
    center_xy: tuple[float, float] = (0.0, 0.0),
    r_inner_m: float,
    r_outer_m: float,
    axis_idx: tuple[int, int] = (0, 1),
) -> np.ndarray:
    """Assemble exact curved-`p=2` non-conjugate bilinear RHS `b_p = int_Gamma phi_t . e_TEM dS`.

    Projects the exact analytical power-normalized coaxial TEM field
    `e_TEM(r) = r_hat / (r * sqrt(2*pi*ln(b/a)))` onto the curved 10-node tet boundary faces
    using exact 3D surface covariant Piola mapping and 7-point Dunavant quadrature.
    Strictly zero `.vdot(` (Iron Rule 1).
    """
    def _tet10_grad_bary(coords10: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, float]:
        l0, l1, l2, l3 = float(bary[0]), float(bary[1]), float(bary[2]), float(bary[3])
        # Derivatives of 10-node quadratic tet Lagrange functions w.r.t. (l1, l2, l3)
        # Vertex ordering: 0..3; midpoints: (0,1)=4, (0,2)=5, (0,3)=6, (1,2)=7, (1,3)=8, (2,3)=9
        d0 = -(4.0 * l0 - 1.0)
        d_l1 = np.array(
            [
                d0,
                4.0 * l1 - 1.0,
                0.0,
                0.0,
                4.0 * (l0 - l1),
                -4.0 * l2,
                -4.0 * l3,
                4.0 * l2,
                4.0 * l3,
                0.0,
            ],
            dtype=np.float64,
        )
        d_l2 = np.array(
            [
                d0,
                0.0,
                4.0 * l2 - 1.0,
                0.0,
                -4.0 * l1,
                4.0 * (l0 - l2),
                -4.0 * l3,
                4.0 * l1,
                0.0,
                4.0 * l3,
            ],
            dtype=np.float64,
        )
        d_l3 = np.array(
            [
                d0,
                0.0,
                0.0,
                4.0 * l3 - 1.0,
                -4.0 * l1,
                -4.0 * l2,
                4.0 * (l0 - l3),
                0.0,
                4.0 * l1,
                4.0 * l2,
            ],
            dtype=np.float64,
        )
        jac = np.column_stack([d_l1 @ coords10, d_l2 @ coords10, d_l3 @ coords10])
        det_j = float(np.linalg.det(jac))
        g123 = np.linalg.solve(jac.T, np.eye(3, dtype=np.float64))
        grads = np.empty((4, 3), dtype=np.float64)
        grads[1:] = g123.T
        grads[0] = -(grads[1] + grads[2] + grads[3])
        return grads, det_j

    v10 = np.asarray(verts10, dtype=np.float64)
    t10 = np.asarray(tets10, dtype=np.int64)
    edofs = np.asarray(elem_dofs, dtype=np.int64)
    esigns = np.asarray(elem_signs, dtype=np.float64)
    tris = np.asarray(port_tris, dtype=np.int64)

    a = float(r_inner_m)
    b = float(r_outer_m)
    norm_fac = 1.0 / float(np.sqrt(2.0 * np.pi * np.log(b / a)))
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ax0, ax1 = int(axis_idx[0]), int(axis_idx[1])

    # Local faces of a tet: (a, b, c) with midpoint indices (m_ab, m_ac, m_bc)
    tet_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    tet_face_edges = ((0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5))
    tet_edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    face_mid_map = {
        (0, 1): 4,
        (0, 2): 5,
        (0, 3): 6,
        (1, 2): 7,
        (1, 3): 8,
        (2, 3): 9,
    }

    b_vec = np.zeros(int(n_dofs), dtype=np.complex128)
    for ti in range(tris.shape[0]):
        tn = (int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2]))
        sg = tuple(sorted(tn))
        e_idx = tri_to_tet.get((sg[0], sg[1], sg[2]))
        if e_idx is None:
            continue
        row10 = t10[e_idx]
        coords10 = v10[row10]
        # Locate local face index matching `sg`
        fl_found = -1
        for fl, (fa, fb, fc) in enumerate(tet_faces):
            fsg = tuple(sorted((int(row10[fa]), int(row10[fb]), int(row10[fc]))))
            if fsg == sg:
                fl_found = fl
                break
        if fl_found < 0:
            continue
        fa, fb, fc = tet_faces[fl_found]
        f_verts = (fa, fb, fc)
        m_ab = face_mid_map[(fa, fb)]
        m_ac = face_mid_map[(fa, fc)]
        m_bc = face_mid_map[(fb, fc)]
        p6 = coords10[[fa, fb, fc, m_ab, m_ac, m_bc]]
        ed = edofs[e_idx]
        es = esigns[e_idx]

        # Canonical vertex sorting for face bubble modes matching assembly_p2 / curved_p2
        f_sorted = sorted(f_verts, key=lambda k: int(row10[k]))
        i0, i1, i2 = f_sorted

        b_loc = np.zeros(20, dtype=np.float64)
        for qp, wq_raw in zip(_DUNAVANT_12_PTS, _DUNAVANT_12_WTS, strict=True):
            l0f, l1f, l2f = float(qp[0]), float(qp[1]), float(qp[2])
            # Curved face tangent vectors dx/d(l1), dx/d(l2) -> exact surface measure dS
            dn_dxi = np.array(
                [-(4.0 * l0f - 1.0), 4.0 * l1f - 1.0, 0.0, 4.0 * (l0f - l1f), -4.0 * l2f, 4.0 * l2f]
            )
            dn_deta = np.array(
                [-(4.0 * l0f - 1.0), 0.0, 4.0 * l2f - 1.0, -4.0 * l1f, 4.0 * (l0f - l2f), 4.0 * l1f]
            )
            dxi = dn_dxi @ p6
            deta = dn_deta @ p6
            n_cross = np.cross(dxi, deta)
            ds_jac = float(np.linalg.norm(n_cross))
            if ds_jac <= 1.0e-28:
                continue
            unit_n = n_cross / ds_jac
            wq = float(wq_raw) * 0.5 * ds_jac

            # Exact physical position on the curved quadratic face
            n6 = np.array(
                [
                    l0f * (2.0 * l0f - 1.0),
                    l1f * (2.0 * l1f - 1.0),
                    l2f * (2.0 * l2f - 1.0),
                    4.0 * l0f * l1f,
                    4.0 * l0f * l2f,
                    4.0 * l1f * l2f,
                ]
            )
            x_q = n6 @ p6
            dx = float(x_q[ax0]) - cx
            dy = float(x_q[ax1]) - cy
            r2 = dx * dx + dy * dy
            if r2 <= 1.0e-24:
                continue
            e_tem = np.zeros(3, dtype=np.float64)
            e_tem[ax0] = norm_fac * dx / r2
            e_tem[ax1] = norm_fac * dy / r2
            # Project tangentially onto the curved port surface normal
            e_tem -= float(np.dot(e_tem, unit_n)) * unit_n

            # 3D tet barycentric coords & exact curved covariant Piola gradients
            bary = np.zeros(4, dtype=np.float64)
            bary[fa] = l0f
            bary[fb] = l1f
            bary[fc] = l2f
            grad_l, _det_j = _tet10_grad_bary(coords10, bary)

            for fe_loc in tet_face_edges[fl_found]:
                ea, eb = tet_edges[fe_loc]
                s = float(es[fe_loc])
                phi_e = s * (bary[ea] * grad_l[eb] - bary[eb] * grad_l[ea])
                phi_e -= float(np.dot(phi_e, unit_n)) * unit_n
                b_loc[fe_loc] += wq * float(np.dot(phi_e, e_tem))

                oa, ob = (ea, eb) if int(row10[ea]) < int(row10[eb]) else (eb, ea)
                phi_g = bary[oa] * grad_l[ob] + bary[ob] * grad_l[oa]
                phi_g -= float(np.dot(phi_g, unit_n)) * unit_n
                b_loc[6 + fe_loc] += wq * float(np.dot(phi_g, e_tem))

            l0, l1, l2 = bary[i0], bary[i1], bary[i2]
            t1 = l1 * grad_l[i2] - l2 * grad_l[i1]
            t2 = l2 * grad_l[i0] - l0 * grad_l[i2]
            phi_f0 = l0 * t1
            phi_f0 -= float(np.dot(phi_f0, unit_n)) * unit_n
            phi_f1 = l1 * t2
            phi_f1 -= float(np.dot(phi_f1, unit_n)) * unit_n
            b_loc[12 + 2 * fl_found] += wq * float(np.dot(phi_f0, e_tem))
            b_loc[12 + 2 * fl_found + 1] += wq * float(np.dot(phi_f1, e_tem))

        for loc_i in range(20):
            if b_loc[loc_i] != 0.0:
                b_vec[int(ed[loc_i])] += b_loc[loc_i]
    return b_vec


def map_curved_port_rhs_to_global(
    asm: _Port2DAssembly,
    mode: PortMode2DFEM,
    edge_lookup: dict[tuple[int, int], int],
    face_lookup: dict[tuple[int, int, int], int],
    n_edges: int,
    n_dofs: int,
) -> np.ndarray:
    """Compute exact curved 6-node `p=2` port RHS `b_p = M_tt_curved @ e_t` in global 3D DOFs.

    Guarantees exact discrete trace consistency between the curved 2D `p=2` waveport
    eigenmode (`assemble_port_2d_p2_curved_rs`) and the 3D curved `p=2` tetrahedral volume.
    """
    b_loc = asm.M_tt @ np.asarray(mode.e_t_full, dtype=np.complex128)
    b_glob = np.zeros(int(n_dofs), dtype=np.complex128)
    seen_edges: set[int] = set()
    seen_faces: set[int] = set()
    l2g = asm.local_to_global
    for ti in range(asm.local_tris.shape[0]):
        ln = asm.local_tris[ti]
        gn = (int(l2g[int(ln[0])]), int(l2g[int(ln[1])]), int(l2g[int(ln[2])]))
        vd = asm.tri_vec_dofs[ti]
        for loc, (ea, eb) in enumerate(_LOCAL_TRI_EDGES):
            ga, gb = gn[ea], gn[eb]
            key = (ga, gb) if ga < gb else (gb, ga)
            eid = edge_lookup[key]
            if eid not in seen_edges:
                seen_edges.add(eid)
                b_glob[eid] = b_loc[int(vd[loc])]
                b_glob[n_edges + eid] = b_loc[int(vd[3 + loc])]
        sg = tuple(sorted(gn))
        fid = face_lookup[(sg[0], sg[1], sg[2])]
        if fid not in seen_faces:
            seen_faces.add(fid)
            b_glob[2 * n_edges + 2 * fid] = b_loc[int(vd[6])]
            b_glob[2 * n_edges + 2 * fid + 1] = b_loc[int(vd[7])]
    return b_glob


def _build_port_2d_assembly(
    vertices_3d: np.ndarray,
    port_tris: np.ndarray,
    *,
    tri_eps_r: np.ndarray | None = None,
    tri_inv_mu_r: np.ndarray | None = None,
    tri_eps_diag: np.ndarray | None = None,
    tri_inv_mu_diag: np.ndarray | None = None,
    pec_vertex_mask_global: np.ndarray | None = None,
    pec_edge_set_global: set[tuple[int, int]] | None = None,
    outer_rim_bc: Literal["pec", "pmc", "abc"] = "pec",
    verts10: np.ndarray | None = None,
    tets10: np.ndarray | None = None,
) -> _Port2DAssembly:
    """Assemble frequency-independent 2D `p=2` operators ONCE for any number of frequencies."""
    verts = np.asarray(vertices_3d, dtype=np.float64)
    tris_g = np.asarray(port_tris, dtype=np.int64)
    n_pt = int(tris_g.shape[0])
    if n_pt == 0:
        raise ValueError("port_tris must be non-empty")

    if tri_eps_diag is not None:
        ed = np.asarray(tri_eps_diag, dtype=np.complex128)
        eps_t = np.mean(ed, axis=1)
        eps_z_t = ed[:, 2]
    else:
        eps_t = (
            np.ones(n_pt, dtype=np.complex128)
            if tri_eps_r is None
            else np.asarray(tri_eps_r, dtype=np.complex128).ravel()
        )
        eps_z_t = eps_t

    if tri_inv_mu_diag is not None:
        imd = np.asarray(tri_inv_mu_diag, dtype=np.complex128)
        imu_t = np.mean(imd, axis=1)
        imu_z_t = imd[:, 2]
    else:
        imu_t = (
            np.ones(n_pt, dtype=np.complex128)
            if tri_inv_mu_r is None
            else np.asarray(tri_inv_mu_r, dtype=np.complex128).ravel()
        )
        imu_z_t = imu_t

    local_to_global, inv_map = np.unique(tris_g.ravel(), return_inverse=True)
    local_tris = inv_map.reshape(tris_g.shape).astype(np.int64)
    n_pv = int(local_to_global.size)
    pts_3d = verts[local_to_global]
    origin, u_hat, v_hat, n_hat = _build_port_frame(pts_3d)
    rel = pts_3d - origin
    uv = np.column_stack([rel @ u_hat, rel @ v_hat])

    # Project diagonal 3D anisotropy onto port frame (transverse u/v mean vs axial n)
    if tri_eps_diag is not None:
        ed = np.asarray(tri_eps_diag, dtype=np.complex128)
        u2, v2, n2 = u_hat**2, v_hat**2, n_hat**2
        eps_t = 0.5 * (ed @ (u2 + v2))
        eps_z_t = ed @ n2
    if tri_inv_mu_diag is not None:
        imd = np.asarray(tri_inv_mu_diag, dtype=np.complex128)
        u2, v2, n2 = u_hat**2, v_hat**2, n_hat**2
        imu_t = 0.5 * (imd @ (u2 + v2))
        imu_z_t = imd @ n2

    edge_map: dict[tuple[int, int], int] = {}
    edge_global_pairs: list[tuple[int, int]] = []
    edge_local_pairs: list[tuple[int, int]] = []
    edge_tri_count: dict[tuple[int, int], int] = {}
    tri_edge_ids = np.empty((n_pt, 3), dtype=np.int64)
    tri_edge_signs = np.empty((n_pt, 3), dtype=np.float64)
    tri_lookup: dict[tuple[int, int, int], int] = {}

    for ti in range(n_pt):
        gn = tris_g[ti]
        ln = local_tris[ti]
        sg = sorted((int(gn[0]), int(gn[1]), int(gn[2])))
        tri_lookup[(sg[0], sg[1], sg[2])] = ti
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            ga, gb = int(gn[a]), int(gn[b])
            la, lb = int(ln[a]), int(ln[b])
            if ga < gb:
                key, lpair, sgn = (ga, gb), (la, lb), 1.0
            else:
                key, lpair, sgn = (gb, ga), (lb, la), -1.0
            eid = edge_map.get(key)
            if eid is None:
                eid = len(edge_map)
                edge_map[key] = eid
                edge_global_pairs.append(key)
                edge_local_pairs.append(lpair)
            tri_edge_ids[ti, loc] = eid
            tri_edge_signs[ti, loc] = sgn
            edge_tri_count[key] = edge_tri_count.get(key, 0) + 1

    n_pe = len(edge_global_pairs)
    n_vec = 2 * n_pe + 2 * n_pt
    n_sca = n_pv + n_pe

    tri_vec_dofs = np.empty((n_pt, 8), dtype=np.int64)
    tri_vec_dofs[:, :3] = tri_edge_ids
    tri_vec_dofs[:, 3:6] = n_pe + tri_edge_ids
    tri_vec_dofs[:, 6] = 2 * n_pe + 2 * np.arange(n_pt, dtype=np.int64)
    tri_vec_dofs[:, 7] = tri_vec_dofs[:, 6] + 1

    tri_sca_dofs = np.empty((n_pt, 6), dtype=np.int64)
    tri_sca_dofs[:, :3] = local_tris
    tri_sca_dofs[:, 3:6] = n_pv + tri_edge_ids

    pec_vec = np.zeros(n_vec, dtype=bool)
    pec_sca = np.zeros(n_sca, dtype=bool)
    pec_edge_flags = np.zeros(n_pe, dtype=bool)
    n_pec_edges = 0
    for eid, gpair in enumerate(edge_global_pairs):
        is_bnd = edge_tri_count[gpair] == 1
        in_set = pec_edge_set_global is not None and gpair in pec_edge_set_global
        # P0-17: Keep outer_rim_bc="pec" active even when interior pec_edge_set_global is passed!
        if in_set or (is_bnd and outer_rim_bc == "pec"):
            pec_vec[eid] = True
            pec_vec[n_pe + eid] = True
            la, lb = edge_local_pairs[eid]
            pec_sca[la] = True
            pec_sca[lb] = True
            pec_sca[n_pv + eid] = True
            pec_edge_flags[eid] = True
            n_pec_edges += 1
    if pec_vertex_mask_global is not None:
        pv_g = np.asarray(pec_vertex_mask_global, dtype=bool)
        pec_sca[:n_pv] |= pv_g[local_to_global]

    # Optional curved 6-node quadratic triangle extraction from verts10/tets10
    uv6_arr: np.ndarray | None = None
    local_tris6_arr: np.ndarray | None = None
    if verts10 is not None and tets10 is not None:
        mids_3d = extract_curved_port_edge_midpoints(verts10, tets10, tris_g)
        mid_uv_pts: list[np.ndarray] = []
        mid_id_map: dict[tuple[int, int], int] = {}
        local_tris6_arr = np.empty((n_pt, 6), dtype=np.int64)
        local_tris6_arr[:, :3] = local_tris
        for ti in range(n_pt):
            for loc, (ea, eb) in enumerate(_LOCAL_TRI_EDGES):
                ga, gb = int(tris_g[ti, ea]), int(tris_g[ti, eb])
                key = (ga, gb) if ga < gb else (gb, ga)
                mid_local = mid_id_map.get(key)
                if mid_local is None:
                    mid_local = n_pv + len(mid_uv_pts)
                    mid_id_map[key] = mid_local
                    rel_m = mids_3d[ti, loc] - origin
                    mid_uv_pts.append(
                        np.array([float(rel_m @ u_hat), float(rel_m @ v_hat)], dtype=np.float64)
                    )
                local_tris6_arr[ti, 3 + loc] = mid_local
        uv6_arr = np.vstack([uv, np.asarray(mid_uv_pts, dtype=np.float64)])

    # Fused Rust rayon 2D p=2 port assembler (curved 6-node when verts10/tets10 supplied)
    try:
        from rfauto_helm import _helm_core

        use_curved_rs = (
            uv6_arr is not None
            and local_tris6_arr is not None
            and hasattr(_helm_core, "assemble_port_2d_p2_curved_rs")
        )
        rs_fn = (
            getattr(_helm_core, "assemble_port_2d_p2_curved_rs", None)
            if use_curved_rs
            else getattr(_helm_core, "assemble_port_2d_p2_rs", None)
        )
        if rs_fn is not None and (use_curved_rs or n_pt >= 8):
            et_c = np.ascontiguousarray(eps_t, dtype=np.complex128)
            ez_c = np.ascontiguousarray(eps_z_t, dtype=np.complex128)
            it_c = np.ascontiguousarray(imu_t, dtype=np.complex128)
            iz_c = np.ascontiguousarray(imu_z_t, dtype=np.complex128)
            if use_curved_rs:
                assert uv6_arr is not None and local_tris6_arr is not None
                res_rs = rs_fn(
                    np.ascontiguousarray(uv6_arr, dtype=np.float64),
                    np.ascontiguousarray(local_tris6_arr, dtype=np.int64),
                    np.ascontiguousarray(tri_vec_dofs, dtype=np.int64),
                    np.ascontiguousarray(tri_edge_signs, dtype=np.float64),
                    np.ascontiguousarray(tri_sca_dofs, dtype=np.int64),
                    int(n_vec),
                    int(n_sca),
                    np.ascontiguousarray(et_c.real),
                    np.ascontiguousarray(et_c.imag),
                    np.ascontiguousarray(ez_c.real),
                    np.ascontiguousarray(ez_c.imag),
                    np.ascontiguousarray(it_c.real),
                    np.ascontiguousarray(it_c.imag),
                    np.ascontiguousarray(iz_c.real),
                    np.ascontiguousarray(iz_c.imag),
                )
            else:
                res_rs = rs_fn(
                    np.ascontiguousarray(uv, dtype=np.float64),
                    np.ascontiguousarray(local_tris, dtype=np.int64),
                    np.ascontiguousarray(tri_vec_dofs, dtype=np.int64),
                    np.ascontiguousarray(tri_edge_signs, dtype=np.float64),
                    np.ascontiguousarray(tri_sca_dofs, dtype=np.int64),
                    int(n_vec),
                    int(n_sca),
                    np.ascontiguousarray(et_c.real),
                    np.ascontiguousarray(et_c.imag),
                    np.ascontiguousarray(ez_c.real),
                    np.ascontiguousarray(ez_c.imag),
                    np.ascontiguousarray(it_c.real),
                    np.ascontiguousarray(it_c.imag),
                    np.ascontiguousarray(iz_c.real),
                    np.ascontiguousarray(iz_c.imag),
                )

            def _mk_csr(pfx: str, nr: int, nc: int) -> sparse.csr_matrix:
                return sparse.csr_matrix(
                    (
                        res_rs[f"{pfx}_re"] + 1j * res_rs[f"{pfx}_im"],
                        res_rs[f"{pfx}_indices"],
                        res_rs[f"{pfx}_indptr"],
                    ),
                    shape=(nr, nc),
                    dtype=np.complex128,
                )

            free_v = np.flatnonzero(~pec_vec)
            free_s = np.flatnonzero(~pec_sca)
            if free_v.size == 0:
                raise ValueError("All port DOFs are marked PEC; no propagating modes possible")
            return _Port2DAssembly(
                S_tt=_mk_csr("S_tt", n_vec, n_vec),
                T_tt=_mk_csr("T_tt", n_vec, n_vec),
                M_tt=_mk_csr("M_tt", n_vec, n_vec),
                B_tz=_mk_csr("B_tz", n_vec, n_sca),
                S_zz=_mk_csr("S_zz", n_sca, n_sca),
                T_zz=_mk_csr("T_zz", n_sca, n_sca),
                free_v=free_v,
                free_s=free_s,
                n_vec=n_vec,
                n_sca=n_sca,
                eps_t=eps_t,
                imu_t=imu_t,
                local_to_global=local_to_global,
                uv=uv,
                local_tris=local_tris,
                tri_vec_dofs=tri_vec_dofs,
                tri_edge_signs=tri_edge_signs,
                tri_sca_dofs=tri_sca_dofs,
                tri_lookup=tri_lookup,
                origin=origin,
                u_hat=u_hat,
                v_hat=v_hat,
                n_hat=n_hat,
                n_pec_edges=n_pec_edges,
                pec_edge_flags=pec_edge_flags,
                edge_local_pairs=tuple(edge_local_pairs),
                outer_rim_bc=outer_rim_bc,
                uv6=uv6_arr,
                local_tris6=local_tris6_arr,
            )
    except ValueError:
        raise
    except Exception:  # noqa: BLE001
        pass

    pts_q = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    wts_q = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    n_q = int(wts_q.size)

    stt_r, stt_c, stt_v = [], [], []
    ttt_r, ttt_c, ttt_v = [], [], []
    mtt_r, mtt_c, mtt_v = [], [], []
    btz_r, btz_c, btz_v = [], [], []
    szz_r, szz_c, szz_v = [], [], []
    tzz_r, tzz_c, tzz_v = [], [], []

    ii8, jj8 = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    i8, j8 = ii8.ravel(), jj8.ravel()
    ii6, jj6 = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    i6, j6 = ii6.ravel(), jj6.ravel()
    ii86, jj86 = np.meshgrid(np.arange(8), np.arange(6), indexing="ij")
    i86, j86 = ii86.ravel(), jj86.ravel()

    for ti in range(n_pt):
        ln = local_tris[ti]
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = uv[ln]
        area = 0.5 * abs(float(np.linalg.det(mat)))
        if area <= 1e-24:
            continue
        grad_l = np.linalg.inv(mat)[1:, :].T
        eps_e = eps_t[ti]
        eps_ze = eps_z_t[ti]
        imu_e = imu_t[ti]
        imu_ze = imu_z_t[ti]

        phi = np.zeros((8, n_q, 2), dtype=np.float64)
        curl_p = np.zeros((8, n_q), dtype=np.float64)
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            sgn = float(tri_edge_signs[ti, loc])
            phi[loc] = sgn * (pts_q[:, a : a + 1] * grad_l[b] - pts_q[:, b : b + 1] * grad_l[a])
            curl_p[loc] = 2.0 * sgn * float(_cross2d(grad_l[a], grad_l[b]))
            i0, i1 = (a, b) if sgn > 0.0 else (b, a)
            phi[3 + loc] = pts_q[:, i0 : i0 + 1] * grad_l[i1] + pts_q[:, i1 : i1 + 1] * grad_l[i0]

        trip = sorted((0, 1, 2), key=lambda k: int(ln[k]))
        i0, i1, i2 = trip[0], trip[1], trip[2]
        l0, l1, l2 = pts_q[:, i0 : i0 + 1], pts_q[:, i1 : i1 + 1], pts_q[:, i2 : i2 + 1]
        g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
        t1 = l1 * g2 - l2 * g1
        t2 = l2 * g0 - l0 * g2
        phi[6] = l0 * t1
        curl_p[6] = _cross2d(g0[np.newaxis, :], t1) + 2.0 * l0[:, 0] * float(_cross2d(g1, g2))
        phi[7] = l1 * t2
        curl_p[7] = _cross2d(g1[np.newaxis, :], t2) + 2.0 * l1[:, 0] * float(_cross2d(g2, g0))

        psi = np.zeros((6, n_q), dtype=np.float64)
        gpsi = np.zeros((6, n_q, 2), dtype=np.float64)
        for k in range(3):
            lk = pts_q[:, k]
            psi[k] = lk * (2.0 * lk - 1.0)
            gpsi[k] = (4.0 * lk - 1.0)[:, np.newaxis] * grad_l[k][np.newaxis, :]
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            psi[3 + loc] = 4.0 * pts_q[:, a] * pts_q[:, b]
            gpsi[3 + loc] = 4.0 * (
                pts_q[:, b : b + 1] * grad_l[a] + pts_q[:, a : a + 1] * grad_l[b]
            )

        wq = wts_q * area
        s_loc = np.einsum("q,iq,jq->ij", wq, curl_p, curl_p, optimize=True)
        m_loc = np.einsum("q,iqc,jqc->ij", wq, phi, phi, optimize=True)
        btz_loc = np.einsum("q,iqc,kqc->ik", wq, phi, gpsi, optimize=True)
        szz_loc = np.einsum("q,kqc,lqc->kl", wq, gpsi, gpsi, optimize=True)
        tzz_loc = np.einsum("q,kq,lq->kl", wq, psi, psi, optimize=True)

        vd = tri_vec_dofs[ti]
        sd = tri_sca_dofs[ti]
        stt_r.append(vd[i8])
        stt_c.append(vd[j8])
        stt_v.append((imu_ze * s_loc).ravel())
        ttt_r.append(vd[i8])
        ttt_c.append(vd[j8])
        ttt_v.append((eps_e * m_loc).ravel())
        mtt_r.append(vd[i8])
        mtt_c.append(vd[j8])
        mtt_v.append((imu_e * m_loc).ravel())
        btz_r.append(vd[i86])
        btz_c.append(sd[j86])
        btz_v.append((imu_e * btz_loc).ravel())
        szz_r.append(sd[i6])
        szz_c.append(sd[j6])
        szz_v.append((imu_e * szz_loc).ravel())
        tzz_r.append(sd[i6])
        tzz_c.append(sd[j6])
        tzz_v.append((eps_ze * tzz_loc).ravel())

    S_tt = sparse.csr_matrix(
        (np.concatenate(stt_v), (np.concatenate(stt_r), np.concatenate(stt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    T_tt = sparse.csr_matrix(
        (np.concatenate(ttt_v), (np.concatenate(ttt_r), np.concatenate(ttt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    M_tt = sparse.csr_matrix(
        (np.concatenate(mtt_v), (np.concatenate(mtt_r), np.concatenate(mtt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    B_tz = sparse.csr_matrix(
        (np.concatenate(btz_v), (np.concatenate(btz_r), np.concatenate(btz_c))),
        shape=(n_vec, n_sca),
        dtype=np.complex128,
    )
    S_zz = sparse.csr_matrix(
        (np.concatenate(szz_v), (np.concatenate(szz_r), np.concatenate(szz_c))),
        shape=(n_sca, n_sca),
        dtype=np.complex128,
    )
    T_zz = sparse.csr_matrix(
        (np.concatenate(tzz_v), (np.concatenate(tzz_r), np.concatenate(tzz_c))),
        shape=(n_sca, n_sca),
        dtype=np.complex128,
    )

    free_v = np.flatnonzero(~pec_vec)
    free_s = np.flatnonzero(~pec_sca)
    if free_v.size == 0:
        raise ValueError("All port DOFs are marked PEC; no propagating modes possible")

    return _Port2DAssembly(
        S_tt=S_tt,
        T_tt=T_tt,
        M_tt=M_tt,
        B_tz=B_tz,
        S_zz=S_zz,
        T_zz=T_zz,
        free_v=free_v,
        free_s=free_s,
        n_vec=n_vec,
        n_sca=n_sca,
        eps_t=eps_t,
        imu_t=imu_t,
        local_to_global=local_to_global,
        uv=uv,
        local_tris=local_tris,
        tri_vec_dofs=tri_vec_dofs,
        tri_edge_signs=tri_edge_signs,
        tri_sca_dofs=tri_sca_dofs,
        tri_lookup=tri_lookup,
        origin=origin,
        u_hat=u_hat,
        v_hat=v_hat,
        n_hat=n_hat,
        n_pec_edges=n_pec_edges,
        pec_edge_flags=pec_edge_flags,
        edge_local_pairs=tuple(edge_local_pairs),
        outer_rim_bc=outer_rim_bc,
    )


def port_cross_section_fingerprint(asm: _Port2DAssembly) -> tuple[object, ...]:
    """Canonical geometric + material + conductor-layout fingerprint (zero collisions, P3)."""
    uv_span = np.ptp(asm.uv, axis=0)
    uv_min = np.min(asm.uv, axis=0)
    # Hash quantized PEC edge midpoints relative to port origin (captures trace width & position!)
    pec_mids = []
    for eid, is_pec in enumerate(asm.pec_edge_flags):
        if is_pec:
            la, lb = asm.edge_local_pairs[eid]
            mid = 0.5 * (asm.uv[la] + asm.uv[lb]) - uv_min
            pec_mids.append((round(float(mid[0]), 8), round(float(mid[1]), 8)))
    pec_mids.sort()
    pec_hash = hashlib.blake2b(repr(pec_mids).encode("ascii"), digest_size=8).hexdigest()

    # Quantized dielectric spatial moments (captures layer thicknesses & positions!)
    cens = asm.uv[asm.local_tris].mean(axis=1) - uv_min
    eps_items = []
    for ti in range(asm.local_tris.shape[0]):
        eps_items.append(
            (
                round(float(cens[ti, 0]), 7),
                round(float(cens[ti, 1]), 7),
                round(float(asm.eps_t[ti].real), 5),
                round(float(asm.eps_t[ti].imag), 5),
                round(float(asm.imu_t[ti].real), 5),
            )
        )
    eps_items.sort()
    mat_hash = hashlib.blake2b(repr(eps_items).encode("ascii"), digest_size=8).hexdigest()
    return (
        int(asm.local_to_global.size),
        int(asm.local_tris.shape[0]),
        int(asm.free_v.size),
        int(asm.free_s.size),
        int(asm.n_pec_edges),
        round(float(uv_span[0]), 9),
        round(float(uv_span[1]), 9),
        asm.outer_rim_bc,
        pec_hash,
        mat_hash,
    )


def _filter_physical_modes(
    evals: np.ndarray,
    k0_sq: float,
    eps_t: np.ndarray,
    imu_t: np.ndarray | None = None,
    *,
    tol_above: float = 0.03,
) -> np.ndarray:
    """Return indices of physically bounded eigenvalues sorted by descending `Re(eps_eff)`."""
    if imu_t is not None:
        safe_imu = np.where(np.abs(imu_t) > 1e-18, imu_t, 1.0)
        n_sq_t = eps_t / safe_imu
    else:
        n_sq_t = eps_t
    eps_max_re = float(np.max(np.real(n_sq_t)))
    im_cap = max(0.5, 5.0 * float(np.max(np.abs(np.imag(n_sq_t)))))
    denom = max(k0_sq, 1e-30)
    fin = np.isfinite(evals)
    if not np.any(fin):
        return np.empty(0, dtype=np.int64)
    fin_idx = np.flatnonzero(fin)
    ev_f = evals[fin_idx]
    ee_f = -ev_f / denom
    mask = (
        np.isfinite(ee_f)
        & (np.abs(ev_f) > 1e-8)
        & (np.real(ee_f) <= eps_max_re + tol_above)
        & (np.real(ee_f) >= -100.0)
        & (np.abs(np.imag(ee_f)) <= im_cap)
    )
    cands = fin_idx[mask]
    if cands.size == 0:
        return np.empty(0, dtype=np.int64)
    return cands[np.argsort(-np.real(ee_f[mask]))]


def _solve_port_at_freq(
    asm: _Port2DAssembly,
    freq_hz: float,
    *,
    n_modes: int = 1,
    align_dir: tuple[float, float, float] | np.ndarray | None = None,
    use_fast_sparse: bool = True,
    sigma_eps_hint: float | None = None,
    v0_warm: np.ndarray | None = None,
) -> tuple[list[tuple[PortMode2DFEM, np.ndarray]], np.ndarray | None]:
    """Solve one frequency on a pre-assembled `_Port2DAssembly`."""
    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    k0_sq = k0 * k0
    free_v, free_s = asm.free_v, asm.free_s
    n_fv, n_fs = int(free_v.size), int(free_s.size)

    A_tt = (asm.S_tt - k0_sq * asm.T_tt)[free_v, :][:, free_v].tocsr()
    B_tt = asm.M_tt[free_v, :][:, free_v].tocsr()
    B_tz_f = (
        asm.B_tz[free_v, :][:, free_s].tocsr()
        if n_fs > 0
        else sparse.csr_matrix((n_fv, 0), dtype=np.complex128)
    )
    B_zz_f = (
        (asm.S_zz - k0_sq * asm.T_zz)[free_s, :][:, free_s].tocsr()
        if n_fs > 0
        else sparse.csr_matrix((0, 0), dtype=np.complex128)
    )

    eps_max_re = float(np.max(np.real(asm.eps_t)))
    eps_min_re = float(np.min(np.real(asm.eps_t)))
    mode_pairs: list[tuple[complex, np.ndarray, np.ndarray]] = []
    next_warm: np.ndarray | None = None

    if use_fast_sparse and n_fv > 120:
        Z_fs = sparse.csr_matrix((n_fs, n_fs), dtype=np.complex128)
        Z_vs = sparse.csr_matrix((n_fv, n_fs), dtype=np.complex128)
        A_blk = sparse.bmat([[A_tt, Z_vs], [Z_vs.T, Z_fs]], format="csc")
        B_blk = sparse.bmat([[B_tt, B_tz_f], [B_tz_f.T, B_zz_f]], format="csc")
        n_blk = n_fv + n_fs
        k_req = min(max(n_modes + 6, 8), max(n_blk - 2, 1))
        sig_eps_list: list[float] = []
        if sigma_eps_hint is not None:
            sig_eps_list.append(float(sigma_eps_hint))
        else:
            sig_eps_list.append(0.55 * (eps_min_re + eps_max_re))
        sig_eps_list.append(0.985 * eps_max_re)

        collected: list[tuple[complex, np.ndarray, np.ndarray]] = []
        for idx_s, sig_eps in enumerate(sig_eps_list):
            sigma_lam = -(k0_sq * sig_eps)
            v0 = (
                v0_warm
                if (idx_s == 0 and v0_warm is not None and v0_warm.size == n_blk)
                else np.cos(np.arange(1, n_blk + 1, dtype=np.float64) * 0.73).astype(A_blk.dtype)
            )
            try:
                evals, evecs = spla.eigs(A_blk, k=k_req, M=B_blk, sigma=sigma_lam, v0=v0, tol=1e-12)
            except Exception:
                continue
            picked = _filter_physical_modes(evals, k0_sq, asm.eps_t, asm.imu_t, tol_above=0.03)
            for idx_m in picked:
                ev_vec = evecs[:, idx_m].astype(np.complex128)
                lam = complex(evals[idx_m])
                # Strict generalized eigenpair residual gate rejects ALL singular ARPACK ghosts!
                bv = B_blk @ ev_vec
                res_norm = float(np.linalg.norm(A_blk @ ev_vec - lam * bv))
                denom = max(abs(lam) * float(np.linalg.norm(bv)), 1e-30)
                if res_norm / denom > 1e-6:
                    continue
                et_cand = ev_vec[:n_fv]
                et_norm = float(np.linalg.norm(et_cand))
                et_ratio = et_norm / max(float(np.linalg.norm(ev_vec)), 1e-30)
                if et_ratio < 1e-3:
                    continue
                # Preserve orthogonal degenerate modes (e.g. TE10/TE01 in square waveguide, P4)!
                # P0-17: Strictly non-conjugate bilinear mass-weighted overlap (Iron Rule 1!)
                m_et_cand = B_tt @ et_cand
                cand_m_norm = float(np.sqrt(max(abs(bilin_dot(et_cand, m_et_cand)), 1e-30)))
                is_dup = False
                for _, et_prev, _ in collected:
                    ov = abs(bilin_dot(et_prev, m_et_cand))
                    prev_m_norm = float(
                        np.sqrt(max(abs(bilin_dot(et_prev, B_tt @ et_prev)), 1e-30))
                    )
                    if ov / max(cand_m_norm * prev_m_norm, 1e-30) > 0.97:
                        is_dup = True
                        break
                if is_dup:
                    continue
                collected.append((complex(-lam), et_cand, ev_vec[n_fv:]))
                if next_warm is None:
                    next_warm = ev_vec
            if len(collected) >= n_modes:
                break
        if len(collected) >= n_modes:
            collected.sort(key=lambda item: -item[0].real)
            mode_pairs = collected[:n_modes]

    if len(mode_pairs) < n_modes:
        # Exact dense Schur-reduced fallback (guaranteed zero spurious lambda=0 scalar roots)
        B_tt_d = B_tt.toarray()
        if n_fs > 0:
            B_tz_d = B_tz_f.toarray()
            X_tmp = np.linalg.solve(B_zz_f.toarray(), B_tz_d.T)
            B_red = B_tt_d - (B_tz_d @ X_tmp)
        else:
            X_tmp = np.zeros((0, n_fv), dtype=np.complex128)
            B_red = B_tt_d
        evals, evecs_t = linalg.eig(A_tt.toarray(), B_red, check_finite=False)
        picked = _filter_physical_modes(evals, k0_sq, asm.eps_t, asm.imu_t, tol_above=0.05)
        if picked.size == 0:
            fin_fb = np.flatnonzero(np.isfinite(evals))
            if fin_fb.size > 0:
                ee_fb = -evals[fin_fb] / max(k0_sq, 1e-30)
                ok_fb = np.isfinite(ee_fb) & (np.real(ee_fb) <= eps_max_re + 0.2)
                cands = fin_fb[ok_fb]
                picked = cands[np.argsort(-np.real(ee_fb[ok_fb]))]
        mode_pairs = []
        for idx_m in picked[:n_modes]:
            e_t_f = evecs_t[:, idx_m].astype(np.complex128)
            e_z_f = -(X_tmp @ e_t_f) if n_fs > 0 else np.empty(0, dtype=np.complex128)
            mode_pairs.append((complex(-evals[idx_m]), e_t_f, e_z_f))

    results: list[tuple[PortMode2DFEM, np.ndarray]] = []
    for beta_sq, e_t_f, e_z_f in mode_pairs:
        beta = np.sqrt(beta_sq)
        if beta.real < -1e-12 or (abs(beta.real) <= 1e-12 and beta.imag > 0.0):
            beta = -beta

        g_t_proj = B_tt @ e_t_f
        if n_fs > 0:
            g_t_proj = g_t_proj + B_tz_f @ e_z_f
        norm_sq = bilin_dot(e_t_f, g_t_proj)
        if abs(norm_sq) > 1e-30:
            scale = np.sqrt(norm_sq)
            e_t_f = e_t_f / scale
            e_z_f = e_z_f / scale

        e_t_full = np.zeros(asm.n_vec, dtype=np.complex128)
        e_t_full[free_v] = e_t_f
        e_z_full = np.zeros(asm.n_sca, dtype=np.complex128)
        if n_fs > 0:
            e_z_full[free_s] = e_z_f

        mode = PortMode2DFEM(
            freq_hz=float(freq_hz),
            beta=complex(beta),
            eps_eff=complex(beta_sq / max(k0_sq, 1e-30)),
            u_hat=asm.u_hat.copy(),
            v_hat=asm.v_hat.copy(),
            n_hat=asm.n_hat.copy(),
            origin=asm.origin.copy(),
            local_verts_2d=asm.uv.copy(),
            local_tris=asm.local_tris.copy(),
            tri_vec_dofs=asm.tri_vec_dofs.copy(),
            tri_edge_signs=asm.tri_edge_signs.copy(),
            tri_sca_dofs=asm.tri_sca_dofs.copy(),
            tri_inv_mu_r=asm.imu_t.copy(),
            e_t_full=e_t_full,
            e_z_full=e_z_full,
            tri_lookup=asm.tri_lookup,
        )

        _align_mode_polarity_canonical(asm, mode, align_dir=align_dir)

        results.append((mode, asm.local_to_global.copy()))
    return results, next_warm


def _align_mode_polarity_canonical(
    asm: _Port2DAssembly,
    mode: PortMode2DFEM | PortMode2DP3FEM,
    *,
    align_dir: tuple[float, float, float] | np.ndarray | None = None,
) -> None:
    """Apply canonical multipole polarity alignment (runs EVEN when `align_dir is None`).

    For multi-conductor coax/TEM ports, centers the radial vector `r_hat` on the inner
    signal conductor island centroid rather than `pts.mean(axis=0)` so arbitrary-axis
    and offset-center coaxial ports always receive consistent `+r` outward polarity!
    """
    adir = (
        np.asarray(align_dir, dtype=np.float64)
        / max(float(np.linalg.norm(align_dir)), 1e-30)
        if align_dir is not None
        else None
    )
    islands = _find_pec_conductor_islands(asm)
    if len(islands) >= 2:
        _gnd_nodes, sig_nodes = _select_ground_and_signal_islands(asm, islands)
        center_uv = asm.uv[np.array(sorted(sig_nodes), dtype=np.int64)].mean(axis=0)
    else:
        center_uv = np.zeros(2, dtype=np.float64)

    proj_sum = 0.0 + 0.0j
    rad_sum = 0.0 + 0.0j
    azi_sum = 0.0 + 0.0j
    half_sum = 0.0 + 0.0j
    area_mag_sum = 0.0
    best_e_mag = -1.0
    best_uv_key = (-float("inf"), -float("inf"))
    best_e_vec = np.zeros(3, dtype=np.complex128)
    bary_c = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
    for ti in range(asm.local_tris.shape[0]):
        uv_tri = asm.uv[asm.local_tris[ti]]
        area_ti = 0.5 * abs(
            float(_cross2d(uv_tri[1] - uv_tri[0], uv_tri[2] - uv_tri[0]))
        )
        r_uv = uv_tri.mean(axis=0) - center_uv
        r_norm = float(np.hypot(r_uv[0], r_uv[1]))
        et_c, _ = mode._eval_on_tri(ti, bary_c)
        ev_t = et_c[0]
        em = float(np.linalg.norm(ev_t))
        if adir is not None:
            proj_sum += area_ti * complex(ev_t @ adir)
        area_mag_sum += area_ti * em
        if r_norm > 1e-12:
            r_3d = r_uv[0] * mode.u_hat + r_uv[1] * mode.v_hat
            r_hat = r_3d / r_norm
            azi_hat = np.cross(mode.n_hat, r_hat)
            rad_sum += area_ti * complex(ev_t @ r_hat)
            azi_sum += area_ti * complex(ev_t @ azi_hat)
            if adir is not None and float(r_3d @ adir) > 1e-12:
                half_sum += area_ti * complex(ev_t @ adir)
        uv_key = (round(float(r_uv[0]), 9), round(float(r_uv[1]), 9))
        if em > best_e_mag * (1.0 + 1e-9) or (
            abs(em - best_e_mag) <= 1e-9 * max(best_e_mag, 1e-30) and uv_key > best_uv_key
        ):
            best_e_mag = em
            best_uv_key = uv_key
            best_e_vec = ev_t

    if adir is not None and abs(proj_sum) > 1e-5 * max(area_mag_sum, 1e-30):
        ref_proj = proj_sum
    elif abs(rad_sum) > 1e-4 * max(area_mag_sum, 1e-30):
        ref_proj = rad_sum
    elif abs(azi_sum) > 1e-4 * max(area_mag_sum, 1e-30):
        ref_proj = azi_sum
    elif adir is not None and abs(half_sum) > 1e-4 * max(area_mag_sum, 1e-30):
        ref_proj = half_sum
    else:
        p_loc = complex(best_e_vec @ adir) if adir is not None else 0.0 + 0.0j
        if adir is not None and abs(p_loc) > 1e-12 * max(best_e_mag, 1e-30):
            ref_proj = p_loc
        elif best_e_mag > 0.0:
            dom_ax = int(np.argmax(np.abs(best_e_vec)))
            ref_proj = complex(best_e_vec[dom_ax])
        else:
            ref_proj = 0.0 + 0.0j
    if abs(ref_proj) > 1e-18:
        if abs(ref_proj.real) >= abs(ref_proj.imag):
            if ref_proj.real < 0.0:
                mode.e_t_full = -mode.e_t_full
                mode.e_z_full = -mode.e_z_full
        elif ref_proj.imag < 0.0:
            mode.e_t_full = -mode.e_t_full
            mode.e_z_full = -mode.e_z_full


def track_modes_by_mac(
    asm: _Port2DAssembly,
    ref_modes: list[tuple[PortMode2DFEM, np.ndarray]],
    cand_modes: list[tuple[PortMode2DFEM, np.ndarray]],
) -> list[tuple[PortMode2DFEM, np.ndarray]]:
    """Reorder & phase-align `cand_modes` to match `ref_modes` via bilinear MAC (P3)."""
    n_ref = len(ref_modes)
    n_cand = len(cand_modes)
    if n_ref == 0 or n_cand == 0:
        return cand_modes
    M_f = asm.M_tt[asm.free_v, :][:, asm.free_v]
    r_vecs = [m.e_t_full[asm.free_v] for m, _ in ref_modes]
    c_vecs = [m.e_t_full[asm.free_v] for m, _ in cand_modes]
    r_norms = [max(abs(bilin_dot(rv, M_f @ rv)), 1e-30) for rv in r_vecs]
    c_norms = [max(abs(bilin_dot(cv, M_f @ cv)), 1e-30) for cv in c_vecs]
    mac = np.zeros((n_ref, n_cand), dtype=np.float64)
    ov_mat = np.zeros((n_ref, n_cand), dtype=np.complex128)
    for i in range(n_ref):
        mrv = M_f @ r_vecs[i]
        for j in range(n_cand):
            ov = bilin_dot(c_vecs[j], mrv)
            ov_mat[i, j] = ov
            mac[i, j] = float((abs(ov) ** 2) / (r_norms[i] * c_norms[j]))

    from scipy.optimize import linear_sum_assignment

    row_ind, col_ind = linear_sum_assignment(-mac)
    used: set[int] = set()
    ordered: list[tuple[PortMode2DFEM, np.ndarray]] = []
    for i, best_j in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
        if mac[i, best_j] < 0.0:
            continue
        used.add(best_j)
        m_obj, l2g = cand_modes[best_j]
        ov = ov_mat[i, best_j]
        if abs(ov) > 1e-18 and (
            (abs(ov.real) >= abs(ov.imag) and ov.real < 0.0)
            or (abs(ov.real) < abs(ov.imag) and ov.imag < 0.0)
        ):
            m_obj.e_t_full = -m_obj.e_t_full
            m_obj.e_z_full = -m_obj.e_z_full
        ordered.append((m_obj, l2g))
    for j in range(n_cand):
        if j not in used:
            ordered.append(cand_modes[j])
    return ordered


def _find_pec_conductor_islands(asm: _Port2DAssembly) -> list[set[int]]:
    """Return connected components of PEC vertices inside the 2D port cross-section."""
    adj: dict[int, set[int]] = {}
    for eid, is_pec in enumerate(asm.pec_edge_flags):
        if not is_pec:
            continue
        la, lb = asm.edge_local_pairs[eid]
        adj.setdefault(la, set()).add(lb)
        adj.setdefault(lb, set()).add(la)
    visited: set[int] = set()
    islands: list[set[int]] = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        comp: set[int] = set()
        stack = [start]
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            comp.add(u)
            for nb in adj.get(u, ()):
                if nb not in visited:
                    stack.append(nb)
        islands.append(comp)
    islands.sort(key=lambda c: len(c), reverse=True)
    return islands


def _select_ground_and_signal_islands(
    asm: _Port2DAssembly,
    islands: list[set[int]],
) -> tuple[set[int], set[int]]:
    """Select outer ground/shield vs interior signal island topologically!

    Counts exterior boundary vertices (`edge_tri_count == 1` on the outer perimeter convex
    hull/bounding rim) first so a finely meshed inner coax pin is NEVER mistaken for ground.
    """
    edge_count: dict[tuple[int, int], int] = {}
    for ti in range(asm.local_tris.shape[0]):
        ln = asm.local_tris[ti]
        for a, b in _LOCAL_TRI_EDGES:
            u, v = int(ln[a]), int(ln[b])
            key = (u, v) if u < v else (v, u)
            edge_count[key] = edge_count.get(key, 0) + 1
    bnd_verts: set[int] = set()
    for (u, v), cnt in edge_count.items():
        if cnt == 1:
            bnd_verts.add(u)
            bnd_verts.add(v)

    uv_all = asm.uv
    uv_min = uv_all.min(axis=0)
    uv_max = uv_all.max(axis=0)
    span = np.maximum(uv_max - uv_min, 1e-18)
    cen = 0.5 * (uv_min + uv_max)
    max_r = max(float(np.max(np.linalg.norm((uv_all - cen) / span, axis=1))), 1e-18)

    def _island_outer_score(isl: set[int]) -> tuple[int, float, int]:
        pts = uv_all[np.array(sorted(isl), dtype=np.int64)]
        # Primary: vertices lying on outer perimeter (radius > 0.72 * max_r among boundary edges)
        on_bnd = sum(1 for v in isl if v in bnd_verts)
        mean_r_norm = float(np.mean(np.linalg.norm((pts - cen) / span, axis=1))) / max_r
        max_r_norm = float(np.max(np.linalg.norm((pts - cen) / span, axis=1))) / max_r
        # Outer shield has both larger radial extent and outer-rim boundary vertices
        touches_rim = int(on_bnd > 0 and max_r_norm > 0.85)
        return (touches_rim, max_r_norm + 0.5 * mean_r_norm, on_bnd)

    ranked = sorted(islands, key=_island_outer_score, reverse=True)
    return ranked[0], ranked[-1]


def compute_port_modal_impedance(
    asm: _Port2DAssembly,
    mode: PortMode2DFEM,
) -> PortImpedanceInfo:
    """Extract modal `Z_pi`, `Z_pv`, `Z_vi` & consistency from a 2D `p=2` port eigenmode.

    Identifies the outer ground/shield island topologically via exterior boundary edges
    (`edge_tri_count == 1` on outer perimeter) instead of vertex count, avoiding swaps when
    an inner signal pin is meshed more finely than the outer shield.
    """
    omega = 2.0 * np.pi * max(float(mode.freq_hz), 1.0)
    pts_q = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    wts_q = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    n_pt = int(asm.local_tris.shape[0])

    # Total complex modal power: P = 0.5 * Re(int (E_t x H_t^*) . n_hat dS)
    # Using H_t = (beta / (omega * mu0)) * (n_hat x g_t)
    # => (E_t x H_t^*) . n = (beta^*/(w*mu0)) (E_t . g_t^*)
    power_sum = 0.0 + 0.0j
    for ti in range(n_pt):
        ln = asm.local_tris[ti]
        uv_t = asm.uv[ln]
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = uv_t
        area = 0.5 * abs(float(np.linalg.det(mat)))
        if area <= 1e-24:
            continue
        et_3d, gt_3d = mode._eval_on_tri(ti, pts_q)
        integrand = np.sum(et_3d * np.conj(gt_3d), axis=1)
        power_sum += np.sum(wts_q * area * integrand)
    p_complex = 0.5 * (np.conj(mode.beta) / (omega * MU0_H_PER_M)) * power_sum
    power_w = float(max(abs(p_complex.real), 1e-30))

    islands = _find_pec_conductor_islands(asm)
    if len(islands) < 2:
        return PortImpedanceInfo(
            z_pi_ohm=None,
            z_pv_ohm=None,
            z_vi_ohm=None,
            power_w=power_w,
            current_a=None,
            voltage_v=None,
            n_conductor_islands=len(islands),
            z0_recommended_ohm=None,
        )

    gnd_nodes, sig_nodes = _select_ground_and_signal_islands(asm, islands)

    # Integrate current I = oint_{sig_contour} H_t . dl along triangles touching signal PEC edges
    # Map each PEC edge on signal island to its adjacent triangle(s)
    sig_edges: dict[tuple[int, int], list[int]] = {}
    for ti in range(n_pt):
        ln = asm.local_tris[ti]
        for a, b in _LOCAL_TRI_EDGES:
            u, v = int(ln[a]), int(ln[b])
            if u in sig_nodes and v in sig_nodes:
                key = (u, v) if u < v else (v, u)
                sig_edges.setdefault(key, []).append(ti)

    i_total = 0.0 + 0.0j
    scale_h = mode.beta / (omega * MU0_H_PER_M)
    for (u, v), t_list in sig_edges.items():
        p_u = asm.uv[u]
        p_v = asm.uv[v]
        dl_2d = p_v - p_u
        dl_3d = dl_2d[0] * mode.u_hat + dl_2d[1] * mode.v_hat
        mid_uv = 0.5 * (p_u + p_v)
        for ti in t_list:
            ln = asm.local_tris[ti]
            tri_uv = asm.uv[ln]
            tri_cen = tri_uv.mean(axis=0)
            out_dir_2d = tri_cen - mid_uv
            # Orient tangent right-handed around n_hat pointing outward from conductor
            tan_dir = np.array([-out_dir_2d[1], out_dir_2d[0]])
            sgn = 1.0 if float(np.dot(dl_2d, tan_dir)) >= 0.0 else -1.0
            bary_edge = np.array(
                [[0.5 if int(ln[k]) in (u, v) else 0.0 for k in range(3)]], dtype=np.float64
            )
            _, gt_3d = mode._eval_on_tri(ti, bary_edge)
            h_3d = scale_h * np.cross(mode.n_hat, gt_3d[0])
            i_total += sgn * complex(h_3d @ dl_3d)

    # Integrate voltage V = -int_{gnd -> sig} E_t . dl along closest pair of gnd/sig vertices
    gnd_idx = np.array(sorted(gnd_nodes), dtype=np.int64)
    sig_idx = np.array(sorted(sig_nodes), dtype=np.int64)
    gnd_pts = asm.uv[gnd_idx]
    sig_pts = asm.uv[sig_idx]
    dists = np.linalg.norm(sig_pts[:, None, :] - gnd_pts[None, :, :], axis=2)
    si_best, gi_best = np.unravel_index(int(np.argmin(dists)), dists.shape)
    p0 = gnd_pts[gi_best]
    p1 = sig_pts[si_best]

    # Sample 32 points along segment p0 -> p1 and locate containing triangles via barycentric coords
    n_seg = 32
    ts = (np.arange(n_seg, dtype=np.float64) + 0.5) / n_seg
    seg_pts = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
    seg_dl_3d = ((p1 - p0) / n_seg)
    seg_dl_3d = seg_dl_3d[0] * mode.u_hat + seg_dl_3d[1] * mode.v_hat
    v_total = 0.0 + 0.0j
    hit_count = 0
    for q in range(n_seg):
        pq = seg_pts[q]
        for ti in range(n_pt):
            tri_uv = asm.uv[asm.local_tris[ti]]
            mat = np.ones((3, 3), dtype=np.float64)
            mat[:, 1:] = tri_uv
            det = float(np.linalg.det(mat))
            if abs(det) <= 1e-24:
                continue
            bary = np.linalg.solve(mat.T, np.array([1.0, pq[0], pq[1]]))
            if np.all(bary >= -1e-6):
                et_3d, _ = mode._eval_on_tri(ti, bary[None, :])
                v_total -= complex(et_3d[0] @ seg_dl_3d)
                hit_count += 1
                break

    z_pi: complex | None = None
    z_pv: complex | None = None
    z_vi: complex | None = None
    if abs(i_total) > 1e-18:
        z_pi = complex((2.0 * power_w) / (abs(i_total) ** 2))
    if hit_count >= n_seg // 2 and abs(v_total) > 1e-18:
        z_pv = complex((abs(v_total) ** 2) / (2.0 * power_w))
    if z_pi is not None and z_pv is not None:
        z_vi = complex(np.sqrt(z_pi * z_pv))

    z_rec: float | None = None
    if z_pv is not None and 1.0 <= z_pv.real <= 1000.0:
        z_rec = float(z_pv.real)
    elif z_pi is not None and 1.0 <= z_pi.real <= 1000.0:
        z_rec = float(z_pi.real)
    z_cons: float | None = None
    if z_pi is not None and z_pv is not None and max(abs(z_pi), abs(z_pv)) > 1e-18:
        z_cons = float(abs(z_pi - z_pv) / max(abs(z_pi), abs(z_pv)))
    return PortImpedanceInfo(
        z_pi_ohm=z_pi,
        z_pv_ohm=z_pv,
        z_vi_ohm=z_vi,
        power_w=power_w,
        current_a=i_total if abs(i_total) > 1e-18 else None,
        voltage_v=v_total if hit_count >= n_seg // 2 else None,
        n_conductor_islands=len(islands),
        z0_recommended_ohm=z_rec,
        z_consistency_rel=z_cons,
    )


def compute_port_beta_sq_dk0_sq(asm: _Port2DAssembly, mode: PortMode2DFEM) -> complex:
    """Exact non-conjugate bilinear Hellmann-Feynman derivative `d(beta^2) / d(k0^2)`."""
    e_t = mode.e_t_full[asm.free_v]
    e_z = mode.e_z_full[asm.free_s]
    T_tt = asm.T_tt[asm.free_v, :][:, asm.free_v]
    M_tt = asm.M_tt[asm.free_v, :][:, asm.free_v]
    num = bilin_dot(e_t, T_tt @ e_t)
    den = bilin_dot(e_t, M_tt @ e_t)
    if asm.free_s.size > 0:
        B_tz = asm.B_tz[asm.free_v, :][:, asm.free_s]
        T_zz = asm.T_zz[asm.free_s, :][:, asm.free_s]
        num = num + (mode.beta**2) * bilin_dot(e_z, T_zz @ e_z)
        den = den + bilin_dot(e_t, B_tz @ e_z)
    if abs(den) <= 1e-30:
        return complex(mode.eps_eff)
    return complex(num / den)


def solve_waveport_2d_fem_multi_freq(
    vertices_3d: np.ndarray,
    port_tris: np.ndarray,
    freqs_hz: list[float] | np.ndarray,
    *,
    tri_eps_r: np.ndarray | None = None,
    tri_inv_mu_r: np.ndarray | None = None,
    pec_vertex_mask_global: np.ndarray | None = None,
    pec_edge_set_global: set[tuple[int, int]] | None = None,
    n_modes: int = 1,
    align_dir: tuple[float, float, float] | np.ndarray | None = None,
    use_fast_sparse: bool = True,
) -> tuple[_Port2DAssembly, list[list[tuple[PortMode2DFEM, np.ndarray]]]]:
    """Assemble a 2D `p=2` port ONCE and solve across multiple frequencies with warm start."""
    asm = _build_port_2d_assembly(
        vertices_3d,
        port_tris,
        tri_eps_r=tri_eps_r,
        tri_inv_mu_r=tri_inv_mu_r,
        pec_vertex_mask_global=pec_vertex_mask_global,
        pec_edge_set_global=pec_edge_set_global,
    )
    out: list[list[tuple[PortMode2DFEM, np.ndarray]]] = []
    warm: np.ndarray | None = None
    sig_hint: float | None = None
    for f_hz in freqs_hz:
        modes_f, warm = _solve_port_at_freq(
            asm,
            float(f_hz),
            n_modes=n_modes,
            align_dir=align_dir,
            use_fast_sparse=use_fast_sparse,
            sigma_eps_hint=sig_hint,
            v0_warm=warm,
        )
        if modes_f:
            sig_hint = float(np.real(modes_f[0][0].eps_eff))
        out.append(modes_f)
    return asm, out


def solve_waveport_2d_fem(
    vertices_3d: np.ndarray,
    port_tris: np.ndarray,
    freq_hz: float,
    *,
    tri_eps_r: np.ndarray | None = None,
    tri_inv_mu_r: np.ndarray | None = None,
    pec_vertex_mask_global: np.ndarray | None = None,
    pec_edge_set_global: set[tuple[int, int]] | None = None,
    n_modes: int = 1,
    align_dir: tuple[float, float, float] | np.ndarray | None = None,
    use_fast_sparse: bool = True,
    sigma_eps_hint: float | None = None,
    verts10: np.ndarray | None = None,
    tets10: np.ndarray | None = None,
    outer_rim_bc: Literal["pec", "pmc", "abc"] = "pec",
) -> list[tuple[PortMode2DFEM, np.ndarray]]:
    """Solve 2D `p=2` planar `H(curl) x H^1` wave-port eigenproblem (flat or curved 6-node)."""
    asm = _build_port_2d_assembly(
        vertices_3d,
        port_tris,
        tri_eps_r=tri_eps_r,
        tri_inv_mu_r=tri_inv_mu_r,
        pec_vertex_mask_global=pec_vertex_mask_global,
        pec_edge_set_global=pec_edge_set_global,
        outer_rim_bc=outer_rim_bc,
        verts10=verts10,
        tets10=tets10,
    )
    modes, _ = _solve_port_at_freq(
        asm,
        float(freq_hz),
        n_modes=n_modes,
        align_dir=align_dir,
        use_fast_sparse=use_fast_sparse,
        sigma_eps_hint=sigma_eps_hint,
    )
    return modes


def eval_port_mode_on_tet_face(
    mode: PortMode2DFEM,
    local_to_global: np.ndarray,
    tet_face_global_nodes: np.ndarray,
    bary_face: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `(e_t, g_t)` at `(n_q, 3)` barycentric points on a global tet port triangle."""
    g_nodes = [int(x) for x in tet_face_global_nodes]
    sg = sorted(g_nodes)
    lti = mode.tri_lookup[(sg[0], sg[1], sg[2])]
    g2col = {gid: col for col, gid in enumerate(g_nodes)}
    l_nodes = mode.local_tris[lti]
    cols = [g2col[int(local_to_global[int(lv)])] for lv in l_nodes]
    bary_local = bary_face[:, cols]
    return mode._eval_on_tri(lti, bary_local)


# Exact 12-point positive-weight Dunavant degree-6 rule on reference triangle (exact for p=3^2)
_DUNAVANT_12_PTS = np.array(
    [
        [0.873821971016996, 0.063089014491502, 0.063089014491502],
        [0.063089014491502, 0.873821971016996, 0.063089014491502],
        [0.063089014491502, 0.063089014491502, 0.873821971016996],
        [0.501426509658179, 0.249286745170910, 0.249286745170910],
        [0.249286745170910, 0.501426509658179, 0.249286745170910],
        [0.249286745170910, 0.249286745170910, 0.501426509658179],
        [0.636502499121399, 0.310352451033785, 0.053145049844816],
        [0.636502499121399, 0.053145049844816, 0.310352451033785],
        [0.310352451033785, 0.636502499121399, 0.053145049844816],
        [0.310352451033785, 0.053145049844816, 0.636502499121399],
        [0.053145049844816, 0.636502499121399, 0.310352451033785],
        [0.053145049844816, 0.310352451033785, 0.636502499121399],
    ],
    dtype=np.float64,
)
_DUNAVANT_12_WTS = np.array(
    [0.050844906370207] * 3 + [0.116786275726379] * 3 + [0.082851075618374] * 6,
    dtype=np.float64,
)


def _eval_2d_p3_basis_on_tri(
    bary: np.ndarray,
    grad_l: np.ndarray,
    ln: np.ndarray,
    edge_signs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate complete 15-DOF 2D Nedelec-I `p=3` vector & 10-DOF `P3` scalar bases."""
    n_q = int(bary.shape[0])
    phi = np.zeros((15, n_q, 2), dtype=np.float64)
    curl_p = np.zeros((15, n_q), dtype=np.float64)

    # 9 edge modes (3 order-1 Whitney + 3 order-2 grad + 3 order-3 grad)
    for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
        sgn = float(edge_signs[loc])
        la, lb = bary[:, a : a + 1], bary[:, b : b + 1]
        ga, gb = grad_l[a], grad_l[b]
        phi[loc] = sgn * (la * gb - lb * ga)
        curl_p[loc] = 2.0 * sgn * float(_cross2d(ga, gb))
        i0, i1 = (a, b) if sgn > 0.0 else (b, a)
        l0, l1 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1]
        g0, g1 = grad_l[i0], grad_l[i1]
        phi[3 + loc] = l0 * g1 + l1 * g0
        phi[6 + loc] = (2.0 * l0 * l1 - l1 * l1) * g0 + (l0 * l0 - 2.0 * l0 * l1) * g1

    # 6 face modes (2 order-2 rot + 1 order-3 grad bubble + 3 order-3 rot)
    trip = sorted((0, 1, 2), key=lambda k: int(ln[k]))
    i0, i1, i2 = trip[0], trip[1], trip[2]
    l0, l1, l2 = bary[:, i0 : i0 + 1], bary[:, i1 : i1 + 1], bary[:, i2 : i2 + 1]
    g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
    t1 = l1 * g2 - l2 * g1
    t2 = l2 * g0 - l0 * g2
    t3 = l0 * g1 - l1 * g0
    g12 = float(_cross2d(g1, g2))
    g20 = float(_cross2d(g2, g0))
    g01 = float(_cross2d(g0, g1))
    g0_t1 = _cross2d(g0[np.newaxis, :], t1)
    g1_t2 = _cross2d(g1[np.newaxis, :], t2)
    g2_t3 = _cross2d(g2[np.newaxis, :], t3)

    phi[9] = l0 * t1
    curl_p[9] = g0_t1 + 2.0 * l0[:, 0] * g12
    phi[10] = l1 * t2
    curl_p[10] = g1_t2 + 2.0 * l1[:, 0] * g20
    phi[11] = (l1 * l2) * g0 + (l0 * l2) * g1 + (l0 * l1) * g2
    phi[12] = (l0 * l0) * t1
    curl_p[12] = 2.0 * l0[:, 0] * g0_t1 + 2.0 * (l0[:, 0] ** 2) * g12
    phi[13] = (l1 * l1) * t2
    curl_p[13] = 2.0 * l1[:, 0] * g1_t2 + 2.0 * (l1[:, 0] ** 2) * g20
    phi[14] = (l2 * l2) * t3
    curl_p[14] = 2.0 * l2[:, 0] * g2_t3 + 2.0 * (l2[:, 0] ** 2) * g01

    # 10 P3 Lagrange scalar modes (3 vertices + 6 edge interior + 1 face centroid)
    psi = np.zeros((10, n_q), dtype=np.float64)
    gpsi = np.zeros((10, n_q, 2), dtype=np.float64)
    for k in range(3):
        lk = bary[:, k]
        psi[k] = 0.5 * lk * (3.0 * lk - 1.0) * (3.0 * lk - 2.0)
        gpsi[k] = (0.5 * (27.0 * lk * lk - 18.0 * lk + 2.0))[:, np.newaxis] * grad_l[k][
            np.newaxis, :
        ]
    for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
        sgn = float(edge_signs[loc])
        e0, e1 = (a, b) if sgn > 0.0 else (b, a)
        la, lb = bary[:, e0], bary[:, e1]
        ga, gb = grad_l[e0], grad_l[e1]
        psi[3 + 2 * loc] = 4.5 * la * lb * (3.0 * la - 1.0)
        gpsi[3 + 2 * loc] = 4.5 * (
            ((6.0 * la * lb - lb)[:, np.newaxis] * ga[np.newaxis, :])
            + ((3.0 * la * la - la)[:, np.newaxis] * gb[np.newaxis, :])
        )
        psi[3 + 2 * loc + 1] = 4.5 * la * lb * (3.0 * lb - 1.0)
        gpsi[3 + 2 * loc + 1] = 4.5 * (
            ((3.0 * lb * lb - lb)[:, np.newaxis] * ga[np.newaxis, :])
            + ((6.0 * la * lb - la)[:, np.newaxis] * gb[np.newaxis, :])
        )
    psi[9] = 27.0 * bary[:, 0] * bary[:, 1] * bary[:, 2]
    gpsi[9] = 27.0 * (
        (bary[:, 1] * bary[:, 2])[:, np.newaxis] * grad_l[0][np.newaxis, :]
        + (bary[:, 0] * bary[:, 2])[:, np.newaxis] * grad_l[1][np.newaxis, :]
        + (bary[:, 0] * bary[:, 1])[:, np.newaxis] * grad_l[2][np.newaxis, :]
    )
    return phi, curl_p, psi, gpsi


@dataclass(slots=True)
class PortMode2DP3FEM:
    """Computed `p=3` 2D vector wave-port mode (15 vec + 10 sca DOFs/tri, zero `.vdot(`)."""

    freq_hz: float
    beta: complex
    eps_eff: complex
    u_hat: np.ndarray
    v_hat: np.ndarray
    n_hat: np.ndarray
    origin: np.ndarray
    local_verts_2d: np.ndarray
    local_tris: np.ndarray
    tri_vec_dofs: np.ndarray  # (n_pt, 15)
    tri_edge_signs: np.ndarray  # (n_pt, 3)
    tri_sca_dofs: np.ndarray  # (n_pt, 10)
    tri_inv_mu_r: np.ndarray  # (n_pt,)
    e_t_full: np.ndarray
    e_z_full: np.ndarray
    tri_lookup: dict[tuple[int, int, int], int]
    order: int = 3

    def _eval_on_tri(self, local_ti: int, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tri = self.local_tris[local_ti]
        uv = self.local_verts_2d[tri]
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = uv
        grad_l = np.linalg.inv(mat)[1:, :].T
        phi, _, _, gpsi = _eval_2d_p3_basis_on_tri(
            bary, grad_l, tri, self.tri_edge_signs[local_ti]
        )
        vd = self.tri_vec_dofs[local_ti]
        sd = self.tri_sca_dofs[local_ti]
        et_2d = np.einsum("i,iqc->qc", self.e_t_full[vd], phi)
        gz_2d = np.einsum("k,kqc->qc", self.e_z_full[sd], gpsi)
        gt_2d = self.tri_inv_mu_r[local_ti] * (et_2d + gz_2d)
        et_3d = et_2d[:, 0:1] * self.u_hat + et_2d[:, 1:2] * self.v_hat
        gt_3d = gt_2d[:, 0:1] * self.u_hat + gt_2d[:, 1:2] * self.v_hat
        return et_3d, gt_3d


def _build_port_2d_p3_assembly(
    vertices_3d: np.ndarray,
    port_tris: np.ndarray,
    *,
    tri_eps_r: np.ndarray | None = None,
    tri_inv_mu_r: np.ndarray | None = None,
    pec_vertex_mask_global: np.ndarray | None = None,
    pec_edge_set_global: set[tuple[int, int]] | None = None,
    outer_rim_bc: Literal["pec", "pmc", "abc"] = "pec",
) -> _Port2DAssembly:
    """Assemble frequency-independent 2D `p=3` mixed `H(curl) x H^1` waveport operators."""
    verts = np.asarray(vertices_3d, dtype=np.float64)
    tris_g = np.asarray(port_tris, dtype=np.int64)
    n_pt = int(tris_g.shape[0])
    if n_pt == 0:
        raise ValueError("port_tris must be non-empty")

    eps_t = (
        np.ones(n_pt, dtype=np.complex128)
        if tri_eps_r is None
        else np.asarray(tri_eps_r, dtype=np.complex128).ravel()
    )
    imu_t = (
        np.ones(n_pt, dtype=np.complex128)
        if tri_inv_mu_r is None
        else np.asarray(tri_inv_mu_r, dtype=np.complex128).ravel()
    )

    local_to_global, inv_map = np.unique(tris_g.ravel(), return_inverse=True)
    local_tris = inv_map.reshape(tris_g.shape).astype(np.int64)
    n_pv = int(local_to_global.size)
    pts_3d = verts[local_to_global]
    origin, u_hat, v_hat, n_hat = _build_port_frame(pts_3d)
    rel = pts_3d - origin
    uv = np.column_stack([rel @ u_hat, rel @ v_hat])

    edge_map: dict[tuple[int, int], int] = {}
    edge_global_pairs: list[tuple[int, int]] = []
    edge_local_pairs: list[tuple[int, int]] = []
    edge_tri_count: dict[tuple[int, int], int] = {}
    tri_edge_ids = np.empty((n_pt, 3), dtype=np.int64)
    tri_edge_signs = np.empty((n_pt, 3), dtype=np.float64)
    tri_lookup: dict[tuple[int, int, int], int] = {}

    for ti in range(n_pt):
        gn = tris_g[ti]
        ln = local_tris[ti]
        sg = sorted((int(gn[0]), int(gn[1]), int(gn[2])))
        tri_lookup[(sg[0], sg[1], sg[2])] = ti
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            ga, gb = int(gn[a]), int(gn[b])
            la, lb = int(ln[a]), int(ln[b])
            if ga < gb:
                key, lpair, sgn = (ga, gb), (la, lb), 1.0
            else:
                key, lpair, sgn = (gb, ga), (lb, la), -1.0
            eid = edge_map.get(key)
            if eid is None:
                eid = len(edge_map)
                edge_map[key] = eid
                edge_global_pairs.append(key)
                edge_local_pairs.append(lpair)
            tri_edge_ids[ti, loc] = eid
            tri_edge_signs[ti, loc] = sgn
            edge_tri_count[key] = edge_tri_count.get(key, 0) + 1

    n_pe = len(edge_global_pairs)
    n_vec = 3 * n_pe + 6 * n_pt
    n_sca = n_pv + 2 * n_pe + n_pt

    tri_vec_dofs = np.empty((n_pt, 15), dtype=np.int64)
    tri_vec_dofs[:, 0:3] = tri_edge_ids
    tri_vec_dofs[:, 3:6] = n_pe + tri_edge_ids
    tri_vec_dofs[:, 6:9] = 2 * n_pe + tri_edge_ids
    base_f = 3 * n_pe + 6 * np.arange(n_pt, dtype=np.int64)
    for fi_loc in range(6):
        tri_vec_dofs[:, 9 + fi_loc] = base_f + fi_loc

    tri_sca_dofs = np.empty((n_pt, 10), dtype=np.int64)
    tri_sca_dofs[:, 0:3] = local_tris
    for loc in range(3):
        tri_sca_dofs[:, 3 + 2 * loc] = n_pv + 2 * tri_edge_ids[:, loc]
        tri_sca_dofs[:, 3 + 2 * loc + 1] = n_pv + 2 * tri_edge_ids[:, loc] + 1
    tri_sca_dofs[:, 9] = n_pv + 2 * n_pe + np.arange(n_pt, dtype=np.int64)

    pec_vec = np.zeros(n_vec, dtype=bool)
    pec_sca = np.zeros(n_sca, dtype=bool)
    pec_edge_flags = np.zeros(n_pe, dtype=bool)
    n_pec_edges = 0
    for eid, gpair in enumerate(edge_global_pairs):
        is_bnd = edge_tri_count[gpair] == 1
        in_set = pec_edge_set_global is not None and gpair in pec_edge_set_global
        # P0-17: Keep outer_rim_bc="pec" active even when interior pec_edge_set_global is passed!
        if in_set or (is_bnd and outer_rim_bc == "pec"):
            pec_vec[eid] = True
            pec_vec[n_pe + eid] = True
            pec_vec[2 * n_pe + eid] = True
            la, lb = edge_local_pairs[eid]
            pec_sca[la] = True
            pec_sca[lb] = True
            pec_sca[n_pv + 2 * eid] = True
            pec_sca[n_pv + 2 * eid + 1] = True
            pec_edge_flags[eid] = True
            n_pec_edges += 1
    if pec_vertex_mask_global is not None:
        pv_g = np.asarray(pec_vertex_mask_global, dtype=bool)
        pec_sca[:n_pv] |= pv_g[local_to_global]

    stt_r, stt_c, stt_v = [], [], []
    ttt_r, ttt_c, ttt_v = [], [], []
    mtt_r, mtt_c, mtt_v = [], [], []
    btz_r, btz_c, btz_v = [], [], []
    szz_r, szz_c, szz_v = [], [], []
    tzz_r, tzz_c, tzz_v = [], [], []

    ii15, jj15 = np.meshgrid(np.arange(15), np.arange(15), indexing="ij")
    i15, j15 = ii15.ravel(), jj15.ravel()
    ii10, jj10 = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
    i10, j10 = ii10.ravel(), jj10.ravel()
    ii1510, jj1510 = np.meshgrid(np.arange(15), np.arange(10), indexing="ij")
    i1510, j1510 = ii1510.ravel(), jj1510.ravel()

    for ti in range(n_pt):
        ln = local_tris[ti]
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = uv[ln]
        area = 0.5 * abs(float(np.linalg.det(mat)))
        if area <= 1e-24:
            continue
        grad_l = np.linalg.inv(mat)[1:, :].T
        phi, curl_p, psi, gpsi = _eval_2d_p3_basis_on_tri(
            _DUNAVANT_12_PTS, grad_l, ln, tri_edge_signs[ti]
        )
        wq = _DUNAVANT_12_WTS * area
        s_loc = np.einsum("q,iq,jq->ij", wq, curl_p, curl_p, optimize=True)
        m_loc = np.einsum("q,iqc,jqc->ij", wq, phi, phi, optimize=True)
        btz_loc = np.einsum("q,iqc,kqc->ik", wq, phi, gpsi, optimize=True)
        szz_loc = np.einsum("q,kqc,lqc->kl", wq, gpsi, gpsi, optimize=True)
        tzz_loc = np.einsum("q,kq,lq->kl", wq, psi, psi, optimize=True)

        eps_e = eps_t[ti]
        imu_e = imu_t[ti]
        vd = tri_vec_dofs[ti]
        sd = tri_sca_dofs[ti]
        stt_r.append(vd[i15])
        stt_c.append(vd[j15])
        stt_v.append((imu_e * s_loc).ravel())
        ttt_r.append(vd[i15])
        ttt_c.append(vd[j15])
        ttt_v.append((eps_e * m_loc).ravel())
        mtt_r.append(vd[i15])
        mtt_c.append(vd[j15])
        mtt_v.append((imu_e * m_loc).ravel())
        btz_r.append(vd[i1510])
        btz_c.append(sd[j1510])
        btz_v.append((imu_e * btz_loc).ravel())
        szz_r.append(sd[i10])
        szz_c.append(sd[j10])
        szz_v.append((imu_e * szz_loc).ravel())
        tzz_r.append(sd[i10])
        tzz_c.append(sd[j10])
        tzz_v.append((eps_e * tzz_loc).ravel())

    S_tt = sparse.csr_matrix(
        (np.concatenate(stt_v), (np.concatenate(stt_r), np.concatenate(stt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    T_tt = sparse.csr_matrix(
        (np.concatenate(ttt_v), (np.concatenate(ttt_r), np.concatenate(ttt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    M_tt = sparse.csr_matrix(
        (np.concatenate(mtt_v), (np.concatenate(mtt_r), np.concatenate(mtt_c))),
        shape=(n_vec, n_vec),
        dtype=np.complex128,
    )
    B_tz = sparse.csr_matrix(
        (np.concatenate(btz_v), (np.concatenate(btz_r), np.concatenate(btz_c))),
        shape=(n_vec, n_sca),
        dtype=np.complex128,
    )
    S_zz = sparse.csr_matrix(
        (np.concatenate(szz_v), (np.concatenate(szz_r), np.concatenate(szz_c))),
        shape=(n_sca, n_sca),
        dtype=np.complex128,
    )
    T_zz = sparse.csr_matrix(
        (np.concatenate(tzz_v), (np.concatenate(tzz_r), np.concatenate(tzz_c))),
        shape=(n_sca, n_sca),
        dtype=np.complex128,
    )
    free_v = np.flatnonzero(~pec_vec)
    free_s = np.flatnonzero(~pec_sca)
    if free_v.size == 0:
        raise ValueError("All 2D p=3 port DOFs are marked PEC; no propagating modes possible")

    return _Port2DAssembly(
        S_tt=S_tt,
        T_tt=T_tt,
        M_tt=M_tt,
        B_tz=B_tz,
        S_zz=S_zz,
        T_zz=T_zz,
        free_v=free_v,
        free_s=free_s,
        n_vec=n_vec,
        n_sca=n_sca,
        eps_t=eps_t,
        imu_t=imu_t,
        local_to_global=local_to_global,
        uv=uv,
        local_tris=local_tris,
        tri_vec_dofs=tri_vec_dofs,
        tri_edge_signs=tri_edge_signs,
        tri_sca_dofs=tri_sca_dofs,
        tri_lookup=tri_lookup,
        origin=origin,
        u_hat=u_hat,
        v_hat=v_hat,
        n_hat=n_hat,
        n_pec_edges=n_pec_edges,
        pec_edge_flags=pec_edge_flags,
        edge_local_pairs=tuple(edge_local_pairs),
        outer_rim_bc=outer_rim_bc,
    )


def solve_waveport_2d_p3_fem(
    vertices_3d: np.ndarray,
    port_tris: np.ndarray,
    freq_hz: float,
    *,
    tri_eps_r: np.ndarray | None = None,
    tri_inv_mu_r: np.ndarray | None = None,
    pec_vertex_mask_global: np.ndarray | None = None,
    pec_edge_set_global: set[tuple[int, int]] | None = None,
    outer_rim_bc: Literal["pec", "pmc", "abc"] = "pec",
    n_modes: int = 1,
    align_dir: tuple[float, float, float] | np.ndarray | None = None,
    use_fast_sparse: bool = True,
    sigma_eps_hint: float | None = None,
) -> list[tuple[PortMode2DP3FEM, np.ndarray]]:
    """Solve exact 2D `p=3` planar `H(curl) x H^1` waveport eigenproblem (15 vec + 10 sca/tri).

    Uses 12-point degree-6 Dunavant quadrature and strictly non-conjugate `bilin_dot`
    modal normalization (zero `.vdot(`), achieving higher-order dispersion accuracy than `p=2`.
    """
    asm = _build_port_2d_p3_assembly(
        vertices_3d,
        port_tris,
        tri_eps_r=tri_eps_r,
        tri_inv_mu_r=tri_inv_mu_r,
        pec_vertex_mask_global=pec_vertex_mask_global,
        pec_edge_set_global=pec_edge_set_global,
        outer_rim_bc=outer_rim_bc,
    )
    modes_p2_shell, _ = _solve_port_at_freq(
        asm,
        float(freq_hz),
        n_modes=n_modes,
        align_dir=None,
        use_fast_sparse=use_fast_sparse,
        sigma_eps_hint=sigma_eps_hint,
    )
    out: list[tuple[PortMode2DP3FEM, np.ndarray]] = []
    for m_sh, l2g in modes_p2_shell:
        m3 = PortMode2DP3FEM(
            freq_hz=m_sh.freq_hz,
            beta=m_sh.beta,
            eps_eff=m_sh.eps_eff,
            u_hat=m_sh.u_hat,
            v_hat=m_sh.v_hat,
            n_hat=m_sh.n_hat,
            origin=m_sh.origin,
            local_verts_2d=m_sh.local_verts_2d,
            local_tris=m_sh.local_tris,
            tri_vec_dofs=m_sh.tri_vec_dofs,
            tri_edge_signs=m_sh.tri_edge_signs,
            tri_sca_dofs=m_sh.tri_sca_dofs,
            tri_inv_mu_r=m_sh.tri_inv_mu_r,
            e_t_full=m_sh.e_t_full,
            e_z_full=m_sh.e_z_full,
            tri_lookup=m_sh.tri_lookup,
        )
        _align_mode_polarity_canonical(asm, m3, align_dir=align_dir)
        out.append((m3, l2g))
    return out


__all__ = [
    "PortMode2DFEM",
    "PortMode2DP3FEM",
    "compute_port_beta_sq_dk0_sq",
    "eval_port_mode_on_tet_face",
    "port_cross_section_fingerprint",
    "solve_waveport_2d_fem",
    "solve_waveport_2d_fem_multi_freq",
    "solve_waveport_2d_p3_fem",
]
