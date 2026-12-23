"""Clean-room 3D Nodal DGTD + Local Time-Stepping (LTS) + CFS-UPML (`W15 / C-330-1`).

Implements first-principles 3D tetrahedral nodal Discontinuous Galerkin Time-Domain Maxwell
equations (Hesthaven & Warburton 2008, Ch. 10) with:
- Exact order `p=1` (4-node) and `p=2` (10-node) reference differentiation, mass & LIFT operators;
- Exact Hesthaven-Warburton Eq. 10.5 upwind numerical fluxes (`dE_h/dt <= 0` semi-discrete);
- Carpenter-Kennedy 5-stage 4th-order LSERK4 & 2-tier multi-rate Local Time-Stepping (LTS);
- Unsplit CFS-UPML absorbing layers along z for reflectionless broadband waveguide sweeps;
- Pure-NumPy FP64 golden reference (`<= 1e-13` parity vs Rust `rayon` `dgtd_lts.rs`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from rfauto_helm.fem.nedelec_p3 import _KEAST_11_PTS, _KEAST_11_WTS
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData

EPS_0: float = 8.854_187_812_8e-12
MU_0: float = 4.0e-7 * math.pi
C_0: float = 1.0 / math.sqrt(EPS_0 * MU_0)

_RK4A = np.array(
    [
        0.0,
        -567301805773.0 / 1357537059087.0,
        -2404267990393.0 / 2016746695238.0,
        -3550918686646.0 / 2091501179385.0,
        -1275806237668.0 / 842570457699.0,
    ],
    dtype=np.float64,
)
_RK4B = np.array(
    [
        1432997174477.0 / 9575080441755.0,
        5161836677717.0 / 13612068292357.0,
        1720146321549.0 / 2090206949498.0,
        3134564353537.0 / 4481467310338.0,
        2277821191437.0 / 14882151754819.0,
    ],
    dtype=np.float64,
)
_RK4C = np.array(
    [
        0.0,
        1432997174477.0 / 9575080441755.0,
        2526269341429.0 / 6820363962896.0,
        2006345519317.0 / 3224310063776.0,
        2802321613138.0 / 2924317926251.0,
    ],
    dtype=np.float64,
)

# Outward-oriented reference tet faces: v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), v3=(0,0,1)
_REF_FACES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 1),  # z = 0, outward normal (0, 0, -1)
    (0, 1, 3),  # y = 0, outward normal (0, -1, 0)
    (1, 2, 3),  # x+y+z = 1, outward normal (1, 1, 1)/sqrt(3)
    (0, 3, 2),  # x = 0, outward normal (-1, 0, 0)
)
# P2 6-edge midpoint pairs (matching 10-node Lagrange tet ordering)
_P2_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (0, 2),
    (0, 3),
    (1, 3),
    (2, 3),
)

_DUN7_BARY = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [0.059_715_871_789_770, 0.470_142_064_105_115, 0.470_142_064_105_115],
        [0.470_142_064_105_115, 0.059_715_871_789_770, 0.470_142_064_105_115],
        [0.470_142_064_105_115, 0.470_142_064_105_115, 0.059_715_871_789_770],
        [0.797_426_985_353_087, 0.101_286_507_323_456, 0.101_286_507_323_456],
        [0.101_286_507_323_456, 0.797_426_985_353_087, 0.101_286_507_323_456],
        [0.101_286_507_323_456, 0.101_286_507_323_456, 0.797_426_985_353_087],
    ],
    dtype=np.float64,
)
_DUN7_WT = np.array(
    [
        0.225_000_000_000_000,
        0.132_394_152_788_506,
        0.132_394_152_788_506,
        0.132_394_152_788_506,
        0.125_939_180_544_827,
        0.125_939_180_544_827,
        0.125_939_180_544_827,
    ],
    dtype=np.float64,
)


def _eval_tet_lagrange_and_grads(bary: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate nodal Lagrange basis ``N(q, a)`` and reference gradients ``dN(q, a, 3)``."""
    # bary: (nq, 4) with l0 = 1 - r - s - t, l1 = r, l2 = s, l3 = t
    nq = int(bary.shape[0])
    dl = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    if order == 1:
        n_val = bary.copy()
        dn_val = np.broadcast_to(dl[np.newaxis, :, :], (nq, 4, 3)).copy()
        return n_val, dn_val
    if order == 2:
        n_val = np.zeros((nq, 10), dtype=np.float64)
        dn_val = np.zeros((nq, 10, 3), dtype=np.float64)
        for i in range(4):
            li = bary[:, i]
            n_val[:, i] = li * (2.0 * li - 1.0)
            dn_val[:, i, :] = (4.0 * li - 1.0)[:, np.newaxis] * dl[i][np.newaxis, :]
        for ei, (a, b) in enumerate(_P2_EDGES):
            la, lb = bary[:, a], bary[:, b]
            n_val[:, 4 + ei] = 4.0 * la * lb
            dn_val[:, 4 + ei, :] = 4.0 * (
                lb[:, np.newaxis] * dl[a][np.newaxis, :] + la[:, np.newaxis] * dl[b][np.newaxis, :]
            )
        return n_val, dn_val
    raise ValueError(f"Unsupported DGTD order {order!r}; expected 1 or 2")


def build_dgtd_reference_operators(order: int = 2) -> dict[str, np.ndarray]:
    """Build exact unit-volume ``M_hat``, ``Dr``, ``Ds``, ``Dt``, ``LIFT``, ``Fmask`` & nodes."""
    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order!r}")

    v_ref = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    if order == 1:
        ref_nodes = v_ref.copy()
        n_p, n_fp = 4, 3
    else:
        mids = np.array([0.5 * (v_ref[a] + v_ref[b]) for a, b in _P2_EDGES], dtype=np.float64)
        ref_nodes = np.vstack([v_ref, mids])
        n_p, n_fp = 10, 6

    node_bary = np.column_stack(
        [
            1.0 - ref_nodes[:, 0] - ref_nodes[:, 1] - ref_nodes[:, 2],
            ref_nodes[:, 0],
            ref_nodes[:, 1],
            ref_nodes[:, 2],
        ]
    )
    _, dn_nodes = _eval_tet_lagrange_and_grads(node_bary, order)
    dr = np.ascontiguousarray(dn_nodes[:, :, 0], dtype=np.float64)
    ds = np.ascontiguousarray(dn_nodes[:, :, 1], dtype=np.float64)
    dt_mat = np.ascontiguousarray(dn_nodes[:, :, 2], dtype=np.float64)

    # Exact unit-volume mass matrix M_hat (11-pt Keast degree-4 quadrature, weights sum to 1)
    keast_bary = np.column_stack(
        [
            1.0 - _KEAST_11_PTS[:, 0] - _KEAST_11_PTS[:, 1] - _KEAST_11_PTS[:, 2],
            _KEAST_11_PTS[:, 0],
            _KEAST_11_PTS[:, 1],
            _KEAST_11_PTS[:, 2],
        ]
    )
    n_k, _ = _eval_tet_lagrange_and_grads(keast_bary, order)
    keast_wts_unit = _KEAST_11_WTS / float(np.sum(_KEAST_11_WTS))
    m_hat = (n_k.T * keast_wts_unit[np.newaxis, :]) @ n_k
    m_hat = 0.5 * (m_hat + m_hat.T)
    m_hat_inv = np.linalg.inv(m_hat)

    # Exact unit-area face mass matrix M_f (7-pt Dunavant degree-5 quadrature, weights sum to 1)
    edge_lookup: dict[tuple[int, int], int] = {}
    for ei, (a, b) in enumerate(_P2_EDGES):
        edge_lookup[(min(a, b), max(a, b))] = 4 + ei

    fmask_list: list[int] = []
    lift = np.zeros((n_p, 4 * n_fp), dtype=np.float64)
    for fi, (a, b, c) in enumerate(_REF_FACES):
        if order == 1:
            face_nodes = [a, b, c]
        else:
            e_ab = edge_lookup[(min(a, b), max(a, b))]
            e_bc = edge_lookup[(min(b, c), max(b, c))]
            e_ca = edge_lookup[(min(c, a), max(c, a))]
            face_nodes = [a, b, c, e_ab, e_bc, e_ca]
        fmask_list.extend(face_nodes)

        # Map 7-pt Dunavant face barycentric points into 3D tet barycentric coordinates
        q_bary = np.zeros((7, 4), dtype=np.float64)
        q_bary[:, a] = _DUN7_BARY[:, 0]
        q_bary[:, b] = _DUN7_BARY[:, 1]
        q_bary[:, c] = _DUN7_BARY[:, 2]
        n_q, _ = _eval_tet_lagrange_and_grads(q_bary, order)
        # Unit-area face mass submatrix for nodes on face `fi`
        n_qf = n_q[:, face_nodes]  # (7, n_fp)
        mf_hat = (n_qf.T * _DUN7_WT[np.newaxis, :]) @ n_qf
        e_face = np.zeros((n_p, n_fp), dtype=np.float64)
        for la, g_node in enumerate(face_nodes):
            e_face[g_node, :] = mf_hat[la, :]
        lift[:, fi * n_fp : (fi + 1) * n_fp] = m_hat_inv @ e_face

    return {
        "order": np.array([order], dtype=np.int64),
        "ref_nodes": np.ascontiguousarray(ref_nodes, dtype=np.float64),
        "dr": dr,
        "ds": ds,
        "dt_mat": dt_mat,
        "m_hat": np.ascontiguousarray(m_hat, dtype=np.float64),
        "lift": np.ascontiguousarray(lift, dtype=np.float64),
        "fmask": np.ascontiguousarray(fmask_list, dtype=np.int64),
    }


@dataclass(slots=True)
class DgtdMesh:
    """Preprocessed 3D tetrahedral DGTD mesh with connectivity, CFL & LTS tier metadata."""

    order: int
    n_elem: int
    n_p: int
    n_fp: int
    vertices: np.ndarray
    tets: np.ndarray
    node_xyz: np.ndarray  # (n_elem, n_p, 3)
    elem_vols: np.ndarray  # (n_elem,)
    dr: np.ndarray
    ds: np.ndarray
    dt_mat: np.ndarray
    m_hat: np.ndarray
    lift: np.ndarray
    fmask: np.ndarray
    geom: np.ndarray  # (n_elem, 9)
    fscale: np.ndarray  # (n_elem, 4)
    normals: np.ndarray  # (n_elem, 12)
    nbr_elem: np.ndarray  # (n_elem, 4)
    nbr_node: np.ndarray  # (n_elem, 4 * n_fp)
    bc_type: np.ndarray  # (n_elem, 4)
    eps_r: np.ndarray
    mu_r: np.ndarray
    sigma_e: np.ndarray
    sigma_pml_z: np.ndarray
    alpha_pml_z: np.ndarray
    dt_elem_cfl: np.ndarray
    dt_min_cfl: float
    lts_levels: np.ndarray  # (n_elem,) int32


def build_dgtd_mesh(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    order: int = 2,
    eps_r_elem: np.ndarray | None = None,
    mu_r_elem: np.ndarray | None = None,
    sigma_e_elem: np.ndarray | None = None,
    sigma_pml_z_elem: np.ndarray | None = None,
    alpha_pml_z_elem: np.ndarray | None = None,
    bc_classifier: Callable[[np.ndarray, np.ndarray], int] | None = None,
    cfl: float = 0.35,
    enable_lts: bool = False,
) -> DgtdMesh:
    """Construct a preprocessed 3D tetrahedral nodal DGTD mesh with exact face matching.

    ``bc_classifier(face_centroid, outward_normal)`` returns boundary code on exterior faces:
    ``1`` = PEC (default), ``2`` = PMC, ``3`` = Silver-Muller ABC.
    """
    ops = build_dgtd_reference_operators(order)
    ref_nodes = ops["ref_nodes"]
    fmask = ops["fmask"]
    n_p = int(ref_nodes.shape[0])
    n_fp = int(fmask.size // 4)

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    t_arr = np.ascontiguousarray(tets, dtype=np.int64).copy()
    n_elem = int(t_arr.shape[0])

    # Enforce positive orientation on all tetrahedra
    for k in range(n_elem):
        p0, p1, p2, p3 = v[t_arr[k]]
        det = float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)))
        if det < 0.0:
            t_arr[k, 2], t_arr[k, 3] = t_arr[k, 3], t_arr[k, 2]
        elif abs(det) <= 1.0e-30:
            raise ValueError(f"Degenerate zero-volume tetrahedron at index {k}")

    eps_r = (
        np.ones(n_elem, dtype=np.float64)
        if eps_r_elem is None
        else np.ascontiguousarray(eps_r_elem, dtype=np.float64)
    )
    mu_r = (
        np.ones(n_elem, dtype=np.float64)
        if mu_r_elem is None
        else np.ascontiguousarray(mu_r_elem, dtype=np.float64)
    )
    sigma_e = (
        np.zeros(n_elem, dtype=np.float64)
        if sigma_e_elem is None
        else np.ascontiguousarray(sigma_e_elem, dtype=np.float64)
    )
    sigma_pml = (
        np.zeros(n_elem, dtype=np.float64)
        if sigma_pml_z_elem is None
        else np.ascontiguousarray(sigma_pml_z_elem, dtype=np.float64)
    )
    alpha_pml = (
        np.zeros(n_elem, dtype=np.float64)
        if alpha_pml_z_elem is None
        else np.ascontiguousarray(alpha_pml_z_elem, dtype=np.float64)
    )

    geom = np.zeros((n_elem, 9), dtype=np.float64)
    elem_vols = np.zeros(n_elem, dtype=np.float64)
    fscale = np.zeros((n_elem, 4), dtype=np.float64)
    normals = np.zeros((n_elem, 12), dtype=np.float64)
    node_xyz = np.zeros((n_elem, n_p, 3), dtype=np.float64)
    dt_elem = np.zeros(n_elem, dtype=np.float64)

    face_map: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for k in range(n_elem):
        nd = t_arr[k]
        p0, p1, p2, p3 = v[nd]
        jac = np.column_stack([p1 - p0, p2 - p0, p3 - p0])  # dx / d(r,s,t)
        det = float(np.linalg.det(jac))
        vol = det / 6.0
        elem_vols[k] = vol
        inv_j = np.linalg.inv(jac)  # rows: grad(r), grad(s), grad(t)
        geom[k, 0:3] = inv_j[0]
        geom[k, 3:6] = inv_j[1]
        geom[k, 6:9] = inv_j[2]

        # Physical node coordinates
        node_xyz[k] = p0[np.newaxis, :] + ref_nodes @ jac.T

        area_sum = 0.0
        for fi, (a, b, c) in enumerate(_REF_FACES):
            va, vb, vc = v[nd[a]], v[nd[b]], v[nd[c]]
            cross = np.cross(vb - va, vc - va)
            norm_c = float(np.linalg.norm(cross))
            area = 0.5 * norm_c
            area_sum += area
            n_hat = cross / norm_c
            # Verify outward orientation relative to opposite vertex
            opp = 6 - (a + b + c)
            if float(np.dot(n_hat, v[nd[opp]] - va)) > 0.0:
                n_hat = -n_hat
            fscale[k, fi] = area / vol
            normals[k, fi * 3 : (fi + 1) * 3] = n_hat
            s_key = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            key = (s_key[0], s_key[1], s_key[2])
            face_map.setdefault(key, []).append((k, fi))

        # Inscribed radius h_in = 3 * V / sum(A_f), wave speed c_k = c0 / sqrt(eps_r * mu_r)
        r_in = 3.0 * vol / max(area_sum, 1.0e-30)
        c_k = C_0 / math.sqrt(float(eps_r[k] * mu_r[k]))
        dt_elem[k] = float(cfl) * r_in / (c_k * float(2 * order + 1))

    nbr_elem = np.full((n_elem, 4), -1, dtype=np.int64)
    nbr_node = np.zeros((n_elem, 4 * n_fp), dtype=np.int64)
    bc_type = np.zeros((n_elem, 4), dtype=np.int64)

    for owners in face_map.values():
        if len(owners) == 2:
            (k1, f1), (k2, f2) = owners
            nbr_elem[k1, f1] = k2
            nbr_elem[k2, f2] = k1
            bc_type[k1, f1] = 0
            bc_type[k2, f2] = 0
            # Match physical nodal coordinates across the shared face
            f1_locs = fmask[f1 * n_fp : (f1 + 1) * n_fp]
            f2_locs = fmask[f2 * n_fp : (f2 + 1) * n_fp]
            pts1 = node_xyz[k1, f1_locs]
            pts2 = node_xyz[k2, f2_locs]
            for l1 in range(n_fp):
                d2 = np.linalg.norm(pts2 - pts1[l1][np.newaxis, :], axis=1)
                j2 = int(np.argmin(d2))
                nbr_node[k1, f1 * n_fp + l1] = int(f2_locs[j2])
            for l2 in range(n_fp):
                d1 = np.linalg.norm(pts1 - pts2[l2][np.newaxis, :], axis=1)
                j1 = int(np.argmin(d1))
                nbr_node[k2, f2 * n_fp + l2] = int(f1_locs[j1])
        else:
            k1, f1 = owners[0]
            f_locs = fmask[f1 * n_fp : (f1 + 1) * n_fp]
            fc = np.mean(node_xyz[k1, f_locs[:3]], axis=0)
            nh = normals[k1, f1 * 3 : (f1 + 1) * 3]
            bc_type[k1, f1] = 1 if bc_classifier is None else int(bc_classifier(fc, nh))

    dt_min = float(np.min(dt_elem))
    if enable_lts:
        lts_levels = np.where(dt_elem >= 2.0 * dt_min, 1, 0).astype(np.int32)
    else:
        lts_levels = np.zeros(n_elem, dtype=np.int32)

    return DgtdMesh(
        order=order,
        n_elem=n_elem,
        n_p=n_p,
        n_fp=n_fp,
        vertices=v,
        tets=t_arr,
        node_xyz=node_xyz,
        elem_vols=elem_vols,
        dr=ops["dr"],
        ds=ops["ds"],
        dt_mat=ops["dt_mat"],
        m_hat=ops["m_hat"],
        lift=ops["lift"],
        fmask=fmask,
        geom=geom,
        fscale=fscale,
        normals=normals,
        nbr_elem=nbr_elem,
        nbr_node=nbr_node,
        bc_type=bc_type,
        eps_r=eps_r,
        mu_r=mu_r,
        sigma_e=sigma_e,
        sigma_pml_z=sigma_pml,
        alpha_pml_z=alpha_pml,
        dt_elem_cfl=dt_elem,
        dt_min_cfl=dt_min,
        lts_levels=lts_levels,
    )


def _eval_pulse_amp_py(t: float, amp: float, fc: float, t0: float, tau: float) -> float:
    if amp == 0.0 or tau <= 0.0:
        return 0.0
    dt = t - t0
    env = math.exp(-0.5 * (dt / tau) ** 2)
    return amp * env * math.cos(2.0 * math.pi * fc * dt) if fc > 0.0 else amp * env


def dgtd_eval_rhs_gold_ref(
    mesh: DgtdMesh,
    state: np.ndarray,
    *,
    j_src_xyz: np.ndarray | None = None,
    j_amp: float = 0.0,
) -> np.ndarray:
    """Pure-NumPy FP64 golden reference for Hesthaven-Warburton Eq. 10.5 DGTD + CFS-UPML RHS."""
    n_p = mesh.n_p
    n_fp = mesh.n_fp
    st = np.asarray(state, dtype=np.float64).reshape(mesh.n_elem, 8, n_p)
    rhs = np.zeros_like(st)
    j_arr = (
        None
        if j_src_xyz is None
        else np.asarray(j_src_xyz, dtype=np.float64).reshape(mesh.n_elem, n_p, 3)
    )

    def _curl(
        fx: np.ndarray,
        fy: np.ndarray,
        fz: np.ndarray,
        geom_k: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rx, ry, rz, sx, sy, sz, tx, ty, tz = geom_k
        fxr, fxs, fxt = mesh.dr @ fx, mesh.ds @ fx, mesh.dt_mat @ fx
        fyr, fys, fyt = mesh.dr @ fy, mesh.ds @ fy, mesh.dt_mat @ fy
        fzr, fzs, fzt = mesh.dr @ fz, mesh.ds @ fz, mesh.dt_mat @ fz
        cx = (ry * fzr + sy * fzs + ty * fzt) - (rz * fyr + sz * fys + tz * fyt)
        cy = (rz * fxr + sz * fxs + tz * fxt) - (rx * fzr + sx * fzs + tx * fzt)
        cz = (rx * fyr + sx * fys + tx * fyt) - (ry * fxr + sy * fxs + ty * fxt)
        return cx, cy, cz

    for k in range(mesh.n_elem):
        ex, ey, ez, hx, hy, hz, pez, phz = st[k]
        geom_k = mesh.geom[k]
        eps_m = EPS_0 * float(mesh.eps_r[k])
        mu_m = MU_0 * float(mesh.mu_r[k])
        z_m = math.sqrt(mu_m / eps_m)
        y_m = 1.0 / z_m

        curl_hx, curl_hy, curl_hz = _curl(hx, hy, hz, geom_k)
        curl_ex, curl_ey, curl_ez = _curl(ex, ey, ez, geom_k)

        flux_e = np.zeros((4 * n_fp, 3), dtype=np.float64)
        flux_h = np.zeros((4 * n_fp, 3), dtype=np.float64)
        for fi in range(4):
            fs = float(mesh.fscale[k, fi])
            n_hat = mesh.normals[k, fi * 3 : (fi + 1) * 3]
            bc = int(mesh.bc_type[k, fi])
            nbr = int(mesh.nbr_elem[k, fi])
            if bc == 0 and nbr >= 0:
                eps_p = EPS_0 * float(mesh.eps_r[nbr])
                mu_p = MU_0 * float(mesh.mu_r[nbr])
                z_p = math.sqrt(mu_p / eps_p)
                y_p = 1.0 / z_p
            else:
                z_p, y_p = z_m, y_m
            for lf in range(n_fp):
                fm_idx = fi * n_fp + lf
                loc = int(mesh.fmask[fm_idx])
                e_m = np.array([ex[loc], ey[loc], ez[loc]])
                h_m = np.array([hx[loc], hy[loc], hz[loc]])
                if bc == 0 and nbr >= 0:
                    nb_loc = int(mesh.nbr_node[k, fm_idx])
                    e_p = st[nbr, 0:3, nb_loc]
                    h_p = st[nbr, 3:6, nb_loc]
                    de, dh = e_p - e_m, h_p - h_m
                elif bc == 1:
                    de, dh = -2.0 * e_m, np.zeros(3)
                elif bc == 2:
                    de, dh = np.zeros(3), -2.0 * h_m
                else:
                    de, dh = -e_m, -h_m
                nx_de = np.cross(n_hat, de)
                nx_dh = np.cross(n_hat, dh)
                flux_e[fm_idx] = (fs / (z_m + z_p)) * np.cross(n_hat, z_p * dh - nx_de)
                flux_h[fm_idx] = (fs / (y_m + y_p)) * np.cross(n_hat, y_p * de + nx_dh)

        lfe = mesh.lift @ flux_e  # (n_p, 3)
        lfh = mesh.lift @ flux_h
        sig_e = float(mesh.sigma_e[k])
        sig_pml = float(mesh.sigma_pml_z[k])
        alp_pml = float(mesh.alpha_pml_z[k])
        js = np.zeros((n_p, 3)) if (j_arr is None or j_amp == 0.0) else j_amp * j_arr[k]

        r_ex = (curl_hx + lfe[:, 0] - sig_e * ex - js[:, 0]) / eps_m
        r_ey = (curl_hy + lfe[:, 1] - sig_e * ey - js[:, 1]) / eps_m
        r_ez = (curl_hz + lfe[:, 2] - sig_e * ez - js[:, 2]) / eps_m
        r_hx = -(curl_ex + lfh[:, 0]) / mu_m
        r_hy = -(curl_ey + lfh[:, 1]) / mu_m
        r_hz = -(curl_ez + lfh[:, 2]) / mu_m

        sp = sig_pml / EPS_0
        ap = alp_pml / EPS_0
        rhs[k, 0] = r_ex - sp * ex
        rhs[k, 1] = r_ey - sp * ey
        rhs[k, 2] = r_ez + sp * pez
        rhs[k, 3] = r_hx - sp * hx
        rhs[k, 4] = r_hy - sp * hy
        rhs[k, 5] = r_hz + sp * phz
        if sig_pml > 0.0:
            rhs[k, 6] = r_ez - ap * pez
            rhs[k, 7] = r_hz - ap * phz
    return rhs.ravel()


def dgtd_eval_rhs(
    mesh: DgtdMesh,
    state: np.ndarray,
    *,
    j_src_xyz: np.ndarray | None = None,
    j_amp: float = 0.0,
    use_rust: bool = True,
) -> tuple[np.ndarray, str]:
    """Evaluate 3D DGTD + CFS-UPML RHS via Rust `rayon` (or FP64 gold ref fallback)."""
    st = np.ascontiguousarray(state, dtype=np.float64).ravel()
    j_flat = (
        None if j_src_xyz is None else np.ascontiguousarray(j_src_xyz, dtype=np.float64).ravel()
    )
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "dgtd_eval_rhs_rs", None)
            if fn is not None:
                out = fn(
                    mesh.dr,
                    mesh.ds,
                    mesh.dt_mat,
                    mesh.lift,
                    mesh.fmask,
                    mesh.geom,
                    mesh.fscale,
                    mesh.normals,
                    mesh.nbr_elem,
                    mesh.nbr_node,
                    mesh.bc_type,
                    mesh.eps_r,
                    mesh.mu_r,
                    mesh.sigma_e,
                    mesh.sigma_pml_z,
                    mesh.alpha_pml_z,
                    st,
                    j_flat,
                    float(j_amp),
                )
                return np.asarray(out, dtype=np.float64), "rust_rayon"
        except ImportError:
            pass
    return dgtd_eval_rhs_gold_ref(mesh, st, j_src_xyz=j_flat, j_amp=j_amp), "python_gold_ref"


def dgtd_run_lts_gold_ref(
    mesh: DgtdMesh,
    state_init: np.ndarray,
    dt_base: float,
    n_steps: int,
    *,
    j_src_xyz: np.ndarray | None = None,
    pulse_amp: float = 0.0,
    pulse_fc: float = 0.0,
    pulse_t0: float = 0.0,
    pulse_tau: float = 1.0,
) -> np.ndarray:
    """Pure-NumPy FP64 LSERK4 golden reference marching (for Rust parity verification)."""
    st = np.ascontiguousarray(state_init, dtype=np.float64).ravel().copy()
    t = 0.0
    for _ in range(int(n_steps)):
        res = np.zeros_like(st)
        for s in range(5):
            amp_s = _eval_pulse_amp_py(
                t + float(_RK4C[s]) * dt_base, pulse_amp, pulse_fc, pulse_t0, pulse_tau
            )
            rhs = dgtd_eval_rhs_gold_ref(mesh, st, j_src_xyz=j_src_xyz, j_amp=amp_s)
            res = float(_RK4A[s]) * res + dt_base * rhs
            st = st + float(_RK4B[s]) * res
        t += dt_base
    return st


@dataclass(frozen=True, slots=True)
class DgtdRunResult:
    """Result of a 3D DGTD + LTS time-domain simulation."""

    state_final: np.ndarray
    probe_history: np.ndarray
    energy_history: np.ndarray
    rhs_evals: np.ndarray
    dt_base: float
    n_steps: int
    backend: str


def dgtd_run_lts(
    mesh: DgtdMesh,
    state_init: np.ndarray,
    dt_base: float,
    n_steps: int,
    *,
    lts_levels: np.ndarray | None = None,
    j_src_xyz: np.ndarray | None = None,
    pulse_amp: float = 0.0,
    pulse_fc: float = 0.0,
    pulse_t0: float = 0.0,
    pulse_tau: float = 1.0,
    probe_indices: np.ndarray | None = None,
    probe_weights: np.ndarray | None = None,
    probe_groups: np.ndarray | None = None,
    n_probes: int = 0,
    record_energy: bool = False,
) -> DgtdRunResult:
    """Run GIL-free Rust `rayon` LSERK4 or 2-tier multi-rate LTS time marching."""
    from rfauto_helm import _helm_core

    st0 = np.ascontiguousarray(state_init, dtype=np.float64).ravel()
    lv = mesh.lts_levels if lts_levels is None else np.ascontiguousarray(lts_levels, dtype=np.int32)
    j_flat = (
        None if j_src_xyz is None else np.ascontiguousarray(j_src_xyz, dtype=np.float64).ravel()
    )
    p_idx = None if probe_indices is None else np.ascontiguousarray(probe_indices, dtype=np.int64)
    p_wt = None if probe_weights is None else np.ascontiguousarray(probe_weights, dtype=np.float64)
    p_grp = None if probe_groups is None else np.ascontiguousarray(probe_groups, dtype=np.int64)

    out = dict(
        _helm_core.dgtd_run_lts_rs(
            mesh.dr,
            mesh.ds,
            mesh.dt_mat,
            mesh.lift,
            mesh.fmask,
            mesh.geom,
            mesh.fscale,
            mesh.normals,
            mesh.nbr_elem,
            mesh.nbr_node,
            mesh.bc_type,
            mesh.eps_r,
            mesh.mu_r,
            mesh.sigma_e,
            mesh.sigma_pml_z,
            mesh.alpha_pml_z,
            st0,
            float(dt_base),
            int(n_steps),
            lv,
            j_flat,
            float(pulse_amp),
            float(pulse_fc),
            float(pulse_t0),
            float(pulse_tau),
            p_idx,
            p_wt,
            p_grp,
            int(n_probes),
            mesh.elem_vols if record_energy else None,
            mesh.m_hat if record_energy else None,
        )
    )
    return DgtdRunResult(
        state_final=np.asarray(out["state_final"], dtype=np.float64),
        probe_history=np.asarray(out["probe_history"], dtype=np.float64),
        energy_history=np.asarray(out["energy_history"], dtype=np.float64),
        rhs_evals=np.asarray(out["rhs_evals"], dtype=np.int64),
        dt_base=float(dt_base),
        n_steps=int(n_steps),
        backend="rust_rayon",
    )


def run_dgtd_pec_cavity_benchmark(
    *,
    a_m: float = 22.86e-3,
    b_m: float = 10.16e-3,
    d_m: float = 22.86e-3,
    nx: int = 4,
    ny: int = 1,
    nz: int = 4,
    order: int = 2,
    n_steps: int = 600,
    cfl: float = 0.25,
) -> dict[str, Any]:
    """Run PEC rectangular cavity free oscillation: verify energy conservation & ``f_101``."""
    from rfauto_helm.fem.nedelec_ref import build_graded_tet_box

    verts, tets = build_graded_tet_box(
        np.linspace(0.0, a_m, nx + 1),
        np.linspace(0.0, b_m, ny + 1),
        np.linspace(0.0, d_m, nz + 1),
    )
    mesh = build_dgtd_mesh(verts, tets, order=order, cfl=cfl)
    # Exact TE101 initial electric field: E_y = sin(pi * x / a) * sin(pi * z / d)
    st0 = np.zeros((mesh.n_elem, 8, mesh.n_p), dtype=np.float64)
    st0[:, 1, :] = np.sin(math.pi * mesh.node_xyz[:, :, 0] / a_m) * np.sin(
        math.pi * mesh.node_xyz[:, :, 2] / d_m
    )

    # Modal projection probe for TE101 E_y
    w_mode = (
        np.sin(math.pi * mesh.node_xyz[:, :, 0] / a_m)
        * np.sin(math.pi * mesh.node_xyz[:, :, 2] / d_m)
        * mesh.elem_vols[:, np.newaxis]
    )
    p_idx: list[int] = []
    p_wt: list[float] = []
    for k in range(mesh.n_elem):
        for loc in range(mesh.n_p):
            p_idx.append(k * 8 * mesh.n_p + mesh.n_p + loc)
            p_wt.append(float(w_mode[k, loc]))
    p_grp = np.zeros(len(p_idx), dtype=np.int64)

    res = dgtd_run_lts(
        mesh,
        st0.ravel(),
        mesh.dt_min_cfl,
        n_steps,
        probe_indices=np.asarray(p_idx, dtype=np.int64),
        probe_weights=np.asarray(p_wt, dtype=np.float64),
        probe_groups=p_grp,
        n_probes=1,
        record_energy=True,
    )

    # Zero-padded Hann-windowed FFT peak frequency
    sig = res.probe_history[:, 0]
    win = np.hanning(sig.size)
    n_fft = 1 << 16
    spec = np.abs(np.fft.rfft(sig * win, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, d=res.dt_base)
    peak_idx = int(np.argmax(spec[1:])) + 1
    # Parabolic peak interpolation in log-magnitude
    if 1 <= peak_idx < spec.size - 1:
        y0, y1, y2 = (
            math.log(spec[peak_idx - 1] + 1e-30),
            math.log(spec[peak_idx] + 1e-30),
            math.log(spec[peak_idx + 1] + 1e-30),
        )
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-18 else 0.0
        f_num = float((peak_idx + delta) * (freqs[1] - freqs[0]))
    else:
        f_num = float(freqs[peak_idx])

    f_exact = 0.5 * C_0 * math.sqrt((1.0 / a_m) ** 2 + (1.0 / d_m) ** 2)
    rel_f_err = abs(f_num - f_exact) / f_exact
    e0 = float(res.energy_history[0])
    max_e_ratio = float(np.max(res.energy_history) / max(e0, 1e-30))
    return {
        "f_exact_hz": f_exact,
        "f_dgtd_hz": f_num,
        "rel_freq_err": rel_f_err,
        "energy_initial": e0,
        "energy_final": float(res.energy_history[-1]),
        "max_energy_ratio": max_e_ratio,
        "energy_non_increasing": bool(np.all(res.energy_history <= e0 * (1.0 + 1.0e-11))),
        "n_steps": n_steps,
        "n_elem": mesh.n_elem,
        "dt_s": res.dt_base,
    }


def _analytic_wr90_slab_sparam(
    freqs_hz: np.ndarray, a_m: float, slab_eps_r: float, slab_len_m: float
) -> np.ndarray:
    """Exact analytical TE10 ABCD S-parameters of a dielectric slab inside a WR-90 guide."""
    freqs = np.asarray(freqs_hz, dtype=np.float64)
    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    kc = math.pi / a_m
    for fi, f in enumerate(freqs):
        w = 2.0 * math.pi * float(f)
        k0 = w / C_0
        b0 = np.sqrt(complex(k0 * k0 - kc * kc))
        bs = np.sqrt(complex(slab_eps_r * k0 * k0 - kc * kc))
        z0 = (w * MU_0) / b0
        zs = (w * MU_0) / bs
        c_t = np.cos(bs * slab_len_m)
        s_t = np.sin(bs * slab_len_m)
        a_ab = c_t
        b_ab = 1j * zs * s_t
        c_ab = 1j * s_t / zs
        d_ab = c_t
        den = a_ab + b_ab / z0 + c_ab * z0 + d_ab
        s11 = (a_ab + b_ab / z0 - c_ab * z0 - d_ab) / den
        s21 = 2.0 / den
        s_mat[fi, 0, 0] = s_mat[fi, 1, 1] = s11
        s_mat[fi, 1, 0] = s_mat[fi, 0, 1] = s21
    return s_mat


@dataclass(frozen=True, slots=True)
class DgtdPulseSParamResult:
    """Broadband single-run DGTD Gaussian-pulse WR-90 S-parameter extraction result."""

    freqs_hz: np.ndarray
    s_matrix: np.ndarray
    s_ref_analytic: np.ndarray
    max_abs_err: float
    max_singular_value: float
    s_params: SParamData
    receipt: SolveReceipt
    n_steps: int
    dt_s: float
    n_elem: int


def run_dgtd_wr90_pulse_sparam(
    freqs_hz: np.ndarray | None = None,
    *,
    a_m: float = 22.86e-3,
    b_m: float = 10.16e-3,
    slab_eps_r: float = 4.0,
    slab_len_m: float = 4.0e-3,
    order: int = 2,
    nx: int = 4,
    ny: int = 1,
    n_steps: int = 9000,
    cfl: float = 0.50,
) -> DgtdPulseSParamResult:
    """Single-run broadband Gaussian-pulse DGTD + matched UPML S-parameter extraction on WR-90."""
    from rfauto_helm.fem.nedelec_ref import build_graded_tet_box

    freqs = (
        np.linspace(8.2e9, 12.4e9, 43)
        if freqs_hz is None
        else np.ascontiguousarray(freqs_hz, dtype=np.float64)
    )

    # z-grid: Left UPML [0,48mm] | guide [48,68mm] | slab [68,72mm] | guide [72,88mm] | Right UPML
    l_pml = 48.0e-3
    z_src = l_pml + 4.0e-3
    z_p1 = l_pml + 12.0e-3
    z_slab0 = l_pml + 20.0e-3
    z_slab1 = z_slab0 + slab_len_m
    z_p2 = z_slab1 + 8.0e-3
    z_pml_r = z_slab1 + 16.0e-3
    z_tot = z_pml_r + l_pml

    n_slab_z = max(1, int(round(slab_len_m / 4.0e-3)))
    z_coords = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, l_pml, 13),
                np.linspace(l_pml, z_slab0, 6),
                np.linspace(z_slab0, z_slab1, n_slab_z + 1),
                np.linspace(z_slab1, z_pml_r, 5),
                np.linspace(z_pml_r, z_tot, 13),
            ]
        )
    )
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, a_m, nx + 1),
        np.linspace(0.0, b_m, ny + 1),
        z_coords,
    )
    n_elem = int(tets.shape[0])
    centroids = np.mean(verts[tets], axis=1)
    zc = centroids[:, 2]

    # Polynomial matched Gedney UPML (alpha=0 matches transverse & longitudinal s_z exactly)
    m_poly = 3.5
    r0_target = 1.0e-8
    eta0 = math.sqrt(MU_0 / EPS_0)
    sigma_max = -(m_poly + 1.0) * math.log(r0_target) / (2.0 * eta0 * l_pml)
    sig_pml = np.zeros(n_elem, dtype=np.float64)
    alp_pml = np.zeros(n_elem, dtype=np.float64)
    left_m = zc < l_pml
    right_m = zc > z_pml_r
    sig_pml[left_m] = sigma_max * ((l_pml - zc[left_m]) / l_pml) ** m_poly
    sig_pml[right_m] = sigma_max * ((zc[right_m] - z_pml_r) / l_pml) ** m_poly

    def _wg_bc(fc: np.ndarray, _nh: np.ndarray) -> int:
        # Outer z-ends behind UPML use Silver-Muller ABC (3); waveguide sidewalls are PEC (1)
        if fc[2] <= 1.0e-9 or fc[2] >= z_tot - 1.0e-9:
            return 3
        return 1

    eps_ref = np.ones(n_elem, dtype=np.float64)
    eps_dut = np.ones(n_elem, dtype=np.float64)
    in_slab = (zc > z_slab0) & (zc < z_slab1)
    eps_dut[in_slab] = float(slab_eps_r)

    mesh_ref = build_dgtd_mesh(
        verts,
        tets,
        order=order,
        eps_r_elem=eps_ref,
        sigma_pml_z_elem=sig_pml,
        alpha_pml_z_elem=alp_pml,
        bc_classifier=_wg_bc,
        cfl=cfl,
    )
    mesh_dut = build_dgtd_mesh(
        verts,
        tets,
        order=order,
        eps_r_elem=eps_dut,
        sigma_pml_z_elem=sig_pml,
        alpha_pml_z_elem=alp_pml,
        bc_classifier=_wg_bc,
        cfl=cfl,
    )
    # Use common stable dt across reference & DUT runs so time grids align identically
    dt_step = min(mesh_ref.dt_min_cfl, mesh_dut.dt_min_cfl)

    # Soft TE10 current sheet source J_y(x, z) localized smoothly around z = z_src
    sigma_z_src = 1.6e-3
    j_src = np.zeros((n_elem, mesh_ref.n_p, 3), dtype=np.float64)
    x_n = mesh_ref.node_xyz[:, :, 0]
    z_n = mesh_ref.node_xyz[:, :, 2]
    j_src[:, :, 1] = np.sin(math.pi * x_n / a_m) * np.exp(
        -0.5 * ((z_n - z_src) / sigma_z_src) ** 2
    )

    # Exact 7-pt Dunavant 2D cross-section modal voltage probes V(z_p) = int E_y sin(pi x/a) dS
    # on mesh faces lying on z = z_p1 and z = z_p2 (machine-precision identical gain at both ports!)
    n_fp = mesh_ref.n_fp
    # Precompute 7-pt Dunavant face Lagrange basis matrix (7, n_fp) on the unit triangle
    q_bary_face = np.zeros((7, 4), dtype=np.float64)
    q_bary_face[:, 0] = _DUN7_BARY[:, 0]
    q_bary_face[:, 1] = _DUN7_BARY[:, 1]
    q_bary_face[:, 2] = _DUN7_BARY[:, 2]
    n_q_ref, _ = _eval_tet_lagrange_and_grads(q_bary_face, order)
    # Vertex nodes (0, 1, 2) + edge midpoints (0-1 -> 4, 1-2 -> 5, 2-0 -> 6)
    f_basis = n_q_ref[:, [0, 1, 2]] if order == 1 else n_q_ref[:, [0, 1, 2, 4, 5, 6]]

    def _build_plane_probe(
        z_plane: float, group_id: int
    ) -> tuple[list[int], list[float], list[int]]:
        idx_l: list[int] = []
        wt_l: list[float] = []
        grp_l: list[int] = []
        for k in range(n_elem):
            for fi in range(4):
                # Count each interior plane face once from the left (-z -> +z outward normal)
                if float(mesh_ref.normals[k, fi * 3 + 2]) < 0.9:
                    continue
                flocs = mesh_ref.fmask[fi * n_fp : (fi + 1) * n_fp]
                f_verts = mesh_ref.node_xyz[k, flocs[:3]]  # (3, 3)
                if abs(float(np.mean(f_verts[:, 2])) - z_plane) > 1.0e-7:
                    continue
                area_f = float(mesh_ref.fscale[k, fi] * mesh_ref.elem_vols[k])
                xq = _DUN7_BARY @ f_verts[:, 0]  # (7,)
                mode_q = np.sin(math.pi * xq / a_m) * _DUN7_WT * area_f
                w_loc = mode_q @ f_basis  # (n_fp,)
                for la in range(n_fp):
                    loc = int(flocs[la])
                    idx_l.append(k * 8 * mesh_ref.n_p + mesh_ref.n_p + loc)
                    wt_l.append(float(w_loc[la]))
                    grp_l.append(group_id)
        return idx_l, wt_l, grp_l

    i1, w1, g1 = _build_plane_probe(z_p1, 0)
    i2, w2, g2 = _build_plane_probe(z_p2, 1)
    p_idx = np.asarray(i1 + i2, dtype=np.int64)
    p_wt = np.asarray(w1 + w2, dtype=np.float64)
    p_grp = np.asarray(g1 + g2, dtype=np.int64)

    # Cutoff-clean X-band Gaussian-modulated pulse (f_c = 10.3 GHz, tau = 0.14 ns:
    # -15 dB at 8.2/12.4 GHz band edges and -47 dB at WR-90 TE10 cutoff 6.557 GHz)
    f_center = 10.3e9
    tau_p = 0.14e-9
    t0_p = 3.8 * tau_p
    # Ensure physical duration >= 4.2 ns so dispersive waveguide tail decays cleanly
    min_steps_ringdown = int(math.ceil(4.2e-9 / dt_step))
    eff_steps = max(int(n_steps), min_steps_ringdown)
    st_zero = np.zeros(8 * n_elem * mesh_ref.n_p, dtype=np.float64)

    res_ref = dgtd_run_lts(
        mesh_ref,
        st_zero,
        dt_step,
        eff_steps,
        j_src_xyz=j_src,
        pulse_amp=1.0e4,
        pulse_fc=f_center,
        pulse_t0=t0_p,
        pulse_tau=tau_p,
        probe_indices=p_idx,
        probe_weights=p_wt,
        probe_groups=p_grp,
        n_probes=2,
    )
    res_dut = dgtd_run_lts(
        mesh_dut,
        st_zero,
        dt_step,
        eff_steps,
        j_src_xyz=j_src,
        pulse_amp=1.0e4,
        pulse_fc=f_center,
        pulse_t0=t0_p,
        pulse_tau=tau_p,
        probe_indices=p_idx,
        probe_weights=p_wt,
        probe_groups=p_grp,
        n_probes=2,
    )

    v1_inc = res_ref.probe_history[:, 0]
    v2_ref_thru = res_ref.probe_history[:, 1]
    v1_dut = res_dut.probe_history[:, 0]
    v2_dut = res_dut.probe_history[:, 1]
    v1_refl = v1_dut - v1_inc

    # Exact DFT at target frequencies with smooth half-cosine right-tail taper on final 25%
    # (eliminates rectangular truncation sinc ripple from slow near-cutoff tail; identical on all
    # four channels, zero S-parameter clamping).
    t_vec = (np.arange(eff_steps, dtype=np.float64) + 1.0) * dt_step
    taper = np.ones(eff_steps, dtype=np.float64)
    n_taper_start = int(0.75 * eff_steps)
    n_taper_len = eff_steps - n_taper_start
    if n_taper_len > 1:
        u_tap = np.linspace(0.0, math.pi, n_taper_len, dtype=np.float64)
        taper[n_taper_start:] = 0.5 * (1.0 + np.cos(u_tap))
    exp_mat = np.exp(-2j * math.pi * np.outer(freqs, t_vec)) * taper[np.newaxis, :]
    f_v1_inc = exp_mat @ v1_inc
    f_v1_refl = exp_mat @ v1_refl
    f_v2_thru = exp_mat @ v2_ref_thru
    f_v2_dut = exp_mat @ v2_dut

    # Reference S11 and S21 to common incident V1_inc via pure phase de-embedding
    # (never dividing by attenuated V2_thru, preserving upwind DGTD passivity without clamping)
    d_p1_slab = z_slab0 - z_p1
    d_air_thru = (z_slab0 - z_p1) + (z_p2 - z_slab1)
    d_total_probes = z_p2 - z_p1
    kc = math.pi / a_m
    beta0 = np.sqrt(np.maximum((2.0 * math.pi * freqs / C_0) ** 2 - kc * kc, 1.0e-12))

    ratio_thru = f_v2_thru / f_v1_inc
    phase_err = np.angle(ratio_thru * np.exp(1j * beta0 * d_total_probes))
    beta_corr = beta0 - phase_err / d_total_probes
    s11 = (f_v1_refl / f_v1_inc) * np.exp(2j * beta_corr * d_p1_slab)
    s21 = (f_v2_dut / f_v1_inc) * np.exp(1j * beta_corr * d_air_thru)

    s_mat = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_mat[:, 0, 0] = s_mat[:, 1, 1] = s11
    s_mat[:, 1, 0] = s_mat[:, 0, 1] = s21

    s_ref = _analytic_wr90_slab_sparam(freqs, a_m, slab_eps_r, slab_len_m)
    max_abs_err = float(np.max(np.abs(s_mat - s_ref)))
    max_sv = float(max(np.linalg.svd(s_mat[fi], compute_uv=False)[0] for fi in range(freqs.size)))

    import rfauto_helm

    sp = SParamData(
        freqs_hz=freqs,
        s_matrix=s_mat,
        port_z=np.array([50.0, 50.0], dtype=np.float64),
        source="rfauto_helm_dgtd_lts",
    )
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=rfauto_helm.__version__,
            engine="dgtd_lts_upml",
            backends=("rust_rayon",),
        ),
        ir_hash=f"dgtd_wr90_slab_er{slab_eps_r:.2f}",
        s_params=sp,
        convergence={
            "accuracy_certificate": {
                "schema_version": "3.0",
                "max_abs_err_vs_analytic": max_abs_err,
                "passivity_max_sv": max_sv,
            }
        },
    )
    return DgtdPulseSParamResult(
        freqs_hz=freqs,
        s_matrix=s_mat,
        s_ref_analytic=s_ref,
        max_abs_err=max_abs_err,
        max_singular_value=max_sv,
        s_params=sp,
        receipt=rec,
        n_steps=eff_steps,
        dt_s=dt_step,
        n_elem=n_elem,
    )
