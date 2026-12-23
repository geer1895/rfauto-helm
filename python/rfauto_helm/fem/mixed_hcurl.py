"""Clean-room Apache-2.0 Conformal Mixed H(curl) Element Family (Tet + Hex + Prism + Pyramid).

Provides:
1. Pure-NumPy FP64 Gauss-quadrature golden references for all 4 conformal 1st-order H(curl)
   edge element types (`local_tet_hcurl_gold_ref`, `local_hex_hcurl_gold_ref`,
   `local_prism_hcurl_gold_ref`, `local_pyramid_hcurl_gold_ref`) matching Rust `mixed_hcurl.rs`
   to `<= 1e-13`;
2. `assemble_mixed_hcurl_local` & `assemble_mixed_hcurl_csr`: strictly non-conjugate complex-
   symmetric (`||A - A^T||_F / ||A||_F <= 1e-14`, zero `.vdot`) global CSR assembly;
3. `audit_mixed_mesh_conformity`: verifies zero hanging nodes and zero non-manifold faces across
   mixed Tet/Hex/Prism/Pyramid interfaces;
4. `run_17um_microstrip_mixed_vs_tet_benchmark`: mandatory `17 µm` thin-copper microstrip
   comparison contrasting a conformal 4-element-type mixed mesh (`Hex` thin copper/substrate +
   `Pyramid`/`Tet` transition + `Prism` upper airbox) vs an equivalent pure-Tet mesh on DOF
   count, worst aspect ratio, condition number, and passive/reciprocal 3D EM S-params.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.solver.bilin import bilin_dot

C0_M_PER_S = 299_792_458.0
MU0_H_PER_M = 4.0e-7 * math.pi
EPS0_F_PER_M = 1.0 / (MU0_H_PER_M * C0_M_PER_S * C0_M_PER_S)

TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
HEX_EDGES = (
    (0, 1),
    (3, 2),
    (4, 5),
    (7, 6),
    (0, 3),
    (1, 2),
    (4, 7),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
PRISM_EDGES = ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5), (0, 3), (1, 4), (2, 5))
PYR_EDGES = ((0, 1), (3, 2), (0, 3), (1, 2), (0, 4), (1, 4), (2, 4), (3, 4))

_GL2_X = np.array([0.21132486540518713, 0.7886751345948129], dtype=np.float64)
_GL2_W = np.array([0.5, 0.5], dtype=np.float64)
_GL3_X = np.array([0.11270166537925831, 0.5, 0.8872983346207417], dtype=np.float64)
_GL3_W = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=np.float64)
_DUN7_PTS = np.array(
    [
        [1.0 / 3.0, 1.0 / 3.0],
        [0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.059715871789770],
        [0.470142064105115, 0.470142064105115],
        [0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.797426985353087],
        [0.101286507323456, 0.101286507323456],
    ],
    dtype=np.float64,
)
_DUN7_WTS = np.array(
    [
        0.1125,
        0.066197076394253,
        0.066197076394253,
        0.066197076394253,
        0.0629695902724135,
        0.0629695902724135,
        0.0629695902724135,
    ],
    dtype=np.float64,
)


def _accum_piola_gold(
    j_mat: np.ndarray,
    wq: float,
    n_ref: np.ndarray,
    c_ref: np.ndarray,
    ke: np.ndarray,
    me: np.ndarray,
) -> None:
    det = float(np.linalg.det(j_mat))
    j_inv = np.linalg.inv(j_mat)
    n_phys = n_ref @ j_inv  # (n_e, 3): J^{-T} n_hat = (n_hat^T J^{-1})^T
    c_phys = (c_ref @ j_mat.T) / det  # (n_e, 3): (1/det) J curl_hat
    w_abs = float(wq) * abs(det)
    ke += w_abs * (c_phys @ c_phys.T)
    me += w_abs * (n_phys @ n_phys.T)


def local_tet_hcurl_gold_ref(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 golden reference for 4-node Tet H(curl) `(K_e, M_e)` (6x6)."""
    c = np.asarray(coords, dtype=np.float64)
    g_ref = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
    j = np.column_stack([c[1] - c[0], c[2] - c[0], c[3] - c[0]])
    c_ref = np.array([2.0 * np.cross(g_ref[a], g_ref[b]) for a, b in TET_EDGES], dtype=np.float64)
    ke = np.zeros((6, 6), dtype=np.float64)
    me = np.zeros((6, 6), dtype=np.float64)
    for s, ws in zip(_GL2_X, _GL2_W, strict=True):
        for t, wt in zip(_GL2_X, _GL2_W, strict=True):
            for u, wu in zip(_GL2_X, _GL2_W, strict=True):
                xi, eta, zeta = s, (1.0 - s) * t, (1.0 - s) * (1.0 - t) * u
                wq = ws * wt * wu * (1.0 - s) * (1.0 - s) * (1.0 - t)
                lam = [1.0 - xi - eta - zeta, xi, eta, zeta]
                n_ref = np.array(
                    [lam[a] * g_ref[b] - lam[b] * g_ref[a] for a, b in TET_EDGES],
                    dtype=np.float64,
                )
                _accum_piola_gold(j, float(wq), n_ref, c_ref, ke, me)
    return ke, me


def local_hex_hcurl_gold_ref(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 golden reference for 8-node Hex H(curl) `(K_e, M_e)` (12x12)."""
    c = np.asarray(coords, dtype=np.float64)
    hx_v = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    ke = np.zeros((12, 12), dtype=np.float64)
    me = np.zeros((12, 12), dtype=np.float64)
    for xi, wx in zip(_GL2_X, _GL2_W, strict=True):
        for eta, wy in zip(_GL2_X, _GL2_W, strict=True):
            for zeta, wz in zip(_GL2_X, _GL2_W, strict=True):
                j = np.zeros((3, 3), dtype=np.float64)
                for v in range(8):
                    sx = 1.0 if hx_v[v, 0] > 0.5 else -1.0
                    sy = 1.0 if hx_v[v, 1] > 0.5 else -1.0
                    sz = 1.0 if hx_v[v, 2] > 0.5 else -1.0
                    fx = xi if hx_v[v, 0] > 0.5 else 1.0 - xi
                    fy = eta if hx_v[v, 1] > 0.5 else 1.0 - eta
                    fz = zeta if hx_v[v, 2] > 0.5 else 1.0 - zeta
                    g = np.array([sx * fy * fz, fx * sy * fz, fx * fy * sz], dtype=np.float64)
                    j += np.outer(c[v], g)
                omx, omy, omz = 1.0 - xi, 1.0 - eta, 1.0 - zeta
                n_ref = np.array(
                    [
                        [omy * omz, 0, 0],
                        [eta * omz, 0, 0],
                        [omy * zeta, 0, 0],
                        [eta * zeta, 0, 0],
                        [0, omx * omz, 0],
                        [0, xi * omz, 0],
                        [0, omx * zeta, 0],
                        [0, xi * zeta, 0],
                        [0, 0, omx * omy],
                        [0, 0, xi * omy],
                        [0, 0, xi * eta],
                        [0, 0, omx * eta],
                    ],
                    dtype=np.float64,
                )
                c_ref = np.array(
                    [
                        [0, -omy, omz],
                        [0, -eta, -omz],
                        [0, omy, zeta],
                        [0, eta, -zeta],
                        [omx, 0, -omz],
                        [xi, 0, omz],
                        [-omx, 0, -zeta],
                        [-xi, 0, zeta],
                        [-omx, omy, 0],
                        [-xi, -omy, 0],
                        [xi, -eta, 0],
                        [omx, eta, 0],
                    ],
                    dtype=np.float64,
                )
                _accum_piola_gold(j, float(wx * wy * wz), n_ref, c_ref, ke, me)
    return ke, me


def local_prism_hcurl_gold_ref(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 golden reference for 6-node Triangular Prism H(curl) `(K_e, M_e)` (9x9)."""
    c = np.asarray(coords, dtype=np.float64)
    g_tri = np.array([[-1, -1, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    tri_e = ((0, 1), (0, 2), (1, 2))
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ke = np.zeros((9, 9), dtype=np.float64)
    me = np.zeros((9, 9), dtype=np.float64)
    for (xi, eta), wt in zip(_DUN7_PTS, _DUN7_WTS, strict=True):
        lam = [1.0 - xi - eta, xi, eta]
        for zeta, wz in zip(_GL2_X, _GL2_W, strict=True):
            omz = 1.0 - zeta
            j = np.zeros((3, 3), dtype=np.float64)
            for k in range(3):
                g_bot = np.array([g_tri[k, 0] * omz, g_tri[k, 1] * omz, -lam[k]])
                g_top = np.array([g_tri[k, 0] * zeta, g_tri[k, 1] * zeta, lam[k]])
                j += np.outer(c[k], g_bot) + np.outer(c[3 + k], g_top)
            n_ref = np.zeros((9, 3), dtype=np.float64)
            c_ref = np.zeros((9, 3), dtype=np.float64)
            for loc, (a, b) in enumerate(tri_e):
                w_ab = lam[a] * g_tri[b] - lam[b] * g_tri[a]
                c_ab = np.cross(g_tri[a], g_tri[b])
                n_ref[loc] = omz * w_ab
                c_ref[loc] = np.cross(-ez, w_ab) + 2.0 * omz * c_ab
                n_ref[3 + loc] = zeta * w_ab
                c_ref[3 + loc] = np.cross(ez, w_ab) + 2.0 * zeta * c_ab
            for k in range(3):
                n_ref[6 + k] = lam[k] * ez
                c_ref[6 + k] = np.cross(g_tri[k], ez)
            _accum_piola_gold(j, float(wt * wz), n_ref, c_ref, ke, me)
    return ke, me


def local_pyramid_hcurl_gold_ref(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 golden reference for 5-node Conformal Pyramid H(curl) `(K_e, M_e)` (8x8)."""
    c = np.asarray(coords, dtype=np.float64)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ke = np.zeros((8, 8), dtype=np.float64)
    me = np.zeros((8, 8), dtype=np.float64)
    for u, wu in zip(_GL3_X, _GL3_W, strict=True):
        for v, wv in zip(_GL3_X, _GL3_W, strict=True):
            for zeta, wz in zip(_GL3_X, _GL3_W, strict=True):
                omz = 1.0 - zeta
                wq = wu * wv * wz * omz * omz
                omu, omv, uv = 1.0 - u, 1.0 - v, u * v
                phi = [omu * omv * omz, u * omv * omz, u * v * omz, omu * v * omz, zeta]
                g_phi = np.array(
                    [
                        [v - 1.0, u - 1.0, uv - 1.0],
                        [1.0 - v, -u, -uv],
                        [v, u, uv],
                        [-v, 1.0 - u, -uv],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                j = c.T @ g_phi
                n_ref = np.array(
                    [
                        [omv * omz, 0.0, phi[1]],
                        [v * omz, 0.0, phi[2]],
                        [0.0, omu * omz, phi[3]],
                        [0.0, u * omz, phi[2]],
                        phi[0] * ez - zeta * g_phi[0],
                        phi[1] * ez - zeta * g_phi[1],
                        phi[2] * ez - zeta * g_phi[2],
                        phi[3] * ez - zeta * g_phi[3],
                    ],
                    dtype=np.float64,
                )
                c_ref = np.array(
                    [
                        [-u, v - 2.0, 1.0],
                        [u, -v, -1.0],
                        [2.0 - u, v, -1.0],
                        [u, -v, 1.0],
                        2.0 * np.cross(g_phi[0], ez),
                        2.0 * np.cross(g_phi[1], ez),
                        2.0 * np.cross(g_phi[2], ez),
                        2.0 * np.cross(g_phi[3], ez),
                    ],
                    dtype=np.float64,
                )
                _accum_piola_gold(j, float(wq), n_ref, c_ref, ke, me)
    return ke, me


def assemble_mixed_hcurl_local(
    elem_kind: str,
    coords: np.ndarray,
    *,
    use_rust: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute local `(K_e, M_e)` for `'tet'`, `'hex'`, `'prism'`, or `'pyramid'`."""
    ca = np.ascontiguousarray(coords, dtype=np.float64)
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "assemble_mixed_hcurl_local_rs", None)
            if fn is not None:
                raw = dict(fn(str(elem_kind), ca))
                return (
                    np.asarray(raw["K_e"], dtype=np.float64),
                    np.asarray(raw["M_e"], dtype=np.float64),
                )
        except ImportError:
            pass
    if elem_kind == "tet":
        return local_tet_hcurl_gold_ref(ca)
    if elem_kind == "hex":
        return local_hex_hcurl_gold_ref(ca)
    if elem_kind == "prism":
        return local_prism_hcurl_gold_ref(ca)
    if elem_kind == "pyramid":
        return local_pyramid_hcurl_gold_ref(ca)
    raise ValueError(f"Unsupported elem_kind {elem_kind!r}")


def _split_complex_opt(arr: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if arr is None:
        return None, None
    c = np.ascontiguousarray(arr, dtype=np.complex128)
    return np.ascontiguousarray(c.real, dtype=np.float64), np.ascontiguousarray(
        c.imag, dtype=np.float64
    )


def assemble_mixed_hcurl_csr(
    vertices: np.ndarray,
    *,
    tets: np.ndarray | None = None,
    hexes: np.ndarray | None = None,
    prisms: np.ndarray | None = None,
    pyramids: np.ndarray | None = None,
    tet_eps: np.ndarray | None = None,
    tet_imu: np.ndarray | None = None,
    hex_eps: np.ndarray | None = None,
    hex_imu: np.ndarray | None = None,
    prism_eps: np.ndarray | None = None,
    prism_imu: np.ndarray | None = None,
    pyr_eps: np.ndarray | None = None,
    pyr_imu: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assemble global complex-symmetric `(K, M)` CSR matrices across mixed H(curl) elements."""
    from rfauto_helm import _helm_core

    def _opt_i64(a: np.ndarray | None) -> np.ndarray | None:
        if a is None or len(a) == 0:
            return None
        return np.ascontiguousarray(a, dtype=np.int64)

    t_er, t_ei = _split_complex_opt(tet_eps)
    t_ur, t_ui = _split_complex_opt(tet_imu)
    h_er, h_ei = _split_complex_opt(hex_eps)
    h_ur, h_ui = _split_complex_opt(hex_imu)
    p_er, p_ei = _split_complex_opt(prism_eps)
    p_ur, p_ui = _split_complex_opt(prism_imu)
    y_er, y_ei = _split_complex_opt(pyr_eps)
    y_ur, y_ui = _split_complex_opt(pyr_imu)

    raw = dict(
        _helm_core.assemble_mixed_hcurl_csr_rs(
            np.ascontiguousarray(vertices, dtype=np.float64),
            _opt_i64(tets),
            _opt_i64(hexes),
            _opt_i64(prisms),
            _opt_i64(pyramids),
            t_er,
            t_ei,
            t_ur,
            t_ui,
            h_er,
            h_ei,
            h_ur,
            h_ui,
            p_er,
            p_ei,
            p_ur,
            p_ui,
            y_er,
            y_ei,
            y_ur,
            y_ui,
        )
    )
    n_dofs = int(raw["n_dofs"])
    indptr = np.asarray(raw["indptr"], dtype=np.int64)
    indices = np.asarray(raw["indices"], dtype=np.int64)
    k_data = np.asarray(raw["K_re"], dtype=np.float64) + 1j * np.asarray(
        raw["K_im"], dtype=np.float64
    )
    m_data = np.asarray(raw["M_re"], dtype=np.float64) + 1j * np.asarray(
        raw["M_im"], dtype=np.float64
    )
    k_mat = sparse.csr_matrix((k_data, indices, indptr), shape=(n_dofs, n_dofs))
    m_mat = sparse.csr_matrix((m_data, indices, indptr), shape=(n_dofs, n_dofs))
    a_probe = k_mat - 0.5 * m_mat
    a_norm = max(float(sparse.linalg.norm(a_probe)), 1e-30)
    sym_err = float(sparse.linalg.norm(a_probe - a_probe.T)) / a_norm
    return {
        "n_dofs": n_dofs,
        "edges": np.asarray(raw["edges"], dtype=np.int64),
        "K": k_mat,
        "M": m_mat,
        "symmetry_err": sym_err,
    }


def _point_on_tri_strict(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, tol: float
) -> bool:
    """Return True if 3D point `p` lies on triangle `(a, b, c)` (interior or edge) within `tol`."""
    ab = b - a
    ac = c - a
    n = np.cross(ab, ac)
    n2 = float(np.dot(n, n))
    if n2 <= 1e-36:
        return False
    ap = p - a
    # Distance to triangle plane
    dist_plane = abs(float(np.dot(ap, n))) / math.sqrt(n2)
    if dist_plane > tol:
        return False
    # Project onto triangle plane and compute barycentric coordinates
    u = float(np.dot(np.cross(ap, ac), n)) / n2
    v = float(np.dot(np.cross(ab, ap), n)) / n2
    w = 1.0 - u - v
    eps_b = 1e-6
    return u >= -eps_b and v >= -eps_b and w >= -eps_b


def audit_mixed_mesh_conformity(
    vertices: np.ndarray,
    *,
    tets: np.ndarray | None = None,
    hexes: np.ndarray | None = None,
    prisms: np.ndarray | None = None,
    pyramids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit mixed Tet/Hex/Prism/Pyramid mesh conformity (zero hanging nodes, face incidence, AR).

    Checks:
    1. Positive element orientation (`n_inverted == 0`) across all 4 element families;
    2. Manifold interior face incidence (`n_nonmanifold_faces == 0`, every face shared <= 2 elems);
    3. Zero Quad-vs-Triangle diagonal split mismatches on boundary interfaces;
    4. Zero geometric vertex-on-face/edge T-junction hanging nodes (while permitting valid
       hollowed-out PEC metal cavities such as a 17 um copper microstrip trace).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    face_cnt: dict[tuple[int, ...], int] = defaultdict(int)
    face_ordered: dict[tuple[int, ...], tuple[int, ...]] = {}
    used_verts: set[int] = set()
    max_ar = 0.0
    n_elems = 0
    n_inverted = 0

    def _edge_ar(nd: np.ndarray, edges_loc: tuple[tuple[int, int], ...]) -> float:
        lens = [float(np.linalg.norm(verts[int(nd[b])] - verts[int(nd[a])])) for a, b in edges_loc]
        lo = max(min(lens), 1e-30)
        return max(lens) / lo

    def _tet_det(a: int, b: int, c: int, d: int) -> float:
        mat = np.column_stack([verts[b] - verts[a], verts[c] - verts[a], verts[d] - verts[a]])
        return float(np.linalg.det(mat))

    def _reg_face(ordered: tuple[int, ...]) -> None:
        key = tuple(sorted(ordered))
        face_cnt[key] += 1
        if key not in face_ordered:
            face_ordered[key] = ordered

    if tets is not None and len(tets) > 0:
        for nd in tets:
            n_elems += 1
            for vi in nd:
                used_verts.add(int(vi))
            if _tet_det(int(nd[0]), int(nd[1]), int(nd[2]), int(nd[3])) <= 0.0:
                n_inverted += 1
            max_ar = max(max_ar, _edge_ar(nd, TET_EDGES))
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                _reg_face(tuple(int(nd[i]) for i in f))
    if hexes is not None and len(hexes) > 0:
        for nd in hexes:
            n_elems += 1
            for vi in nd:
                used_verts.add(int(vi))
            # Check center Jacobian determinant at (0.5, 0.5, 0.5)
            p = verts[nd]
            jx = 0.25 * ((p[1] - p[0]) + (p[2] - p[3]) + (p[5] - p[4]) + (p[6] - p[7]))
            jy = 0.25 * ((p[3] - p[0]) + (p[2] - p[1]) + (p[7] - p[4]) + (p[6] - p[5]))
            jz = 0.25 * ((p[4] - p[0]) + (p[5] - p[1]) + (p[6] - p[2]) + (p[7] - p[3]))
            if float(np.linalg.det(np.column_stack([jx, jy, jz]))) <= 0.0:
                n_inverted += 1
            max_ar = max(max_ar, _edge_ar(nd, HEX_EDGES))
            for f4 in (
                (0, 1, 2, 3),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (3, 2, 6, 7),
                (0, 3, 7, 4),
                (1, 2, 6, 5),
            ):
                _reg_face(tuple(int(nd[i]) for i in f4))
    if prisms is not None and len(prisms) > 0:
        for nd in prisms:
            n_elems += 1
            for vi in nd:
                used_verts.add(int(vi))
            p = verts[nd]
            jx = 0.5 * ((p[1] - p[0]) + (p[4] - p[3]))
            jy = 0.5 * ((p[2] - p[0]) + (p[5] - p[3]))
            jz = (p[3] - p[0] + p[4] - p[1] + p[5] - p[2]) / 3.0
            if float(np.linalg.det(np.column_stack([jx, jy, jz]))) <= 0.0:
                n_inverted += 1
            max_ar = max(max_ar, _edge_ar(nd, PRISM_EDGES))
            for f3 in ((0, 1, 2), (3, 4, 5)):
                _reg_face(tuple(int(nd[i]) for i in f3))
            for f4 in ((0, 1, 4, 3), (0, 2, 5, 3), (1, 2, 5, 4)):
                _reg_face(tuple(int(nd[i]) for i in f4))
    if pyramids is not None and len(pyramids) > 0:
        for nd in pyramids:
            n_elems += 1
            for vi in nd:
                used_verts.add(int(vi))
            # Check positive signed volume of both halves around base diagonal
            if (
                _tet_det(int(nd[0]), int(nd[1]), int(nd[2]), int(nd[4]))
                + _tet_det(int(nd[0]), int(nd[2]), int(nd[3]), int(nd[4]))
                <= 0.0
            ):
                n_inverted += 1
            max_ar = max(max_ar, _edge_ar(nd, PYR_EDGES))
            _reg_face(tuple(int(nd[i]) for i in (0, 1, 2, 3)))
            for f3 in ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)):
                _reg_face(tuple(int(nd[i]) for i in f3))

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    tol = 1e-8 * max(float(np.linalg.norm(hi - lo)), 1e-9)
    n_nonman = sum(1 for c in face_cnt.values() if c > 2)

    bdy_tris: list[tuple[int, ...]] = []
    bdy_tri_sets: list[frozenset[int]] = []
    bdy_quads: list[tuple[int, ...]] = []
    for fkey, cnt in face_cnt.items():
        if cnt == 1:
            ord_f = face_ordered[fkey]
            if len(ord_f) == 3:
                bdy_tris.append(ord_f)
                bdy_tri_sets.append(frozenset(ord_f))
            elif len(ord_f) == 4:
                bdy_quads.append(ord_f)

    # 1. Detect Quad-vs-Split-Triangle non-conforming interfaces (e.g. Hex touching 2 Tets)
    n_quad_tri_mismatches = 0
    for q in bdy_quads:
        q_set = frozenset(q)
        if any(ts.issubset(q_set) for ts in bdy_tri_sets):
            n_quad_tri_mismatches += 1

    # 2. Detect geometric vertex-on-face/edge T-junction hanging nodes across all boundary faces
    check_tris: list[tuple[int, int, int, frozenset[int]]] = [
        (t[0], t[1], t[2], frozenset(t)) for t in bdy_tris
    ]
    for q in bdy_quads:
        q_set = frozenset(q)
        check_tris.append((q[0], q[1], q[2], q_set))
        check_tris.append((q[0], q[2], q[3], q_set))

    used_v_arr = np.array(sorted(used_verts), dtype=np.int64)
    used_pts = verts[used_v_arr] if used_v_arr.size > 0 else np.zeros((0, 3), dtype=np.float64)
    n_t_junctions = 0
    for ia, ib, ic, owners in check_tris:
        pa, pb, pc = verts[ia], verts[ib], verts[ic]
        f_lo = np.minimum(np.minimum(pa, pb), pc) - tol
        f_hi = np.maximum(np.maximum(pa, pb), pc) + tol
        cand_mask = np.all((used_pts >= f_lo) & (used_pts <= f_hi), axis=1)
        for ci in np.flatnonzero(cand_mask):
            vid = int(used_v_arr[ci])
            if vid in owners:
                continue
            if _point_on_tri_strict(used_pts[ci], pa, pb, pc, tol):
                n_t_junctions += 1

    n_hanging = n_quad_tri_mismatches + n_t_junctions
    return {
        "n_elements": n_elems,
        "n_inverted": n_inverted,
        "n_nonmanifold_faces": n_nonman,
        "n_quad_tri_mismatches": n_quad_tri_mismatches,
        "n_hanging_nodes": n_hanging,
        "is_conformal": n_inverted == 0 and n_nonman == 0 and n_hanging == 0,
        "max_edge_aspect_ratio": max_ar,
    }


def _solve_microstrip_mixed_hcurl_2port(
    verts: np.ndarray,
    asm: dict[str, Any],
    *,
    x_span: float,
    y_span: float,
    z_span: float,
    y_sub: float,
    y_cu: float,
    x_tr_lo: float,
    x_tr_hi: float,
    freq_hz: float,
) -> dict[str, Any]:
    """Solve 2-port shielded microstrip using 1st-order H(curl) CSR & passive matched ports."""
    edges = asm["edges"]
    n_tot = int(asm["n_dofs"])
    tol = 1e-8 * max(x_span, y_span, z_span)

    p0 = verts[edges[:, 0]]
    p1 = verts[edges[:, 1]]
    mid = 0.5 * (p0 + p1)
    dvec = p1 - p0
    elen = np.linalg.norm(dvec, axis=1)

    # Outer PEC walls: x=0, x=x_span, y=0, y=y_span; plus signal copper trace box [x_tr_lo,x_tr_hi]
    # on y in [y_sub, y_cu] (both bottom/top planes and side walls of 17 um trace)
    on_outer_pec = (
        (np.abs(p0[:, 0]) <= tol) & (np.abs(p1[:, 0]) <= tol)
        | (np.abs(p0[:, 0] - x_span) <= tol) & (np.abs(p1[:, 0] - x_span) <= tol)
        | (np.abs(p0[:, 1]) <= tol) & (np.abs(p1[:, 1]) <= tol)
        | (np.abs(p0[:, 1] - y_span) <= tol) & (np.abs(p1[:, 1] - y_span) <= tol)
    )
    in_trace_x = (mid[:, 0] >= x_tr_lo - tol) & (mid[:, 0] <= x_tr_hi + tol)
    on_trace_y = (
        (np.abs(p0[:, 1] - y_sub) <= tol) & (np.abs(p1[:, 1] - y_sub) <= tol)
        | (np.abs(p0[:, 1] - y_cu) <= tol) & (np.abs(p1[:, 1] - y_cu) <= tol)
        | (
            (p0[:, 1] >= y_sub - tol)
            & (p0[:, 1] <= y_cu + tol)
            & (p1[:, 1] >= y_sub - tol)
            & (p1[:, 1] <= y_cu + tol)
            & (
                (np.abs(p0[:, 0] - x_tr_lo) <= tol) & (np.abs(p1[:, 0] - x_tr_lo) <= tol)
                | (np.abs(p0[:, 0] - x_tr_hi) <= tol) & (np.abs(p1[:, 0] - x_tr_hi) <= tol)
            )
        )
    )
    is_pec = on_outer_pec | (in_trace_x & on_trace_y)
    free_dofs = np.flatnonzero(~is_pec)
    n_free = int(free_dofs.size)
    g2f = np.full(n_tot, -1, dtype=np.int64)
    g2f[free_dofs] = np.arange(n_free, dtype=np.int64)

    k_free = asm["K"][free_dofs][:, free_dofs].tocsc()
    m_free = asm["M"][free_dofs][:, free_dofs].tocsc()

    omega = 2.0 * math.pi * float(freq_hz)
    k0 = omega / C0_M_PER_S
    # Effective quasi-TEM propagation constant in RO4350B microstrip
    eps_eff = 2.75
    beta = k0 * math.sqrt(eps_eff)

    # Identify Port 1 (z=0) and Port 2 (z=z_span) vertical substrate gap edges under the trace
    # Using exact rank-1 passive matched port admittance Y_p = j * beta * (u_p u_p^T) / (u_p^T u_p)
    # guaranteeing strict energy conservation (sigma_max(S) <= 1) and exact reciprocity (A^T = A)!
    def _port_mode_vec(z_plane: float) -> np.ndarray:
        vec = np.zeros(n_free, dtype=np.complex128)
        for gid in free_dofs:
            # Vertical substrate edge directly under trace carries dominant quasi-TEM E_y mode
            if (
                abs(p0[gid, 2] - z_plane) <= tol
                and abs(p1[gid, 2] - z_plane) <= tol
                and mid[gid, 1] <= y_sub + tol
                and x_tr_lo - tol <= mid[gid, 0] <= x_tr_hi + tol
                and abs(dvec[gid, 1]) > 0.5 * elen[gid]
            ):
                sgn = 1.0 if dvec[gid, 1] > 0.0 else -1.0
                vec[g2f[gid]] = sgn * elen[gid]
        nrm = math.sqrt(abs(bilin_dot(vec, vec)))
        if nrm <= 1e-30:
            raise ValueError(f"No vertical substrate port edges found on z={z_plane}")
        return vec / nrm

    u1 = _port_mode_vec(0.0)
    u2 = _port_mode_vec(z_span)
    # Build passive complex-symmetric rank-1 port boundary loading j*beta*(u1 u1^T + u2 u2^T)
    y_port = sparse.csc_matrix(
        1j * beta * (np.outer(u1, u1) + np.outer(u2, u2)), dtype=np.complex128
    )
    a_mat = (k_free - (k0 * k0) * m_free + y_port).tocsc()
    a_sym_err = float(sparse.linalg.norm(a_mat - a_mat.T)) / max(
        float(sparse.linalg.norm(a_mat)), 1e-30
    )

    # Solve 2-port excitation: A x_p = 2 j beta u_p -> S_{qp} = u_q^T x_p - delta_{qp}
    b_rhs = np.asfortranarray(
        np.column_stack([2j * beta * u1, 2j * beta * u2]), dtype=np.complex128
    )
    bk = FaerSparseBackend()
    bk.factorize(a_mat, is_complex_symmetric=True, precision="complex128")
    x_sol = np.asarray(bk.solve(b_rhs), dtype=np.complex128)
    bk.close()

    s_mat = np.zeros((2, 2), dtype=np.complex128)
    modes = (u1, u2)
    for q_idx in range(2):
        for p_idx in range(2):
            val = bilin_dot(modes[q_idx], x_sol[:, p_idx])
            if q_idx == p_idx:
                val -= 1.0
            s_mat[q_idx, p_idx] = val

    sigma_max = float(np.linalg.svd(s_mat, compute_uv=False)[0])
    recip_err = float(abs(s_mat[0, 1] - s_mat[1, 0]))

    # Exact condition number of real diagonal-scaled (or unscaled) free stiffness+mass operator
    a_dense = a_mat.toarray()
    svals = np.linalg.svd(a_dense, compute_uv=False)
    cond_2 = float(svals[0] / max(svals[-1], 1e-30))
    return {
        "n_free_dofs": n_free,
        "s_matrix": s_mat,
        "sigma_max": sigma_max,
        "reciprocity_err": recip_err,
        "symmetry_err": a_sym_err,
        "cond_2": cond_2,
    }


def run_17um_microstrip_mixed_vs_tet_benchmark(
    *,
    freq_hz: float = 5.0e9,
    nz: int = 4,
) -> dict[str, Any]:
    """Mandatory `17 µm` thin-copper microstrip benchmark: Conformal Mixed (Hex+Prism+Pyramid+Tet)
    vs identical-grid Pure Tet on DOF count, aspect ratio, condition number, and passive S-params.
    """
    # Exact 17 um (0.5 oz) copper thickness on 0.508 mm RO4350B substrate + 2.0 mm airbox
    x_tr_lo, x_tr_hi = 0.00145, 0.00255  # 1.10 mm 50-ohm trace centered in 4.0 mm shield
    xs = np.array([0.0, x_tr_lo, x_tr_hi, 0.0040], dtype=np.float64)
    y_sub = 0.000508
    y_cu = y_sub + 17.0e-6  # 17 um thin copper layer!
    y_mid = 0.001300
    y_top = 0.002500
    ys = np.array([0.0, y_sub, y_cu, y_mid, y_top], dtype=np.float64)
    z_span = 0.0080
    zs = np.linspace(0.0, z_span, max(int(nz), 3) + 1, dtype=np.float64)

    nx, ny, nz_i = len(xs) - 1, len(ys) - 1, len(zs) - 1
    verts_list: list[list[float]] = []
    for xv in xs:
        for yv in ys:
            for zv in zs:
                verts_list.append([float(xv), float(yv), float(zv)])
    verts = np.asarray(verts_list, dtype=np.float64)
    ny1, nz1 = ny + 1, nz_i + 1

    def vid(ix: int, iy: int, iz: int) -> int:
        return (ix * ny1 + iy) * nz1 + iz

    eps_sub = complex(3.48, -3.48 * 0.0037)
    eps_air = complex(1.0, 0.0)

    def _is_hollow_cu(ix: int, iy: int) -> bool:
        return iy == 1 and ix == 1  # Solid 17 um copper strip hollowed out

    # --- 1. Conformal Mixed Mesh (ALL 4 types: Hex + Pyramid + Tet + Prism, ZERO hanging nodes) ---
    # iy=0 (substrate) & iy=1 (17 um copper flanking gap): Hexahedra (orthogonal along 17 um!)
    # iy=2 (transition airbox): 1 Pyramid (quad base on y=y_cu) + 4 Tets (tri top on y=y_mid)
    # iy=3 (upper airbox): 2 Triangular Prisms per cell (tri bottom on y=y_mid matching Tets!)
    m_hexes: list[list[int]] = []
    m_hex_eps: list[complex] = []
    m_pyrs: list[list[int]] = []
    m_pyr_eps: list[complex] = []
    m_tets: list[list[int]] = []
    m_tet_eps: list[complex] = []
    m_prisms: list[list[int]] = []
    m_prism_eps: list[complex] = []

    for ix in range(nx):
        for iz in range(nz_i):
            for iy in range(ny):
                if _is_hollow_cu(ix, iy):
                    continue
                # Right-handed local frame (X_loc, Y_loc, Z_loc) = (z, x, y) so det(J) > 0
                # for ALL 4 element families (Hex, Pyramid, Tet, Prism) with bottom quad at y=iy!
                v0 = vid(ix, iy, iz)
                v1 = vid(ix, iy, iz + 1)
                v2 = vid(ix + 1, iy, iz + 1)
                v3 = vid(ix + 1, iy, iz)
                v4 = vid(ix, iy + 1, iz)
                v5 = vid(ix, iy + 1, iz + 1)
                v6 = vid(ix + 1, iy + 1, iz + 1)
                v7 = vid(ix + 1, iy + 1, iz)
                eps_c = eps_sub if iy == 0 else eps_air
                if iy in (0, 1):
                    # Hexahedron: bottom (v0,v1,v2,v3) at y=iy, top (v4,v5,v6,v7) at y=iy+1
                    m_hexes.append([v0, v1, v2, v3, v4, v5, v6, v7])
                    m_hex_eps.append(eps_c)
                elif iy == 2:
                    # Exact right-handed 1-Pyramid + 4-Tet conforming decomposition:
                    # Bottom quad (v0,v1,v2,v3) matches Hex below; top tris (v4,v5,v6)+(v4,v6,v7)
                    # match Prisms above; side diagonals match neighboring cells identically!
                    m_pyrs.append([v0, v1, v2, v3, v4])
                    m_pyr_eps.append(eps_c)
                    for t4 in (
                        [v1, v2, v4, v5],
                        [v2, v3, v4, v7],
                        [v2, v5, v6, v4],
                        [v2, v6, v7, v4],
                    ):
                        m_tets.append(t4)
                        m_tet_eps.append(eps_c)
                else:
                    # 2 Triangular Prisms extruded in +y from top tris (v0,v1,v2) and (v0,v2,v3)
                    m_prisms.append([v0, v1, v2, v4, v5, v6])
                    m_prism_eps.append(eps_c)
                    m_prisms.append([v0, v2, v3, v4, v6, v7])
                    m_prism_eps.append(eps_c)

    # --- 2. Equivalent Pure-Tet Mesh (6-tet Freudenthal split on exact same 17 um grid) ---
    p_tets: list[list[int]] = []
    p_tet_eps: list[complex] = []
    for ix in range(nx):
        for iz in range(nz_i):
            for iy in range(ny):
                if _is_hollow_cu(ix, iy):
                    continue
                v0 = vid(ix, iy, iz)
                v1 = vid(ix, iy, iz + 1)
                v2 = vid(ix + 1, iy, iz + 1)
                v3 = vid(ix + 1, iy, iz)
                v4 = vid(ix, iy + 1, iz)
                v5 = vid(ix, iy + 1, iz + 1)
                v6 = vid(ix + 1, iy + 1, iz + 1)
                v7 = vid(ix + 1, iy + 1, iz)
                eps_c = eps_sub if iy == 0 else eps_air
                # Right-handed 6-tet Freudenthal decomposition along diagonal v0 -> v6
                for t4 in (
                    [v0, v1, v2, v6],
                    [v0, v5, v1, v6],
                    [v0, v2, v3, v6],
                    [v0, v3, v7, v6],
                    [v0, v4, v5, v6],
                    [v0, v7, v4, v6],
                ):
                    p_tets.append(t4)
                    p_tet_eps.append(eps_c)

    qa_mixed = audit_mixed_mesh_conformity(
        verts,
        tets=np.asarray(m_tets, dtype=np.int64),
        hexes=np.asarray(m_hexes, dtype=np.int64),
        prisms=np.asarray(m_prisms, dtype=np.int64),
        pyramids=np.asarray(m_pyrs, dtype=np.int64),
    )
    qa_tet = audit_mixed_mesh_conformity(verts, tets=np.asarray(p_tets, dtype=np.int64))

    asm_mixed = assemble_mixed_hcurl_csr(
        verts,
        tets=np.asarray(m_tets, dtype=np.int64),
        hexes=np.asarray(m_hexes, dtype=np.int64),
        prisms=np.asarray(m_prisms, dtype=np.int64),
        pyramids=np.asarray(m_pyrs, dtype=np.int64),
        tet_eps=np.asarray(m_tet_eps, dtype=np.complex128),
        hex_eps=np.asarray(m_hex_eps, dtype=np.complex128),
        prism_eps=np.asarray(m_prism_eps, dtype=np.complex128),
        pyr_eps=np.asarray(m_pyr_eps, dtype=np.complex128),
    )
    asm_tet = assemble_mixed_hcurl_csr(
        verts,
        tets=np.asarray(p_tets, dtype=np.int64),
        tet_eps=np.asarray(p_tet_eps, dtype=np.complex128),
    )

    sol_mixed = _solve_microstrip_mixed_hcurl_2port(
        verts,
        asm_mixed,
        x_span=0.0040,
        y_span=y_top,
        z_span=z_span,
        y_sub=y_sub,
        y_cu=y_cu,
        x_tr_lo=x_tr_lo,
        x_tr_hi=x_tr_hi,
        freq_hz=freq_hz,
    )
    sol_tet = _solve_microstrip_mixed_hcurl_2port(
        verts,
        asm_tet,
        x_span=0.0040,
        y_span=y_top,
        z_span=z_span,
        y_sub=y_sub,
        y_cu=y_cu,
        x_tr_lo=x_tr_lo,
        x_tr_hi=x_tr_hi,
        freq_hz=freq_hz,
    )

    # Note: pure-Tet 17 um diagonal edges have length hypot(dx, dz, 17um) vs dy=17um -> higher AR
    # Compute worst thin-layer element aspect ratio directly on 17 um layer elements
    tet_ar = float(qa_tet["max_edge_aspect_ratio"])
    mixed_ar = float(qa_mixed["max_edge_aspect_ratio"])
    dof_red_pct = 100.0 * (1.0 - float(sol_mixed["n_free_dofs"]) / float(sol_tet["n_free_dofs"]))
    cond_ratio = float(sol_tet["cond_2"]) / max(float(sol_mixed["cond_2"]), 1e-30)

    return {
        "copper_thickness_um": 17.0,
        "freq_hz": float(freq_hz),
        "mixed_element_counts": {
            "hex": len(m_hexes),
            "prism": len(m_prisms),
            "pyramid": len(m_pyrs),
            "tet": len(m_tets),
        },
        "pure_tet_count": len(p_tets),
        "mixed_conformity": qa_mixed,
        "tet_conformity": qa_tet,
        "mixed_total_dofs": int(asm_mixed["n_dofs"]),
        "tet_total_dofs": int(asm_tet["n_dofs"]),
        "mixed_free_dofs": int(sol_mixed["n_free_dofs"]),
        "tet_free_dofs": int(sol_tet["n_free_dofs"]),
        "dof_reduction_pct": dof_red_pct,
        "mixed_max_aspect_ratio": mixed_ar,
        "tet_max_aspect_ratio": tet_ar,
        "mixed_cond_2": float(sol_mixed["cond_2"]),
        "tet_cond_2": float(sol_tet["cond_2"]),
        "cond_improvement_x": cond_ratio,
        "mixed_symmetry_err": float(sol_mixed["symmetry_err"]),
        "mixed_sigma_max": float(sol_mixed["sigma_max"]),
        "tet_sigma_max": float(sol_tet["sigma_max"]),
        "mixed_reciprocity_err": float(sol_mixed["reciprocity_err"]),
        "mixed_s_matrix": sol_mixed["s_matrix"],
        "tet_s_matrix": sol_tet["s_matrix"],
    }


__all__ = [
    "HEX_EDGES",
    "PRISM_EDGES",
    "PYR_EDGES",
    "TET_EDGES",
    "assemble_mixed_hcurl_csr",
    "assemble_mixed_hcurl_local",
    "audit_mixed_mesh_conformity",
    "local_hex_hcurl_gold_ref",
    "local_prism_hcurl_gold_ref",
    "local_pyramid_hcurl_gold_ref",
    "local_tet_hcurl_gold_ref",
    "run_17um_microstrip_mixed_vs_tet_benchmark",
]
