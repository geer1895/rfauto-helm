"""Floquet-Bloch periodic boundary operator for phased arrays, FSS, and metasurfaces.

Iron Rule 1: At normal incidence (`k_t = 0`), the Bloch factor is `1` and the matrix stays
complex-symmetric (`A^T = A`). At oblique scan angles (`k_t != 0`), the conjugate-opposite
phase factors `exp(-j k_t . a)` / `exp(+j k_t . a)` break symmetry (`A^T != A`), and our
solver automatically switches to explicit transposed-adjoint mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm.fem.analytical_gold import C0_M_PER_S


@dataclass(slots=True, frozen=True)
class FloquetPeriodicOperator:
    """Pairs master/slave DOFs across `period_vec_m` for scan angle `(theta, phi)`."""

    n_dof: int
    master_dofs: np.ndarray
    slave_dofs: np.ndarray
    period_vec_m: tuple[float, float]
    coupling_weight: float = 1.0

    def bloch_phase(self, freq_hz: float, theta_rad: float, phi_rad: float = 0.0) -> complex:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        kx = k0 * float(np.sin(theta_rad) * np.cos(phi_rad))
        ky = k0 * float(np.sin(theta_rad) * np.sin(phi_rad))
        px, py = self.period_vec_m
        return complex(np.exp(-1j * (kx * px + ky * py)))

    def semi_affine_components(
        self,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix]:
        """Return `(P_diag, P_fwd, P_bwd)` so `A_fl(f) = P_diag + phase*P_fwd + conj(phase)*P_bwd`.

        P0-18: Enforces `E_slave = phase * E_master = exp(-j k_t . a) E_master`:
        row `m` gives `E_m - conj(phase) E_s = 0` and row `s` gives `E_s - phase E_m = 0`.
        At oblique incidence (`theta != 0`), `A_fl^T != A_fl`, triggering Iron Rule 1 adjoints.
        """
        m = np.asarray(self.master_dofs, dtype=np.int64).ravel()
        s = np.asarray(self.slave_dofs, dtype=np.int64).ravel()
        w = float(self.coupling_weight)
        ones = np.full(m.size, w, dtype=np.complex128)
        P_diag = sparse.csr_matrix(
            (np.concatenate([ones, ones]), (np.concatenate([m, s]), np.concatenate([m, s]))),
            shape=(self.n_dof, self.n_dof),
        )
        P_fwd = sparse.csr_matrix((-ones, (s, m)), shape=(self.n_dof, self.n_dof))
        P_bwd = sparse.csr_matrix((-ones, (m, s)), shape=(self.n_dof, self.n_dof))
        return P_diag, P_fwd, P_bwd

    def build_matrix(
        self, freq_hz: float, theta_rad: float, phi_rad: float = 0.0
    ) -> sparse.csr_matrix:
        P_diag, P_fwd, P_bwd = self.semi_affine_components()
        ph = self.bloch_phase(freq_hz, theta_rad, phi_rad)
        return (P_diag + ph * P_fwd + np.conj(ph) * P_bwd).tocsr()


@dataclass(slots=True, frozen=True)
class BlochFloquetUnitCellSpec:
    """3D `p=2` quasi-periodic Bloch-Floquet unit-cell specification (propagation along `+y`).

    Unit cell domain: `[0, dx_m] x [0, length_y_m] x [0, dz_m]`.
    Supports oblique incidence `(theta_deg, phi_deg)`, optional bottom PEC ground plane
    (`grounded_slab=True`), dielectric substrate layer, and optional rectangular metallic
    patch scatterer on top of the substrate. Strictly real scan angles (zero `RC-06` homotopy).
    """

    dx_m: float
    dz_m: float
    length_y_m: float
    nx: int = 2
    ny: int = 6
    nz: int = 2
    sub_thickness_m: float = 0.0
    sub_eps_r: float = 1.0
    sub_tan_delta: float = 0.0
    grounded_slab: bool = False
    patch_wx_m: float = 0.0
    patch_wz_m: float = 0.0
    patch_rects_xz: tuple[tuple[float, float, float, float], ...] = ()
    conformal_patch_grid: bool = True
    n_harmonics_x: int = 1
    n_harmonics_z: int = 1
    feed_mode: str = "plane_wave"  # "plane_wave" | "lumped_probe"
    probe_xz_m: tuple[float, float] | None = None
    probe_height_m: float | None = None
    probe_z0_ohm: float = 50.0
    name: str = "floquet_unit_cell"


def _build_conformal_axis_coords(
    span: float,
    n_base: int,
    breaks: list[float],
    *,
    merge_rel_tol: float = 1.0e-9,
    grade_ratio: float = 1.8,
) -> np.ndarray:
    """Build 1D strictly sorted coordinates on `[0, span]` snapping to all patch breaks.

    Merges coordinates within ``merge_rel_tol * span`` while preserving exact periodic
    endpoints ``0.0`` and ``span``. Larger spans are smoothly subdivided so adjacent cell
    lengths grow gently without over-refining sub-millimeter ring traces.
    """
    L = float(span)
    n_req = max(1, int(n_base))
    h_target = L / float(n_req)
    tol = float(merge_rel_tol) * max(L, 1.0e-12)

    raw = [0.0, L]
    for b in breaks:
        bv = float(b)
        if 0.0 < bv < L:
            raw.append(bv)
    raw.sort()

    # Merge nearly-coincident breakpoints while locking exact 0.0 and L endpoints
    snapped: list[float] = [0.0]
    for val in raw[1:]:
        if val >= L - tol:
            continue
        if val - snapped[-1] > tol:
            snapped.append(val)
    snapped.append(L)

    if len(snapped) <= 2:
        return np.linspace(0.0, L, n_req + 1, dtype=np.float64)

    # Smoothly subdivide spans exceeding target spacing (capped geometric grading)
    out: list[float] = [snapped[0]]
    for i in range(len(snapped) - 1):
        a = snapped[i]
        b = snapped[i + 1]
        w = b - a
        if w <= 1.25 * h_target:
            out.append(b)
            continue
        # Count sub-segments needed to keep step <= h_target (bounded per span for compactness)
        n_seg = max(2, min(16, int(np.ceil(w / max(h_target, 1.0e-12)))))
        # Symmetric geometric grading toward tighter neighboring span when ratio is large
        left_h = (snapped[i] - snapped[i - 1]) if i > 0 else w
        right_h = (snapped[i + 2] - snapped[i + 1]) if i + 2 < len(snapped) else w
        if n_seg >= 3 and (w / float(n_seg)) > grade_ratio * min(left_h, right_h):
            # Mild cosine-clustered spacing biased toward smaller neighbor(s)
            t = np.linspace(0.0, 1.0, n_seg + 1, dtype=np.float64)
            bias_l = left_h < right_h * 0.75
            bias_r = right_h < left_h * 0.75
            if bias_l and not bias_r:
                s = t**1.35
            elif bias_r and not bias_l:
                s = 1.0 - (1.0 - t) ** 1.35
            else:
                s = 0.5 * (1.0 - np.cos(np.pi * t))
            pts = a + w * s
        else:
            pts = np.linspace(a, b, n_seg + 1, dtype=np.float64)
        for pv in pts[1:]:
            out.append(float(pv))
    out[0] = 0.0
    out[-1] = L
    return np.asarray(out, dtype=np.float64)


def _build_periodic_kuhn_tet_mesh(
    xs: np.ndarray, ys: np.ndarray, zs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a strictly periodic-matched 6-tet-per-hex Kuhn tetrahedral mesh."""
    nx = int(xs.size) - 1
    ny = int(ys.size) - 1
    nz = int(zs.size) - 1
    n_vx, n_vy, n_vz = nx + 1, ny + 1, nz + 1

    verts = np.empty((n_vx * n_vy * n_vz, 3), dtype=np.float64)
    idx = 0
    for ix in range(n_vx):
        for iy in range(n_vy):
            for iz in range(n_vz):
                verts[idx] = (xs[ix], ys[iy], zs[iz])
                idx += 1

    def _vid(ix: int, iy: int, iz: int) -> int:
        return (ix * n_vy + iy) * n_vz + iz

    # Consistent 6-tetrahedra Kuhn subdivision along local diagonal (0,0,0) -> (1,1,1)
    # Guarantees 1-to-1 matching diagonal triangulations on opposite x and z faces!
    kuhn = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
    )
    tets = np.empty((nx * ny * nz * 6, 4), dtype=np.int64)
    ti = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                for t4 in kuhn:
                    v0 = _vid(ix + t4[0][0], iy + t4[0][1], iz + t4[0][2])
                    v1 = _vid(ix + t4[1][0], iy + t4[1][1], iz + t4[1][2])
                    v2 = _vid(ix + t4[2][0], iy + t4[2][1], iz + t4[2][2])
                    v3 = _vid(ix + t4[3][0], iy + t4[3][1], iz + t4[3][2])
                    # Enforce positive volume orientation
                    p0, p1, p2, p3 = verts[v0], verts[v1], verts[v2], verts[v3]
                    det = float(np.dot(p1 - p0, np.cross(p2 - p0, p3 - p0)))
                    if det < 0.0:
                        tets[ti] = (v0, v2, v1, v3)
                    else:
                        tets[ti] = (v0, v1, v2, v3)
                    ti += 1
    return verts, tets


def _assemble_floquet_port_rhs_p2(
    verts: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    n_dofs: int,
    port_tris: np.ndarray,
    tri_to_tet: dict[tuple[int, int, int], int],
    *,
    dx_m: float,
    dz_m: float,
    kx_m: float,
    kz_n: float,
    u_pol: np.ndarray,
) -> np.ndarray:
    """Assemble Floquet RHS `b = int_Gamma phi_t . (u_pol * e^{-j k_t.r} / sqrt(A)) dS`."""
    from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS

    inv_sqrt_area = 1.0 / float(np.sqrt(max(dx_m * dz_m, 1.0e-30)))
    tet_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    tet_face_edges = ((0, 1, 3), (0, 2, 4), (1, 2, 5), (3, 4, 5))
    tet_edges = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    ux, uz = float(u_pol[0]), float(u_pol[2])

    b_vec = np.zeros(n_dofs, dtype=np.complex128)
    for ti in range(port_tris.shape[0]):
        tn = (int(port_tris[ti, 0]), int(port_tris[ti, 1]), int(port_tris[ti, 2]))
        sg = tuple(sorted(tn))
        e_idx = tri_to_tet.get((sg[0], sg[1], sg[2]))
        if e_idx is None:
            continue
        nd = tets[e_idx]
        vs = verts[nd]
        e1, e2, e3 = vs[1] - vs[0], vs[2] - vs[0], vs[3] - vs[0]
        c23 = np.cross(e2, e3)
        det = float(np.dot(e1, c23))
        if abs(det) <= 1.0e-40:
            continue
        inv_det = 1.0 / det
        g1 = c23 * inv_det
        g2 = np.cross(e3, e1) * inv_det
        g3 = np.cross(e1, e2) * inv_det
        g0 = -(g1 + g2 + g3)
        grad_l = (g0, g1, g2, g3)

        fl_found = -1
        for fl, (fa, fb, fc) in enumerate(tet_faces):
            if tuple(sorted((int(nd[fa]), int(nd[fb]), int(nd[fc])))) == sg:
                fl_found = fl
                break
        if fl_found < 0:
            continue
        fa, fb, fc = tet_faces[fl_found]
        p0, p1, p2 = vs[fa], vs[fb], vs[fc]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area <= 1.0e-30:
            continue
        ed = elem_dofs[e_idx]
        es = elem_signs[e_idx]
        f_sorted = sorted((fa, fb, fc), key=lambda k: int(nd[k]))
        i0, i1, i2 = f_sorted

        for qp, wq_raw in zip(_DUNAVANT_7_PTS, _DUNAVANT_7_WTS, strict=True):
            l0f, l1f, l2f = float(qp[0]), float(qp[1]), float(qp[2])
            wq = float(wq_raw) * area
            xq = l0f * p0 + l1f * p1 + l2f * p2
            phase = complex(
                np.exp(-1j * (kx_m * float(xq[0]) + kz_n * float(xq[2])))
            ) * inv_sqrt_area
            px_w = wq * phase * ux
            pz_w = wq * phase * uz

            bary = [0.0, 0.0, 0.0, 0.0]
            bary[fa] = l0f
            bary[fb] = l1f
            bary[fc] = l2f

            for fe_loc in tet_face_edges[fl_found]:
                ea, eb = tet_edges[fe_loc]
                s = float(es[fe_loc])
                phi_e = s * (bary[ea] * grad_l[eb] - bary[eb] * grad_l[ea])
                b_vec[int(ed[fe_loc])] += px_w * phi_e[0] + pz_w * phi_e[2]

                oa, ob = (ea, eb) if int(nd[ea]) < int(nd[eb]) else (eb, ea)
                phi_g = bary[oa] * grad_l[ob] + bary[ob] * grad_l[oa]
                b_vec[int(ed[6 + fe_loc])] += px_w * phi_g[0] + pz_w * phi_g[2]

            l0, l1, l2 = bary[i0], bary[i1], bary[i2]
            t1 = l1 * grad_l[i2] - l2 * grad_l[i1]
            t2 = l2 * grad_l[i0] - l0 * grad_l[i2]
            p_f0 = l0 * t1
            p_f1 = l1 * t2
            b_vec[int(ed[12 + 2 * fl_found])] += px_w * p_f0[0] + pz_w * p_f0[2]
            b_vec[int(ed[12 + 2 * fl_found + 1])] += px_w * p_f1[0] + pz_w * p_f1[2]
    return b_vec


def _build_floquet_bloch_elimination(
    verts: np.ndarray,
    tets: np.ndarray,
    edges: np.ndarray,
    faces: np.ndarray,
    free_dofs: np.ndarray,
    *,
    dx_m: float,
    dz_m: float,
    min_spacing_m: float | None = None,
) -> tuple[int, list[tuple[int, int, int, int, float]], int]:
    """Build exact 1-to-1 periodic master/slave DOF mapping for strong Bloch elimination.

    Returns ``(n_red, entries, n_unmatched_periodic)`` where each entry is
    ``(free_row, red_col, shift_x, shift_z, sign)``.
    """
    n_edges = int(edges.shape[0])
    n_faces = int(faces.shape[0])
    n_dofs = 2 * n_edges + 2 * n_faces
    tol_x = 1.0e-7 * max(dx_m, 1.0e-9)
    tol_z = 1.0e-7 * max(dz_m, 1.0e-9)
    if min_spacing_m is not None and min_spacing_m > 0.0:
        cap = 0.1 * float(min_spacing_m)
        tol_x = min(tol_x, cap)
        tol_z = min(tol_z, cap)
    tol_x = max(tol_x, 1.0e-12)
    tol_z = max(tol_z, 1.0e-12)
    tol_y = max(min(tol_x, tol_z), 1.0e-12)

    def _quant_pos(p: np.ndarray) -> tuple[int, int, int]:
        return (
            int(round(float(p[0]) / tol_x)),
            int(round(float(p[1]) / tol_y)),
            int(round(float(p[2]) / tol_z)),
        )

    master_map: dict[tuple[str, int, int, int, int], int] = {}
    slave_of: dict[int, tuple[int, int, int, float]] = {}
    n_unmatched = 0

    # Edges: both Whitney (eid) and gradient (n_edges + eid)
    edge_mids = 0.5 * (verts[edges[:, 0]] + verts[edges[:, 1]])
    for eid in range(n_edges):
        mid = edge_mids[eid]
        sx = 1 if float(mid[0]) >= dx_m - tol_x else 0
        sz = 1 if float(mid[2]) >= dz_m - tol_z else 0
        p_m = np.array([mid[0] - sx * dx_m, mid[1], mid[2] - sz * dz_m], dtype=np.float64)
        qp = _quant_pos(p_m)
        key = ("e", qp[0], qp[1], qp[2], 0)
        if sx == 0 and sz == 0:
            master_map[key] = eid
        else:
            m_eid = master_map.get(key)
            if m_eid is None:
                n_unmatched += 1
                continue
            d_s = verts[edges[eid, 1]] - verts[edges[eid, 0]]
            d_m = verts[edges[m_eid, 1]] - verts[edges[m_eid, 0]]
            sgn_w = 1.0 if float(np.dot(d_s, d_m)) >= 0.0 else -1.0
            slave_of[eid] = (m_eid, sx, sz, sgn_w)
            slave_of[n_edges + eid] = (n_edges + m_eid, sx, sz, 1.0)

    # Faces: two bubble modes per face (2*n_edges + 2*fid + {0,1})
    face_cens = verts[faces].mean(axis=1)
    for fid in range(n_faces):
        cen = face_cens[fid]
        sx = 1 if float(cen[0]) >= dx_m - tol_x else 0
        sz = 1 if float(cen[2]) >= dz_m - tol_z else 0
        p_m = np.array([cen[0] - sx * dx_m, cen[1], cen[2] - sz * dz_m], dtype=np.float64)
        qp = _quant_pos(p_m)
        key0 = ("f", qp[0], qp[1], qp[2], 0)
        if sx == 0 and sz == 0:
            master_map[key0] = fid
        else:
            m_fid = master_map.get(key0)
            if m_fid is None:
                n_unmatched += 1
                continue
            slave_of[2 * n_edges + 2 * fid] = (2 * n_edges + 2 * m_fid, sx, sz, 1.0)
            slave_of[2 * n_edges + 2 * fid + 1] = (2 * n_edges + 2 * m_fid + 1, sx, sz, 1.0)

    global_to_free = np.full(n_dofs, -1, dtype=np.int64)
    global_to_free[free_dofs] = np.arange(free_dofs.size, dtype=np.int64)

    master_to_red: dict[int, int] = {}
    entries: list[tuple[int, int, int, int, float]] = []
    for f_row, gd_raw in enumerate(free_dofs.tolist()):
        gd = int(gd_raw)
        if gd in slave_of:
            m_gd, sx, sz, sgn = slave_of[gd]
            if global_to_free[m_gd] >= 0:
                if m_gd not in master_to_red:
                    master_to_red[m_gd] = len(master_to_red)
                entries.append((f_row, master_to_red[m_gd], sx, sz, sgn))
                continue
        if gd not in master_to_red:
            master_to_red[gd] = len(master_to_red)
        entries.append((f_row, master_to_red[gd], 0, 0, 1.0))

    return len(master_to_red), entries, n_unmatched


def solve_bloch_floquet_unit_cell(
    spec: BlochFloquetUnitCellSpec,
    freqs_hz: np.ndarray | float,
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    detect_scan_blindness: bool = False,
    scan_thetas_deg: np.ndarray | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """Solve 3D `p=2` quasi-periodic Bloch-Floquet unit cell with exact Floquet TE/TM ports.

    Computes:
    - Oblique-incidence TE/TM reflection & transmission (`R_TE`, `T_TE`, `R_TM`, `T_TM`,
      full `(n_f, 4, 4)` or `(n_f, 2, 2)` specular S-matrix);
    - Strong algebraic Bloch elimination `A_red(psi) = P(psi)^H A P(psi)` with automatic
      Iron Rule 1 non-conjugate symmetry audit (`A_red^T != A_red` for `psi != 0`);
    - Grating-lobe onset flag (`beta_{mn}^2 >= 0` for `(m, n) != (0, 0)`);
    - Optional real-angle `ARC(theta, phi)`, active impedance `Z_act`, and surface-wave /
      scan-blindness angle detection (zero `RC-06` complex homotopy).
    """
    import math

    from rfauto_helm import _helm_core
    from rfauto_helm.backends import select_backend
    from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs
    from rfauto_helm.solver.bilin import check_complex_symmetry

    MU0 = 4.0e-7 * math.pi
    EPS0 = 8.854_187_8128e-12
    ETA0 = math.sqrt(MU0 / EPS0)

    f_arr = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64)).ravel()
    dx = float(spec.dx_m)
    dz = float(spec.dz_m)
    ly = float(spec.length_y_m)
    h_sub = max(0.0, min(float(spec.sub_thickness_m), ly))

    norm_patch_rects: tuple[tuple[float, float, float, float], ...] = tuple(
        (
            min(float(r[0]), float(r[1])),
            max(float(r[0]), float(r[1])),
            min(float(r[2]), float(r[3])),
            max(float(r[2]), float(r[3])),
        )
        for r in spec.patch_rects_xz
    )
    if norm_patch_rects:
        active_patch_rects = norm_patch_rects
    elif spec.patch_wx_m > 0.0 and spec.patch_wz_m > 0.0:
        active_patch_rects = (
            (
                0.5 * (dx - float(spec.patch_wx_m)),
                0.5 * (dx + float(spec.patch_wx_m)),
                0.5 * (dz - float(spec.patch_wz_m)),
                0.5 * (dz + float(spec.patch_wz_m)),
            ),
        )
    else:
        active_patch_rects = ()
    has_patch = bool(active_patch_rects) and h_sub > 0.0

    use_conformal_grid = bool(spec.conformal_patch_grid and active_patch_rects)
    if use_conformal_grid:
        x_breaks = [b for r in active_patch_rects for b in (r[0], r[1])]
        z_breaks = [b for r in active_patch_rects for b in (r[2], r[3])]
        xs = _build_conformal_axis_coords(dx, int(spec.nx), x_breaks)
        zs = _build_conformal_axis_coords(dz, int(spec.nz), z_breaks)
    else:
        xs = np.linspace(0.0, dx, max(1, int(spec.nx)) + 1)
        zs = np.linspace(0.0, dz, max(1, int(spec.nz)) + 1)
    if 0.0 < h_sub < ly:
        ny_sub = max(1, int(round(int(spec.ny) * (h_sub / ly))))
        ny_air = max(1, int(spec.ny) - ny_sub)
        ys = np.concatenate(
            [np.linspace(0.0, h_sub, ny_sub + 1)[:-1], np.linspace(h_sub, ly, ny_air + 1)]
        )
    else:
        ys = np.linspace(0.0, ly, max(2, int(spec.ny)) + 1)

    verts, tets = _build_periodic_kuhn_tet_mesh(xs, ys, zs)
    n_tets = int(tets.shape[0])
    # Verify strictly positive oriented tetrahedra (zero inversions)
    p0 = verts[tets[:, 0]]
    p1 = verts[tets[:, 1]]
    p2 = verts[tets[:, 2]]
    p3 = verts[tets[:, 3]]
    tet_dets = np.einsum("ij,ij->i", p1 - p0, np.cross(p2 - p0, p3 - p0))
    n_inverted = int(np.sum(tet_dets <= 0.0))
    centroids = verts[tets].mean(axis=1)

    eps_diag = np.ones((n_tets, 3), dtype=np.complex128)
    imu_diag = np.ones((n_tets, 3), dtype=np.complex128)
    if h_sub > 0.0:
        eps_sub = complex(
            float(spec.sub_eps_r), -float(spec.sub_eps_r) * float(spec.sub_tan_delta)
        )
        in_sub = centroids[:, 1] <= h_sub
        eps_diag[in_sub, :] = eps_sub

    edges, faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    out_vol = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        verts,
        tets,
        np.ascontiguousarray(elem_dofs, dtype=np.int64),
        np.ascontiguousarray(elem_signs, dtype=np.float64),
        int(n_dofs),
        np.ascontiguousarray(eps_diag.real, dtype=np.float64),
        np.ascontiguousarray(eps_diag.imag, dtype=np.float64),
        np.ascontiguousarray(imu_diag.real, dtype=np.float64),
        np.ascontiguousarray(imu_diag.imag, dtype=np.float64),
    )
    K_full = sparse.csr_matrix(
        (out_vol["k_re"] + 1j * out_vol["k_im"], out_vol["indices"], out_vol["indptr"]),
        shape=(n_dofs, n_dofs),
    )
    M_full = sparse.csr_matrix(
        (out_vol["m_re"] + 1j * out_vol["m_im"], out_vol["indices"], out_vol["indptr"]),
        shape=(n_dofs, n_dofs),
    )

    # Identify y=0 and y=L_y port triangles & optional PEC ground / patch scatterer
    tol_y = 1.0e-7 * max(ly, 1.0e-9)
    n_edges = int(edges.shape[0])
    edge_lookup = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}
    face_lookup = {
        (int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])): i for i in range(faces.shape[0])
    }
    tet_faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    bot_tris_list: list[tuple[int, int, int]] = []
    top_tris_list: list[tuple[int, int, int]] = []
    on_pec = np.zeros(n_dofs, dtype=bool)

    for e_i in range(n_tets):
        nd = tets[e_i]
        for fa, fb, fc in tet_faces:
            va, vb, vc = int(nd[fa]), int(nd[fb]), int(nd[fc])
            sg = tuple(sorted((va, vb, vc)))
            ys_f = verts[[va, vb, vc], 1]
            if float(np.max(np.abs(ys_f))) <= tol_y:
                tri_to_tet[(sg[0], sg[1], sg[2])] = e_i
                bot_tris_list.append((va, vb, vc))
                if spec.grounded_slab:
                    for a, b in ((va, vb), (vb, vc), (vc, va)):
                        key = (a, b) if a < b else (b, a)
                        eid = edge_lookup[key]
                        on_pec[eid] = True
                        on_pec[n_edges + eid] = True
                    fid = face_lookup[(sg[0], sg[1], sg[2])]
                    on_pec[2 * n_edges + 2 * fid] = True
                    on_pec[2 * n_edges + 2 * fid + 1] = True
            elif float(np.max(np.abs(ys_f - ly))) <= tol_y:
                tri_to_tet[(sg[0], sg[1], sg[2])] = e_i
                top_tris_list.append((va, vb, vc))
            elif has_patch and float(np.max(np.abs(ys_f - h_sub))) <= tol_y:
                cen = verts[[va, vb, vc]].mean(axis=0)
                cx_f, cz_f = float(cen[0]), float(cen[2])
                if any(
                    rx0 <= cx_f <= rx1 and rz0 <= cz_f <= rz1
                    for rx0, rx1, rz0, rz1 in active_patch_rects
                ):
                    for a, b in ((va, vb), (vb, vc), (vc, va)):
                        key = (a, b) if a < b else (b, a)
                        eid = edge_lookup[key]
                        on_pec[eid] = True
                        on_pec[n_edges + eid] = True
                    fid = face_lookup[(sg[0], sg[1], sg[2])]
                    on_pec[2 * n_edges + 2 * fid] = True
                    on_pec[2 * n_edges + 2 * fid + 1] = True

    bot_tris = np.asarray(bot_tris_list, dtype=np.int64)
    top_tris = np.asarray(top_tris_list, dtype=np.int64)
    free_dofs = np.flatnonzero(~on_pec)
    K_f = K_full[free_dofs, :][:, free_dofs].tocsr()
    M_f = M_full[free_dofs, :][:, free_dofs].tocsr()
    n_free = int(free_dofs.size)

    min_hx = float(np.min(np.diff(xs))) if xs.size > 1 else dx
    min_hy = float(np.min(np.diff(ys))) if ys.size > 1 else ly
    min_hz = float(np.min(np.diff(zs))) if zs.size > 1 else dz
    n_red, bloch_entries, n_unmatched_periodic = _build_floquet_bloch_elimination(
        verts,
        tets,
        edges,
        faces,
        free_dofs,
        dx_m=dx,
        dz_m=dz,
        min_spacing_m=min(min_hx, min_hy, min_hz),
    )
    b_rows = np.asarray([e[0] for e in bloch_entries], dtype=np.int64)
    b_cols = np.asarray([e[1] for e in bloch_entries], dtype=np.int64)
    b_sx = np.asarray([e[2] for e in bloch_entries], dtype=np.float64)
    b_sz = np.asarray([e[3] for e in bloch_entries], dtype=np.float64)
    b_sgn = np.asarray([e[4] for e in bloch_entries], dtype=np.float64)

    mh = max(0, int(spec.n_harmonics_x))
    nh = max(0, int(spec.n_harmonics_z))
    harmonics = [(m, n) for m in range(-mh, mh + 1) for n in range(-nh, nh + 1)]
    phi_rad = math.radians(float(phi_deg))
    feed_mode = str(spec.feed_mode).strip().lower()
    if feed_mode not in ("plane_wave", "lumped_probe"):
        raise ValueError(
            f"Unsupported feed_mode {spec.feed_mode!r}; expected 'plane_wave' or 'lumped_probe'."
        )

    # Precompute vertical E_y lumped-probe weight vector (exact Whitney line-integral excitation)
    w_probe_free: np.ndarray | None = None
    probe_info: dict[str, Any] | None = None
    if feed_mode == "lumped_probe":
        if int(spec.nx) < 2 or int(spec.nz) < 2:
            raise ValueError("feed_mode='lumped_probe' requires nx >= 2 and nz >= 2.")
        px_req, pz_req = (
            spec.probe_xz_m if spec.probe_xz_m is not None else (0.5 * dx, 0.5 * dz)
        )
        # Snap to nearest interior vertical grid line (0 < x < dx, 0 < z < dz)
        xs_int = xs[1:-1]
        zs_int = zs[1:-1]
        px_s = float(xs_int[int(np.argmin(np.abs(xs_int - float(px_req))))])
        pz_s = float(zs_int[int(np.argmin(np.abs(zs_int - float(pz_req))))])
        h_pr = (
            float(spec.probe_height_m)
            if spec.probe_height_m is not None
            else (h_sub if h_sub > 0.0 else 0.5 * ly)
        )
        h_pr = max(1.0e-6, min(h_pr, ly))
        w_full = np.zeros(n_dofs, dtype=np.complex128)
        tol_xz = 1.0e-7 * max(dx, dz, 1.0e-9)
        n_probe_edges = 0
        for eid in range(n_edges):
            va, vb = int(edges[eid, 0]), int(edges[eid, 1])
            pa, pb = verts[va], verts[vb]
            if (
                abs(float(pa[0]) - px_s) <= tol_xz
                and abs(float(pb[0]) - px_s) <= tol_xz
                and abs(float(pa[2]) - pz_s) <= tol_xz
                and abs(float(pb[2]) - pz_s) <= tol_xz
                and abs(float(pb[1]) - float(pa[1])) > tol_y
                and max(float(pa[1]), float(pb[1])) <= h_pr + tol_y
            ):
                sgn_y = 1.0 if float(pb[1]) > float(pa[1]) else -1.0
                w_full[eid] = sgn_y
                n_probe_edges += 1
        if n_probe_edges == 0:
            raise ValueError(
                f"No vertical mesh edges matched lumped probe at (x={px_s}, z={pz_s}, h={h_pr})."
            )
        w_probe_free = w_full[free_dofs]
        probe_info = {
            "x_m": px_s,
            "z_m": pz_s,
            "height_m": h_pr,
            "z0_ohm": float(spec.probe_z0_ohm),
            "n_edges": int(n_probe_edges),
        }

    def _solve_at(f_hz: float, th_deg: float) -> dict[str, Any]:
        omega = 2.0 * math.pi * f_hz
        k0 = omega / C0_M_PER_S
        th_rad = math.radians(float(th_deg))
        kx0 = k0 * math.sin(th_rad) * math.cos(phi_rad)
        kz0 = k0 * math.sin(th_rad) * math.sin(phi_rad)
        psi_x = kx0 * dx
        psi_z = kz0 * dz

        p_vals = b_sgn * np.exp(-1j * (b_sx * psi_x + b_sz * psi_z))
        P_mat = sparse.csr_matrix((p_vals, (b_rows, b_cols)), shape=(n_free, n_red))
        P_h = P_mat.conj().T.tocsr()

        A_f = (K_f - (k0 * k0) * M_f).tocsr()
        A_red = (P_h @ A_f @ P_mat).tocsr()

        # Check symmetry (Iron Rule 1: psi != 0 makes A_red^T != A_red)
        is_sym, rel_asym = check_complex_symmetry(A_red, tol=1.0e-12)

        # Build Floquet port modal vectors & exact Robin operator across all (m, n, pol)
        grating_lobes: list[dict[str, Any]] = []
        port_vecs_top: list[tuple[int, int, str, complex, np.ndarray]] = []
        port_vecs_bot: list[tuple[int, int, str, complex, np.ndarray]] = []
        u_rows: list[np.ndarray] = []
        u_cols: list[np.ndarray] = []
        u_vals: list[np.ndarray] = []
        y_list: list[complex] = []

        # Low-rank Woodbury/dense correction list for Floquet port admittance
        q_modes: list[tuple[np.ndarray, complex]] = []
        for m, n in harmonics:
            kxm = kx0 + 2.0 * math.pi * m / dx
            kzn = kz0 + 2.0 * math.pi * n / dz
            kt2 = kxm * kxm + kzn * kzn
            kt = math.sqrt(kt2)
            gam2 = complex(kt2 - k0 * k0, 0.0)
            gamma = np.sqrt(gam2)
            if gamma.real < -1.0e-12 or (abs(gamma.real) <= 1.0e-12 and gamma.imag < 0.0):
                gamma = -gamma
            if (m != 0 or n != 0) and (k0 * k0 - kt2) >= 0.0:
                grating_lobes.append(
                    {"m": m, "n": n, "beta_rad_per_m": float(math.sqrt(max(0.0, k0 * k0 - kt2)))}
                )
            if kt > 1.0e-12:
                u_tm = np.array([kxm / kt, 0.0, kzn / kt], dtype=np.float64)
                u_te = np.array([-kzn / kt, 0.0, kxm / kt], dtype=np.float64)
            else:
                # Smooth limit along phi_rad as theta -> 0
                u_tm = np.array([math.cos(phi_rad), 0.0, math.sin(phi_rad)], dtype=np.float64)
                u_te = np.array([-math.sin(phi_rad), 0.0, math.cos(phi_rad)], dtype=np.float64)
            y_te = gamma / (1j * omega * MU0)
            y_tm = (1j * omega * EPS0) / (gamma if abs(gamma) > 1.0e-15 else 1.0e-15)
            for pol, u_pol, y_pol in (("TE", u_te, y_te), ("TM", u_tm, y_tm)):
                b_top = _assemble_floquet_port_rhs_p2(
                    verts, tets, elem_dofs, elem_signs, n_dofs, top_tris, tri_to_tet,
                    dx_m=dx, dz_m=dz, kx_m=kxm, kz_n=kzn, u_pol=u_pol,
                )
                q_top = P_h @ b_top[free_dofs]
                q_modes.append((q_top, 1j * omega * MU0 * y_pol))
                if m == 0 and n == 0:
                    port_vecs_top.append((m, n, pol, y_pol, q_top))
                if not spec.grounded_slab:
                    b_bot = _assemble_floquet_port_rhs_p2(
                        verts, tets, elem_dofs, elem_signs, n_dofs, bot_tris, tri_to_tet,
                        dx_m=dx, dz_m=dz, kx_m=kxm, kz_n=kzn, u_pol=u_pol,
                    )
                    q_bot = P_h @ b_bot[free_dofs]
                    q_modes.append((q_bot, 1j * omega * MU0 * y_pol))
                    if m == 0 and n == 0:
                        port_vecs_bot.append((m, n, pol, y_pol, q_bot))

        # Assemble rank-sum port boundary operator Q @ diag(alpha) @ Q^H onto A_red
        # For unit-cell meshes, use exact Sherman-Morrison-Woodbury around sparse A_red!
        q_mat = np.column_stack([qm[0] for qm in q_modes])
        alpha_vec = np.asarray([qm[1] for qm in q_modes], dtype=np.complex128)
        del u_rows, u_cols, u_vals, y_list

        # Incident RHS columns: top (0=TE, 1=TM) and optional bottom (2=TE, 3=TM)
        inc_list = [(0, pol, yp, qp) for (_m, _n, pol, yp, qp) in port_vecs_top]
        if not spec.grounded_slab:
            inc_list.extend([(1, pol, yp, qp) for (_m, _n, pol, yp, qp) in port_vecs_bot])
        rhs_b = np.column_stack(
            [2.0j * omega * MU0 * np.sqrt(yp) * qp for (_p, _pol, yp, qp) in inc_list]
        )

        # Solve (A_red + Q diag(alpha) Q^H) X = rhs_b via exact Woodbury on sparse A_red!
        bk = select_backend(backend)
        bk.factorize(A_red, is_complex_symmetric=is_sym, precision="complex128")
        if feed_mode == "lumped_probe" and w_probe_free is not None:
            w_red = (P_h @ w_probe_free).reshape(-1, 1)
            rhs_p = (-1j * omega * MU0) * w_red
            packed_rhs = np.asfortranarray(np.column_stack([q_mat, rhs_p]), dtype=np.complex128)
            packed_sol = np.asarray(bk.solve(packed_rhs), dtype=np.complex128)
            bk.close()
            n_qm = int(q_mat.shape[1])
            Z_q = packed_sol[:, :n_qm]
            Y_b = packed_sol[:, n_qm:]
            cap_w = np.eye(n_qm, dtype=np.complex128) + alpha_vec[:, np.newaxis] * (
                q_mat.conj().T @ Z_q
            )
            X_p = Y_b - Z_q @ np.linalg.solve(
                cap_w, alpha_vec[:, np.newaxis] * (q_mat.conj().T @ Y_b)
            )
            # Exact driving-point input impedance Z_in = -w_red^H X_p (passive: Re(Z_in) >= 0)
            z_in = complex(-np.sum(w_red.conj() * X_p))
            z0_p = float(spec.probe_z0_ohm)
            g_act = (z_in - z0_p) / (z_in + z0_p) if abs(z_in + z0_p) > 1.0e-30 else 0.0j
            S_mat = np.array([[g_act]], dtype=np.complex128)
            return {
                "s_matrix": S_mat,
                "z_in_ohm": z_in,
                "gamma_active": g_act,
                "r_te": g_act,
                "r_tm": g_act,
                "t_te": 0.0j,
                "t_tm": 0.0j,
                "grating_lobes": grating_lobes,
                "is_complex_symmetric": bool(is_sym),
                "rel_asymmetry": float(rel_asym),
                "eta0_ohm": ETA0,
            }

        packed_rhs = np.asfortranarray(np.column_stack([q_mat, rhs_b]), dtype=np.complex128)
        packed_sol = np.asarray(bk.solve(packed_rhs), dtype=np.complex128)
        bk.close()
        n_qm = int(q_mat.shape[1])
        Z_q = packed_sol[:, :n_qm]
        Y_b = packed_sol[:, n_qm:]
        cap_w = np.eye(n_qm, dtype=np.complex128) + alpha_vec[:, np.newaxis] * (
            q_mat.conj().T @ Z_q
        )
        X_sol = Y_b - Z_q @ np.linalg.solve(
            cap_w, alpha_vec[:, np.newaxis] * (q_mat.conj().T @ Y_b)
        )

        n_sp = len(inc_list)
        S_mat = np.zeros((n_sp, n_sp), dtype=np.complex128)
        for col_i in range(n_sp):
            for row_i, (_p, _pol, yp, qp) in enumerate(inc_list):
                val = np.sqrt(yp) * complex(np.sum(qp.conj() * X_sol[:, col_i]))
                if row_i == col_i:
                    val -= 1.0
                S_mat[row_i, col_i] = val

        r_te = complex(S_mat[0, 0])
        r_tm = complex(S_mat[1, 1])
        t_te = complex(S_mat[2, 0]) if not spec.grounded_slab else 0.0j
        t_tm = complex(S_mat[3, 1]) if not spec.grounded_slab else 0.0j
        return {
            "s_matrix": S_mat,
            "r_te": r_te,
            "r_tm": r_tm,
            "t_te": t_te,
            "t_tm": t_tm,
            "grating_lobes": grating_lobes,
            "is_complex_symmetric": bool(is_sym),
            "rel_asymmetry": float(rel_asym),
            "eta0_ohm": ETA0,
        }

    s_list = []
    r_te_list = []
    r_tm_list = []
    t_te_list = []
    t_tm_list = []
    z_in_list: list[complex] = []
    gl_any = False
    is_sym_any = True
    max_asym = 0.0
    for f_hz in f_arr:
        res_f = _solve_at(float(f_hz), float(theta_deg))
        s_list.append(res_f["s_matrix"])
        r_te_list.append(res_f["r_te"])
        r_tm_list.append(res_f["r_tm"])
        t_te_list.append(res_f["t_te"])
        t_tm_list.append(res_f["t_tm"])
        if "z_in_ohm" in res_f:
            z_in_list.append(complex(res_f["z_in_ohm"]))
        gl_any = gl_any or bool(res_f["grating_lobes"])
        is_sym_any = is_sym_any and bool(res_f["is_complex_symmetric"])
        max_asym = max(max_asym, float(res_f["rel_asymmetry"]))

    s_arr = np.asarray(s_list, dtype=np.complex128)
    out: dict[str, Any] = {
        "schema_version": "1.0",
        "archetype": "floquet_unit_cell",
        "feed_mode": feed_mode,
        "name": spec.name,
        "freqs_hz": f_arr,
        "theta_deg": float(theta_deg),
        "phi_deg": float(phi_deg),
        "n_dofs_full": int(n_free),
        "n_dofs_reduced": int(n_red),
        "n_inverted_tets": int(n_inverted),
        "unmatched_periodic_entities": int(n_unmatched_periodic),
        "conformal_patch_grid": bool(use_conformal_grid),
        "grid_xs_m": xs.tolist(),
        "grid_zs_m": zs.tolist(),
        "s_matrices": s_arr,
        "r_te": np.asarray(r_te_list, dtype=np.complex128),
        "r_tm": np.asarray(r_tm_list, dtype=np.complex128),
        "t_te": np.asarray(t_te_list, dtype=np.complex128),
        "t_tm": np.asarray(t_tm_list, dtype=np.complex128),
        "grating_lobe_present": bool(gl_any),
        "is_complex_symmetric": bool(is_sym_any),
        "max_rel_asymmetry": float(max_asym),
        "used_transposed_adjoint_guard": bool(not is_sym_any),
        "element_positions_m": [[0.0, 0.0, 0.0], [dx, 0.0, 0.0], [0.0, 0.0, dz], [dx, 0.0, dz]],
    }
    if probe_info is not None:
        out["probe"] = probe_info
        out["z_in_ohm"] = np.asarray(z_in_list, dtype=np.complex128)
        out["gamma_active"] = np.asarray(r_te_list, dtype=np.complex128)

    if detect_scan_blindness:
        th_grid = (
            np.asarray(scan_thetas_deg, dtype=np.float64)
            if scan_thetas_deg is not None
            else np.linspace(0.0, 75.0, 16)
        )
        f_ref = float(f_arr[len(f_arr) // 2])
        arc_tm: list[complex] = []
        arc_te: list[complex] = []
        z_act_tm: list[complex] = []
        gl_thetas: list[float] = []
        for th_v in th_grid:
            rs = _solve_at(f_ref, float(th_v))
            g_tm = complex(rs["r_tm"])
            g_te = complex(rs["r_te"])
            arc_tm.append(g_tm)
            arc_te.append(g_te)
            denom = 1.0 - g_tm
            z_act_tm.append(ETA0 * (1.0 + g_tm) / (denom if abs(denom) > 1.0e-12 else 1.0e-12))
            if rs["grating_lobes"]:
                gl_thetas.append(float(th_v))
        arc_tm_arr = np.asarray(arc_tm, dtype=np.complex128)
        arc_te_arr = np.asarray(arc_te, dtype=np.complex128)
        # Grounded slab / grating-lobe anomaly: peak |ARC| or first grating-lobe onset
        blind_idx = int(np.argmax(np.abs(arc_tm_arr)))
        out["scan_blindness"] = {
            "freq_hz": f_ref,
            "thetas_deg": th_grid.tolist(),
            "arc_tm": arc_tm_arr,
            "arc_te": arc_te_arr,
            "arc_tm_mag_db": [
                float(20.0 * math.log10(max(abs(g), 1.0e-12))) for g in arc_tm_arr
            ],
            "z_act_tm_ohm": z_act_tm,
            "grating_lobe_angles_deg": gl_thetas,
            "peak_arc_theta_deg": float(th_grid[blind_idx]),
            "peak_arc_mag": float(abs(arc_tm_arr[blind_idx])),
            "first_grating_lobe_deg": gl_thetas[0] if gl_thetas else None,
        }

    return out


__all__ = [
    "BlochFloquetUnitCellSpec",
    "FloquetPeriodicOperator",
    "solve_bloch_floquet_unit_cell",
]
