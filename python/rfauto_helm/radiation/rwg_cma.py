"""Clean-room 3D RWG Characteristic Mode Analysis (CMA: `X J_n = lambda_n R J_n`).

Implements:
- Interior RWG edge extraction for open and closed 3D PEC triangle meshes;
- Pure-NumPy FP64 golden reference and `rayon`-parallel Rust (`rwg_cma.rs`) complex-symmetric
  EFIE impedance assembly `Z = R + j X` (`Z^T = Z`, zero conjugation, Wilton 1984 singular
  potential extraction + 7-point Dunavant quadrature);
- Radiating-subspace generalized symmetric eigensolver `X J_n = lambda_n R J_n` with exact
  `R`-orthonormality (`J^T R J = I`), modal significance `MS_n = |1 / (1 + j lambda_n)|`,
  and characteristic angle `alpha_n = 180 deg - arctan(lambda_n)`;
- Anti-branch-switch frequency-sweep mode tracking via `R`-weighted modal correlation and
  Hungarian bipartite assignment (`scipy.optimize.linear_sum_assignment`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import linalg as dla
from scipy.optimize import linear_sum_assignment

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS, ETA0_OHM

_INV_4PI = 1.0 / (4.0 * math.pi)
_DUN3_BARY = np.array(
    [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ],
    dtype=np.float64,
)
_DUN3_WT = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)


@dataclass(slots=True)
class RwgSurfaceMesh:
    """Interior RWG basis representation of a 3D PEC triangle surface mesh."""

    vertices: np.ndarray  # (n_v, 3) float64
    triangles: np.ndarray  # (n_t, 3) int64
    edge_tri_pos: np.ndarray  # (n_rwg,) int64
    edge_tri_neg: np.ndarray  # (n_rwg,) int64
    edge_free_pos: np.ndarray  # (n_rwg,) int64
    edge_free_neg: np.ndarray  # (n_rwg,) int64
    edge_lengths: np.ndarray  # (n_rwg,) float64
    edge_centers: np.ndarray  # (n_rwg, 3) float64

    @property
    def n_rwg(self) -> int:
        return int(self.edge_lengths.shape[0])


@dataclass(slots=True)
class CMASingleFreqResult:
    """Characteristic modes at a single frequency."""

    freq_hz: float
    k0: float
    eigenvalues: np.ndarray  # (n_modes,) float64 lambda_n sorted by |lambda_n|
    modal_significance: np.ndarray  # (n_modes,) float64 in (0, 1]
    characteristic_angles_deg: np.ndarray  # (n_modes,) float64 in (90, 270)
    currents: np.ndarray  # (n_rwg, n_modes) float64 real R-orthonormal J_n
    r_mat: np.ndarray  # (n_rwg, n_rwg) float64 Re(Z)
    x_mat: np.ndarray  # (n_rwg, n_rwg) float64 Im(Z)
    z_symmetry_rel_err: float
    r_orthogonality_err: float
    n_radiating_subspace: int


@dataclass(slots=True)
class CMASweepResult:
    """Frequency-swept tracked Characteristic Mode Analysis result."""

    freqs_hz: np.ndarray  # (n_f,)
    eigenvalues: np.ndarray  # (n_f, n_modes)
    modal_significance: np.ndarray  # (n_f, n_modes)
    characteristic_angles_deg: np.ndarray  # (n_f, n_modes)
    currents: np.ndarray  # (n_f, n_rwg, n_modes)
    tracking_correlations: np.ndarray  # (n_f - 1, n_modes)
    min_tracking_correlation: float
    resonant_freqs_hz: list[float | None]
    max_symmetry_rel_err: float
    max_orthogonality_err: float


def build_pec_rect_plate_mesh(
    length_m: float = 0.030,
    width_m: float = 0.006,
    *,
    nx: int = 10,
    ny: int = 2,
    z_m: float = 0.0,
) -> RwgSurfaceMesh:
    """Generate a structured flat rectangular PEC plate triangle mesh + RWG basis."""
    if nx < 2 or ny < 1:
        raise ValueError("build_pec_rect_plate_mesh requires nx >= 2 and ny >= 1")
    xs = np.linspace(-0.5 * float(length_m), 0.5 * float(length_m), int(nx) + 1)
    ys = np.linspace(-0.5 * float(width_m), 0.5 * float(width_m), int(ny) + 1)
    verts = np.zeros(((nx + 1) * (ny + 1), 3), dtype=np.float64)
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            vid = ix * (ny + 1) + iy
            verts[vid] = (xs[ix], ys[iy], float(z_m))
    tris: list[tuple[int, int, int]] = []
    for ix in range(nx):
        for iy in range(ny):
            v00 = ix * (ny + 1) + iy
            v10 = (ix + 1) * (ny + 1) + iy
            v01 = ix * (ny + 1) + (iy + 1)
            v11 = (ix + 1) * (ny + 1) + (iy + 1)
            tris.append((v00, v10, v11))
            tris.append((v00, v11, v01))
    return extract_interior_rwg_edges(verts, np.asarray(tris, dtype=np.int64))


def extract_interior_rwg_edges(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> RwgSurfaceMesh:
    """Extract all interior shared edges `(T+, T-)` forming valid RWG basis functions."""
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    tris = np.ascontiguousarray(triangles, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must have shape (n_v, 3)")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("triangles must have shape (n_t, 3)")

    edge_owners: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for ti in range(tris.shape[0]):
        a, b, c = int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_owners.setdefault(key, []).append((ti, opp))

    ep: list[int] = []
    en: list[int] = []
    fp: list[int] = []
    fn: list[int] = []
    el: list[float] = []
    ec: list[np.ndarray] = []

    for (u, v), owners in sorted(edge_owners.items()):
        if len(owners) != 2:
            continue
        (t_pos, f_pos), (t_neg, f_neg) = owners[0], owners[1]
        pu, pv = verts[u], verts[v]
        ep.append(t_pos)
        en.append(t_neg)
        fp.append(f_pos)
        fn.append(f_neg)
        el.append(float(np.linalg.norm(pv - pu)))
        ec.append(0.5 * (pu + pv))

    if not ep:
        raise ValueError("No interior shared edges found for RWG basis extraction")

    return RwgSurfaceMesh(
        vertices=verts,
        triangles=tris,
        edge_tri_pos=np.asarray(ep, dtype=np.int64),
        edge_tri_neg=np.asarray(en, dtype=np.int64),
        edge_free_pos=np.asarray(fp, dtype=np.int64),
        edge_free_neg=np.asarray(fn, dtype=np.int64),
        edge_lengths=np.asarray(el, dtype=np.float64),
        edge_centers=np.asarray(ec, dtype=np.float64),
    )


def _wilton_tri_potentials_py(
    r: np.ndarray,
    p: np.ndarray,
    n_hat: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 Wilton et al. (1984) closed-form static triangle potentials."""
    d = float(np.dot(r - p[0], n_hat))
    abs_d = abs(d)
    d_sq = d * d
    r_proj = r - d * n_hat

    i0 = 0.0
    i1 = np.zeros(3, dtype=np.float64)
    for edge_i in range(3):
        a = p[edge_i]
        b = p[(edge_i + 1) % 3]
        edge_vec = b - a
        ell = float(np.linalg.norm(edge_vec))
        if ell <= 1e-18:
            continue
        s_hat = edge_vec / ell
        u_hat = np.cross(s_hat, n_hat)

        ra = a - r_proj
        rb = b - r_proj
        s_minus = float(np.dot(ra, s_hat))
        s_plus = float(np.dot(rb, s_hat))
        p0 = float(np.dot(ra, u_hat))
        r0_sq = p0 * p0 + d_sq
        r_minus = math.sqrt(s_minus * s_minus + r0_sq)
        r_plus = math.sqrt(s_plus * s_plus + r0_sq)

        if r0_sq <= 1e-30 * ell * ell:
            f2 = 0.0
        elif s_plus >= 0.0 and s_minus >= 0.0:
            f2 = math.log((r_plus + s_plus) / max(r_minus + s_minus, 1e-300))
        elif s_plus <= 0.0 and s_minus <= 0.0:
            f2 = math.log((r_minus - s_minus) / max(r_plus - s_plus, 1e-300))
        else:
            num_f2 = max(r_plus + s_plus, 1e-300) * max(r_minus - s_minus, 1e-300)
            f2 = math.log(num_f2 / max(r0_sq, 1e-300))

        if abs_d <= 1e-15 * ell or abs(p0) <= 1e-15 * ell:
            beta = 0.0
        else:
            t_plus = (p0 * s_plus) / (r0_sq + abs_d * r_plus)
            t_minus = (p0 * s_minus) / (r0_sq + abs_d * r_minus)
            beta = math.atan(t_plus) - math.atan(t_minus)

        i0 += p0 * f2 - abs_d * beta
        f3 = 0.5 * (s_plus * r_plus - s_minus * r_minus + r0_sq * f2)
        i1 += f3 * u_hat
    return i0, i1, r_proj


def _green_smooth_py(k0: float, r: float) -> complex:
    kr = k0 * r
    if kr <= 1e-4:
        kr2 = kr * kr
        kr4 = kr2 * kr2
        re = k0 * _INV_4PI * (-0.5 * kr + (1.0 / 24.0) * kr * kr2 - (1.0 / 720.0) * kr * kr4)
        im = -k0 * _INV_4PI * (1.0 - (1.0 / 6.0) * kr2 + (1.0 / 120.0) * kr4)
        return complex(re, im)
    inv_4pir = _INV_4PI / r
    return complex((math.cos(kr) - 1.0) * inv_4pir, -math.sin(kr) * inv_4pir)


def assemble_rwg_efie_impedance_gold_ref(
    mesh: RwgSurfaceMesh,
    freq_hz: float,
    *,
    eta0_ohm: float = ETA0_OHM,
    near_ratio: float = 2.5,
    far_quad_order: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy FP64 golden reference for complex-symmetric RWG EFIE `Z = R + j X`."""
    k0 = 2.0 * math.pi * float(freq_hz) / C0_M_PER_S
    verts = mesh.vertices
    tris = mesh.triangles
    n_t = int(tris.shape[0])
    dun7_b = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    dun7_w = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)

    tri_verts = verts[tris]  # (n_t, 3, 3)
    e01 = tri_verts[:, 1] - tri_verts[:, 0]
    e02 = tri_verts[:, 2] - tri_verts[:, 0]
    e12 = tri_verts[:, 2] - tri_verts[:, 1]
    nvec = np.cross(e01, e02)
    nlen = np.maximum(np.linalg.norm(nvec, axis=1), 1e-30)
    normals = nvec / nlen[:, np.newaxis]
    areas = 0.5 * nlen
    centers = tri_verts.mean(axis=1)
    h_max = np.maximum(
        np.maximum(np.linalg.norm(e01, axis=1), np.linalg.norm(e02, axis=1)),
        np.linalg.norm(e12, axis=1),
    )
    pts7 = np.einsum("qk,tkd->tqd", dun7_b, tri_verts)
    pts3 = np.einsum("qk,tkd->tqd", _DUN3_BARY, tri_verts)
    tri_sets = [set(int(x) for x in tris[t]) for t in range(n_t)]

    def _half_pair(
        tm: int, vm: np.ndarray, sm_ell: float, tn: int, vn: np.ndarray, sn_ell: float
    ) -> complex:
        same_tri = tm == tn
        shared = 3 if same_tri else len(tri_sets[tm] & tri_sets[tn])
        h_ref = max(float(h_max[tm]), float(h_max[tn]), 1e-12)
        c_dist = float(np.linalg.norm(centers[tm] - centers[tn]))
        is_near = same_tri or shared > 0 or c_dist <= near_ratio * h_ref

        coeff_sc = sm_ell * sn_ell
        coeff_vec = 0.25 * coeff_sc
        i_vec = 0.0j
        i_sc = 0.0j

        if is_near:

            def _wilton_dir(
                to_: int, vo_: np.ndarray, ti_: int, vi_: np.ndarray
            ) -> tuple[float, float]:
                inv_a = 1.0 / max(float(areas[ti_]), 1e-30)
                iv = 0.0
                isc = 0.0
                for p in range(7):
                    rp = pts7[to_, p]
                    wp = float(dun7_w[p])
                    w0, w1, r_proj = _wilton_tri_potentials_py(rp, tri_verts[ti_], normals[ti_])
                    j_sc = w0 * _INV_4PI
                    j_vec = (w1 + (r_proj - vi_) * w0) * _INV_4PI
                    iv += wp * float(np.dot(rp - vo_, j_vec))
                    isc += wp * j_sc
                return iv * inv_a, isc * inv_a

            same_vert = same_tri and float(np.linalg.norm(vm - vn)) <= 1e-15 * h_ref
            if same_vert:
                iv_s, isc_s = _wilton_dir(tm, vm, tn, vn)
            else:
                iv1, isc1 = _wilton_dir(tm, vm, tn, vn)
                iv2, isc2 = _wilton_dir(tn, vn, tm, vm)
                iv_s = 0.5 * (iv1 + iv2)
                isc_s = 0.5 * (isc1 + isc2)
            i_vec += iv_s
            i_sc += isc_s

            for p in range(7):
                rp = pts7[tm, p]
                wp = float(dun7_w[p])
                dm = rp - vm
                for q in range(7):
                    rq = pts7[tn, q]
                    w = wp * float(dun7_w[q])
                    r = float(np.linalg.norm(rp - rq))
                    g_sm = _green_smooth_py(k0, r)
                    i_vec += g_sm * (w * float(np.dot(dm, rq - vn)))
                    i_sc += g_sm * w
        else:
            q_pts = pts7 if far_quad_order == 7 else pts3
            q_wts = dun7_w if far_quad_order == 7 else _DUN3_WT
            diff = q_pts[tm][:, np.newaxis, :] - q_pts[tn][np.newaxis, :, :]
            r_mat = np.maximum(np.linalg.norm(diff, axis=2), 1e-30)
            g_mat = np.exp(-1j * k0 * r_mat) * (_INV_4PI / r_mat)
            w_mat = np.outer(q_wts, q_wts)
            dm_mat = q_pts[tm] - vm[np.newaxis, :]
            dn_mat = q_pts[tn] - vn[np.newaxis, :]
            dot_mat = dm_mat @ dn_mat.T
            i_vec += complex(np.sum(g_mat * w_mat * dot_mat))
            i_sc += complex(np.sum(g_mat * w_mat))

        return (1j * k0 * (coeff_vec * i_vec) - (1j / k0) * (coeff_sc * i_sc)) * float(eta0_ohm)

    n = mesh.n_rwg
    R = np.zeros((n, n), dtype=np.float64)
    X = np.zeros((n, n), dtype=np.float64)
    for m in range(n):
        lm = float(mesh.edge_lengths[m])
        tm_p, tm_n = int(mesh.edge_tri_pos[m]), int(mesh.edge_tri_neg[m])
        vm_p, vm_n = verts[int(mesh.edge_free_pos[m])], verts[int(mesh.edge_free_neg[m])]
        for nn in range(m, n):
            ln = float(mesh.edge_lengths[nn])
            tn_p, tn_n = int(mesh.edge_tri_pos[nn]), int(mesh.edge_tri_neg[nn])
            vn_p, vn_n = verts[int(mesh.edge_free_pos[nn])], verts[int(mesh.edge_free_neg[nn])]
            z = (
                _half_pair(tm_p, vm_p, lm, tn_p, vn_p, ln)
                + _half_pair(tm_p, vm_p, lm, tn_n, vn_n, -ln)
                + _half_pair(tm_n, vm_n, -lm, tn_p, vn_p, ln)
                + _half_pair(tm_n, vm_n, -lm, tn_n, vn_n, -ln)
            )
            R[m, nn] = z.real
            X[m, nn] = z.imag
            if m != nn:
                R[nn, m] = z.real
                X[nn, m] = z.imag
    return R, X


def assemble_rwg_efie_impedance(
    mesh: RwgSurfaceMesh,
    freq_hz: float,
    *,
    eta0_ohm: float = ETA0_OHM,
    near_ratio: float = 2.5,
    far_quad_order: int = 7,
    use_rust: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble complex-symmetric RWG EFIE impedance `(R, X)` (`Z = R + j X`, `Z^T = Z`)."""
    k0 = 2.0 * math.pi * float(freq_hz) / C0_M_PER_S
    if use_rust:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_rwg_efie_impedance_rs", None)
            if rs_fn is not None:
                out = rs_fn(
                    mesh.vertices,
                    mesh.triangles,
                    mesh.edge_tri_pos,
                    mesh.edge_tri_neg,
                    mesh.edge_free_pos,
                    mesh.edge_free_neg,
                    mesh.edge_lengths,
                    float(k0),
                    float(eta0_ohm),
                    float(near_ratio),
                    int(far_quad_order),
                )
                return (
                    np.asarray(out["r_mat"], dtype=np.float64),
                    np.asarray(out["x_mat"], dtype=np.float64),
                )
        except ImportError:
            pass
    return assemble_rwg_efie_impedance_gold_ref(
        mesh,
        freq_hz,
        eta0_ohm=eta0_ohm,
        near_ratio=near_ratio,
        far_quad_order=far_quad_order,
    )


def solve_cma_single_freq(
    mesh: RwgSurfaceMesh,
    freq_hz: float,
    *,
    n_modes: int = 6,
    r_eig_rel_tol: float = 1e-12,
    near_ratio: float = 2.5,
    far_quad_order: int = 7,
    use_rust: bool = True,
) -> CMASingleFreqResult:
    """Solve `X J_n = lambda_n R J_n` via the well-conditioned admittance operator `Z^{-1} R`.

    Solves `Z^{-1} R J_n = tau_n J_n` where `tau_n = 1 / (1 + j lambda_n)` and `|tau_n| = MS_n`.
    Avoids inverting the rank-deficient radiation resistance matrix `R` (preserving all reactive
    current harmonics without truncation), automatically maps dark modes (`R J = 0`) to `tau = 0`,
    extracts real `R`-orthonormal characteristic currents `J_n` (`J^T R J = I`), and evaluates
    exact Rayleigh quotients `lambda_n = (J_n^T X J_n) / (J_n^T R J_n)`.
    """
    R, X = assemble_rwg_efie_impedance(
        mesh,
        freq_hz,
        near_ratio=near_ratio,
        far_quad_order=far_quad_order,
        use_rust=use_rust,
    )
    Z = R + 1j * X
    z_norm = max(float(np.linalg.norm(Z)), 1e-30)
    z_sym_err = float(np.linalg.norm(Z - Z.T) / z_norm)

    R_sym = 0.5 * (R + R.T)
    X_sym = 0.5 * (X + X.T)
    Z_sym = R_sym + 1j * X_sym

    # Well-conditioned admittance-radiation operator T = Z^{-1} R (dark modes -> tau = 0)
    T = dla.solve(Z_sym, R_sym)
    tau_all, V_all = dla.eig(T)

    # Keep physical radiating modes with |tau| > r_eig_rel_tol, ordered by descending MS = |tau|
    tau_mag = np.abs(tau_all)
    rad_idx = np.flatnonzero(np.isfinite(tau_mag) & (tau_mag > float(r_eig_rel_tol)))
    n_rad = int(rad_idx.size)
    if n_rad < 1:
        raise RuntimeError("No radiating characteristic modes found in Z^{-1} R")

    rad_order = rad_idx[np.argsort(-tau_mag[rad_idx])]
    n_take = min(int(n_modes), n_rad)

    # Extract real characteristic currents via phase alignment + R-weighted Gram-Schmidt polish
    # (guarantees exact J^T R J = I even across degenerate modes on symmetric plates!)
    j_cols: list[np.ndarray] = []
    for k in rad_order:
        if len(j_cols) >= n_take:
            break
        v = np.asarray(V_all[:, int(k)], dtype=np.complex128)
        imax = int(np.argmax(np.abs(v)))
        v = v * np.exp(-1j * np.angle(v[imax]))
        j_re = np.real(v).astype(np.float64)
        # Two-pass R-orthogonalization (MGS2) against accepted modes (handles degeneracies to 1e-15)
        for _ in range(2):
            for j_prev in j_cols:
                coeff = float(j_prev @ (R_sym @ j_re))
                j_re = j_re - coeff * j_prev
        nr = float(j_re @ (R_sym @ j_re))
        if nr <= 1e-28:
            continue
        j_re = j_re / math.sqrt(nr)
        # Canonical deterministic sign
        imax_r = int(np.argmax(np.abs(j_re)))
        if j_re[imax_r] < 0.0:
            j_re = -j_re
        j_cols.append(j_re)

    if not j_cols:
        raise RuntimeError("Failed to extract R-orthonormal characteristic currents")

    J_raw = np.column_stack(j_cols)
    # Exact small Rayleigh-Ritz diagonalization in the extracted R-orthonormal basis so degenerate
    # pairs remain strictly diagonal in BOTH R and X
    X_sub = J_raw.T @ X_sym @ J_raw
    X_sub = 0.5 * (X_sub + X_sub.T)
    lam_rr, U_rr = dla.eigh(X_sub)
    order_rr = np.argsort(np.abs(lam_rr))
    lam = np.asarray(lam_rr[order_rr], dtype=np.float64)
    J = np.asarray(J_raw @ U_rr[:, order_rr], dtype=np.float64)
    n_out = int(lam.size)

    for m in range(n_out):
        nr = float(J[:, m] @ (R_sym @ J[:, m]))
        if nr > 0.0:
            J[:, m] /= math.sqrt(nr)
        imax_r = int(np.argmax(np.abs(J[:, m])))
        if J[imax_r, m] < 0.0:
            J[:, m] = -J[:, m]

    # Verify exact R-orthonormality J^T R J == I
    gram_r = J.T @ R_sym @ J
    r_orth_err = float(np.linalg.norm(gram_r - np.eye(n_out, dtype=np.float64)))

    ms = 1.0 / np.sqrt(1.0 + lam * lam)
    alpha_deg = 180.0 - np.degrees(np.arctan(lam))
    k0 = 2.0 * math.pi * float(freq_hz) / C0_M_PER_S

    return CMASingleFreqResult(
        freq_hz=float(freq_hz),
        k0=k0,
        eigenvalues=lam,
        modal_significance=ms,
        characteristic_angles_deg=alpha_deg,
        currents=J,
        r_mat=R_sym,
        x_mat=X_sym,
        z_symmetry_rel_err=z_sym_err,
        r_orthogonality_err=r_orth_err,
        n_radiating_subspace=n_rad,
    )


def sweep_cma_modes(
    mesh: RwgSurfaceMesh,
    freqs_hz: np.ndarray,
    *,
    n_modes: int = 4,
    n_candidate_modes: int | None = None,
    r_eig_rel_tol: float = 1e-12,
    near_ratio: float = 2.5,
    far_quad_order: int = 7,
    use_rust: bool = True,
) -> CMASweepResult:
    """Frequency-sweep 3D RWG CMA with R-weighted Hungarian anti-branch-switch mode tracking."""
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    n_f = int(freqs.size)
    if n_f < 1:
        raise ValueError("freqs_hz must contain at least one frequency")

    n_cand = (
        max(int(n_modes) + 6, 2 * int(n_modes))
        if n_candidate_modes is None
        else max(int(n_candidate_modes), int(n_modes))
    )
    raw = [
        solve_cma_single_freq(
            mesh,
            float(f),
            n_modes=n_cand,
            r_eig_rel_tol=r_eig_rel_tol,
            near_ratio=near_ratio,
            far_quad_order=far_quad_order,
            use_rust=use_rust,
        )
        for f in freqs
    ]

    actual_m = min(int(n_modes), *(r.eigenvalues.size for r in raw))
    n_rwg = mesh.n_rwg

    lam_tr = np.zeros((n_f, actual_m), dtype=np.float64)
    ms_tr = np.zeros((n_f, actual_m), dtype=np.float64)
    ang_tr = np.zeros((n_f, actual_m), dtype=np.float64)
    cur_tr = np.zeros((n_f, n_rwg, actual_m), dtype=np.float64)
    corr_tr = np.zeros((max(n_f - 1, 0), actual_m), dtype=np.float64)

    # Seed at first frequency (sorted by |lambda_n| ascending -> highest MS first)
    lam_tr[0] = raw[0].eigenvalues[:actual_m]
    ms_tr[0] = raw[0].modal_significance[:actual_m]
    ang_tr[0] = raw[0].characteristic_angles_deg[:actual_m]
    cur_tr[0] = raw[0].currents[:, :actual_m]

    for fi in range(1, n_f):
        J_prev = cur_tr[fi - 1]  # (n_rwg, actual_m)
        J_next = raw[fi].currents  # (n_rwg, n_c_fi)
        n_c = int(J_next.shape[1])

        # Midpoint R-weighted modal correlation matrix (real symmetric, zero conjugation)
        R_mid = 0.5 * (raw[fi - 1].r_mat + raw[fi].r_mat)
        RJ_prev = R_mid @ J_prev
        RJ_next = R_mid @ J_next
        cross_r = J_prev.T @ RJ_next  # (actual_m, n_c)
        n_prev_r = np.sqrt(np.maximum(np.sum(J_prev * RJ_prev, axis=0), 1e-30))
        n_next_r = np.sqrt(np.maximum(np.sum(J_next * RJ_next, axis=0), 1e-30))
        corr_r = np.abs(cross_r) / np.outer(n_prev_r, n_next_r)

        # Blend lightly with Euclidean RWG current correlation to break ties on weak-R crossings
        cross_e = J_prev.T @ J_next
        n_prev_e = np.sqrt(np.maximum(np.sum(J_prev * J_prev, axis=0), 1e-30))
        n_next_e = np.sqrt(np.maximum(np.sum(J_next * J_next, axis=0), 1e-30))
        corr_e = np.abs(cross_e) / np.outer(n_prev_e, n_next_e)

        score = 0.75 * corr_r + 0.25 * corr_e
        row_ind, col_ind = linear_sum_assignment(-score)
        for m_idx, c_idx in zip(row_ind, col_ind, strict=True):
            if m_idx >= actual_m or c_idx >= n_c:
                continue
            sgn = 1.0 if float(cross_r[m_idx, c_idx]) >= 0.0 else -1.0
            lam_tr[fi, m_idx] = raw[fi].eigenvalues[c_idx]
            ms_tr[fi, m_idx] = raw[fi].modal_significance[c_idx]
            ang_tr[fi, m_idx] = raw[fi].characteristic_angles_deg[c_idx]
            cur_tr[fi, :, m_idx] = sgn * J_next[:, c_idx]
            corr_tr[fi - 1, m_idx] = float(corr_r[m_idx, c_idx])

    # Detect resonant zero-crossings lambda_n(f0) == 0 per tracked mode
    res_freqs: list[float | None] = []
    for m in range(actual_m):
        found: float | None = None
        for fi in range(n_f - 1):
            l0, l1 = float(lam_tr[fi, m]), float(lam_tr[fi + 1, m])
            if l0 == 0.0:
                found = float(freqs[fi])
                break
            if (l0 < 0.0 < l1) or (l0 > 0.0 > l1):
                t = abs(l0) / (abs(l0) + abs(l1))
                found = float(freqs[fi] + t * (freqs[fi + 1] - freqs[fi]))
                break
        res_freqs.append(found)

    min_corr = float(np.min(corr_tr)) if corr_tr.size > 0 else 1.0
    max_sym = max(r.z_symmetry_rel_err for r in raw)
    eye_m = np.eye(actual_m, dtype=np.float64)
    max_orth = max(
        float(np.linalg.norm(cur_tr[fi].T @ raw[fi].r_mat @ cur_tr[fi] - eye_m))
        for fi in range(n_f)
    )

    return CMASweepResult(
        freqs_hz=freqs,
        eigenvalues=lam_tr,
        modal_significance=ms_tr,
        characteristic_angles_deg=ang_tr,
        currents=cur_tr,
        tracking_correlations=corr_tr,
        min_tracking_correlation=min_corr,
        resonant_freqs_hz=res_freqs,
        max_symmetry_rel_err=max_sym,
        max_orthogonality_err=max_orth,
    )


__all__ = [
    "CMASingleFreqResult",
    "CMASweepResult",
    "RwgSurfaceMesh",
    "assemble_rwg_efie_impedance",
    "assemble_rwg_efie_impedance_gold_ref",
    "build_pec_rect_plate_mesh",
    "extract_interior_rwg_edges",
    "solve_cma_single_freq",
    "sweep_cma_modes",
]
