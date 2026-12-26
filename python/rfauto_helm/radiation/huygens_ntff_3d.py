"""Opt-in 3D Huygens-box NTFF far-field radiation & phased-array / RIS beamforming module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES
from rfauto_helm.fem.waveguide_3d_ports import _DUNAVANT_7_PTS, _DUNAVANT_7_WTS, ETA0_OHM

MU0 = 4.0e-7 * np.pi


@dataclass(slots=True)
class FarFieldResult:
    """Computed 3D far-field radiation pattern and antenna metrics."""

    e_theta: np.ndarray
    e_phi: np.ndarray
    directivity_linear: np.ndarray
    directivity_dbi: np.ndarray
    max_directivity_dbi: float
    axial_ratio_db: np.ndarray
    radiated_power_w: float


def evaluate_huygens_farfield(
    positions_m: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    e_tan: np.ndarray,
    h_tan: np.ndarray,
    freq_hz: float,
    theta_rad: np.ndarray,
    phi_rad: np.ndarray,
) -> FarFieldResult:
    """Compute exact 3D Huygens-box far-field from tangential ``(E, H)`` surface samples.

    Forms equivalent currents ``J_s = n x H`` and ``M_s = -n x E``, evaluates radiation
    integrals ``N`` and ``L`` (for ``e^{+j omega t}`` convention), and returns directivity,
    axial ratio, and total radiated power.
    """
    pos = np.asarray(positions_m, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    w = np.asarray(area_weights, dtype=np.float64).ravel()
    et = np.asarray(e_tan, dtype=np.complex128)
    ht = np.asarray(h_tan, dtype=np.complex128)
    th = np.asarray(theta_rad, dtype=np.float64).ravel()
    ph = np.asarray(phi_rad, dtype=np.float64).ravel()

    J_s = np.cross(nrm, ht)
    M_s = -np.cross(nrm, et)

    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    ct, st = np.cos(th), np.sin(th)
    cp, sp = np.cos(ph), np.sin(ph)
    r_hat = np.column_stack([st * cp, st * sp, ct])
    th_hat = np.column_stack([ct * cp, ct * sp, -st])
    ph_hat = np.column_stack([-sp, cp, np.zeros_like(cp)])

    phase = np.exp(1j * k0 * (r_hat @ pos.T))
    N_vec = phase @ (J_s * w[:, np.newaxis])
    L_vec = phase @ (M_s * w[:, np.newaxis])

    pref = -1j * k0 / (4.0 * np.pi)
    E_th = pref * (np.sum(ph_hat * L_vec, axis=1) + ETA0_OHM * np.sum(th_hat * N_vec, axis=1))
    E_ph = pref * (-np.sum(th_hat * L_vec, axis=1) + ETA0_OHM * np.sum(ph_hat * N_vec, axis=1))

    # Radiation intensity U(theta, phi) = (|E_th|^2 + |E_ph|^2) / (2 * eta0)
    U = (np.abs(E_th) ** 2 + np.abs(E_ph) ** 2) / (2.0 * ETA0_OHM)
    # Exact Poynting flux radiated through closed Huygens surface (never fabricate mean(U)*4pi!)
    p_rad = float(np.sum(0.5 * np.real(np.sum(np.cross(et, np.conj(ht)) * nrm, axis=1)) * w))
    dir_lin = 4.0 * np.pi * U / p_rad if p_rad > 1e-30 else np.zeros_like(U, dtype=np.float64)
    dir_dbi = 10.0 * np.log10(np.maximum(dir_lin, 1e-30))

    # Axial ratio from polarization ellipse invariants
    a_sq = np.abs(E_th) ** 2
    b_sq = np.abs(E_ph) ** 2
    sum_ab = a_sq + b_sq
    phase_diff = 2.0 * np.angle(E_th * np.conj(E_ph))
    disc = np.sqrt(
        np.maximum(a_sq**2 + b_sq**2 + 2.0 * a_sq * b_sq * np.cos(phase_diff), 0.0)
    )
    maj = np.sqrt(np.maximum(0.5 * (sum_ab + disc), 1e-30))
    mnr = np.sqrt(np.maximum(0.5 * (sum_ab - disc), 1e-30))
    ar_db = 20.0 * np.log10(np.clip(maj / mnr, 1.0, 1e6))

    return FarFieldResult(
        e_theta=E_th,
        e_phi=E_ph,
        directivity_linear=dir_lin,
        directivity_dbi=dir_dbi,
        max_directivity_dbi=float(np.max(dir_dbi)),
        axial_ratio_db=ar_db,
        radiated_power_w=p_rad,
    )


def rotate_y_up_to_z_up(
    pos: np.ndarray,
    nrm: np.ndarray,
    e_t: np.ndarray,
    h_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate ``(x, y, z) -> (x, -z, y)`` (``det = +1``) mapping board ``+y`` to zenith ``+z``."""

    def _rot(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr)
        out = np.empty_like(a)
        out[..., 0] = a[..., 0]
        out[..., 1] = -a[..., 2]
        out[..., 2] = a[..., 1]
        return out

    return _rot(pos), _rot(nrm), _rot(e_t), _rot(h_t)


def _lookup_huygens_tri_owners(tets_a: np.ndarray, ht: np.ndarray) -> np.ndarray:
    """Map Huygens surface triangles to owning tet indices via Rust `lookup_tri_owners_rs`."""
    n_h = int(ht.shape[0])
    if n_h == 0:
        return np.empty(0, dtype=np.int64)
    try:
        from rfauto_helm import _helm_core

        lookup_fn = getattr(_helm_core, "lookup_tri_owners_rs", None)
        if lookup_fn is not None:
            return np.asarray(
                lookup_fn(
                    np.ascontiguousarray(tets_a, dtype=np.int64),
                    np.ascontiguousarray(ht, dtype=np.int64),
                ),
                dtype=np.int64,
            )
    except ImportError:
        pass

    tri_to_tet: dict[tuple[int, int, int], int] = {}
    for e in range(tets_a.shape[0]):
        nd = tets_a[e]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_tet[(sf[0], sf[1], sf[2])] = e
    owners = np.full(n_h, -1, dtype=np.int64)
    for ti in range(n_h):
        tri = ht[ti]
        sg = sorted((int(tri[0]), int(tri[1]), int(tri[2])))
        e_own = tri_to_tet.get((sg[0], sg[1], sg[2]))
        if e_own is not None:
            owners[ti] = e_own
    return owners


def extract_huygens_currents_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol_full: np.ndarray,
    huygens_tris: np.ndarray,
    freq_hz: float,
    *,
    quadrature_order: int = 7,
    outward_center: np.ndarray | None = None,
    use_rust: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 7-point Dunavant surface-quadrature ``(positions, normals, weights, E_tan, H_tan)``.

    Dispatches to `rayon`-parallel Rust ``_helm_core.extract_huygens_currents_p2_rs`` by default
    (matching the pure-Python FP64 reference to `<= 1e-13`), with automatic Python fallback.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
    ht = np.asarray(huygens_tris, dtype=np.int64)
    imu_a = np.asarray(inv_mu_diag, dtype=np.complex128)
    omega = 2.0 * np.pi * float(freq_hz)

    if quadrature_order == 7:
        q_pts = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
        q_wts = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    elif quadrature_order == 1:
        q_pts = np.array([[1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]], dtype=np.float64)
        q_wts = np.array([1.0], dtype=np.float64)
    else:
        raise ValueError(f"quadrature_order must be 7 or 1, got {quadrature_order}")
    n_q = int(q_wts.size)

    owners = _lookup_huygens_tri_owners(tets_a, ht)
    n_h = int(ht.shape[0])
    n_tot = n_h * n_q
    if n_h == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 3), dtype=np.complex128),
            np.zeros((0, 3), dtype=np.complex128),
        )

    if use_rust:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "extract_huygens_currents_p2_rs", None)
            if rs_fn is not None:
                imu_3 = (
                    np.broadcast_to(imu_a[:, np.newaxis], (tets_a.shape[0], 3))
                    if imu_a.ndim == 1
                    else imu_a
                )
                oc_rs = (
                    [float(c) for c in np.asarray(outward_center, dtype=np.float64).ravel()[:3]]
                    if outward_center is not None
                    else None
                )
                out_rs = rs_fn(
                    np.ascontiguousarray(verts, dtype=np.float64),
                    np.ascontiguousarray(tets_a, dtype=np.int64),
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    np.ascontiguousarray(imu_3.real, dtype=np.float64),
                    np.ascontiguousarray(imu_3.imag, dtype=np.float64),
                    np.ascontiguousarray(sol_c.real, dtype=np.float64),
                    np.ascontiguousarray(sol_c.imag, dtype=np.float64),
                    np.ascontiguousarray(ht, dtype=np.int64),
                    np.ascontiguousarray(owners, dtype=np.int64),
                    float(freq_hz),
                    int(quadrature_order),
                    oc_rs,
                )
                return (
                    np.asarray(out_rs["positions"], dtype=np.float64),
                    np.asarray(out_rs["normals"], dtype=np.float64),
                    np.asarray(out_rs["weights"], dtype=np.float64),
                    np.asarray(out_rs["e_tan_re"], dtype=np.float64)
                    + 1j * np.asarray(out_rs["e_tan_im"], dtype=np.float64),
                    np.asarray(out_rs["h_tan_re"], dtype=np.float64)
                    + 1j * np.asarray(out_rs["h_tan_im"], dtype=np.float64),
                )
        except ImportError:
            pass

    pos = np.zeros((n_tot, 3), dtype=np.float64)
    nrm = np.zeros((n_tot, 3), dtype=np.float64)
    areas = np.zeros(n_tot, dtype=np.float64)
    e_tan = np.zeros((n_tot, 3), dtype=np.complex128)
    h_tan = np.zeros((n_tot, 3), dtype=np.complex128)

    box_cen = (
        np.asarray(outward_center, dtype=np.float64).ravel()
        if outward_center is not None
        else verts[ht].mean(axis=(0, 1))
    )

    for ti in range(n_h):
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
        f_opp = 6 - (f_loc[0] + f_loc[1] + f_loc[2])
        v_opp = vs[f_opp]
        cen = (p0 + p1 + p2) / 3.0
        nv = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nv))
        if nl <= 1e-24:
            continue
        unit_n = nv / nl
        ref_pt = box_cen if outward_center is not None else v_opp
        if float(np.dot(unit_n, cen - ref_pt)) < 0.0:
            unit_n = -unit_n
        tri_area = 0.5 * nl

        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        grad_l = np.linalg.inv(mat)[1:, :].T

        bary = np.zeros((n_q, 4), dtype=np.float64)
        bary[:, f_loc[0]] = q_pts[:, 0]
        bary[:, f_loc[1]] = q_pts[:, 1]
        bary[:, f_loc[2]] = q_pts[:, 2]

        w = sol_c[elem_dofs[e_own]]
        ev = np.zeros((n_q, 3), dtype=np.complex128)
        cev = np.zeros((n_q, 3), dtype=np.complex128)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            s = float(elem_signs[e_own, loc])
            ev += (w[loc] * s) * (
                bary[:, a : a + 1] * grad_l[b] - bary[:, b : b + 1] * grad_l[a]
            )
            cev += (w[loc] * s * 2.0) * np.cross(grad_l[a], grad_l[b])[np.newaxis, :]
            i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
            ev += w[6 + loc] * (
                bary[:, i0 : i0 + 1] * grad_l[i1] + bary[:, i1 : i1 + 1] * grad_l[i0]
            )
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
            l0 = bary[:, i0 : i0 + 1]
            l1 = bary[:, i1 : i1 + 1]
            l2 = bary[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            t1 = l1 * g2 - l2 * g1
            t2 = l2 * g0 - l0 * g2
            ev += w[12 + 2 * fl] * (l0 * t1) + w[12 + 2 * fl + 1] * (l1 * t2)
            g12 = np.cross(g1, g2)[np.newaxis, :]
            g20 = np.cross(g2, g0)[np.newaxis, :]
            cev += w[12 + 2 * fl] * (np.cross(g0, t1) + 2.0 * l0 * g12)
            cev += w[12 + 2 * fl + 1] * (np.cross(g1, t2) + 2.0 * l1 * g20)

        imu_e = imu_a[e_own]
        hv = (-1.0 / (1j * omega * MU0)) * (cev * imu_e)
        sl = slice(ti * n_q, (ti + 1) * n_q)
        pos[sl] = q_pts[:, 0:1] * p0 + q_pts[:, 1:2] * p1 + q_pts[:, 2:3] * p2
        nrm[sl] = unit_n[np.newaxis, :]
        areas[sl] = q_wts * tri_area
        e_tan[sl] = ev - (ev @ unit_n)[:, np.newaxis] * unit_n[np.newaxis, :]
        h_tan[sl] = hv - (hv @ unit_n)[:, np.newaxis] * unit_n[np.newaxis, :]

    return pos, nrm, areas, e_tan, h_tan


class ArrayTileBeamformer:
    """Phased-array active scan reflection coefficient & RIS beam-steering helper."""

    @staticmethod
    def steering_weights(
        elem_positions_m: np.ndarray,
        scan_theta_rad: float,
        scan_phi_rad: float,
        freq_hz: float,
    ) -> np.ndarray:
        """Compute unit-norm progressive phase weights ``a_m`` steering toward ``(theta, phi)``."""
        pos = np.asarray(elem_positions_m, dtype=np.float64)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        r_hat = np.array(
            [
                np.sin(scan_theta_rad) * np.cos(scan_phi_rad),
                np.sin(scan_theta_rad) * np.sin(scan_phi_rad),
                np.cos(scan_theta_rad),
            ],
            dtype=np.float64,
        )
        w = np.exp(-1j * k0 * (pos @ r_hat))
        return w / max(float(np.linalg.norm(w)), 1e-30)

    @classmethod
    def active_scan_reflection(
        cls,
        s_array: np.ndarray,
        elem_positions_m: np.ndarray,
        scan_theta_rad: float,
        scan_phi_rad: float,
        freq_hz: float,
    ) -> np.ndarray:
        """Compute per-element active reflection ``Gamma_m^act = (S a)_m / a_m``."""
        S = np.asarray(s_array, dtype=np.complex128)
        a = cls.steering_weights(elem_positions_m, scan_theta_rad, scan_phi_rad, freq_hz)
        return (S @ a) / np.where(np.abs(a) > 1e-30, a, 1.0)


def compute_radiation_efficiency_and_gain(
    ff: FarFieldResult,
    accepted_power_w: float,
    reflection_coeff_mag: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Compute radiation efficiency `eta_rad = P_rad / P_acc` and realized gain [dBi]."""
    p_acc = max(float(accepted_power_w), 1e-30)
    # Report radiation efficiency honestly (never silently clip eta_rad > 1.0!)
    eta_rad = float(ff.radiated_power_w / p_acc)
    mismatch = float(np.clip(1.0 - float(reflection_coeff_mag) ** 2, 1e-12, 1.0))
    gain_lin = np.maximum(ff.directivity_linear * max(eta_rad, 0.0) * mismatch, 1e-30)
    return eta_rad, 10.0 * np.log10(gain_lin)


def compute_antenna_farfield_metrics(
    positions_m: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    e_tan: np.ndarray,
    h_tan: np.ndarray,
    freq_hz: float,
    *,
    s11_complex: complex = 0.0 + 0.0j,
    accepted_power_w: float | None = None,
    n_theta_cut: int = 91,
    n_sphere_theta: int = 37,
    n_sphere_phi: int = 72,
    rear_cone_min_angle_deg: float = 120.0,
) -> dict[str, Any]:
    """Compute complete IEEE antenna far-field metrics (`IDEA-82` + `H-4`) from Huygens fields.

    Searches `max_directivity_dbi` over a full 2D `(theta, phi)` sphere grid (`37 x 72` default,
    evaluated in memory-bounded chunks) plus principal E-plane / H-plane cuts, and computes
    `front_to_back_db` against the maximum directivity over the entire rear spherical cone
    (`angular separation >= 120°` from the main-beam peak, including the exact antipode).
    """
    th_cut = np.linspace(-0.5 * np.pi, 0.5 * np.pi, int(max(n_theta_cut, 19)), dtype=np.float64)
    th_abs = np.abs(th_cut)
    phi_e = np.where(th_cut >= 0.0, 0.0, np.pi)
    phi_h = np.where(th_cut >= 0.0, 0.5 * np.pi, 1.5 * np.pi)

    ff_e = evaluate_huygens_farfield(
        positions_m, normals, area_weights, e_tan, h_tan, freq_hz, th_abs, phi_e
    )
    ff_h = evaluate_huygens_farfield(
        positions_m, normals, area_weights, e_tan, h_tan, freq_hz, th_abs, phi_h
    )

    idx_e = int(np.argmax(ff_e.directivity_linear))
    idx_h = int(np.argmax(ff_h.directivity_linear))

    # Full-sphere 2D `(theta, phi)` grid search (`37 x 72 = 2,664` directions, chunked <= 256)
    nth_s = int(max(n_sphere_theta, 19))
    nph_s = int(max(n_sphere_phi, 24))
    th_1d = np.linspace(0.0, np.pi, nth_s, dtype=np.float64)
    ph_1d = np.linspace(0.0, 2.0 * np.pi, nph_s, endpoint=False, dtype=np.float64)
    th_grid, ph_grid = np.meshgrid(th_1d, ph_1d, indexing="ij")
    th_flat = th_grid.ravel()
    ph_flat = ph_grid.ravel()
    n_sph = int(th_flat.size)
    sph_dir_lin = np.empty(n_sph, dtype=np.float64)
    sph_dir_dbi = np.empty(n_sph, dtype=np.float64)
    sph_ar_db = np.empty(n_sph, dtype=np.float64)
    chunk_sz = 256
    for i0 in range(0, n_sph, chunk_sz):
        i1 = min(i0 + chunk_sz, n_sph)
        ff_c = evaluate_huygens_farfield(
            positions_m,
            normals,
            area_weights,
            e_tan,
            h_tan,
            freq_hz,
            th_flat[i0:i1],
            ph_flat[i0:i1],
        )
        sph_dir_lin[i0:i1] = ff_c.directivity_linear
        sph_dir_dbi[i0:i1] = ff_c.directivity_dbi
        sph_ar_db[i0:i1] = ff_c.axial_ratio_db

    # Combine 2D sphere grid + fine E/H principal cuts for true global peak
    all_th = np.concatenate([th_flat, th_abs, th_abs])
    all_ph = np.concatenate([ph_flat, phi_e, phi_h])
    all_lin = np.concatenate([sph_dir_lin, ff_e.directivity_linear, ff_h.directivity_linear])
    all_dbi = np.concatenate([sph_dir_dbi, ff_e.directivity_dbi, ff_h.directivity_dbi])
    all_ar = np.concatenate([sph_ar_db, ff_e.axial_ratio_db, ff_h.axial_ratio_db])

    idx_pk = int(np.argmax(all_lin))
    peak_dir_lin = float(all_lin[idx_pk])
    peak_dir_dbi = float(all_dbi[idx_pk])
    peak_theta = float(all_th[idx_pk])
    peak_phi = float(all_ph[idx_pk] % (2.0 * np.pi))
    peak_ar_db = float(all_ar[idx_pk])

    # Evaluate exact antipode + max over entire rear cone (>= rear_cone_min_angle_deg from peak)
    back_theta_antipodal = np.array([np.pi - peak_theta], dtype=np.float64)
    back_phi_antipodal = np.array([(peak_phi + np.pi) % (2.0 * np.pi)], dtype=np.float64)
    ff_antipode = evaluate_huygens_farfield(
        positions_m,
        normals,
        area_weights,
        e_tan,
        h_tan,
        freq_hz,
        back_theta_antipodal,
        back_phi_antipodal,
    )
    r_peak = np.array(
        [
            np.sin(peak_theta) * np.cos(peak_phi),
            np.sin(peak_theta) * np.sin(peak_phi),
            np.cos(peak_theta),
        ],
        dtype=np.float64,
    )
    r_all = np.column_stack(
        [
            np.sin(all_th) * np.cos(all_ph),
            np.sin(all_th) * np.sin(all_ph),
            np.cos(all_th),
        ]
    )
    cos_thresh = float(np.cos(np.radians(np.clip(rear_cone_min_angle_deg, 90.0, 180.0))))
    rear_mask = (r_all @ r_peak) <= cos_thresh + 1.0e-12
    back_dir_lin = float(ff_antipode.directivity_linear[0])
    if bool(np.any(rear_mask)):
        back_dir_lin = max(back_dir_lin, float(np.max(all_lin[rear_mask])))
    fb_db = float(10.0 * np.log10(max(peak_dir_lin, 1e-30) / max(back_dir_lin, 1e-30)))

    p_rad = float(ff_e.radiated_power_w)
    s11_mag = float(abs(s11_complex))
    mismatch = float(np.clip(1.0 - s11_mag * s11_mag, 1e-12, 1.0))

    if accepted_power_w is not None and float(accepted_power_w) > 1e-30:
        p_acc = float(accepted_power_w)
        rad_eff = float(p_rad / p_acc)
    else:
        p_acc = max(p_rad, 1e-30)
        rad_eff = 1.0 if p_rad > 1e-30 else 0.0

    eta_pos = max(rad_eff, 1e-30)
    gain_dbi = float(10.0 * np.log10(max(peak_dir_lin * eta_pos, 1e-30)))
    realized_gain_dbi = float(10.0 * np.log10(max(peak_dir_lin * eta_pos * mismatch, 1e-30)))

    return {
        "schema_version": "3.0",
        "freq_hz": float(freq_hz),
        "s11_min_db": float(20.0 * np.log10(max(s11_mag, 1e-15))),
        "max_directivity_dbi": peak_dir_dbi,
        "gain_dbi": gain_dbi,
        "realized_gain_dbi": realized_gain_dbi,
        "rad_efficiency": rad_eff,
        "front_to_back_db": fb_db,
        "axial_ratio_db": peak_ar_db,
        "sphere_grid_shape": [int(nth_s), int(nph_s)],
        "rear_cone_min_angle_deg": float(rear_cone_min_angle_deg),
        "e_plane_peak_deg": float(np.degrees(th_cut[idx_e])),
        "h_plane_peak_deg": float(np.degrees(th_cut[idx_h])),
        "radiated_power_w": p_rad,
        "accepted_power_w": p_acc,
        "theta_deg": np.degrees(th_cut).tolist(),
        "e_plane_directivity_dbi": ff_e.directivity_dbi.tolist(),
        "h_plane_directivity_dbi": ff_h.directivity_dbi.tolist(),
        "e_plane_axial_ratio_db": ff_e.axial_ratio_db.tolist(),
        "h_plane_axial_ratio_db": ff_h.axial_ratio_db.tolist(),
    }


def compute_epr_and_dielectric_q(
    vertices: np.ndarray,
    tets: np.ndarray,
    tet_tags: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_diag: np.ndarray,
    sol_full: np.ndarray,
    *,
    tan_delta_by_tag: dict[int, float] | None = None,
    use_rust: bool = True,
) -> dict[str, Any]:
    """AWS Palace-style Energy Participation Ratio (EPR) & loss-limited dielectric `Q_diel`."""
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES as _LF
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES as _LE

    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    tags = np.asarray(tet_tags, dtype=np.int64)
    eps = np.asarray(eps_diag, dtype=np.complex128)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()

    e_by_tag: dict[int, float] = {}
    used_rust = False
    if use_rust and tets_a.shape[0] > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "compute_epr_p2_rs", None)
            if rs_fn is not None:
                eps_re_3 = (
                    np.broadcast_to(eps.real[:, np.newaxis], (tets_a.shape[0], 3))
                    if eps.ndim == 1
                    else eps.real
                )
                out_rs = rs_fn(
                    np.ascontiguousarray(verts, dtype=np.float64),
                    np.ascontiguousarray(tets_a, dtype=np.int64),
                    np.ascontiguousarray(tags, dtype=np.int64),
                    np.ascontiguousarray(elem_dofs, dtype=np.int64),
                    np.ascontiguousarray(elem_signs, dtype=np.float64),
                    np.ascontiguousarray(eps_re_3, dtype=np.float64),
                    np.ascontiguousarray(sol_c.real, dtype=np.float64),
                    np.ascontiguousarray(sol_c.imag, dtype=np.float64),
                )
                e_by_tag = {int(k): float(v) for k, v in out_rs["energy_by_tag"].items()}
                used_rust = True
        except ImportError:
            pass

    if not used_rust:
        # 4-point symmetric Keast rule (exact for quadratic electric energy)
        a_k = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
        b_k = (5.0 - np.sqrt(5.0)) / 20.0
        pts_b = np.array(
            [
                [a_k, b_k, b_k, b_k],
                [b_k, a_k, b_k, b_k],
                [b_k, b_k, a_k, b_k],
                [b_k, b_k, b_k, a_k],
            ],
            dtype=np.float64,
        )
        for e in range(tets_a.shape[0]):
            nd = tets_a[e]
            vs = verts[nd]
            mat = np.ones((4, 4), dtype=np.float64)
            mat[:, 1:] = vs
            vol = abs(float(np.linalg.det(mat))) / 6.0
            grad_l = np.linalg.inv(mat)[1:, :].T
            w = sol_c[elem_dofs[e]]
            en_e = 0.0
            eps_re_e = np.maximum(np.real(eps[e]), 0.0)
            for q in range(4):
                bary = pts_b[q]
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
                en_e += 0.25 * vol * float(np.sum(eps_re_e * (np.abs(ev) ** 2)))
            tg = int(tags[e])
            e_by_tag[tg] = e_by_tag.get(tg, 0.0) + en_e

    tot_e = sum(e_by_tag.values())
    epr = {tg: (val / tot_e if tot_e > 1e-30 else 0.0) for tg, val in sorted(e_by_tag.items())}
    loss_sum = 0.0
    if tan_delta_by_tag is not None:
        for tg, p_m in epr.items():
            loss_sum += p_m * max(float(tan_delta_by_tag.get(tg, 0.0)), 0.0)
    q_diel = (1.0 / loss_sum) if loss_sum > 1e-30 else float("inf")
    return {
        "total_electric_energy": tot_e,
        "epr_by_tag": epr,
        "q_dielectric": q_diel,
    }


_DUN3_BARY_CMA = np.array(
    [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ],
    dtype=np.float64,
)


def compute_spherical_farfield_inner_product(
    e_theta_a: np.ndarray,
    e_phi_a: np.ndarray,
    e_theta_b: np.ndarray,
    e_phi_b: np.ndarray,
    theta_1d_rad: np.ndarray,
    phi_1d_rad: np.ndarray,
) -> complex:
    """Compute radiated power inner product on full sphere `(theta, phi)` (zero `.vdot`).

    `<E_a, E_b> = (1/(2*eta0)) int (E_th_a* E_th_b + E_ph_a* E_ph_b) sin(th) dth dph`
    """
    th = np.asarray(theta_1d_rad, dtype=np.float64).ravel()
    ph = np.asarray(phi_1d_rad, dtype=np.float64).ravel()
    nth = int(th.size)
    nph = int(ph.size)
    ea_t = np.asarray(e_theta_a, dtype=np.complex128).reshape(nth, nph)
    ea_p = np.asarray(e_phi_a, dtype=np.complex128).reshape(nth, nph)
    eb_t = np.asarray(e_theta_b, dtype=np.complex128).reshape(nth, nph)
    eb_p = np.asarray(e_phi_b, dtype=np.complex128).reshape(nth, nph)
    dth = float(th[-1] - th[0]) / max(nth - 1, 1)
    dph = (2.0 * np.pi) / max(nph, 1)
    w_th = np.ones(nth, dtype=np.float64) * dth
    if nth >= 2:
        w_th[0] *= 0.5
        w_th[-1] *= 0.5
    sin_w = (np.sin(th) * w_th)[:, np.newaxis] * dph
    integrand = np.conj(ea_t) * eb_t + np.conj(ea_p) * eb_p
    return complex(np.sum(integrand * sin_w) / (2.0 * ETA0_OHM))


def evaluate_rwg_modal_farfield(
    topo: Any,
    j_vec: np.ndarray,
    freq_hz: float,
    *,
    p_rad_w: float | None = None,
    n_sphere_theta: int = 37,
    n_sphere_phi: int = 72,
) -> dict[str, Any]:
    """Compute `37 x 72` sphere electric far-field `(E_theta, E_phi)` and `max_directivity_dbi`
    directly from RWG electric surface current `J = sum_m I_m f_m` (3-pt Dunavant on `topo.tris`).
    """
    coeffs = np.asarray(j_vec, dtype=np.complex128).ravel()
    verts = np.asarray(topo.vertices, dtype=np.float64)
    tris = np.asarray(topo.tris, dtype=np.int64)
    areas = np.asarray(topo.areas, dtype=np.float64)
    n_t = int(tris.shape[0])
    n_e = int(topo.n_edges)
    if coeffs.size != n_e:
        raise ValueError(f"j_vec length {coeffs.size} != topo.n_edges {n_e}")

    # Evaluate 3-pt Dunavant quadrature points & current density J_q on every triangle
    tri_p = verts[tris]  # (n_t, 3, 3)
    pos_3 = np.einsum("qb,tbc->tqc", _DUN3_BARY_CMA, tri_p)  # (n_t, 3, 3)
    j_3 = np.zeros((n_t, 3, 3), dtype=np.complex128)
    for m in range(n_e):
        im = complex(coeffs[m])
        if im == 0.0:
            continue
        ell = float(topo.edge_lengths[m])
        tp = int(topo.edge_tri_pos[m])
        if tp >= 0:
            fp = verts[int(topo.edge_free_pos[m])]
            sc = (im * ell) / (2.0 * max(float(areas[tp]), 1e-30))
            j_3[tp] += sc * (pos_3[tp] - fp[np.newaxis, :])
        tn = int(topo.edge_tri_neg[m])
        if tn >= 0:
            fn = verts[int(topo.edge_free_neg[m])]
            sc = -(im * ell) / (2.0 * max(float(areas[tn]), 1e-30))
            j_3[tn] += sc * (pos_3[tn] - fn[np.newaxis, :])

    pos_q = pos_3.reshape(n_t * 3, 3)
    j_q = j_3.reshape(n_t * 3, 3)
    w_q = np.repeat(areas / 3.0, 3)
    jw = j_q * w_q[:, np.newaxis]

    nth = int(max(n_sphere_theta, 7))
    nph = int(max(n_sphere_phi, 12))
    th_1d = np.linspace(0.0, np.pi, nth, dtype=np.float64)
    ph_1d = np.linspace(0.0, 2.0 * np.pi, nph, endpoint=False, dtype=np.float64)
    th_grid, ph_grid = np.meshgrid(th_1d, ph_1d, indexing="ij")
    th_f = th_grid.ravel()
    ph_f = ph_grid.ravel()
    n_sph = int(th_f.size)

    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    pref = -1j * k0 * ETA0_OHM / (4.0 * np.pi)
    e_th = np.empty(n_sph, dtype=np.complex128)
    e_ph = np.empty(n_sph, dtype=np.complex128)
    chunk_sz = 256
    for i0 in range(0, n_sph, chunk_sz):
        i1 = min(i0 + chunk_sz, n_sph)
        ct, st = np.cos(th_f[i0:i1]), np.sin(th_f[i0:i1])
        cp, sp = np.cos(ph_f[i0:i1]), np.sin(ph_f[i0:i1])
        r_hat = np.column_stack([st * cp, st * sp, ct])
        th_hat = np.column_stack([ct * cp, ct * sp, -st])
        ph_hat = np.column_stack([-sp, cp, np.zeros_like(cp)])
        phase = np.exp(1j * k0 * (r_hat @ pos_q.T))
        n_vec = phase @ jw
        e_th[i0:i1] = pref * np.sum(th_hat * n_vec, axis=1)
        e_ph[i0:i1] = pref * np.sum(ph_hat * n_vec, axis=1)

    u_rad = (np.abs(e_th) ** 2 + np.abs(e_ph) ** 2) / (2.0 * ETA0_OHM)
    if p_rad_w is not None and float(p_rad_w) > 1e-30:
        p_rad_eff = float(p_rad_w)
    else:
        p_rad_eff = float(
            np.real(
                compute_spherical_farfield_inner_product(
                    e_th, e_ph, e_th, e_ph, th_1d, ph_1d
                )
            )
        )
    dir_lin = 4.0 * np.pi * u_rad / p_rad_eff if p_rad_eff > 1e-30 else np.zeros_like(u_rad)
    dir_dbi = 10.0 * np.log10(np.maximum(dir_lin, 1e-30))
    idx_pk = int(np.argmax(dir_lin))
    return {
        "freq_hz": float(freq_hz),
        "theta_rad": th_1d,
        "phi_rad": ph_1d,
        "sphere_grid_shape": [nth, nph],
        "e_theta": e_th.reshape(nth, nph),
        "e_phi": e_ph.reshape(nth, nph),
        "directivity_linear": dir_lin.reshape(nth, nph),
        "directivity_dbi": dir_dbi.reshape(nth, nph),
        "max_directivity_dbi": float(dir_dbi[idx_pk]),
        "peak_theta_deg": float(np.degrees(th_f[idx_pk])),
        "peak_phi_deg": float(np.degrees(ph_f[idx_pk])),
        "radiated_power_w": p_rad_eff,
    }


__all__ = [
    "ArrayTileBeamformer",
    "FarFieldResult",
    "compute_antenna_farfield_metrics",
    "compute_epr_and_dielectric_q",
    "compute_radiation_efficiency_and_gain",
    "compute_spherical_farfield_inner_product",
    "evaluate_huygens_farfield",
    "evaluate_rwg_modal_farfield",
    "extract_huygens_currents_p2",
    "rotate_y_up_to_z_up",
]
