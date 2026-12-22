"""Opt-in 3D Huygens-box NTFF far-field radiation & phased-array / RIS beamforming module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES
from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM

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
    # Exact Poynting flux radiated through the closed Huygens surface:
    p_rad = float(np.sum(0.5 * np.real(np.sum(np.cross(et, np.conj(ht)) * nrm, axis=1)) * w))
    if p_rad <= 1e-30:
        p_rad = max(float(np.mean(U)) * 4.0 * np.pi, 1e-30)
    dir_lin = (4.0 * np.pi * U) / p_rad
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


def extract_huygens_currents_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    inv_mu_diag: np.ndarray,
    sol_full: np.ndarray,
    huygens_tris: np.ndarray,
    freq_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract centroid ``(positions, normals, areas, E_tan, H_tan)`` on a 3D `p=2` Huygens box."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
    ht = np.asarray(huygens_tris, dtype=np.int64)
    omega = 2.0 * np.pi * float(freq_hz)

    tri_to_tet: dict[tuple[int, int, int], int] = {}
    for e in range(tets_a.shape[0]):
        nd = tets_a[e]
        for a, b, c in LOCAL_FACES:
            sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
            tri_to_tet[(sf[0], sf[1], sf[2])] = e

    n_h = int(ht.shape[0])
    pos = np.zeros((n_h, 3), dtype=np.float64)
    nrm = np.zeros((n_h, 3), dtype=np.float64)
    areas = np.zeros(n_h, dtype=np.float64)
    e_tan = np.zeros((n_h, 3), dtype=np.complex128)
    h_tan = np.zeros((n_h, 3), dtype=np.complex128)
    box_cen = verts[ht].mean(axis=(0, 1))

    for ti in range(n_h):
        tri = ht[ti]
        sg = sorted((int(tri[0]), int(tri[1]), int(tri[2])))
        e_own = tri_to_tet.get((sg[0], sg[1], sg[2]))
        if e_own is None:
            continue
        p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        cen = (p0 + p1 + p2) / 3.0
        nv = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nv))
        if nl <= 1e-24:
            continue
        unit_n = nv / nl
        if float(np.dot(unit_n, cen - box_cen)) < 0.0:
            unit_n = -unit_n
        pos[ti] = cen
        nrm[ti] = unit_n
        areas[ti] = 0.5 * nl

        nd = tets_a[e_own]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        grad_l = np.linalg.inv(mat)[1:, :].T
        gset = {int(tri[0]), int(tri[1]), int(tri[2])}
        bary = np.array([1.0 / 3.0 if int(nd[k]) in gset else 0.0 for k in range(4)])
        w = sol_c[elem_dofs[e_own]]
        ev = np.zeros(3, dtype=np.complex128)
        cev = np.zeros(3, dtype=np.complex128)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            s = float(elem_signs[e_own, loc])
            ev += w[loc] * s * (bary[a] * grad_l[b] - bary[b] * grad_l[a])
            cev += w[loc] * s * 2.0 * np.cross(grad_l[a], grad_l[b])
            i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
            ev += w[6 + loc] * (bary[i0] * grad_l[i1] + bary[i1] * grad_l[i0])
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
            l0, l1, l2 = bary[i0], bary[i1], bary[i2]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            t1 = l1 * g2 - l2 * g1
            t2 = l2 * g0 - l0 * g2
            ev += w[12 + 2 * fl] * (l0 * t1) + w[12 + 2 * fl + 1] * (l1 * t2)
            cev += w[12 + 2 * fl] * (np.cross(g0, t1) + 2.0 * l0 * np.cross(g1, g2))
            cev += w[12 + 2 * fl + 1] * (np.cross(g1, t2) + 2.0 * l1 * np.cross(g2, g0))
        hv = (-1.0 / (1j * omega * MU0)) * (inv_mu_diag[e_own] * cev)
        e_tan[ti] = ev - np.dot(ev, unit_n) * unit_n
        h_tan[ti] = hv - np.dot(hv, unit_n) * unit_n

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
    eta_rad = float(np.clip(ff.radiated_power_w / p_acc, 0.0, 1.0))
    mismatch = float(np.clip(1.0 - float(reflection_coeff_mag) ** 2, 1e-12, 1.0))
    gain_lin = np.maximum(ff.directivity_linear * eta_rad * mismatch, 1e-30)
    return eta_rad, 10.0 * np.log10(gain_lin)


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
) -> dict[str, Any]:
    """AWS Palace-style Energy Participation Ratio (EPR) & loss-limited dielectric `Q_diel`."""
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES as _LF
    from rfauto_helm.fem.nedelec_ref import LOCAL_EDGES as _LE

    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    tags = np.asarray(tet_tags, dtype=np.int64)
    eps = np.asarray(eps_diag, dtype=np.complex128)
    sol_c = np.asarray(sol_full, dtype=np.complex128).ravel()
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
    e_by_tag: dict[int, float] = {}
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


__all__ = [
    "ArrayTileBeamformer",
    "FarFieldResult",
    "compute_epr_and_dielectric_q",
    "compute_radiation_efficiency_and_gain",
    "evaluate_huygens_farfield",
    "extract_huygens_currents_p2",
]
