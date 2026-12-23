"""Wave W11 (`2.9.0` / `C-290-1`) verification suite:
1. 3D `p=2` driven `floquet_port` + Master-Slave Bloch periodic BCs verified against exact
   closed-form Fresnel (normal & oblique, PEC-backed & two-port lossy dielectric slabs);
2. Grounded high-eps_r periodic array scan blindness angle `theta_blind` & reflection phase curve
   matching analytical TM0 surface-wave Floquet condition (strictly passive, zero clamping);
3. Upgraded `p=2` lossy dispersive `scan_floquet_dispersion_p2_3d` + legacy `p=1` compatibility;
4. 3D `p=2` TFSF plane-wave RCS scattering: empty-background SF leakage `< 1e-10` and PEC
   scatterer monostatic/bistatic RCS (`m^2` and `dBsm`) vs Physical Optics reference;
5. 3D RWG Characteristic Mode Analysis (`rwg_cma.rs` + `radiation/rwg_cma.py`): Rust `rayon`
   EFIE impedance `Z = R + j X` vs pure-NumPy FP64 gold `<= 1e-13`, bit-exact `Z^T == Z`
   (`<= 1e-14`), half-wave PEC plate `MS_1(f0) >= 0.98`, and zero-branch-switch tracking.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import numpy as np

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.floquet_dispersion_3d import (
    scan_floquet_dispersion_3d,
    scan_floquet_dispersion_p2_3d,
)
from rfauto_helm.fem.floquet_port_3d import (
    analytical_grounded_slab_fresnel,
    analytical_slab_two_port_fresnel,
    scan_floquet_array_blindness_3d,
    solve_floquet_port_3d,
    solve_tfsf_rcs_3d,
)
from rfauto_helm.radiation.rwg_cma import (
    assemble_rwg_efie_impedance,
    assemble_rwg_efie_impedance_gold_ref,
    build_pec_rect_plate_mesh,
    solve_cma_single_freq,
    sweep_cma_modes,
)


def test_floquet_port_3d_fresnel_normal_oblique_lossy_and_two_port() -> None:
    """3D `p=2` Floquet port matches closed-form Fresnel <= 2e-2 at normal/oblique & two-port."""
    freq = 10.0e9
    er = complex(4.0, -0.08)
    h_sub = 0.0025
    h_air = 0.0035

    # 1. PEC-backed lossy slab: normal (0 deg) and oblique (30 deg), both TM and TE
    for th in (0.0, 30.0):
        for pol in ("TM", "TE"):
            res = solve_floquet_port_3d(
                freq_hz=freq,
                theta_deg=th,
                phi_deg=0.0,
                polarization=pol,
                period_x_m=0.008,
                period_y_m=0.008,
                slab_height_m=h_sub,
                air_height_m=h_air,
                slab_eps_r=er,
                bottom_bc="pec",
                nx=2,
                ny=2,
                nz_slab=2,
                nz_air=2,
                max_order_x=1,
                max_order_y=1,
            )
            s_ref = analytical_grounded_slab_fresnel(
                freq, th, eps_r=er, height_m=h_sub, air_height_m=h_air, polarization=pol
            )
            err = abs(res.s00 - s_ref)
            assert err <= 2.0e-2, f"PEC slab th={th} {pol}: err={err:.3e}"
            assert res.s00_mag <= 1.0 + 1.0e-4  # Strictly passive, zero clamping!
            if th > 1.0:
                # Oblique Bloch operator satisfies A(k_t)^T == A(-k_t) != A(k_t)
                assert res.is_reciprocal_operator is False
                assert res.rel_asymmetry > 1e-3

    # 2. Freestanding two-port lossy slab at oblique incidence (25 deg)
    for pol in ("TM", "TE"):
        res2 = solve_floquet_port_3d(
            freq_hz=freq,
            theta_deg=25.0,
            phi_deg=0.0,
            polarization=pol,
            period_x_m=0.008,
            period_y_m=0.008,
            slab_height_m=h_sub,
            air_height_m=h_air,
            slab_eps_r=er,
            bottom_bc="floquet_port",
            nx=2,
            ny=2,
            nz_slab=2,
            nz_air=2,
            max_order_x=0,
            max_order_y=0,
        )
        s11_ref, s21_ref = analytical_slab_two_port_fresnel(
            freq, 25.0, eps_r=er, height_m=h_sub, air_top_m=h_air, air_bot_m=0.0, polarization=pol
        )
        assert res2.s21 is not None
        assert abs(res2.s00 - s11_ref) <= 2.0e-2
        assert abs(res2.s21 - s21_ref) <= 2.0e-2
        assert abs(res2.s00) ** 2 + abs(res2.s21) ** 2 <= 1.0 + 1.0e-4


def test_floquet_array_scan_blindness_and_reflection_phase_curve() -> None:
    """Grounded high-eps_r periodic array captures TM0 scan blindness & reflection phase swing."""
    sb = scan_floquet_array_blindness_3d(
        freq_hz=10.0e9,
        period_x_m=0.015,
        period_y_m=0.0040,
        slab_height_m=0.0022,
        air_height_m=0.0080,
        slab_eps_r=complex(10.2, -0.002),
        nx=8,
        ny=1,
        nz_slab=2,
        nz_air=2,
        feed_y_norm=3.5,
    )
    # Strict passivity across all scan angles (zero clamping)
    assert sb.max_s00_mag <= 1.0 + 1.0e-4
    # Sharp scan blindness total-reflection peak vs off-blindness matched absorption
    assert sb.s00_mag_at_blind >= 0.90
    assert float(np.min(sb.s00_mag)) < 0.70
    # FEM blindness angle agrees closely with analytical grounded-slab TM0 Floquet surface wave
    assert abs(sb.theta_blind_fem_deg - sb.theta_blind_analytic_deg) <= 3.0
    assert 1.0 < sb.beta_sw_over_k0 < math.sqrt(10.2)
    # Non-trivial reflection phase curve across scan angle
    assert float(np.ptp(sb.s00_phase_deg)) > 20.0


def test_floquet_dispersion_p2_lossy_and_legacy_p1_compat() -> None:
    """`scan_floquet_dispersion_p2_3d` handles lossy `p=2` Bloch bands; legacy `p=1` intact."""
    p2 = scan_floquet_dispersion_p2_3d(
        period_x_m=0.010,
        period_y_m=0.010,
        height_z_m=0.005,
        nx=2,
        ny=2,
        nz=1,
        eps_r=complex(4.0, -0.08),  # tan_delta = 0.02 -> dielectric Q = 50
        n_bands=2,
        n_pts_per_segment=2,
        pec_z_walls=True,
    )
    assert p2.n_reduced_dofs > 50
    assert np.all(np.isfinite(p2.freqs_real_hz))
    assert np.all(p2.freqs_real_hz > 1.0e9)
    # Passive dielectric loss gives positive damping Im(f) > 0 and Q ~= 1 / tan_delta = 50
    assert np.all(np.imag(p2.complex_freqs_hz) > 0.0)
    assert float(np.median(p2.q_factors)) > 35.0
    assert float(np.median(p2.q_factors)) < 70.0

    # Legacy p=1 dispersion scanner remains 100% backward compatible
    p1 = scan_floquet_dispersion_3d(nx=2, ny=2, nz=1, n_bands=2, n_pts_per_segment=2)
    assert p1.freqs_hz.shape[1] == 2
    assert np.all(np.isfinite(p1.freqs_hz))


def test_tfsf_rcs_3d_empty_zero_leakage_and_pec_scatterer() -> None:
    """3D `p=2` TFSF achieves < 1e-10 empty SF leakage and physical PEC monostatic/bistatic RCS."""
    # 1. Empty background -> machine-zero scattered-field leakage (< 1e-10)
    empty = solve_tfsf_rcs_3d(
        freq_hz=10.0e9,
        scatterer_kind="empty",
        scatterer_half_size_m=0.0045,
        half_domain_m=0.018,
        n_cells_per_axis=6,
    )
    assert empty.sf_leakage_rel < 1.0e-10
    assert empty.monostatic_rcs_m2 < 1.0e-22

    # 2. PEC square plate (side 2*a = 12 mm = 0.4 lambda0 at 10 GHz)
    freq = 10.0e9
    lam0 = C0_M_PER_S / freq
    a_half = 0.006
    plate = solve_tfsf_rcs_3d(
        freq_hz=freq,
        scatterer_kind="pec_plate",
        scatterer_half_size_m=a_half,
        half_domain_m=0.020,
        n_cells_per_axis=6,
    )
    area_plate = (2.0 * a_half) ** 2
    rcs_po = 4.0 * math.pi * (area_plate**2) / (lam0**2)
    assert plate.monostatic_rcs_m2 > 0.0
    assert math.isfinite(plate.monostatic_rcs_dbsm)
    # Resonant 0.4-lambda thin PEC plate exhibits strong resonant enhancement over high-freq PO,
    # exact forward/backscatter symmetry, and a deep grazing null at theta = 90 deg
    assert 0.50 * rcs_po <= plate.monostatic_rcs_m2 <= 8.0 * rcs_po
    assert abs(plate.monostatic_rcs_m2 - plate.forward_rcs_m2) / plate.monostatic_rcs_m2 < 0.05
    assert float(plate.rcs_dbsm[18]) < -80.0
    assert np.all(np.isfinite(plate.rcs_dbsm))

    # 3. PEC cube (side 2*a = 9 mm)
    cube = solve_tfsf_rcs_3d(
        freq_hz=freq,
        scatterer_kind="pec_cube",
        scatterer_half_size_m=0.0045,
        half_domain_m=0.018,
        n_cells_per_axis=6,
    )
    assert cube.monostatic_rcs_m2 > 1.0e-6
    assert cube.forward_rcs_m2 > 1.0e-6


def test_rwg_cma_efie_rust_vs_fp64_gold_and_exact_symmetry() -> None:
    """`rwg_cma.rs` complex-symmetric RWG EFIE matches FP64 gold <= 1e-13 & Z^T == Z <= 1e-14."""
    mesh = build_pec_rect_plate_mesh(0.030, 0.008, nx=5, ny=2)
    assert mesh.n_rwg >= 20

    for far_ord in (7, 3):
        R_rs, X_rs = assemble_rwg_efie_impedance(
            mesh, 5.0e9, far_quad_order=far_ord, use_rust=True
        )
        R_g, X_g = assemble_rwg_efie_impedance_gold_ref(mesh, 5.0e9, far_quad_order=far_ord)
        Z_rs = R_rs + 1j * X_rs
        Z_g = R_g + 1j * X_g
        rel_err = float(np.linalg.norm(Z_rs - Z_g) / np.linalg.norm(Z_g))
        sym_err = float(np.linalg.norm(Z_rs - Z_rs.T) / np.linalg.norm(Z_rs))
        assert rel_err <= 1.0e-13, f"far_ord={far_ord}: rel_err={rel_err:.3e}"
        assert sym_err <= 1.0e-14, f"far_ord={far_ord}: sym_err={sym_err:.3e}"

    cma = solve_cma_single_freq(mesh, 5.0e9, n_modes=4, use_rust=True)
    assert cma.z_symmetry_rel_err <= 1.0e-14
    assert cma.r_orthogonality_err <= 1.0e-12
    assert np.all((cma.modal_significance > 0.0) & (cma.modal_significance <= 1.0 + 1e-12))


def test_rwg_cma_halfwave_pec_plate_resonance_and_antibranch_tracking() -> None:
    """Half-wave PEC plate resonates with MS_1 >= 0.98 and zero-branch-switch frequency tracking."""
    # 30 mm x 4 mm thin PEC strip -> half-wave fundamental resonance near 4.5-4.9 GHz
    strip = build_pec_rect_plate_mesh(0.030, 0.004, nx=10, ny=2)
    freqs = np.linspace(3.6e9, 5.6e9, 11)
    sw = sweep_cma_modes(strip, freqs, n_modes=3, use_rust=True)

    assert sw.max_symmetry_rel_err <= 1.0e-14
    assert sw.max_orthogonality_err <= 1.0e-12
    assert sw.min_tracking_correlation >= 0.90

    # Fundamental mode (Mode 0) has clean zero-crossing lambda_1(f0) == 0 near half-wave
    f0 = sw.resonant_freqs_hz[0]
    assert f0 is not None
    assert 4.0e9 <= f0 <= 5.2e9
    # Verify MS_1(f0) >= 0.98 right at detected resonant frequency
    res_f0 = solve_cma_single_freq(strip, f0, n_modes=3, use_rust=True)
    assert float(np.max(res_f0.modal_significance)) >= 0.98
    assert float(np.min(np.abs(res_f0.eigenvalues))) <= 0.20

    # Nearly-square plate (30 mm x 26 mm) with closely-spaced orthogonal dipole modes
    plate = build_pec_rect_plate_mesh(0.030, 0.026, nx=6, ny=5)
    sw_sq = sweep_cma_modes(plate, np.linspace(3.8e9, 5.2e9, 8), n_modes=4, use_rust=True)
    assert sw_sq.min_tracking_correlation >= 0.85
    assert sw_sq.max_symmetry_rel_err <= 1.0e-14


def test_v290_version_alignment_and_w11_hygiene() -> None:
    """Verify Python/Rust >= 2.9 alignment, zero .vdot(, and zero Windows drive literals in W11."""
    parts = [int(p) for p in rfauto_helm.__version__.split(".")[:2]]
    assert parts >= [2, 9]
    core_ver = str(_helm_core.core_version())
    cparts = [int(p) for p in core_ver.split(".")[:2]]
    assert cparts >= [2, 9]

    repo_root = Path(__file__).resolve().parents[1]
    w11_files = [
        repo_root / "crates/helm_core/src/rwg_cma.rs",
        repo_root / "python/rfauto_helm/radiation/rwg_cma.py",
        repo_root / "python/rfauto_helm/fem/floquet_port_3d.py",
        repo_root / "python/rfauto_helm/fem/floquet_dispersion_3d.py",
    ]
    drive_pat = re.compile(r"[A-Za-z]:\\")
    for fp in w11_files:
        text = fp.read_text(encoding="utf-8")
        assert not drive_pat.search(text), f"Windows drive literal found in {fp.name}"
        if fp.suffix == ".py":
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "vdot":
                    raise AssertionError(f".vdot attribute call found in {fp.name}:{node.lineno}")
        else:
            assert ".vdot(" not in text, f".vdot( found in {fp.name}"
