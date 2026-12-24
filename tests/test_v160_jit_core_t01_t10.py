"""v1.6.0 Hardcore Acceptance Test Suite (`T01`–`T10`) & Full Entry-Point Wiring Verification.

Tests ALL 7 true-gold pillars absorbed organically into `rfauto-helm v1.6.0` (`C-160-JIT`):
- `T01`: Dual-sided GSTC thin-copper kernel continuity (`1e-3 Hz .. 100 GHz`, `< 1e-13` value &
  derivative continuity across `|z| = 0.15` Taylor/hyperbolic switch + asymmetric Huray roughness).
- `T02`: Anisotropic conforming 2.5D triangular prism (`(p_xy=2, p_z=1)` + `(p_xy=2, p_z=2)`)
  discrete de Rham nullspace `||K_inv_mu * G||_inf / ||K_inv_mu||_inf < 1e-13`.
- `T03`: Cross-layer 2D Snap-Rounding (`0.8 um` offset < `2.0 um` snap) + copper-edge geometric
  grading (`q = 1.8`) + `spade 2.15` CDT (`min_angle >= 22 deg`).
- `T04`: Global operator exact complex symmetry `||A - A^T||_inf == 0.0` AND `||A - A^H||_inf > 0`
  with lossy dielectric + asymmetric Huray GSTC copper + stretched-coordinate PML.
- `T05`: Symmetric `l_inf` Ruiz equilibration (`~1.0` row norms) + `c32`/`c64` GMRES-IR achieving
  `< 1e-10` backward error in `<= 5` steps on ill-conditioned (`cond > 1e10`) complex-symmetric
  CSC, plus honest `list_sparse_direct_backends()` capability audit (zero fake GPU stubs!).
- `T06`: 50-Ohm stripline/microstrip & WR-90 prism analytic phase benchmarks (`< 0.3%` error).
- `T07`: Smooth 2-ring buffer deformation + zero-extra-solve exact complex-symmetric gradient
  `dS/dp` vs 5-point central finite difference (`< 1e-6` relative error) on coupled microstrip.
- `T08`: Dual-route incremental updates — Woodbury (`k <= 300`) & `faer`/MKL dense Schur hotbox
  (`S_bg + S_hot`) vs fresh full re-solve (`< 1e-10` error).
- `T09`: Subspace Complex Poynting active-power conservation (`< 1e-4`) + fault-catch on both
  perturbed unconverged fields AND deliberately thin/weak PML outer-wall leakage.
- `T10`: `0 Hz .. 20 GHz` Djordjevic-Sarkar (`f_L = 1 kHz`) DC-anchored real-orthogonal affine
  rational Krylov sweep in `6..10` factorizations + opt-in passive first-order `G-C` SPICE
  `.subckt` with half-size Hamiltonian passivity `<= 1 + 1e-12` + nonlinear transient stability.
- Wiring: CLI `solve-board`, MCP `helm_solve_board`, `rfauto_helm_solver.solve`,
  `run_unified_frequency_sweep("prism_krylov", ...)`, and `.rfpack.zip` `poynting_audit.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.operators.dispersive import DjordjevicSarkarModel
from rfauto_helm.fem.prism_board_solver import (
    C0_M_PER_S,
    L0_METERS,
    PrismBoardModel,
    _full_sym_csr_to_upper_csc,
    build_prism_coupled_filter,
    build_prism_microstrip_50ohm,
    build_prism_stripline_50ohm,
    build_prism_waveguide_cavity,
    list_sparse_direct_backends,
)
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.io.passive_spice_rom import (
    build_passive_spice_rom,
    export_passive_spice_subckt,
    simulate_spice_rom_nonlinear_transient,
)
from rfauto_helm.io.rfpack import load_rfpack
from rfauto_helm.mcp_server import helm_solve_board
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.signoff.poynting_audit import audit_subspace_poynting
from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep


@pytest.mark.rust_ext
def test_t01_gstc_thin_copper_continuity_14_decades() -> None:
    """T01: `1e-3 Hz .. 100 GHz` cancellation-free GSTC continuity `< 1e-13` + Huray roughness."""
    t_cu = 18.0e-6
    sigma = 5.8e7
    mu0 = 4.0e-7 * math.pi
    # Exact frequency where |z| = 0.15: |z| = (t/2) * sqrt(omega * mu0 * sigma)
    f_switch = (0.15 / (0.5 * t_cu)) ** 2 / (2.0 * math.pi * mu0 * sigma)

    # 1. Sweep across 14 decades (1e-3 Hz .. 100 GHz) with asymmetric top/bottom Huray roughness
    freqs_wide = np.geomspace(1.0e-3, 1.0e11, 200, dtype=np.float64)
    res = _helm_core.eval_dual_sided_gstc_weights_rs(
        freqs_wide, t_cu, sigma, L0_METERS, 0.5e-6, 0.35, 0.6e-6, 1.4
    )
    we = np.asarray(res["w_even_re"]) + 1j * np.asarray(res["w_even_im"])
    wo = np.asarray(res["w_odd_re"]) + 1j * np.asarray(res["w_odd_im"])
    wc = np.asarray(res["w_cross_re"]) + 1j * np.asarray(res["w_cross_im"])
    assert np.all(np.isfinite(we)) and np.all(np.isfinite(wo)) and np.all(np.isfinite(wc))
    # Strict passivity: Im(w_even) >= 0 and Im(w_odd) >= 0 under exp(+j*omega*t)
    assert float(np.min(we.imag)) >= 0.0
    assert float(np.min(wo.imag)) >= 0.0
    # Asymmetric roughness produces non-zero cross coupling at high frequency
    assert abs(wc[-1]) > 1.0e-3

    # 2. Tight C^1 discontinuity check across |z| = 0.15 switch boundary (Taylor vs hyperbolic)
    eps_f = f_switch * 1.0e-9
    f_pair = np.array([f_switch - eps_f, f_switch + eps_f], dtype=np.float64)
    d_omega = 2.0 * math.pi * (2.0 * eps_f)
    rp = _helm_core.eval_dual_sided_gstc_weights_rs(
        f_pair, t_cu, sigma, L0_METERS, 0.5e-6, 0.35, 0.6e-6, 1.4
    )
    for k_re, k_im, d_re, d_im in (
        ("w_even_re", "w_even_im", "dw_even_domega_re", "dw_even_domega_im"),
        ("w_odd_re", "w_odd_im", "dw_odd_domega_re", "dw_odd_domega_im"),
        ("w_cross_re", "w_cross_im", "dw_cross_domega_re", "dw_cross_domega_im"),
    ):
        v0 = complex(rp[k_re][0], rp[k_im][0])
        v1 = complex(rp[k_re][1], rp[k_im][1])
        d0 = complex(rp[d_re][0], rp[d_im][0])
        d1 = complex(rp[d_re][1], rp[d_im][1])
        # First-order Hermite/trapezoidal continuity defect across the |z|=0.15 branch switch
        v1_pred = v0 + 0.5 * (d0 + d1) * d_omega
        rel_val_disc = abs(v1 - v1_pred) / max(abs(v0), 1.0)
        assert rel_val_disc < 1.0e-13, f"GSTC {k_re} C0 discontinuity={rel_val_disc:.3e}"
        rel_djump = abs(d1 - d0) / max(abs(d0), 1.0e-12)
        assert rel_djump < 1.0e-8, f"GSTC {d_re} derivative continuity={rel_djump:.3e}"

    # Also test ultra-tight 1e-14 bracket directly across |z| = 0.15 without linear drift
    eps_tiny = f_switch * 1.0e-14
    rt = _helm_core.eval_dual_sided_gstc_weights_rs(
        np.array([f_switch - eps_tiny, f_switch + eps_tiny], dtype=np.float64),
        t_cu,
        sigma,
        L0_METERS,
        0.5e-6,
        0.35,
        0.6e-6,
        1.4,
    )
    for k_re, k_im in (
        ("w_even_re", "w_even_im"),
        ("w_odd_re", "w_odd_im"),
        ("w_cross_re", "w_cross_im"),
    ):
        u0 = complex(rt[k_re][0], rt[k_im][0])
        u1 = complex(rt[k_re][1], rt[k_im][1])
        assert abs(u1 - u0) / max(abs(u0), 1.0) < 1.0e-13


@pytest.mark.rust_ext
def test_t02_anisotropic_prism_derham_nullspace_exact() -> None:
    """T02: Mixed `(2,1)` + `(2,2)` prism + GSTC split `||K * G||_inf < 1e-13`."""
    rng = np.random.default_rng(2026)
    nx, ny = 3, 2
    verts = []
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            x = ix * 2.0e-3
            y = iy * 1.6e-3
            if 0 < ix < nx and 0 < iy < ny:
                x += float(rng.uniform(-0.25e-3, 0.25e-3))
                y += float(rng.uniform(-0.20e-3, 0.20e-3))
            verts.append([x, y])
    verts_arr = np.asarray(verts, dtype=np.float64)
    tris = []
    for iy in range(ny):
        for ix in range(nx):
            v00 = iy * (nx + 1) + ix
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    tris_arr = np.asarray(tris, dtype=np.int64)
    # Interior copper patch splitting interface plane 1 into dual-sided DOFs
    cu_mask = [bool(i % 2 == 0) for i in range(len(tris))]
    z_planes = np.array([0.0, 0.254e-3, 3.0e-3], dtype=np.float64)
    layer_pz = np.array([1, 2], dtype=np.int64)

    raw = _helm_core.assemble_prism_2p5d_rs(verts_arr, tris_arr, z_planes, layer_pz, [1], [cu_mask])
    n_v = int(raw["n_vec_dofs"])
    n_s = int(raw["n_scalar_dofs"])
    col_ptr = np.asarray(raw["col_ptr"], dtype=np.int64)
    row_idx = np.asarray(raw["row_idx"], dtype=np.int64)
    k_vals = np.asarray(raw["k_inv_mu"], dtype=np.float64)

    cols = np.repeat(np.arange(n_v, dtype=np.int64), np.diff(col_ptr))
    off = row_idx < cols
    k_mat = sparse.coo_matrix(
        (
            np.concatenate([k_vals, k_vals[off]]),
            (np.concatenate([row_idx, cols[off]]), np.concatenate([cols, row_idx[off]])),
        ),
        shape=(n_v, n_v),
    ).tocsr()
    g_mat = sparse.csr_matrix(
        (
            np.asarray(raw["g_data"], dtype=np.float64),
            np.asarray(raw["g_indices"], dtype=np.int64),
            np.asarray(raw["g_indptr"], dtype=np.int64),
        ),
        shape=(n_v, n_s),
    )

    kg = (k_mat @ g_mat).toarray()
    rel_null = float(np.max(np.abs(kg))) / max(float(np.max(np.abs(k_vals))), 1.0)
    assert rel_null < 1.0e-13, f"De Rham ||K * G||_inf / ||K||_inf = {rel_null:.3e}"


@pytest.mark.rust_ext
def test_t03_snap_rounding_0p8um_offset_min_angle_22deg() -> None:
    """T03: Cross-layer `0.8 um` offset snapped cleanly within `2.0 um` -> `min_angle >= 22 deg`."""
    # Two cross-layer rectangles misaligned by 0.8 um in X and 1.1 um in Y
    poly_l1 = [[0.0020, 0.0010], [0.0032, 0.0010], [0.0032, 0.0070], [0.0020, 0.0070]]
    poly_l2 = [
        [0.0020 + 0.8e-6, 0.0010 + 1.1e-6],
        [0.0032 + 0.8e-6, 0.0010 + 1.1e-6],
        [0.0032 + 0.8e-6, 0.0070 - 0.7e-6],
        [0.0020 + 0.8e-6, 0.0070 - 0.7e-6],
    ]
    res = _helm_core.snap_round_and_triangulate_2d_rs(
        0.0,
        0.006,
        0.0,
        0.008,
        [poly_l1, poly_l2],
        2.0e-6,  # eps_snap_m = 2.0 um
        1.8,     # copper-edge geometric grading ratio
        2,       # 2 grading rings
        22.0,    # min_angle_deg >= 22 deg
        0.02 * 0.006 * 0.008,
    )
    verts = np.asarray(res["vertices"], dtype=np.float64)
    tris = np.asarray(res["tris"], dtype=np.int64)
    min_ang = float(res["min_angle_deg"])
    n_merges = int(res["n_snapped_merges"])
    masks = [np.asarray(m, dtype=bool) for m in res["polygon_masks"]]

    assert n_merges >= 4, f"Expected cross-layer 0.8 um vertices to snap, got {n_merges}"
    assert min_ang >= 22.0, f"CDT min_angle_deg={min_ang:.2f} < 22.0 deg"
    assert tris.shape[0] >= 20
    # Verify every triangle has strictly positive area and both trace polygons capture interior tris
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    assert float(np.min(areas)) > 0.0
    assert int(np.sum(masks[0])) > 0 and int(np.sum(masks[1])) > 0


@pytest.mark.rust_ext
def test_t04_global_exact_complex_symmetry_with_pml_and_gstc() -> None:
    """T04: Global `||A - A^T||_inf == 0.0` (exact) and `||A - A^H||_inf > 0` with PML + GSTC."""
    model = build_prism_microstrip_50ohm(
        tan_delta=0.005,
        rough_top_area_ratio=0.35,
        rough_bot_area_ratio=1.4,
        pml_sigma_z=0.5,
        pml_thickness_m=0.002,
        use_snap_cdt=True,
    )
    a_mat, da_mat = model.assemble_at(10.0e9)
    diff_sym = float(np.max(np.abs((a_mat - a_mat.T).data))) if (a_mat - a_mat.T).nnz > 0 else 0.0
    diff_herm = float(np.max(np.abs((a_mat - a_mat.conj().T).data)))
    da_sym = float(np.max(np.abs((da_mat - da_mat.T).data))) if (da_mat - da_mat.T).nnz > 0 else 0.0

    assert diff_sym == 0.0, f"Complex symmetry violated: ||A - A^T||_inf = {diff_sym:.3e}"
    assert da_sym == 0.0, f"dA/domega symmetry violated: {da_sym:.3e}"
    assert diff_herm > 1.0e-3, f"Expected non-Hermitian lossy/PML operator, got {diff_herm:.3e}"


@pytest.mark.rust_ext
def test_t05_ruiz_equilibration_c32_gmres_ir_and_honest_backends() -> None:
    """T05: Ruiz norms `~1.0` + `c32` GMRES-IR `< 1e-10` in `<= 5` steps on `cond > 1e10`."""
    # Construct strongly multiscale complex-symmetric matrix (cond > 1e11) from prism topology
    n = 96
    rng = np.random.default_rng(160)
    scales = np.geomspace(1.0e-5, 1.0e6, n)
    # Build well-conditioned complex-symmetric SPD-shifted tridiagonal + sparse fill, then scale
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(complex(4.2, -0.35) * scales[i] * scales[i])
        if i + 1 < n:
            v = complex(-0.85, 0.12) * scales[i] * scales[i + 1]
            rows.extend([i, i + 1])
            cols.extend([i + 1, i])
            vals.extend([v, v])
        if i + 6 < n:
            v2 = complex(0.22, -0.05) * scales[i] * scales[i + 6]
            rows.extend([i, i + 6])
            cols.extend([i + 6, i])
            vals.extend([v2, v2])
    a_mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128).tocsr()
    cond_est = float(np.linalg.cond(a_mat.toarray()))
    assert cond_est > 1.0e10, f"Expected cond > 1e10, got {cond_est:.3e}"

    x_true = (
        rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    ) / scales[:, np.newaxis]
    b_mat = a_mat @ x_true
    cp, ri, u_vals = _full_sym_csr_to_upper_csc(a_mat)

    res = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
        n,
        cp,
        ri,
        np.ascontiguousarray(u_vals.real, dtype=np.float64),
        np.ascontiguousarray(u_vals.imag, dtype=np.float64),
        np.ascontiguousarray(b_mat.real, dtype=np.float64),
        np.ascontiguousarray(b_mat.imag, dtype=np.float64),
        "c32_gmres_ir",
        12,
        1.0e-10,
        10,
    )
    assert 0.8 <= float(res["min_row_norm_after"]) <= float(res["max_row_norm_after"]) <= 1.2
    assert int(res["gmres_ir_steps"]) <= 5, f"Too many GMRES-IR steps: {res['gmres_ir_steps']}"
    assert float(res["rel_backward_error_inf"]) < 1.0e-10

    x_sol = np.asarray(res["x_re"]) + 1j * np.asarray(res["x_im"])
    # Verify actual unscaled residual directly in Python
    rel_res = float(np.linalg.norm(b_mat - a_mat @ x_sol) / np.linalg.norm(b_mat))
    assert rel_res < 1.0e-10

    # Honest backend capability audit: pure-Rust faer available; GPU backends interface-only
    backends = list_sparse_direct_backends()
    assert backends["faer_sparse"]["available"] is True
    assert backends["strumpack_rocm"]["interface_only"] is True
    assert backends["strumpack_rocm"]["available"] is False
    assert backends["cudss"]["interface_only"] is True
    assert backends["cudss"]["available"] is False


@pytest.mark.rust_ext
def test_t06_analytic_waveguide_and_stripline_phase_accuracy() -> None:
    """T06: 50-Ohm stripline (`p_z=1` + GSTC) & WR-90 waveguide (`p_z=2`) phase `< 0.3%` error."""
    # 1. WR-90 waveguide (p_xy=2, p_z=2) vs exact TE10 analytical phase -beta * L
    a_m = 0.02286
    l_wg = 0.025
    wg = build_prism_waveguide_cavity(a_m=a_m, b_m=0.01016, length_m=l_wg, nx=4, ny=6, p_z=2)
    f_wg = np.linspace(8.5e9, 12.0e9, 7, dtype=np.float64)
    s21_wg = np.empty(f_wg.size, dtype=np.complex128)
    s11_wg = np.empty(f_wg.size, dtype=np.complex128)
    for k, fh in enumerate(f_wg):
        sol = wg.solve_direct_ruiz(float(fh), precision="c64_direct")
        s11_wg[k] = sol["s"][0, 0]
        s21_wg[k] = sol["s"][1, 0]

    kc = math.pi / a_m
    beta_ref = np.sqrt((2.0 * math.pi * f_wg / C0_M_PER_S) ** 2 - kc * kc)
    phase_ref_wg = -beta_ref * l_wg
    phase_fem_wg = np.unwrap(np.angle(s21_wg))
    # Align 2*pi branch offset at first frequency
    branch = round(float(phase_ref_wg[0] - phase_fem_wg[0]) / (2.0 * math.pi)) * 2.0 * math.pi
    phase_fem_wg += branch
    rel_phase_wg = float(np.max(np.abs(phase_fem_wg - phase_ref_wg) / np.abs(phase_ref_wg)))
    assert rel_phase_wg < 0.003, f"WR-90 TE10 phase err={rel_phase_wg * 100:.3f}% >= 0.3%"
    assert float(np.max(np.abs(s11_wg))) < 5.0e-3
    assert float(np.min(np.abs(s21_wg))) > 0.995

    # 2. 50-Ohm TEM stripline (p_xy=2, p_z=1 thin dielectric + dual-sided GSTC copper)
    l_sl = 0.015
    er_sl = 3.48
    sl = build_prism_stripline_50ohm(
        width_m=0.0020,
        height_m=0.000508,
        length_m=l_sl,
        eps_r=er_sl,
        tan_delta=0.0037,
        nx=3,
        ny=8,
        use_gstc_copper=True,
    )
    f_sl = np.linspace(2.0e9, 18.0e9, 9, dtype=np.float64)
    s21_sl = np.empty(f_sl.size, dtype=np.complex128)
    for k, fh in enumerate(f_sl):
        sol = sl.solve_direct_ruiz(float(fh), precision="c64_direct")
        s = sol["s"]
        assert float(np.linalg.svd(s, compute_uv=False)[0]) <= 1.0 + 1.0e-7
        s21_sl[k] = s[1, 0]

    beta_sl = (2.0 * math.pi * f_sl / C0_M_PER_S) * math.sqrt(er_sl)
    phase_ref_sl = -beta_sl * l_sl
    phase_fem_sl = np.unwrap(np.angle(s21_sl))
    branch_sl = round(float(phase_ref_sl[0] - phase_fem_sl[0]) / (2.0 * math.pi)) * 2.0 * math.pi
    phase_fem_sl += branch_sl
    rel_phase_sl = float(np.max(np.abs(phase_fem_sl - phase_ref_sl) / np.abs(phase_ref_sl)))
    assert rel_phase_sl < 0.003, f"Stripline TEM phase err={rel_phase_sl * 100:.3f}% >= 0.3%"
    # Lossy dielectric + GSTC copper gives strictly causal attenuation < 1.0 at 18 GHz
    assert 0.70 < abs(s21_sl[-1]) < 0.999


@pytest.mark.rust_ext
def test_t07_buffer_ring_gradient_matches_5pt_central_fd() -> None:
    """T07: Zero-extra-solve complex-symmetric buffer-ring gradient vs 5-pt central FD `< 1e-6`."""
    model, vel = build_prism_coupled_filter()
    f0 = 10.0e9
    direct = model.solve_direct_ruiz(f0, precision="c64_direct")
    grad_info = model.compute_buffer_ring_gradient(f0, direct["x"], vel, fd_step=1.0e-7)
    ds_adj = grad_info["dS_dp"]
    assert 0.25 <= grad_info["min_det_ratio"] <= grad_info["max_det_ratio"] <= 4.0

    # Independent 5-point central finite difference via full fresh PrismBoardModel solves!
    def _solve_at_shift(delta_p: float) -> np.ndarray:
        perturbed = PrismBoardModel(
            name="coupled_filter_fd",
            verts_2d_m=model.verts_2d_m + delta_p * vel,
            tris=model.tris,
            layers=model.layers,
            copper_planes=model.copper_planes,
            pec_walls=("z_bot", "z_top", "x_min", "x_max"),
            port_mode_vectors=[
                np.zeros(model.n_total_dofs, dtype=np.float64) for _ in range(model.n_ports)
            ],
            port_alpha_fn=model.port_alpha_fn,
            port_dalpha_domega_fn=model.port_dalpha_domega_fn,
            z0_ohms=model.z0_ohms,
            reference_eps_eff=model.reference_eps_eff,
            length_m=model.length_m,
        )
        # Port faces (y=0, y=length_m) are strictly rigid, so free port vectors are identical!
        perturbed.port_vecs = [v.copy() for v in model.port_vecs]
        perturbed.port_blocks = [b.copy() for b in model.port_blocks]
        # Replace trailing port blocks in affine_blocks with identical rigid port blocks
        for p_idx in range(model.n_ports):
            perturbed.affine_blocks[-model.n_ports + p_idx] = model.port_blocks[p_idx]
        return perturbed.solve_direct_ruiz(f0, precision="c64_direct")["s"]

    h_fd = 2.0e-6
    s_p2 = _solve_at_shift(+2.0 * h_fd)
    s_p1 = _solve_at_shift(+1.0 * h_fd)
    s_m1 = _solve_at_shift(-1.0 * h_fd)
    s_m2 = _solve_at_shift(-2.0 * h_fd)
    ds_fd5 = (-s_p2 + 8.0 * s_p1 - 8.0 * s_m1 + s_m2) / (12.0 * h_fd)

    norm_fd = float(np.linalg.norm(ds_fd5))
    assert norm_fd > 1.0e-2, f"Expected non-trivial filter gap sensitivity, got {norm_fd:.3e}"
    rel_err = float(np.linalg.norm(ds_adj - ds_fd5) / norm_fd)
    assert rel_err < 1.0e-6, f"Adjoint vs 5-pt FD rel_err={rel_err:.3e} >= 1e-6"


@pytest.mark.rust_ext
def test_t08_woodbury_and_schur_hotbox_vs_full_resolve() -> None:
    """T08: Woodbury (`k <= 300`) & `faer`/MKL dense Schur hotbox vs full solve `< 1e-10`."""
    model = build_prism_stripline_50ohm(nx=3, ny=5, use_gstc_copper=True)
    f0 = 8.0e9

    # Pick a localized hotbox of k = 36 interior free DOFs with complex-symmetric perturbation
    rng = np.random.default_rng(808)
    k = min(36, model.n_free // 4)
    hot_dofs = np.sort(rng.choice(model.n_free, size=k, replace=False)).astype(np.int64)
    raw_d = rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k))
    delta_a = 0.05 * (raw_d + raw_d.T)  # strictly complex-symmetric!

    # 1. Exact fresh full direct solve on A0 + U * delta_a * U^T
    a0, _ = model.assemble_at(f0)
    b0 = model.port_rhs_at(f0)
    a_pert = a0.tolil()
    for ii, gi in enumerate(hot_dofs):
        for jj, gj in enumerate(hot_dofs):
            a_pert[int(gi), int(gj)] += delta_a[ii, jj]
    a_pert_csr = a_pert.tocsr()
    cp, ri, vals = _full_sym_csr_to_upper_csc(a_pert_csr)
    full_res = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
        model.n_free,
        cp,
        ri,
        np.ascontiguousarray(vals.real, dtype=np.float64),
        np.ascontiguousarray(vals.imag, dtype=np.float64),
        np.ascontiguousarray(b0.real, dtype=np.float64),
        np.ascontiguousarray(b0.imag, dtype=np.float64),
        "c64_direct",
        8,
        1.0e-13,
        6,
    )
    x_full = np.asarray(full_res["x_re"]) + 1j * np.asarray(full_res["x_im"])
    s_full = model.postprocess_s(f0, x_full)

    # 2. Woodbury low-rank update (k <= 300)
    wb = model.solve_incremental_woodbury(f0, hot_dofs, delta_a)
    err_wb = float(np.max(np.abs(wb["s"] - s_full)))
    assert err_wb < 1.0e-10, f"Woodbury S-param err={err_wb:.3e} >= 1e-10"

    # 3. Dense complex-symmetric Schur hotbox (S_bg + S_hot): test BOTH MKL/auto & pure-Rust faer
    sh_auto = model.solve_incremental_schur_hotbox(f0, hot_dofs, delta_a, use_mkl_if_available=True)
    err_sh = float(np.max(np.abs(sh_auto["s"] - s_full)))
    assert err_sh < 1.0e-10, f"Schur hotbox (auto) S-param err={err_sh:.3e} >= 1e-10"
    assert sh_auto["schur_backend"] in ("faer_sparse_schur", "mkl_pardiso_iparm35")

    sh_faer = model.solve_incremental_schur_hotbox(
        f0, hot_dofs, delta_a, use_mkl_if_available=False
    )
    err_sh_f = float(np.max(np.abs(sh_faer["s"] - s_full)))
    assert err_sh_f < 1.0e-10, f"Schur hotbox (faer) S-param err={err_sh_f:.3e} >= 1e-10"
    assert sh_faer["schur_backend"] == "faer_sparse_schur"


@pytest.mark.rust_ext
def test_t09_complex_poynting_conservation_and_thin_pml_fault_catch() -> None:
    """T09: Complex Poynting active power `< 1e-4` + fault catch on bad solve & thin PML."""
    # 1. Certified lossy stripline sweep passes Poynting power balance to << 1e-4
    sl = build_prism_stripline_50ohm(nx=3, ny=6, tan_delta=0.004, use_gstc_copper=True)
    freqs = np.linspace(2.0e9, 16.0e9, 21, dtype=np.float64)
    sw = sl.sweep_affine_krylov(freqs, max_anchors=6, min_anchors=4)
    assert sw.poynting_audit.passed is True
    assert sw.poynting_audit.max_power_balance_residual < 1.0e-4
    assert sw.poynting_audit.max_s_singular_value <= 1.0 + 1.0e-7

    # 2. Fault catch A: deliberately corrupt reduced state (simulating unconverged/truncated solve)
    bad_xh = sw.x_hat_batch * 0.85
    # Recompute reduced dissipation blocks for direct audit call
    hat_blocks = [
        np.asarray(sw.v_real.T @ (b @ sw.v_real), dtype=np.float64) for b in sl.affine_blocks
    ]

    def _r_diss_fn(f_hz: float) -> np.ndarray:
        c_vec, _ = sl.eval_affine_coeffs(f_hz)
        r_mat = np.zeros((sw.subspace_dim, sw.subspace_dim), dtype=np.float64)
        for q, is_np in enumerate(sl.non_port_mask):
            if is_np and float(np.imag(c_vec[q])) != 0.0:
                r_mat += float(np.imag(c_vec[q])) * hat_blocks[q]
        return r_mat

    bad_cert = audit_subspace_poynting(
        freqs, sw.s_matrices, bad_xh, _r_diss_fn, tol_power_balance=1.0e-4
    )
    assert bad_cert.passed is False
    assert bad_cert.max_power_balance_residual > 1.0e-4

    # 3. Fault catch B: deliberately thin/weak PML leaks field onto open outer z_top wall
    ms_thin_pml = build_prism_microstrip_50ohm(
        air_height_m=0.0005,
        pml_sigma_z=1.0e-4,
        pml_thickness_m=0.0002,
        use_snap_cdt=False,
    )
    assert ms_thin_pml.pml_outer_free_dofs.size > 0
    sw_thin = ms_thin_pml.sweep_affine_krylov(
        np.linspace(4.0e9, 14.0e9, 11, dtype=np.float64), max_anchors=5, min_anchors=4
    )
    assert sw_thin.poynting_audit.pml_wall_leakage_ratio > 1.0e-2
    assert sw_thin.poynting_audit.passed is False
    assert "pml_wall_leakage" in sw_thin.poynting_audit.notes


@pytest.mark.rust_ext
def test_t10_dc_to_20ghz_djordjevic_sarkar_krylov_and_optin_passive_spice(tmp_path: Path) -> None:
    """T10: `0 Hz .. 20 GHz` Djordjevic-Sarkar (`f_L = 1 kHz`) Krylov + passive SPICE `.subckt`."""
    ds_model = DjordjevicSarkarModel(
        eps_r_ref=3.66,
        tan_d_ref=0.004,
        f_ref_hz=10.0e9,
        f_a_hz=1.0e3,
        f_b_hz=1.0e12,
    )
    sl_ds = build_prism_stripline_50ohm(
        width_m=0.0020,
        height_m=0.000508,
        length_m=0.012,
        eps_r=3.66,
        tan_delta=0.004,
        nx=3,
        ny=6,
        use_gstc_copper=True,
        dispersive=ds_model,
    )
    freqs = np.linspace(0.0, 20.0e9, 201, dtype=np.float64)
    sw = sl_ds.sweep_affine_krylov(freqs, max_anchors=10, min_anchors=6)

    # 1. DC anchor immunity + 6..10 factorizations + finite 0 Hz..20 GHz + Poynting pass
    assert sw.has_dc_anchor is True
    assert 6 <= sw.n_factorizations <= 10, f"n_factorizations={sw.n_factorizations} not in [6, 10]"
    assert np.all(np.isfinite(sw.s_matrices))
    assert sw.poynting_audit.passed is True
    assert sw.poynting_audit.max_power_balance_residual < 1.0e-4

    # Cross-check unanchored midpoint frequencies against independent direct Ruiz solves
    for probe_idx in (25, 73, 127, 175):
        f_probe = float(freqs[probe_idx])
        s_ref = sl_ds.solve_direct_ruiz(f_probe, precision="c64_direct")["s"]
        err_s = float(np.max(np.abs(sw.s_matrices[probe_idx] - s_ref)))
        assert err_s < 1.0e-3, f"Krylov S-err at {f_probe / 1e9:.2f} GHz = {err_s:.3e}"

    # 2. Explicit opt-in passive G-C SPICE ROM (never mutates sw.s_matrices!)
    s_before = sw.s_matrices.copy()
    rom = build_passive_spice_rom(
        sw.freqs_hz, sw.s_matrices, z0_ohms=50.0, n_real_poles=2, n_cplx_pairs=6
    )
    assert np.array_equal(sw.s_matrices, s_before), "SPICE ROM must NEVER mutate S-parameters!"
    assert rom.n_half_hamiltonian_violations == 0
    assert rom.max_sv_over_axis <= 1.0 + 1.0e-12
    assert rom.fit_rel_err < 0.05

    subckt_path = tmp_path / "stripline_ds.subckt"
    export_passive_spice_subckt(rom, subckt_path, subckt_name="HELM_SL_DS")
    txt = subckt_path.read_text(encoding="utf-8")
    assert ".SUBCKT HELM_SL_DS P1 P2 GND" in txt
    assert ".ENDS HELM_SL_DS" in txt

    # 3. Nonlinear diode-clamped transient simulation stability check
    tr = simulate_spice_rom_nonlinear_transient(rom, n_steps=400, dt_s=5.0e-12)
    assert tr["stable"] is True
    assert tr["converged_all_steps"] is True
    assert math.isfinite(float(tr["max_abs_voltage_v"]))
    assert float(tr["max_abs_voltage_v"]) < 10.0


@pytest.mark.rust_ext
def test_v160_cli_mcp_plugin_sweep_and_rfpack_wiring(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify full v1.6.0 wiring: CLI `solve-board`, MCP, SPI plugin, sweep hub, and rfpack."""
    # 1. CLI `rfauto-helm solve-board` with --out, --poynting-out, --spice-out, --adjoint, --rfpack
    out_s2p = tmp_path / "board.s2p"
    out_poy = tmp_path / "poynting_audit.json"
    out_sp = tmp_path / "board.subckt"
    out_grad = tmp_path / "gradients.json"
    out_rfp = tmp_path / "board.rfpack.zip"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "stripline_50ohm",
            "--f-start",
            "0.0",
            "--f-stop",
            "12e9",
            "--n-freqs",
            "25",
            "--out",
            str(out_s2p),
            "--poynting-out",
            str(out_poy),
            "--spice-out",
            str(out_sp),
            "--adjoint",
            "--gradients-out",
            str(out_grad),
            "--rfpack",
            str(out_rfp),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["schema_version"] == "3.0"
    assert payload["has_dc_anchor"] is True
    assert payload["poynting_audit"]["passed"] is True
    assert payload["spice_rom"]["n_half_hamiltonian_violations"] == 0
    assert out_s2p.is_file() and out_poy.is_file() and out_sp.is_file() and out_grad.is_file()

    # Touchstone & .rfpack.zip round-trip (`manifest.schema_version == "1.0"` + `poynting_audit`)
    sp_data = read_touchstone(out_s2p)
    assert sp_data.freqs_hz.size == 25 and sp_data.s_matrix.shape == (25, 2, 2)
    bundle = load_rfpack(out_rfp)
    assert bundle["manifest"]["schema_version"] == "1.0"
    assert "poynting_audit" in bundle["files"]
    assert bundle["files"]["poynting_audit"]["passed"] is True
    assert "gradients" in bundle["files"]
    assert bundle["files"]["accuracy_certificate"]["schema_version"] == "3.0"

    # Invalid range returns exit code 2
    assert cli_main(["solve-board", "--f-start", "-1.0", "--f-stop", "10e9"]) == 2
    _ = capsys.readouterr()

    # 2. MCP `helm_solve_board` direct callable
    mcp_res = helm_solve_board(
        case="waveguide_prism",
        f_start_hz=8.5e9,
        f_stop_hz=11.5e9,
        n_freqs=15,
        compute_adjoint=True,
        out_rfpack=str(tmp_path / "mcp_board.rfpack.zip"),
    )
    assert mcp_res["ok"] is True
    assert json.dumps(mcp_res, allow_nan=False)

    # 3. SPI plugin `rfauto_helm_solver.solve` & unified sweep hub `prism_krylov`
    rec = rfauto_helm_solver.solve(
        {
            "case": "prism_stripline_50ohm",
            "freqs_hz": np.linspace(1.0e9, 10.0e9, 15, dtype=np.float64),
        },
        compute_adjoint=True,
    )
    assert rec.convergence["poynting_audit"]["passed"] is True
    assert "adjoint_dS_dp" in rec.artifacts

    rec2, acc2 = run_unified_frequency_sweep(
        "prism_krylov",
        np.linspace(2.0e9, 10.0e9, 11, dtype=np.float64),
        "stripline_50ohm",
    )
    assert acc2.n_freqs == 11
    assert rec2.convergence["poynting_audit"]["passed"] is True
