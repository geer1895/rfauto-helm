"""Regression tests for v2.6.0: FE-BI BorderedSchur & bounded LRU, RWG CMA, analytic curved
p=2 cylinders, 128-port Krylov/TIMOR & Twiss-Bosma noise + LNA d(NF)/dp, Doherty/Balanced PA
Load-Pull + cyclostationary PTV HB noise, plugin mode='hb', and declarative 3D adjoint_modes.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.curved_tet_p2 import (
    AnalyticCylinderSpec,
    curve_p2_mesh_analytic_cylinders,
)
from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, resolve_3d_adjoint_modes
from rfauto_helm.fem.prism_board_solver import (
    PrismLayerSpec,
    build_prism_microstrip_50ohm,
)
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec, RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    ViaCyl,
    build_layout_3d_system,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.radiation.cma_rwg import (
    extract_cma_conductor_surface_from_mesh,
    run_rwg_cma_sweep,
)
from rfauto_helm.radiation.febi_aca import FEBIBoundaryCoupler
from rfauto_helm.signoff.thermal_noise import (
    K_BOLTZMANN_J_PER_K,
    compute_cascaded_lna_noise_figure,
    compute_twiss_bosma_noise_correlation,
)
from rfauto_helm.solver.affine_rational_krylov import (
    _tangential_compress_svd,
    run_affine_rational_krylov_sweep,
)
from rfauto_helm.solver.piecewise_hb import (
    build_single_tone_grid,
    compute_hb_cyclostationary_noise,
    run_hb_case,
    run_hb_load_pull,
)


def _make_rect_plate_mesh(
    lx: float = 0.030, ly: float = 0.015, nx: int = 4, ny: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Build flat rectangular PEC plate mesh in z=0 plane for fast RWG CMA verification."""
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    verts = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            v00 = j * (nx + 1) + i
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            tris.append([v00, v10, v11])
            tris.append([v00, v11, v01])
    return verts, np.asarray(tris, dtype=np.int64)


# ---------------------------------------------------------------------------
# A2: FE-BI bounded LRU, _R12_dense threshold fix & MKLPardisoBorderedSchur
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_febi_bounded_lru_and_bordered_schur_parity() -> None:
    assert __version__ == "2.10.0"
    spec = RectPatchAntennaSpec(enclosure_kind="febi", n_patch_x=2, n_patch_y=2)
    sys_em, _mesh = build_rf_system_from_spec(spec, mode_freq_hz=3.5e9)
    cplr: FEBIBoundaryCoupler = sys_em.febi_coupler
    assert cplr.max_cached_freqs == 2
    assert cplr.b_p1_dofs.size <= 4000
    assert cplr._R12_dense is not None

    # Verify sparse W = U M_11 shape & exact match vs dense U @ M_11 column check
    w_m11 = cplr.build_sparse_W_m11()
    assert w_m11.shape == (cplr.n_aug, cplr.b_p1_dofs.size)
    rng = np.random.default_rng(2602)
    v_probe = rng.standard_normal(cplr.b_p1_dofs.size) + 1j * rng.standard_normal(
        cplr.b_p1_dofs.size
    )
    lhs = w_m11 @ v_probe
    rhs = cplr.apply_U(cplr._M11 @ v_probe)
    assert np.linalg.norm(lhs - rhs) / max(np.linalg.norm(rhs), 1e-30) < 1e-13

    # Bounded LRU eviction check (insert 3 distinct frequencies -> cap stays at 2)
    cplr.clear_caches()
    cplr.get_y11(3.4e9)
    cplr.get_y11(3.5e9)
    cplr.get_y11(3.6e9)
    assert len(cplr._y11_cache) <= 2
    assert len(cplr._op_cache) <= 2

    # Fast-path apply_delta_y11 matches dense cached value exactly
    dy_fast = cplr.apply_delta_y11(3.6e9, v_probe)
    dy_ref = cplr.get_delta_y11_dense(3.6e9) @ v_probe
    assert np.linalg.norm(dy_fast - dy_ref) / max(np.linalg.norm(dy_ref), 1e-30) < 1e-13

    # Verify solve_febi_at_freq uses MKLPardisoBorderedSchur when MKL is available
    _x, s_sol, info = sys_em.solve_febi_at_freq(3.5e9, tol=1e-10, maxiter=80)
    assert info["max_rel_res"] < 1e-9
    assert s_sol.shape == (1, 1)
    if MKLPardisoBackend.is_available():
        assert info["anchor_method"] == "mkl_pardiso_bordered_schur"


# ---------------------------------------------------------------------------
# A3: RES-03 RWG Characteristic Mode Analysis + CLI --cma + rfpack
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_rwg_cma_sweep_orthogonality_and_cli(tmp_path: Path) -> None:
    verts, tris = _make_rect_plate_mesh(lx=0.030, ly=0.015, nx=4, ny=2)
    freqs = np.linspace(3.5e9, 6.0e9, 6, dtype=np.float64)
    cma = run_rwg_cma_sweep(verts, tris, freqs, n_modes=3, compute_farfield=True)
    assert cma["n_modes"] == 3
    assert cma["power_orthogonality_max_err"] < 1e-9
    assert cma["efie_symmetry_max_err"] < 1e-10
    assert cma["farfield_orthogonality_max_err"] < 0.05
    assert len(cma["modal_farfields"]) == 3
    assert len(cma["eigenvalues_lambda"]) == 6
    assert cma["resonant_freq_hz"][0] is not None
    assert 3.5e9 <= float(cma["resonant_freq_hz"][0]) <= 6.0e9

    # Closed outer waveguide walls alone must raise clear ValueError with remediation hint
    bad_mesh = {
        "vertices": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        "tris": np.array([[0, 1, 2]], dtype=np.int64),
        "tri_tags": np.array([10], dtype=np.int64),
        "surface_names": {10: "pec_walls"},
    }
    with pytest.raises(ValueError, match="Remediation"):
        extract_cma_conductor_surface_from_mesh(bad_mesh)

    # CLI solve-geom --cma + --cma-out + --rfpack includes cma_report.json
    patch_spec = tmp_path / "patch_spec.json"
    patch_spec.write_text(
        json.dumps({"n_patch_x": 2, "n_patch_y": 2, "n_air_xy": 1, "n_air_top": 1}),
        encoding="utf-8",
    )
    cma_json = tmp_path / "patch_cma.json"
    rfpack_zip = tmp_path / "patch_cma.rfpack.zip"
    rc = cli_main(
        [
            "solve-geom",
            "--archetype",
            "patch_antenna",
            "--spec",
            str(patch_spec),
            "--f-start",
            "8e9",
            "--f-stop",
            "11e9",
            "--n-freqs",
            "3",
            "--cma",
            "2",
            "--cma-out",
            str(cma_json),
            "--rfpack",
            str(rfpack_zip),
            "--json",
        ]
    )
    assert rc == 0
    assert cma_json.exists()
    loaded = json.loads(cma_json.read_text(encoding="utf-8"))
    assert loaded["n_modes"] == 2
    assert loaded["power_orthogonality_max_err"] < 1e-8
    with zipfile.ZipFile(rfpack_zip, "r") as zf:
        assert any("cma_report" in name for name in zf.namelist())


# ---------------------------------------------------------------------------
# A4: N03/RES-09 Analytic Curved p=2 Cylindrical Vias & Coax
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_analytic_curved_p2_coax_and_via_layout(tmp_path: Path) -> None:
    coax_spec = CoaxOGridSpec(
        r_inner_m=0.0005,
        r_outer_m=0.001675,
        length_m=0.006,
        eps_r=2.1,
        n_radial=2,
        n_theta_per_quad=3,
        n_z=2,
    )
    sys_lin, mesh_lin = build_rf_system_from_spec(coax_spec, mode_freq_hz=10e9, curved_p2=False)
    sys_crv, mesh_crv = build_rf_system_from_spec(coax_spec, mode_freq_hz=10e9, curved_p2=True)
    assert "curved_p2_stats" in mesh_crv
    st = mesh_crv["curved_p2_stats"]
    assert st["enabled"] is True
    assert st["n_inverted"] == 0
    assert st["all_keast_positive"] is True
    assert st["min_keast_det_ratio"] >= 0.25 - 1e-6
    assert st["n_curved_midedges"] > 0
    assert sys_crv.n_free_dofs == sys_lin.n_free_dofs
    assert "verts10" in mesh_crv and "tets10" in mesh_crv
    assert "verts10" not in mesh_lin

    # Direct diameter-chord skip check on synthetic cylinder spec
    cyl = AnalyticCylinderSpec(
        center=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        radius_m=1.0,
    )
    mesh_chord = {
        "vertices": np.array(
            [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ),
        "tets": np.array([[0, 1, 2, 3]], dtype=np.int64),
        "tris": np.array([[0, 1, 2]], dtype=np.int64),
        "tri_tags": np.array([15], dtype=np.int64),
    }
    st_ch = curve_p2_mesh_analytic_cylinders(mesh_chord, [cyl])
    assert st_ch["n_skipped_diameter_chords"] >= 1
    assert st_ch["n_inverted"] == 0

    # Layout IR with cylindrical via -> curved_p2=True
    ir = LayoutDesignIR(
        name="v260_via_curved",
        x_span_m=0.008,
        z_span_m=0.010,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.5, tag=2),
            StackupLayer(name="air", y_bot_m=0.0005, y_top_m=0.003, eps_r=1.0, tag=1),
        ],
        traces=[
            TraceRect(
                name="t1", x_min_m=0.0034, x_max_m=0.0046, z_min_m=0.0, z_max_m=0.010, y_m=0.0005
            )
        ],
        vias=[
            ViaCyl(
                name="v1", x_m=0.004, z_m=0.005, y_bot_m=0.0, y_top_m=0.0005, radius_m=0.00025
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1, name="P1", signal_net="S", ref_gnd_net="G",
                signal_xz_m=(0.004, 0.0), ref_gnd_xz_m=(0.004, 0.0), y_m=0.0005,
            ),
            AutoPortSpec(
                port_id=2, name="P2", signal_net="S", ref_gnd_net="G",
                signal_xz_m=(0.004, 0.010), ref_gnd_xz_m=(0.004, 0.010), y_m=0.0005,
            ),
        ],
    )
    _sys_v, mesh_v = build_layout_3d_system(
        ir, nx=4, nz=4, mode_freq_hz=5e9, curved_p2=True
    )
    assert mesh_v["curved_p2_stats"]["enabled"] is True
    assert mesh_v["curved_p2_stats"]["n_inverted"] == 0

    # CLI mesh-gen --curved-p2 check
    coax_spec_path = tmp_path / "coax_spec.json"
    coax_spec_path.write_text(
        json.dumps({"n_radial": 2, "n_theta_per_quad": 3, "n_z": 2}),
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "mesh-gen",
            "--archetype",
            "coax_ogrid",
            "--spec",
            str(coax_spec_path),
            "--curved-p2",
            "--json",
        ]
    )
    assert rc == 0


# ---------------------------------------------------------------------------
# A5: N13 Multi-port Krylov/TIMOR & N17 Twiss-Bosma Noise + LNA d(NF)/dp
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_timor_tangential_and_twiss_bosma_lna_noise(tmp_path: Path) -> None:
    # Deterministic SVD tangential compression check (zero randomness, RC-08 compliant)
    rng = np.random.default_rng(2605)
    m_snap = rng.standard_normal((80, 12)) + 1j * rng.standard_normal((80, 12))
    c1 = _tangential_compress_svd(m_snap, max_dirs=5)
    c2 = _tangential_compress_svd(m_snap, max_dirs=5)
    assert c1.shape == (80, 5)
    assert np.array_equal(c1, c2)

    # Multi-port (12-port) diagonal affine rational Krylov sweep triggering tangential path
    n_p = 12
    n_dof = 24
    k_blk = sparse.diags(np.linspace(1.0, 4.0, n_dof), format="csr")
    m_blk = sparse.eye(n_dof, format="csr")
    p_blk = sparse.eye(n_dof, format="csr")
    b_rhs = np.eye(n_dof, n_p, dtype=np.complex128)
    freqs = np.linspace(1e9, 5e9, 9)

    def _cf(f_hz: float) -> tuple[np.ndarray, np.ndarray]:
        w = 2.0 * math.pi * f_hz / 1e9
        c = np.array([1.0, -0.05 * w * w, 0.2j * w], dtype=np.complex128)
        dc = np.array([0.0, -0.1 * w, 0.2j], dtype=np.complex128) * (2.0 * math.pi / 1e9)
        return c, dc

    res_k = run_affine_rational_krylov_sweep(
        freqs,
        [k_blk, m_blk, p_blk],
        _cf,
        [True, True, False],
        lambda _f: b_rhs,
        lambda _f, x: np.eye(n_p, dtype=np.complex128) - 2.0 * (b_rhs.T @ x),
        max_anchors=6,
        min_anchors=3,
        tangential_ports_threshold=8,
        max_tangential_dirs=6,
    )
    assert res_k.s_matrices.shape == (9, 12, 12)
    assert np.all(np.isfinite(res_k.s_matrices))

    # PrismLayerSpec temp_k field & Twiss-Bosma isothermal match k_B T0 (I - S S^H)
    ly = PrismLayerSpec(z_bot_m=0.0, z_top_m=0.0005, eps_r=3.5, tan_delta=0.01, temp_k=320.0)
    assert ly.temp_k == 320.0
    m_ms = build_prism_microstrip_50ohm(board_width_m=0.006, length_m=0.008)
    assert len(m_ms.block_temps_k) == len(m_ms.affine_blocks)

    freqs_n = np.array([2e9, 5e9, 10e9], dtype=np.float64)
    s_lossy = np.array(
        [
            [[0.05, 0.85 * np.exp(-0.4j)], [0.85 * np.exp(-0.4j), 0.05]],
            [[0.08, 0.80 * np.exp(-1.0j)], [0.80 * np.exp(-1.0j), 0.08]],
            [[0.12, 0.72 * np.exp(-2.0j)], [0.72 * np.exp(-2.0j), 0.12]],
        ],
        dtype=np.complex128,
    )
    t0 = 290.0
    tb_iso = compute_twiss_bosma_noise_correlation(freqs_n, s_lossy, t0_k=t0)
    assert tb_iso["is_psd"] is True
    for fi in range(freqs_n.size):
        ref = K_BOLTZMANN_J_PER_K * t0 * (np.eye(2) - s_lossy[fi] @ s_lossy[fi].conj().T)
        assert np.allclose(tb_iso["cs_w_per_hz"][fi], ref, rtol=1e-13, atol=1e-30)

    # Regional non-isothermal Twiss-Bosma: non-reciprocal guard (Iron Rule 1)
    with pytest.raises(ValueError, match="Non-reciprocal"):
        compute_twiss_bosma_noise_correlation(
            freqs_n,
            s_lossy,
            x_hat_batch=np.ones((3, 2, 2), dtype=np.complex128),
            a_hat_blocks=[np.array([[1.0, 2.0], [0.0, 1.0]])],
            coeff_fn=lambda _f: np.array([1.0j]),
            non_port_mask=[True],
            block_temps_k=[350.0],
        )

    # Cascaded LNA NF + exact analytical d(NF_dB)/dp verified against central FD
    active = {"nf_min_db": 0.9, "rn_ohm": 18.0, "gamma_opt": 0.28 + 0.12j, "z0_ohm": 50.0}
    ds = np.zeros_like(s_lossy)
    ds[:, 1, 0] = 0.04 - 0.02j
    ds[:, 1, 1] = -0.05 + 0.03j
    dcs = np.zeros_like(tb_iso["cs_w_per_hz"])
    for fi in range(freqs_n.size):
        sk = s_lossy[fi]
        dsk = ds[fi]
        dcs[fi] = -K_BOLTZMANN_J_PER_K * t0 * (dsk @ sk.conj().T + sk @ dsk.conj().T)
    nf_ana = compute_cascaded_lna_noise_figure(
        freqs_n, s_lossy, tb_iso["cs_w_per_hz"], active, ds_mn_dp=ds, dcs_mn_dp=dcs, t0_k=t0
    )
    h = 1e-6
    sp = s_lossy + h * ds
    sm = s_lossy - h * ds
    csp = compute_twiss_bosma_noise_correlation(freqs_n, sp, t0_k=t0)["cs_w_per_hz"]
    csm = compute_twiss_bosma_noise_correlation(freqs_n, sm, t0_k=t0)["cs_w_per_hz"]
    nfp = compute_cascaded_lna_noise_figure(freqs_n, sp, csp, active, t0_k=t0)["nf_db"]
    nfm = compute_cascaded_lna_noise_figure(freqs_n, sm, csm, active, t0_k=t0)["nf_db"]
    dnf_fd = (np.asarray(nfp) - np.asarray(nfm)) / (2.0 * h)
    assert np.allclose(nf_ana["d_nf_db_dp"], dnf_fd, rtol=1e-6, atol=1e-8)

    # CLI solve-board --noise-out check
    noise_json = tmp_path / "board_noise.json"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "microstrip_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "5",
            "--noise-out",
            str(noise_json),
            "--json",
        ]
    )
    assert rc == 0
    assert noise_json.exists()
    n_doc = json.loads(noise_json.read_text(encoding="utf-8"))
    assert n_doc["is_psd"] is True


# ---------------------------------------------------------------------------
# A6: Doherty / Balanced PA Load-Pull, PTV HB Noise & plugin.py mode='hb'
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_doherty_balanced_pa_load_pull_ptv_noise_and_plugin(tmp_path: Path) -> None:
    for case_nm in ("doherty_pa_match", "balanced_pa_match"):
        hb_out = run_hb_case(case_nm, f0_hz=3.5e9, n_harmonics=3, pin_dbm=8.0)
        assert hb_out["converged"] is True
        assert hb_out["rel_residual"] <= 1e-10
        assert math.isfinite(hb_out["metrics"]["p_out_dbm"])

        lp_out = run_hb_load_pull(
            case_nm,
            f0_hz=3.5e9,
            n_harmonics=3,
            pin_dbm=8.0,
            gamma_max=0.45,
            n_rings=2,
            n_angles=4,
        )
        assert lp_out["all_converged"] is True
        assert lp_out["n_points"] == 9
        assert math.isfinite(lp_out["opt_pae"]["pae_pct"])

    # Cyclostationary PTV HB noise via faer Conj::Yes conjugate-transpose LU reuse
    hemt_out = run_hb_case("hemt_pa_match", f0_hz=3.5e9, n_harmonics=3, pin_dbm=6.0)
    noise_res = compute_hb_cyclostationary_noise(hemt_out, f_ss_hz=[1e5, 1e6], temp_k=290.0)
    assert len(noise_res["nf_ssb_db"]) == 2
    assert all(math.isfinite(x) and x >= 0.0 for x in noise_res["nf_ssb_db"])
    assert all(math.isfinite(x) and x >= 0.0 for x in noise_res["nf_dsb_db"])
    assert all(math.isfinite(x) for x in noise_res["phase_noise_dbc_hz"])

    # CLI solve-hb --case doherty_pa_match --noise-out --rfpack
    hb_noise_json = tmp_path / "hb_noise.json"
    hb_rfpack = tmp_path / "hb.rfpack.zip"
    rc = cli_main(
        [
            "solve-hb",
            "--case",
            "doherty_pa_match",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "8.0",
            "--noise-out",
            str(hb_noise_json),
            "--rfpack",
            str(hb_rfpack),
            "--json",
        ]
    )
    assert rc == 0
    assert hb_noise_json.exists()
    with zipfile.ZipFile(hb_rfpack, "r") as zf:
        assert any("hb_noise" in name for name in zf.namelist())

    # plugin.py mode='hb' & mode='hb_load_pull'
    rec_hb = rfauto_helm_solver.solve(
        {
            "mode": "hb",
            "case": "hemt_pa_match",
            "f0_ghz": 3.5,
            "n_harmonics": 3,
            "pin_dbm": 6.0,
            "compute_noise": True,
            "compute_ndf": True,
            "compute_xparams": True,
            "compute_adjoint": True,
        }
    )
    assert rec_hb.convergence["converged"] is True
    assert "hb_receipt" in rec_hb.artifacts
    assert "hb_noise" in rec_hb.artifacts
    assert "ndf" in rec_hb.artifacts
    assert "xparam_nonlinear" in rec_hb.artifacts
    assert "layout_adjoint_gradients" in rec_hb.artifacts

    rec_lp = rfauto_helm_solver.solve(
        {
            "mode": "hb_load_pull",
            "case": "balanced_pa_match",
            "f0_ghz": 3.5,
            "n_harmonics": 3,
            "pin_dbm": 8.0,
            "gamma_max": 0.4,
            "n_rings": 1,
            "n_angles": 4,
        }
    )
    assert rec_lp.convergence["converged"] is True
    assert "load_pull_receipt" in rec_lp.artifacts

    # In-memory em_s_params + em_adjoint_dS_dp large-signal gradient check
    f_hb, _ = build_single_tone_grid(3.5e9, 3)
    s_thru = np.zeros((f_hb.size, 2, 2), dtype=np.complex128)
    s_thru[:, 0, 1] = 0.95
    s_thru[:, 1, 0] = 0.95
    ds_thru = np.zeros_like(s_thru)
    ds_thru[1:, 0, 1] = 0.05
    ds_thru[1:, 1, 0] = 0.05
    hb_mem = run_hb_case(
        "hemt_pa_match",
        f0_hz=3.5e9,
        n_harmonics=3,
        pin_dbm=6.0,
        compute_adjoint=True,
        em_s_params=(f_hb, s_thru),
        em_adjoint_dS_dp={"mem_param": ds_thru},
        em_z0_ohm=50.0,
    )
    assert "mem_param" in hb_mem["layout_adjoint_gradients"]["d_pout_dbm_dp"]


# ---------------------------------------------------------------------------
# A7: Declarative named 3D shape adjoint spec['adjoint_modes']
# ---------------------------------------------------------------------------


@pytest.mark.rust_ext
def test_v260_declarative_3d_adjoint_modes() -> None:
    ir = LayoutDesignIR(
        name="v260_adj_modes",
        x_span_m=0.010,
        z_span_m=0.010,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.5, tag=2),
            StackupLayer(name="air", y_bot_m=0.0005, y_top_m=0.0035, eps_r=1.0, tag=1),
        ],
        traces=[
            TraceRect(
                name="main_line",
                x_min_m=0.003,
                x_max_m=0.005,
                z_min_m=0.0,
                z_max_m=0.010,
                y_m=0.0005,
            ),
            TraceRect(
                name="locked_line",
                x_min_m=0.007,
                x_max_m=0.0085,
                z_min_m=0.002,
                z_max_m=0.008,
                y_m=0.0005,
            ),
        ],
        vias=[
            ViaCyl(
                name="v_main", x_m=0.004, z_m=0.005, y_bot_m=0.0, y_top_m=0.0005, radius_m=0.0003
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1, name="P1", signal_net="S", ref_gnd_net="G",
                signal_xz_m=(0.004, 0.0), ref_gnd_xz_m=(0.004, 0.0), y_m=0.0005,
            ),
            AutoPortSpec(
                port_id=2, name="P2", signal_net="S", ref_gnd_net="G",
                signal_xz_m=(0.004, 0.010), ref_gnd_xz_m=(0.004, 0.010), y_m=0.0005,
            ),
        ],
    )
    sys_m, mesh_m = build_layout_3d_system(
        ir, copper_thickness_um=0.0, nx=4, nz=4, mode_freq_hz=5e9
    )
    rigid = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh_m, [10, 11, 12, 14, 16])
    modes = resolve_3d_adjoint_modes(
        ir,
        mesh_m,
        sys_m.vertices,
        rigid,
        mode_specs=[
            {"name": "w_main", "kind": "trace_width", "target": "main_line", "si_scale": 1.0},
            {
                "name": "v_shift",
                "kind": "via_translate",
                "target": "v_main",
                "direction": [1, 0, 0],
            },
            {"name": "v_rad", "kind": "via_radius", "target": "v_main"},
        ],
    )
    assert [m[0] for m in modes] == ["w_main", "v_shift", "v_rad"]
    for _nm, d_mk, _disp, _el in modes:
        assert bool(np.any(d_mk))

    # Plugin integration honoring adjoint_modes, objective_grad_s, and adjoint_max_eval_freqs
    rec = rfauto_helm_solver.solve(
        {
            "layout_ir": ir,
            "freqs_hz": np.linspace(4e9, 6e9, 5),
            "nx": 4,
            "nz": 4,
            "copper_thickness_um": 0.0,
            "compute_adjoint": True,
            "objective_grad_s": "s11_l2",
            "adjoint_max_eval_freqs": 2,
            "adjoint_modes": [
                {"name": "w_main", "kind": "trace_width", "target": "main_line", "si_scale": 1.0},
                {"name": "v_rad", "kind": "via_radius", "target": "v_main"},
            ],
        }
    )
    adj = rec.convergence["adjoint"]
    assert adj["supported"] is True
    assert adj["params"] == ["w_main", "v_rad"]
    assert adj["n_eval_freqs"] == 2
    assert "w_main" in rec.artifacts["adjoint_dS_dp"]
    assert "v_rad" in rec.artifacts["adjoint_dS_dp"]
