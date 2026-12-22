"""Gate T-32: 3D resonant FEM accuracy, E_sweep signoff parity, and contract checks."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.fem.waveguide_3d_ports import (
    Waveguide3DPortSystem,
    build_wr90_dielectric_slab_3d_fem,
    build_wr90_iris_filter_3d_fem,
    build_wr90_waveguide_3d_fem,
    wr90_dielectric_slab_analytical,
    wr90_te10_matched_analytical,
    wr90_te10_modal_analytical,
)
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _direct_solve_3d(sys_obj: Waveguide3DPortSystem, freqs_hz: np.ndarray) -> np.ndarray:
    """Solve `sys_obj` directly in FP64 at every requested frequency."""
    S_dir = np.zeros((freqs_hz.size, 2, 2), dtype=np.complex128)
    use_mkl = MKLPardisoBackend.is_available()
    for i, fh in enumerate(freqs_hz):
        A = sys_obj.assemble(float(fh))
        if use_mkl:
            bk = MKLPardisoBackend()
            try:
                bk.factorize(A, is_complex_symmetric=True, precision="complex128")
                X = bk.solve(np.asfortranarray(sys_obj.B))
            finally:
                bk.close()
        else:
            X = spla.spsolve(A.tocsc(), sys_obj.B)
            if X.ndim == 1:
                X = X[:, np.newaxis]
        S_dir[i] = sys_obj.s_postprocess(float(fh), sys_obj.B.T @ X)
    return S_dir


def _check_contract_clean(freqs_hz: np.ndarray, S: np.ndarray, source: str) -> None:
    try:
        from rfauto_contract.plugins.rfauto import network_from_rfauto
        from rfauto_contract.services.diagnosis import diagnose_network
    except ImportError:
        return
    from rfauto_helm.spi import SParamData

    sp = SParamData(freqs_hz=freqs_hz, s_matrix=S, port_z=np.array([50.0, 50.0]), source=source)
    net, mask = network_from_rfauto(sp)
    rep = diagnose_network(net, origin="em_simulation", measured_mask=mask)
    assert rep.forensics_clean, f"rfauto-contract forensics failed for {source}: {rep}"


def test_t32a_wr90_matched_analytical_and_fem() -> None:
    """T-32a: Matched WR-90 analytical helper bugfix and 3D p=2 FEM accuracy."""
    freqs = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    s_modal = wr90_te10_modal_analytical(freqs, 0.040, z_ref_ohm=None)
    s_match = wr90_te10_matched_analytical(freqs, 0.040)
    assert np.allclose(s_modal, s_match, atol=1e-14, rtol=0.0)
    assert float(np.max(np.abs(s_modal[:, 0, 0]))) < 1e-14
    assert float(np.max(np.abs(np.abs(s_modal[:, 1, 0]) - 1.0))) < 1e-14

    wg = build_wr90_waveguide_3d_fem(nx=6, ny=2, nz=10, order=2, z_ref_ohm=None)
    rec, _ = run_frequency_sweep(
        freqs,
        wg.assemble,
        wg.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=wg.semi_affine_components,
        coeff_fn=wg.coeff_fn,
        s_postprocess_fn=wg.s_postprocess,
        s_error_scale_fn=wg.s_error_scale,
    )
    err = float(np.max(np.abs(rec.s_params.s_matrix - s_match)))
    assert err < 1e-3, f"Matched WR-90 3D FEM max|dS|={err:.3e}"


def test_t32b_wr90_dielectric_slab_accuracy_and_esweep() -> None:
    """T-32b: Graded 3D WR-90 alumina slab matches exact ABCD and direct FP64 sweep."""
    freqs = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    s_gold = wr90_dielectric_slab_analytical(freqs)
    slab = build_wr90_dielectric_slab_3d_fem(nx=6, ny=4, nz_air=6, nz_slab=8, order=2)

    rec_hi, _ = run_frequency_sweep(
        freqs,
        slab.assemble,
        slab.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    S_hi = rec_hi.s_params.s_matrix
    err_phys = float(np.max(np.abs(S_hi - s_gold)))
    assert err_phys < 8e-3, f"Slab physical max|dS|={err_phys:.3e}"

    S_dir = _direct_solve_3d(slab, freqs)
    e_sweep_hi = float(np.max(np.abs(S_hi - S_dir)))
    assert e_sweep_hi < 1e-6, f"Slab high_accuracy E_sweep={e_sweep_hi:.3e}"

    rec_bal, _ = run_frequency_sweep(
        freqs,
        slab.assemble,
        slab.B,
        config=SolverConfig(),
        semi_affine_components=slab.semi_affine_components,
        coeff_fn=slab.coeff_fn,
        s_postprocess_fn=slab.s_postprocess,
        s_error_scale_fn=slab.s_error_scale,
    )
    e_sweep_bal = float(np.max(np.abs(rec_bal.s_params.s_matrix - S_dir)))
    assert e_sweep_bal < 1e-4, f"Slab balanced E_sweep={e_sweep_bal:.3e}"
    _check_contract_clean(freqs, S_hi, "wr90_dielectric_slab_3d")


def test_t32c_wr90_iris_filter_physics_and_esweep() -> None:
    """T-32c: Corner-graded 3D WR-90 inductive-iris filter resonance, passivity, and E_sweep."""
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    iris = build_wr90_iris_filter_3d_fem(
        nx_iris=3, nx_ap=4, ny=2, nz_feed=4, nz_iris=2, nz_cav=6, order=2
    )
    rec, _ = run_frequency_sweep(
        freqs,
        iris.assemble,
        iris.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=iris.semi_affine_components,
        coeff_fn=iris.coeff_fn,
        s_postprocess_fn=iris.s_postprocess,
        s_error_scale_fn=iris.s_error_scale,
    )
    S = rec.s_params.s_matrix
    sub_idx = np.linspace(0, freqs.size - 1, 11, dtype=int)
    S_dir = _direct_solve_3d(iris, freqs[sub_idx])
    e_sweep = float(np.max(np.abs(S[sub_idx] - S_dir)))
    assert e_sweep < 1e-4, f"Iris filter E_sweep={e_sweep:.3e}"

    max_sigma = float(np.max(np.linalg.svd(S, compute_uv=False)))
    assert max_sigma <= 1.0 + 1e-5, f"Iris filter passivity violated: max_sigma={max_sigma}"
    recip_err = float(np.max(np.abs(S[:, 1, 0] - S[:, 0, 1])))
    assert recip_err < 1e-12, f"Iris filter reciprocity violated: {recip_err:.3e}"

    s21_mag = np.abs(S[:, 1, 0])
    s11_mag = np.abs(S[:, 0, 0])
    ipk = int(np.argmax(s21_mag))
    f0_ghz = float(freqs[ipk] / 1e9)
    assert 9.8 <= f0_ghz <= 10.3, f"Unexpected iris resonance f0={f0_ghz:.4f} GHz"
    assert 20.0 * np.log10(max(float(s21_mag[ipk]), 1e-15)) > -0.2
    assert 20.0 * np.log10(max(float(np.min(s11_mag)), 1e-15)) < -15.0
    assert 20.0 * np.log10(max(float(s21_mag[0]), 1e-15)) < -20.0
    _check_contract_clean(freqs, S, "wr90_iris_filter_3d")


def test_t32d_high_accuracy_preset_signoff() -> None:
    """T-32d: SolverConfig.high_accuracy() delivers <= -120 dB sweep error on 2.5D high-Q cavity."""
    sys_c = build_high_q_iris_cavity_2p5d(nz=60, nx=30)
    freqs = np.linspace(8.2e9, 12.4e9, 31, dtype=np.float64)
    rec, _ = run_frequency_sweep(
        freqs,
        sys_c.assemble,
        sys_c.B,
        config=SolverConfig.high_accuracy(),
        semi_affine_components=(sys_c.K, sys_c.M),
        coeff_fn=sys_c.coeff_fn,
        symmetry_perms_signs=sys_c.symmetry_pair,
        s_postprocess_fn=sys_c.s_postprocess,
        s_error_scale_fn=sys_c.s_error_scale,
    )
    S_fast = rec.s_params.s_matrix
    S_dir = np.zeros_like(S_fast)
    use_mkl = MKLPardisoBackend.is_available()
    for i, fh in enumerate(freqs):
        A = sys_c.assemble(float(fh))
        if use_mkl:
            bk = MKLPardisoBackend()
            try:
                bk.factorize(A, is_complex_symmetric=True, precision="complex128")
                X = bk.solve(np.asfortranarray(sys_c.B))
            finally:
                bk.close()
        else:
            X = spla.spsolve(sparse.csc_matrix(A), sys_c.B)
        S_dir[i] = sys_c.s_postprocess(float(fh), sys_c.B.T @ X)
    e_sweep = float(np.max(np.abs(S_fast - S_dir)))
    assert e_sweep < 1e-6, f"high_accuracy 2.5D cavity E_sweep={e_sweep:.3e}"
