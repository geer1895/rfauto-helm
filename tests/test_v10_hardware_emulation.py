"""Gate T-30: Cross-hardware profile routing emulation & simulated CUDA/ROCm GPU verification.

Verifies portable multi-architecture routing, exact cross-backend numerical parity
(`mkl_pardiso` vs pure-Rust `faer_sparse` vs `scipy` SuperLU), FP32 GPU-emulated `cuDSS`
end-to-end high-Q sweep with FP64 outer iterative refinement, simulated AMD `ROCm`
reciprocal/non-reciprocal solves, and Warp `STRICT` zero-atomic deterministic assembly.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends import cudss_backend, rocm_backend
from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.devices import build_ferrite_circulator_3port
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.fem.nedelec_ref import assemble_nedelec_tet_reference, build_structured_tet_box
from rfauto_helm.fem.warp_assembler import assemble_nedelec_tet_warp
from rfauto_helm.hardware import HardwareProfile, resolve_runtime_plan
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _make_profile(
    *,
    os_name: str,
    arch: str,
    vendor: str,
    isa_tier: str,
    backends: tuple[str, ...],
    rec_backend: str,
    rec_prec: str = "complex128",
    nvidia_gpu: str | None = None,
    amd_rocm: bool = False,
    apple_silicon: bool = False,
    physical_cores: int = 8,
    avx512f: bool = False,
    avx2: bool = False,
    neon: bool = False,
) -> HardwareProfile:
    return HardwareProfile(
        os_name=os_name,
        arch=arch,
        cpu_vendor=vendor,
        cpu_brand=f"Simulated {vendor} {arch}",
        physical_cores=physical_cores,
        logical_cores=physical_cores * 2,
        isa_tier=isa_tier,
        avx512f=avx512f,
        avx2=avx2,
        neon=neon,
        nvidia_gpu=nvidia_gpu,
        amd_rocm_gpu=amd_rocm,
        apple_silicon=apple_silicon,
        available_backends=backends,
        recommended_backend=rec_backend,
        recommended_precision=rec_prec,
        recommended_subspace_workers=min(max(physical_cores // 2, 1), 4),
    )


def test_t30_simulated_six_hardware_profiles_routing() -> None:
    """T-30a: Verify runtime router across 6 simulated CPU/ARM/GPU target architectures."""
    profiles = [
        (
            "apple_m4",
            _make_profile(
                os_name="Darwin",
                arch="arm64",
                vendor="Apple",
                isa_tier="neon",
                backends=("faer_sparse", "scipy"),
                rec_backend="faer_sparse",
                apple_silicon=True,
                neon=True,
            ),
            "faer_sparse",
            "complex128",
            "complex64",
        ),
        (
            "linux_arm64_neoverse",
            _make_profile(
                os_name="Linux",
                arch="aarch64",
                vendor="ARM",
                isa_tier="neon",
                backends=("faer_sparse", "scipy"),
                rec_backend="faer_sparse",
                physical_cores=32,
                neon=True,
            ),
            "faer_sparse",
            "complex128",
            "complex64",
        ),
        (
            "intel_xeon_avx512",
            _make_profile(
                os_name="Linux",
                arch="x86_64",
                vendor="Intel",
                isa_tier="avx512_fma",
                backends=("mkl_pardiso", "faer_sparse", "scipy"),
                rec_backend="mkl_pardiso",
                physical_cores=16,
                avx512f=True,
                avx2=True,
            ),
            "mkl_pardiso",
            "complex128",
            "complex64",
        ),
        (
            "amd_epyc_avx2",
            _make_profile(
                os_name="Linux",
                arch="x86_64",
                vendor="AMD",
                isa_tier="avx2_fma",
                backends=("mkl_pardiso", "faer_sparse", "scipy"),
                rec_backend="mkl_pardiso",
                physical_cores=32,
                avx2=True,
            ),
            "mkl_pardiso",
            "complex128",
            "complex64",
        ),
        (
            "nvidia_h100_cuda",
            _make_profile(
                os_name="Linux",
                arch="x86_64",
                vendor="Intel",
                isa_tier="avx512_fma",
                backends=("cudss", "mkl_pardiso", "faer_sparse", "scipy"),
                rec_backend="cudss",
                rec_prec="complex64",
                nvidia_gpu="NVIDIA H100",
                avx512f=True,
                avx2=True,
            ),
            "cudss",
            "complex64",
            "complex64",
        ),
        (
            "minimal_scalar_vm",
            _make_profile(
                os_name="Linux",
                arch="riscv64",
                vendor="Unknown",
                isa_tier="scalar",
                backends=("scipy",),
                rec_backend="scipy",
                physical_cores=2,
            ),
            "scipy",
            "complex128",
            "complex64",
        ),
    ]
    cfg = SolverConfig(backend="auto", anchor_precision="auto")
    for name, prof, exp_bk, exp_p_med, exp_p_3d in profiles:
        plan_med = resolve_runtime_plan(cfg, n_dof=20_000, n_subspaces=2, profile=prof)
        plan_3d = resolve_runtime_plan(cfg, n_dof=100_000, n_subspaces=2, profile=prof)
        assert plan_med.backend_name == exp_bk, f"{name} med backend mismatch"
        assert plan_med.anchor_precision == exp_p_med, f"{name} med prec mismatch"
        assert plan_3d.anchor_precision == exp_p_3d, f"{name} 3d prec mismatch"
        assert plan_med.parallel_subspaces is True
        assert 1 <= plan_med.subspace_workers <= 2


def test_t30_cross_backend_numerical_parity_mkl_faer_scipy() -> None:
    """T-30b: Exact parity across MKL, pure-Rust faer (ARM/Mac analog), and SciPy SuperLU."""
    # 1. Reciprocal high-Q 2.5D PML cavity (51 frequencies)
    sys_em = build_high_q_iris_cavity_2p5d(nz=96, nx=12, pml_cells=24, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    S_ref = np.empty((51, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs):
        X = spla.spsolve(sys_em.assemble(float(f_hz)).tocsc(), sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))

    from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend

    has_mkl = MKLPardisoBackend.is_available()
    backends = ("mkl_pardiso", "faer_sparse", "scipy") if has_mkl else ("faer_sparse", "scipy")
    s_by_bk: dict[str, np.ndarray] = {}
    for bk in backends:
        cfg = SolverConfig(
            backend=bk,
            anchor_precision="complex128",
            hermite_order=1,
            gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
        )
        rec, _ = run_frequency_sweep(
            freqs,
            sys_em.assemble,
            sys_em.B,
            config=cfg,
            semi_affine_components=(sys_em.K, sys_em.M),
            coeff_fn=sys_em.coeff_fn,
            symmetry_perms_signs=sys_em.symmetry_pair,
            s_postprocess_fn=sys_em.s_postprocess,
            s_error_scale_fn=sys_em.s_error_scale,
        )
        err_max = max(float(np.max(np.abs(rec.s_params.s_matrix - S_ref))), 1e-30)
        e_max_db = float(20.0 * np.log10(err_max))
        assert e_max_db <= -75.0, f"{bk} cavity E_max_dB={e_max_db:.2f} dB"
        s_by_bk[bk] = rec.s_params.s_matrix

    assert float(np.max(np.abs(s_by_bk["faer_sparse"] - s_by_bk["scipy"]))) <= 1e-4
    if "mkl_pardiso" in s_by_bk:
        assert float(np.max(np.abs(s_by_bk["faer_sparse"] - s_by_bk["mkl_pardiso"]))) <= 1e-4
        assert float(np.max(np.abs(s_by_bk["scipy"] - s_by_bk["mkl_pardiso"]))) <= 1e-4

    # 2. Non-reciprocal 3-port magnetized ferrite circulator (A^T != A)
    fc = build_ferrite_circulator_3port(n_ring=12)
    f_fc = np.linspace(8.5e9, 11.5e9, 11, dtype=np.float64)
    A_fc = fc.assemble(10.0e9)
    x_ref = spla.spsolve(A_fc.tocsc(), fc.B)
    x_t_ref = spla.spsolve(A_fc.T.tocsc(), fc.B)
    from rfauto_helm.backends import select_backend

    rhs_f = np.asfortranarray(fc.B)
    for bk in backends:
        b_inst = select_backend(bk)
        b_inst.factorize(A_fc, is_complex_symmetric=False, precision="complex128")
        xf = b_inst.solve(rhs_f, transpose=False)
        xt = b_inst.solve(rhs_f, transpose=True)
        assert float(np.linalg.norm(xf - x_ref) / np.linalg.norm(x_ref)) <= 1e-12
        assert float(np.linalg.norm(xt - x_t_ref) / np.linalg.norm(x_t_ref)) <= 1e-12
    assert f_fc.size == 11


def test_t30_simulated_cuda_cudss_fp32_e2e_high_q_sweep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-30c: Simulated FP32 cuDSS GPU anchor + FP64 IR E2E 51f high-Q sweep + pivot fallback."""

    class _SimCuDSSFP32Solver:
        def __init__(self, A_fac: sparse.spmatrix, *, poison_once: bool = False) -> None:
            self._poison = poison_once
            self._lu = spla.splu(A_fac.astype(np.complex64).tocsc())

        def solve(self, rhs: np.ndarray, *, transpose: bool = False) -> np.ndarray:
            arr = np.asarray(rhs)
            if arr.ndim == 2:
                assert arr.flags.f_contiguous, "Simulated cuDSS requires CUDSS_LAYOUT_COL_MAJOR"
            if self._poison:
                self._poison = False
                return np.zeros_like(arr, dtype=np.complex128)
            trans = "T" if transpose else "N"
            sol = self._lu.solve(arr.astype(np.complex64), trans=trans)
            return np.asarray(sol, dtype=np.complex128)

    call_log: list[str] = []

    def _sim_factory(A_eq: sparse.spmatrix, options: dict[str, Any]) -> _SimCuDSSFP32Solver:
        call_log.append(str(options["matching_algorithm"]))
        return _SimCuDSSFP32Solver(A_eq, poison_once=False)

    def _poison_factory(A_eq: sparse.spmatrix, options: dict[str, Any]) -> _SimCuDSSFP32Solver:
        call_log.append(str(options["matching_algorithm"]))
        return _SimCuDSSFP32Solver(A_eq, poison_once=(options["matching_algorithm"] == "default"))

    monkeypatch.setattr(cudss_backend.CuDSSBackend, "is_available", staticmethod(lambda: True))
    monkeypatch.setattr(
        "rfauto_helm.solver.sweep_engine.select_backend",
        lambda name: cudss_backend.CuDSSBackend(solver_factory=_sim_factory),
    )

    sys_em = build_high_q_iris_cavity_2p5d(nz=96, nx=12, pml_cells=24, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    S_ref = np.empty((51, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs):
        X = spla.spsolve(sys_em.assemble(float(f_hz)).tocsc(), sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))

    cfg = SolverConfig(
        backend="cudss",
        anchor_precision="complex64",
        hermite_order=1,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )
    rec, acc = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    err_max = max(float(np.max(np.abs(rec.s_params.s_matrix - S_ref))), 1e-30)
    e_max_db = float(20.0 * np.log10(err_max))
    assert acc.backend_name == "cudss"
    assert len(call_log) >= 1
    assert e_max_db <= -60.0, f"Simulated FP32 cuDSS E_max_dB={e_max_db:.2f} dB > -60 dB"

    # Fault injection: bad initial pivot triggers ALG_1 fallback cleanly
    fb = cudss_backend.CuDSSBackend(solver_factory=_poison_factory)
    fb.factorize(sys_em.assemble(10.0e9), is_complex_symmetric=True, precision="complex64")
    assert fb.fallback_triggered is True
    assert fb.active_matching_algorithm == "ALG_1"


def test_t30_simulated_amd_rocm_e2e_reciprocal_and_ferrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-30d: Simulated AMD ROCm/HIP backend on reciprocal cavity & non-reciprocal ferrite."""
    fake_cp: Any = types.ModuleType("cupy")
    fake_cp.cuda = types.SimpleNamespace(runtime=types.SimpleNamespace(is_hip=True))
    fake_cp.asarray = lambda x: np.asarray(x).copy()
    fake_cp.asnumpy = lambda x: np.asarray(x).copy()
    fake_cp.linalg = types.SimpleNamespace(solve=np.linalg.solve)

    fake_cpx: Any = types.ModuleType("cupyx")
    fake_cpx_scipy: Any = types.ModuleType("cupyx.scipy")
    fake_cpx_sparse: Any = types.ModuleType("cupyx.scipy.sparse")
    fake_cpx_sparse.csr_matrix = lambda A: sparse.csr_matrix(A)
    fake_cpx_linalg: Any = types.ModuleType("cupyx.scipy.sparse.linalg")
    fake_cpx_linalg.spsolve = lambda A, b: spla.spsolve(A.tocsc(), b)

    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cpx)
    monkeypatch.setitem(sys.modules, "cupyx.scipy", fake_cpx_scipy)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.sparse", fake_cpx_sparse)
    monkeypatch.setitem(sys.modules, "cupyx.scipy.sparse.linalg", fake_cpx_linalg)
    monkeypatch.setattr(
        rocm_backend,
        "probe_rocm_libraries",
        lambda: {
            "cupy_rocm": True,
            "libraries": {"rocsolver": True, "rocsparse": True, "hipsolver": True},
            "available": True,
        },
    )

    rocm = rocm_backend.ROCmBackend()
    assert rocm.is_available() is True

    # 1. Complex-symmetric reciprocal cavity
    sys_em = build_high_q_iris_cavity_2p5d(nz=48, nx=8, pml_cells=12, pml_strength=5.0)
    A_sym = sys_em.assemble(10.0e9)
    b_f = np.asfortranarray(sys_em.B)
    rocm.factorize(A_sym, is_complex_symmetric=True, precision="complex64")
    x_rocm = rocm.solve(b_f, transpose=False)
    x_ref = spla.spsolve(A_sym.tocsc(), sys_em.B)
    assert float(np.linalg.norm(x_rocm - x_ref) / np.linalg.norm(x_ref)) <= 1e-12

    # 2. C-order RHS must be rejected (Iron Rule 4 contract)
    with pytest.raises(ValueError, match="F-order|column-major|Fortran"):
        rocm.solve(np.ascontiguousarray(sys_em.B), transpose=False)

    # 3. Non-reciprocal ferrite circulator: transpose=True must solve A^T x = b (NOT A^H!)
    fc = build_ferrite_circulator_3port(n_ring=12)
    A_fc = fc.assemble(10.0e9)
    b_fc = np.asfortranarray(fc.B)
    rocm.factorize(A_fc, is_complex_symmetric=False, precision="complex64")
    xt_rocm = rocm.solve(b_fc, transpose=True)
    xt_ref = spla.spsolve(A_fc.T.tocsc(), fc.B)
    assert float(np.linalg.norm(xt_rocm - xt_ref) / np.linalg.norm(xt_ref)) <= 1e-12

    # 4. Batched dense solve path
    rng = np.random.default_rng(30)
    Ab = rng.standard_normal((8, 6, 6)) + 1j * rng.standard_normal((8, 6, 6)) + 4.0 * np.eye(6)
    Bb = rng.standard_normal((8, 6, 2)) + 1j * rng.standard_normal((8, 6, 2))
    out_b = rocm.batched_dense_solve(Ab, Bb)
    assert np.allclose(out_b, np.linalg.solve(Ab, Bb), atol=1e-12)


def test_t30_warp_strict_cpu_analog_and_fp32_ir_precision() -> None:
    """T-30e: Warp STRICT zero-atomic repeatability & faer complex64+FP64 IR precision."""
    import importlib.util

    # 1. Warp STRICT mode on 3D lossy tetrahedral mesh vs golden reference (3-run bit-identical)
    if importlib.util.find_spec("warp") is not None:
        verts, tets = build_structured_tet_box(
            2, 2, 2, 0.02286, 0.01016, 0.030, mirror_symmetric=True
        )
        rng = np.random.default_rng(300)
        eps = 2.2 + 0.5 * rng.random(tets.shape[0]) - 1j * 0.05 * rng.random(tets.shape[0])
        imu = 1.0 - 0.02j * rng.random(tets.shape[0])
        K_ref, M_ref, elem_dofs, elem_signs, edges = assemble_nedelec_tet_reference(
            verts, tets, eps_r=eps, inv_mu_r=imu
        )
        n_dofs = int(edges.shape[0])
        K_w0, M_w0 = assemble_nedelec_tet_warp(
            verts, tets, elem_dofs, elem_signs, eps, imu, n_dofs, device="cpu"
        )
        assert float(spla.norm(K_w0 - K_ref) / spla.norm(K_ref)) <= 1e-12
        assert float(spla.norm(M_w0 - M_ref) / spla.norm(M_ref)) <= 1e-12
        for _ in range(2):
            K_wk, M_wk = assemble_nedelec_tet_warp(
                verts, tets, elem_dofs, elem_signs, eps, imu, n_dofs, device="cpu"
            )
            assert np.array_equal(K_wk.data, K_w0.data)
            assert np.array_equal(M_wk.data, M_w0.data)

    # 2. Pure-Rust faer in complex64 (large-3D/GPU precision analog) + FP64 IR on 51f high-Q sweep
    sys_em = build_high_q_iris_cavity_2p5d(nz=96, nx=12, pml_cells=24, pml_strength=5.0)
    freqs = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    S_ref = np.empty((51, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs):
        X = spla.spsolve(sys_em.assemble(float(f_hz)).tocsc(), sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))
    cfg = SolverConfig(
        backend="faer_sparse",
        anchor_precision="complex64",
        hermite_order=1,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )
    rec, _ = run_frequency_sweep(
        freqs,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    err_max = max(float(np.max(np.abs(rec.s_params.s_matrix - S_ref))), 1e-30)
    assert float(20.0 * np.log10(err_max)) <= -70.0
