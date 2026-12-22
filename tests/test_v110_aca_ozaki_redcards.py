"""M4 Verification Suite: ACA Block Low-Rank FE-BI, Ozaki-II Exact FP64 GPU Routing,
and Explicit Numerical Red-Card Guards.

Validates:
1. `FEBIACAOperator` (spatial octree/AABB + ACA `tol <= 1e-6` + QR-SVD recompression):
   - `< 1e-5` relative error vs dense `assemble_febi_radiation_operator` on closed 3D radiation
     surfaces (including the M2 patch antenna Huygens surface!)
   - Exact complex symmetry `Z_aca^T == Z_aca` (`rmatvec` == `matvec`, zero conjugation!)
   - Measured memory compression ratio `> 1.5x` (and increasing compression on finer meshes)
2. `ozaki2_fp64_emulation` policy switch in `SolverConfig`, `resolve_runtime_plan`, and
   `CuDSSBackend`:
   - Auto-enables exact CRT FP64 emulation on low-FP64 / high-Tensor-Core GPUs (RTX 5090,
     RTX PRO Blackwell, L40S), leaves off on native-FP64 datacenter GPUs (H100/B200),
     and falls back gracefully to native CPU FP64 in standard CI!
3. Explicit red-card guardrails banning:
   - Lossy FP8 / MXFP8 / INT8 sparse LU factorization
   - Gauss 3M complex multiplication in outer FP64 / high-Q low-loss math (with explicit
     catastrophic-cancellation numerical counterexample!)
   - Laser-omega / AlphaEvolve 48-mult algorithms inside sparse FEM assembly/Krylov loops
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from rfauto_helm.backends.cudss_backend import CuDSSBackend
from rfauto_helm.config import SolverConfig, validate_numerical_redcard
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import mesh_rect_patch_antenna
from rfauto_helm.hardware.profile import HardwareProfile
from rfauto_helm.hardware.router import is_low_fp64_tensor_gpu, resolve_runtime_plan
from rfauto_helm.radiation.febi_3d import assemble_febi_radiation_operator
from rfauto_helm.radiation.febi_aca import build_febi_aca_operator


def _make_closed_box_surface(
    n_per_side: int = 6, lx: float = 0.04
) -> tuple[np.ndarray, np.ndarray]:
    """Build a closed triangulated 3D box surface (`12 * n_per_side^2` triangles)."""
    grid = np.linspace(-0.5 * lx, 0.5 * lx, n_per_side + 1, dtype=np.float64)
    verts_map: dict[tuple[float, float, float], int] = {}
    verts_list: list[list[float]] = []

    def get_v(x: float, y: float, z: float) -> int:
        key = (round(float(x), 12), round(float(y), 12), round(float(z), 12))
        if key not in verts_map:
            verts_map[key] = len(verts_list)
            verts_list.append([float(x), float(y), float(z)])
        return verts_map[key]

    tris: list[list[int]] = []
    h = 0.5 * lx
    for i in range(n_per_side):
        for j in range(n_per_side):
            u0, u1 = grid[i], grid[i + 1]
            v0, v1 = grid[j], grid[j + 1]
            faces = [
                ((u0, v0, -h), (u1, v0, -h), (u1, v1, -h), (u0, v1, -h)),
                ((u0, v0, +h), (u1, v0, +h), (u1, v1, +h), (u0, v1, +h)),
                ((u0, -h, v0), (u1, -h, v0), (u1, -h, v1), (u0, -h, v1)),
                ((u0, +h, v0), (u1, +h, v0), (u1, +h, v1), (u0, +h, v1)),
                ((-h, u0, v0), (-h, u1, v0), (-h, u1, v1), (-h, u0, v1)),
                ((+h, u0, v0), (+h, u1, v0), (+h, u1, v1), (+h, u0, v1)),
            ]
            for p0, p1, p2, p3 in faces:
                a, b, c, d = get_v(*p0), get_v(*p1), get_v(*p2), get_v(*p3)
                tris.append([a, b, c])
                tris.append([a, c, d])
    return np.asarray(verts_list, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def test_m4_febi_aca_accuracy_symmetry_and_compression() -> None:
    """ACA block low-rank FE-BI achieves < 1e-5 vs dense `febi_3d.py` with strong compression."""
    verts, tris = _make_closed_box_surface(n_per_side=10, lx=0.04)  # 1,200 triangles
    k0 = 2.0 * np.pi * 10.0e9 / 299_792_458.0

    Z_dense, _, _ = assemble_febi_radiation_operator(verts, tris, k0)
    op_aca = build_febi_aca_operator(verts, tris, k0, tol=1e-6, eta=1.5, leaf_size=48)

    stats = op_aca.compression_stats()
    assert stats.n_tris == tris.shape[0]
    assert stats.n_low_rank_blocks >= 50
    assert stats.compression_ratio > 2.2, (
        f"Expected > 2.2x memory compression on 1200-tri box, got {stats.compression_ratio:.2f}x"
    )
    assert stats.memory_savings_pct > 54.0

    rng = np.random.default_rng(110)
    x = rng.standard_normal(tris.shape[0]) + 1j * rng.standard_normal(tris.shape[0])
    y_ref = Z_dense @ x
    y_aca = op_aca.matvec(x)
    rel_err = float(np.linalg.norm(y_aca - y_ref) / np.linalg.norm(y_ref))
    assert rel_err < 1e-5, f"FE-BI ACA matvec rel err {rel_err:.3e} >= 1e-5"

    # Strict complex symmetry Z^T == Z (non-conjugate!)
    y_t = op_aca.rmatvec(x)
    assert np.allclose(y_t, y_aca, rtol=1e-14, atol=1e-14)
    Z_rec = op_aca.to_dense()
    sym_err = float(np.linalg.norm(Z_rec - Z_rec.T) / np.linalg.norm(Z_rec))
    assert sym_err < 1e-14

    # LinearOperator wrapper parity
    linop = op_aca.as_linear_operator()
    assert np.allclose(linop @ x, y_aca, rtol=1e-14, atol=1e-14)


@pytest.mark.rust_ext
def test_m4_febi_aca_coupled_to_patch_huygens_surface() -> None:
    """Couple `FEBIACAOperator` directly onto the M2 3D patch antenna Huygens surface."""
    spec = RectPatchAntennaSpec(n_patch_x=3, n_patch_y=3, n_sub_z=1, n_air_xy=2, n_air_top=2)
    mesh, _, _ = mesh_rect_patch_antenna(spec)
    h_tris = mesh["huygens_tris"]
    assert h_tris.shape[0] >= 100
    k0 = 2.0 * np.pi * 10.0e9 / 299_792_458.0

    Z_ref, _, _ = assemble_febi_radiation_operator(mesh["vertices"], h_tris, k0)
    op = build_febi_aca_operator(mesh["vertices"], h_tris, k0, tol=1e-6, eta=0.85, leaf_size=20)
    rng = np.random.default_rng(7)
    x = rng.standard_normal(h_tris.shape[0]) + 1j * rng.standard_normal(h_tris.shape[0])
    rel_err = float(np.linalg.norm(op.matvec(x) - (Z_ref @ x)) / np.linalg.norm(Z_ref @ x))
    assert rel_err < 1e-5
    assert op.compression_stats().compression_ratio > 1.5


def test_m4_ozaki2_fp64_emulation_routing_and_cudss_contract() -> None:
    """Verify Ozaki-II exact CRT FP64 routing on RTX/Blackwell, H100, and pure CPU fallback."""
    assert is_low_fp64_tensor_gpu("NVIDIA GeForce RTX 5090")
    assert is_low_fp64_tensor_gpu("NVIDIA RTX PRO 6000 Blackwell")
    assert is_low_fp64_tensor_gpu("NVIDIA L40S")
    assert not is_low_fp64_tensor_gpu("NVIDIA H100 80GB HBM3")
    assert not is_low_fp64_tensor_gpu("NVIDIA B200")
    assert not is_low_fp64_tensor_gpu(None)

    def _mock_profile(gpu_name: str | None, backends: tuple[str, ...], rec: str) -> HardwareProfile:
        return HardwareProfile(
            os_name="Linux",
            arch="x86_64",
            cpu_vendor="AMD",
            cpu_brand="AMD EPYC",
            physical_cores=16,
            logical_cores=32,
            isa_tier="avx512_fma",
            avx512f=True,
            avx2=True,
            neon=False,
            nvidia_gpu=gpu_name,
            amd_rocm_gpu=False,
            apple_silicon=False,
            available_backends=backends,
            recommended_backend=rec,
            recommended_precision="complex128",
            recommended_subspace_workers=4,
        )

    # 1. Low-FP64 RTX 5090 -> auto enables Ozaki-II CRT exact FP64 emulation
    prof_rtx = _mock_profile("NVIDIA GeForce RTX 5090", ("cudss", "faer_sparse", "scipy"), "cudss")
    plan_rtx = resolve_runtime_plan(SolverConfig(), n_dof=50_000, profile=prof_rtx)
    assert plan_rtx.backend_name == "cudss"
    assert plan_rtx.ozaki2_fp64_emulation is True
    assert plan_rtx.anchor_precision == "complex128"

    # 2. Explicit off disables Ozaki-II even on RTX 5090
    plan_off = resolve_runtime_plan(
        SolverConfig(ozaki2_fp64_emulation="off"), n_dof=50_000, profile=prof_rtx
    )
    assert plan_off.ozaki2_fp64_emulation is False
    assert plan_off.anchor_precision == "complex64"

    # 3. Full-FP64 datacenter H100 -> auto keeps Ozaki-II off unless force_on
    prof_h100 = _mock_profile("NVIDIA H100 80GB HBM3", ("cudss", "faer_sparse", "scipy"), "cudss")
    plan_h100 = resolve_runtime_plan(SolverConfig(), n_dof=50_000, profile=prof_h100)
    assert plan_h100.ozaki2_fp64_emulation is False
    plan_h100_force = resolve_runtime_plan(
        SolverConfig(ozaki2_fp64_emulation="force_on"), n_dof=50_000, profile=prof_h100
    )
    assert plan_h100_force.ozaki2_fp64_emulation is True

    # 4. Pure CPU host -> graceful native FP64 CPU fallback even if force_on requested
    prof_cpu = _mock_profile(None, ("faer_sparse", "scipy"), "faer_sparse")
    plan_cpu = resolve_runtime_plan(
        SolverConfig(ozaki2_fp64_emulation="force_on"), n_dof=10_000, profile=prof_cpu
    )
    assert plan_cpu.backend_name == "faer_sparse"
    assert plan_cpu.ozaki2_fp64_emulation is False
    assert "cpu_fallback" in plan_cpu.ozaki2_reason

    # 5. CuDSSBackend passes Ozaki-II options cleanly via mock solver_factory
    captured: list[dict[str, Any]] = []

    class _MockSolver:
        def __init__(self, A: sparse.spmatrix) -> None:
            self._A = A.tocsc()

        def solve(self, rhs: np.ndarray, *, transpose: bool = False) -> np.ndarray:
            mat = self._A.T if transpose else self._A
            return np.asarray(spsolve(mat, rhs), dtype=np.complex128)

    def _factory(A: sparse.spmatrix, *, options: dict[str, Any]) -> _MockSolver:
        captured.append(dict(options))
        return _MockSolver(A)

    A_test = sparse.diags([4.0 + 1j, 5.0 - 0.5j, 3.0 + 0.2j], format="csr")
    bk = CuDSSBackend(
        solver_factory=_factory,
        ozaki2_fp64_emulation="auto",
        gpu_name="NVIDIA GeForce RTX 5090",
    )
    assert bk.ozaki2_active is True
    bk.factorize(A_test, is_complex_symmetric=True, precision="complex128")
    assert captured[-1]["ozaki2_fp64_emulation"] is True
    assert captured[-1]["cublas_emulation_mode"] == "ozaki2_crt_fp64"


def test_m4_red_card_guards_and_gauss_3m_high_q_counterexample() -> None:
    """Enforce permanent bans on FP8/INT8 LU, Gauss 3M in outer FP64, and laser-omega/48m."""
    # 1. Config / validator must hard-reject every red-carded token
    for banned in ("fp8", "mxfp8", "int8", "gauss_3m", "alphaevolve_48m", "laser_omega"):
        with pytest.raises(ValueError, match="Red-card"):
            validate_numerical_redcard(banned)

    for bad_prec in ("fp8", "mxfp8", "int8"):
        with pytest.raises(ValueError, match="Red-card"):
            SolverConfig(anchor_precision=bad_prec)  # type: ignore[arg-type]

    # 2. Explicit numerical counterexample proving why Gauss 3M is BANNED in high-Q / outer FP64:
    #    In high-Q resonators (Q ~ 1e8), real & imaginary scales differ by 1e8.
    #    Standard 4-mult: Im(z1 * z2) = a*d + b*c -> exact.
    #    Gauss 3M: k1=a*c, k2=b*d, k3=(a+b)*(c+d), Im = k3 - k1 - k2 -> catastrophic cancellation!
    a, b = 1.0e8, 1.0e-8
    c, d = 1.0e8, -1.0e-8
    exact_im = a * d + b * c  # Exact = 0.0, or perturbed case below:
    d2 = -1.0e-8 + 1.0e-11
    exact_im2 = a * d2 + b * c  # Exact = 1.0e-3
    k1 = a * c
    k2 = b * d2
    k3 = (a + b) * (c + d2)
    gauss_3m_im = k3 - k1 - k2  # Completely wiped out by FP64 53-bit rounding of 1e16!
    assert abs(exact_im2 - 1.0e-3) < 1e-15
    assert abs(gauss_3m_im - exact_im2) / abs(exact_im2) > 0.5, (
        "Expected Gauss 3M catastrophic cancellation (>50% error) in high-Q scale separation"
    )
    del exact_im

    # 3. Repository guard: confirm zero production files define/call banned red-card algorithms
    repo_root = Path(__file__).resolve().parents[1]
    forbidden_calls = (
        "def mxfp8_lu",
        "mxfp8_lu(",
        "def gauss_3m",
        "gauss_3m_matmul(",
        "def alphaevolve_48m",
        "alphaevolve_48m_spmm(",
        "def laser_omega",
        "laser_omega_matmul(",
    )
    for src_dir in (
        repo_root / "python" / "rfauto_helm",
        repo_root / "crates" / "helm_core" / "src",
    ):
        for fpath in src_dir.rglob("*"):
            if fpath.suffix not in (".py", ".rs"):
                continue
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden_calls:
                assert tok not in txt, f"Forbidden red-card call {tok!r} found in {fpath}"
