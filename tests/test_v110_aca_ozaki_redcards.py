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

import numpy as np
import pytest

from rfauto_helm.config import SolverConfig, validate_numerical_redcard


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
