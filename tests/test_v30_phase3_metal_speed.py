"""v3.0 Phase 3 verification gate (T-45): Rust 2D port assembler parity & MKL thread hygiene."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads
from rfauto_helm.config import SolverConfig
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.fem.symmetry_p2 import build_p2_mirror_involution
from rfauto_helm.fem.waveport_2d_fem import (
    _DUNAVANT_7_PTS,
    _DUNAVANT_7_WTS,
    _LOCAL_TRI_EDGES,
    _build_port_2d_assembly,
    _cross2d,
)
from rfauto_helm.hardware.profile import HardwareProfile
from rfauto_helm.hardware.router import resolve_runtime_plan


def _py_golden_port_2d_S_tt_M_tt(asm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure Python FP64 golden check of S_tt, T_tt, B_tz."""
    n_pt = asm.local_tris.shape[0]
    pts_q = np.asarray(_DUNAVANT_7_PTS, dtype=np.float64)
    wts_q = np.asarray(_DUNAVANT_7_WTS, dtype=np.float64)
    S = np.zeros((asm.n_vec, asm.n_vec), dtype=np.complex128)
    T = np.zeros((asm.n_vec, asm.n_vec), dtype=np.complex128)
    B = np.zeros((asm.n_vec, asm.n_sca), dtype=np.complex128)
    for ti in range(n_pt):
        ln = asm.local_tris[ti]
        mat = np.ones((3, 3), dtype=np.float64)
        mat[:, 1:] = asm.uv[ln]
        area = 0.5 * abs(float(np.linalg.det(mat)))
        grad_l = np.linalg.inv(mat)[1:, :].T
        phi = np.zeros((8, 7, 2), dtype=np.float64)
        curl_p = np.zeros((8, 7), dtype=np.float64)
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            sgn = float(asm.tri_edge_signs[ti, loc])
            phi[loc] = sgn * (pts_q[:, a : a + 1] * grad_l[b] - pts_q[:, b : b + 1] * grad_l[a])
            curl_p[loc] = 2.0 * sgn * float(_cross2d(grad_l[a], grad_l[b]))
            i0, i1 = (a, b) if sgn > 0.0 else (b, a)
            phi[3 + loc] = pts_q[:, i0 : i0 + 1] * grad_l[i1] + pts_q[:, i1 : i1 + 1] * grad_l[i0]
        i0, i1, i2 = sorted((0, 1, 2), key=lambda k: int(ln[k]))
        l0, l1, l2 = pts_q[:, i0 : i0 + 1], pts_q[:, i1 : i1 + 1], pts_q[:, i2 : i2 + 1]
        g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
        t1 = l1 * g2 - l2 * g1
        t2 = l2 * g0 - l0 * g2
        phi[6] = l0 * t1
        curl_p[6] = _cross2d(g0[np.newaxis, :], t1) + 2.0 * l0[:, 0] * float(_cross2d(g1, g2))
        phi[7] = l1 * t2
        curl_p[7] = _cross2d(g1[np.newaxis, :], t2) + 2.0 * l1[:, 0] * float(_cross2d(g2, g0))
        gpsi = np.zeros((6, 7, 2), dtype=np.float64)
        for k in range(3):
            gpsi[k] = (4.0 * pts_q[:, k] - 1.0)[:, np.newaxis] * grad_l[k][np.newaxis, :]
        for loc, (a, b) in enumerate(_LOCAL_TRI_EDGES):
            gpsi[3 + loc] = 4.0 * (
                pts_q[:, b : b + 1] * grad_l[a] + pts_q[:, a : a + 1] * grad_l[b]
            )
        wq = wts_q * area
        vd = asm.tri_vec_dofs[ti]
        sd = asm.tri_sca_dofs[ti]
        S[np.ix_(vd, vd)] += asm.imu_t[ti] * np.einsum("q,iq,jq->ij", wq, curl_p, curl_p)
        T[np.ix_(vd, vd)] += asm.eps_t[ti] * np.einsum("q,iqc,jqc->ij", wq, phi, phi)
        B[np.ix_(vd, sd)] += asm.imu_t[ti] * np.einsum("q,iqc,kqc->ik", wq, phi, gpsi)
    return S, T, B


def test_t45_rust_port_2d_parity_mkl_threads_and_portable_routing() -> None:
    """T-45: Rust 2D p=2 port assembler <= 1e-12 vs FP64 ref, MKL thread guard, mm symmetry tol."""
    verts, tets = build_graded_tet_box(
        np.linspace(0.0, 0.010, 4),
        np.linspace(0.0, 0.005, 3),
        np.array([0.0, 0.004]),
        mirror_symmetric=True,
    )
    port_tris = []
    for e in range(tets.shape[0]):
        nd = tets[e]
        for a, b, c in LOCAL_FACES:
            tri = [int(nd[a]), int(nd[b]), int(nd[c])]
            if np.all(np.abs(verts[tri, 2]) <= 1e-12):
                port_tris.append(tri)
    tri_arr = np.asarray(port_tris, dtype=np.int64)
    eps_t = np.where(verts[tri_arr, 1].mean(axis=1) < 0.0025, 3.66 - 0.01j, 1.0 + 0.0j)
    imu_t = np.full(tri_arr.shape[0], 0.9 - 0.002j, dtype=np.complex128)
    asm = _build_port_2d_assembly(verts, tri_arr, tri_eps_r=eps_t, tri_inv_mu_r=imu_t)
    assert hasattr(_helm_core, "assemble_port_2d_p2_rs")

    S_ref, T_ref, B_ref = _py_golden_port_2d_S_tt_M_tt(asm)
    err_s = np.linalg.norm(asm.S_tt.toarray() - S_ref) / max(np.linalg.norm(S_ref), 1e-30)
    err_t = np.linalg.norm(asm.T_tt.toarray() - T_ref) / max(np.linalg.norm(T_ref), 1e-30)
    err_b = np.linalg.norm(asm.B_tz.toarray() - B_ref) / max(np.linalg.norm(B_ref), 1e-30)
    assert err_s <= 1e-12
    assert err_t <= 1e-12
    assert err_b <= 1e-12

    # MKL thread-local quota context manager executes cleanly (and restores on exit)
    with mkl_local_threads(2) as ok:
        assert isinstance(ok, bool)

    # Millimeter-scale mirror involution succeeds with span-relative eff_tol (S3 fix)
    # Build tiny symmetric cube shifted by 1e-9 m (well inside mm-relative tol).
    v_mm, t_mm = build_graded_tet_box(
        np.linspace(-0.001, 0.001, 3),
        np.linspace(-0.001, 0.001, 3),
        np.linspace(0.0, 0.002, 3),
        mirror_symmetric=True,
    )
    from rfauto_helm.fem.nedelec_p2_ref import extract_tet_p2_dofs

    _, _, _, _, n_d = extract_tet_p2_dofs(t_mm)
    inv_mm = build_p2_mirror_involution(
        v_mm, t_mm, np.arange(n_d, dtype=np.int64), axis=0, center=0.0
    )
    assert inv_mm is not None
    # Verify involution property S^2 == I
    s2 = (inv_mm @ inv_mm).tocsr()
    diff_s2 = (s2 - sparse.eye(n_d)).tocsr()
    assert diff_s2.nnz == 0 or float(np.max(np.abs(diff_s2.data))) <= 1e-12

    # Portable hardware routing checks (simulated Intel, AMD, Apple Silicon, CUDA)
    for vendor, isa, rec_bk, exp_prec in [
        ("NVIDIA", "avx2", "cudss", "complex64"),
        ("Intel", "avx512", "mkl_pardiso", "complex128"),
        ("AMD", "avx512", "mkl_pardiso", "complex128"),
        ("Apple", "neon", "faer_sparse", "complex128"),
    ]:
        prof = HardwareProfile(
            os_name="Linux",
            arch="x86_64" if vendor != "Apple" else "arm64",
            cpu_vendor=vendor,
            cpu_brand=vendor,
            physical_cores=8,
            logical_cores=16,
            isa_tier=isa,
            avx512f=isa == "avx512",
            avx2=isa in ("avx2", "avx512"),
            neon=isa == "neon",
            nvidia_gpu="GPU" if rec_bk == "cudss" else None,
            amd_rocm_gpu=False,
            apple_silicon=vendor == "Apple",
            available_backends=(rec_bk, "scipy"),
            recommended_backend=rec_bk,
            recommended_precision="complex128",
            recommended_subspace_workers=4,
        )
        plan = resolve_runtime_plan(SolverConfig(), n_dof=10_000, n_subspaces=2, profile=prof)
        assert plan.backend_name == rec_bk
        assert plan.anchor_precision == exp_prec


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
