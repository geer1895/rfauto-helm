"""CPU & Rust Core Gates: T-07 (PEC/PMC symmetry folding), T-08 (Hilbert + coloring + rayon)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm import _helm_core
from rfauto_helm.fem.nedelec_ref import (
    assemble_nedelec_tet_reference,
    build_structured_tet_box,
    extract_tet_edges,
)


def _split_to_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    val_re: np.ndarray,
    val_im: np.ndarray,
    n: int,
) -> sparse.csr_matrix:
    data = val_re.astype(np.float64) + 1j * val_im.astype(np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n))


@pytest.mark.rust_ext
def test_t07_pec_pmc_parity_folding_asymmetric_excitation() -> None:
    """T-07: Single-port asymmetric excitation on 1- & 2-plane symmetric cavities <= 1e-14."""
    verts, tets = build_structured_tet_box(4, 2, 2, lx=2.0, ly=1.0, lz=1.0, mirror_symmetric=True)
    edges, elem_dofs, elem_signs = extract_tet_edges(tets)
    n_tets = tets.shape[0]
    n_dofs = edges.shape[0]

    # Symmetric lossy complex material (strictly A^T == A != A^H)
    eps_r = np.full(n_tets, 2.2 - 0.15j, dtype=np.complex128)
    inv_mu = np.full(n_tets, 1.0 - 0.05j, dtype=np.complex128)
    k_ref, m_ref, _, _, _ = assemble_nedelec_tet_reference(
        verts,
        tets,
        eps_r=eps_r,
        inv_mu_r=inv_mu,
        edges=edges,
        elem_dofs=elem_dofs,
        elem_signs=elem_signs,
    )
    k0 = 4.2
    A_full = (k_ref - (k0**2) * m_ref).tocsr()
    # Add tiny diagonal lossy term so cavity is strictly nonsingular & complex-symmetric
    A_full = (A_full + (0.25 - 0.4j) * sparse.eye(n_dofs, format="csr")).tocsr()

    # Completely asymmetric single-port excitation on left side (x < 0.5)
    rng = np.random.default_rng(123)
    mids = 0.5 * (verts[edges[:, 0]] + verts[edges[:, 1]])
    b_full = np.zeros((n_dofs, 2), dtype=np.complex128)
    left_mask = mids[:, 0] < 0.6
    b_full[left_mask, 0] = rng.standard_normal(int(np.sum(left_mask))) + 1j * rng.standard_normal(
        int(np.sum(left_mask))
    )
    b_full[0, 1] = 1.0 + 0.3j
    b_full[5, 1] = -0.7 + 0.2j

    x_exact = spla.spsolve(A_full.tocsc(), b_full)

    # 1-plane folding (x = 1.0)
    perm_x, sign_x = _helm_core.detect_mirror_symmetry_edges(verts, edges, 0, 1.0, 1e-9)
    subs_1 = _helm_core.fold_symmetric_csr(
        A_full.indptr.astype(np.int64),
        A_full.indices.astype(np.int64),
        np.ascontiguousarray(A_full.data.real),
        np.ascontiguousarray(A_full.data.imag),
        [perm_x],
        [sign_x],
    )
    assert len(subs_1) == 2
    x_recon_1 = np.zeros_like(x_exact)
    for sub in subs_1:
        n_red = int(sub["n_red"])
        A_red = _split_to_csr(sub["indptr"], sub["indices"], sub["val_re"], sub["val_im"], n_red)
        br, bi = _helm_core.fold_rhs(
            np.ascontiguousarray(b_full.real),
            np.ascontiguousarray(b_full.imag),
            sub["full_to_red"],
            sub["full_sign"],
            n_red,
        )
        x_red = spla.spsolve(A_red.tocsc(), br + 1j * bi)
        xr, xi = _helm_core.unfold_solution(
            np.ascontiguousarray(x_red.real),
            np.ascontiguousarray(x_red.imag),
            sub["full_to_red"],
            sub["full_sign"],
        )
        x_recon_1 += xr + 1j * xi
    rel_err_1 = float(np.linalg.norm(x_recon_1 - x_exact) / np.linalg.norm(x_exact))
    assert rel_err_1 <= 1e-14, f"1-plane folding error too large: {rel_err_1}"

    # 2-plane folding (x = 1.0 and y = 0.5)
    perm_y, sign_y = _helm_core.detect_mirror_symmetry_edges(verts, edges, 1, 0.5, 1e-9)
    subs_2 = _helm_core.fold_symmetric_csr(
        A_full.indptr.astype(np.int64),
        A_full.indices.astype(np.int64),
        np.ascontiguousarray(A_full.data.real),
        np.ascontiguousarray(A_full.data.imag),
        [perm_x, perm_y],
        [sign_x, sign_y],
    )
    assert len(subs_2) == 4
    x_recon_2 = np.zeros_like(x_exact)
    for sub in subs_2:
        n_red = int(sub["n_red"])
        A_red = _split_to_csr(sub["indptr"], sub["indices"], sub["val_re"], sub["val_im"], n_red)
        br, bi = _helm_core.fold_rhs(
            np.ascontiguousarray(b_full.real),
            np.ascontiguousarray(b_full.imag),
            sub["full_to_red"],
            sub["full_sign"],
            n_red,
        )
        x_red = spla.spsolve(A_red.tocsc(), br + 1j * bi)
        xr, xi = _helm_core.unfold_solution(
            np.ascontiguousarray(x_red.real),
            np.ascontiguousarray(x_red.imag),
            sub["full_to_red"],
            sub["full_sign"],
        )
        x_recon_2 += xr + 1j * xi
    rel_err_2 = float(np.linalg.norm(x_recon_2 - x_exact) / np.linalg.norm(x_exact))
    assert rel_err_2 <= 1e-14, f"2-plane folding error too large: {rel_err_2}"


@pytest.mark.rust_ext
def test_t08_hilbert_coloring_and_columnar_assembly_vs_golden(tmp_path: Path) -> None:
    """T-08: Conflict-free coloring, <= 1e-12 match vs nedelec_ref, 5x bitwise determinism, SpMM."""
    verts, tets = build_structured_tet_box(3, 3, 2, lx=1.5, ly=1.2, lz=0.8)
    edges, elem_dofs, elem_signs = extract_tet_edges(tets)
    n_tets = tets.shape[0]
    n_dofs = edges.shape[0]

    # 1. Hilbert ordering bijection
    centroids = verts[tets].mean(axis=1)
    order = _helm_core.hilbert_order_points(np.ascontiguousarray(centroids))
    assert np.array_equal(np.sort(order), np.arange(n_tets, dtype=np.int64))

    # 2. Coloring conflict-free + Gather-by-DOF completeness
    color_ids, color_offsets, colored_elems = _helm_core.color_elements(elem_dofs, n_dofs)
    assert color_ids.shape == (n_tets,)
    for c in range(len(color_offsets) - 1):
        bucket = colored_elems[color_offsets[c] : color_offsets[c + 1]]
        dofs_in_color = elem_dofs[bucket].ravel()
        assert len(dofs_in_color) == len(np.unique(dofs_in_color))

    dof_ptr, elem_ids, _ = _helm_core.build_gather_by_dof_map(elem_dofs, n_dofs)
    assert len(dof_ptr) == n_dofs + 1
    assert len(elem_ids) == n_tets * 6

    # 3. Heterogeneous complex materials: Rust columnar assembly vs FP64 golden reference
    rng = np.random.default_rng(99)
    eps_r = rng.uniform(1.0, 9.0, n_tets) - 1j * rng.uniform(0.0, 0.2, n_tets)
    inv_mu = rng.uniform(0.5, 1.5, n_tets) - 1j * rng.uniform(0.0, 0.05, n_tets)

    k_ref, m_ref, _, _, _ = assemble_nedelec_tet_reference(
        verts,
        tets,
        eps_r=eps_r,
        inv_mu_r=inv_mu,
        edges=edges,
        elem_dofs=elem_dofs,
        elem_signs=elem_signs,
    )

    first = _helm_core.assemble_nedelec_tet_csr(
        np.ascontiguousarray(verts),
        np.ascontiguousarray(tets),
        np.ascontiguousarray(elem_dofs),
        np.ascontiguousarray(elem_signs),
        np.ascontiguousarray(eps_r.real),
        np.ascontiguousarray(eps_r.imag),
        np.ascontiguousarray(inv_mu.real),
        np.ascontiguousarray(inv_mu.imag),
        n_dofs,
    )
    indptr, indices, k_re, k_im, m_re, m_im = first
    k_rs = _split_to_csr(indptr, indices, k_re, k_im, n_dofs)
    m_rs = _split_to_csr(indptr, indices, m_re, m_im, n_dofs)

    rel_k = float(spla.norm(k_rs - k_ref, ord="fro") / spla.norm(k_ref, ord="fro"))
    rel_m = float(spla.norm(m_rs - m_ref, ord="fro") / spla.norm(m_ref, ord="fro"))
    assert rel_k <= 1e-12, f"K mismatch vs golden reference: {rel_k}"
    assert rel_m <= 1e-12, f"M mismatch vs golden reference: {rel_m}"

    # 4. Five repeated parallel runs must be BIT-FOR-BIT identical
    for run in range(4):
        again = _helm_core.assemble_nedelec_tet_csr(
            np.ascontiguousarray(verts),
            np.ascontiguousarray(tets),
            np.ascontiguousarray(elem_dofs),
            np.ascontiguousarray(elem_signs),
            np.ascontiguousarray(eps_r.real),
            np.ascontiguousarray(eps_r.imag),
            np.ascontiguousarray(inv_mu.real),
            np.ascontiguousarray(inv_mu.imag),
            n_dofs,
        )
        for a, b in zip(first, again, strict=True):
            assert np.array_equal(a, b), f"Non-deterministic output on run {run + 2}"

    # 5. Split-SoA multi-column SpMM vs SciPy
    X = rng.standard_normal((n_dofs, 4)) + 1j * rng.standard_normal((n_dofs, 4))
    y_re, y_im = _helm_core.csr_spmm_soa_complex128(
        indptr,
        indices,
        k_re,
        k_im,
        np.ascontiguousarray(X.real),
        np.ascontiguousarray(X.imag),
    )
    Y_rs = y_re + 1j * y_im
    Y_ref = k_ref @ X
    spmm_err = float(np.linalg.norm(Y_rs - Y_ref) / np.linalg.norm(Y_ref))
    assert spmm_err <= 1e-12, f"SpMM mismatch: {spmm_err}"

    # 6. small_dense faer LS & harmonic Ritz check
    A_sm = rng.standard_normal((12, 6)) + 1j * rng.standard_normal((12, 6))
    B_sm = rng.standard_normal((12, 2)) + 1j * rng.standard_normal((12, 2))
    xr, xi = _helm_core.solve_small_ls_complex128(
        np.ascontiguousarray(A_sm.real),
        np.ascontiguousarray(A_sm.imag),
        np.ascontiguousarray(B_sm.real),
        np.ascontiguousarray(B_sm.imag),
    )
    x_ref, *_ = np.linalg.lstsq(A_sm, B_sm, rcond=None)
    ls_err = float(np.linalg.norm((xr + 1j * xi) - x_ref) / np.linalg.norm(x_ref))
    assert ls_err <= 1e-12, f"small_dense LS error: {ls_err}"

    pr, pi, lr, li = _helm_core.harmonic_ritz_vectors_complex128(
        np.ascontiguousarray(A_sm.real),
        np.ascontiguousarray(A_sm.imag),
        3,
    )
    assert pr.shape == (6, 3) and pi.shape == (6, 3)
    assert lr.shape == (3,) and li.shape == (3,)
    assert np.all(np.isfinite(lr + 1j * li))

    # 7. Gmsh .msh v4.1 ASCII parser smoke test
    msh = tmp_path / "single.msh"
    msh.write_text(
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n"
        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n"
        "$Elements\n1 1 1 1\n3 42 4 1\n1 1 2 3 4\n$EndElements\n",
        encoding="utf-8",
    )
    mv, mt, mtags = _helm_core.read_gmsh_v41_tet_mesh(str(msh))
    assert mv.shape == (4, 3)
    assert np.array_equal(mt, np.array([[0, 1, 2, 3]], dtype=np.int64))
    assert np.array_equal(mtags, np.array([42], dtype=np.int64))
