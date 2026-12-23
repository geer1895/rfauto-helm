"""Opt-in low-frequency stabilized mixed ``E-phi`` 3D FEM (`LowFreqEPhiSystem`).

Addresses the classic curl-curl low-frequency breakdown (`k0 -> 0`) in broadband DC-to-GHz
packaging, interconnect, and PDN sweeps by enforcing the weak Gauss divergence constraint
``div(eps E) = 0`` via a Lagrange-multiplier scalar potential ``phi``:

    [[K - k0^2 M + j k0 M_port,  alpha * C_eps^T],
     [alpha * C_eps,             0              ]]  [E; phi] = [rhs; 0]

Supports both `p=1` (`P1` scalar) and `p=2` (`P2` scalar) on canonical boxes and arbitrary
multi-material, multi-port / lumped-port `tagged_mesh` geometries with `rayon`-parallel Rust
`C_eps` assembly (`ephi_asm.rs`) and a sparse block-Schur preconditioner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.fem.nedelec_ref import (
    LOCAL_EDGES,
    assemble_nedelec_tet_reference,
    build_structured_tet_box,
)
from rfauto_helm.solver.bilin import bilin_batch_dot

ETA0_OHM = 376.730313668


def assemble_ephi_c_p1(
    vertices: np.ndarray,
    tets: np.ndarray,
    elem_edges: np.ndarray,
    elem_signs: np.ndarray,
    eps_vec: np.ndarray,
    n_edges: int,
    *,
    use_rust: bool = True,
) -> sparse.csr_matrix:
    """Assemble `p=1` mixed divergence matrix `C_eps[node_i, edge_j]` (Rust + Python gold ref)."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    ee = np.asarray(elem_edges, dtype=np.int64)
    es = np.asarray(elem_signs, dtype=np.float64)
    eps_c = np.asarray(eps_vec, dtype=np.complex128).ravel()
    n_verts = int(verts.shape[0])
    n_tets = int(tets_a.shape[0])

    if use_rust and n_tets > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_ephi_c_p1_rs", None)
            if rs_fn is not None:
                out = rs_fn(
                    np.ascontiguousarray(verts, dtype=np.float64),
                    np.ascontiguousarray(tets_a, dtype=np.int64),
                    np.ascontiguousarray(ee, dtype=np.int64),
                    np.ascontiguousarray(es, dtype=np.float64),
                    np.ascontiguousarray(eps_c.real, dtype=np.float64),
                    np.ascontiguousarray(eps_c.imag, dtype=np.float64),
                )
                return sparse.csr_matrix(
                    (out["val_re"] + 1j * out["val_im"], out["indices"], out["indptr"]),
                    shape=(n_verts, int(n_edges)),
                    dtype=np.complex128,
                )
        except ImportError:
            pass

    rows_c: list[int] = []
    cols_c: list[int] = []
    vals_c: list[complex] = []
    for e in range(n_tets):
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        for i_loc in range(4):
            gn = int(nd[i_loc])
            gi = grad_l[i_loc]
            for e_loc, (a, b) in enumerate(LOCAL_EDGES):
                ge = int(ee[e, e_loc])
                sgn = float(es[e, e_loc])
                val = eps_c[e] * sgn * (vol * 0.25) * float(np.dot(gi, grad_l[b] - grad_l[a]))
                rows_c.append(gn)
                cols_c.append(ge)
                vals_c.append(complex(val))
    C_full = sparse.csr_matrix(
        (np.asarray(vals_c, dtype=np.complex128), (np.asarray(rows_c), np.asarray(cols_c))),
        shape=(n_verts, int(n_edges)),
        dtype=np.complex128,
    )
    C_full.sum_duplicates()
    return C_full


def assemble_ephi_c_p2(
    vertices: np.ndarray,
    tets: np.ndarray,
    edges: np.ndarray,
    elem_dofs: np.ndarray,
    elem_signs: np.ndarray,
    eps_vec: np.ndarray,
    n_dofs: int,
    *,
    use_rust: bool = True,
) -> sparse.csr_matrix:
    """Assemble `p=2` mixed divergence matrix `C_eps[sca_i, dof_j]` (Rust + Python gold ref)."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    edges_a = np.asarray(edges, dtype=np.int64)
    edofs = np.asarray(elem_dofs, dtype=np.int64)
    esigns = np.asarray(elem_signs, dtype=np.float64)
    eps_c = np.asarray(eps_vec, dtype=np.complex128).ravel()
    n_verts = int(verts.shape[0])
    n_edges = int(edges_a.shape[0])
    n_sca = n_verts + n_edges
    n_tets = int(tets_a.shape[0])

    if use_rust and n_tets > 0:
        try:
            from rfauto_helm import _helm_core

            rs_fn = getattr(_helm_core, "assemble_ephi_c_p2_rs", None)
            if rs_fn is not None:
                out = rs_fn(
                    np.ascontiguousarray(verts, dtype=np.float64),
                    np.ascontiguousarray(tets_a, dtype=np.int64),
                    np.ascontiguousarray(edges_a, dtype=np.int64),
                    np.ascontiguousarray(edofs, dtype=np.int64),
                    np.ascontiguousarray(esigns, dtype=np.float64),
                    np.ascontiguousarray(eps_c.real, dtype=np.float64),
                    np.ascontiguousarray(eps_c.imag, dtype=np.float64),
                )
                return sparse.csr_matrix(
                    (out["val_re"] + 1j * out["val_im"], out["indices"], out["indptr"]),
                    shape=(n_sca, int(n_dofs)),
                    dtype=np.complex128,
                )
        except ImportError:
            pass

    from rfauto_helm.fem.curved_tet_p2 import _KEAST_11_PTS, _KEAST_11_WTS
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES

    edge_lookup: dict[tuple[int, int], int] = {
        (int(edges_a[ei, 0]), int(edges_a[ei, 1])): ei for ei in range(n_edges)
    }
    rows_c: list[int] = []
    cols_c: list[int] = []
    vals_c: list[complex] = []
    pts_b = _KEAST_11_PTS
    wts_b = _KEAST_11_WTS
    n_q = int(wts_b.size)

    for e in range(n_tets):
        nd = tets_a[e]
        vs = verts[nd]
        mat = np.ones((4, 4), dtype=np.float64)
        mat[:, 1:] = vs
        vol = abs(float(np.linalg.det(mat))) / 6.0
        grad_l = np.linalg.inv(mat)[1:, :].T
        phi = np.zeros((20, n_q, 3), dtype=np.float64)
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            s = float(esigns[e, loc])
            phi[loc] = s * (pts_b[:, a : a + 1] * grad_l[b] - pts_b[:, b : b + 1] * grad_l[a])
            i0, i1 = (a, b) if int(nd[a]) < int(nd[b]) else (b, a)
            phi[6 + loc] = pts_b[:, i0 : i0 + 1] * grad_l[i1] + pts_b[:, i1 : i1 + 1] * grad_l[i0]
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            i0, i1, i2 = sorted((a, b, c), key=lambda k: int(nd[k]))
            l0, l1, l2 = pts_b[:, i0 : i0 + 1], pts_b[:, i1 : i1 + 1], pts_b[:, i2 : i2 + 1]
            g0, g1, g2 = grad_l[i0], grad_l[i1], grad_l[i2]
            phi[12 + 2 * fl] = l0 * (l1 * g2 - l2 * g1)
            phi[12 + 2 * fl + 1] = l1 * (l2 * g0 - l0 * g2)

        g_psi = np.zeros((10, n_q, 3), dtype=np.float64)
        sca_dofs = np.empty(10, dtype=np.int64)
        for i_loc in range(4):
            g_psi[i_loc] = (4.0 * pts_b[:, i_loc : i_loc + 1] - 1.0) * grad_l[i_loc]
            sca_dofs[i_loc] = int(nd[i_loc])
        for loc, (a, b) in enumerate(LOCAL_EDGES):
            g_psi[4 + loc] = 4.0 * (
                pts_b[:, b : b + 1] * grad_l[a] + pts_b[:, a : a + 1] * grad_l[b]
            )
            u, v = int(nd[a]), int(nd[b])
            key = (u, v) if u < v else (v, u)
            sca_dofs[4 + loc] = n_verts + edge_lookup[key]

        wq = (eps_c[e] * vol) * wts_b
        c_loc = np.einsum("q,iqc,jqc->ij", wq, g_psi, phi, optimize=True)
        gd = edofs[e]
        for i_loc in range(10):
            gs = int(sca_dofs[i_loc])
            for j_loc in range(20):
                dv = complex(c_loc[i_loc, j_loc])
                if abs(dv) > 1e-30:
                    rows_c.append(gs)
                    cols_c.append(int(gd[j_loc]))
                    vals_c.append(dv)

    C_full = sparse.csr_matrix(
        (np.asarray(vals_c, dtype=np.complex128), (np.asarray(rows_c), np.asarray(cols_c))),
        shape=(n_sca, int(n_dofs)),
        dtype=np.complex128,
    )
    C_full.sum_duplicates()
    return C_full


@dataclass(slots=True)
class LowFreqEPhiSystem:
    """Stabilized saddle-point 3D ``E-phi`` operator well-conditioned from DC/kHz to GHz."""

    n_free_edges: int
    n_free_nodes: int
    K_aug: sparse.csr_matrix
    M_aug: sparse.csr_matrix
    C_aug: sparse.csr_matrix
    M_port_aug: sparse.csr_matrix
    rhs_aug: np.ndarray
    alpha_scale: float = 1.0
    port_z_refs: np.ndarray | None = None
    K_f: sparse.csr_matrix | None = None
    M_f: sparse.csr_matrix | None = None
    C_f: sparse.csr_matrix | None = None
    M_port_f: sparse.csr_matrix | None = None

    @property
    def n_total_dofs(self) -> int:
        return self.n_free_edges + self.n_free_nodes

    @property
    def n_ports(self) -> int:
        return int(self.rhs_aug.shape[1]) if self.rhs_aug.ndim == 2 else 1

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        return (
            self.K_aug
            - (k0**2) * self.M_aug
            + float(self.alpha_scale) * self.C_aug
            + (1j * k0) * self.M_port_aug
        ).tocsr()

    def build_block_schur_preconditioner(self, freq_hz: float) -> spla.LinearOperator:
        """Build Augmented-Lagrangian block-Schur preconditioner `P_AL^{-1}` (Benzi-Olshanskii).

        Augments `(1,1)` with `gamma * B^T W_phi^{-1} B` so the operator is exact on `ker(B)`
        (both solenoidal curl modes AND multi-conductor TEM cohomology modes down to 1 Hz)
        while collapsing the Schur complement to `gamma^{-1} W_phi` (`~2-6` GMRES iters).
        """
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        n_fe = self.n_free_edges
        n_fn = self.n_free_nodes
        n_tot = n_fe + n_fn

        if (
            self.K_f is not None
            and self.M_f is not None
            and self.C_f is not None
            and self.M_port_f is not None
        ):
            K_f = self.K_f
            M_f = self.M_f
            B_mat = (float(self.alpha_scale) * self.C_f).tocsr()
            Mp_f = self.M_port_f
        else:
            K_f = self.K_aug[:n_fe, :n_fe].tocsr()
            M_f = self.M_aug[:n_fe, :n_fe].tocsr()
            B_mat = (float(self.alpha_scale) * self.C_aug[n_fe:, :n_fe]).tocsr()
            Mp_f = self.M_port_aug[:n_fe, :n_fe].tocsr()

        A_ee = (K_f - (k0**2) * M_f + (1j * k0) * Mp_f).tocsc()
        if n_fn == 0:
            A_lu = spla.splu(A_ee)
            return spla.LinearOperator(
                shape=(n_tot, n_tot),
                matvec=lambda v: np.asarray(A_lu.solve(v), dtype=np.complex128),
                dtype=np.complex128,
            )

        BT = B_mat.T.tocsr()
        row_sq = np.asarray(B_mat.multiply(B_mat.conj()).sum(axis=1)).ravel().real
        w_phi = np.maximum(row_sq, 1e-30)
        k_diag = np.abs(K_f.diagonal())
        nz_k = k_diag[k_diag > 0.0]
        k_scale = max(float(np.median(nz_k)) if nz_k.size > 0 else 1.0, 1.0)
        gamma_al = 1e2 * k_scale
        A_aug = (A_ee + gamma_al * (BT @ sparse.diags(1.0 / w_phi, format="csr") @ B_mat)).tocsc()
        A_aug_lu = spla.splu(A_aug)

        def _matvec(v: np.ndarray) -> np.ndarray:
            vc = np.asarray(v, dtype=np.complex128).ravel()
            r_e = vc[:n_fe]
            r_p = vc[n_fe:]
            re_hat = r_e + gamma_al * (BT @ (r_p / w_phi))
            y_e = A_aug_lu.solve(re_hat)
            z_p = gamma_al * ((B_mat @ y_e - r_p) / w_phi)
            z_e = A_aug_lu.solve(re_hat - BT @ z_p)
            return np.concatenate([z_e, z_p])

        return spla.LinearOperator(
            shape=(n_tot, n_tot), matvec=_matvec, dtype=np.complex128
        )

    def solve_at_freq(
        self,
        freq_hz: float,
        *,
        method: str = "auto",
        tol: float = 1e-10,
        maxiter: int = 200,
    ) -> dict[str, Any]:
        """Solve multi-port `E-phi` system at `freq_hz` (`direct` or `schur_gmres`)."""
        A = self.assemble(freq_hz)
        B = np.asarray(self.rhs_aug, dtype=np.complex128)
        if B.ndim == 1:
            B = B[:, np.newaxis]
        n_cols = int(B.shape[1])

        eff_method = "direct" if method == "auto" else str(method)
        if eff_method == "direct":
            X = spla.spsolve(A.tocsc(), B)
            if X.ndim == 1:
                X = X[:, np.newaxis]
            iters = 0
        elif eff_method == "schur_gmres":
            M_pre = self.build_block_schur_preconditioner(freq_hz)
            X = np.empty_like(B)
            iters = 0
            for c in range(n_cols):
                it_cnt = [0]

                def _cb(_rk: Any, _cnt: list[int] = it_cnt) -> None:
                    _cnt[0] += 1

                xc, info = spla.gmres(
                    A,
                    B[:, c],
                    M=M_pre,
                    rtol=tol,
                    atol=0.0,
                    restart=40,
                    maxiter=maxiter,
                    callback=_cb,
                    callback_type="pr_norm",
                )
                iters += it_cnt[0]
                if info != 0:
                    xc = spla.spsolve(A.tocsc(), B[:, c])
                X[:, c] = xc
        else:
            raise ValueError(f"Unknown E-phi solve method {method!r}")

        R = B - A @ X
        b_norm = max(float(np.linalg.norm(B)), 1e-30)
        rel_res = float(np.linalg.norm(R)) / b_norm

        # Strictly non-conjugate bilinear port reaction matrix `R_port = B^T X` (ZERO .vdot!)
        R_port = bilin_batch_dot(B, X)
        k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
        # For lumped-port normalized excitation b_p with port admittance Y_p = j k0 M_p:
        # S_ij = delta_ij - 2 j k0 (b_i^T x_j)
        S_mat = np.eye(n_cols, dtype=np.complex128) - (2.0j * k0) * R_port
        return {
            "freq_hz": float(freq_hz),
            "solution": X,
            "rel_residual": rel_res,
            "method": eff_method,
            "gmres_iters": iters,
            "reaction_matrix": R_port,
            "s_matrix": S_mat,
        }


def build_low_freq_ephi_box(
    *,
    nx: int = 2,
    ny: int = 2,
    nz: int = 3,
    lx: float = 0.010,
    ly: float = 0.005,
    lz: float = 0.010,
    eps_r: float = 4.0,
    use_rust: bool = True,
) -> LowFreqEPhiSystem:
    """Build a canonical dielectric-filled 3D box using stabilized mixed ``E-phi`` FEM."""
    verts, tets = build_structured_tet_box(nx, ny, nz, lx, ly, lz, mirror_symmetric=True)
    n_tets = int(tets.shape[0])
    eps_vec = np.full(n_tets, eps_r, dtype=np.complex128)
    imu_vec = np.ones(n_tets, dtype=np.complex128)
    K_e, M_e, elem_edges, elem_signs, edges = assemble_nedelec_tet_reference(
        verts, tets, eps_r=eps_vec, inv_mu_r=imu_vec
    )
    n_edges = int(edges.shape[0])
    C_full = assemble_ephi_c_p1(
        verts, tets, elem_edges, elem_signs, eps_vec, n_edges, use_rust=use_rust
    )

    tol = 1e-9
    on_pec_node = (
        (np.abs(verts[:, 0]) <= tol)
        | (np.abs(verts[:, 0] - lx) <= tol)
        | (np.abs(verts[:, 1]) <= tol)
        | (np.abs(verts[:, 1] - ly) <= tol)
    )
    on_pec_edge = on_pec_node[edges[:, 0]] & on_pec_node[edges[:, 1]]
    free_e = np.flatnonzero(~on_pec_edge)
    free_n = np.flatnonzero(~on_pec_node)

    K_f = K_e[free_e, :][:, free_e].tocsr()
    M_f = M_e[free_e, :][:, free_e].tocsr()
    C_f = C_full[free_n, :][:, free_e].tocsr()

    n_fe, n_fn = int(free_e.size), int(free_n.size)
    Z_nn = sparse.csr_matrix((n_fn, n_fn), dtype=np.complex128)
    Z_en = sparse.csr_matrix((n_fe, n_fn), dtype=np.complex128)
    Z_ee = sparse.csr_matrix((n_fe, n_fe), dtype=np.complex128)

    K_aug = sparse.bmat([[K_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    M_aug = sparse.bmat([[M_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    C_aug = sparse.bmat([[Z_ee, C_f.T], [C_f, Z_nn]], format="csr")

    p1_edges = (np.abs(verts[edges[:, 0], 2]) <= tol) & (np.abs(verts[edges[:, 1], 2]) <= tol)
    p2_edges = (np.abs(verts[edges[:, 0], 2] - lz) <= tol) & (
        np.abs(verts[edges[:, 1], 2] - lz) <= tol
    )
    p1_f = p1_edges[free_e]
    p2_f = p2_edges[free_e]
    mp_diag = np.zeros(n_fe + n_fn, dtype=np.complex128)
    mp_diag[:n_fe] = (p1_f | p2_f).astype(np.complex128) * (lx * ly / max(n_fe, 1))
    M_port_aug = sparse.diags(mp_diag, format="csr")
    M_port_f = M_port_aug[:n_fe, :n_fe].tocsr()

    rhs = np.zeros((n_fe + n_fn, 1), dtype=np.complex128)
    rhs[:n_fe, 0] = p1_f.astype(np.complex128)
    return LowFreqEPhiSystem(
        n_free_edges=n_fe,
        n_free_nodes=n_fn,
        K_aug=K_aug,
        M_aug=M_aug,
        C_aug=C_aug,
        M_port_aug=M_port_aug,
        rhs_aug=rhs,
        K_f=K_f,
        M_f=M_f,
        C_f=C_f,
        M_port_f=M_port_f,
    )


def build_low_freq_ephi_p2_box(
    *,
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
    lx: float = 0.010,
    ly: float = 0.005,
    lz: float = 0.010,
    eps_r: float = 4.0,
    use_rust: bool = True,
) -> LowFreqEPhiSystem:
    """Build stabilized `p=2` mixed `E-phi` 3D box (full `p=2` Nedelec + `P2` scalar field)."""
    from rfauto_helm import _helm_core
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs

    verts, tets = build_structured_tet_box(nx, ny, nz, lx, ly, lz, mirror_symmetric=True)
    n_tets = int(tets.shape[0])
    n_verts = int(verts.shape[0])
    edges, _, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
    n_edges = int(edges.shape[0])

    eps_d = np.full((n_tets, 3), eps_r, dtype=np.float64)
    imu_d = np.ones((n_tets, 3), dtype=np.float64)
    z_d = np.zeros_like(eps_d)
    out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
        np.ascontiguousarray(verts, dtype=np.float64),
        np.ascontiguousarray(tets, dtype=np.int64),
        np.ascontiguousarray(elem_dofs, dtype=np.int64),
        np.ascontiguousarray(elem_signs, dtype=np.float64),
        int(n_dofs),
        eps_d,
        z_d,
        imu_d,
        z_d,
    )
    K_e = sparse.csr_matrix(
        (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )
    M_e = sparse.csr_matrix(
        (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_dofs, n_dofs)
    )

    eps_vec = np.full(n_tets, eps_r, dtype=np.complex128)
    C_full = assemble_ephi_c_p2(
        verts, tets, edges, elem_dofs, elem_signs, eps_vec, n_dofs, use_rust=use_rust
    )
    n_sca = n_verts + n_edges

    tol = 1e-9

    def _same_pec_wall(pts: np.ndarray) -> np.ndarray:
        return (
            np.all(np.abs(pts[:, :, 0]) <= tol, axis=1)
            | np.all(np.abs(pts[:, :, 0] - lx) <= tol, axis=1)
            | np.all(np.abs(pts[:, :, 1]) <= tol, axis=1)
            | np.all(np.abs(pts[:, :, 1] - ly) <= tol, axis=1)
        )

    on_pec_node = (
        (np.abs(verts[:, 0]) <= tol)
        | (np.abs(verts[:, 0] - lx) <= tol)
        | (np.abs(verts[:, 1]) <= tol)
        | (np.abs(verts[:, 1] - ly) <= tol)
    )
    on_pec_edge = _same_pec_wall(verts[edges])
    on_pec_dof = np.zeros(n_dofs, dtype=bool)
    on_pec_dof[:n_edges] = on_pec_edge
    on_pec_dof[n_edges : 2 * n_edges] = on_pec_edge
    for e in range(n_tets):
        nd = tets[e]
        for fl, (a, b, c) in enumerate(LOCAL_FACES):
            tri_pts = verts[[nd[a], nd[b], nd[c]]][None, :, :]
            if bool(_same_pec_wall(tri_pts)[0]):
                on_pec_dof[int(elem_dofs[e, 12 + 2 * fl])] = True
                on_pec_dof[int(elem_dofs[e, 12 + 2 * fl + 1])] = True

    on_pec_sca = np.zeros(n_sca, dtype=bool)
    on_pec_sca[:n_verts] = on_pec_node
    on_pec_sca[n_verts:] = on_pec_edge

    free_e = np.flatnonzero(~on_pec_dof)
    free_n = np.flatnonzero(~on_pec_sca)

    K_f = K_e[free_e, :][:, free_e].tocsr()
    M_f = M_e[free_e, :][:, free_e].tocsr()
    C_f = C_full[free_n, :][:, free_e].tocsr()
    n_fe, n_fn = int(free_e.size), int(free_n.size)
    Z_nn = sparse.csr_matrix((n_fn, n_fn), dtype=np.complex128)
    Z_en = sparse.csr_matrix((n_fe, n_fn), dtype=np.complex128)
    Z_ee = sparse.csr_matrix((n_fe, n_fe), dtype=np.complex128)

    K_aug = sparse.bmat([[K_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    M_aug = sparse.bmat([[M_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    C_aug = sparse.bmat([[Z_ee, C_f.T], [C_f, Z_nn]], format="csr")

    p1_edges = (np.abs(verts[edges[:, 0], 2]) <= tol) & (np.abs(verts[edges[:, 1], 2]) <= tol)
    p2_edges = (np.abs(verts[edges[:, 0], 2] - lz) <= tol) & (
        np.abs(verts[edges[:, 1], 2] - lz) <= tol
    )
    p1_full = np.zeros(n_dofs, dtype=bool)
    p2_full = np.zeros(n_dofs, dtype=bool)
    p1_full[:n_edges] = p1_edges
    p2_full[:n_edges] = p2_edges
    p1_f = p1_full[free_e]
    p2_f = p2_full[free_e]
    mp_diag = np.zeros(n_fe + n_fn, dtype=np.complex128)
    mp_diag[:n_fe] = (p1_f | p2_f).astype(np.complex128) * (lx * ly / max(n_fe, 1))
    M_port_aug = sparse.diags(mp_diag, format="csr")
    M_port_f = M_port_aug[:n_fe, :n_fe].tocsr()

    rhs = np.zeros((n_fe + n_fn, 1), dtype=np.complex128)
    rhs[:n_fe, 0] = p1_f.astype(np.complex128)
    return LowFreqEPhiSystem(
        n_free_edges=n_fe,
        n_free_nodes=n_fn,
        K_aug=K_aug,
        M_aug=M_aug,
        C_aug=C_aug,
        M_port_aug=M_port_aug,
        rhs_aug=rhs,
        K_f=K_f,
        M_f=M_f,
        C_f=C_f,
        M_port_f=M_port_f,
    )


def build_low_freq_ephi_from_tagged_mesh(
    mesh: dict[str, Any],
    materials_by_tag: dict[int, Any],
    boundaries_by_tag: dict[int, Any],
    *,
    order: int = 2,
    alpha_scale: float | None = None,
    use_rust: bool = True,
) -> LowFreqEPhiSystem:
    """Build stabilized `E-phi` saddle-point system on ANY multi-material, multi-port `tagged_mesh`.

    Supports both `order=1` (`P1` scalar) and `order=2` (`P2` scalar), PEC walls, lumped ports,
    and waveport apertures with zero low-frequency breakdown down to DC/kHz.
    """
    from rfauto_helm import _helm_core
    from rfauto_helm.fem.mesh_solver_3d import _assemble_surface_mass_on_tris
    from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs

    if order not in (1, 2):
        raise ValueError(f"order must be 1 or 2, got {order}")

    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float64)
    tets = np.ascontiguousarray(mesh["tets"], dtype=np.int64)
    tet_tags = np.asarray(mesh["tet_tags"], dtype=np.int64)
    tris = np.ascontiguousarray(mesh["tris"], dtype=np.int64)
    tri_tags = np.asarray(mesh["tri_tags"], dtype=np.int64)
    n_tets = int(tets.shape[0])
    n_verts = int(verts.shape[0])

    # Per-tet complex permittivity & inverse permeability
    eps_vec = np.ones(n_tets, dtype=np.complex128)
    imu_vec = np.ones(n_tets, dtype=np.complex128)
    for e in range(n_tets):
        ms = materials_by_tag.get(int(tet_tags[e]))
        if ms is not None:
            er = float(getattr(ms, "eps_r", 1.0))
            td = float(getattr(ms, "tan_delta", 0.0))
            mr = float(getattr(ms, "mu_r", 1.0))
            eps_vec[e] = complex(er, -er * td)
            imu_vec[e] = complex(1.0 / max(mr, 1e-12), 0.0)

    # Characteristic element size for balanced saddle-point scaling alpha = 1 / h_char^2
    v_span = np.ptp(verts, axis=0)
    h_char = max(float(np.mean(v_span)) / max(n_tets ** (1.0 / 3.0), 1.0), 1e-6)
    eff_alpha = float(alpha_scale) if alpha_scale is not None else float(1.0 / (h_char * h_char))

    # Map boundary triangles -> owning tet
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    lookup_fn = getattr(_helm_core, "lookup_tri_owners_rs", None)
    if lookup_fn is not None and tris.shape[0] > 0:
        owners = np.asarray(lookup_fn(tets, tris), dtype=np.int64)
        for ti in range(tris.shape[0]):
            if owners[ti] >= 0:
                sf = sorted((int(tris[ti, 0]), int(tris[ti, 1]), int(tris[ti, 2])))
                tri_to_tet[(sf[0], sf[1], sf[2])] = int(owners[ti])
    else:
        for e in range(n_tets):
            nd = tets[e]
            for a, b, c in LOCAL_FACES:
                sf = sorted((int(nd[a]), int(nd[b]), int(nd[c])))
                tri_to_tet[(sf[0], sf[1], sf[2])] = e

    if order == 1:
        K_e, M_e, elem_edges, elem_signs_1, edges = assemble_nedelec_tet_reference(
            verts, tets, eps_r=eps_vec, inv_mu_r=imu_vec
        )
        n_edges = int(edges.shape[0])
        n_dofs = n_edges
        n_sca = n_verts
        C_full = assemble_ephi_c_p1(
            verts, tets, elem_edges, elem_signs_1, eps_vec, n_edges, use_rust=use_rust
        )
        edge_lookup = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}
        on_pec_dof = np.zeros(n_dofs, dtype=bool)
        on_pec_sca = np.zeros(n_sca, dtype=bool)
        for tag, bspec in boundaries_by_tag.items():
            if getattr(bspec, "kind", "") != "pec":
                continue
            for row in tris[tri_tags == tag]:
                v0, v1, v2 = int(row[0]), int(row[1]), int(row[2])
                on_pec_sca[[v0, v1, v2]] = True
                for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                    eid = edge_lookup.get((a, b) if a < b else (b, a))
                    if eid is not None:
                        on_pec_dof[eid] = True

        M_ports = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
        port_cols: list[tuple[int, np.ndarray, float]] = []
        mid_bary = ((0.5, 0.5, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5))
        for tag, bspec in sorted(boundaries_by_tag.items()):
            bkind = getattr(bspec, "kind", "")
            if bkind not in ("lumped_port", "waveport"):
                continue
            t_sel = tris[tri_tags == tag]
            if t_sel.shape[0] == 0:
                continue
            z_ref = float(getattr(bspec, "z_ref_ohm", None) or 50.0)
            pidx = getattr(bspec, "port_index", None)
            p_ord = int(pidx) if pidx is not None else len(port_cols)
            if bkind == "lumped_port":
                lh = float(getattr(bspec, "lumped_height_m", 1.0))
                lw = max(float(getattr(bspec, "lumped_width_m", 1.0)), 1e-12)
                wt = (ETA0_OHM / z_ref) * (lh / lw)
            else:
                wt = ETA0_OHM / z_ref
            pol_raw = getattr(bspec, "port_axis_dir", None)
            pol_u = None
            if pol_raw is not None:
                pv = np.asarray(pol_raw, dtype=np.float64).ravel()
                pn = float(np.linalg.norm(pv))
                if pn > 1e-18:
                    pol_u = pv / pn

            # Exact 3-pt mid-edge quadrature of 2D Whitney `p=1` surface mass (`O(1)` scaled)
            mp_r: list[int] = []
            mp_c: list[int] = []
            mp_v: list[complex] = []
            b_p = np.zeros(n_dofs, dtype=np.complex128)
            total_area = 0.0
            tri_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = []
            for row in t_sel:
                i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
                p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                nv = np.cross(p1 - p0, p2 - p0)
                nl = float(np.linalg.norm(nv))
                if nl <= 1e-24:
                    continue
                area = 0.5 * nl
                total_area += area
                n_hat = nv / nl
                grads = np.array(
                    [
                        np.cross(n_hat, p2 - p1) / nl,
                        np.cross(n_hat, p0 - p2) / nl,
                        np.cross(n_hat, p1 - p0) / nl,
                    ],
                    dtype=np.float64,
                )
                eids = np.empty(3, dtype=np.int64)
                esgn = np.empty(3, dtype=np.float64)
                for loc, (u, v) in enumerate(((i0, i1), (i1, i2), (i2, i0))):
                    eids[loc] = edge_lookup[(u, v) if u < v else (v, u)]
                    esgn[loc] = 1.0 if u < v else -1.0
                tri_cache.append((eids, esgn, grads, area, n_hat))

            b_scale = float(np.sqrt(max(wt, 1e-30) / max(total_area, 1e-30)))
            edge_pairs = ((0, 1), (1, 2), (2, 0))
            for eids, esgn, grads, area, n_hat in tri_cache:
                wq = (area / 3.0) * wt
                pt = None
                if pol_u is not None:
                    p_proj = pol_u - float(np.dot(pol_u, n_hat)) * n_hat
                    pn = float(np.linalg.norm(p_proj))
                    if pn > 1e-12:
                        pt = p_proj / pn
                m3 = np.zeros((3, 3), dtype=np.float64)
                for lb in mid_bary:
                    ws = np.empty((3, 3), dtype=np.float64)
                    for loc, (la, lb_i) in enumerate(edge_pairs):
                        ws[loc] = esgn[loc] * (lb[la] * grads[lb_i] - lb[lb_i] * grads[la])
                    if pt is not None:
                        proj = ws @ pt
                        m3 += wq * np.outer(proj, proj)
                        b_p[eids] += (area / 3.0) * b_scale * proj
                    else:
                        m3 += wq * (ws @ ws.T)
                        b_p[eids] += (area / 3.0) * b_scale * np.sum(ws, axis=1)
                for a_i in range(3):
                    for b_i in range(3):
                        if m3[a_i, b_i] != 0.0:
                            mp_r.append(int(eids[a_i]))
                            mp_c.append(int(eids[b_i]))
                            mp_v.append(complex(m3[a_i, b_i]))
            Mp_one = sparse.csr_matrix(
                (mp_v, (mp_r, mp_c)), shape=(n_dofs, n_dofs), dtype=np.complex128
            )
            Mp_one.sum_duplicates()
            M_ports = (M_ports + Mp_one).tocsr()
            port_cols.append((p_ord, b_p, z_ref))
    else:
        edges, faces, elem_dofs, elem_signs, n_dofs = extract_tet_p2_dofs(tets)
        n_edges = int(edges.shape[0])
        n_sca = n_verts + n_edges
        eps_d = np.repeat(eps_vec[:, np.newaxis], 3, axis=1)
        imu_d = np.repeat(imu_vec[:, np.newaxis], 3, axis=1)
        out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
            verts,
            tets,
            np.ascontiguousarray(elem_dofs, dtype=np.int64),
            np.ascontiguousarray(elem_signs, dtype=np.float64),
            int(n_dofs),
            np.ascontiguousarray(eps_d.real, dtype=np.float64),
            np.ascontiguousarray(eps_d.imag, dtype=np.float64),
            np.ascontiguousarray(imu_d.real, dtype=np.float64),
            np.ascontiguousarray(imu_d.imag, dtype=np.float64),
        )
        K_e = sparse.csr_matrix(
            (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]),
            shape=(n_dofs, n_dofs),
        )
        M_e = sparse.csr_matrix(
            (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]),
            shape=(n_dofs, n_dofs),
        )
        C_full = assemble_ephi_c_p2(
            verts, tets, edges, elem_dofs, elem_signs, eps_vec, n_dofs, use_rust=use_rust
        )
        edge_lookup = {(int(edges[i, 0]), int(edges[i, 1])): i for i in range(n_edges)}
        face_lookup = {
            (int(faces[i, 0]), int(faces[i, 1]), int(faces[i, 2])): i
            for i in range(faces.shape[0])
        }
        on_pec_dof = np.zeros(n_dofs, dtype=bool)
        on_pec_sca = np.zeros(n_sca, dtype=bool)
        for tag, bspec in boundaries_by_tag.items():
            if getattr(bspec, "kind", "") != "pec":
                continue
            for row in tris[tri_tags == tag]:
                v0, v1, v2 = int(row[0]), int(row[1]), int(row[2])
                on_pec_sca[[v0, v1, v2]] = True
                for a, b in ((v0, v1), (v1, v2), (v2, v0)):
                    eid = edge_lookup.get((a, b) if a < b else (b, a))
                    if eid is not None:
                        on_pec_dof[eid] = True
                        on_pec_dof[n_edges + eid] = True
                        on_pec_sca[n_verts + eid] = True
                fkey = tuple(sorted((v0, v1, v2)))
                fid = face_lookup.get((fkey[0], fkey[1], fkey[2]))
                if fid is not None:
                    on_pec_dof[2 * n_edges + 2 * fid] = True
                    on_pec_dof[2 * n_edges + 2 * fid + 1] = True

        M_ports = sparse.csr_matrix((n_dofs, n_dofs), dtype=np.complex128)
        port_cols = []
        for tag, bspec in sorted(boundaries_by_tag.items()):
            bkind = getattr(bspec, "kind", "")
            if bkind not in ("lumped_port", "waveport"):
                continue
            t_sel = tris[tri_tags == tag]
            if t_sel.shape[0] == 0:
                continue
            z_ref = float(getattr(bspec, "z_ref_ohm", None) or 50.0)
            pidx = getattr(bspec, "port_index", None)
            p_ord = int(pidx) if pidx is not None else len(port_cols)
            if bkind == "lumped_port":
                lh = float(getattr(bspec, "lumped_height_m", 1.0))
                lw = max(float(getattr(bspec, "lumped_width_m", 1.0)), 1e-12)
                wt = (ETA0_OHM / z_ref) * (lh / lw)
            else:
                wt = ETA0_OHM / z_ref
            Mp, bp = _assemble_surface_mass_on_tris(
                verts,
                tets,
                elem_dofs,
                elem_signs,
                n_dofs,
                tri_to_tet,
                t_sel,
                weight_scalar=wt,
                pol_dir=getattr(bspec, "port_axis_dir", None),
                emit_lumped_rhs=True,
                use_rust=use_rust,
            )
            assert bp is not None
            M_ports = (M_ports + Mp).tocsr()
            port_cols.append((p_ord, bp, z_ref))

    port_cols.sort(key=lambda it: it[0])
    free_e = np.flatnonzero(~on_pec_dof)
    free_n = np.flatnonzero(~on_pec_sca)
    K_f = K_e[free_e, :][:, free_e].tocsr()
    M_f = M_e[free_e, :][:, free_e].tocsr()
    C_f = C_full[free_n, :][:, free_e].tocsr()
    M_port_f = M_ports[free_e, :][:, free_e].tocsr()

    n_fe, n_fn = int(free_e.size), int(free_n.size)
    Z_nn = sparse.csr_matrix((n_fn, n_fn), dtype=np.complex128)
    Z_en = sparse.csr_matrix((n_fe, n_fn), dtype=np.complex128)
    Z_ee = sparse.csr_matrix((n_fe, n_fe), dtype=np.complex128)
    K_aug = sparse.bmat([[K_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    M_aug = sparse.bmat([[M_f, Z_en], [Z_en.T, Z_nn]], format="csr")
    C_aug = sparse.bmat([[Z_ee, C_f.T], [C_f, Z_nn]], format="csr")
    M_port_aug = sparse.bmat([[M_port_f, Z_en], [Z_en.T, Z_nn]], format="csr")

    n_p = len(port_cols)
    rhs_aug = np.zeros((n_fe + n_fn, max(n_p, 1)), dtype=np.complex128)
    z_refs = np.full(max(n_p, 1), 50.0, dtype=np.float64)
    for pi, (_, bp_full, zr) in enumerate(port_cols):
        rhs_aug[:n_fe, pi] = bp_full[free_e]
        z_refs[pi] = zr

    return LowFreqEPhiSystem(
        n_free_edges=n_fe,
        n_free_nodes=n_fn,
        K_aug=K_aug,
        M_aug=M_aug,
        C_aug=C_aug,
        M_port_aug=M_port_aug,
        rhs_aug=rhs_aug,
        alpha_scale=eff_alpha,
        port_z_refs=z_refs,
        K_f=K_f,
        M_f=M_f,
        C_f=C_f,
        M_port_f=M_port_f,
    )


__all__ = [
    "LowFreqEPhiSystem",
    "assemble_ephi_c_p1",
    "assemble_ephi_c_p2",
    "build_low_freq_ephi_box",
    "build_low_freq_ephi_from_tagged_mesh",
    "build_low_freq_ephi_p2_box",
]
