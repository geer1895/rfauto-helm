"""High-order `p=2..6` 3D $H(\text{curl})$ hexahedral sum-factorization & LOR preconditioning.

Clean-room Apache-2.0 implementation (zero GPL `MFEM` / LGPL `deal.II` / `Firedrake` code,
zero `.vdot(` — strictly non-conjugate complex-symmetric bilinear form):
- Exact 1D Gauss-Lobatto-Legendre (GLL) nodal Lagrange basis ``l_i`` and de Rham commuting
  histopolation edge-integral basis ``h_a(xi) = -sum_{i=0}^a l_i'(xi)`` on ``[-1, 1]``;
- Exact ``q = p + 1`` Gauss-Legendre quadrature (integrating degree ``<= 2p + 1`` exactly);
- Pure-Rust `rayon` split-SoA `O(p^4)` sum-factorization operator (`matrix_free.rs`);
- Low-Order Refined (LOR) conforming `p=1` GLL sub-grid sparse preconditioner sharing identical
  global line-integral DOFs (`P = I`, Pazner & Kolev 2021 spectral equivalence);
- Pure-NumPy/SciPy explicit-assembly FP64 golden reference (`<= 1e-12` parity across `p=2..6`)
  and honest `csr_bytes` vs `matrix_free_bytes` memory comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import bilin_dot


def compute_gll_nodes_and_weights(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 1D GLL nodes ``xi`` (length ``p+1``) and weights on ``[-1, 1]``."""
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if p == 1:
        return np.array([-1.0, 1.0], dtype=np.float64), np.array([1.0, 1.0], dtype=np.float64)

    # Interior GLL nodes are the roots of P'_p(x), found via Golub-Welsch / Newton polish
    # Initial Chebyshev-Lobatto guess, polished by Newton-Raphson to full FP64 machine precision
    k = np.arange(p + 1, dtype=np.float64)
    xi = -np.cos(np.pi * k / float(p))
    xi[0] = -1.0
    xi[-1] = 1.0

    # Evaluate Legendre polynomial P_p(x) and its derivatives via exact 3-term recurrence
    for _ in range(30):
        p_prev = np.ones_like(xi)
        p_curr = xi.copy()
        for n in range(1, p):
            p_next = ((2.0 * n + 1.0) * xi * p_curr - float(n) * p_prev) / float(n + 1)
            p_prev, p_curr = p_curr, p_next
        # P'_p(x) = p * (x * P_p(x) - P_{p-1}(x)) / (x^2 - 1) on interior nodes
        interior = slice(1, p)
        x_in = xi[interior]
        pp_in = p_curr[interior]
        pm_in = p_prev[interior]
        denom = x_in * x_in - 1.0
        dp = float(p) * (x_in * pp_in - pm_in) / denom
        # From Legendre ODE: (1 - x^2) P''_p = 2 x P'_p - p(p+1) P_p
        d2p = (2.0 * x_in * dp - float(p * (p + 1)) * pp_in) / (1.0 - x_in * x_in)
        step = dp / d2p
        xi[interior] = x_in - step
        if float(np.max(np.abs(step))) < 1.0e-15:
            break

    # Final P_p(xi) for exact GLL weights w_i = 2 / (p(p+1) * P_p(xi_i)^2)
    p_prev = np.ones_like(xi)
    p_curr = xi.copy()
    for n in range(1, p):
        p_next = ((2.0 * n + 1.0) * xi * p_curr - float(n) * p_prev) / float(n + 1)
        p_prev, p_curr = p_curr, p_next
    w_gll = 2.0 / (float(p * (p + 1)) * (p_curr**2))
    return np.ascontiguousarray(xi, dtype=np.float64), np.ascontiguousarray(w_gll, dtype=np.float64)


def build_1d_hcurl_reference_tables(
    order: int, *, n_quad: int | None = None
) -> dict[str, np.ndarray]:
    """Build exact 1D GLL Lagrange ``B_nod``, derivative ``D_nod``, and histopolation ``B_edg``."""
    p = int(order)
    if not (1 <= p <= 8):
        raise ValueError(f"order must be in [1, 8], got {order!r}")
    q = p + 1 if n_quad is None else int(n_quad)
    if q < p + 1:
        raise ValueError(f"n_quad must be >= p + 1 ({p + 1}) for exact integration, got {q}")

    gll_xi, gll_w = compute_gll_nodes_and_weights(p)
    gl_t, gl_w = np.polynomial.legendre.leggauss(q)
    gl_t = np.ascontiguousarray(gl_t, dtype=np.float64)
    gl_w = np.ascontiguousarray(gl_w, dtype=np.float64)

    # Barycentric weights for Lagrange interpolation on GLL nodes
    p1 = p + 1
    b_nod = np.zeros((q, p1), dtype=np.float64)
    d_nod = np.zeros((q, p1), dtype=np.float64)

    for i in range(p1):
        denom = 1.0
        for j in range(p1):
            if j != i:
                denom *= float(gll_xi[i] - gll_xi[j])
        inv_d = 1.0 / denom
        for m in range(q):
            t = float(gl_t[m])
            # Exact product formula for l_i(t) and l'_i(t)
            val = inv_d
            for j in range(p1):
                if j != i:
                    val *= t - float(gll_xi[j])
            b_nod[m, i] = val

            d_acc = 0.0
            for k in range(p1):
                if k == i:
                    continue
                prod = inv_d
                for j in range(p1):
                    if j != i and j != k:
                        prod *= t - float(gll_xi[j])
                d_acc += prod
            d_nod[m, i] = d_acc

    # Exact commuting histopolation basis: h_a(t) = -sum_{i=0}^a l'_i(t)
    # Guarantees int_{xi_b}^{xi_{b+1}} h_a(t) dt = delta_{ab} identically!
    b_edg = np.zeros((q, p), dtype=np.float64)
    for a in range(p):
        b_edg[:, a] = -np.sum(d_nod[:, : a + 1], axis=1)

    return {
        "gll_xi": gll_xi,
        "gll_w": gll_w,
        "gl_t": gl_t,
        "gl_w": gl_w,
        "b_nod": np.ascontiguousarray(b_nod, dtype=np.float64),
        "d_nod": np.ascontiguousarray(d_nod, dtype=np.float64),
        "b_edg": np.ascontiguousarray(b_edg, dtype=np.float64),
    }


@dataclass(slots=True)
class HexHCurlGridSpec:
    """Structured 3D hexahedral $Q_p^{\\text{curl}}$ grid specification (orders ``p = 1..6``)."""

    nx: int
    ny: int
    nz: int
    order: int
    dx_elem: np.ndarray
    dy_elem: np.ndarray
    dz_elem: np.ndarray
    k0_sq: float
    eps_r: np.ndarray  # complex128, length nx*ny*nz
    inv_mu_r: np.ndarray  # complex128, length nx*ny*nz
    pec_walls: bool = True

    @classmethod
    def uniform_box(
        cls,
        nx: int,
        ny: int,
        nz: int,
        order: int,
        *,
        lx_m: float = 0.02286,
        ly_m: float = 0.01016,
        lz_m: float = 0.02286,
        k0_sq: float = 400.0,
        eps_r: complex | np.ndarray = 1.0 + 0.0j,
        inv_mu_r: complex | np.ndarray = 1.0 + 0.0j,
        pec_walls: bool = True,
    ) -> HexHCurlGridSpec:
        n_e = int(nx * ny * nz)
        eps_arr = (
            np.full(n_e, complex(eps_r), dtype=np.complex128)
            if np.ndim(eps_r) == 0
            else np.ascontiguousarray(eps_r, dtype=np.complex128).ravel()
        )
        imu_arr = (
            np.full(n_e, complex(inv_mu_r), dtype=np.complex128)
            if np.ndim(inv_mu_r) == 0
            else np.ascontiguousarray(inv_mu_r, dtype=np.complex128).ravel()
        )
        return cls(
            nx=int(nx),
            ny=int(ny),
            nz=int(nz),
            order=int(order),
            dx_elem=np.full(int(nx), float(lx_m) / float(nx), dtype=np.float64),
            dy_elem=np.full(int(ny), float(ly_m) / float(ny), dtype=np.float64),
            dz_elem=np.full(int(nz), float(lz_m) / float(nz), dtype=np.float64),
            k0_sq=float(k0_sq),
            eps_r=eps_arr,
            inv_mu_r=imu_arr,
            pec_walls=bool(pec_walls),
        )

    @property
    def n_elem(self) -> int:
        return self.nx * self.ny * self.nz

    @property
    def mx(self) -> int:
        return self.nx * self.order

    @property
    def my(self) -> int:
        return self.ny * self.order

    @property
    def mz(self) -> int:
        return self.nz * self.order

    @property
    def n_ex(self) -> int:
        return self.mx * (self.my + 1) * (self.mz + 1)

    @property
    def n_ey(self) -> int:
        return (self.mx + 1) * self.my * (self.mz + 1)

    @property
    def n_ez(self) -> int:
        return (self.mx + 1) * (self.my + 1) * self.mz

    @property
    def n_dofs(self) -> int:
        return self.n_ex + self.n_ey + self.n_ez

    def pec_mask(self) -> np.ndarray:
        """Boolean mask of tangential PEC boundary edges on the 6 domain walls."""
        mask = np.zeros(self.n_dofs, dtype=bool)
        if not self.pec_walls:
            return mask
        mx, my, mz = self.mx, self.my, self.mz
        ngx, ngy, ngz = mx + 1, my + 1, mz + 1
        # Ex lies on y=0/Ly or z=0/Lz walls
        ex_m = np.zeros((mx, ngy, ngz), dtype=bool)
        ex_m[:, 0, :] = True
        ex_m[:, -1, :] = True
        ex_m[:, :, 0] = True
        ex_m[:, :, -1] = True
        mask[: self.n_ex] = ex_m.ravel()
        # Ey lies on x=0/Lx or z=0/Lz walls
        ey_m = np.zeros((ngx, my, ngz), dtype=bool)
        ey_m[0, :, :] = True
        ey_m[-1, :, :] = True
        ey_m[:, :, 0] = True
        ey_m[:, :, -1] = True
        mask[self.n_ex : self.n_ex + self.n_ey] = ey_m.ravel()
        # Ez lies on x=0/Lx or y=0/Ly walls
        ez_m = np.zeros((ngx, ngy, mz), dtype=bool)
        ez_m[0, :, :] = True
        ez_m[-1, :, :] = True
        ez_m[:, 0, :] = True
        ez_m[:, -1, :] = True
        mask[self.n_ex + self.n_ey :] = ez_m.ravel()
        return mask

    def elem_global_dofs(self, ex: int, ey: int, ez: int) -> np.ndarray:
        """Global DOF indices for element ``(ex, ey, ez)`` matching Rust sum-factorization order."""
        p = self.order
        p1 = p + 1
        my, mz = self.my, self.mz
        ngy, ngz = my + 1, mz + 1
        off_y = self.n_ex
        off_z = self.n_ex + self.n_ey
        ids = np.empty(3 * p * p1 * p1, dtype=np.int64)
        pos = 0
        for a in range(p):
            gx = ex * p + a
            for j in range(p1):
                gy = ey * p + j
                for k in range(p1):
                    ids[pos] = (gx * ngy + gy) * ngz + (ez * p + k)
                    pos += 1
        for i in range(p1):
            gx = ex * p + i
            for b in range(p):
                gy = ey * p + b
                for k in range(p1):
                    ids[pos] = off_y + (gx * my + gy) * ngz + (ez * p + k)
                    pos += 1
        for i in range(p1):
            gx = ex * p + i
            for j in range(p1):
                gy = ey * p + j
                for c in range(p):
                    ids[pos] = off_z + (gx * ngy + gy) * mz + (ez * p + c)
                    pos += 1
        return ids


def _elem_matrix_explicit_gold(
    dx: float,
    dy: float,
    dz: float,
    tables: dict[str, np.ndarray],
    k0_sq: float,
    eps_r: complex,
    inv_mu_r: complex,
) -> np.ndarray:
    """Pure-NumPy explicit FP64 element matrix via 1D Kronecker products (golden reference)."""
    bn = tables["b_nod"]  # (q, p+1)
    dn = tables["d_nod"]  # (q, p+1)
    be = tables["b_edg"]  # (q, p)
    w = tables["gl_w"]  # (q,)

    # Exact 1D mass and stiffness Gram matrices on [-1, 1]
    m_nn = (bn.T * w[np.newaxis, :]) @ bn  # (p+1, p+1)
    s_nn = (dn.T * w[np.newaxis, :]) @ dn  # (p+1, p+1)
    m_ee = (be.T * w[np.newaxis, :]) @ be  # (p, p)
    c_en = (be.T * w[np.newaxis, :]) @ dn  # (p, p+1) = int h_a * l'_i dxi
    c_ne = c_en.T  # (p+1, p)

    # Metric scalars (strictly non-conjugate bilinear form)
    ax = complex(inv_mu_r) * (2.0 * dx / (dy * dz))
    ay = complex(inv_mu_r) * (2.0 * dy / (dz * dx))
    az = complex(inv_mu_r) * (2.0 * dz / (dx * dy))
    bx = (-float(k0_sq) * complex(eps_r)) * (0.5 * dy * dz / dx)
    by = (-float(k0_sq) * complex(eps_r)) * (0.5 * dz * dx / dy)
    bz = (-float(k0_sq) * complex(eps_r)) * (0.5 * dx * dy / dz)

    # Diagonal blocks (curl-curl + mass)
    axx = (
        bx * np.kron(np.kron(m_ee, m_nn), m_nn)
        + ay * np.kron(np.kron(m_ee, m_nn), s_nn)
        + az * np.kron(np.kron(m_ee, s_nn), m_nn)
    )
    ayy = (
        by * np.kron(np.kron(m_nn, m_ee), m_nn)
        + az * np.kron(np.kron(s_nn, m_ee), m_nn)
        + ax * np.kron(np.kron(m_nn, m_ee), s_nn)
    )
    azz = (
        bz * np.kron(np.kron(m_nn, m_nn), m_ee)
        + ax * np.kron(np.kron(m_nn, s_nn), m_ee)
        + ay * np.kron(np.kron(s_nn, m_nn), m_ee)
    )

    # Off-diagonal curl-curl coupling blocks (strictly transpose-symmetric: A_yx = A_xy^T)
    axy = -az * np.kron(np.kron(c_en, c_ne), m_nn)
    axz = -ay * np.kron(np.kron(c_en, m_nn), c_ne)
    ayz = -ax * np.kron(np.kron(m_nn, c_en), c_ne)

    return np.block(
        [
            [axx, axy, axz],
            [axy.T, ayy, ayz],
            [axz.T, ayz.T, azz],
        ]
    ).astype(np.complex128)


def assemble_hcurl_hex_csr_gold_ref(spec: HexHCurlGridSpec) -> sparse.csr_matrix:
    """Assemble explicit global FP64 CSR matrix for ``HexHCurlGridSpec`` (golden reference)."""
    tables = build_1d_hcurl_reference_tables(spec.order)
    mask = spec.pec_mask()
    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    vals_l: list[np.ndarray] = []

    e_idx = 0
    for ex in range(spec.nx):
        for ey in range(spec.ny):
            for ez in range(spec.nz):
                ke = _elem_matrix_explicit_gold(
                    float(spec.dx_elem[ex]),
                    float(spec.dy_elem[ey]),
                    float(spec.dz_elem[ez]),
                    tables,
                    spec.k0_sq,
                    complex(spec.eps_r[e_idx]),
                    complex(spec.inv_mu_r[e_idx]),
                )
                gids = spec.elem_global_dofs(ex, ey, ez)
                free = ~mask[gids]
                fg = gids[free]
                kf = ke[np.ix_(free, free)]
                n_f = fg.size
                rr = np.repeat(fg, n_f)
                cc = np.tile(fg, n_f)
                rows_l.append(rr)
                cols_l.append(cc)
                vals_l.append(kf.ravel())
                e_idx += 1

    if not rows_l:
        return sparse.csr_matrix((spec.n_dofs, spec.n_dofs), dtype=np.complex128)
    mat = sparse.coo_matrix(
        (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(spec.n_dofs, spec.n_dofs),
        dtype=np.complex128,
    ).tocsr()
    mat.sum_duplicates()
    return mat


def apply_hcurl_hex_sumfact(
    spec: HexHCurlGridSpec,
    x_vec: np.ndarray,
    *,
    use_rust: bool = True,
    tables: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    """Apply matrix-free `p=2..6` $H(\\text{curl})$ sum-factorization via Rust `rayon` (or gold)."""
    tbl = build_1d_hcurl_reference_tables(spec.order) if tables is None else tables
    x_c = np.ascontiguousarray(x_vec, dtype=np.complex128).ravel()
    if x_c.size != spec.n_dofs:
        raise ValueError(f"Expected vector of length {spec.n_dofs}, got {x_c.size}")
    mask = spec.pec_mask() if spec.pec_walls else None

    if use_rust:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "apply_hcurl_hex_sumfact_soa_rs", None)
            if fn is not None:
                yr, yi = fn(
                    spec.nx,
                    spec.ny,
                    spec.nz,
                    spec.order,
                    np.ascontiguousarray(spec.dx_elem, dtype=np.float64),
                    np.ascontiguousarray(spec.dy_elem, dtype=np.float64),
                    np.ascontiguousarray(spec.dz_elem, dtype=np.float64),
                    tbl["b_nod"],
                    tbl["d_nod"],
                    tbl["b_edg"],
                    tbl["gl_w"],
                    float(spec.k0_sq),
                    np.ascontiguousarray(spec.eps_r.real, dtype=np.float64),
                    np.ascontiguousarray(spec.eps_r.imag, dtype=np.float64),
                    np.ascontiguousarray(spec.inv_mu_r.real, dtype=np.float64),
                    np.ascontiguousarray(spec.inv_mu_r.imag, dtype=np.float64),
                    np.ascontiguousarray(x_c.real, dtype=np.float64),
                    np.ascontiguousarray(x_c.imag, dtype=np.float64),
                    mask,
                )
                return np.asarray(yr, dtype=np.float64) + 1j * np.asarray(
                    yi, dtype=np.float64
                ), "rust_rayon_sumfact"
        except ImportError:
            pass

    a_gold = assemble_hcurl_hex_csr_gold_ref(spec)
    return np.asarray(a_gold @ x_c, dtype=np.complex128), "python_csr_gold_ref"


def build_hcurl_lor_preconditioner_csr(spec: HexHCurlGridSpec) -> sparse.csr_matrix:
    """Assemble conforming Low-Order Refined (LOR) `p=1` GLL sub-grid sparse CSR matrix.

    Because `HexHCurlGridSpec` uses the exact commuting 1D GLL histopolation basis, the
    LOR `p=1` mesh on the `(nx*p) x (ny*p) x (nz*p)` GLL sub-grid shares the exact same
    global DOFs (`P = I`, <= 33 nnz/row independent of order `p`!).
    """
    gll_xi, _ = compute_gll_nodes_and_weights(spec.order)
    sub_fracs = 0.5 * np.diff(gll_xi)  # sums to 1.0 across each high-order hex
    dx_lor = np.concatenate([float(d) * sub_fracs for d in spec.dx_elem])
    dy_lor = np.concatenate([float(d) * sub_fracs for d in spec.dy_elem])
    dz_lor = np.concatenate([float(d) * sub_fracs for d in spec.dz_elem])

    p = spec.order
    eps_3d = spec.eps_r.reshape(spec.nx, spec.ny, spec.nz)
    imu_3d = spec.inv_mu_r.reshape(spec.nx, spec.ny, spec.nz)
    eps_lor = np.repeat(np.repeat(np.repeat(eps_3d, p, axis=0), p, axis=1), p, axis=2).ravel()
    imu_lor = np.repeat(np.repeat(np.repeat(imu_3d, p, axis=0), p, axis=1), p, axis=2).ravel()

    lor_spec = HexHCurlGridSpec(
        nx=spec.mx,
        ny=spec.my,
        nz=spec.mz,
        order=1,
        dx_elem=dx_lor,
        dy_elem=dy_lor,
        dz_elem=dz_lor,
        k0_sq=spec.k0_sq,
        eps_r=eps_lor,
        inv_mu_r=imu_lor,
        pec_walls=spec.pec_walls,
    )
    return assemble_hcurl_hex_csr_gold_ref(lor_spec)


def solve_hcurl_matrix_free_lor(
    spec: HexHCurlGridSpec,
    rhs: np.ndarray,
    *,
    rtol: float = 1.0e-10,
    maxiter: int = 200,
    use_lor: bool = True,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Solve matrix-free high-order $H(\\text{curl})$ linear system via GMRES with optional LOR."""
    mask = spec.pec_mask()
    free_idx = np.flatnonzero(~mask)
    n_free = int(free_idx.size)
    b_full = np.ascontiguousarray(rhs, dtype=np.complex128).ravel()
    b_free = b_full[free_idx].copy()
    tables = build_1d_hcurl_reference_tables(spec.order)
    n_matvec = [0]
    backend_used = ["rust_rayon_sumfact"]

    def _matvec(v_free: np.ndarray) -> np.ndarray:
        full_in = np.zeros(spec.n_dofs, dtype=np.complex128)
        full_in[free_idx] = v_free
        full_out, bk = apply_hcurl_hex_sumfact(spec, full_in, use_rust=use_rust, tables=tables)
        n_matvec[0] += 1
        backend_used[0] = bk
        return full_out[free_idx]

    a_op = spla.LinearOperator((n_free, n_free), matvec=_matvec, dtype=np.complex128)
    m_op: spla.LinearOperator | None = None
    lor_nnz = 0
    if use_lor:
        a_lor = build_hcurl_lor_preconditioner_csr(spec)
        a_lor_ff = a_lor[free_idx][:, free_idx].tocsc()
        lor_nnz = int(a_lor_ff.nnz)
        lu_lor = spla.splu(a_lor_ff)
        m_op = spla.LinearOperator(
            (n_free, n_free),
            matvec=lambda v: np.asarray(lu_lor.solve(v), dtype=np.complex128),
            dtype=np.complex128,
        )

    iters = [0]

    def _cb(_rk: Any) -> None:
        iters[0] += 1

    sol_free, info = spla.gmres(
        a_op,
        b_free,
        M=m_op,
        rtol=float(rtol),
        atol=0.0,
        restart=min(50, max(n_free, 1)),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    sol_full = np.zeros(spec.n_dofs, dtype=np.complex128)
    sol_full[free_idx] = sol_free
    res_full, _ = apply_hcurl_hex_sumfact(spec, sol_full, use_rust=use_rust, tables=tables)
    rel_res = float(
        np.linalg.norm(res_full[free_idx] - b_free) / max(float(np.linalg.norm(b_free)), 1.0e-30)
    )
    return {
        "x": sol_full,
        "converged": bool(info == 0 and rel_res <= max(rtol * 10.0, 1.0e-8)),
        "info": int(info),
        "iterations": int(iters[0]),
        "matvecs": int(n_matvec[0]),
        "rel_residual": rel_res,
        "n_free_dofs": n_free,
        "lor_nnz": lor_nnz,
        "use_lor": bool(use_lor),
        "backend": backend_used[0],
    }


def compare_matrix_free_vs_csr_memory(
    order: int,
    *,
    nx: int = 2,
    ny: int = 2,
    nz: int = 2,
) -> dict[str, Any]:
    """Compute exact, honest byte counts for assembled CSR vs matrix-free sum-factorization."""
    p = int(order)
    spec = HexHCurlGridSpec.uniform_box(nx, ny, nz, p, pec_walls=False)
    n_dofs = spec.n_dofs
    n_elem = spec.n_elem

    # Exact CSR structural nnz count (computed analytically for large p without OOM,
    # or verified against assembled graph on moderate sizes)
    if n_elem <= 8 and p <= 4:
        a_csr = assemble_hcurl_hex_csr_gold_ref(spec)
        csr_nnz = int(a_csr.nnz)
    else:
        # Exact structural coupling count on structured (nx, ny, nz) hex grid:
        # Every element contributes a dense (n_loc x n_loc) block; interior faces/edges/verts
        # share DOFs across 2/4/8 elements. Build exact boolean sparsity graph per unique row.
        nbr_sets: list[set[int]] = [set() for _ in range(n_dofs)]
        for ex in range(nx):
            for ey in range(ny):
                for ez in range(nz):
                    gids = spec.elem_global_dofs(ex, ey, ez).tolist()
                    for g in gids:
                        nbr_sets[g].update(gids)
        csr_nnz = sum(len(s) for s in nbr_sets)

    # CSR complex128 storage: values (16 B/nnz) + int32 col indices (4 B/nnz) + indptr (4 B/row)
    csr_bytes = csr_nnz * (16 + 4) + (n_dofs + 1) * 4

    # Matrix-free storage: x + y complex128 vectors (2 * 16 B/dof) + element eps/inv_mu/geom
    # (n_elem * 64 B) + 1D reference tables ((2*q*(p+1) + q*p + q) * 8 B)
    q = p + 1
    tables_bytes = (2 * q * (p + 1) + q * p + q) * 8
    elem_meta_bytes = n_elem * 64 + (nx + ny + nz) * 8
    mf_bytes = 2 * n_dofs * 16 + elem_meta_bytes + tables_bytes

    # LOR p=1 sparse matrix bytes (at most ~33 nnz/row independent of p!)
    lor_csr = build_hcurl_lor_preconditioner_csr(spec)
    lor_nnz = int(lor_csr.nnz)
    lor_bytes = lor_nnz * (16 + 4) + (n_dofs + 1) * 4

    return {
        "order": p,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "n_elem": n_elem,
        "n_dofs": n_dofs,
        "csr_nnz": csr_nnz,
        "csr_bytes": int(csr_bytes),
        "matrix_free_bytes": int(mf_bytes),
        "lor_csr_nnz": lor_nnz,
        "lor_csr_bytes": int(lor_bytes),
        "csr_to_mf_ratio": float(csr_bytes / max(mf_bytes, 1)),
        "csr_to_mf_plus_lor_ratio": float(csr_bytes / max(mf_bytes + lor_bytes, 1)),
    }


def check_hcurl_sumfact_complex_symmetry(
    spec: HexHCurlGridSpec,
    *,
    seed: int = 3401,
    use_rust: bool = True,
) -> float:
    """Verify non-conjugate symmetry ``|u^T A v - v^T A u| / |u^T A v|`` via ``bilin_dot``."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(spec.n_dofs) + 1j * rng.standard_normal(spec.n_dofs)
    v = rng.standard_normal(spec.n_dofs) + 1j * rng.standard_normal(spec.n_dofs)
    av, _ = apply_hcurl_hex_sumfact(spec, v, use_rust=use_rust)
    au, _ = apply_hcurl_hex_sumfact(spec, u, use_rust=use_rust)
    lhs = bilin_dot(u, av)
    rhs = bilin_dot(v, au)
    return float(abs(lhs - rhs) / max(abs(lhs), 1.0e-30))
