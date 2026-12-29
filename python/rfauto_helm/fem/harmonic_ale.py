"""Harmonic PDE differentiable mesh morphing, fixed-topology symbolic LU reuse, and exact
non-conjugate bilinear 3D `p=2` geometric adjoint (`rfauto-helm v1.1.0`).

Core capabilities:
- `HarmonicALEMorpher`: assembles a sparse inverse-volume-stiffened discrete P1 Laplacian
  `L_harm` on `(vertices, tets)` with rigid-boundary locking (ports, ABC/SIBC walls, thin
  copper), solves `L_harm u = 0` to generate smooth linear vertex sensitivity modes
  `V_k = dv / dtheta_k`, guards every morphed geometry with Rust `ale_cbf_morph_vertices`
  (`min_det_ratio >= 0.25`), and honors Iron Rule 8 canonical Whitney 1-form pullback
  invariance (`pullback_nedelec_dofs`).
- `ParametricMorphSession`: reuses the invariant 3D `p=2` CSR/CSC sparsity pattern and
  persistent `FaerSymbolicPool` / `MKLPardisoSymbolicPool` symbolic analysis across all
  geometry steps (`symbolic_reuses > 0`), and evaluates exact non-conjugate bilinear shape
  sensitivities `dS/dtheta = -Y^T (dA/dtheta) X` via M1's analytic 6-scalar Kirby-Logg
  shape-derivative Rust kernel (`assemble_nedelec_p2_shape_deriv_csr`) + `bilin_batch_dot`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.backends.faer_sparse_backend import FaerSymbolicPool, _is_faer_available
from rfauto_helm.backends.mkl_pardiso_backend import (
    MKLPardisoBackend,
    MKLPardisoSymbolicPool,
    _align_csr_values_to_pattern,
    _prepare_upper_csr_with_explicit_diag,
)
from rfauto_helm.fem.ale_cbf import (
    ale_cbf_morph_vertices,
    compute_tet_jacobian_dets,
    pullback_nedelec_dofs,
)
from rfauto_helm.fem.mesh_solver_3d import (
    General3DPortSystem,
    _pad_csr_bottom_right,
    _slice_csr_fast,
)
from rfauto_helm.solver.bilin import bilin_batch_dot, check_complex_symmetry
from rfauto_helm.solver.block_gcro_dr import RecycleSubspace, block_gcro_dr_solve
from rfauto_helm.solver.geometric_adjoint import _contract_wirtinger, _resolve_objective_grad_s

# Reference P1 barycentric shape-function gradients on unit reference tet (4 x 3)
_REF_GRAD_P1 = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(slots=True)
class MorphResult:
    """Result of one CBF-guarded harmonic mesh morph."""

    vertices: np.ndarray
    theta: dict[str, float]
    applied_scale: float
    min_det_ratio: float
    cbf_clamped: bool


@dataclass(slots=True)
class MorphAccounting:
    """End-to-end symbolic reuse and timing ledger for `ParametricMorphSession`."""

    backend_name: str = ""
    solver_mode: str = "direct"
    n_geom_steps: int = 0
    n_freq_solves: int = 0
    n_symbolic_analyses: int = 0
    symbolic_reuses: int = 0
    n_iterative_solves: int = 0
    total_iterative_iters: int = 0
    n_adjoint_evals: int = 0
    n_cbf_clamps: int = 0
    min_det_ratio_seen: float = 1.0
    t_assemble_s: float = 0.0
    t_factor_s: float = 0.0
    t_solve_s: float = 0.0
    t_adjoint_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MorphEvalResult:
    """Output of one parametric geometry evaluation (S-parameters + optional exact adjoint)."""

    freqs_hz: np.ndarray
    theta: dict[str, float]
    s_matrix: np.ndarray
    morph: MorphResult
    dS_dtheta: dict[str, np.ndarray] = field(default_factory=dict)
    scalar_grads: dict[str, float] = field(default_factory=dict)
    objective_value: float | None = None
    objective_name: str | None = None
    accounting: dict[str, Any] = field(default_factory=dict)


def assemble_volume_weighted_laplacian(
    vertices: np.ndarray,
    tets: np.ndarray,
    *,
    stiffening_power: float = 1.0,
) -> sparse.csr_matrix:
    """Assemble sparse inverse-volume-weighted discrete P1 Laplacian `L_harm` on a tet mesh.

    With `stiffening_power = 1.0` (classic Winslow/Baker-Cavallo Jacobian stiffening),
    small/thin tetrahedra (such as 17-35 um copper layers or thin RF substrates) receive
    proportionally larger stiffness weights `(V_med / V_K)^p`, absorbing deformation smoothly
    into larger surrounding air/dielectric elements without sliver inversion.
    """
    verts = np.ascontiguousarray(vertices, dtype=np.float64)
    t = np.ascontiguousarray(tets, dtype=np.int64)
    n_v = int(verts.shape[0])
    n_t = int(t.shape[0])
    if n_t == 0:
        raise ValueError("Cannot assemble harmonic Laplacian on empty tetrahedral mesh")

    p0 = verts[t[:, 0]]
    p1 = verts[t[:, 1]]
    p2 = verts[t[:, 2]]
    p3 = verts[t[:, 3]]
    # J_K[:, :, c] = p_{c+1} - p_0 -> shape (n_t, 3, 3)
    J = np.stack([p1 - p0, p2 - p0, p3 - p0], axis=2)
    dets = np.linalg.det(J)
    if bool(np.any(dets <= 0.0)):
        raise ValueError("Harmonic Laplacian requires strictly positive det(J) > 0 on all tets")
    vols = dets / 6.0
    v_med = float(np.median(vols))
    # Inverse-volume stiffening clamped to keep L_harm well-conditioned
    ratio = np.clip(v_med / np.maximum(vols, 1e-36), 1e-2, 1e5)
    weights = (ratio ** float(stiffening_power)) * vols

    # grad_phi = J^{-T} @ _REF_GRAD_P1^T -> shape (n_t, 4, 3)
    J_inv = np.linalg.inv(J)
    # (n_t, 4, 3): grad[e, a, i] = sum_j _REF_GRAD_P1[a, j] * J_inv[e, j, i]
    grad = np.einsum("aj,eji->eai", _REF_GRAD_P1, J_inv)
    # Local 4x4 stiffness matrices: L_e[e, a, b] = weights[e] * sum_i grad[e, a, i] * grad[e, b, i]
    L_loc = np.einsum("e,eai,ebi->eab", weights, grad, grad)

    rows = np.repeat(t, 4, axis=1).ravel()
    cols = np.tile(t, (1, 4)).ravel()
    vals = L_loc.ravel()
    L = sparse.coo_matrix((vals, (rows, cols)), shape=(n_v, n_v), dtype=np.float64).tocsr()
    L.sum_duplicates()
    L.sort_indices()
    return L


class HarmonicALEMorpher:
    """Sparse volume-weighted harmonic PDE morpher guarded by Rust ALE-CBF & Iron Rule 8."""

    def __init__(
        self,
        vertices: np.ndarray,
        tets: np.ndarray,
        *,
        rigid_mask: np.ndarray | None = None,
        stiffening_power: float = 1.0,
        min_det_ratio: float = 0.25,
    ) -> None:
        self.vertices_ref = np.ascontiguousarray(vertices, dtype=np.float64)
        self.tets = np.ascontiguousarray(tets, dtype=np.int64)
        self.n_vertices = int(self.vertices_ref.shape[0])
        self.min_det_ratio = float(min_det_ratio)
        if not (0.0 < self.min_det_ratio < 1.0):
            raise ValueError(f"min_det_ratio must lie in (0, 1), got {self.min_det_ratio}")

        det0 = compute_tet_jacobian_dets(self.vertices_ref, self.tets)
        if bool(np.any(det0 <= 0.0)):
            raise ValueError("Reference mesh contains non-positive Jacobian tetrahedra")

        if rigid_mask is None:
            self.rigid_mask = np.zeros(self.n_vertices, dtype=bool)
        else:
            rm = np.asarray(rigid_mask, dtype=bool).ravel()
            if rm.size != self.n_vertices:
                raise ValueError(f"rigid_mask length {rm.size} != n_vertices {self.n_vertices}")
            self.rigid_mask = rm.copy()

        self.laplacian = assemble_volume_weighted_laplacian(
            self.vertices_ref, self.tets, stiffening_power=stiffening_power
        )
        self._modes: dict[str, np.ndarray] = {}
        self._mode_order: list[str] = []
        self._lap_factor_cache: dict[bytes, tuple[str, Any, Any]] = {}
        self.last_mode_solver_backend: str = ""

    def close(self) -> None:
        """Release any cached `faer`/`MKL` harmonic Laplacian factorizations."""
        for bk_name, owner, _slot in self._lap_factor_cache.values():
            if bk_name in ("mkl_pardiso", "faer_sparse") and hasattr(owner, "close"):
                owner.close()
        self._lap_factor_cache.clear()

    @staticmethod
    def build_rigid_mask_from_mesh(
        mesh: Mapping[str, Any],
        rigid_surface_tags: Sequence[int],
    ) -> np.ndarray:
        """Build a boolean vertex mask locking all vertices on specified surface triangle tags."""
        verts = np.asarray(mesh["vertices"], dtype=np.float64)
        mask = np.zeros(verts.shape[0], dtype=bool)
        tris = np.asarray(mesh.get("tris", np.zeros((0, 3), dtype=np.int64)), dtype=np.int64)
        tri_tags = np.asarray(
            mesh.get("tri_tags", np.zeros((0,), dtype=np.int64)), dtype=np.int64
        ).ravel()
        tag_set = {int(tg) for tg in rigid_surface_tags}
        if tris.shape[0] > 0 and tag_set:
            sel = np.isin(tri_tags, list(tag_set))
            if bool(np.any(sel)):
                mask[tris[sel].ravel()] = True
        return mask

    @property
    def mode_names(self) -> tuple[str, ...]:
        return tuple(self._mode_order)

    def get_mode(self, name: str) -> np.ndarray:
        return self._modes[name]

    def solve_harmonic_mode(
        self,
        driven_mask: np.ndarray,
        driven_disp: np.ndarray,
        *,
        extra_rigid_mask: np.ndarray | None = None,
        strict_rigid: bool = True,
    ) -> np.ndarray:
        """Solve `L_harm u = 0` for one smooth linear vertex sensitivity mode `V = dv/dtheta`."""
        d_mask = np.asarray(driven_mask, dtype=bool).ravel()
        d_disp = np.asarray(driven_disp, dtype=np.float64)
        if d_mask.size != self.n_vertices:
            raise ValueError(f"driven_mask length {d_mask.size} != n_vertices {self.n_vertices}")
        if d_disp.shape == (3,):
            disp_full = np.broadcast_to(d_disp[np.newaxis, :], (self.n_vertices, 3)).copy()
        elif d_disp.shape == (self.n_vertices, 3):
            disp_full = d_disp.copy()
        else:
            raise ValueError(
                f"driven_disp must have shape (3,) or ({self.n_vertices}, 3), got {d_disp.shape}"
            )

        lock = self.rigid_mask.copy()
        if extra_rigid_mask is not None:
            em = np.asarray(extra_rigid_mask, dtype=bool).ravel()
            if em.size != self.n_vertices:
                raise ValueError(f"extra_rigid_mask length {em.size} != {self.n_vertices}")
            lock |= em

        overlap = d_mask & lock
        if bool(np.any(overlap)):
            if strict_rigid:
                raise ValueError(
                    f"Driven mask overlaps {int(np.sum(overlap))} rigid/locked vertices "
                    "(ports/walls must remain fixed for invariant-port adjoint)."
                )
            d_mask = d_mask & (~lock)

        bc_mask = lock | d_mask
        u_all = np.zeros((self.n_vertices, 3), dtype=np.float64)
        u_all[d_mask] = disp_full[d_mask]
        u_all[lock] = 0.0

        free_idx = np.flatnonzero(~bc_mask)
        bc_idx = np.flatnonzero(bc_mask)
        if free_idx.size > 0 and bc_idx.size > 0:
            rhs = -(self.laplacian[free_idx, :][:, bc_idx].tocsr() @ u_all[bc_idx])
            bc_key = bc_mask.tobytes()
            cached = self._lap_factor_cache.get(bc_key)
            if cached is None:
                L_ff = self.laplacian[free_idx, :][:, free_idx].tocsc()
                diag = np.asarray(L_ff.diagonal(), dtype=np.float64)
                zero_d = np.abs(diag) <= 1e-30
                if bool(np.any(zero_d)):
                    L_ff = (
                        L_ff + sparse.diags(zero_d.astype(np.float64), format="csc")
                    ).tocsc()
                n_f = int(free_idx.size)
                if MKLPardisoBackend.is_available() and n_f >= 256:
                    bk = MKLPardisoBackend()
                    bk.factorize(
                        L_ff.tocsr().astype(np.complex128),
                        is_complex_symmetric=True,
                        precision="complex128",
                    )
                    cached = ("mkl_pardiso", bk, bk)
                elif _is_faer_available() and n_f >= 32:
                    L_csc = L_ff.tocsc()
                    L_csc.sum_duplicates()
                    L_csc.sort_indices()
                    fpool = FaerSymbolicPool(
                        n_f,
                        n_f,
                        np.ascontiguousarray(L_csc.indptr, dtype=np.int64),
                        np.ascontiguousarray(L_csc.indices, dtype=np.int64),
                        precision="complex128",
                    )
                    fslot = fpool.factorize_values(L_csc.data.astype(np.complex128))
                    cached = ("faer_sparse", fpool, fslot)
                else:
                    lu = spla.splu(L_ff)
                    cached = ("scipy_splu", lu, lu)
                self._lap_factor_cache[bc_key] = cached

            bk_name, _owner, solver_obj = cached
            self.last_mode_solver_backend = bk_name
            if bk_name in ("mkl_pardiso", "faer_sparse"):
                rhs_c = np.asfortranarray(rhs.astype(np.complex128))
                sol_c = np.asarray(solver_obj.solve(rhs_c), dtype=np.complex128)
                sol = sol_c.real
            else:
                sol = np.column_stack([solver_obj.solve(rhs[:, c]) for c in range(rhs.shape[1])])
            if sol.ndim == 1:
                sol = sol[:, np.newaxis]
            u_all[free_idx] = sol
        return np.ascontiguousarray(u_all, dtype=np.float64)

    def add_mode(
        self,
        name: str,
        driven_mask: np.ndarray,
        driven_disp: np.ndarray,
        *,
        extra_rigid_mask: np.ndarray | None = None,
        strict_rigid: bool = True,
    ) -> np.ndarray:
        """Compute and register a named harmonic morph sensitivity mode `V_k = dv / dtheta_k`."""
        v_mode = self.solve_harmonic_mode(
            driven_mask,
            driven_disp,
            extra_rigid_mask=extra_rigid_mask,
            strict_rigid=strict_rigid,
        )
        if name not in self._modes:
            self._mode_order.append(name)
        self._modes[name] = v_mode
        return v_mode

    def _normalize_theta(self, theta: Mapping[str, float] | Sequence[float]) -> dict[str, float]:
        if isinstance(theta, Mapping):
            out = {name: 0.0 for name in self._mode_order}
            for k, v in theta.items():
                if k not in self._modes:
                    raise KeyError(f"Unknown morph parameter {k!r}; known: {self._mode_order}")
                out[k] = float(v)
            return out
        vals = [float(x) for x in theta]
        if len(vals) != len(self._mode_order):
            raise ValueError(
                f"Expected {len(self._mode_order)} theta values ({self._mode_order}), "
                f"got {len(vals)}"
            )
        return dict(zip(self._mode_order, vals, strict=True))

    def morph(self, theta: Mapping[str, float] | Sequence[float]) -> MorphResult:
        """Morph vertices smoothly with Rust ALE-CBF Jacobian positivity guard (`det >= r*det0`)."""
        t_dict = self._normalize_theta(theta)
        raw_disp = np.zeros_like(self.vertices_ref)
        for name, val in t_dict.items():
            if val != 0.0:
                raw_disp += val * self._modes[name]

        v_new, scale, achieved = ale_cbf_morph_vertices(
            self.vertices_ref,
            self.tets,
            raw_disp,
            rigid_mask=self.rigid_mask,
            min_det_ratio=self.min_det_ratio,
        )
        return MorphResult(
            vertices=v_new,
            theta=t_dict,
            applied_scale=float(scale),
            min_det_ratio=float(achieved),
            cbf_clamped=bool(scale < 1.0 - 1e-12),
        )

    @staticmethod
    def pullback_dofs(
        dofs: np.ndarray,
        vertices_old: np.ndarray,
        vertices_new: np.ndarray,
        edges: np.ndarray,
        *,
        normalization: str = "canonical_line_integral",
    ) -> np.ndarray:
        """Iron Rule 8 canonical Whitney 1-form pullback invariance across fixed-topology morphs."""
        return pullback_nedelec_dofs(
            dofs,
            vertices_old,
            vertices_new,
            edges,
            normalization=normalization,
        )


def _align_csr_to_csc_positions(
    mat: sparse.spmatrix,
    col_ptr: np.ndarray,
    row_idx: np.ndarray,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pos_in_csc, values)` mapping every nonzero of `mat` into fixed CSC pattern."""
    m_csc = mat.tocsc()
    m_csc.sum_duplicates()
    m_csc.sort_indices()
    nnz_pat = int(row_idx.size)
    if m_csc.nnz == 0 or nnz_pat == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.complex128)
    cols_pat = np.repeat(np.arange(n, dtype=np.int64), np.diff(col_ptr))
    keys_pat = cols_pat * np.int64(n) + row_idx.astype(np.int64, copy=False)
    cols_src = np.repeat(np.arange(n, dtype=np.int64), np.diff(m_csc.indptr))
    keys_src = cols_src * np.int64(n) + m_csc.indices.astype(np.int64, copy=False)
    pos = np.searchsorted(keys_pat, keys_src)
    valid = (pos < nnz_pat) & (keys_pat[np.minimum(pos, nnz_pat - 1)] == keys_src)
    if not bool(np.all(valid)):
        raise RuntimeError("Matrix entry falls outside cached invariant sparsity pattern.")
    return pos.astype(np.int64, copy=False), np.asarray(m_csc.data, dtype=np.complex128)


class ParametricMorphSession:
    """Fixed-topology 3D `p=2` parametric morphing session with persistent symbolic LU reuse
    and exact non-conjugate bilinear shape adjoint sensitivities.
    """

    def __init__(
        self,
        sys_obj: General3DPortSystem,
        morpher: HarmonicALEMorpher,
        *,
        backend: str = "auto",
        precision: Literal["complex128", "complex64"] = "complex128",
        max_slots: int = 32,
        symmetry_tol: float = 1e-12,
        solver_mode: Literal["direct", "iterative"] = "direct",
        iterative_tol: float = 1e-9,
        iterative_reanchor_iters: int = 24,
    ) -> None:
        if solver_mode not in ("direct", "iterative"):
            raise ValueError(f"solver_mode must be 'direct' or 'iterative', got {solver_mode!r}")
        if sys_obj.vertices.shape != morpher.vertices_ref.shape:
            raise ValueError("sys_obj.vertices shape does not match morpher.vertices_ref")
        if sys_obj.tets.shape != morpher.tets.shape:
            raise ValueError("sys_obj.tets shape does not match morpher.tets")

        self.sys = sys_obj
        self.morpher = morpher
        self._precision = precision
        self._max_slots = max(4, int(max_slots))
        self._symmetry_tol = float(symmetry_tol)
        self._solver_mode: Literal["direct", "iterative"] = solver_mode
        self._iterative_tol = float(iterative_tol)
        self._iterative_reanchor_iters = max(4, int(iterative_reanchor_iters))
        self._n = int(sys_obj.n_free_dofs)
        self._n_aux = int(sys_obj.n_free_dofs) - int(len(sys_obj.free_dofs))
        self._B_F = np.asfortranarray(sys_obj.B, dtype=np.complex128)
        self._is_sym = all(
            check_complex_symmetry(c, tol=self._symmetry_tol)[0]
            for c in sys_obj.semi_affine_components
        )
        self._closed = False
        self._iter_precond_slots: dict[float, Any] = {}
        self._iter_recycles: dict[float, RecycleSubspace | None] = {}
        self._iter_last_x: dict[float, np.ndarray] = {}

        # Build invariant union sparsity pattern across K, M, and all fixed boundary components
        pat_csr = sparse.csr_matrix((self._n, self._n), dtype=np.float64)
        for comp in sys_obj.semi_affine_components:
            c_csr = comp.tocsr()
            ones = sparse.csr_matrix(
                (np.ones(c_csr.nnz, dtype=np.float64), c_csr.indices, c_csr.indptr),
                shape=(self._n, self._n),
            )
            pat_csr = (pat_csr + ones).tocsr()
        # Add explicit diagonal so pattern is strictly complete for both MKL & faer
        pat_csr = (pat_csr + sparse.eye(self._n, format="csr", dtype=np.float64)).tocsr()
        pat_csr.sum_duplicates()
        pat_csr.sort_indices()

        norm_backend = {"faer": "faer_sparse", "mkl": "mkl_pardiso"}.get(backend, backend)
        if norm_backend not in ("auto", "faer_sparse", "mkl_pardiso"):
            raise ValueError(
                f"ParametricMorphSession supports backends 'auto', 'mkl_pardiso', or "
                f"'faer_sparse'; got {backend!r}"
            )
        if norm_backend == "mkl_pardiso" and not MKLPardisoBackend.is_available():
            raise RuntimeError(
                "Requested backend 'mkl_pardiso' is not available in this environment."
            )
        use_mkl = (
            norm_backend == "mkl_pardiso"
            or (norm_backend == "auto" and MKLPardisoBackend.is_available())
        )
        self._use_mkl = bool(use_mkl and MKLPardisoBackend.is_available())
        self._accounting = MorphAccounting(
            backend_name="mkl_pardiso" if self._use_mkl else "faer_sparse",
            solver_mode=self._solver_mode,
            n_symbolic_analyses=1,
        )

        # Precompute fixed component aligned value vectors & initialize persistent symbolic pool
        self._fixed_comps = list(sys_obj.semi_affine_components[2:])
        self._mkl_pool: MKLPardisoSymbolicPool | None = None
        self._faer_pool: FaerSymbolicPool | None = None
        self._faer_slots_used = 0
        self._mkl_slots_used = 0

        if self._use_mkl:
            pat_u = _prepare_upper_csr_with_explicit_diag(pat_csr) if self._is_sym else pat_csr
            self._ia = np.ascontiguousarray(pat_u.indptr, dtype=np.int32)
            self._ja = np.ascontiguousarray(pat_u.indices, dtype=np.int32)
            self._fixed_vals = [
                _align_csr_values_to_pattern(c, self._ia, self._ja, upper_only=self._is_sym)
                for c in self._fixed_comps
            ]
            self._mkl_pool = MKLPardisoSymbolicPool(
                self._n,
                self._ia,
                self._ja,
                is_complex_symmetric=self._is_sym,
                precision=precision,
                maxfct=self._max_slots,
            )
        else:
            pat_csc = pat_csr.tocsc()
            pat_csc.sum_duplicates()
            pat_csc.sort_indices()
            self._col_ptr = np.ascontiguousarray(pat_csc.indptr, dtype=np.int64)
            self._row_idx = np.ascontiguousarray(pat_csc.indices, dtype=np.int64)
            self._nnz_u = int(self._row_idx.size)
            self._fixed_vals = []
            for c in self._fixed_comps:
                pos, vals = _align_csr_to_csc_positions(c, self._col_ptr, self._row_idx, self._n)
                buf = np.zeros(self._nnz_u, dtype=np.complex128)
                buf[pos] = vals
                self._fixed_vals.append(buf)
            self._faer_pool = FaerSymbolicPool(
                self._n,
                self._n,
                self._col_ptr,
                self._row_idx,
                precision=precision,
            )

        # Cache fast K/M CSC scatter positions (recomputed only if indptr/indices ever change)
        self._km_cached_indptr: np.ndarray | None = None
        self._km_cached_indices: np.ndarray | None = None
        self._km_cached_pos: np.ndarray | None = None
        self._total_factorizations = 0

    @property
    def accounting(self) -> MorphAccounting:
        return self._accounting

    def _build_curved_verts10(self, vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map morphed corner vertices onto curved `verts10` preserving quadratic edge offsets."""
        assert self.sys.verts10 is not None and self.sys.tets10 is not None
        v_ref = self.sys.vertices
        v10_ref = self.sys.verts10
        t10 = self.sys.tets10
        n_v = int(v_ref.shape[0])
        v10_new = v10_ref.copy()
        disp = np.asarray(vertices, dtype=np.float64) - v_ref
        v10_new[:n_v] = vertices
        # Propagate linear corner displacement to edge midpoints while preserving curvature offsets
        local_edges = ((0, 1, 4), (0, 2, 5), (0, 3, 6), (1, 2, 7), (1, 3, 8), (2, 3, 9))
        seen: set[int] = set()
        for row in t10:
            for a, b, m in local_edges:
                mid_id = int(row[m])
                if mid_id not in seen:
                    seen.add(mid_id)
                    v10_new[mid_id] = v10_ref[mid_id] + 0.5 * (
                        disp[int(row[a])] + disp[int(row[b])]
                    )
        return v10_new, t10

    def _assemble_km_at_vertices(
        self, vertices: np.ndarray
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        from rfauto_helm import _helm_core

        eps_base = (
            self.sys.eps_diag_static
            if self.sys.eps_diag_static is not None
            else self.sys.eps_diag
        )
        imu_base = (
            self.sys.inv_mu_diag_static
            if self.sys.inv_mu_diag_static is not None
            else self.sys.inv_mu_diag
        )
        if (
            self.sys.curved_geometry
            and self.sys.verts10 is not None
            and self.sys.tets10 is not None
        ):
            v10_new, t10 = self._build_curved_verts10(vertices)
            out = _helm_core.assemble_curved_nedelec_p2_csr(
                np.ascontiguousarray(v10_new, dtype=np.float64),
                np.ascontiguousarray(t10, dtype=np.int64),
                np.ascontiguousarray(self.sys.elem_dofs, dtype=np.int64),
                np.ascontiguousarray(self.sys.elem_signs, dtype=np.float64),
                int(self.sys.n_total_dofs),
                np.ascontiguousarray(eps_base.real, dtype=np.float64),
                np.ascontiguousarray(eps_base.imag, dtype=np.float64),
                np.ascontiguousarray(imu_base.real, dtype=np.float64),
                np.ascontiguousarray(imu_base.imag, dtype=np.float64),
                True,
            )
        else:
            out = _helm_core.assemble_nedelec_p2_tet_aniso_csr(
                np.ascontiguousarray(vertices, dtype=np.float64),
                np.ascontiguousarray(self.sys.tets, dtype=np.int64),
                np.ascontiguousarray(self.sys.elem_dofs, dtype=np.int64),
                np.ascontiguousarray(self.sys.elem_signs, dtype=np.float64),
                int(self.sys.n_total_dofs),
                np.ascontiguousarray(eps_base.real, dtype=np.float64),
                np.ascontiguousarray(eps_base.imag, dtype=np.float64),
                np.ascontiguousarray(imu_base.real, dtype=np.float64),
                np.ascontiguousarray(imu_base.imag, dtype=np.float64),
            )
        n_tot = int(self.sys.n_total_dofs)
        K = sparse.csr_matrix(
            (out["k_re"] + 1j * out["k_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        M = sparse.csr_matrix(
            (out["m_re"] + 1j * out["m_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        K_f = _slice_csr_fast(K, self.sys.free_dofs)
        M_f = _slice_csr_fast(M, self.sys.free_dofs)
        if self._n_aux > 0:
            K_f = _pad_csr_bottom_right(K_f, self._n_aux)
            M_f = _pad_csr_bottom_right(M_f, self._n_aux)
        return K_f, M_f

    def _assemble_dkm_at_vertices(
        self, vertices: np.ndarray, d_vertices: np.ndarray
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        if (
            self.sys.curved_geometry
            and self.sys.verts10 is not None
            and self.sys.tets10 is not None
        ):
            # Central finite difference on curved p=2 vertices (strictly unconjugated bilinear)
            v_norm = max(float(np.max(np.abs(d_vertices))), 1.0e-30)
            eps_fd = 1.0e-7 * max(float(np.linalg.norm(vertices, ord=np.inf)), 1.0e-3) / v_norm
            kp, mp = self._assemble_km_at_vertices(vertices + eps_fd * d_vertices)
            km, mm = self._assemble_km_at_vertices(vertices - eps_fd * d_vertices)
            inv_2h = 1.0 / (2.0 * eps_fd)
            return ((kp - km) * inv_2h).tocsr(), ((mp - mm) * inv_2h).tocsr()
        from rfauto_helm import _helm_core

        eps_base = (
            self.sys.eps_diag_static
            if self.sys.eps_diag_static is not None
            else self.sys.eps_diag
        )
        imu_base = (
            self.sys.inv_mu_diag_static
            if self.sys.inv_mu_diag_static is not None
            else self.sys.inv_mu_diag
        )
        out = _helm_core.assemble_nedelec_p2_shape_deriv_csr(
            np.ascontiguousarray(vertices, dtype=np.float64),
            np.ascontiguousarray(d_vertices, dtype=np.float64),
            np.ascontiguousarray(self.sys.tets, dtype=np.int64),
            np.ascontiguousarray(self.sys.elem_dofs, dtype=np.int64),
            np.ascontiguousarray(self.sys.elem_signs, dtype=np.float64),
            int(self.sys.n_total_dofs),
            np.ascontiguousarray(eps_base.real, dtype=np.float64),
            np.ascontiguousarray(eps_base.imag, dtype=np.float64),
            np.ascontiguousarray(imu_base.real, dtype=np.float64),
            np.ascontiguousarray(imu_base.imag, dtype=np.float64),
        )
        n_tot = int(self.sys.n_total_dofs)
        dK = sparse.csr_matrix(
            (out["dk_re"] + 1j * out["dk_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        dM = sparse.csr_matrix(
            (out["dm_re"] + 1j * out["dm_im"], out["indices"], out["indptr"]), shape=(n_tot, n_tot)
        )
        dK_f = _slice_csr_fast(dK, self.sys.free_dofs)
        dM_f = _slice_csr_fast(dM, self.sys.free_dofs)
        if self._n_aux > 0:
            dK_f = _pad_csr_bottom_right(dK_f, self._n_aux)
            dM_f = _pad_csr_bottom_right(dM_f, self._n_aux)
        return dK_f, dM_f

    def _align_km_to_pattern(
        self, K_f: sparse.csr_matrix, M_f: sparse.csr_matrix
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._use_mkl:
            kv = _align_csr_values_to_pattern(K_f, self._ia, self._ja, upper_only=self._is_sym)
            mv = _align_csr_values_to_pattern(M_f, self._ia, self._ja, upper_only=self._is_sym)
            return kv, mv

        K_csc = K_f.tocsc()
        K_csc.sum_duplicates()
        K_csc.sort_indices()
        M_csc = M_f.tocsc()
        M_csc.sum_duplicates()
        M_csc.sort_indices()

        if (
            self._km_cached_pos is not None
            and self._km_cached_indptr is not None
            and self._km_cached_indices is not None
            and np.array_equal(K_csc.indptr, self._km_cached_indptr)
            and np.array_equal(K_csc.indices, self._km_cached_indices)
            and np.array_equal(M_csc.indptr, self._km_cached_indptr)
            and np.array_equal(M_csc.indices, self._km_cached_indices)
        ):
            pos = self._km_cached_pos
            kv = np.zeros(self._nnz_u, dtype=np.complex128)
            mv = np.zeros(self._nnz_u, dtype=np.complex128)
            kv[pos] = K_csc.data
            mv[pos] = M_csc.data
            return kv, mv

        pos_k, val_k = _align_csr_to_csc_positions(K_csc, self._col_ptr, self._row_idx, self._n)
        pos_m, val_m = _align_csr_to_csc_positions(M_csc, self._col_ptr, self._row_idx, self._n)
        if np.array_equal(K_csc.indptr, M_csc.indptr) and np.array_equal(
            K_csc.indices, M_csc.indices
        ):
            self._km_cached_indptr = K_csc.indptr.copy()
            self._km_cached_indices = K_csc.indices.copy()
            self._km_cached_pos = pos_k
        kv = np.zeros(self._nnz_u, dtype=np.complex128)
        mv = np.zeros(self._nnz_u, dtype=np.complex128)
        kv[pos_k] = val_k
        mv[pos_m] = val_m
        return kv, mv

    def _factorize_on_pool(self, a_vals: np.ndarray) -> Any:
        t_f0 = time.perf_counter()
        slot: Any
        if self._use_mkl:
            assert self._mkl_pool is not None
            if not self._mkl_pool.has_capacity():
                self._mkl_pool.close()
                self._mkl_pool = MKLPardisoSymbolicPool(
                    self._n,
                    self._ia,
                    self._ja,
                    is_complex_symmetric=self._is_sym,
                    precision=self._precision,
                    maxfct=self._max_slots,
                )
                self._accounting.n_symbolic_analyses += 1
                self._mkl_slots_used = 0
                self._iter_precond_slots.clear()
            slot = self._mkl_pool.factorize_values(a_vals)
            self._mkl_slots_used += 1
        else:
            assert self._faer_pool is not None
            if self._faer_slots_used >= self._max_slots:
                self._faer_pool.clear_slots()
                self._faer_slots_used = 0
                self._iter_precond_slots.clear()
            slot = self._faer_pool.factorize_values(a_vals)
            self._faer_slots_used += 1

        self._total_factorizations += 1
        self._accounting.symbolic_reuses = max(
            0, self._total_factorizations - self._accounting.n_symbolic_analyses
        )
        self._accounting.t_factor_s += time.perf_counter() - t_f0
        return slot

    def _postprocess_derivative(
        self, freq_hz: float, s_raw: np.ndarray, dS_raw: np.ndarray
    ) -> np.ndarray:
        """Apply exact derivative of `sys.s_postprocess(freq_hz, s_raw)` along `dS_raw`."""
        has_renorm = len(self.sys.port_renorm_enabled) == self.sys.n_ports and any(
            self.sys.port_renorm_enabled
        )
        if not has_renorm:
            # Strictly affine postprocess -> finite increment of 1.0 is exact to machine precision!
            return np.asarray(
                self.sys.s_postprocess(freq_hz, s_raw + dS_raw)
                - self.sys.s_postprocess(freq_hz, s_raw),
                dtype=np.complex128,
            )
        ds_norm = float(np.linalg.norm(dS_raw))
        if ds_norm <= 0.0:
            return np.zeros_like(dS_raw)
        step = 1e-7 / max(ds_norm, 1.0)
        sp = np.asarray(self.sys.s_postprocess(freq_hz, s_raw + step * dS_raw), dtype=np.complex128)
        sm = np.asarray(self.sys.s_postprocess(freq_hz, s_raw - step * dS_raw), dtype=np.complex128)
        return (sp - sm) / (2.0 * step)

    def evaluate(
        self,
        freqs_hz: np.ndarray | Sequence[float],
        theta: Mapping[str, float] | Sequence[float],
        *,
        compute_gradients: bool = True,
        params: Sequence[str] | None = None,
        objective_grad_s: str | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> MorphEvalResult:
        """Evaluate 3D `p=2` S-parameters and exact non-conjugate bilinear shape sensitivities."""
        if self._closed:
            raise RuntimeError("ParametricMorphSession is closed.")
        freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if freqs.size == 0:
            raise ValueError("freqs_hz must be non-empty")

        morph_res = self.morpher.morph(theta)
        self._accounting.n_geom_steps += 1
        self._accounting.min_det_ratio_seen = min(
            self._accounting.min_det_ratio_seen, morph_res.min_det_ratio
        )
        if morph_res.cbf_clamped:
            self._accounting.n_cbf_clamps += 1

        # Assemble K_f(theta), M_f(theta) ONCE for this geometry using M1 Kirby-Logg kernel
        t_a0 = time.perf_counter()
        K_f, M_f = self._assemble_km_at_vertices(morph_res.vertices)
        k_vals, m_vals = self._align_km_to_pattern(K_f, M_f)
        self._accounting.t_assemble_s += time.perf_counter() - t_a0

        param_list = list(self.morpher.mode_names) if params is None else [str(p) for p in params]
        dkm_by_param: dict[str, tuple[sparse.csr_matrix, sparse.csr_matrix]] = {}
        if compute_gradients and param_list:
            t_g0 = time.perf_counter()
            for pname in param_list:
                V_k = self.morpher.get_mode(pname)
                dkm_by_param[pname] = self._assemble_dkm_at_vertices(morph_res.vertices, V_k)
            self._accounting.t_adjoint_s += time.perf_counter() - t_g0

        n_freqs = int(freqs.size)
        n_ports = int(self.sys.n_ports)
        S_phys = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
        dS_dtheta: dict[str, np.ndarray] = (
            {p: np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128) for p in param_list}
            if compute_gradients
            else {}
        )

        for fi, f_raw in enumerate(freqs):
            f_hz = float(f_raw)
            coeffs = self.sys.coeff_fn(f_hz)
            f_key = round(f_hz, 3)

            if self._solver_mode == "iterative" and f_key in self._iter_precond_slots:
                # Reuse cached anchor LU preconditioner + Block-GCRO-DR (ZERO re-factorization!)
                A_cur = (complex(coeffs[0]) * K_f + complex(coeffs[1]) * M_f).tocsr()
                for c_val, f_comp in zip(coeffs[2:], self._fixed_comps, strict=True):
                    if c_val != 0.0:
                        A_cur = (A_cur + complex(c_val) * f_comp).tocsr()
                pre_slot = self._iter_precond_slots[f_key]
                t_s0 = time.perf_counter()

                def _pre_fwd(v_blk: np.ndarray, _s: Any = pre_slot) -> np.ndarray:
                    return np.asarray(
                        _s.solve(np.asfortranarray(v_blk), transpose=False), dtype=np.complex128
                    )

                g_res = block_gcro_dr_solve(
                    A_cur,
                    self._B_F,
                    precond=_pre_fwd,
                    x0=self._iter_last_x.get(f_key),
                    recycle=self._iter_recycles.get(f_key),
                    tol=self._iterative_tol,
                    max_restart_m=min(40, max(16, self._iterative_reanchor_iters)),
                    recycle_k=min(12, 16),
                    max_cycles=4,
                    async_ritz=False,
                )
                self._accounting.n_iterative_solves += 1
                self._accounting.total_iterative_iters += int(g_res.iterations)
                if g_res.converged:
                    X = np.asarray(g_res.x, dtype=np.complex128)
                    if X.ndim == 1:
                        X = X[:, np.newaxis]
                    self._iter_recycles[f_key] = g_res.recycle
                    self._iter_last_x[f_key] = X.copy()
                    if self._is_sym:
                        Y = X
                    else:

                        def _pre_tr(v_blk: np.ndarray, _s: Any = pre_slot) -> np.ndarray:
                            return np.asarray(
                                _s.solve(np.asfortranarray(v_blk), transpose=True),
                                dtype=np.complex128,
                            )

                        g_adj = block_gcro_dr_solve(
                            A_cur.T.tocsr(),
                            self._B_F,
                            precond=_pre_tr,
                            tol=self._iterative_tol,
                            max_restart_m=32,
                            recycle_k=8,
                            max_cycles=4,
                            async_ritz=False,
                        )
                        Y = np.asarray(g_adj.x, dtype=np.complex128)
                        if Y.ndim == 1:
                            Y = Y[:, np.newaxis]
                    self._accounting.t_solve_s += time.perf_counter() - t_s0
                    self._accounting.n_freq_solves += 1
                else:
                    # Automatic re-anchor if geometry moved too far from reference factor
                    a_vals = complex(coeffs[0]) * k_vals + complex(coeffs[1]) * m_vals
                    for c_val, f_buf in zip(coeffs[2:], self._fixed_vals, strict=True):
                        a_vals = a_vals + complex(c_val) * f_buf
                    slot = self._factorize_on_pool(a_vals)
                    self._iter_precond_slots[f_key] = slot
                    t_s0 = time.perf_counter()
                    X = np.asarray(slot.solve(self._B_F, transpose=False), dtype=np.complex128)
                    Y = (
                        X
                        if self._is_sym
                        else np.asarray(slot.solve(self._B_F, transpose=True), dtype=np.complex128)
                    )
                    self._iter_last_x[f_key] = X.copy()
                    self._accounting.t_solve_s += time.perf_counter() - t_s0
                    self._accounting.n_freq_solves += 1
            else:
                a_vals = complex(coeffs[0]) * k_vals + complex(coeffs[1]) * m_vals
                for c_val, f_buf in zip(coeffs[2:], self._fixed_vals, strict=True):
                    a_vals = a_vals + complex(c_val) * f_buf

                slot = self._factorize_on_pool(a_vals)
                if self._solver_mode == "iterative":
                    self._iter_precond_slots[f_key] = slot
                t_s0 = time.perf_counter()
                X = np.asarray(slot.solve(self._B_F, transpose=False), dtype=np.complex128)
                if self._is_sym:
                    Y = X
                else:
                    # Strict non-conjugate transpose A^T Y = B (Iron Rule 1!)
                    Y = np.asarray(slot.solve(self._B_F, transpose=True), dtype=np.complex128)
                if self._solver_mode == "iterative":
                    self._iter_last_x[f_key] = X.copy()
                self._accounting.t_solve_s += time.perf_counter() - t_s0
                self._accounting.n_freq_solves += 1

            # Strict non-conjugate bilinear port reaction B^T X
            s_raw = bilin_batch_dot(self._B_F, X)
            S_phys[fi] = np.asarray(self.sys.s_postprocess(f_hz, s_raw), dtype=np.complex128)

            if compute_gradients and param_list:
                t_adj0 = time.perf_counter()
                c0 = complex(coeffs[0])
                c1 = complex(coeffs[1])
                for pname in param_list:
                    dK_p, dM_p = dkm_by_param[pname]
                    dA_X = c0 * (dK_p @ X) + c1 * (dM_p @ X)
                    # Exact non-conjugate bilinear adjoint: dS_raw/dtheta = -Y^T (dA/dtheta) X
                    dS_raw = -bilin_batch_dot(Y, dA_X)
                    dS_dtheta[pname][fi] = self._postprocess_derivative(f_hz, s_raw, dS_raw)
                self._accounting.n_adjoint_evals += len(param_list)
                self._accounting.t_adjoint_s += time.perf_counter() - t_adj0

        scalar_grads: dict[str, float] = {}
        obj_val: float | None = None
        obj_name: str | None = None
        if compute_gradients and param_list:
            g_arr, obj_name, obj_val = _resolve_objective_grad_s(freqs, S_phys, objective_grad_s)
            scalar_grads = {
                pname: _contract_wirtinger(g_arr, dS_dtheta[pname]) for pname in param_list
            }

        return MorphEvalResult(
            freqs_hz=freqs,
            theta=morph_res.theta,
            s_matrix=S_phys,
            morph=morph_res,
            dS_dtheta=dS_dtheta,
            scalar_grads=scalar_grads,
            objective_value=obj_val,
            objective_name=obj_name,
            accounting=self._accounting.to_dict(),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._iter_precond_slots.clear()
        self._iter_recycles.clear()
        self._iter_last_x.clear()
        if self._faer_pool is not None:
            self._faer_pool.close()
            self._faer_pool = None
        if self._mkl_pool is not None:
            self._mkl_pool.close()
            self._mkl_pool = None
        self._closed = True

    def __enter__(self) -> ParametricMorphSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def resolve_3d_adjoint_modes(
    target: Any,
    mesh: Mapping[str, Any],
    verts: np.ndarray,
    rigid_mask: np.ndarray,
    mode_specs: Sequence[Mapping[str, Any]] | None = None,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Resolve declarative named 3D adjoint modes `(name, driven_mask, disp, extra_rigid)`.

    Supported `kind` values:
    - `trace_width`: symmetric +/-x shift of target trace's left/right edges
    - `length_x`: +x / -x shift of target trace or patch end along x
    - `length_z`: +z / -z shift of target trace or patch end along z
    - `patch_length`: symmetric expansion/contraction along patch length axis (x by default)
    - `patch_width`: symmetric expansion/contraction along patch width axis (y or z)
    - `via_translate`: rigid translation of target via cylinder wall along `direction`
    - `via_radius`: radial expansion of target via cylinder wall around `(x_m, z_m)`
    - `bbox_shift`: shift vertices inside `bbox_min`/`bbox_max` along `direction`

    Honors `si_scale` (default `1.0`) and automatically locks non-target traces & `rigid_mask`.
    """
    v = np.asarray(verts, dtype=np.float64)
    n_v = int(v.shape[0])
    rm = np.asarray(rigid_mask, dtype=bool).ravel()
    empty_extra = np.zeros(n_v, dtype=bool)

    if not mode_specs:
        z_mid = 0.5 * (float(np.min(v[:, 2])) + float(np.max(v[:, 2])))
        z_span = max(float(np.max(v[:, 2]) - np.min(v[:, 2])), 1e-6)
        driven = (np.abs(v[:, 2] - z_mid) <= 0.12 * z_span) & (~rm)
        if not bool(np.any(driven)):
            driven = ~rm
        return [
            (
                "interior_z_shift",
                driven,
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                empty_extra,
            )
        ]

    traces = list(getattr(target, "traces", None) or mesh.get("traces") or [])
    vias = list(getattr(target, "vias", None) or mesh.get("vias") or [])
    resolved: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    def _get_trace_bounds(tr: Any) -> tuple[str, float, float, float, float, float]:
        if isinstance(tr, Mapping):
            return (
                str(tr.get("name", "")),
                float(tr["x_min_m"]),
                float(tr["x_max_m"]),
                float(tr["z_min_m"]),
                float(tr["z_max_m"]),
                float(tr.get("y_m", 0.0)),
            )
        return (
            str(getattr(tr, "name", "")),
            float(tr.x_min_m),
            float(tr.x_max_m),
            float(tr.z_min_m),
            float(tr.z_max_m),
            float(getattr(tr, "y_m", 0.0)),
        )

    def _get_via_info(vv: Any) -> tuple[str, float, float, float, float, float]:
        if isinstance(vv, Mapping):
            return (
                str(vv.get("name", "")),
                float(vv["x_m"]),
                float(vv["z_m"]),
                float(vv["radius_m"]),
                float(vv.get("y_bot_m", -1e9)),
                float(vv.get("y_top_m", 1e9)),
            )
        return (
            str(getattr(vv, "name", "")),
            float(vv.x_m),
            float(vv.z_m),
            float(vv.radius_m),
            float(getattr(vv, "y_bot_m", -1e9)),
            float(getattr(vv, "y_top_m", 1e9)),
        )

    def _find_trace(
        t_name: str | None,
    ) -> tuple[int, tuple[str, float, float, float, float, float]] | None:
        if not traces:
            return None
        if t_name:
            for idx, tr in enumerate(traces):
                info = _get_trace_bounds(tr)
                if info[0] == t_name:
                    return idx, info
        return 0, _get_trace_bounds(traces[0])

    def _non_target_trace_mask(target_idx: int, y_tol: float) -> np.ndarray:
        lock = np.zeros(n_v, dtype=bool)
        for idx, tr in enumerate(traces):
            if idx == target_idx:
                continue
            _nm, x0, x1, z0, z1, ym = _get_trace_bounds(tr)
            tol_xz = max(1e-5, 0.02 * max(x1 - x0, z1 - z0))
            in_t = (
                (v[:, 0] >= x0 - tol_xz)
                & (v[:, 0] <= x1 + tol_xz)
                & (v[:, 2] >= z0 - tol_xz)
                & (v[:, 2] <= z1 + tol_xz)
                & (np.abs(v[:, 1] - ym) <= y_tol)
            )
            lock |= in_t
        return lock

    v_span = np.maximum(np.max(v, axis=0) - np.min(v, axis=0), 1e-6)
    tol_default = float(np.max(v_span)) * 0.015

    for idx_m, spec in enumerate(mode_specs):
        kind = str(spec.get("kind", "bbox_shift")).strip().lower()
        name = str(spec.get("name", f"{kind}_{idx_m}"))
        si_scale = float(spec.get("si_scale", 1.0))
        tol = float(spec.get("tol_m", tol_default))
        extra_lock = np.zeros(n_v, dtype=bool)
        disp = np.zeros((n_v, 3), dtype=np.float64)
        driven = np.zeros(n_v, dtype=bool)

        if kind == "trace_width":
            t_hit = _find_trace(spec.get("target") or spec.get("trace_name"))
            if t_hit is not None:
                t_idx, (_nm, x0, x1, z0, z1, ym) = t_hit
                y_tol = max(tol, 0.5e-4)
                extra_lock = _non_target_trace_mask(t_idx, y_tol)
                in_z = (v[:, 2] >= z0 - tol) & (v[:, 2] <= z1 + tol)
                in_y = np.abs(v[:, 1] - ym) <= y_tol
                left = (np.abs(v[:, 0] - x0) <= tol) & in_z & in_y & (~rm) & (~extra_lock)
                right = (np.abs(v[:, 0] - x1) <= tol) & in_z & in_y & (~rm) & (~extra_lock)
                driven = left | right
                disp[left, 0] = -0.5 * si_scale
                disp[right, 0] = 0.5 * si_scale
            else:
                x_mid = 0.5 * (float(np.min(v[:, 0])) + float(np.max(v[:, 0])))
                left = (np.abs(v[:, 0] - (x_mid - 0.1 * v_span[0])) <= tol) & (~rm)
                right = (np.abs(v[:, 0] - (x_mid + 0.1 * v_span[0])) <= tol) & (~rm)
                driven = left | right
                disp[left, 0] = -0.5 * si_scale
                disp[right, 0] = 0.5 * si_scale

        elif kind in ("length_x", "length_z"):
            ax_i = 0 if kind == "length_x" else 2
            side = str(spec.get("side", "max")).lower()
            sign_s = -1.0 if side == "min" else 1.0
            t_hit = _find_trace(spec.get("target") or spec.get("trace_name"))
            if t_hit is not None:
                t_idx, (_nm, x0, x1, z0, z1, ym) = t_hit
                y_tol = max(tol, 0.5e-4)
                extra_lock = _non_target_trace_mask(t_idx, y_tol)
                if ax_i == 0:
                    target_c = x0 if side == "min" else x1
                    in_perp = (v[:, 2] >= z0 - tol) & (v[:, 2] <= z1 + tol)
                else:
                    target_c = z0 if side == "min" else z1
                    in_perp = (v[:, 0] >= x0 - tol) & (v[:, 0] <= x1 + tol)
                in_y = np.abs(v[:, 1] - ym) <= y_tol
                driven = (
                    (np.abs(v[:, ax_i] - target_c) <= tol)
                    & in_perp
                    & in_y
                    & (~rm)
                    & (~extra_lock)
                )
            else:
                target_c = float(np.min(v[:, ax_i])) if side == "min" else float(np.max(v[:, ax_i]))
                if float(np.sum((np.abs(v[:, ax_i] - target_c) <= tol) & (~rm))) == 0:
                    target_c = 0.5 * (float(np.min(v[:, ax_i])) + float(np.max(v[:, ax_i])))
                driven = (np.abs(v[:, ax_i] - target_c) <= max(tol, 0.12 * v_span[ax_i])) & (~rm)
            disp[driven, ax_i] = sign_s * si_scale

        elif kind in ("patch_length", "patch_width"):
            if kind == "patch_length":
                ax_i = int(spec.get("axis", 0))
            else:
                ax_i = int(spec.get("axis", 2 if traces else 1))
            t_hit = _find_trace(spec.get("target") or spec.get("trace_name"))
            if t_hit is not None:
                t_idx, (_nm, x0, x1, z0, z1, ym) = t_hit
                c_lo, c_hi = (x0, x1) if ax_i == 0 else (z0, z1)
                y_tol = max(tol, 0.5e-4)
                extra_lock = _non_target_trace_mask(t_idx, y_tol)
                in_y = np.abs(v[:, 1] - ym) <= y_tol
            else:
                p_len = getattr(target, "patch_length_m", None)
                p_wid = getattr(target, "patch_width_m", None)
                half_p = (
                    0.5 * float(p_len)
                    if (kind == "patch_length" and p_len is not None)
                    else (
                        0.5 * float(p_wid)
                        if (kind == "patch_width" and p_wid is not None)
                        else 0.25 * float(v_span[ax_i])
                    )
                )
                mid_c = 0.5 * (float(np.min(v[:, ax_i])) + float(np.max(v[:, ax_i])))
                c_lo, c_hi = mid_c - half_p, mid_c + half_p
                in_y = np.ones(n_v, dtype=bool)
            m_lo = (np.abs(v[:, ax_i] - c_lo) <= tol) & in_y & (~rm) & (~extra_lock)
            m_hi = (np.abs(v[:, ax_i] - c_hi) <= tol) & in_y & (~rm) & (~extra_lock)
            driven = m_lo | m_hi
            disp[m_lo, ax_i] = -0.5 * si_scale
            disp[m_hi, ax_i] = 0.5 * si_scale

        elif kind in ("via_translate", "via_radius"):
            v_target = spec.get("target") or spec.get("via_name")
            v_info = None
            for vv in vias:
                info = _get_via_info(vv)
                if v_target is None or info[0] == v_target:
                    v_info = info
                    break
            if v_info is None:
                raise ValueError(
                    f"Adjoint mode {name!r} ({kind}) requires a via in layout/mesh "
                    f"(target={v_target!r})."
                )
            _vnm, vx, vz, vr, vy0, vy1 = v_info
            dx = v[:, 0] - vx
            dz = v[:, 2] - vz
            rho = np.hypot(dx, dz)
            r_tol = max(0.15 * vr, tol * 0.25)
            driven = (
                (np.abs(rho - vr) <= r_tol)
                & (v[:, 1] >= vy0 - r_tol)
                & (v[:, 1] <= vy1 + r_tol)
                & (~rm)
            )
            if kind == "via_translate":
                d_vec = np.asarray(spec.get("direction", [1.0, 0.0, 0.0]), dtype=np.float64)
                dn = float(np.linalg.norm(d_vec))
                d_unit = (d_vec / dn) if dn > 1e-18 else np.array([1.0, 0.0, 0.0])
                disp[driven] = d_unit * si_scale
            else:
                safe_rho = np.maximum(rho[driven], 1e-18)
                disp[driven, 0] = (dx[driven] / safe_rho) * si_scale
                disp[driven, 2] = (dz[driven] / safe_rho) * si_scale

        elif kind == "bbox_shift":
            bmin = np.asarray(spec.get("bbox_min", np.min(v, axis=0)), dtype=np.float64)
            bmax = np.asarray(spec.get("bbox_max", np.max(v, axis=0)), dtype=np.float64)
            d_vec = np.asarray(spec.get("direction", [0.0, 0.0, 1.0]), dtype=np.float64)
            dn = float(np.linalg.norm(d_vec))
            d_unit = (d_vec / dn) if dn > 1e-18 else np.array([0.0, 0.0, 1.0])
            in_box = np.all((v >= bmin - 1e-12) & (v <= bmax + 1e-12), axis=1)
            driven = in_box & (~rm)
            disp[driven] = d_unit * si_scale
        else:
            raise ValueError(
                f"Unsupported 3D adjoint mode kind {kind!r} in {name!r}; expected one of "
                "trace_width, length_x, length_z, patch_length, patch_width, via_translate, "
                "via_radius, bbox_shift"
            )

        if not bool(np.any(driven)):
            raise ValueError(
                f"3D adjoint mode {name!r} ({kind}) matched 0 movable vertices outside rigid_mask."
            )
        resolved.append((name, driven, disp, extra_lock))

    return resolved


__all__ = [
    "HarmonicALEMorpher",
    "MorphAccounting",
    "MorphEvalResult",
    "MorphResult",
    "ParametricMorphSession",
    "assemble_volume_weighted_laplacian",
    "resolve_3d_adjoint_modes",
]
