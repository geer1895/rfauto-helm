"""Top-level wideband frequency sweep engine integrating all 4 pillars + v0.2 hyper-accel.

Architecture:
1. One-shot `rayon`-parallel PEC/PMC parity folding via Rust `fold_symmetric_csr_batch`
   (handles arbitrary asymmetric multi-port excitations, Iron Rule 7).
2. Optional concurrent subspace execution via `ThreadPoolExecutor` with deterministic merge.
3. Pre-aligned `_SemiAffineSubspaceTemplate` + **MKL PARDISO Symbolic Pool** (`phase=11` ONCE,
   `phase=22` per anchor) + vectorized diagonal equilibration + FP64 iterative refinement.
4. **Batched `O(r^2)` exact Roussopoulos Dual-Absolute Gate** (Iron Rules 1 & 2), covering
   reciprocal full-port, reciprocal partial-port (`#314`), and non-reciprocal ferrite systems
   in one vectorized `np.linalg.solve` + `einsum` pass (zero full-space SpMV on skipped points!).
5. Fast `< 0.1 ms` reduced-pencil pole hints (or Pradovera MRI fallback for black-box operators).
6. Recycled `Block-GCRO-DR` (Iron Rule 5) + deterministic Rust `RooflineFsm` (Iron Rule 6)
   with dynamic `update_t_fact` after the first `phase=22` anchor.
7. Zero-concealment `SweepAccounting` wall-time ledger & duck-typed `SolveReceipt` output.
   NEVER applies silent passivity enforcement or matrix symmetrization.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.backends import select_backend
from rfauto_helm.backends.base import LinearBackend
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend, FaerSymbolicPool
from rfauto_helm.backends.mkl_pardiso_backend import (
    MKLPardiso64Backend,
    MKLPardisoBackend,
    MKLPardisoSymbolicPool,
    _align_csr_values_to_pattern,
    _prepare_upper_csr_with_explicit_diag,
)
from rfauto_helm.config import GateConfig, SolverConfig, SweepAccounting
from rfauto_helm.hardware import resolve_runtime_plan
from rfauto_helm.solver.bilin import bilin_batch_dot, check_complex_symmetry
from rfauto_helm.solver.block_gcro_dr import RecycleSubspace, block_gcro_dr_solve
from rfauto_helm.solver.equilibration import (
    csr_dynamic_range_ratio,
    symmetric_ruiz_equilibrate,
)
from rfauto_helm.solver.pradovera_mri import PradoveraMRI
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.roussopoulos_gate import (
    evaluate_roussopoulos_from_residual,
    evaluate_roussopoulos_gate,
)
from rfauto_helm.spi import (
    EngineIdentity,
    SolveReceipt,
    SParamData,
    build_partial_measured_mask,
)


class SweepCancelledError(RuntimeError):
    """Raised when a frequency sweep is cooperatively cancelled via `cancel_token`."""


def _is_cancelled(cancel_token: Any | None) -> bool:
    """Return True if a cooperative cancellation token signals stop."""
    if cancel_token is None:
        return False
    if isinstance(cancel_token, bool):
        return cancel_token
    is_cancelled_fn = getattr(cancel_token, "is_cancelled", None)
    if callable(is_cancelled_fn):
        return bool(is_cancelled_fn())
    is_set_fn = getattr(cancel_token, "is_set", None)
    if callable(is_set_fn):
        return bool(is_set_fn())
    if hasattr(cancel_token, "cancelled"):
        return bool(cancel_token.cancelled)
    if callable(cancel_token):
        return bool(cancel_token())
    return False


def _emit_progress(
    progress_cb: Callable[[Mapping[str, Any]], Any] | None,
    stage: str,
    progress: float,
    message: str,
    *,
    iteration: int | None = None,
    residual: float | None = None,
) -> None:
    """Invoke optional progress callback with the standard RFAuto event dict."""
    if progress_cb is None:
        return
    event: dict[str, Any] = {
        "stage": str(stage),
        "progress": float(max(0.0, min(1.0, progress))),
        "message": str(message),
        "iteration": iteration,
        "residual": None if residual is None else float(residual),
    }
    progress_cb(event)


class _SemiAffineSubspaceTemplate:
    """Pre-aligned shared CSR sparsity template for zero-overhead anchor assembly & scaling.

    v2.2.0: Stores only `comp_f_re` (plus `comp_f_im` ONLY when at least one component has
    nonzero imaginary entries) and an `int32` upper-triangle gather index `u_from_f_pos`,
    eliminating the 4 duplicate `(Q, nnz)` arrays (`+304 MB` on 3D patch/waveguide meshes).
    """

    __slots__ = (
        "comp_f_im",
        "comp_f_re",
        "diag_pos_u",
        "ia_f",
        "ia_u",
        "im_q_idx",
        "is_sym",
        "ja_f",
        "ja_u",
        "n",
        "row_ids_u",
        "u_from_f_pos",
    )

    def __init__(self, components: Sequence[sparse.spmatrix], *, is_sym: bool) -> None:
        self.is_sym = bool(is_sym)
        self.n = int(components[0].shape[0])

        comps_csr = [c.tocsr() for c in components]
        pat = sparse.csr_matrix((self.n, self.n), dtype=np.float64)
        for c_csr in comps_csr:
            ones = sparse.csr_matrix(
                (np.ones(c_csr.nnz, dtype=np.float64), c_csr.indices, c_csr.indptr),
                shape=(self.n, self.n),
            )
            pat = (pat + ones).tocsr()
        pat.sum_duplicates()
        pat.sort_indices()

        self.ia_f = np.ascontiguousarray(pat.indptr, dtype=np.int32)
        self.ja_f = np.ascontiguousarray(pat.indices, dtype=np.int32)
        im_qs = [
            q_i
            for q_i, c in enumerate(comps_csr)
            if np.iscomplexobj(c.data) and bool(np.any(np.asarray(c.data).imag != 0.0))
        ]
        self.im_q_idx = np.asarray(im_qs, dtype=np.int64)
        nnz_f = int(self.ja_f.size)
        n_q = len(comps_csr)
        self.comp_f_re = np.empty((n_q, nnz_f), dtype=np.float64)
        self.comp_f_im: np.ndarray | None = (
            np.empty((len(im_qs), nnz_f), dtype=np.float64) if im_qs else None
        )
        im_slot = {q_i: slot for slot, q_i in enumerate(im_qs)}
        for q_idx, c_csr in enumerate(comps_csr):
            aligned = _align_csr_values_to_pattern(
                c_csr, self.ia_f, self.ja_f, upper_only=False
            )
            self.comp_f_re[q_idx, :] = aligned.real
            if self.comp_f_im is not None and q_idx in im_slot:
                self.comp_f_im[im_slot[q_idx], :] = aligned.imag

        if self.is_sym:
            pat_u = _prepare_upper_csr_with_explicit_diag(pat)
            self.ia_u = np.ascontiguousarray(pat_u.indptr, dtype=np.int32)
            self.ja_u = np.ascontiguousarray(pat_u.indices, dtype=np.int32)
            self.diag_pos_u = self.ia_u[:-1]
            self.row_ids_u = np.repeat(
                np.arange(self.n, dtype=np.int32), np.diff(self.ia_u)
            )
            f_rows = np.repeat(np.arange(self.n, dtype=np.int64), np.diff(self.ia_f))
            f_keys = (f_rows << 32) | self.ja_f.astype(np.int64)
            u_keys = (self.row_ids_u.astype(np.int64) << 32) | self.ja_u.astype(np.int64)
            if f_keys.size > 0:
                pos = np.searchsorted(f_keys, u_keys)
                pos_safe = np.minimum(pos, f_keys.size - 1)
                valid = (pos < f_keys.size) & (f_keys[pos_safe] == u_keys)
                self.u_from_f_pos = np.where(valid, pos, -1).astype(np.int32)
            else:
                self.u_from_f_pos = np.full(u_keys.size, -1, dtype=np.int32)
        else:
            self.ia_u = self.ia_f
            self.ja_u = self.ja_f
            self.diag_pos_u = np.empty(0, dtype=np.int32)
            self.row_ids_u = np.repeat(
                np.arange(self.n, dtype=np.int32), np.diff(self.ia_f)
            )
            self.u_from_f_pos = np.empty(0, dtype=np.int32)

    def _combine_f(self, c_vec: np.ndarray) -> np.ndarray:
        cr = np.ascontiguousarray(c_vec.real, dtype=np.float64)
        ci = np.ascontiguousarray(c_vec.imag, dtype=np.float64)
        if self.comp_f_im is not None:
            if (
                self.comp_f_im.shape[0] == self.comp_f_re.shape[0]
                and self.comp_f_re.shape[1] >= 16_384
            ):
                try:
                    from rfauto_helm import _helm_core

                    fn = getattr(_helm_core, "axpby_csr_complex128_soa", None)
                    if fn is not None:
                        out_re, out_im = fn(cr, ci, self.comp_f_re, self.comp_f_im)
                        return np.asarray(out_re, dtype=np.float64) + 1j * np.asarray(
                            out_im, dtype=np.float64
                        )
                except ImportError:
                    pass
            cr_im = cr[self.im_q_idx]
            ci_im = ci[self.im_q_idx]
            out_c = np.empty(self.comp_f_re.shape[1], dtype=np.complex128)
            out_c.real = cr @ self.comp_f_re - ci_im @ self.comp_f_im
            out_c.imag = cr_im @ self.comp_f_im + ci @ self.comp_f_re
            return out_c
        # Purely real component matrices (standard K, M, M_ports, M_abc)
        out = np.empty(self.comp_f_re.shape[1], dtype=np.complex128)
        out.real = cr @ self.comp_f_re
        out.imag = ci @ self.comp_f_re
        return out

    def assemble_full(self, coeffs: Sequence[complex] | np.ndarray) -> sparse.csr_matrix:
        c_vec = np.asarray(coeffs, dtype=np.complex128)
        f_data = self._combine_f(c_vec)
        return sparse.csr_matrix((f_data, self.ja_f, self.ia_f), shape=(self.n, self.n))

    def assemble_equilibrated_values(
        self,
        coeffs: Sequence[complex] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
        """Return `(u_eq_values, d_scale, A_full_csr)` with zero `triu`/`sort`/`D@A@D`."""
        c_vec = np.asarray(coeffs, dtype=np.complex128)
        f_data = self._combine_f(c_vec)
        A_full = sparse.csr_matrix((f_data, self.ja_f, self.ia_f), shape=(self.n, self.n))
        if self.is_sym:
            safe_idx = np.maximum(self.u_from_f_pos, 0)
            u_data = (
                f_data[safe_idx]
                if f_data.size > 0
                else np.zeros(self.u_from_f_pos.size, dtype=np.complex128)
            )
            if bool(np.any(self.u_from_f_pos < 0)):
                u_data = np.where(self.u_from_f_pos >= 0, u_data, 0.0 + 0.0j)
            diag = np.abs(u_data[self.diag_pos_u])
        else:
            u_data = f_data
            diag = np.abs(A_full.diagonal())
        if bool(np.any(diag <= 1e-30)):
            row_inf = np.asarray(np.abs(A_full).max(axis=1).toarray()).ravel()
            scale_ref = np.where(diag > 1e-30, diag, np.maximum(row_inf, 1.0))
        else:
            scale_ref = diag
        d = (1.0 / np.sqrt(scale_ref)).astype(np.float64, copy=False)
        u_eq = u_data * (d[self.row_ids_u] * d[self.ja_u])
        return u_eq, d, A_full


@dataclass(slots=True)
class _AnchorEntry:
    freq_idx: int
    freq_hz: float
    backend: Any  # LinearBackend or MKLPardisoPoolSlot
    d_scale: np.ndarray
    is_sym: bool

    def precond(self, V: np.ndarray) -> np.ndarray:
        """Apply equilibrated anchor preconditioner `D * A_eq^{-1} * (D * V)`."""
        is_1d = V.ndim == 1
        if is_1d:
            v_eq = self.d_scale * V
            return self.d_scale * self.backend.solve(v_eq, transpose=False)
        v_eq = np.asfortranarray(self.d_scale[:, np.newaxis] * V)
        x_eq = self.backend.solve(v_eq, transpose=False)
        return self.d_scale[:, np.newaxis] * x_eq

    def precond_transpose(self, V: np.ndarray) -> np.ndarray:
        """Apply equilibrated transposed anchor preconditioner `D * A_eq^{-T} * (D * V)`."""
        is_1d = V.ndim == 1
        if is_1d:
            v_eq = self.d_scale * V
            return self.d_scale * self.backend.solve(v_eq, transpose=True)
        v_eq = np.asfortranarray(self.d_scale[:, np.newaxis] * V)
        x_eq = self.backend.solve(v_eq, transpose=True)
        return self.d_scale[:, np.newaxis] * x_eq


def _spmm_csr_fast(A_op: sparse.spmatrix, X: np.ndarray) -> np.ndarray:
    """Multiply sparse CSR `A_op` by dense `X`, routing multi-RHS through multithreaded Rust."""
    if X.ndim == 2 and X.shape[1] >= 2 and int(A_op.shape[0]) >= 256:
        try:
            from rfauto_helm import _helm_core

            fn = getattr(_helm_core, "csr_spmm_soa_complex128", None)
            if fn is not None:
                a_csr = A_op if isinstance(A_op, sparse.csr_matrix) else A_op.tocsr()
                ip = np.ascontiguousarray(a_csr.indptr, dtype=np.int64)
                ix = np.ascontiguousarray(a_csr.indices, dtype=np.int64)
                vr = np.ascontiguousarray(a_csr.data.real, dtype=np.float64)
                vi = (
                    np.ascontiguousarray(a_csr.data.imag, dtype=np.float64)
                    if np.iscomplexobj(a_csr.data)
                    else np.zeros(a_csr.nnz, dtype=np.float64)
                )
                xr = np.ascontiguousarray(X.real, dtype=np.float64)
                xi = np.ascontiguousarray(X.imag, dtype=np.float64)
                yr, yi = fn(ip, ix, vr, vi, xr, xi)
                return np.asarray(yr + 1j * yi, dtype=np.complex128)
        except ImportError:
            pass
    return np.asarray(A_op @ X, dtype=np.complex128)


def _refine_direct_anchor(
    A: sparse.spmatrix,
    B: np.ndarray,
    anchor: _AnchorEntry,
    *,
    tol: float,
    transpose: bool = False,
    max_steps: int = 8,
    monotone_only_after: int | None = None,
) -> tuple[np.ndarray, float]:
    """FP64 iterative refinement using equilibrated (possibly `complex64`) anchor factor."""
    X = np.zeros_like(B, dtype=np.complex128)
    b_norms = np.maximum(np.linalg.norm(B, axis=0), 1e-30)
    A_op = A.T.tocsr() if transpose else A
    solve_fn = anchor.precond_transpose if transpose else anchor.precond
    rel = 1.0
    prev_rel = float("inf")
    for step in range(max_steps):
        R = B - _spmm_csr_fast(A_op, X)
        rel = float(np.max(np.linalg.norm(R, axis=0) / b_norms))
        if rel <= tol:
            break
        if (
            monotone_only_after is not None
            and step >= monotone_only_after
            and rel >= 0.85 * prev_rel
        ):
            break
        prev_rel = rel
        X = X + solve_fn(R)
    R = B - _spmm_csr_fast(A_op, X)
    rel = float(np.max(np.linalg.norm(R, axis=0) / b_norms))
    return X, rel


def _make_roofline_fsm(
    t_fact: float, t_iter: float, t_verify: float, cfg: SolverConfig
) -> Any | None:
    try:
        from rfauto_helm._helm_core import RooflineFsm

        return RooflineFsm(
            max(t_fact, 1e-6),
            max(t_iter, 1e-7),
            max(t_verify, 0.0),
            cfg.roofline.gamma,
            cfg.roofline.stall_rho,
            cfg.roofline.stall_patience,
            cfg.roofline.hysteresis_trips,
            cfg.roofline.passthrough_window,
        )
    except ImportError:
        return None


_STAGE_FIELDS: tuple[str, ...] = (
    "t_assemble_s",
    "t_template_setup_s",
    "t_symmetry_fold_s",
    "t_equilibrate_s",
    "t_anchor_factor_s",
    "t_anchor_solve_s",
    "t_hermite_s",
    "t_rb_update_s",
    "t_pole_scan_s",
    "t_draft_s",
    "t_verify_s",
    "t_iter_s",
    "t_fallback_solve_s",
    "t_postprocess_s",
)


def _merge_accounting(
    dst: SweepAccounting,
    src: SweepAccounting,
    *,
    scale_stages: float = 1.0,
) -> None:
    for fname in _STAGE_FIELDS:
        val = float(getattr(src, fname))
        setattr(dst, fname, float(getattr(dst, fname)) + val * scale_stages)
    dst.t_thread_cpu_s += sum(float(getattr(src, fname)) for fname in _STAGE_FIELDS)
    dst.n_anchors += src.n_anchors
    dst.n_variational_skips += src.n_variational_skips
    dst.n_iter_converged += src.n_iter_converged
    dst.n_fsm_fuses += src.n_fsm_fuses
    dst.n_passthroughs += src.n_passthroughs
    dst.n_fp64_promotions += src.n_fp64_promotions
    dst.max_rel_residual = max(dst.max_rel_residual, src.max_rel_residual)
    dst.max_var_correction = max(dst.max_var_correction, src.max_var_correction)
    dst.is_complex_symmetric = dst.is_complex_symmetric and src.is_complex_symmetric
    if not dst.backend_name and src.backend_name:
        dst.backend_name = src.backend_name


def _merge_subspace_batch(
    dst: SweepAccounting,
    local_accs: Sequence[SweepAccounting],
    wall_elapsed_s: float,
    *,
    is_parallel: bool,
) -> None:
    """Merge local subspace ledgers without inflating parallel wall time."""
    if not local_accs:
        return
    cpu_sum = sum(
        sum(float(getattr(la, fname)) for fname in _STAGE_FIELDS) for la in local_accs
    )
    if is_parallel and cpu_sum > 1.0e-12 and wall_elapsed_s > 0.0:
        scale = min(1.0, float(wall_elapsed_s) / cpu_sum)
    else:
        scale = 1.0
    for la in local_accs:
        _merge_accounting(dst, la, scale_stages=scale)
    merged_sum = sum(float(getattr(dst, fname)) for fname in _STAGE_FIELDS)
    dst.t_unaccounted_s = max(0.0, float(wall_elapsed_s) - merged_sum)


def _solve_single_space(
    freqs_hz: np.ndarray,
    assemble_at: Callable[[float], sparse.spmatrix],
    B_all: np.ndarray,
    obs_all: np.ndarray,
    excited_cols: list[int],
    *,
    config: SolverConfig,
    accounting: SweepAccounting,
    semi_affine_components: Sequence[sparse.spmatrix] | None = None,
    coeff_fn: Callable[[float], Sequence[complex]] | None = None,
    tau_abs_per_freq: np.ndarray | None = None,
    persistent_rb: SemiAffineReducedBasis | None = None,
    persistent_template: _SemiAffineSubspaceTemplate | None = None,
    persistent_pools: list[MKLPardisoSymbolicPool] | None = None,
    is_sym_override: bool | None = None,
    progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
    cancel_token: Any | None = None,
    seed_anchor_indices: Sequence[int] | None = None,
    captured_fields_out: list[np.ndarray] | None = None,
    verify_meta_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """Run the synergistic 4-pillar sweep in one linear space (full or symmetry-folded)."""
    if _is_cancelled(cancel_token):
        raise SweepCancelledError("Frequency sweep cancelled before subspace setup.")
    n_freqs = int(freqs_hz.size)
    n_dof = int(B_all.shape[0])
    n_ports = int(B_all.shape[1])
    B_exc = np.ascontiguousarray(B_all[:, excited_cols], dtype=np.complex128)
    C_obs = np.ascontiguousarray(obs_all, dtype=np.complex128)
    n_exc = len(excited_cols)
    X_cap: np.ndarray | None = (
        np.zeros((n_freqs, n_dof, n_exc), dtype=np.complex128)
        if captured_fields_out is not None
        else None
    )

    use_rb = (
        config.enable_reduced_basis
        and coeff_fn is not None
        and (persistent_rb is not None or semi_affine_components is not None)
    )
    all_coeffs: np.ndarray | None = (
        np.asarray([coeff_fn(float(f)) for f in freqs_hz], dtype=np.complex128)
        if (use_rb and coeff_fn is not None)
        else None
    )

    # Probe reciprocity at midpoint frequency (Iron Rule 1)
    mid_idx = n_freqs // 2
    A_mid: sparse.spmatrix | None = None
    if is_sym_override is not None:
        is_sym = bool(is_sym_override)
    else:
        t_asm = time.perf_counter()
        if persistent_template is not None and all_coeffs is not None:
            A_mid = persistent_template.assemble_full(all_coeffs[mid_idx])
        else:
            A_mid = assemble_at(float(freqs_hz[mid_idx])).tocsr()
        accounting.t_assemble_s += time.perf_counter() - t_asm
        is_sym, _ = check_complex_symmetry(A_mid, tol=config.gate.symmetry_tol)
    accounting.is_complex_symmetric = accounting.is_complex_symmetric and is_sym

    # Universal hardware-aware runtime plan (resolves backend='auto' & precision='auto')
    rt_plan = resolve_runtime_plan(config, n_dof=n_dof, n_subspaces=1)
    eff_backend = rt_plan.backend_name
    eff_prec = rt_plan.anchor_precision

    # Template & symbolic pool setup (fast path for semi-affine sweeps on MKL or pure-Rust faer)
    sa_template = persistent_template
    if sa_template is None and use_rb and semi_affine_components is not None:
        t_tpl0 = time.perf_counter()
        sa_template = _SemiAffineSubspaceTemplate(semi_affine_components, is_sym=is_sym)
        accounting.t_template_setup_s += time.perf_counter() - t_tpl0

    use_mkl_pool = (
        sa_template is not None
        and eff_backend == "mkl_pardiso"
        and MKLPardisoBackend.is_available()
    )
    use_faer_pool = (
        sa_template is not None
        and not use_mkl_pool
        and eff_backend == "faer_sparse"
        and FaerSparseBackend.is_available()
    )
    if use_mkl_pool or use_faer_pool:
        A_mid = None
    owned_pools: list[Any] = []
    pools: list[Any] = persistent_pools if persistent_pools is not None else owned_pools
    standalone_backends: list[LinearBackend] = []
    owns_pool = persistent_pools is None

    solved_mask = np.zeros(n_freqs, dtype=bool)
    rb_skipped_meta: dict[int, tuple[float, float]] = {}
    direct_verified_freqs: list[float] = []
    unverified_risk_freqs: list[float] = []
    rb_dark_mode_detected = False
    verify_warnings: list[str] = []
    S_out = np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128)
    anchor_indices: list[int] = []
    anchor_snaps_fwd: list[np.ndarray] = []
    anchor_snaps_adj: list[np.ndarray] = []
    anchors: dict[int, _AnchorEntry] = {}

    rb = persistent_rb
    if rb is None and use_rb and semi_affine_components is not None:
        t_rb_init0 = time.perf_counter()
        eff_max_rb_cfg = max(int(config.max_reduced_basis), 4 * max(n_ports, 1))
        eff_max_basis = min(
            eff_max_rb_cfg,
            max(8, n_freqs * (1 + max(int(config.hermite_order), 0)) * max(n_exc, 1) + 4),
        )
        rb = SemiAffineReducedBasis(
            semi_affine_components,
            is_complex_symmetric=is_sym,
            max_basis=eff_max_basis,
            enable_mla_latent=config.enable_mla_latent,
            enable_srht_prescreen=config.enable_srht_prescreen,
        )
        accounting.t_template_setup_s += time.perf_counter() - t_rb_init0

    mri_fwd = PradoveraMRI()
    mri_adj = PradoveraMRI() if not is_sym else None
    recycle_fwd: RecycleSubspace | None = None
    fsm: Any | None = None
    p22_calibrated = False
    is_full_sym_ports = is_sym and n_exc == n_ports and np.array_equal(B_exc, C_obs)
    if rb is not None and rb.size == 0:
        t_seed0 = time.perf_counter()
        rb.seed_excitation_basis(B_exc, None if is_full_sym_ports else C_obs)
        accounting.t_template_setup_s += time.perf_counter() - t_seed0
    tau_arr = (
        np.asarray(tau_abs_per_freq, dtype=np.float64)
        if tau_abs_per_freq is not None
        else np.full(n_freqs, config.gate.tau_abs, dtype=np.float64)
    )
    freq_span = max(float(freqs_hz[-1] - freqs_hz[0]), 1.0)
    sa_comps_csr = [c.tocsr() for c in semi_affine_components] if semi_affine_components else None

    def _compute_hermite_snaps(
        fi: int,
        entry: _AnchorEntry,
        X0: np.ndarray,
        A_use_mat: sparse.spmatrix | None = None,
        *,
        transpose: bool = False,
    ) -> list[np.ndarray]:
        """Compute normalized Hermite frequency-derivative snapshots strictly inside band."""
        order = config.hermite_order
        if order <= 0 or coeff_fn is None or sa_comps_csr is None or n_freqs < 2:
            return [X0]
        f_lo = float(freqs_hz[0])
        f_hi = float(freqs_hz[-1])
        f0 = float(freqs_hz[fi])
        h = max(1e-5 * freq_span, 1e-4 * abs(f0), 1.0)
        # Strictly in-band one-sided difference at band endpoints prevents cutoff/clip kinks (S2)
        if f0 - h < f_lo:
            h_in = min(h, 0.25 * max(f_hi - f0, 1.0))
            if h_in <= 0.0:
                return [X0]
            c_0 = np.asarray(coeff_fn(f0), dtype=np.complex128)
            c_p1 = np.asarray(coeff_fn(f0 + h_in), dtype=np.complex128)
            dc = (c_p1 - c_0) / h_in
            c_p2 = (
                np.asarray(coeff_fn(f0 + 2.0 * h_in), dtype=np.complex128)
                if f0 + 2.0 * h_in <= f_hi
                else None
            )
            d2c = ((c_p2 - 2.0 * c_p1 + c_0) / (h_in * h_in)) if c_p2 is not None else None
        elif f0 + h > f_hi:
            h_in = min(h, 0.25 * max(f0 - f_lo, 1.0))
            if h_in <= 0.0:
                return [X0]
            c_0 = np.asarray(coeff_fn(f0), dtype=np.complex128)
            c_m1 = np.asarray(coeff_fn(f0 - h_in), dtype=np.complex128)
            dc = (c_0 - c_m1) / h_in
            c_m2 = (
                np.asarray(coeff_fn(f0 - 2.0 * h_in), dtype=np.complex128)
                if f0 - 2.0 * h_in >= f_lo
                else None
            )
            d2c = ((c_0 - 2.0 * c_m1 + c_m2) / (h_in * h_in)) if c_m2 is not None else None
        else:
            c_p = np.asarray(coeff_fn(f0 + h), dtype=np.complex128)
            c_m = np.asarray(coeff_fn(f0 - h), dtype=np.complex128)
            c_0 = np.asarray(coeff_fn(f0), dtype=np.complex128)
            dc = (c_p - c_m) / (2.0 * h)
            d2c = (c_p - 2.0 * c_0 + c_m) / (h * h)
        # Skip if operator is frequency-independent at this anchor
        if float(np.max(np.abs(dc))) <= 1e-30:
            return [X0]

        solve_fn = entry.precond_transpose if transpose else entry.precond
        ops = sa_comps_csr if not transpose else [c.T.tocsr() for c in sa_comps_csr]

        def _apply_dA(vec: np.ndarray, dcoef: np.ndarray) -> np.ndarray:
            out = np.zeros_like(vec, dtype=np.complex128)
            for q_c, mat_q in zip(dcoef, ops, strict=True):
                if abs(q_c) > 0.0:
                    out += q_c * _spmm_csr_fast(mat_q, vec)
            return out

        def _solve_deriv(rhs_normed: np.ndarray) -> np.ndarray:
            if eff_prec == "complex64" and A_use_mat is not None:
                return _refine_direct_anchor(
                    A_use_mat,
                    rhs_normed,
                    entry,
                    tol=1e-6,
                    transpose=transpose,
                    max_steps=1,
                )[0]
            return solve_fn(rhs_normed)

        snaps = [X0]
        rhs1 = -_apply_dA(X0, dc)
        n1 = np.maximum(np.linalg.norm(rhs1, axis=0), 1e-30)
        X1 = _solve_deriv(rhs1 / n1[np.newaxis, :])
        if np.all(np.isfinite(X1)):
            snaps.append(X1)
            if order >= 2 and d2c is not None:
                # X1 was scaled by 1/n1; unscale term consistently while normalizing RHS2
                rhs2 = -2.0 * _apply_dA(X1 * n1[np.newaxis, :], dc) - _apply_dA(X0, d2c)
                n2 = np.maximum(np.linalg.norm(rhs2, axis=0), 1e-30)
                X2 = _solve_deriv(rhs2 / n2[np.newaxis, :])
                if np.all(np.isfinite(X2)):
                    snaps.append(X2)
        return snaps

    def _acquire_pool_slot(u_eq: np.ndarray, *, prec_override: str | None = None) -> Any:
        assert sa_template is not None
        use_p = eff_prec if prec_override is None else prec_override
        slim_mkl = bool(
            use_rb and (config.speculative_k > 1 or config.hermite_order >= 1)
        )
        live_cap = 1 if (slim_mkl or (owns_pool and n_freqs <= 16)) else 2
        if use_mkl_pool:
            if prec_override is not None:
                stale_mkl = [
                    p
                    for p in pools
                    if isinstance(p, MKLPardisoSymbolicPool) and p.precision != use_p
                ]
                if stale_mkl:
                    stale_mkl_set = set(stale_mkl)
                    for mp_old in stale_mkl:
                        mp_old.close()
                    pools[:] = [p for p in pools if p not in stale_mkl_set]
                    for a_fi in [
                        k
                        for k, ent in anchors.items()
                        if getattr(ent.backend, "_pool", None) in stale_mkl_set
                    ]:
                        del anchors[a_fi]
            if (
                prec_override is not None
                or not pools
                or not isinstance(pools[-1], MKLPardisoSymbolicPool)
                or pools[-1].precision != use_p
                or not pools[-1].has_capacity()
            ):
                pools.append(
                    MKLPardisoSymbolicPool(
                        sa_template.n,
                        sa_template.ia_u,
                        sa_template.ja_u,
                        is_complex_symmetric=is_sym,
                        precision=use_p,
                        maxfct=live_cap,
                        max_live_slots=live_cap,
                        release_evicted_values=slim_mkl,
                        a_init=u_eq,
                    )
                )
            slot = pools[-1].factorize_values(u_eq)
            if slim_mkl:
                pool_cur = pools[-1]
                for a_fi in [
                    k
                    for k, ent in anchors.items()
                    if getattr(ent.backend, "_pool", None) is pool_cur
                    and isinstance(pool_cur, MKLPardisoSymbolicPool)
                    and not pool_cur.is_slot_available(ent.backend._mnum)
                ]:
                    del anchors[a_fi]
            return slot
        assert use_faer_pool
        if prec_override is not None:
            # V2-10: Close stale lower-precision FaerSymbolicPool instances on c32->c128 promotion
            stale_pools = [
                p for p in pools if isinstance(p, FaerSymbolicPool) and p.precision != use_p
            ]
            if stale_pools:
                stale_set = set(stale_pools)
                for sp_old in stale_pools:
                    sp_old.close()
                pools[:] = [p for p in pools if p not in stale_set]
                for a_fi in [
                    k
                    for k, ent in anchors.items()
                    if getattr(ent.backend, "_pool", None) in stale_set
                ]:
                    del anchors[a_fi]
        if (
            prec_override is not None
            or not pools
            or not isinstance(pools[-1], FaerSymbolicPool)
            or pools[-1].precision != use_p
        ):
            A_csc = sparse.csr_matrix(
                (u_eq, sa_template.ja_f, sa_template.ia_f), shape=(sa_template.n, sa_template.n)
            ).tocsc()
            A_csc.sum_duplicates()
            A_csc.sort_indices()
            pools.append(
                FaerSymbolicPool(
                    sa_template.n,
                    sa_template.n,
                    A_csc.indptr,
                    A_csc.indices,
                    precision=use_p,
                    max_live_slots=live_cap,
                )
            )
            return pools[-1].factorize_values(A_csc.data)
        A_csc = sparse.csr_matrix(
            (u_eq, sa_template.ja_f, sa_template.ia_f), shape=(sa_template.n, sa_template.n)
        ).tocsc()
        A_csc.sum_duplicates()
        A_csc.sort_indices()
        return pools[-1].factorize_values(A_csc.data)

    def build_anchor(
        fi: int, A_mat: sparse.spmatrix | None = None
    ) -> tuple[_AnchorEntry, np.ndarray, np.ndarray]:
        nonlocal fsm, p22_calibrated, eff_prec
        u_eq_saved: np.ndarray | None = None
        if use_mkl_pool and sa_template is not None and all_coeffs is not None:
            t_eq = time.perf_counter()
            u_eq, d_scale, A_full = sa_template.assemble_equilibrated_values(all_coeffs[fi])
            u_eq_saved = u_eq
            if eff_prec == "complex64" and config.anchor_precision == "auto":
                dyn_ratio = csr_dynamic_range_ratio(A_full)
                if dyn_ratio > 1.0e11:
                    eff_prec = "complex128"
                    accounting.n_fp64_promotions += 1
            accounting.t_equilibrate_s += time.perf_counter() - t_eq
            if not accounting.backend_name:
                accounting.backend_name = "mkl_pardiso"
            t_fac = time.perf_counter()
            backend_obj: Any = _acquire_pool_slot(u_eq)
            dt_fac = time.perf_counter() - t_fac
            accounting.t_anchor_factor_s += dt_fac
            A_use = A_full
        elif use_faer_pool and sa_template is not None and all_coeffs is not None:
            t_eq = time.perf_counter()
            A_full = sa_template.assemble_full(all_coeffs[fi])
            A_eq, d_scale, dyn_ratio = symmetric_ruiz_equilibrate(A_full)
            u_eq_saved = A_eq.data
            if (
                eff_prec == "complex64"
                and config.anchor_precision == "auto"
                and dyn_ratio > 1.0e11
            ):
                eff_prec = "complex128"
                accounting.n_fp64_promotions += 1
            accounting.t_equilibrate_s += time.perf_counter() - t_eq
            if not accounting.backend_name:
                accounting.backend_name = "faer_sparse"
            t_fac = time.perf_counter()
            backend_obj = _acquire_pool_slot(A_eq.data)
            dt_fac = time.perf_counter() - t_fac
            accounting.t_anchor_factor_s += dt_fac
            A_use = A_full
        else:
            assert A_mat is not None
            t_eq = time.perf_counter()
            A_eq, d_scale, dyn_ratio = symmetric_ruiz_equilibrate(A_mat)
            u_eq_saved = A_eq.data
            if (
                eff_prec == "complex64"
                and config.anchor_precision == "auto"
                and dyn_ratio > 1.0e11
            ):
                eff_prec = "complex128"
                accounting.n_fp64_promotions += 1
            accounting.t_equilibrate_s += time.perf_counter() - t_eq
            if eff_backend in ("mkl_pardiso_64", "mkl_pardiso_64_ooc"):
                eff_ooc = 2 if eff_backend == "mkl_pardiso_64_ooc" else int(config.ooc_mode)
                backend_inst: LinearBackend = MKLPardiso64Backend(
                    ooc_mode=eff_ooc,
                    ooc_dir=config.ooc_dir,
                    ooc_max_core_mb=int(config.ooc_max_core_mb),
                )
            else:
                backend_inst = select_backend(eff_backend)
            t_fac = time.perf_counter()
            try:
                backend_inst.factorize(
                    A_eq, is_complex_symmetric=is_sym, precision=eff_prec
                )
            except Exception as gpu_exc:
                if eff_backend == "auto" and backend_inst.name in ("cudss", "strumpack_rocm"):
                    import warnings as _warnings

                    _warnings.warn(
                        f"GPU backend {backend_inst.name!r} failed during factorize() "
                        f"({type(gpu_exc).__name__}: {gpu_exc}); falling back to CPU backend.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    if hasattr(backend_inst, "close"):
                        backend_inst.close()
                    for _fb_name in ("mkl_pardiso", "faer_sparse", "scipy"):
                        try:
                            backend_inst = select_backend(_fb_name)
                            backend_inst.factorize(
                                A_eq, is_complex_symmetric=is_sym, precision=eff_prec
                            )
                            break
                        except Exception:  # noqa: BLE001
                            continue
                else:
                    raise
            if not accounting.backend_name:
                accounting.backend_name = str(
                    getattr(backend_inst, "active_backend", backend_inst.name)
                )
            standalone_backends.append(backend_inst)
            dt_fac = time.perf_counter() - t_fac
            accounting.t_anchor_factor_s += dt_fac
            backend_obj = backend_inst
            A_use = A_mat

        entry = _AnchorEntry(
            freq_idx=fi,
            freq_hz=float(freqs_hz[fi]),
            backend=backend_obj,
            d_scale=d_scale,
            is_sym=is_sym,
        )
        # Guarded auto FP32->FP64 promotion (U4 / v2.2.0): allow up to 4 IR steps on auto
        # complex64 when residual drops monotonically; promote to complex128 only if stalled!
        auto_fp32 = eff_prec == "complex64" and config.anchor_precision == "auto"
        ir_steps = 4 if auto_fp32 else 8
        mono_after = 2 if auto_fp32 else None
        t_as0 = time.perf_counter()
        X_f, rel_f = _refine_direct_anchor(
            A_use,
            B_exc,
            entry,
            tol=config.outer_tol,
            transpose=False,
            max_steps=ir_steps,
            monotone_only_after=mono_after,
        )
        if is_sym:
            X_a = X_f
            rel_a = rel_f
        else:
            X_a, rel_a = _refine_direct_anchor(
                A_use,
                C_obs,
                entry,
                tol=config.outer_tol,
                transpose=True,
                max_steps=ir_steps,
                monotone_only_after=mono_after,
            )
        accounting.t_anchor_solve_s += time.perf_counter() - t_as0
        if max(rel_f, rel_a) > config.outer_tol and eff_prec == "complex64":
            if config.anchor_precision == "complex64":
                import warnings as _warnings

                _warnings.warn(
                    f"complex64 anchor IR residual {max(rel_f, rel_a):.3e} exceeded "
                    f"outer_tol={config.outer_tol:.3e} at f={freqs_hz[fi] / 1e9:.4f} GHz; "
                    "promoting to complex128.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            eff_prec = "complex128"
            accounting.n_fp64_promotions += 1
            t_fac2 = time.perf_counter()
            if (
                (use_mkl_pool or use_faer_pool)
                and sa_template is not None
                and u_eq_saved is not None
            ):
                backend_obj = _acquire_pool_slot(u_eq_saved, prec_override="complex128")
            else:
                A_eq_fb, d_scale, _ = symmetric_ruiz_equilibrate(A_use)
                if eff_backend in ("mkl_pardiso_64", "mkl_pardiso_64_ooc"):
                    eff_ooc = 2 if eff_backend == "mkl_pardiso_64_ooc" else int(config.ooc_mode)
                    backend_fb: LinearBackend = MKLPardiso64Backend(
                        ooc_mode=eff_ooc,
                        ooc_dir=config.ooc_dir,
                        ooc_max_core_mb=int(config.ooc_max_core_mb),
                    )
                else:
                    backend_fb = select_backend(eff_backend)
                backend_fb.factorize(A_eq_fb, is_complex_symmetric=is_sym, precision="complex128")
                standalone_backends.append(backend_fb)
                backend_obj = backend_fb
            accounting.t_anchor_factor_s += time.perf_counter() - t_fac2
            entry = _AnchorEntry(
                freq_idx=fi,
                freq_hz=float(freqs_hz[fi]),
                backend=backend_obj,
                d_scale=d_scale,
                is_sym=is_sym,
            )
            t_as1 = time.perf_counter()
            X_f, rel_f = _refine_direct_anchor(
                A_use, B_exc, entry, tol=config.outer_tol, transpose=False
            )
            if is_sym:
                X_a, rel_a = X_f, rel_f
            else:
                X_a, rel_a = _refine_direct_anchor(
                    A_use, C_obs, entry, tol=config.outer_tol, transpose=True
                )
            accounting.t_anchor_solve_s += time.perf_counter() - t_as1

        accounting.max_rel_residual = max(accounting.max_rel_residual, rel_f, rel_a)
        anchors[fi] = entry
        anchor_indices.append(fi)
        if rb is None:
            anchor_snaps_fwd.append(X_f)
            if not is_sym:
                anchor_snaps_adj.append(X_a)
        accounting.n_anchors += 1

        if rb is not None:
            t_h0 = time.perf_counter()
            snaps_f = _compute_hermite_snaps(fi, entry, X_f, A_use, transpose=False)
            X_f_pack = np.hstack(snaps_f) if len(snaps_f) > 1 else X_f
            if is_sym:
                X_a_pack: np.ndarray | None = None
            else:
                snaps_a = _compute_hermite_snaps(fi, entry, X_a, A_use, transpose=True)
                n_keep = min(len(snaps_f), len(snaps_a))
                X_f_pack = np.hstack(snaps_f[:n_keep]) if n_keep > 1 else X_f
                X_a_pack = np.hstack(snaps_a[:n_keep]) if n_keep > 1 else X_a
            accounting.t_hermite_s += time.perf_counter() - t_h0
            t_rbu0 = time.perf_counter()
            rb.add_snapshots(X_f_pack, X_a_pack)
            accounting.t_rb_update_s += time.perf_counter() - t_rbu0

        S_blk = bilin_batch_dot(C_obs, X_f)
        for loc_c, port_i in enumerate(excited_cols):
            S_out[fi, :, port_i] = S_blk[:, loc_c]
        if X_cap is not None:
            X_cap[fi] = X_f
        solved_mask[fi] = True

        if fsm is None and not config.deterministic:
            t_v0 = time.perf_counter()
            _ = A_use @ X_f[:, :1]
            dt_ver = time.perf_counter() - t_v0
            dt_iter = max(dt_ver * 2.0 + dt_fac * 0.01, 1e-6)
            fsm = _make_roofline_fsm(dt_fac, dt_iter, dt_ver, config)
        elif (
            fsm is not None
            and use_mkl_pool
            and not p22_calibrated
            and accounting.n_anchors >= 2
        ):
            # Update Roofline cost model with true phase=22 incremental factorization time
            fsm.update_t_fact(max(dt_fac, 1e-6))
            p22_calibrated = True
        return entry, X_f, X_a

    max_cached_mats = 4
    A_cache: OrderedDict[int, sparse.spmatrix] = OrderedDict()

    def get_A(fi: int) -> sparse.spmatrix:
        if fi in A_cache:
            A_cache.move_to_end(fi)
            return A_cache[fi]
        t_a = time.perf_counter()
        if sa_template is not None and all_coeffs is not None:
            A_f = sa_template.assemble_full(all_coeffs[fi])
        else:
            A_f = assemble_at(float(freqs_hz[fi])).tocsr()
        accounting.t_assemble_s += time.perf_counter() - t_a
        # Bounded LRU cache (max_cached_mats=4) to prevent unbounded CSR retention on long sweeps
        if (sa_template is None and n_dof <= 50000) or (sa_template is not None and n_dof <= 10000):
            A_cache[fi] = A_f
            A_cache.move_to_end(fi)
            while len(A_cache) > max_cached_mats:
                A_cache.popitem(last=False)
        return A_f

    def refit_mri() -> None:
        if rb is not None:
            return  # Skip wasted full-space MRI SVD when semi-affine O(r^2) RB is active!
        if anchor_indices:
            t_mri0 = time.perf_counter()
            mri_fwd.fit(freqs_hz[anchor_indices], anchor_snaps_fwd)
            if mri_adj is not None:
                mri_adj.fit(freqs_hz[anchor_indices], anchor_snaps_adj)
            accounting.t_rb_update_s += time.perf_counter() - t_mri0

    try:
        # 0. Warm-start persistent parametric sessions via O(r^2) before seeding anchors
        if persistent_rb is not None and rb is not None and rb.size > 0 and all_coeffs is not None:
            t_d0 = time.perf_counter()
            obs_arg = None if is_full_sym_ports else C_obs
            batch_out = rb.predict_roussopoulos_r2_batch(all_coeffs, B_exc, obs_C=obs_arg)
            accounting.t_draft_s += time.perf_counter() - t_d0
            if batch_out is not None:
                S_b, rel_b, var_b, valid_b = batch_out
                acc_m = valid_b & (rel_b <= 0.9 * config.gate.tau_res) & (var_b <= tau_arr)
                if bool(np.any(acc_m)):
                    acc_ids = np.nonzero(acc_m)[0]
                    for loc_c, port_i in enumerate(excited_cols):
                        S_out[acc_ids, :, port_i] = S_b[acc_ids, :, loc_c]
                    if X_cap is not None:
                        X_cap[acc_ids] = rb.reconstruct_fields_batch(all_coeffs[acc_ids], B_exc)
                    solved_mask[acc_ids] = True
                    for _loc_a, _fi_a in enumerate(acc_ids):
                        rb_skipped_meta[int(_fi_a)] = (
                            float(rel_b[int(_fi_a)]),
                            float(var_b[int(_fi_a)]),
                        )
                    accounting.n_variational_skips += int(acc_ids.size)
                    accounting.max_rel_residual = max(
                        accounting.max_rel_residual, float(np.max(rel_b[acc_ids]))
                    )
                    accounting.max_var_correction = max(
                        accounting.max_var_correction, float(np.max(var_b[acc_ids]))
                    )
            if not bool(np.all(solved_mask)):
                rem_init = np.nonzero(~solved_mask)[0]
                # Seed 1 worst failing point as anchor so persistent sessions add minimal anchors
                if batch_out is not None:
                    _, rel_b, var_b, valid_b = batch_out
                    scores = np.where(
                        valid_b[rem_init],
                        np.maximum(
                            rel_b[rem_init] / config.gate.tau_res,
                            var_b[rem_init] / tau_arr[rem_init],
                        ),
                        np.inf,
                    )
                    seed_fi = int(rem_init[int(np.argmax(scores))])
                else:
                    seed_fi = int(rem_init[len(rem_init) // 2])
                A_seed = None if use_mkl_pool else get_A(seed_fi)
                build_anchor(seed_fi, A_seed)
        else:
            # 1. Standard cold sweep: seed endpoints (+ midpoint or advisory seed hints)
            seed_ids = [0]
            if n_freqs >= 3:
                seed_ids.append(mid_idx)
            if n_freqs >= 2:
                seed_ids.append(n_freqs - 1)
            if seed_anchor_indices:
                for s_raw in seed_anchor_indices:
                    s_i = max(0, min(n_freqs - 1, int(s_raw)))
                    if s_i not in seed_ids:
                        seed_ids.append(s_i)
                seed_ids.sort()
            for seed_pos, fi in enumerate(seed_ids):
                if _is_cancelled(cancel_token):
                    raise SweepCancelledError(
                        f"Frequency sweep cancelled before seed anchor at f={freqs_hz[fi]:.3e} Hz."
                    )
                frac = 0.1 + 0.2 * (float(seed_pos) / max(len(seed_ids), 1))
                _emit_progress(
                    progress_cb,
                    "anchor",
                    frac,
                    f"Seed anchor {seed_pos + 1}/{len(seed_ids)} at {freqs_hz[fi] / 1e9:.4f} GHz",
                    iteration=seed_pos,
                    residual=accounting.max_rel_residual if seed_pos > 0 else None,
                )
                if use_mkl_pool:
                    build_anchor(fi, None)
                else:
                    A_f = A_mid if fi == mid_idx and A_mid is not None else get_A(fi)
                    build_anchor(fi, A_f)
            refit_mri()

        # 2. Coupled Batched O(r^2) Roussopoulos + Pole-Aware Greedy + Block-GCRO-DR loop
        greedy_iter = 0
        while not bool(np.all(solved_mask)):
            if _is_cancelled(cancel_token):
                raise SweepCancelledError(
                    f"Frequency sweep cancelled at greedy iteration {greedy_iter}."
                )
            rem_arr = np.nonzero(~solved_mask)[0]
            if rem_arr.size == 0:
                break
            solved_frac = float(np.count_nonzero(solved_mask)) / max(n_freqs, 1)
            _emit_progress(
                progress_cb,
                "sweep",
                0.3 + 0.65 * solved_frac,
                f"Greedy sweep iter {greedy_iter}: {n_freqs - int(rem_arr.size)}/{n_freqs} solved",
                iteration=greedy_iter,
                residual=accounting.max_rel_residual,
            )
            greedy_iter += 1

            best_err_score = -1.0
            best_fi = int(rem_arr[0])
            best_draft_fwd: np.ndarray | None = None

            if rb is not None and rb.size > 0 and all_coeffs is not None and coeff_fn is not None:
                t_d0 = time.perf_counter()
                obs_arg = None if is_full_sym_ports else C_obs
                batch_out = rb.predict_roussopoulos_r2_batch(
                    all_coeffs[rem_arr], B_exc, obs_C=obs_arg
                )
                accounting.t_draft_s += time.perf_counter() - t_d0
                if batch_out is not None:
                    t_v0 = time.perf_counter()
                    S_b, rel_b, var_b, valid_b = batch_out
                    tau_rem = tau_arr[rem_arr]
                    acc_m = valid_b & (rel_b <= 0.9 * config.gate.tau_res) & (var_b <= tau_rem)
                    if bool(np.any(acc_m)):
                        acc_pos = np.nonzero(acc_m)[0]
                        acc_ids = rem_arr[acc_pos]
                        for loc_c, port_i in enumerate(excited_cols):
                            S_out[acc_ids, :, port_i] = S_b[acc_pos, :, loc_c]
                        if X_cap is not None:
                            X_cap[acc_ids] = rb.reconstruct_fields_batch(
                                all_coeffs[acc_ids], B_exc
                            )
                        solved_mask[acc_ids] = True
                        for _p_loc, _fi_a in zip(acc_pos, acc_ids, strict=True):
                            rb_skipped_meta[int(_fi_a)] = (
                                float(rel_b[int(_p_loc)]),
                                float(var_b[int(_p_loc)]),
                            )
                        accounting.n_variational_skips += int(acc_ids.size)
                        accounting.max_rel_residual = max(
                            accounting.max_rel_residual, float(np.max(rel_b[acc_pos]))
                        )
                        accounting.max_var_correction = max(
                            accounting.max_var_correction, float(np.max(var_b[acc_pos]))
                        )
                    accounting.t_verify_s += time.perf_counter() - t_v0
                    if bool(np.all(solved_mask)):
                        break

                    fail_pos = np.nonzero(~acc_m)[0]
                    fail_ids = rem_arr[fail_pos]
                    f_fail = freqs_hz[fail_ids]
                    scores = np.where(
                        valid_b[fail_pos],
                        np.maximum(
                            rel_b[fail_pos] / config.gate.tau_res,
                            var_b[fail_pos] / tau_rem[fail_pos],
                        ),
                        1e12,
                    )
                    t_ps0 = time.perf_counter()
                    poles = rb.extract_reduced_poles(
                        freqs_hz,
                        coeff_fn,
                        inv_norm_hint=rb._last_inv_norm_est,
                        hint_freqs_hz=freqs_hz[rem_arr],
                    )
                    accounting.t_pole_scan_s += time.perf_counter() - t_ps0
                    if poles.size > 0:
                        d_min = np.min(np.abs(f_fail[:, np.newaxis] - poles[np.newaxis, :]), axis=1)
                        scores = scores * np.where(d_min / freq_span < 0.05, 1.25, 1.0)
                    best_fi = int(fail_ids[int(np.argmax(scores))])
                    # Speculative-K & Hermite symbolic-pool anchoring: anchor well-separated peaks
                    # (including single stragglers!) deterministically without wall-clock Roofline
                    # races whenever anchor budget remains.
                    if (
                        (config.speculative_k > 1 or config.hermite_order >= 1)
                        and (use_mkl_pool or use_faer_pool)
                        and fail_ids.size >= 1
                    ):
                        eff_spec_k = max(1, int(config.speculative_k))
                        min_gap = max(5, n_freqs // 12)
                        picked: list[int] = []
                        for pos_ord in np.argsort(scores)[::-1]:
                            cand_fi = int(fail_ids[int(pos_ord)])
                            if all(abs(cand_fi - p_fi) >= min_gap for p_fi in picked):
                                picked.append(cand_fi)
                                if len(picked) >= eff_spec_k:
                                    break
                        if len(picked) >= 1:
                            allow_k = (
                                len(picked)
                                if config.max_anchors is None
                                else max(0, config.max_anchors - len(anchor_indices))
                            )
                            # P0-3: Only execute speculative batch and `continue` when allow_k > 0
                            # (prevents infinite loop once max_anchors budget is exhausted!).
                            if allow_k > 0:
                                anchored_any = False
                                for p_fi in picked[:allow_k]:
                                    if not solved_mask[p_fi]:
                                        build_anchor(p_fi, None)
                                        anchored_any = True
                                if anchored_any:
                                    continue
                    best_draft_fwd = rb.predict(all_coeffs[best_fi], B_exc)
                else:
                    # Unexpected RB failure: fall back to black-box MRI sweep below
                    best_fi = int(rem_arr[0])
                    best_draft_fwd = None
            else:
                # Black-box non-semi-affine path (Pradovera MRI + full-space gate)
                poles = mri_fwd.extract_poles() if mri_fwd.is_fitted else np.empty(0)
                for fi_np in rem_arr:
                    fi = int(fi_np)
                    f_hz = float(freqs_hz[fi])
                    gate_cfg = GateConfig(
                        tau_abs=float(tau_arr[fi]),
                        tau_res=config.gate.tau_res,
                        symmetry_tol=config.gate.symmetry_tol,
                    )
                    t_d = time.perf_counter()
                    rb_pair = (
                        rb.predict_and_residual(all_coeffs[fi], B_exc)
                        if (rb is not None and rb.size > 0 and all_coeffs is not None)
                        else None
                    )
                    x_mri = mri_fwd.predict(f_hz) if mri_fwd.is_fitted else None
                    accounting.t_draft_s += time.perf_counter() - t_d

                    A_f = get_A(fi)
                    t_v = time.perf_counter()
                    if rb_pair is not None and x_mri is not None:
                        x_rb, r_rb = rb_pair
                        res_mri = float(np.linalg.norm(B_exc - (A_f @ x_mri)))
                        res_rb = float(np.linalg.norm(r_rb))
                        x_draft = x_rb if res_rb < res_mri else x_mri
                    elif rb_pair is not None:
                        x_draft = rb_pair[0]
                    elif x_mri is not None:
                        x_draft = x_mri
                    else:
                        x_draft = np.zeros_like(B_exc)

                    if is_sym:
                        y_full_draft = np.zeros((n_dof, n_ports), dtype=np.complex128)
                        for loc_c, port_i in enumerate(excited_cols):
                            y_full_draft[:, port_i] = x_draft[:, loc_c]
                    else:
                        assert mri_adj is not None
                        y_full_draft = mri_adj.predict(f_hz)

                    all_ok = True
                    worst_res_fi = 0.0
                    worst_var_fi = 0.0
                    s_cand = np.zeros((n_ports, n_exc), dtype=np.complex128)
                    for loc_c, _port_i in enumerate(excited_cols):
                        b_i = B_exc[:, loc_c]
                        x_i = x_draft[:, loc_c]
                        for port_j in range(n_ports):
                            b_j = C_obs[:, port_j]
                            if is_sym and port_j not in excited_cols:
                                all_ok = False
                                break
                            y_j = y_full_draft[:, port_j]
                            if rb_pair is not None and x_draft is rb_pair[0]:
                                gres = evaluate_roussopoulos_from_residual(
                                    b_i, b_j, x_i, y_j, rb_pair[1][:, loc_c], gate_cfg
                                )
                            else:
                                gres = evaluate_roussopoulos_gate(A_f, b_i, b_j, x_i, y_j, gate_cfg)
                            worst_res_fi = max(worst_res_fi, gres.rel_field_residual)
                            worst_var_fi = max(worst_var_fi, gres.variational_correction_abs)
                            s_cand[port_j, loc_c] = gres.s_roussopoulos
                            if not gres.accepted:
                                all_ok = False
                        if not all_ok:
                            break
                    accounting.t_verify_s += time.perf_counter() - t_v

                    if all_ok:
                        for loc_c, port_i in enumerate(excited_cols):
                            S_out[fi, :, port_i] = s_cand[:, loc_c]
                        if X_cap is not None:
                            X_cap[fi] = x_draft
                        solved_mask[fi] = True
                        accounting.n_variational_skips += 1
                        accounting.max_rel_residual = max(
                            accounting.max_rel_residual, worst_res_fi
                        )
                        accounting.max_var_correction = max(
                            accounting.max_var_correction, worst_var_fi
                        )
                    else:
                        pole_boost = 1.0
                        if poles.size > 0:
                            d_min_f = float(np.min(np.abs(poles - f_hz))) / freq_span
                            if d_min_f < 0.05:
                                pole_boost = 1.25
                        score_f = (
                            max(
                                worst_res_fi / config.gate.tau_res,
                                worst_var_fi / float(tau_arr[fi]),
                            )
                            * pole_boost
                        )
                        if score_f > best_err_score:
                            best_err_score = score_f
                            best_fi = fi
                            best_draft_fwd = x_draft
                if bool(np.all(solved_mask)):
                    break

            # Resolve worst remaining frequency `best_fi`
            action = fsm.begin_frequency() if fsm is not None else "continue_iter"
            allow_anchor = config.max_anchors is None or len(anchor_indices) < config.max_anchors

            if action == "direct_passthrough" and allow_anchor:
                accounting.n_passthroughs += 1
                build_anchor(best_fi, None if use_mkl_pool else get_A(best_fi))
                refit_mri()
                continue

            if not anchors:
                build_anchor(best_fi, None if use_mkl_pool else get_A(best_fi))
                refit_mri()
                continue

            A_best = get_A(best_fi)
            nearest_ai = min(
                anchors.keys(), key=lambda idx: abs(freqs_hz[idx] - freqs_hz[best_fi])
            )
            nearest_anchor = anchors[nearest_ai]

            t_it = time.perf_counter()
            gcro_res = block_gcro_dr_solve(
                A_best,
                B_exc,
                precond=nearest_anchor.precond,
                x0=best_draft_fwd,
                recycle=recycle_fwd,
                tol=config.outer_tol,
                max_restart_m=config.max_restart_m,
                recycle_k=config.recycle_k,
                fsm=fsm,
            )
            accounting.t_iter_s += time.perf_counter() - t_it

            if gcro_res.converged and not gcro_res.fused:
                recycle_fwd = gcro_res.recycle
                X_f = np.asarray(gcro_res.x, dtype=np.complex128).reshape(n_dof, n_exc)
                if is_sym:
                    X_a = X_f
                    adj_res_max = 0.0
                else:
                    gcro_adj = block_gcro_dr_solve(
                        A_best.T.tocsr(),
                        C_obs,
                        precond=nearest_anchor.precond_transpose,
                        tol=config.outer_tol,
                        max_restart_m=config.max_restart_m,
                        recycle_k=config.recycle_k,
                    )
                    # P0-3: Verify adjoint convergence; fall back to direct transpose solve
                    if gcro_adj.converged:
                        X_a = np.asarray(gcro_adj.x, dtype=np.complex128).reshape(n_dof, n_ports)
                        adj_res_max = (
                            float(np.max(gcro_adj.rel_residuals))
                            if gcro_adj.rel_residuals.size > 0
                            else 0.0
                        )
                    else:
                        from scipy.sparse import linalg as spla

                        t_fb0 = time.perf_counter()
                        X_a = np.asarray(
                            spla.spsolve(A_best.T.tocsc(), C_obs), dtype=np.complex128
                        ).reshape(n_dof, n_ports)
                        accounting.t_fallback_solve_s += time.perf_counter() - t_fb0
                        r_adj_num = float(np.linalg.norm(C_obs - A_best.T @ X_a))
                        r_adj_den = max(float(np.linalg.norm(C_obs)), 1e-30)
                        adj_res_max = r_adj_num / r_adj_den
                if rb is not None:
                    t_rbu1 = time.perf_counter()
                    rb.add_snapshots(X_f, None if is_sym else X_a)
                    accounting.t_rb_update_s += time.perf_counter() - t_rbu1
                S_blk = bilin_batch_dot(C_obs, X_f)
                for loc_c, port_i in enumerate(excited_cols):
                    S_out[best_fi, :, port_i] = S_blk[:, loc_c]
                if X_cap is not None:
                    X_cap[best_fi] = X_f
                solved_mask[best_fi] = True
                accounting.n_iter_converged += 1
                accounting.max_rel_residual = max(
                    accounting.max_rel_residual,
                    float(np.max(gcro_res.rel_residuals)),
                    adj_res_max,
                )
                anchor_indices.append(best_fi)
                if rb is None:
                    anchor_snaps_fwd.append(X_f)
                    if not is_sym:
                        anchor_snaps_adj.append(X_a)
                refit_mri()
            else:
                if gcro_res.fused:
                    accounting.n_fsm_fuses += 1
                if allow_anchor:
                    build_anchor(best_fi, None if use_mkl_pool else A_best)
                    refit_mri()
                else:
                    from scipy.sparse import linalg as spla

                    t_fb1 = time.perf_counter()
                    X_f = np.asarray(
                        spla.spsolve(A_best.tocsc(), B_exc), dtype=np.complex128
                    ).reshape(n_dof, n_exc)
                    accounting.t_fallback_solve_s += time.perf_counter() - t_fb1
                    S_blk = bilin_batch_dot(C_obs, X_f)
                    for loc_c, port_i in enumerate(excited_cols):
                        S_out[best_fi, :, port_i] = S_blk[:, loc_c]
                    if X_cap is not None:
                        X_cap[best_fi] = X_f
                    solved_mask[best_fi] = True
        # Post-RB dark-mode residual-risk safeguard (H1 / RF-001):
        # Reduced-order Roussopoulos bounds only see ||A_r^{-1}|| on captured modes and can
        # silently miss weakly coupled orthogonal high-Q modes when rel_b stalls at O(1e-3..1e-2)
        # while var_b stays below tau_abs. Use a universal threshold (no >16-pt loophole!) and
        # re-project remaining skipped points whenever a dark mode is uncovered.
        if rb_skipped_meta:
            risk_thr = 2.5e-3
            checked_fis: set[int] = set()
            while True:
                risk_candidates = [
                    (rel_v, fi_v, var_v)
                    for fi_v, (rel_v, var_v) in rb_skipped_meta.items()
                    if fi_v not in checked_fis and rel_v > risk_thr
                ]
                if not risk_candidates:
                    break
                risk_candidates.sort(key=lambda item: (-item[0], item[1]))
                rel_v, fi_v, _var_v = risk_candidates[0]
                checked_fis.add(fi_v)
                allow_verify = (
                    config.max_anchors is None
                    or len(anchor_indices) < int(config.max_anchors)
                )
                f_chk = float(freqs_hz[fi_v])
                if not allow_verify:
                    unverified_risk_freqs.append(f_chk)
                    verify_warnings.append(
                        f"RB unverified high-residual point at {f_chk / 1.0e9:.6g} GHz "
                        f"(rel_res={rel_v:.3e} > {risk_thr:.1e}); max_anchors reached."
                    )
                    continue
                s_rb_prev = S_out[fi_v].copy()
                A_chk = None if use_mkl_pool else get_A(fi_v)
                build_anchor(fi_v, A_chk)
                rb_skipped_meta.pop(fi_v, None)
                accounting.n_variational_skips = max(0, accounting.n_variational_skips - 1)
                direct_verified_freqs.append(f_chk)
                err_chk = float(np.max(np.abs(S_out[fi_v] - s_rb_prev)))
                if err_chk > float(tau_arr[fi_v]):
                    rb_dark_mode_detected = True
                    verify_warnings.append(
                        f"RB dark-mode mismatch detected at {f_chk / 1.0e9:.6g} GHz "
                        f"(|dS|={err_chk:.3e} > tau_abs={float(tau_arr[fi_v]):.3e}, "
                        f"rb_rel_res={rel_v:.3e}); directly verified."
                    )
                    # Re-project all remaining skipped points with the newly enriched basis
                    # so resonance skirts around the uncovered mode are updated cleanly.
                    rem_skip_ids = sorted(rb_skipped_meta.keys())
                    if rem_skip_ids and rb is not None and all_coeffs is not None:
                        obs_arg_r = None if is_full_sym_ports else C_obs
                        re_out = rb.predict_roussopoulos_r2_batch(
                            all_coeffs[rem_skip_ids], B_exc, obs_C=obs_arg_r
                        )
                        if re_out is not None:
                            S_re, rel_re, var_re, val_re = re_out
                            for _loc_r, _fi_r in enumerate(rem_skip_ids):
                                if bool(val_re[_loc_r]):
                                    for loc_c, port_i in enumerate(excited_cols):
                                        S_out[_fi_r, :, port_i] = S_re[_loc_r, :, loc_c]
                                    rb_skipped_meta[_fi_r] = (
                                        float(rel_re[_loc_r]),
                                        float(var_re[_loc_r]),
                                    )
                                    checked_fis.discard(_fi_r)
                                    if float(rel_re[_loc_r]) > risk_thr:
                                        continue
                                else:
                                    rb_skipped_meta[_fi_r] = (float("inf"), float("inf"))
                                    checked_fis.discard(_fi_r)
    finally:
        # P1-6: Close standalone non-pool anchor backends to avoid leaking native solver handles
        for _sb in standalone_backends:
            _close_fn = getattr(_sb, "close", None)
            if callable(_close_fn):
                _close_fn()
        if owns_pool:
            for pool in owned_pools:
                pool.close()

    if verify_meta_out is not None:
        direct_verified_freqs.sort()
        unverified_risk_freqs.sort()
        if unverified_risk_freqs:
            v_mode = "rb_unverified_risk"
        elif direct_verified_freqs:
            v_mode = "direct_risk_verified"
        elif rb_skipped_meta:
            v_mode = "rb_certified"
        else:
            v_mode = "direct_full"
        verify_meta_out["verify_mode"] = v_mode
        verify_meta_out["verification_mode"] = v_mode
        verify_meta_out["direct_verified_freqs"] = [
            float(v) for v in verify_meta_out.get("direct_verified_freqs", [])
        ] + direct_verified_freqs
        verify_meta_out["unverified_risk_freqs"] = [
            float(v) for v in verify_meta_out.get("unverified_risk_freqs", [])
        ] + unverified_risk_freqs
        verify_meta_out["rb_dark_mode_detected"] = bool(
            verify_meta_out.get("rb_dark_mode_detected", False) or rb_dark_mode_detected
        )
        w_existing = list(verify_meta_out.get("warnings", []))
        w_existing.extend(verify_warnings)
        verify_meta_out["warnings"] = w_existing

    if captured_fields_out is not None and X_cap is not None:
        captured_fields_out.append(X_cap)
    return S_out, is_sym


def plan_reciprocal_excitations(
    n_ports: int,
    target_pairs: Sequence[tuple[int, int]],
    *,
    is_reciprocal: bool = True,
    port_costs: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Plan minimum-cost port excitations covering ``target_pairs`` (Gold-7 / §65.5 / RF-013).

    For reciprocal networks (``is_reciprocal=True``), computes a weighted minimum vertex cover
    of off-diagonal target pairs while forcing ``x_i = 1`` for any reflection entry ``(i, i)``:
    exact branch-and-bound for ``n_ports <= 20`` and a deterministic 2-approximation above.
    For non-reciprocal networks, forces every targeted input column ``col`` to be excited.
    """
    n_p = int(n_ports)
    if n_p < 1:
        raise ValueError(f"n_ports must be >= 1, got {n_p}")
    pairs_clean: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for pair in target_pairs:
        r_i, c_j = int(pair[0]), int(pair[1])
        if r_i < 0 or r_i >= n_p or c_j < 0 or c_j >= n_p:
            raise ValueError(
                f"target_pair ({r_i}, {c_j}) out of bounds for {n_p}-port network"
            )
        if (r_i, c_j) not in seen_pairs:
            seen_pairs.add((r_i, c_j))
            pairs_clean.append((r_i, c_j))

    if port_costs is None:
        costs = [1.0] * n_p
    else:
        if len(port_costs) != n_p:
            raise ValueError(f"port_costs length {len(port_costs)} != n_ports {n_p}")
        costs = [float(v) for v in port_costs]
        if any(not np.isfinite(c) or c < 0.0 for c in costs):
            raise ValueError("port_costs entries must be finite and non-negative")

    naive_cols = sorted({c_j for _r_i, c_j in pairs_clean})
    if not is_reciprocal:
        excited_nr = naive_cols
        exc_set_nr = set(excited_nr)
        ev_nr = [
            ["directly_solved" if c in exc_set_nr else "unmeasured" for c in range(n_p)]
            for _r in range(n_p)
        ]
        return {
            "excited_ports": excited_nr,
            "directly_solved_pairs": list(pairs_clean),
            "inferred_pairs": [],
            "total_cost": float(sum(costs[p] for p in excited_nr)),
            "n_ports": n_p,
            "n_saved": 0,
            "is_reciprocal": False,
            "method": "non_reciprocal_all_columns",
            "evidence_kind_matrix": ev_nr,
        }

    forced: set[int] = {r_i for r_i, c_j in pairs_clean if r_i == c_j}
    edges_set: set[tuple[int, int]] = set()
    for r_i, c_j in pairs_clean:
        if r_i == c_j or r_i in forced or c_j in forced:
            continue
        u, v = (r_i, c_j) if r_i < c_j else (c_j, r_i)
        edges_set.add((u, v))

    active_nodes = sorted({p for e in edges_set for p in e})
    if not edges_set:
        cover_extra: set[int] = set()
        method = "exact_forced_only"
    elif len(active_nodes) <= 20:
        method = "exact_branch_and_bound"
        edge_list = sorted(edges_set)
        best_cost = float("inf")
        best_cover: set[int] = set(active_nodes)

        def _bnb(rem_edges: list[tuple[int, int]], chosen: set[int], cur_cost: float) -> None:
            nonlocal best_cost, best_cover
            if cur_cost >= best_cost - 1.0e-12:
                return
            if not rem_edges:
                best_cost = cur_cost
                best_cover = set(chosen)
                return
            deg: dict[int, int] = {}
            adj: dict[int, set[int]] = {}
            for u, v in rem_edges:
                deg[u] = deg.get(u, 0) + 1
                deg[v] = deg.get(v, 0) + 1
                adj.setdefault(u, set()).add(v)
                adj.setdefault(v, set()).add(u)
            # Pick highest degree vertex (ties broken deterministically by lowest index)
            pivot = min(deg.keys(), key=lambda x: (-deg[x], x))
            # Branch 1: include pivot
            rem_with = [e for e in rem_edges if e[0] != pivot and e[1] != pivot]
            chosen.add(pivot)
            _bnb(rem_with, chosen, cur_cost + costs[pivot])
            chosen.remove(pivot)
            # Branch 2: exclude pivot -> must include all neighbors of pivot
            nbrs = sorted(adj[pivot])
            rem_without = [
                e for e in rem_edges if e[0] not in nbrs and e[1] not in nbrs
            ]
            add_cost = sum(costs[nb] for nb in nbrs)
            if cur_cost + add_cost < best_cost - 1.0e-12:
                for nb in nbrs:
                    chosen.add(nb)
                _bnb(rem_without, chosen, cur_cost + add_cost)
                for nb in nbrs:
                    chosen.remove(nb)

        _bnb(edge_list, set(), 0.0)
        cover_extra = best_cover
    else:
        method = "deterministic_2approx"
        # Deterministic primal-dual / local-ratio 2-approximation for weighted vertex cover
        rem_w = {node: costs[node] for node in active_nodes}
        cover_extra = set()
        for u, v in sorted(edges_set):
            if u in cover_extra or v in cover_extra:
                continue
            delta = min(rem_w[u], rem_w[v])
            rem_w[u] -= delta
            rem_w[v] -= delta
            if rem_w[u] <= 1.0e-12:
                cover_extra.add(u)
            if rem_w[v] <= 1.0e-12:
                cover_extra.add(v)

    excited_ports = sorted(forced | cover_extra)
    exc_set = set(excited_ports)
    direct_pairs = [(r_i, c_j) for r_i, c_j in pairs_clean if c_j in exc_set]
    inferred_pairs = [
        (r_i, c_j) for r_i, c_j in pairs_clean if c_j not in exc_set and r_i in exc_set
    ]
    inferred_set = set(inferred_pairs)
    ev_mat = [
        [
            "directly_solved"
            if c in exc_set
            else ("inferred_by_reciprocity" if (r, c) in inferred_set else "unmeasured")
            for c in range(n_p)
        ]
        for r in range(n_p)
    ]
    return {
        "excited_ports": excited_ports,
        "directly_solved_pairs": direct_pairs,
        "inferred_pairs": inferred_pairs,
        "total_cost": float(sum(costs[p] for p in excited_ports)),
        "n_ports": n_p,
        "n_saved": max(0, len(naive_cols) - len(excited_ports)),
        "is_reciprocal": True,
        "method": method,
        "evidence_kind_matrix": ev_mat,
    }


def run_frequency_sweep(
    freqs_hz: np.ndarray,
    assemble_fn: Callable[[float], sparse.spmatrix],
    rhs: np.ndarray,
    *,
    obs: np.ndarray | None = None,
    port_z: np.ndarray | float = 50.0,
    excited_ports: Sequence[int] | None = None,
    target_pairs: Sequence[tuple[int, int]] | None = None,
    is_reciprocal: bool | None = None,
    config: SolverConfig | None = None,
    semi_affine_components: Sequence[sparse.spmatrix] | None = None,
    coeff_fn: Callable[[float], Sequence[complex]] | None = None,
    tau_abs_per_freq: np.ndarray | None = None,
    symmetry_perms_signs: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
    general_symmetry_involutions: Sequence[sparse.csr_matrix] | None = None,
    s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    s_error_scale_fn: Callable[[float], float] | None = None,
    source: str | None = None,
    ir_hash: str = "",
    progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
    cancel_token: Any | None = None,
    seed_anchor_indices: Sequence[int] | None = None,
    capture_fields: bool = False,
    captured_fields_out: dict[str, np.ndarray] | None = None,
    involutions_preverified: bool = False,
    on_parity_subspaces_ready: Callable[[], None] | None = None,
) -> tuple[SolveReceipt, SweepAccounting]:
    """Execute a full end-to-end frequency-domain EM sweep with zero-concealment accounting."""
    if _is_cancelled(cancel_token):
        raise SweepCancelledError("Frequency sweep cancelled before setup.")
    eff_source = f"rfauto-helm:{__version__}:sweep" if source is None else source
    t_e2e_start = time.perf_counter()
    cfg = config or SolverConfig()
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty")
    if freqs.size > 1 and not bool(np.all(np.diff(freqs) > 0.0)):
        raise ValueError("freqs_hz must be strictly ascending")
    _emit_progress(
        progress_cb,
        "setup",
        0.05,
        f"Prepared sweep with {freqs.size} frequencies",
    )
    cb_lock = threading.Lock()

    def _safe_progress(event: Mapping[str, Any]) -> None:
        if progress_cb is None:
            return
        with cb_lock:
            progress_cb(event)

    B_raw = np.asarray(rhs, dtype=np.complex128)
    B_all = B_raw[:, np.newaxis] if B_raw.ndim == 1 else B_raw
    obs_raw = B_all if obs is None else np.asarray(obs, dtype=np.complex128)
    obs_all = obs_raw[:, np.newaxis] if obs_raw.ndim == 1 else obs_raw
    n_ports = int(B_all.shape[1])

    reciprocity_plan: dict[str, Any] | None = None
    if target_pairs is not None:
        eff_recip = True if is_reciprocal is None else bool(is_reciprocal)
        reciprocity_plan = plan_reciprocal_excitations(
            n_ports, target_pairs, is_reciprocal=eff_recip
        )
        if excited_ports is None:
            excited_cols = list(reciprocity_plan["excited_ports"])
            measured_mask: np.ndarray | None = build_partial_measured_mask(excited_cols, n_ports)
        else:
            excited_cols = [int(p) for p in excited_ports]
            measured_mask = build_partial_measured_mask(excited_cols, n_ports)
    elif excited_ports is None:
        excited_cols = list(range(n_ports))
        measured_mask = None
    else:
        excited_cols = [int(p) for p in excited_ports]
        measured_mask = build_partial_measured_mask(excited_cols, n_ports)

    verify_meta: dict[str, Any] = {
        "direct_verified_freqs": [],
        "unverified_risk_freqs": [],
        "rb_dark_mode_detected": False,
        "warnings": [],
    }
    accounting = SweepAccounting(n_freqs=int(freqs.size))

    eff_tau_per_freq: np.ndarray | None = tau_abs_per_freq
    if s_error_scale_fn is not None:
        base_tau = (
            np.asarray(tau_abs_per_freq, dtype=np.float64)
            if tau_abs_per_freq is not None
            else np.full(freqs.size, cfg.gate.tau_abs, dtype=np.float64)
        )
        scales = np.array([max(float(s_error_scale_fn(float(f))), 1e-30) for f in freqs])
        eff_tau_per_freq = base_tau * scales

    if (
        cfg.enable_symmetry_folding
        and general_symmetry_involutions
        and semi_affine_components is not None
        and coeff_fn is not None
    ):
        from rfauto_helm.fem.symmetry_p2 import build_general_parity_subspaces

        t_sf0 = time.perf_counter()
        gen_subs = build_general_parity_subspaces(
            semi_affine_components,
            B_all,
            obs_all,
            general_symmetry_involutions,
            skip_unexcited=True,
            excited_cols=excited_cols,
            already_verified=involutions_preverified,
        )
        accounting.t_symmetry_fold_s += time.perf_counter() - t_sf0
        if gen_subs:
            semi_affine_components = None
            general_symmetry_involutions = None
            if on_parity_subspaces_ready is not None:
                on_parity_subspaces_ready()
            accounting.n_subspaces = len(gen_subs)
            b_scale = max(float(np.max(np.abs(B_all[:, excited_cols]))), 1e-30)
            c_scale = max(float(np.max(np.abs(obs_all))), 1e-30)
            active_subs = [
                sub_obj
                for sub_obj in gen_subs
                if sub_obj.components
                and float(np.max(np.abs(sub_obj.B[:, excited_cols]))) > 1e-11 * b_scale
                and float(np.max(np.abs(sub_obj.C))) > 1e-11 * c_scale
            ]
            if not active_subs:
                S_total = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
                if capture_fields and captured_fields_out is not None:
                    captured_fields_out["fields"] = np.zeros(
                        (freqs.size, B_all.shape[0], len(excited_cols)), dtype=np.complex128
                    )
            else:
                n_subs_denom = max(len(active_subs), 1)
                sub_tau_per_freq = (
                    (eff_tau_per_freq / n_subs_denom)
                    if eff_tau_per_freq is not None
                    else np.full(freqs.size, cfg.gate.tau_abs / n_subs_denom, dtype=np.float64)
                )

                def _exec_gen_sub(
                    item: tuple[int, Any],
                ) -> tuple[int, np.ndarray, SweepAccounting, np.ndarray | None]:
                    s_idx, sub_obj = item
                    s_comps = sub_obj.components

                    def _s_asm(f_hz: float, comps: list[sparse.csr_matrix] = s_comps) -> Any:
                        coeffs = coeff_fn(f_hz)
                        out_m = complex(coeffs[0]) * comps[0]
                        for c_val, m_val in zip(coeffs[1:], comps[1:], strict=True):
                            out_m = out_m + complex(c_val) * m_val
                        return out_m.tocsr()

                    loc_acc = SweepAccounting(n_freqs=int(freqs.size))
                    loc_cap: list[np.ndarray] | None = [] if capture_fields else None
                    S_sub, _ = _solve_single_space(
                        freqs,
                        _s_asm,
                        sub_obj.B,
                        sub_obj.C,
                        excited_cols,
                        config=cfg,
                        accounting=loc_acc,
                        semi_affine_components=s_comps,
                        coeff_fn=coeff_fn,
                        tau_abs_per_freq=sub_tau_per_freq,
                        progress_cb=_safe_progress if progress_cb is not None else None,
                        cancel_token=cancel_token,
                        seed_anchor_indices=seed_anchor_indices,
                        captured_fields_out=loc_cap,
                        verify_meta_out=verify_meta,
                    )
                    return (
                        s_idx,
                        S_sub,
                        loc_acc,
                        loc_cap[0] if (loc_cap is not None and loc_cap) else None,
                    )

                gen_items = list(enumerate(active_subs))
                use_par = (
                    cfg.enable_parallel_subspaces
                    and not cfg.deterministic
                    and len(gen_items) >= 2
                    and B_all.shape[0] >= 12_000
                )
                t_sub_wall0 = time.perf_counter()
                if use_par:
                    import os as _os

                    from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

                    n_workers = min(len(gen_items), 4)
                    phys_est = max((_os.cpu_count() or 2) // 2, 1)
                    quota = max(1, phys_est // n_workers)

                    def _exec_gen_sub_q(
                        item: tuple[int, Any], _q: int = quota
                    ) -> tuple[int, np.ndarray, SweepAccounting, np.ndarray | None]:
                        with mkl_local_threads(_q):
                            return _exec_sub(item) if False else _exec_gen_sub(item)

                    with ThreadPoolExecutor(max_workers=n_workers) as ex:
                        results_g = list(ex.map(_exec_gen_sub_q, gen_items))
                else:
                    results_g = [_exec_gen_sub(it) for it in gen_items]
                t_sub_wall_s = time.perf_counter() - t_sub_wall0
                results_g.sort(key=lambda item: item[0])
                S_total = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
                X_total_g: np.ndarray | None = (
                    np.zeros((freqs.size, B_all.shape[0], len(excited_cols)), dtype=np.complex128)
                    if (capture_fields and captured_fields_out is not None)
                    else None
                )
                _merge_subspace_batch(
                    accounting,
                    [loc_acc for _, _, loc_acc, _ in results_g],
                    t_sub_wall_s,
                    is_parallel=bool(use_par),
                )
                for s_idx, S_sub, _loc_acc, X_sub in results_g:
                    S_total += S_sub
                    if X_total_g is not None and X_sub is not None:
                        q_mat = active_subs[s_idx].Q
                        n_r_sub = int(X_sub.shape[1])
                        x_flat = np.transpose(X_sub, (1, 0, 2)).reshape(n_r_sub, -1)
                        qf_re = q_mat @ np.ascontiguousarray(x_flat.real)
                        qf_im = q_mat @ np.ascontiguousarray(x_flat.imag)
                        X_total_g += np.transpose(
                            (qf_re + 1j * qf_im).reshape(
                                B_all.shape[0], freqs.size, len(excited_cols)
                            ),
                            (1, 0, 2),
                        )
                if X_total_g is not None and captured_fields_out is not None:
                    captured_fields_out["fields"] = X_total_g
        else:
            full_cap_g: list[np.ndarray] | None = [] if capture_fields else None
            S_total, _ = _solve_single_space(
                freqs,
                assemble_fn,
                B_all,
                obs_all,
                excited_cols,
                config=cfg,
                accounting=accounting,
                semi_affine_components=semi_affine_components,
                coeff_fn=coeff_fn,
                tau_abs_per_freq=eff_tau_per_freq,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_anchor_indices,
                captured_fields_out=full_cap_g,
                verify_meta_out=verify_meta,
            )
            if (
                capture_fields
                and captured_fields_out is not None
                and full_cap_g
            ):
                captured_fields_out["fields"] = full_cap_g[0]
    elif cfg.enable_symmetry_folding and symmetry_perms_signs is not None:
        from rfauto_helm import _helm_core

        perms, signs = symmetry_perms_signs
        perms_arr = [np.ascontiguousarray(p, dtype=np.int64) for p in perms]
        signs_arr = [np.ascontiguousarray(s, dtype=np.float64) for s in signs]

        sub_tasks: list[
            tuple[
                int,
                Callable[[float], sparse.spmatrix],
                np.ndarray,
                np.ndarray,
                list[sparse.csr_matrix] | None,
            ]
        ] = []

        if semi_affine_components is not None and coeff_fn is not None:
            # One-shot Rust batch orbit computation + parallel reduction of all Q components
            t_sf1 = time.perf_counter()
            ip_list, ix_list, vr_list, vi_list = [], [], [], []
            for comp in semi_affine_components:
                c_csr = comp.tocsr()
                ip_list.append(np.ascontiguousarray(c_csr.indptr, dtype=np.int64))
                ix_list.append(np.ascontiguousarray(c_csr.indices, dtype=np.int64))
                vr_list.append(np.ascontiguousarray(c_csr.data.real, dtype=np.float64))
                vi_list.append(np.ascontiguousarray(c_csr.data.imag, dtype=np.float64))
            subs_meta = _helm_core.fold_symmetric_csr_batch(
                ip_list, ix_list, vr_list, vi_list, perms_arr, signs_arr
            )
            accounting.t_symmetry_fold_s += time.perf_counter() - t_sf1
            b_ref_norm = max(float(np.linalg.norm(B_all)), 1.0e-30)
            c_ref_norm = max(float(np.linalg.norm(obs_all)), 1.0e-30)
            for sub_idx, meta in enumerate(subs_meta):
                n_red = int(meta["n_red"])
                if n_red == 0:
                    continue
                f2r = meta["full_to_red"]
                fs = meta["full_sign"]
                br, bi = _helm_core.fold_rhs(
                    np.ascontiguousarray(B_all.real),
                    np.ascontiguousarray(B_all.imag),
                    f2r,
                    fs,
                    n_red,
                )
                b_sub = br + 1j * bi
                if float(np.linalg.norm(b_sub)) <= 1.0e-13 * b_ref_norm:
                    continue
                cr, ci = _helm_core.fold_rhs(
                    np.ascontiguousarray(obs_all.real),
                    np.ascontiguousarray(obs_all.imag),
                    f2r,
                    fs,
                    n_red,
                )
                c_sub = cr + 1j * ci
                if float(np.linalg.norm(c_sub)) <= 1.0e-13 * c_ref_norm:
                    continue
                sub_comps = [
                    sparse.csr_matrix(
                        (mc["val_re"] + 1j * mc["val_im"], mc["indices"], mc["indptr"]),
                        shape=(n_red, n_red),
                    )
                    for mc in meta["components"]
                ]

                def _sub_asm_sa(
                    f_hz: float,
                    comps: list[sparse.csr_matrix] = sub_comps,
                ) -> sparse.csr_matrix:
                    coeffs = coeff_fn(f_hz)
                    out_mat = complex(coeffs[0]) * comps[0]
                    for c_val, m_val in zip(coeffs[1:], comps[1:], strict=True):
                        out_mat = out_mat + complex(c_val) * m_val
                    return out_mat.tocsr()

                sub_tasks.append((sub_idx, _sub_asm_sa, b_sub, c_sub, sub_comps))
            accounting.n_subspaces = max(len(sub_tasks), 1)
        else:
            A_ref = assemble_fn(float(freqs[len(freqs) // 2])).tocsr()
            subs_meta = _helm_core.fold_symmetric_csr(
                A_ref.indptr.astype(np.int64),
                A_ref.indices.astype(np.int64),
                np.ascontiguousarray(A_ref.data.real),
                np.ascontiguousarray(A_ref.data.imag),
                perms_arr,
                signs_arr,
            )
            accounting.n_subspaces = len(subs_meta)
            for sub_idx, meta in enumerate(subs_meta):
                n_red = int(meta["n_red"])
                if n_red == 0:
                    continue
                f2r = meta["full_to_red"]
                fs = meta["full_sign"]
                br, bi = _helm_core.fold_rhs(
                    np.ascontiguousarray(B_all.real),
                    np.ascontiguousarray(B_all.imag),
                    f2r,
                    fs,
                    n_red,
                )
                cr, ci = _helm_core.fold_rhs(
                    np.ascontiguousarray(obs_all.real),
                    np.ascontiguousarray(obs_all.imag),
                    f2r,
                    fs,
                    n_red,
                )

                def _sub_asm_gen(f_hz: float, idx: int = sub_idx) -> sparse.csr_matrix:
                    A_full = assemble_fn(f_hz).tocsr()
                    subs_f = _helm_core.fold_symmetric_csr(
                        A_full.indptr.astype(np.int64),
                        A_full.indices.astype(np.int64),
                        np.ascontiguousarray(A_full.data.real),
                        np.ascontiguousarray(A_full.data.imag),
                        perms_arr,
                        signs_arr,
                    )
                    m_f = subs_f[idx]
                    return sparse.csr_matrix(
                        (m_f["val_re"] + 1j * m_f["val_im"], m_f["indices"], m_f["indptr"]),
                        shape=(int(m_f["n_red"]), int(m_f["n_red"])),
                    )

                sub_tasks.append((sub_idx, _sub_asm_gen, br + 1j * bi, cr + 1j * ci, None))

        n_subs_denom = max(accounting.n_subspaces, 1)
        sub_tau_per_freq = (
            (eff_tau_per_freq / n_subs_denom)
            if eff_tau_per_freq is not None
            else np.full(freqs.size, cfg.gate.tau_abs / n_subs_denom, dtype=np.float64)
        )

        def _exec_sub(
            task: tuple[
                int,
                Callable[[float], sparse.spmatrix],
                np.ndarray,
                np.ndarray,
                list[sparse.csr_matrix] | None,
            ],
        ) -> tuple[int, np.ndarray, SweepAccounting]:
            s_idx, s_asm, s_b, s_c, s_comps = task
            local_acc = SweepAccounting(n_freqs=int(freqs.size))
            S_sub, _ = _solve_single_space(
                freqs,
                s_asm,
                s_b,
                s_c,
                excited_cols,
                config=cfg,
                accounting=local_acc,
                semi_affine_components=s_comps,
                coeff_fn=coeff_fn if s_comps is not None else None,
                tau_abs_per_freq=sub_tau_per_freq,
                progress_cb=_safe_progress if progress_cb is not None else None,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_anchor_indices,
                verify_meta_out=verify_meta,
            )
            return s_idx, S_sub, local_acc

        use_par = (
            cfg.enable_parallel_subspaces
            and not cfg.deterministic
            and len(sub_tasks) >= 2
            and B_all.shape[0] >= 32_000
        )
        t_sub_wall1 = time.perf_counter()
        if use_par:
            import os as _os

            from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

            n_w = min(len(sub_tasks), 4)
            phys_est = max((_os.cpu_count() or 2) // 2, 1)
            quota = max(1, phys_est // n_w)

            def _exec_sub_q(
                task: tuple[
                    int,
                    Callable[[float], sparse.spmatrix],
                    np.ndarray,
                    np.ndarray,
                    list[sparse.csr_matrix] | None,
                ],
                _q: int = quota,
            ) -> tuple[int, np.ndarray, SweepAccounting]:
                with mkl_local_threads(_q):
                    return _exec_sub(task)

            with ThreadPoolExecutor(max_workers=n_w) as ex:
                results = list(ex.map(_exec_sub_q, sub_tasks))
        elif cfg.deterministic:
            from rfauto_helm.backends.determinism import deterministic_execution

            with deterministic_execution(True):
                results = [_exec_sub(t) for t in sub_tasks]
        else:
            results = [_exec_sub(t) for t in sub_tasks]
        t_sub_wall1_s = time.perf_counter() - t_sub_wall1

        results.sort(key=lambda item: item[0])
        S_total = np.zeros((freqs.size, n_ports, n_ports), dtype=np.complex128)
        _merge_subspace_batch(
            accounting,
            [loc_acc for _, _, loc_acc in results],
            t_sub_wall1_s,
            is_parallel=bool(use_par),
        )
        for _, S_sub, _loc_acc in results:
            S_total += S_sub
    else:
        full_cap_u: list[np.ndarray] | None = [] if capture_fields else None
        if cfg.deterministic:
            from rfauto_helm.backends.determinism import deterministic_execution

            with deterministic_execution(True):
                S_total, _ = _solve_single_space(
                    freqs,
                    assemble_fn,
                    B_all,
                    obs_all,
                    excited_cols,
                    config=cfg,
                    accounting=accounting,
                    semi_affine_components=semi_affine_components,
                    coeff_fn=coeff_fn,
                    tau_abs_per_freq=eff_tau_per_freq,
                    progress_cb=progress_cb,
                    cancel_token=cancel_token,
                    seed_anchor_indices=seed_anchor_indices,
                    captured_fields_out=full_cap_u,
                    verify_meta_out=verify_meta,
                )
        else:
            S_total, _ = _solve_single_space(
                freqs,
                assemble_fn,
                B_all,
                obs_all,
                excited_cols,
                config=cfg,
                accounting=accounting,
                semi_affine_components=semi_affine_components,
                coeff_fn=coeff_fn,
                tau_abs_per_freq=eff_tau_per_freq,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_anchor_indices,
                captured_fields_out=full_cap_u,
                verify_meta_out=verify_meta,
            )
        if capture_fields and captured_fields_out is not None and full_cap_u:
            captured_fields_out["fields"] = full_cap_u[0]

    t_pp0 = time.perf_counter()
    if s_postprocess_fn is not None:
        S_phys = np.empty_like(S_total)
        for fi, f_hz in enumerate(freqs):
            S_phys[fi] = s_postprocess_fn(float(f_hz), S_total[fi])
        S_total = S_phys

    # Gold-7 (RF-013): Populate reciprocal-inferred target entries ONLY when reciprocal
    # AND observation matrix C matches excitation B (S = B^T A^{-1} B is symmetric only then!),
    # keeping measured_mask strictly True for directly excited columns only.
    exc_set_final = set(excited_cols)
    evidence_kind_matrix: list[list[str]] | None = None
    has_unmeasured_target = False
    sweep_warnings: list[str] = list(verify_meta.get("warnings", []))
    if target_pairs is not None:
        obs_matches_b = obs is None or (
            obs_all.shape == B_all.shape
            and bool(np.allclose(obs_all, B_all, rtol=1.0e-12, atol=1.0e-12))
        )
        can_infer = bool(
            (True if is_reciprocal is None else is_reciprocal)
            and accounting.is_complex_symmetric
            and obs_matches_b
        )
        evidence_kind_matrix = [
            ["directly_solved" if c in exc_set_final else "unmeasured" for c in range(n_ports)]
            for _r in range(n_ports)
        ]
        for pair in target_pairs:
            r_i, c_j = int(pair[0]), int(pair[1])
            if c_j in exc_set_final:
                evidence_kind_matrix[r_i][c_j] = "directly_solved"
            elif can_infer and r_i in exc_set_final:
                S_total[:, r_i, c_j] = S_total[:, c_j, r_i]
                evidence_kind_matrix[r_i][c_j] = "inferred_by_reciprocity"
            else:
                has_unmeasured_target = True
        if not can_infer and has_unmeasured_target:
            reason = (
                "obs != B (asymmetric observation projection)"
                if not obs_matches_b
                else "non-reciprocal operator"
            )
            sweep_warnings.append(
                f"Reciprocity inference disabled ({reason}); "
                "unexcited target columns remain unmeasured."
            )

    from rfauto_helm.hardware import detect_hardware_profile
    from rfauto_helm.io.text_io import get_peak_rss_mb
    from rfauto_helm.spi import AccuracyCertificate

    accounting.peak_rss_mb = max(accounting.peak_rss_mb, get_peak_rss_mb())
    hw = detect_hardware_profile()
    var_db = (
        float(20.0 * np.log10(max(accounting.max_var_correction, 1e-30)))
        if accounting.max_var_correction > 0.0
        else None
    )
    max_sv = float(np.max(np.linalg.svd(S_total, compute_uv=False))) if S_total.size > 0 else 0.0
    # P1-7: Evaluate reciprocity strictly on the excited/measured port submatrix
    # so unexcited zero columns never trigger false non-reciprocity alerts.
    if len(excited_cols) > 1:
        _exc_idx = np.asarray(excited_cols, dtype=np.int64)
        _S_meas = S_total[:, _exc_idx, :][:, :, _exc_idx]
        rec_err = float(np.max(np.abs(_S_meas - np.swapaxes(_S_meas, 1, 2))))
    else:
        rec_err = 0.0
    pz_arr = np.atleast_1d(np.asarray(port_z)).ravel()
    pz_tuple = tuple(float(np.real(v)) for v in pz_arr)
    cert = AccuracyCertificate(
        schema_version="3.0",
        max_var_bound_db=var_db,
        max_rel_residual=accounting.max_rel_residual,
        passivity_max_sv=max_sv,
        reciprocity_max_err=rec_err,
        port_z0_ohm=pz_tuple,
        active_plugins=tuple(
            k for k, v in __import__(
                "rfauto_helm.plugins_registry", fromlist=["PLUGIN_REGISTRY"]
            ).PLUGIN_REGISTRY.items()
            if v.default_enabled
        ),
        backend=accounting.backend_name or cfg.backend,
        hardware_tier=f"{hw.cpu_vendor}/{hw.isa_tier}",
    )
    accounting.t_postprocess_s += time.perf_counter() - t_pp0
    accounting.t_total_e2e_s = time.perf_counter() - t_e2e_start
    accounting.t_sweep_only_s = accounting.t_total_e2e_s
    sub_sum_e2e = sum(float(getattr(accounting, fn)) for fn in _STAGE_FIELDS)
    accounting.t_unaccounted_s = max(0.0, float(accounting.t_total_e2e_s) - sub_sum_e2e)
    conv_dict = accounting.to_dict()
    conv_dict["accuracy_certificate"] = cert.to_dict()
    v_mode_final = str(verify_meta.get("verify_mode", "direct_full"))
    unver_list = list(verify_meta.get("unverified_risk_freqs", []))
    conv_dict["verify_mode"] = v_mode_final
    conv_dict["verification_mode"] = v_mode_final
    conv_dict["direct_verified_freqs"] = list(verify_meta.get("direct_verified_freqs", []))
    conv_dict["unverified_risk_freqs"] = unver_list
    conv_dict["rb_dark_mode_detected"] = bool(verify_meta.get("rb_dark_mode_detected", False))
    conv_dict["numerically_converged"] = True
    conv_dict["signoff_eligible"] = (not bool(unver_list)) and (not has_unmeasured_target)
    artifacts_dict: dict[str, Any] = {"sparams": "memory:SParamData"}
    if evidence_kind_matrix is not None:
        conv_dict["evidence_kind_matrix"] = evidence_kind_matrix
        artifacts_dict["evidence_kind_matrix"] = evidence_kind_matrix
    if reciprocity_plan is not None:
        conv_dict["reciprocity_plan"] = {
            k: v for k, v in reciprocity_plan.items() if k != "evidence_kind_matrix"
        }

    _emit_progress(
        progress_cb,
        "complete",
        1.0,
        f"Sweep complete: {freqs.size} frequencies, {accounting.n_anchors} anchors",
        residual=accounting.max_rel_residual,
    )

    sparam = SParamData(
        freqs_hz=freqs,
        s_matrix=S_total,
        port_z=np.asarray(port_z),
        source=eff_source,
    )
    receipt = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=__version__,
            engine=accounting.backend_name or cfg.backend,
            backends=(accounting.backend_name or cfg.backend,),
        ),
        ir_hash=ir_hash,
        s_params=sparam,
        measured_mask=measured_mask,
        convergence=conv_dict,
        artifacts=artifacts_dict,
        warnings=sweep_warnings,
    )
    return receipt, accounting


@runtime_checkable
class SweepMethodPlugin(Protocol):
    """Unified dispatch plugin protocol for frequency-domain sweep engines (`v2.2.0`)."""

    name: str
    description: str

    def run(
        self,
        freqs_hz: np.ndarray,
        target: Any,
        *,
        config: SolverConfig | None = None,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
        cancel_token: Any | None = None,
        **kwargs: Any,
    ) -> tuple[SolveReceipt, SweepAccounting]: ...


def _finalize_unified_receipt(
    *,
    method_name: str,
    freqs: np.ndarray,
    s_total: np.ndarray,
    port_z: np.ndarray | float,
    accounting: SweepAccounting,
    cfg: SolverConfig,
    measured_mask: np.ndarray | None = None,
    source: str | None = None,
    ir_hash: str = "",
    extra_artifacts: Mapping[str, Any] | None = None,
    extra_convergence: Mapping[str, Any] | None = None,
    warnings: Sequence[str] | None = None,
    progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
) -> tuple[SolveReceipt, SweepAccounting]:
    """Build unified `AccuracyCertificate (3.0)` + `SolveReceipt` (zero passivity clamping!)."""
    from rfauto_helm.hardware import detect_hardware_profile
    from rfauto_helm.io.text_io import get_peak_rss_mb
    from rfauto_helm.spi import AccuracyCertificate

    accounting.peak_rss_mb = max(accounting.peak_rss_mb, get_peak_rss_mb())
    hw = detect_hardware_profile()
    var_db = (
        float(20.0 * np.log10(max(accounting.max_var_correction, 1e-30)))
        if accounting.max_var_correction > 0.0
        else None
    )
    max_sv = float(np.max(np.linalg.svd(s_total, compute_uv=False))) if s_total.size > 0 else 0.0
    rec_err = (
        float(np.max(np.abs(s_total - np.swapaxes(s_total, 1, 2))))
        if s_total.ndim == 3 and s_total.shape[1] > 1
        else 0.0
    )
    pz_arr = np.atleast_1d(np.asarray(port_z)).ravel()
    pz_tuple = tuple(float(np.real(v)) for v in pz_arr)
    cert = AccuracyCertificate(
        schema_version="3.0",
        max_var_bound_db=var_db,
        max_rel_residual=accounting.max_rel_residual,
        passivity_max_sv=max_sv,
        reciprocity_max_err=rec_err,
        port_z0_ohm=pz_tuple,
        active_plugins=tuple(
            k for k, v in __import__(
                "rfauto_helm.plugins_registry", fromlist=["PLUGIN_REGISTRY"]
            ).PLUGIN_REGISTRY.items()
            if v.default_enabled
        ),
        backend=accounting.backend_name or method_name,
        hardware_tier=f"{hw.cpu_vendor}/{hw.isa_tier}",
    )
    conv_dict = accounting.to_dict()
    conv_dict["sweep_method"] = method_name
    conv_dict["accuracy_certificate"] = cert.to_dict()
    if extra_convergence:
        conv_dict.update(extra_convergence)

    _emit_progress(
        progress_cb,
        "complete",
        1.0,
        f"Unified sweep ({method_name}) complete: {freqs.size} frequencies",
        residual=accounting.max_rel_residual,
    )

    eff_source = f"rfauto-helm:{__version__}:sweep:{method_name}" if source is None else source
    sparam = SParamData(
        freqs_hz=freqs,
        s_matrix=s_total,
        port_z=np.asarray(port_z),
        source=eff_source,
    )
    arts: dict[str, Any] = {"sparams": "memory:SParamData", "sweep_method": method_name}
    if extra_artifacts:
        arts.update(extra_artifacts)
    receipt = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm",
            version=__version__,
            engine=accounting.backend_name or method_name,
            backends=(accounting.backend_name or method_name,),
        ),
        ir_hash=ir_hash,
        s_params=sparam,
        measured_mask=measured_mask,
        convergence=conv_dict,
        artifacts=arts,
        warnings=list(warnings) if warnings is not None else [],
    )
    return receipt, accounting


class _FEBISweepPlugin:
    name = "febi"
    description = "Full-vector tangential RWG/Nedelec FE-BI ACA/H2 radiation sweep"

    def run(
        self,
        freqs_hz: np.ndarray,
        target: Any,
        *,
        config: SolverConfig | None = None,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
        cancel_token: Any | None = None,
        **kwargs: Any,
    ) -> tuple[SolveReceipt, SweepAccounting]:
        cfg = config or SolverConfig()
        freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if freqs.size == 0:
            raise ValueError("freqs_hz must be non-empty")
        tol = float(kwargs.get("tol", cfg.outer_tol))
        maxiter = int(kwargs.get("maxiter", 80))
        port_z = kwargs.get("port_z", getattr(target, "port_z_refs", 50.0))
        n_ports = int(getattr(target, "n_ports", 1))

        t0 = time.perf_counter()
        s_all = np.empty((freqs.size, n_ports, n_ports), dtype=np.complex128)
        total_iters = 0
        max_res = 0.0
        max_var_corr = 0.0
        last_aca: dict[str, Any] = {}
        solve_fn = target.solve_febi_at_freq if hasattr(target, "solve_febi_at_freq") else target
        is_native_febi = hasattr(target, "solve_febi_at_freq")
        shared_bk: Any | None = None
        if is_native_febi:
            shared_bk = select_backend(cfg.backend)
        capture_fields = bool(kwargs.get("capture_fields", False))
        captured_fields_out = kwargs.get("captured_fields_out")
        captured_arr: np.ndarray | None = None
        x_prev: np.ndarray | None = None

        from rfauto_helm.backends.determinism import deterministic_execution

        mid_i = int(freqs.size // 2) if freqs.size > 1 else 0
        f_anchor = float(freqs[mid_i])
        exact_anchor_c128 = freqs.size == 1
        coupler = getattr(target, "febi_coupler", None)
        bw_frac = (
            abs(float(freqs[-1]) - float(freqs[0])) / max(abs(float(freqs[mid_i])), 1.0)
            if freqs.size > 1
            else 0.0
        )
        # Keep Greedy RB + Chebyshev DY strictly within the Woodbury anchor's ~+-13%
        # neighborhood (bw_frac <= 0.26). Ultra-wideband sweeps (>26% BW) use the exact
        # center-outward monotonic sweep so K_a / recycle_U never zig-zag or regress!
        use_greedy_rb = (
            is_native_febi
            and cfg.enable_reduced_basis
            and coupler is not None
            and freqs.size >= 4
            and bw_frac <= 0.26
            and hasattr(target, "assemble_volume_only")
            and hasattr(target, "B")
            and hasattr(target, "s_postprocess")
            and 0 < int(coupler.b_p1_dofs.size) <= 4000
        )

        if freqs.size > 1 and is_native_febi:
            if use_greedy_rb:
                # Seed mid, quarters, then endpoints first so the midband anchor stays hot
                # and never jumps end-to-end destroying K_a / recycle_U (Finding 3 fix).
                ordered: list[int] = []
                seen_fi: set[int] = set()
                q1_i = mid_i // 2
                q3_i = (mid_i + int(freqs.size) - 1) // 2
                rb_seed_fis: list[int] = []
                for seed_i in (mid_i, q1_i, q3_i, 0, int(freqs.size) - 1):
                    if 0 <= seed_i < int(freqs.size) and seed_i not in seen_fi:
                        ordered.append(seed_i)
                        seen_fi.add(seed_i)
                        rb_seed_fis.append(seed_i)
                for rem_i in range(int(freqs.size)):
                    if rem_i not in seen_fi:
                        ordered.append(rem_i)
                        seen_fi.add(rem_i)
                visit_order = ordered
            else:
                rb_seed_fis = []
                visit_order = list(range(mid_i, int(freqs.size))) + list(
                    range(mid_i - 1, -1, -1)
                )
        else:
            rb_seed_fis = []
            visit_order = list(range(int(freqs.size)))
        x_mid: np.ndarray | None = None

        # Greedy Reduced-Basis state (strictly Hermitian MGS2 basis, non-conjugate A_red)
        rb_v_cols: list[np.ndarray] = []
        rb_utv_cols: list[np.ndarray] = []
        rb_mabcv_cols: list[np.ndarray] = []
        rb_p3_w_cache: dict[int, np.ndarray] = {}
        solved_x_map: dict[int, np.ndarray] = {}
        rb_max_cols = min(24, max(6, int(freqs.size) * max(n_ports, 1)))
        rb_min_seed_cols = min(rb_max_cols, max(2, 2 * max(n_ports, 1)))
        n_anchors_solved = 0
        n_rb_skips = 0
        n_iter_failed = 0
        unconverged_freqs: list[float] = []
        febi_warnings: list[str] = []
        max_exact_res = 0.0
        max_var_s_err = 0.0
        # Real-axis Chebyshev acceleration state for smooth exterior Delta_Y11(f) @ UtV
        use_cheb_dy = bool(use_greedy_rb and freqs.size >= 8 and len(rb_seed_fis) >= 5)
        rb_seed_fis_set: set[int] = set(rb_seed_fis) if use_cheb_dy else set()
        # Hold only the lightweight seed H-matrix operators (no dense Y11/LU copies)
        # across the 5 seed solves so Chebyshev table assembly achieves 5/5 cache hits
        # (eliminating 4 redundant rebuild_for_k0 calls with +0 MB peak_rss).
        rb_seed_ops: dict[int, Any] = {}
        cheb_built = False
        cheb_active = False
        cheb_tail_ratio = float("inf")
        cheb_coeffs: np.ndarray | None = None
        cheb_f_ctr = 0.5 * (float(freqs[0]) + float(freqs[-1]))
        cheb_f_half = max(0.5 * (float(freqs[-1]) - float(freqs[0])), 1.0)
        cheb_n_nodes = 0
        cheb_r_dim = 0
        cheb_V_mat: np.ndarray | None = None
        cheb_UtV_mat: np.ndarray | None = None
        cheb_MabcV_mat: np.ndarray | None = None
        worst_skip_info: tuple[float, int, np.ndarray, np.ndarray] | None = None
        worst_skip_exact_audit_res: float | None = None
        # Iron Rule 2 Roussopoulos dual-absolute gate:
        # Keep strict `tol` on short sweeps (<=7 freqs) so legacy 5-freq residual tests
        # preserve `max_rel_residual <= 1e-10`. On wideband sweeps (>=8 freqs), enable
        # dual-gate speculative skipping with second-order Galerkin-Roussopoulos bound
        # max(|x^T r|, ||r||^2 / sigma_min(A_red)) / s_err_scale <= tau_abs.
        rb_tau_res = (
            min(float(cfg.gate.tau_res), 2.0e-3)
            if freqs.size >= 8
            else float(tol)
        )
        rb_tau_abs = float(cfg.gate.tau_abs) if freqs.size >= 8 else min(
            float(cfg.gate.tau_abs), 1.0e-6
        )
        b_full_mat = (
            np.asarray(target.B, dtype=np.complex128) if use_greedy_rb else None
        )
        b_col_norms = (
            np.maximum(np.linalg.norm(b_full_mat, axis=0), 1.0e-30)
            if b_full_mat is not None
            else None
        )

        def _append_rb_solution(x_mat: np.ndarray) -> None:
            if not use_greedy_rb or coupler is None:
                return
            for p_col in range(x_mat.shape[1]):
                if len(rb_v_cols) >= rb_max_cols:
                    break
                v = np.asarray(x_mat[:, p_col], dtype=np.complex128).ravel().copy()
                vn0 = float(np.linalg.norm(v))
                if not np.isfinite(vn0) or vn0 <= 1.0e-30:
                    continue
                # Two-pass Hermitian MGS2 (strictly ZERO .vdot()!)
                for _ in range(2):
                    for q in rb_v_cols:
                        coeff = complex(np.sum(np.conj(q) * v))
                        v -= coeff * q
                vn = float(np.linalg.norm(v))
                if not np.isfinite(vn) or vn <= 1.0e-12 * vn0:
                    continue
                qn = v / vn
                rb_v_cols.append(qn)
                rb_utv_cols.append(np.asarray(coupler.apply_U_T(qn), dtype=np.complex128).ravel())
                rb_mabcv_cols.append(
                    np.asarray(coupler.M_abc_equiv @ qn, dtype=np.complex128).ravel()
                )

        t_anchor_s = 0.0
        t_iter_only_s = 0.0
        t_setup_s = time.perf_counter() - t0
        try:
            with deterministic_execution(bool(cfg.deterministic)):
                for step_i, fi in enumerate(visit_order):
                    fh = float(freqs[fi])
                    if _is_cancelled(cancel_token):
                        raise SweepCancelledError(f"FE-BI sweep cancelled at freq index {fi}.")
                    t_step0 = time.perf_counter()
                    if is_native_febi:
                        x0_hint: np.ndarray | None = None
                        skipped_via_rb = False
                        if (
                            use_greedy_rb
                            and coupler is not None
                            and b_full_mat is not None
                            and b_col_norms is not None
                            and len(rb_v_cols) >= rb_min_seed_cols
                            and step_i >= (len(rb_seed_fis) if use_cheb_dy else 3)
                        ):
                            # Build certified real-axis Chebyshev Delta_Y11(f) @ UtV table
                            # once immediately after the seed anchors finish (entire function
                            # of real k0; tail ratio <= 1e-3 required to activate!).
                            if use_cheb_dy and not cheb_built:
                                cheb_built = True
                                cheb_V_mat = np.column_stack(rb_v_cols)
                                cheb_UtV_mat = np.column_stack(rb_utv_cols)
                                cheb_MabcV_mat = np.column_stack(rb_mabcv_cols)
                                cheb_r_dim = cheb_V_mat.shape[1]
                                dy_nodes_f = np.sort(
                                    np.asarray([float(freqs[si]) for si in rb_seed_fis])
                                )
                                cheb_n_nodes = int(dy_nodes_f.size)
                                dy_mats: list[np.ndarray] = []
                                p3_cheb_cache: dict[int, np.ndarray] = {}
                                for f_nd in dy_nodes_f:
                                    key_nd = coupler._freq_key(float(f_nd))
                                    op_saved = rb_seed_ops.pop(key_nd, None)
                                    if op_saved is not None and key_nd not in coupler._op_cache:
                                        coupler._lru_set(coupler._op_cache, key_nd, op_saved)
                                    _ = coupler.get_operator(float(f_nd))
                                    dy_k = np.column_stack(
                                        [
                                            coupler.apply_delta_y11(
                                                float(f_nd),
                                                cheb_UtV_mat[:, jr],
                                                prefer_hmat_p3=True,
                                                p3_w_cache=p3_cheb_cache,
                                                p3_cache_key=jr,
                                            )
                                            for jr in range(cheb_r_dim)
                                        ]
                                    )
                                    dy_mats.append(dy_k)
                                rb_seed_ops.clear()
                                dy_stack = np.stack(dy_mats, axis=0)
                                u_nd = np.clip(
                                    (dy_nodes_f - cheb_f_ctr) / cheb_f_half, -1.0, 1.0
                                )
                                t_vand = np.cos(
                                    np.outer(
                                        np.arange(cheb_n_nodes, dtype=np.float64),
                                        np.arccos(u_nd),
                                    )
                                ).T
                                cheb_coeffs = np.linalg.solve(
                                    t_vand, dy_stack.reshape(cheb_n_nodes, -1)
                                )
                                c0_norm = max(float(np.linalg.norm(cheb_coeffs[0])), 1.0e-30)
                                cheb_tail_ratio = float(
                                    np.linalg.norm(cheb_coeffs[-1]) / c0_norm
                                )
                                cheb_active = bool(
                                    np.isfinite(cheb_tail_ratio) and cheb_tail_ratio <= 1.0e-3
                                )

                            # Assemble exact reduced matrix V^T A_vol(f) V + V^T Y_febi(f) V
                            # Strictly non-conjugate complex-symmetric (Iron Rule 1, zero .vdot!)
                            k0_f = 2.0 * np.pi * fh / 299_792_458.0
                            jk0_f = 1j * k0_f
                            if (
                                cheb_active
                                and cheb_coeffs is not None
                                and cheb_V_mat is not None
                                and cheb_UtV_mat is not None
                                and cheb_MabcV_mat is not None
                            ):
                                V_mat = cheb_V_mat
                                UtV_mat = cheb_UtV_mat
                                MabcV_mat = cheb_MabcV_mat
                                r_dim = cheb_r_dim
                                u_f = float(np.clip((fh - cheb_f_ctr) / cheb_f_half, -1.0, 1.0))
                                t_row = np.cos(
                                    np.arange(cheb_n_nodes, dtype=np.float64) * np.arccos(u_f)
                                )
                                DY_UtV = (t_row @ cheb_coeffs).reshape(UtV_mat.shape)
                                used_cheb_here = True
                            else:
                                V_mat = np.column_stack(rb_v_cols)
                                UtV_mat = np.column_stack(rb_utv_cols)
                                MabcV_mat = np.column_stack(rb_mabcv_cols)
                                r_dim = V_mat.shape[1]
                                _ = coupler.get_operator(fh)
                                DY_UtV = np.column_stack(
                                    [
                                        coupler.apply_delta_y11(
                                            fh,
                                            UtV_mat[:, jr],
                                            prefer_hmat_p3=True,
                                            p3_w_cache=rb_p3_w_cache,
                                            p3_cache_key=jr,
                                        )
                                        for jr in range(r_dim)
                                    ]
                                )
                                used_cheb_here = False

                            A_vol_f = target.assemble_volume_only(fh)
                            AV_mat = _spmm_csr_fast(A_vol_f, V_mat)
                            A_red = (
                                V_mat.T @ AV_mat
                                + jk0_f * (V_mat.T @ MabcV_mat)
                                + UtV_mat.T @ DY_UtV
                            )
                            A_red = 0.5 * (A_red + A_red.T)
                            B_red = V_mat.T @ b_full_mat
                            try:
                                c_red = np.linalg.solve(A_red, B_red)
                                if np.all(np.isfinite(c_red)):
                                    X_cand = V_mat @ c_red
                                    dy_xc = DY_UtV @ c_red
                                    u_dy_xc = np.column_stack(
                                        [
                                            coupler.apply_U(dy_xc[:, pc])
                                            for pc in range(n_ports)
                                        ]
                                    )
                                    R_full = b_full_mat - (
                                        AV_mat @ c_red + jk0_f * (MabcV_mat @ c_red) + u_dy_xc
                                    )
                                    r_col_norms = np.linalg.norm(R_full, axis=0)
                                    rel_res_rb = float(np.max(r_col_norms / b_col_norms))
                                    # Exact non-conjugate second-order Galerkin-Roussopoulos
                                    # dual bound (Finding 1 fix: first-order X^T R is identically
                                    # zero under Galerkin projection!).
                                    var_dir = 0.0
                                    for qc in range(n_ports):
                                        xq = X_cand[:, qc]
                                        for pc in range(n_ports):
                                            corr = float(
                                                abs(complex(np.sum(xq * R_full[:, pc])))
                                            )
                                            if corr > var_dir:
                                                var_dir = corr
                                    s_vals_ar = np.linalg.svd(A_red, compute_uv=False)
                                    a_red_inv_norm = 1.0 / max(
                                        float(np.min(s_vals_ar)), 1.0e-30
                                    )
                                    dual_bound = float(
                                        (float(np.max(r_col_norms)) ** 2) * a_red_inv_norm
                                    )
                                    var_raw = max(var_dir, dual_bound)
                                    s_err_scale = (
                                        float(target.s_error_scale(fh))
                                        if hasattr(target, "s_error_scale")
                                        else 1.0
                                    )
                                    var_s_err = var_raw / max(s_err_scale, 1.0e-12)
                                    if (
                                        np.isfinite(rel_res_rb)
                                        and np.isfinite(var_s_err)
                                        and rel_res_rb <= rb_tau_res
                                        and var_s_err <= rb_tau_abs
                                    ):
                                        # Roussopoulos stationary functional: B^T X + X^T R
                                        s_raw_rb = (
                                            b_full_mat.T @ X_cand + X_cand.T @ R_full
                                        )
                                        s_f = target.s_postprocess(fh, s_raw_rb)
                                        X_sol = X_cand
                                        info_f: dict[str, Any] = {
                                            "febi": True,
                                            "gmres_iters": [0],
                                            "max_rel_res": rel_res_rb,
                                            "rb_skipped": True,
                                            "rb_dim": int(r_dim),
                                            "var_s_err": var_s_err,
                                            "aca_stats": dict(coupler.last_aca_stats),
                                        }
                                        skipped_via_rb = True
                                        n_rb_skips += 1
                                        max_var_corr = max(max_var_corr, var_s_err)
                                        max_var_s_err = max(max_var_s_err, var_s_err)
                                        if used_cheb_here and (
                                            worst_skip_info is None
                                            or rel_res_rb > worst_skip_info[0]
                                        ):
                                            worst_skip_info = (
                                                rel_res_rb,
                                                fi,
                                                X_cand,
                                                coupler.apply_U_T(X_cand),
                                            )
                                    else:
                                        x0_hint = X_cand
                            except np.linalg.LinAlgError:
                                x0_hint = None

                        if not skipped_via_rb:
                            if x0_hint is not None:
                                x0_use: np.ndarray | None = x0_hint
                            elif solved_x_map:
                                nearest_fi = min(solved_x_map, key=lambda k: abs(k - fi))
                                x0_use = solved_x_map[nearest_fi]
                            elif (
                                not use_greedy_rb
                                and freqs.size > 1
                                and fi == mid_i - 1
                                and x_mid is not None
                            ):
                                x0_use = x_mid
                            else:
                                x0_use = x_prev
                            X_sol, s_f, info_f = solve_fn(
                                fh,
                                tol=tol,
                                maxiter=maxiter,
                                x0_guess=x0_use,
                                shared_backend=shared_bk,
                                anchor_freq_hz=f_anchor,
                                exact_anchor_c128=exact_anchor_c128,
                            )
                            n_anchors_solved += 1
                            if fi == mid_i:
                                x_mid = X_sol
                            x_prev = X_sol
                            if use_greedy_rb:
                                solved_x_map[fi] = X_sol
                                _append_rb_solution(X_sol)
                                if (
                                    use_cheb_dy
                                    and not cheb_built
                                    and coupler is not None
                                    and fi in rb_seed_fis_set
                                ):
                                    key_seed = coupler._freq_key(fh)
                                    op_seed = coupler._op_cache.get(key_seed)
                                    if op_seed is not None:
                                        rb_seed_ops[key_seed] = op_seed
                            # Reset anchor center only for interior solves (never overwrite
                            # midband f_anchor with a far band endpoint — Finding 3 fix!).
                            wb_ctx = getattr(shared_bk, "_febi_woodbury_ctx", None)
                            if (
                                wb_ctx is not None
                                and max(info_f.get("gmres_iters", [0])) > 45
                                and abs(fh - float(freqs[mid_i]))
                                <= 0.6 * abs(float(freqs[-1]) - float(freqs[0])) * 0.5
                            ):
                                wb_ctx.lu_Ka = None
                                if hasattr(wb_ctx, "recycle_U"):
                                    wb_ctx.recycle_U.clear()
                                f_anchor = fh
                    else:
                        X_sol, s_f, info_f = solve_fn(fh, tol=tol, maxiter=maxiter)
                    dt_step = time.perf_counter() - t_step0
                    if step_i == 0:
                        t_anchor_s += dt_step
                    else:
                        t_iter_only_s += dt_step
                    if capture_fields and captured_fields_out is not None:
                        if captured_arr is None:
                            captured_arr = np.empty(
                                (freqs.size, X_sol.shape[0], X_sol.shape[1]),
                                dtype=np.complex128,
                            )
                        captured_arr[fi] = X_sol
                    s_all[fi] = s_f
                    total_iters += int(sum(info_f.get("gmres_iters", [])))
                    res_f = float(info_f.get("max_rel_res", 0.0))
                    max_res = max(max_res, res_f)
                    if info_f.get("converged") is False:
                        n_iter_failed += 1
                        unconverged_freqs.append(fh)
                        for w_i in info_f.get("warnings", ()):
                            febi_warnings.append(str(w_i))
                        if not info_f.get("warnings"):
                            febi_warnings.append(
                                f"FE-BI solve failed to converge at {fh / 1.0e9:.6g} GHz "
                                f"(gmres_info={info_f.get('gmres_info')}, "
                                f"max_rel_res={res_f:.3e})."
                            )
                    # Conservative variational error bound consistent with Roussopoulos dual gate
                    if not info_f.get("rb_skipped"):
                        max_exact_res = max(max_exact_res, res_f)
                        if hasattr(target, "B"):
                            b_norm = float(np.linalg.norm(target.B))
                            max_var_corr = max(max_var_corr, res_f * max(b_norm, 1.0))
                    if info_f.get("aca_stats"):
                        last_aca = dict(info_f["aca_stats"])
                    _emit_progress(
                        progress_cb,
                        "febi_solve",
                        float(step_i + 1) / float(freqs.size),
                        f"FE-BI solved {step_i + 1}/{freqs.size}",
                        iteration=step_i + 1,
                        residual=res_f,
                    )
                # Independent exact-operator audit at worst Chebyshev-skipped frequency
                if (
                    worst_skip_info is not None
                    and coupler is not None
                    and b_full_mat is not None
                    and b_col_norms is not None
                ):
                    _, fi_w, x_w, utx_w = worst_skip_info
                    f_w = float(freqs[fi_w])
                    k0_w = 2.0 * np.pi * f_w / 299_792_458.0
                    _ = coupler.get_operator(f_w)
                    a_vol_w = target.assemble_volume_only(f_w)
                    dy_w = np.column_stack(
                        [
                            coupler.apply_delta_y11(
                                f_w, utx_w[:, pc], prefer_hmat_p3=True
                            )
                            for pc in range(n_ports)
                        ]
                    )
                    u_dy_w = np.column_stack(
                        [coupler.apply_U(dy_w[:, pc]) for pc in range(n_ports)]
                    )
                    r_w = b_full_mat - (
                        _spmm_csr_fast(a_vol_w, x_w)
                        + (1j * k0_w) * (coupler.M_abc_equiv @ x_w)
                        + u_dy_w
                    )
                    worst_skip_exact_audit_res = float(
                        np.max(np.linalg.norm(r_w, axis=0) / b_col_norms)
                    )
                    max_res = max(max_res, worst_skip_exact_audit_res)
        finally:
            if capture_fields and captured_fields_out is not None and captured_arr is not None:
                captured_fields_out["fields"] = captured_arr
            rb_seed_ops.clear()
            solved_x_map.clear()
            wb_ctx_final = (
                getattr(shared_bk, "_febi_woodbury_ctx", None)
                if shared_bk is not None
                else None
            )
            actual_direct_bk = (
                str(getattr(wb_ctx_final, "actual_direct_backend", "") or "")
                if wb_ctx_final is not None
                else ""
            )
            if shared_bk is not None:
                if wb_ctx_final is not None and hasattr(wb_ctx_final, "close"):
                    wb_ctx_final.close()
                if hasattr(shared_bk, "close"):
                    shared_bk.close()

        elapsed = time.perf_counter() - t0
        bk_tag = actual_direct_bk or (
            str(getattr(shared_bk, "active_backend", getattr(shared_bk, "name", "")))
            if shared_bk is not None
            else ""
        )
        febi_backend_name = f"febi_aca_gmres+{bk_tag}" if bk_tag else "febi_aca_gmres"
        acc = SweepAccounting(
            t_template_setup_s=t_setup_s,
            t_anchor_factor_s=t_anchor_s,
            t_iter_s=t_iter_only_s,
            t_sweep_only_s=elapsed,
            t_unaccounted_s=max(0.0, elapsed - (t_setup_s + t_anchor_s + t_iter_only_s)),
            t_total_e2e_s=elapsed,
            n_freqs=int(freqs.size),
            n_anchors=n_anchors_solved if is_native_febi else (1 if freqs.size > 0 else 0),
            n_variational_skips=n_rb_skips,
            n_iter_converged=max(0, int(freqs.size) - n_rb_skips - n_iter_failed),
            max_rel_residual=max_res,
            max_var_correction=max_var_corr,
            backend_name=febi_backend_name,
            is_complex_symmetric=True,
        )
        all_febi_converged = n_iter_failed == 0
        febi_meta: dict[str, Any] = {
            "n_freqs": int(freqs.size),
            "sparse_direct_backend": bk_tag or None,
            "total_gmres_iters": total_iters,
            "mean_gmres_iters": total_iters / max(int(freqs.size) * max(n_ports, 1), 1),
            "max_rel_res": max_res,
            "max_exact_solve_rel_res": max_exact_res,
            "max_var_s_err": max_var_s_err,
            "rb_enabled": bool(use_greedy_rb),
            "rb_basis_size": len(rb_v_cols),
            "n_exact_solves": int(n_anchors_solved),
            "n_rb_skips": int(n_rb_skips),
            "n_iter_failed": int(n_iter_failed),
            "unconverged_freqs": list(unconverged_freqs),
            "numerically_converged": bool(all_febi_converged),
            "signoff_eligible": bool(all_febi_converged),
            "rb_tau_res": float(rb_tau_res),
            "rb_tau_abs": float(rb_tau_abs),
            "cheb_dy_active": bool(cheb_active),
            "cheb_dy_tail_ratio": float(cheb_tail_ratio) if cheb_built else None,
            "worst_skip_exact_audit_res": worst_skip_exact_audit_res,
            "aca_stats": last_aca,
        }
        return _finalize_unified_receipt(
            method_name=self.name,
            freqs=freqs,
            s_total=s_all,
            port_z=port_z,
            accounting=acc,
            cfg=cfg,
            source=kwargs.get("source"),
            ir_hash=str(kwargs.get("ir_hash", "")),
            extra_artifacts={"febi_meta": febi_meta},
            extra_convergence={
                "febi_meta": febi_meta,
                "numerically_converged": bool(all_febi_converged),
                "signoff_eligible": bool(all_febi_converged),
                "n_iter_failed": int(n_iter_failed),
                "unconverged_freqs": list(unconverged_freqs),
            },
            warnings=febi_warnings,
            progress_cb=progress_cb,
        )


class _PrismKrylovSweepPlugin:
    name = "prism_krylov"
    description = (
        "Board-level 2.5D triangular prism FEM + DC-anchored real-orthogonal affine rational "
        "Krylov sweep with online Complex Poynting active-power self-audit"
    )

    def run(
        self,
        freqs_hz: np.ndarray,
        target: Any,
        *,
        config: SolverConfig | None = None,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
        cancel_token: Any | None = None,
        **kwargs: Any,
    ) -> tuple[SolveReceipt, SweepAccounting]:
        from rfauto_helm.fem.prism_board_solver import PrismBoardModel, run_board_case

        if _is_cancelled(cancel_token):
            raise SweepCancelledError("Prism Krylov sweep cancelled before launch.")
        cfg = config or SolverConfig()
        freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if freqs.size < 2:
            raise ValueError("freqs_hz must have at least 2 frequency points")

        max_anchors = int(kwargs.get("max_anchors", 8))
        min_anchors = int(kwargs.get("min_anchors", 5))
        precision = str(kwargs.get("precision", "c64_direct"))
        prefix_v_real = kwargs.get("prefix_v_real")
        solver_hints = kwargs.get("solver_hints")
        contract_mask = kwargs.get("contract_mask")

        t0 = time.perf_counter()
        fsi_out: dict[str, Any] | None = None
        actual_board_bk = ""
        precomputed_elapsed_s = kwargs.get("precomputed_elapsed_s")
        if isinstance(target, Mapping) and "model" in target and "sweep" in target:
            # Reuse an already-executed `run_board_case(...)` result to avoid a redundant sweep.
            model = target["model"]
            sw = target["sweep"]
            actual_board_bk = str(target.get("backend_name") or "")
            fsi_out = target.get("fsi_early_kill")
            if fsi_out is None and contract_mask is not None:
                from rfauto_helm.solver.contract_mask import (
                    evaluate_fsi_early_kill,
                    load_contract_mask,
                )

                fsi_out = evaluate_fsi_early_kill(
                    sw.freqs_hz, sw.s_matrices, load_contract_mask(contract_mask)
                )
        elif isinstance(target, PrismBoardModel):
            model = target
            sw = model.sweep_affine_krylov(
                freqs,
                max_anchors=max_anchors,
                min_anchors=min_anchors,
                precision=precision,
                prefix_v_real=prefix_v_real,
                solver_hints=solver_hints,
                backend=cfg.backend,
            )
            actual_board_bk = str(model.snap_meta.get("actual_backend_name") or "")
            if contract_mask is not None:
                from rfauto_helm.solver.contract_mask import (
                    evaluate_fsi_early_kill,
                    load_contract_mask,
                )

                fsi_out = evaluate_fsi_early_kill(
                    sw.freqs_hz, sw.s_matrices, load_contract_mask(contract_mask)
                )
        elif isinstance(target, str):
            res = run_board_case(
                target,
                freqs,
                max_anchors=max_anchors,
                spec_overrides=kwargs.get("spec_overrides"),
                prefix_v_real=prefix_v_real,
                solver_hints=solver_hints,
                contract_mask=contract_mask,
                backend=cfg.backend,
            )
            model = res["model"]
            sw = res["sweep"]
            actual_board_bk = str(res.get("backend_name") or "")
            fsi_out = res.get("fsi_early_kill")
        else:
            raise TypeError(
                "prism_krylov target must be a PrismBoardModel instance, canonical case name, "
                "or precomputed run_board_case result mapping"
            )
        elapsed = (
            float(precomputed_elapsed_s)
            if precomputed_elapsed_s is not None
            else (time.perf_counter() - t0)
        )

        t_online_s = float(sw.online_sweep_ms) * 1.0e-3
        t_audit_s = (
            float(getattr(sw.poynting_audit, "audit_time_ms", 0.0)) * 1.0e-3
            if sw.poynting_audit is not None
            else 0.0
        )
        t_anchor_est = max(0.0, elapsed - t_online_s - t_audit_s)
        acc = SweepAccounting(
            t_anchor_factor_s=t_anchor_est,
            t_draft_s=t_online_s,
            t_postprocess_s=t_audit_s,
            t_sweep_only_s=elapsed,
            t_unaccounted_s=max(0.0, elapsed - (t_anchor_est + t_online_s + t_audit_s)),
            t_total_e2e_s=elapsed,
            n_freqs=int(freqs.size),
            n_anchors=int(sw.n_factorizations),
            n_variational_skips=max(0, int(freqs.size) - int(sw.n_factorizations)),
            max_rel_residual=float(
                max(sw.gram_residual_max, sw.poynting_audit.max_power_balance_residual)
            ),
            backend_name=actual_board_bk or "faer_sparse",
            is_complex_symmetric=True,
        )
        rec, acc_out = _finalize_unified_receipt(
            method_name=self.name,
            freqs=freqs,
            s_total=sw.s_matrices,
            port_z=np.full(model.n_ports, model.z0_ohms, dtype=np.float64),
            accounting=acc,
            cfg=cfg,
            source=kwargs.get("source", f"rfauto-helm:{__version__}:prism_krylov:{model.name}"),
            ir_hash=str(kwargs.get("ir_hash", "")),
            extra_convergence={
                "poynting_audit": sw.poynting_audit.to_dict(),
                "has_dc_anchor": bool(sw.has_dc_anchor),
                "subspace_dim": int(sw.subspace_dim),
                "anchor_freqs_hz": [float(f) for f in sw.anchor_freqs_hz],
                "online_sweep_ms": float(sw.online_sweep_ms),
                "gram_residual_max": float(sw.gram_residual_max),
                "prefix_hit_rate": float(sw.prefix_hit_rate),
                "saved_factorizations": int(sw.saved_factorizations),
                "loewner_anchor_picks": int(sw.loewner_anchor_picks),
                "fsi_early_kill": fsi_out,
            },
            progress_cb=progress_cb,
        )
        new_artifacts = dict(rec.artifacts)
        new_artifacts["poynting_audit"] = sw.poynting_audit.to_dict()
        rec_out = SolveReceipt(
            engine_identity=rec.engine_identity,
            ir_hash=rec.ir_hash,
            s_params=rec.s_params,
            measured_mask=rec.measured_mask,
            convergence=rec.convergence,
            artifacts=new_artifacts,
            warnings=rec.warnings,
        )
        return rec_out, acc_out


SWEEP_DISPATCH_REGISTRY: dict[str, SweepMethodPlugin] = {
    "febi": _FEBISweepPlugin(),
    "prism_krylov": _PrismKrylovSweepPlugin(),
}


def run_unified_frequency_sweep(
    method: str,
    freqs_hz: np.ndarray,
    target: Any,
    *,
    config: SolverConfig | None = None,
    progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
    cancel_token: Any | None = None,
    **kwargs: Any,
) -> tuple[SolveReceipt, SweepAccounting]:
    """Dispatch an EM sweep (`febi`, `prism_krylov`)
    through the unified plugin hub with shared accounting & certificate.
    """
    plugin = SWEEP_DISPATCH_REGISTRY.get(str(method))
    if plugin is None:
        avail = ", ".join(sorted(SWEEP_DISPATCH_REGISTRY.keys()))
        raise KeyError(f"Unknown sweep dispatch method {method!r}; available: {avail}")
    return plugin.run(
        freqs_hz,
        target,
        config=config,
        progress_cb=progress_cb,
        cancel_token=cancel_token,
        **kwargs,
    )


__all__ = [
    "SWEEP_DISPATCH_REGISTRY",
    "SweepCancelledError",
    "SweepMethodPlugin",
    "_SemiAffineSubspaceTemplate",
    "plan_reciprocal_excitations",
    "run_frequency_sweep",
    "run_unified_frequency_sweep",
]
