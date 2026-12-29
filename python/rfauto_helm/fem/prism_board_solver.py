"""Board-level 2.5D Anisotropic Triangular Prism FEM Solver (`v1.6.0`).

Integrates ALL 7 clean-room pillars organically into `rfauto-helm`:
1. Concrete upper-triangular complex-symmetric CSC (`A^T == A`), symmetric `l_inf` Ruiz
   equilibration, and `c32`/`c64` GMRES-IR (`_helm_core.ruiz_equilibrate_and_solve_sym_csc_rs`,
   `_helm_core.list_sparse_direct_backends_rs`).
2. Cancellation-free dual-sided GSTC thin-copper kernel (`0 Hz..100+ GHz`) with causal
   asymmetric Huray snowball roughness (`_helm_core.eval_dual_sided_gstc_weights_rs`).
3. Cross-layer 2D Snap-Rounding (`1.0-3.0 um`) + copper-edge geometric grading (`q = 1.8`) +
   conforming 2.5D prism extrusion `(p_xy=2, p_z=1)` / `(p_xy=2, p_z=2)` with exact discrete
   de Rham `||K_inv_mu * G||_inf < 1e-13` (`_helm_core.snap_round_and_triangulate_2d_rs`,
   `_helm_core.assemble_prism_2p5d_rs`, `_helm_core.assemble_prism_buffer_ring_delta_rs`).
4. Dual-route incremental solver — Woodbury low-rank update (`k <= 300`,
   `_helm_core.woodbury_update_sym_rs`) + `faer` dense complex-symmetric Schur hotbox
   (`_helm_core.extract_dense_schur_sym_rs`, `_helm_core.solve_schur_hotbox_rs`) + zero-extra-solve
   exact complex-symmetric gradient (`_helm_core.compute_reciprocal_port_s_gradient_rs`).
5. Real-orthogonal affine rational Krylov sweep (`affine_rational_krylov.py`) with `0 Hz`
   DC conduction anchor + online `< 0.2 ms` Complex Poynting self-audit (`poynting_audit.py`)
   + opt-in passive first-order `G-C` SPICE `.subckt` export (`passive_spice_rom.py`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import sparse

from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import get_mkl_rt_path
from rfauto_helm.fem.materials import (
    resolve_dispersion_model,
    validate_material_passivity_causality,
)
from rfauto_helm.fem.operators.dispersive import DebyeModel, DjordjevicSarkarModel
from rfauto_helm.signoff.poynting_audit import (
    PoyntingAuditCertificate,
    audit_subspace_poynting,
)
from rfauto_helm.solver.affine_rational_krylov import (
    AffineRationalKrylovResult,
    run_affine_rational_krylov_sweep,
)
from rfauto_helm.solver.rfjit_cache import (
    RfJitSchurCache,
    compute_board_rfjit_key,
    compute_rfjit_key,
)


class _MklSymPoolAdapter:
    """Optional Intel oneMKL `pardiso_64` `mtype=6` adapter matching `RuizFaerSymbolicPool` API.

    Converts upper-triangular CSC `(cp, ri)` to upper-triangular CSR `(ia, ja)` ONCE using
    a precomputed `csc_to_csr_perm` gather index so every anchor calls `phase=22` with zero
    re-analysis. Automatically falls back to pure-Rust `RuizFaerSymbolicPool` if unavailable.
    """

    def __init__(
        self,
        mkl_path: str,
        dim: int,
        cp: np.ndarray,
        ri: np.ndarray,
        precision: str = "c64_direct",
        num_ruiz_iters: int = 4,
        maxfct: int = 32,
    ) -> None:
        self.dim = int(dim)
        self._mkl_path = str(mkl_path)
        self._precision = "complex64" if precision == "c32_gmres_ir" else "complex128"
        self._num_ruiz = int(max(num_ruiz_iters, 0))
        self._maxfct = int(max(maxfct, 4))
        self._last_mnum: int | None = None
        self._used_slots = 0

        # Build exact upper-triangular CSR pattern & gather map from upper-triangular CSC
        n = self.dim
        csc_nnz = int(ri.size)
        csc_pat = sparse.csc_matrix(
            (np.arange(1, csc_nnz + 1, dtype=np.int64), ri, cp),
            shape=(n, n),
        )
        csr_u = sparse.triu(csc_pat.tocsr(), k=0, format="csr")
        csr_u.sum_duplicates()
        csr_u.sort_indices()
        # Ensure explicit diagonal on every row so MKL mtype=6 accepts the pattern
        diag_mask = np.zeros(n, dtype=bool)
        for r in range(n):
            rs, re = int(csr_u.indptr[r]), int(csr_u.indptr[r + 1])
            if rs < re and int(csr_u.indices[rs]) == r:
                diag_mask[r] = True
        if not bool(np.all(diag_mask)):
            missing = np.flatnonzero(~diag_mask).astype(np.int64)
            add_d = sparse.csr_matrix(
                (np.zeros(missing.size, dtype=np.int64), (missing, missing)),
                shape=(n, n),
            )
            csr_u = (csr_u + add_d).tocsr()
            csr_u.sort_indices()
        self._ia = np.ascontiguousarray(csr_u.indptr, dtype=np.int64)
        self._ja = np.ascontiguousarray(csr_u.indices, dtype=np.int64)
        src_ids = np.asarray(csr_u.data, dtype=np.int64)
        self._valid_mask = src_ids > 0
        self._perm = np.maximum(src_ids - 1, 0)
        # Store row/col indices of upper-CSR for fast symmetric Ruiz scaling
        self._rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(self._ia))
        self._cols = self._ja
        self._diag = np.ones(n, dtype=np.float64)
        self._vals_scaled = np.zeros(self._ja.size, dtype=np.complex128)
        self._pool = _helm_core.RustMklSymbolicPool64(
            self._mkl_path,
            n,
            self._ia,
            self._ja,
            True,  # mtype=6 upper-triangle complex symmetric LDL^T
            self._precision,
            self._maxfct,
            0,
            None,
            2000,
        )

    def _ruiz_scale(self, vals: np.ndarray) -> np.ndarray:
        n = self.dim
        v = np.array(vals, dtype=np.complex128, copy=True)
        d = np.ones(n, dtype=np.float64)
        rows, cols = self._rows, self._cols
        for _ in range(self._num_ruiz):
            rmax = np.zeros(n, dtype=np.float64)
            av = np.abs(v)
            np.maximum.at(rmax, rows, av)
            np.maximum.at(rmax, cols, av)
            step = 1.0 / np.sqrt(np.where(rmax > 1.0e-30, rmax, 1.0))
            d *= step
            v *= step[rows] * step[cols]
        self._diag = d
        return v

    def factorize_anchor(self, val_re: np.ndarray, val_im: np.ndarray) -> dict[str, Any]:
        # Release prior slot before allocating next so peak RSS stays strictly bounded
        if self._last_mnum is not None:
            self.release_factor()
        if not self._pool.has_capacity():
            self._pool.close()
            self._pool = _helm_core.RustMklSymbolicPool64(
                self._mkl_path,
                self.dim,
                self._ia,
                self._ja,
                True,
                self._precision,
                self._maxfct,
                0,
                None,
                2000,
            )
            self._used_slots = 0
        raw_csc = np.asarray(val_re, dtype=np.float64) + 1j * np.asarray(val_im, dtype=np.float64)
        v_csr = np.zeros(self._ja.size, dtype=np.complex128)
        v_csr[self._valid_mask] = raw_csc[self._perm[self._valid_mask]]
        v_bal = self._ruiz_scale(v_csr)
        self._vals_scaled = v_bal
        mnum = int(
            self._pool.factorize_values(
                np.ascontiguousarray(v_bal.real, dtype=np.float64),
                np.ascontiguousarray(v_bal.imag, dtype=np.float64),
            )
        )
        self._last_mnum = mnum
        self._used_slots += 1
        return {"n_factorizations": self._used_slots, "backend": "mkl_pardiso_mtype6"}

    def solve_rhs(self, b_re: np.ndarray, b_im: np.ndarray) -> dict[str, Any]:
        if self._last_mnum is None:
            raise RuntimeError("factorize_anchor() must be called first")
        d = self._diag[:, np.newaxis]
        b_bal_r = np.ascontiguousarray(np.asarray(b_re, dtype=np.float64) * d, dtype=np.float64)
        b_bal_i = np.ascontiguousarray(np.asarray(b_im, dtype=np.float64) * d, dtype=np.float64)
        y_r, y_i = self._pool.solve_slot_f(self._last_mnum, b_bal_r, b_bal_i, False)
        y_c = np.asarray(y_r, dtype=np.float64) + 1j * np.asarray(y_i, dtype=np.float64)

        # Zero-copy symmetric upper-triangle matvec: CSC(data, ja, ia) IS CSR^T (Iron Rule 1)
        a_u = sparse.csr_matrix(
            (self._vals_scaled, self._ja, self._ia), shape=(self.dim, self.dim)
        )
        a_u_t = sparse.csc_matrix(
            (self._vals_scaled, self._ja, self._ia), shape=(self.dim, self.dim)
        )
        diag_v = a_u.diagonal()[:, np.newaxis]
        ay = (a_u @ y_c) + (a_u_t @ y_c) - (diag_v * y_c)
        b_bal = b_bal_r + 1j * b_bal_i
        denom = max(float(np.max(np.abs(b_bal))), 1.0e-30)
        rel_err = float(np.max(np.abs(b_bal - ay)) / denom)

        # Outer FP64 iterative refinement for c32_gmres_ir (Iron Rule 5)
        if self._precision == "complex64" and rel_err > 1.0e-12:
            for _ in range(4):
                res_bal = b_bal - ay
                dy_r, dy_i = self._pool.solve_slot_f(
                    self._last_mnum,
                    np.ascontiguousarray(res_bal.real, dtype=np.float64),
                    np.ascontiguousarray(res_bal.imag, dtype=np.float64),
                    False,
                )
                y_cand = y_c + (
                    np.asarray(dy_r, dtype=np.float64) + 1j * np.asarray(dy_i, dtype=np.float64)
                )
                ay_cand = (a_u @ y_cand) + (a_u_t @ y_cand) - (diag_v * y_cand)
                err_cand = float(np.max(np.abs(b_bal - ay_cand)) / denom)
                if not np.isfinite(err_cand) or err_cand >= rel_err * 0.99:
                    break
                y_c = y_cand
                ay = ay_cand
                rel_err = err_cand
                if rel_err <= 1.0e-12:
                    break

        x_c = y_c * d
        return {
            "x_re": np.ascontiguousarray(x_c.real, dtype=np.float64),
            "x_im": np.ascontiguousarray(x_c.imag, dtype=np.float64),
            "rel_backward_error_inf": rel_err,
            "backend": "mkl_pardiso_mtype6",
            "precision": self._precision,
        }

    def release_factor(self) -> None:
        import contextlib

        if self._last_mnum is not None:
            with contextlib.suppress(Exception):
                self._pool.release_slot(self._last_mnum)
            self._last_mnum = None

    def clear(self) -> None:
        import contextlib

        self._last_mnum = None
        with contextlib.suppress(Exception):
            self._pool.close()
        self._used_slots = 0


def _build_sym_anchor_pool(
    dim: int,
    cp: np.ndarray,
    ri: np.ndarray,
    precision: str,
    num_ruiz_iters: int,
    ir_tol: float,
    max_ir_steps: int,
    *,
    use_mkl_if_available: bool = True,
) -> Any:
    """Create optional MKL `mtype=6` pool with fallback to `RuizFaerSymbolicPool`."""
    if use_mkl_if_available and dim >= 64:
        mkl_path = get_mkl_rt_path()
        if mkl_path and _helm_core.has_pardiso_64(mkl_path):
            try:
                return _MklSymPoolAdapter(
                    mkl_path,
                    int(dim),
                    cp,
                    ri,
                    precision="c64_direct" if precision == "c64_direct" else "c32_gmres_ir",
                    num_ruiz_iters=int(num_ruiz_iters),
                    maxfct=32,
                )
            except (RuntimeError, ValueError, OSError):
                pass
    return _helm_core.RuizFaerSymbolicPool(
        int(dim), cp, ri, precision, int(num_ruiz_iters), float(ir_tol), int(max_ir_steps)
    )

L0_METERS: float = 1.0e-3
C0_M_PER_S: float = 299_792_458.0
EPS0_F_PER_M: float = 8.854_187_8128e-12
MU0_H_PER_M: float = 4.0e-7 * math.pi
Z0_VAC_OHMS: float = 376.730_313_668


@dataclass(slots=True)
class LumpedBoardElement:
    """2.5D passive lumped SMD impedance element (`R`, `L`, `C`) stamped into `PrismBoardModel`."""

    name: str
    kind: str  # "R", "L", or "C"
    value_si: float
    mode_vec: np.ndarray  # full or free-DOF real gap voltage-functional vector
    temp_k: float = 290.0


@dataclass(slots=True)
class CopperPlaneSpec:
    """Thin-copper GSTC plane specification at interface `plane_index`."""

    plane_index: int
    tri_mask: np.ndarray  # bool (n_tris,)
    thickness_m: float = 18.0e-6
    sigma_s_per_m: float = 5.8e7
    rough_top_radius_m: float = 0.5e-6
    rough_top_area_ratio: float = 0.0
    rough_bot_radius_m: float = 0.5e-6
    rough_bot_area_ratio: float = 0.0
    temp_k: float = 290.0


@dataclass(slots=True)
class PrismLayerSpec:
    """Single extruded prism layer specification."""

    z_bot_m: float
    z_top_m: float
    p_z: int = 1
    eps_r: float = 1.0
    tan_delta: float = 0.0
    dispersive: DjordjevicSarkarModel | DebyeModel | Any | None = None
    pml_sigma_z: float = 0.0
    pml_sigma_x: float = 0.0
    temp_k: float = 290.0


def _upper_csc_to_sym_csr(
    n: int, col_ptr: np.ndarray, row_idx: np.ndarray, vals: np.ndarray
) -> sparse.csr_matrix:
    """Expand upper-triangular CSC (`i <= j`) to full complex-symmetric CSR (`A^T = A`)."""
    cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(col_ptr))
    rows = row_idx.astype(np.int64)
    off = rows < cols
    all_r = np.concatenate([rows, cols[off]])
    all_c = np.concatenate([cols, rows[off]])
    all_v = np.concatenate([vals, vals[off]])
    return sparse.coo_matrix((all_v, (all_r, all_c)), shape=(n, n)).tocsr()


def _full_sym_csr_to_upper_csc(
    mat: sparse.spmatrix,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract strictly upper-triangular CSC `(col_ptr, row_idx, data)` (`i <= j`)."""
    u = sparse.triu(mat, k=0, format="csc")
    u.sort_indices()
    return (
        np.ascontiguousarray(u.indptr, dtype=np.int64),
        np.ascontiguousarray(u.indices, dtype=np.int64),
        np.ascontiguousarray(u.data),
    )


def _build_frozen_upper_csc_bundle(
    blocks: Sequence[sparse.csr_matrix],
    n_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build frozen union upper-CSC `(col_ptr_i64, row_idx_i64, u_mat_f64)` (`(Q, nnz_u)`).

    Enables `O(nnz_u)` BLAS assembly `vals = c_vec @ u_mat` across all anchor solves with zero
    per-frequency complex CSR construction and strictly frozen symbolic LU pattern.
    """
    pat_u = sparse.csc_matrix((n_dim, n_dim), dtype=np.float64)
    u_blocks: list[sparse.csc_matrix] = []
    for b in blocks:
        bu = sparse.triu(b, k=0, format="csc")
        bu.sum_duplicates()
        bu.sort_indices()
        u_blocks.append(bu)
        if bu.nnz > 0:
            ones = sparse.csc_matrix(
                (np.ones(bu.nnz, dtype=np.float64), bu.indices, bu.indptr),
                shape=(n_dim, n_dim),
            )
            pat_u = (pat_u + ones).tocsc()
    pat_u.sum_duplicates()
    pat_u.sort_indices()
    cp = np.ascontiguousarray(pat_u.indptr, dtype=np.int64)
    ri = np.ascontiguousarray(pat_u.indices, dtype=np.int64)
    nnz_u = int(ri.size)
    u_mat = np.zeros((len(blocks), nnz_u), dtype=np.float64)
    if nnz_u == 0:
        return cp, ri, u_mat
    u_cols = np.repeat(np.arange(n_dim, dtype=np.int64), np.diff(cp))
    u_keys = (u_cols << 32) | ri
    for q, bu in enumerate(u_blocks):
        if bu.nnz == 0:
            continue
        bc = np.repeat(np.arange(n_dim, dtype=np.int64), np.diff(bu.indptr))
        bk = (bc << 32) | bu.indices.astype(np.int64)
        pos = np.searchsorted(u_keys, bk)
        u_mat[q, pos] = np.asarray(bu.data.real, dtype=np.float64)
    return cp, ri, u_mat


def _eval_layer_eps_and_deriv(
    layer: PrismLayerSpec, freq_hz: float
) -> tuple[complex, complex]:
    """Return `(eps_r(f), d(eps_r)/d(omega))` for constant or causal dispersive layer."""
    if layer.dispersive is not None and freq_hz > 0.0:
        dmod = resolve_dispersion_model(layer.dispersive)
        if dmod is not None:
            eps_val, deps_df, _ = dmod.eval_with_derivs(freq_hz)
            return complex(eps_val), complex(deps_df) / (2.0 * math.pi)
    eps_const = complex(layer.eps_r, -abs(layer.eps_r * layer.tan_delta))
    return eps_const, 0.0 + 0.0j


def _pml_stretch_and_deriv(
    sigma: float, omega: float
) -> tuple[complex, complex]:
    """Symmetric stretched-coordinate PML factor `s = 1 - j * sigma / (omega * eps_0)`."""
    if sigma <= 0.0 or omega <= 0.0:
        return 1.0 + 0.0j, 0.0 + 0.0j
    c = sigma / EPS0_F_PER_M
    s = complex(1.0, -c / omega)
    ds_dw = complex(0.0, c / (omega * omega))
    return s, ds_dw


def _build_structured_2d_grid(
    x_coords: np.ndarray, y_coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic structured 2D triangulation on tensor grid `(x_coords, y_coords)`."""
    nx = x_coords.size - 1
    ny = y_coords.size - 1
    verts = np.empty(((nx + 1) * (ny + 1), 2), dtype=np.float64)
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            verts[iy * (nx + 1) + ix] = [x_coords[ix], y_coords[iy]]
    tris: list[list[int]] = []
    for iy in range(ny):
        for ix in range(nx):
            v00 = iy * (nx + 1) + ix
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            if (ix + iy) % 2 == 0:
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])
            else:
                tris.append([v00, v10, v01])
                tris.append([v10, v11, v01])
    return verts, np.asarray(tris, dtype=np.int64)


def _build_symmetric_2d_grid(
    x_coords: np.ndarray, y_coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build 4-quadrant mirror-symmetric 2D CCW triangulation (`v0 -> v0'`, `v1 <-> v2'`).

    Ensures EVERY 2.5D prism DOF (Whitney edge, gradient edge, triangle bubbles `b6 <-> b7`,
    and vertical DOFs) transforms via an exact signed permutation under both X and Y mirrors
    (`IDEA-83`), unlocking 2x-4x PEC/PMC odd-even symmetry folding with `< 1e-13` exactness.
    """
    nx = x_coords.size - 1
    ny = y_coords.size - 1
    cx = 0.5 * (float(x_coords[0]) + float(x_coords[-1]))
    cy = 0.5 * (float(y_coords[0]) + float(y_coords[-1]))
    verts = np.empty(((nx + 1) * (ny + 1), 2), dtype=np.float64)
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            verts[iy * (nx + 1) + ix] = [x_coords[ix], y_coords[iy]]
    tris: list[list[int]] = []
    for iy in range(ny):
        ym = 0.5 * (float(y_coords[iy]) + float(y_coords[iy + 1]))
        for ix in range(nx):
            xm = 0.5 * (float(x_coords[ix]) + float(x_coords[ix + 1]))
            v00 = iy * (nx + 1) + ix
            v10 = v00 + 1
            v01 = v00 + (nx + 1)
            v11 = v01 + 1
            if xm >= cx and ym >= cy:
                tris.append([v00, v10, v11])
                tris.append([v00, v11, v01])
            elif xm < cx and ym >= cy:
                tris.append([v10, v01, v00])
                tris.append([v10, v11, v01])
            elif xm < cx and ym < cy:
                tris.append([v11, v01, v00])
                tris.append([v11, v00, v10])
            else:
                tris.append([v01, v10, v11])
                tris.append([v01, v00, v10])
    return verts, np.asarray(tris, dtype=np.int64)


def _build_edge_graded_microstrip_x(
    board_width_m: float,
    trace_width_m: float,
    *,
    h_edge_m: float = 50.0e-6,
    grade_ratio: float = 1.8,
) -> np.ndarray:
    """Symmetric geometric X-grid resolving the microstrip trace-edge `r^{-1/2}` singularity."""
    xc = 0.5 * float(board_width_m)
    hw = 0.5 * float(trace_width_m)
    h0 = min(float(h_edge_m), 0.12 * hw, 0.08 * max(xc - hw, 1e-6))
    h0 = max(h0, 5.0e-6)
    q = max(float(grade_ratio), 1.2)

    # Half-domain u in [0, xc] where u = 0 is trace center, u = hw is trace edge, u = xc is wall
    u_in: list[float] = [hw]
    off = 0.0
    step = h0
    while off + step < hw - 0.5 * step:
        off += step
        u_in.append(hw - off)
        step *= q
    u_in.append(0.0)
    u_in = sorted(set(round(v, 12) for v in u_in))
    if len(u_in) >= 2 and (u_in[1] - u_in[0]) < 0.35 * h0 and len(u_in) > 2:
        u_in.pop(1)

    u_out: list[float] = [hw]
    off = 0.0
    step = h0
    span_out = xc - hw
    while off + step < span_out - 0.5 * step:
        off += step
        u_out.append(hw + off)
        step *= q
    u_out.append(xc)
    u_out = sorted(set(round(v, 12) for v in u_out))
    if len(u_out) >= 2 and (u_out[-1] - u_out[-2]) < 0.35 * (step / q) and len(u_out) > 2:
        u_out.pop(-2)

    half_pos = sorted(set(u_in + u_out))
    xs = [xc - u for u in reversed(half_pos[1:])] + [xc + u for u in half_pos]
    return np.asarray(xs, dtype=np.float64)


def _resolve_port_z0_array(
    n_ports: int,
    z0_ohms: float,
    port_z0_ohm: float | Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Resolve scalar or per-port target reference impedances `(n_ports,)` (`> 0` Ohms)."""
    if n_ports <= 0:
        return np.empty(0, dtype=np.float64)
    if port_z0_ohm is None:
        val = float(z0_ohms)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"z0_ohms must be finite and positive, got {z0_ohms}")
        return np.full(n_ports, val, dtype=np.float64)
    arr = np.asarray(port_z0_ohm, dtype=np.float64).ravel()
    if arr.size == 1:
        v0 = float(arr[0])
        if not math.isfinite(v0) or v0 <= 0.0:
            raise ValueError(f"port_z0_ohm must be finite and positive, got {port_z0_ohm}")
        return np.full(n_ports, v0, dtype=np.float64)
    if arr.size != n_ports:
        raise ValueError(
            f"port_z0_ohm length {arr.size} must equal 1 or n_ports={n_ports}"
        )
    if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr <= 0.0)):
        raise ValueError(f"All port_z0_ohm entries must be finite and > 0, got {arr.tolist()}")
    return arr.copy()


class PrismBoardModel:
    """Conforming 2.5D triangular prism EM model with affine CSC blocks & exact ports.

    Supports:
    - Exact upper-triangular CSC assembly (`||A - A^T||_inf == 0.0`);
    - Ruiz equilibration + `c32`/`c64` GMRES-IR direct solve;
    - Real-orthogonal affine rational Krylov sweep (`0 Hz` DC + adaptive GHz anchors);
    - `< 0.2 ms` Complex Poynting power-balance & PML wall-leakage audit;
    - Smooth 2-3 ring buffer deformation + zero-extra-solve complex-symmetric gradient (`T07`);
    - Woodbury low-rank (`k <= 300`) & `faer`/MKL dense Schur hotbox incremental updates (`T08`).
    """

    def __init__(
        self,
        *,
        name: str,
        verts_2d_m: np.ndarray,
        tris: np.ndarray,
        layers: Sequence[PrismLayerSpec],
        copper_planes: Sequence[CopperPlaneSpec],
        pec_walls: Sequence[str],
        port_mode_vectors: Sequence[np.ndarray],
        port_alpha_fn: Any,
        port_dalpha_domega_fn: Any,
        extra_pec_dofs: Sequence[int] = (),
        pml_outer_wall_dofs: Sequence[int] = (),
        lumped_elements: Sequence[LumpedBoardElement] = (),
        z0_ohms: float = 50.0,
        port_z0_ohms: float | Sequence[float] | np.ndarray | None = None,
        port_modal_z0_ohms: float | Sequence[float] | np.ndarray | None = None,
        reference_eps_eff: float = 1.0,
        length_m: float = 0.01,
        snap_meta: dict[str, Any] | None = None,
        raw_assembly: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.verts_2d_m = np.ascontiguousarray(verts_2d_m, dtype=np.float64)
        self.tris = np.ascontiguousarray(tris, dtype=np.int64)
        self.layers = list(layers)
        self.copper_planes = list(copper_planes)
        self.z0_ohms = float(z0_ohms)
        n_p_in = len(port_mode_vectors)
        self.port_z0_ohms = _resolve_port_z0_array(n_p_in, self.z0_ohms, port_z0_ohms)
        if self.port_z0_ohms.size > 0 and np.allclose(self.port_z0_ohms, self.port_z0_ohms[0]):
            self.z0_ohms = float(self.port_z0_ohms[0])
        self.port_modal_z0_ohms = (
            _resolve_port_z0_array(n_p_in, self.z0_ohms, port_modal_z0_ohms)
            if port_modal_z0_ohms is not None
            else self.port_z0_ohms.copy()
        )
        self._stamped_port_z0_ohms = self.port_z0_ohms.copy()
        self.reference_eps_eff = float(reference_eps_eff)
        self.length_m = float(length_m)
        self.snap_meta = dict(snap_meta) if snap_meta is not None else {}

        z_planes = np.array(
            [self.layers[0].z_bot_m] + [ly.z_top_m for ly in self.layers], dtype=np.float64
        )
        layer_pz = np.array([int(ly.p_z) for ly in self.layers], dtype=np.int64)
        self.z_planes_m = z_planes
        self.layer_pz = layer_pz
        self._layer_has_pml = [
            bool(ly.pml_sigma_x > 0.0 or ly.pml_sigma_z > 0.0) for ly in self.layers
        ]

        if raw_assembly is not None:
            raw = raw_assembly
        else:
            cu_idx = [cp.plane_index for cp in self.copper_planes]
            cu_masks = [cp.tri_mask.astype(bool).tolist() for cp in self.copper_planes]
            raw = _helm_core.assemble_prism_2p5d_rs(
                self.verts_2d_m,
                self.tris,
                z_planes,
                layer_pz,
                cu_idx if cu_idx else None,
                cu_masks if cu_masks else None,
                self._layer_has_pml,
            )

        self.n_total_dofs = int(raw["n_vec_dofs"])
        self.n_scalar_dofs = int(raw["n_scalar_dofs"])
        col_ptr_full = np.asarray(raw["col_ptr"], dtype=np.int64)
        row_idx_full = np.asarray(raw["row_idx"], dtype=np.int64)
        self.prism_dofs_full: list[Any] = [
            np.asarray(arr, dtype=np.int32) for arr in raw["prism_dofs"]
        ]

        # Build discrete de Rham G (full vector space -> sliced immediately to free DOFs)
        g_grad_full_csr = sparse.csr_matrix(
            (
                np.asarray(raw["g_data"], dtype=np.float64),
                np.asarray(raw["g_indices"], dtype=np.int64),
                np.asarray(raw["g_indptr"], dtype=np.int64),
            ),
            shape=(self.n_total_dofs, self.n_scalar_dofs),
        )

        # Eliminate Dirichlet PEC DOFs cleanly
        pec_set: set[int] = set(int(d) for d in extra_pec_dofs)
        wall_map = {
            "z_bot": raw["z_bot_dofs"],
            "z_top": raw["z_top_dofs"],
            "x_min": raw["x_min_dofs"],
            "x_max": raw["x_max_dofs"],
            "y_min": raw["y_min_dofs"],
            "y_max": raw["y_max_dofs"],
        }
        for wname in pec_walls:
            if wname in wall_map:
                pec_set.update(int(d) for d in wall_map[wname])

        free_mask = np.ones(self.n_total_dofs, dtype=bool)
        if pec_set:
            free_mask[sorted(pec_set)] = False
        self.free_dofs = np.flatnonzero(free_mask).astype(np.int64)
        self.n_free = int(self.free_dofs.size)
        self.full_to_free = np.full(self.n_total_dofs, -1, dtype=np.int64)
        self.full_to_free[self.free_dofs] = np.arange(self.n_free, dtype=np.int64)

        # Free-space discrete de Rham G & PML outer wall audit DOFs
        self.g_grad_free_csr = g_grad_full_csr[self.free_dofs, :].tocsr()
        del g_grad_full_csr
        self.pml_outer_free_dofs = np.array(
            [
                int(self.full_to_free[d])
                for d in pml_outer_wall_dofs
                if 0 <= int(d) < self.n_total_dofs and self.full_to_free[d] >= 0
            ],
            dtype=np.int64,
        )

        # Precompute 1D upper-CSC -> free-DOF symmetric CSR scatter/gather map ONCE:
        # eliminates 28 temporary (N_total, N_total) CSR matrices & shares (indptr, indices)!
        cols_full = np.repeat(
            np.arange(self.n_total_dofs, dtype=np.int32), np.diff(col_ptr_full)
        )
        rf_u = self.full_to_free[row_idx_full].astype(np.int32)
        cf_u = self.full_to_free[cols_full].astype(np.int32)
        keep_u = np.flatnonzero((rf_u >= 0) & (cf_u >= 0))
        r_keep = rf_u[keep_u]
        c_keep = cf_u[keep_u]
        off_u = r_keep < c_keep
        all_r_f = np.concatenate([r_keep, c_keep[off_u]])
        all_c_f = np.concatenate([c_keep, r_keep[off_u]])
        src_u_f = np.concatenate([keep_u, keep_u[off_u]])
        if all_r_f.size > 0 and self.n_free > 0:
            ord_f = np.lexsort((all_c_f, all_r_f))
            sorted_r_f = np.ascontiguousarray(all_r_f[ord_f], dtype=np.int32)
            shared_indices_f = np.ascontiguousarray(all_c_f[ord_f], dtype=np.int32)
            gather_upper_f = np.ascontiguousarray(src_u_f[ord_f], dtype=np.int64)
            row_counts_f = np.bincount(sorted_r_f, minlength=self.n_free)
            shared_indptr_f = np.empty(self.n_free + 1, dtype=np.int32)
            shared_indptr_f[0] = 0
            np.cumsum(row_counts_f, out=shared_indptr_f[1:])
        else:
            sorted_r_f = np.empty(0, dtype=np.int32)
            shared_indices_f = np.empty(0, dtype=np.int32)
            gather_upper_f = np.empty(0, dtype=np.int64)
            shared_indptr_f = np.zeros(self.n_free + 1, dtype=np.int32)

        def _slice_upper(vals_full: np.ndarray) -> sparse.csr_matrix:
            vf = np.asarray(vals_full, dtype=np.float64)
            if vf.size == 0 or gather_upper_f.size == 0:
                return sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
            vals_g = np.ascontiguousarray(vf[gather_upper_f], dtype=np.float64)
            nz_cnt = int(np.count_nonzero(vals_g))
            if nz_cnt == 0:
                return sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
            if nz_cnt < int(0.85 * vals_g.size):
                nz_m = vals_g != 0.0
                v_nz = np.ascontiguousarray(vals_g[nz_m], dtype=np.float64)
                i_nz = np.ascontiguousarray(shared_indices_f[nz_m], dtype=np.int32)
                rc_nz = np.bincount(sorted_r_f[nz_m], minlength=self.n_free)
                p_nz = np.empty(self.n_free + 1, dtype=np.int32)
                p_nz[0] = 0
                np.cumsum(rc_nz, out=p_nz[1:])
                return sparse.csr_matrix((v_nz, i_nz, p_nz), shape=(self.n_free, self.n_free))
            return sparse.csr_matrix(
                (vals_g, shared_indices_f, shared_indptr_f),
                shape=(self.n_free, self.n_free),
            )

        any_pml = any(self._layer_has_pml)
        raw_kx = raw["k_x_by_layer"]
        raw_ky = raw["k_y_by_layer"]
        raw_kz = raw["k_z_by_layer"]
        raw_mx = raw["m_x_by_layer"]
        raw_my = raw["m_y_by_layer"]
        raw_mz = raw["m_z_by_layer"]
        raw_k_iso = raw.get("k_iso_by_layer", [])
        raw_m_iso = raw.get("m_iso_by_layer", [])

        self.kx_layers: list[sparse.csr_matrix] = []
        self.ky_layers: list[sparse.csr_matrix] = []
        self.kz_layers: list[sparse.csr_matrix] = []
        self.mx_layers: list[sparse.csr_matrix] = []
        self.my_layers: list[sparse.csr_matrix] = []
        self.mz_layers: list[sparse.csr_matrix] = []
        if any_pml:
            for ell in range(len(self.layers)):
                if self._layer_has_pml[ell]:
                    self.kx_layers.append(_slice_upper(raw_kx[ell]))
                    self.ky_layers.append(_slice_upper(raw_ky[ell]))
                    self.kz_layers.append(_slice_upper(raw_kz[ell]))
                    self.mx_layers.append(_slice_upper(raw_mx[ell]))
                    self.my_layers.append(_slice_upper(raw_my[ell]))
                    self.mz_layers.append(_slice_upper(raw_mz[ell]))
                else:
                    empty_f = sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
                    self.kx_layers.append(empty_f)
                    self.ky_layers.append(empty_f)
                    self.kz_layers.append(empty_f)
                    self.mx_layers.append(empty_f)
                    self.my_layers.append(empty_f)
                    self.mz_layers.append(empty_f)

        self.gstc_be = [_slice_upper(v) for v in raw["gstc_b_even"]]
        self.gstc_bo = [_slice_upper(v) for v in raw["gstc_b_odd"]]
        empty_free = sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
        self.gstc_bc = [
            empty_free
            if (
                abs(float(cp.rough_top_radius_m) - float(cp.rough_bot_radius_m)) <= 1e-15
                and abs(float(cp.rough_top_area_ratio) - float(cp.rough_bot_area_ratio)) <= 1e-15
            )
            else _slice_upper(v)
            for cp, v in zip(self.copper_planes, raw["gstc_b_cross"], strict=True)
        ]

        self.port_vecs: list[np.ndarray] = []
        self.port_blocks: list[sparse.csr_matrix] = []
        for p_idx, v_full in enumerate(port_mode_vectors):
            v_f = np.asarray(v_full, dtype=np.float64)
            if v_f.size == self.n_total_dofs:
                v_f = v_f[self.free_dofs]
            z_mod = float(self.port_modal_z0_ohms[p_idx])
            z_ref = float(self._stamped_port_z0_ohms[p_idx])
            if abs(z_mod - z_ref) > 1.0e-12 * max(z_ref, 1.0):
                # Exact Kurokawa power-wave termination scaling in FEM space: terminating port p
                # in Z_ref via v_tilde = sqrt(Z_modal / Z_ref) * v_modal yields S(f) algebraically
                # identical to renormalize_s_matrix_kurokawa(S_modal, Z_modal, Z_ref) while keeping
                # Complex Poynting balance `I - S^H S == X^H R_diss X` & reciprocal adjoints exact!
                v_f = v_f * math.sqrt(z_mod / z_ref)
            self.port_vecs.append(v_f)
            nz = np.flatnonzero(np.abs(v_f) > 0.0)
            if nz.size == 0:
                self.port_blocks.append(
                    sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
                )
            else:
                sub_v = v_f[nz]
                outer = np.outer(sub_v, sub_v)
                rows = np.repeat(nz, nz.size)
                cols = np.tile(nz, nz.size)
                bp = sparse.coo_matrix(
                    (outer.ravel(), (rows, cols)), shape=(self.n_free, self.n_free)
                ).tocsr()
                self.port_blocks.append(bp)

        self.n_ports = len(self.port_vecs)
        self.pec_walls = tuple(pec_walls)
        self.extra_pec_dofs = tuple(int(d) for d in extra_pec_dofs)
        self.port_alpha_fn = port_alpha_fn
        self.port_dalpha_domega_fn = port_dalpha_domega_fn

        self.lumped_elements: list[LumpedBoardElement] = []
        self.lumped_blocks: list[sparse.csr_matrix] = []
        self._lumped_block_kinds: list[str] = []
        lumped_coo_by_kind: dict[
            str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]
        ] = {}
        for le in lumped_elements:
            vf = np.asarray(le.mode_vec, dtype=np.float64)
            if vf.size == self.n_total_dofs:
                vf = vf[self.free_dofs]
            nz_l = np.flatnonzero(np.abs(vf) > 0.0)
            if nz_l.size == 0:
                continue
            kd_u = le.kind.upper()
            val_si = max(float(le.value_si), 1.0e-30)
            self.lumped_elements.append(
                LumpedBoardElement(name=le.name, kind=kd_u, value_si=val_si, mode_vec=vf)
            )
            if kd_u not in ("R", "L", "C"):
                continue
            scale_l = (1.0 / val_si) if kd_u in ("R", "L") else val_si
            sub_l = vf[nz_l]
            outer_l = (scale_l * np.outer(sub_l, sub_l)).ravel()
            rl = np.repeat(nz_l, nz_l.size)
            cl = np.tile(nz_l, nz_l.size)
            bucket = lumped_coo_by_kind.setdefault(kd_u, ([], [], []))
            bucket[0].append(rl)
            bucket[1].append(cl)
            bucket[2].append(outer_l)

        for kd_u in ("R", "L", "C"):
            if kd_u in lumped_coo_by_kind:
                r_cat, c_cat, v_cat = lumped_coo_by_kind[kd_u]
                blk_k = sparse.coo_matrix(
                    (np.concatenate(v_cat), (np.concatenate(r_cat), np.concatenate(c_cat))),
                    shape=(self.n_free, self.n_free),
                ).tocsr()
                blk_k.sum_duplicates()
                self.lumped_blocks.append(blk_k)
                self._lumped_block_kinds.append(kd_u)

        self.affine_blocks: list[sparse.csr_matrix] = []
        self.non_port_mask: list[bool] = []
        self._diel_block_specs: list[tuple[str, int]] = []
        self._mass_block_indices: list[int] = []
        self._m_total_free_cache: sparse.csr_matrix | None = None
        self.block_temps_k: list[float] = []
        self.block_is_radiation: list[bool] = []
        nnz_full = int(row_idx_full.size)

        if not any_pml:
            self.affine_blocks.append(_slice_upper(np.asarray(raw["k_inv_mu"], dtype=np.float64)))
            self.non_port_mask.append(True)
            self._diel_block_specs.append(("k_iso", -1))
            self.block_temps_k.append(290.0)
            self.block_is_radiation.append(False)

            mat_groups: list[tuple[tuple[Any, ...], int, np.ndarray]] = []
            for ell, ly in enumerate(self.layers):
                if ell < len(raw_m_iso) and len(raw_m_iso[ell]) == nnz_full:
                    m_vec = np.asarray(raw_m_iso[ell], dtype=np.float64)
                else:
                    m_vec = (
                        np.asarray(raw_mx[ell], dtype=np.float64)
                        + np.asarray(raw_my[ell], dtype=np.float64)
                        + np.asarray(raw_mz[ell], dtype=np.float64)
                    )
                m_sig = (
                    round(float(ly.eps_r), 12),
                    round(float(ly.tan_delta), 12),
                    id(ly.dispersive) if ly.dispersive is not None else None,
                    round(float(ly.temp_k), 3),
                )
                matched_g = False
                for g_sig, _rep_ell, g_acc in mat_groups:
                    if g_sig == m_sig:
                        g_acc += m_vec
                        matched_g = True
                        break
                if not matched_g:
                    mat_groups.append((m_sig, ell, m_vec.copy()))

            for _g_sig, rep_ell, g_vals in mat_groups:
                self._mass_block_indices.append(len(self.affine_blocks))
                self.affine_blocks.append(_slice_upper(g_vals))
                self.non_port_mask.append(True)
                self._diel_block_specs.append(("m_iso", rep_ell))
                self.block_temps_k.append(float(self.layers[rep_ell].temp_k))
                self.block_is_radiation.append(False)
        else:
            for ell in range(len(self.layers)):
                ly_t = float(self.layers[ell].temp_k)
                if self._layer_has_pml[ell]:
                    base_idx = len(self.affine_blocks)
                    self.affine_blocks.extend(
                        [
                            self.kx_layers[ell],
                            self.ky_layers[ell],
                            self.kz_layers[ell],
                            self.mx_layers[ell],
                            self.my_layers[ell],
                            self.mz_layers[ell],
                        ]
                    )
                    self._mass_block_indices.extend([base_idx + 3, base_idx + 4, base_idx + 5])
                    self.non_port_mask.extend([True] * 6)
                    self._diel_block_specs.append(("pml", ell))
                    self.block_temps_k.extend([ly_t] * 6)
                    self.block_is_radiation.extend([True] * 6)
                else:
                    if ell < len(raw_k_iso) and len(raw_k_iso[ell]) == nnz_full:
                        k_iso = _slice_upper(raw_k_iso[ell])
                    else:
                        k_iso = _slice_upper(
                            np.asarray(raw_kx[ell], dtype=np.float64)
                            + np.asarray(raw_ky[ell], dtype=np.float64)
                            + np.asarray(raw_kz[ell], dtype=np.float64)
                        )
                    if ell < len(raw_m_iso) and len(raw_m_iso[ell]) == nnz_full:
                        m_iso = _slice_upper(raw_m_iso[ell])
                    else:
                        m_iso = _slice_upper(
                            np.asarray(raw_mx[ell], dtype=np.float64)
                            + np.asarray(raw_my[ell], dtype=np.float64)
                            + np.asarray(raw_mz[ell], dtype=np.float64)
                        )
                    self._mass_block_indices.append(len(self.affine_blocks) + 1)
                    self.affine_blocks.extend([k_iso, m_iso])
                    self.non_port_mask.extend([True, True])
                    self._diel_block_specs.append(("k_iso", ell))
                    self._diel_block_specs.append(("m_iso", ell))
                    self.block_temps_k.extend([ly_t, ly_t])
                    self.block_is_radiation.extend([False, False])

        self._copper_has_cross: list[bool] = []
        for c_idx, cp in enumerate(self.copper_planes):
            has_cross = not (
                abs(float(cp.rough_top_radius_m) - float(cp.rough_bot_radius_m)) <= 1e-15
                and abs(float(cp.rough_top_area_ratio) - float(cp.rough_bot_area_ratio)) <= 1e-15
            )
            self._copper_has_cross.append(has_cross)
            cp_t = float(cp.temp_k)
            if has_cross:
                self.affine_blocks.extend(
                    [self.gstc_be[c_idx], self.gstc_bo[c_idx], self.gstc_bc[c_idx]]
                )
                self.non_port_mask.extend([True, True, True])
                self.block_temps_k.extend([cp_t, cp_t, cp_t])
                self.block_is_radiation.extend([False, False, False])
            else:
                self.affine_blocks.extend([self.gstc_be[c_idx], self.gstc_bo[c_idx]])
                self.non_port_mask.extend([True, True])
                self.block_temps_k.extend([cp_t, cp_t])
                self.block_is_radiation.extend([False, False])

        for l_idx in range(len(self.lumped_blocks)):
            self.affine_blocks.append(self.lumped_blocks[l_idx])
            self.non_port_mask.append(True)
            l_temp = (
                float(lumped_elements[l_idx].temp_k)
                if l_idx < len(lumped_elements)
                else 290.0
            )
            self.block_temps_k.append(l_temp)
            self.block_is_radiation.append(False)

        self._port_group_rep_indices: list[int] = []
        can_merge_ports = self.n_ports > 1 and any(bp.nnz > 0 for bp in self.port_blocks)
        if can_merge_ports:
            a_p1 = self.port_alpha_fn(1.0e9)
            a_p2 = self.port_alpha_fn(5.3e9)
            p_groups: list[tuple[tuple[float, float, float, float], int, sparse.csr_matrix]] = []
            for p_idx in range(self.n_ports):
                c1 = complex(a_p1[p_idx])
                c2 = complex(a_p2[p_idx])
                psig = (
                    round(c1.real, 12),
                    round(c1.imag, 12),
                    round(c2.real, 12),
                    round(c2.imag, 12),
                )
                merged_p = False
                for idx_g, (gsig, rep_p, gmat) in enumerate(p_groups):
                    if gsig == psig:
                        p_groups[idx_g] = (gsig, rep_p, (gmat + self.port_blocks[p_idx]).tocsr())
                        merged_p = True
                        break
                if not merged_p:
                    p_groups.append((psig, p_idx, self.port_blocks[p_idx]))
            for _gsig, rep_p, gmat in p_groups:
                self.affine_blocks.append(gmat)
                self.non_port_mask.append(False)
                self._port_group_rep_indices.append(rep_p)
                self.block_temps_k.append(290.0)
                self.block_is_radiation.append(False)
        else:
            for p_idx in range(self.n_ports):
                self.affine_blocks.append(self.port_blocks[p_idx])
                self.non_port_mask.append(False)
                self._port_group_rep_indices.append(p_idx)
                self.block_temps_k.append(290.0)
                self.block_is_radiation.append(False)

        _keep_raw_keys = (
            "n_vec_dofs",
            "n_scalar_dofs",
            "n_2d_verts",
            "n_2d_edges",
            "n_2d_tris",
            "n_layers",
            "edges_2d",
            "plane_bot_edge_dofs",
            "plane_top_edge_dofs",
            "plane_bot_tri_dofs",
            "plane_top_tri_dofs",
            "layer_h_mid_edge_dofs",
            "layer_h_mid_tri_dofs",
            "layer_vert_dofs",
        )
        self.raw = {k: raw[k] for k in _keep_raw_keys if k in raw}
        if raw_assembly is not None:
            keep_set = set(_keep_raw_keys)
            for k_drop in [k for k in list(raw_assembly.keys()) if k not in keep_set]:
                del raw_assembly[k_drop]

    @property
    def m_total_free_csr(self) -> sparse.csr_matrix:
        """Lazily assemble unweighted free-DOF dielectric mass matrix `M_total` (only for DC)."""
        if self._m_total_free_cache is None:
            acc = sparse.csr_matrix((self.n_free, self.n_free), dtype=np.float64)
            for idx_m in self._mass_block_indices:
                acc = acc + self.affine_blocks[idx_m]
            self._m_total_free_cache = acc.tocsr()
        return self._m_total_free_cache

    def eval_affine_coeffs(self, freq_hz: float | complex) -> tuple[np.ndarray, np.ndarray]:
        """Return `(c_vec, dc_domega_vec)` for every block in `self.affine_blocks`."""
        is_complex_f = isinstance(freq_hz, complex) and freq_hz.imag != 0.0
        f_re = float(freq_hz.real) if isinstance(freq_hz, complex) else float(freq_hz)
        omega = 2.0 * math.pi * (complex(freq_hz) if is_complex_f else f_re)
        k0_hat = omega * L0_METERS / C0_M_PER_S
        dk0_dw = L0_METERS / C0_M_PER_S
        k0_sq = k0_hat * k0_hat
        dk0sq_dw = 2.0 * k0_hat * dk0_dw

        c_list: list[complex] = []
        dc_list: list[complex] = []

        for kind_d, ell_idx in self._diel_block_specs:
            if kind_d == "k_iso":
                c_list.append(1.0 + 0.0j)
                dc_list.append(0.0 + 0.0j)
            elif kind_d == "m_iso":
                eps_c, deps_dw = _eval_layer_eps_and_deriv(self.layers[ell_idx], f_re)
                c_list.append(-k0_sq * eps_c)
                dc_list.append(-(dk0sq_dw * eps_c + k0_sq * deps_dw))
            else:
                ly = self.layers[ell_idx]
                eps_c, deps_dw = _eval_layer_eps_and_deriv(ly, f_re)
                om_f = float(omega.real) if isinstance(omega, complex) else float(omega)
                sx, dsx = _pml_stretch_and_deriv(ly.pml_sigma_x, om_f)
                sy, dsy = 1.0 + 0.0j, 0.0 + 0.0j
                sz, dsz = _pml_stretch_and_deriv(ly.pml_sigma_z, om_f)
                lx = sy * sz / sx
                dlx = (dsy * sz + sy * dsz) / sx - sy * sz * dsx / (sx * sx)
                ly_t = sx * sz / sy
                dly = (dsx * sz + sx * dsz) / sy - sx * sz * dsy / (sy * sy)
                lz = sx * sy / sz
                dlz = (dsx * sy + sx * dsy) / sz - sx * sy * dsz / (sz * sz)

                inv_lx = 1.0 / lx
                dinv_lx = -dlx / (lx * lx)
                inv_ly = 1.0 / ly_t
                dinv_ly = -dly / (ly_t * ly_t)
                inv_lz = 1.0 / lz
                dinv_lz = -dlz / (lz * lz)

                c_list.extend(
                    [
                        inv_lx,
                        inv_ly,
                        inv_lz,
                        -k0_sq * eps_c * lx,
                        -k0_sq * eps_c * ly_t,
                        -k0_sq * eps_c * lz,
                    ]
                )
                dc_list.extend(
                    [
                        dinv_lx,
                        dinv_ly,
                        dinv_lz,
                        -(dk0sq_dw * eps_c * lx + k0_sq * (deps_dw * lx + eps_c * dlx)),
                        -(dk0sq_dw * eps_c * ly_t + k0_sq * (deps_dw * ly_t + eps_c * dly)),
                        -(dk0sq_dw * eps_c * lz + k0_sq * (deps_dw * lz + eps_c * dlz)),
                    ]
                )

        f_arr = np.array([max(f_re, 0.0)], dtype=np.float64)
        for c_idx, cp in enumerate(self.copper_planes):
            g = _helm_core.eval_dual_sided_gstc_weights_rs(
                f_arr,
                cp.thickness_m,
                cp.sigma_s_per_m,
                L0_METERS,
                cp.rough_top_radius_m,
                cp.rough_top_area_ratio,
                cp.rough_bot_radius_m,
                cp.rough_bot_area_ratio,
            )
            we_c = complex(g["w_even_re"][0], g["w_even_im"][0])
            wo_c = complex(g["w_odd_re"][0], g["w_odd_im"][0])
            dwe_c = complex(g["dw_even_domega_re"][0], g["dw_even_domega_im"][0])
            dwo_c = complex(g["dw_odd_domega_re"][0], g["dw_odd_domega_im"][0])
            if is_complex_f:
                d_om = complex(0.0, 2.0 * math.pi * float(complex(freq_hz).imag))
                we_c = we_c + d_om * dwe_c
                wo_c = wo_c + d_om * dwo_c
            if self._copper_has_cross[c_idx]:
                wc_c = complex(g["w_cross_re"][0], g["w_cross_im"][0])
                dwc_c = complex(g["dw_cross_domega_re"][0], g["dw_cross_domega_im"][0])
                if is_complex_f:
                    wc_c = wc_c + complex(0.0, 2.0 * math.pi * float(complex(freq_hz).imag)) * dwc_c
                c_list.extend([we_c, wo_c, wc_c])
                dc_list.extend([dwe_c, dwo_c, dwc_c])
            else:
                c_list.extend([we_c, wo_c])
                dc_list.extend([dwe_c, dwo_c])

        for kd_u in self._lumped_block_kinds:
            if kd_u == "R":
                c_le = 1j * omega * MU0_H_PER_M * L0_METERS
                dc_le = complex(0.0, MU0_H_PER_M * L0_METERS)
            elif kd_u == "L":
                c_le = complex(MU0_H_PER_M * L0_METERS, 0.0)
                dc_le = 0.0 + 0.0j
            elif kd_u == "C":
                c_le = -(omega * omega) * MU0_H_PER_M * L0_METERS
                dc_le = -2.0 * omega * MU0_H_PER_M * L0_METERS
            else:
                c_le, dc_le = 0.0 + 0.0j, 0.0 + 0.0j
            c_list.append(complex(c_le))
            dc_list.append(complex(dc_le))

        alphas = self.port_alpha_fn(f_re)
        dalphas = self.port_dalpha_domega_fn(f_re)
        for rep_p in self._port_group_rep_indices:
            ap = complex(alphas[rep_p])
            dap = complex(dalphas[rep_p])
            if is_complex_f:
                ap = ap + complex(0.0, 2.0 * math.pi * float(complex(freq_hz).imag)) * dap
            c_list.append(1j * ap)
            dc_list.append(1j * dap)

        return np.asarray(c_list, dtype=np.complex128), np.asarray(dc_list, dtype=np.complex128)

    def assemble_at(self, freq_hz: float) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
        """Assemble exact complex-symmetric `A(f)` and `dA/domega(f)` on free DOFs."""
        c_vec, dc_vec = self.eval_affine_coeffs(freq_hz)
        a_mat = sparse.csr_matrix((self.n_free, self.n_free), dtype=np.complex128)
        da_mat = sparse.csr_matrix((self.n_free, self.n_free), dtype=np.complex128)
        for q, blk in enumerate(self.affine_blocks):
            cq = complex(c_vec[q])
            if cq != 0.0:
                a_mat = a_mat + cq * blk
            dcq = complex(dc_vec[q])
            if dcq != 0.0:
                da_mat = da_mat + dcq * blk
        return a_mat.tocsr(), da_mat.tocsr()

    def port_amp_at(self, freq_hz: float) -> np.ndarray:
        """Return complex port excitation amplitudes `2j * sqrt(alpha_p)` of shape `(n_ports,)`."""
        alphas = self.port_alpha_fn(freq_hz)
        amps = np.empty(self.n_ports, dtype=np.complex128)
        for p_idx in range(self.n_ports):
            amps[p_idx] = 2.0j * math.sqrt(max(float(np.real(alphas[p_idx])), 1.0e-30))
        return amps

    @property
    def port_mode_mat(self) -> np.ndarray:
        """Column-stacked free-DOF real port mode matrix `(n_free, n_ports)`."""
        if not self.port_vecs:
            return np.zeros((self.n_free, 0), dtype=np.float64)
        return np.column_stack(self.port_vecs).astype(np.float64, copy=False)

    def port_rhs_at(self, freq_hz: float) -> np.ndarray:
        """Assemble port excitation matrix `B(f) = 2 j * [sqrt(alpha_p) * v_p]` (`n_free x P`)."""
        amps = self.port_amp_at(freq_hz)
        if self.n_ports == 0:
            return np.zeros((self.n_free, 0), dtype=np.complex128)
        return self.port_mode_mat * amps[np.newaxis, :]

    def eval_affine_coeffs_complex_s(
        self, freq_hz: float, alpha_rad_s: float = 0.0
    ) -> np.ndarray:
        """Evaluate affine coefficients at complex frequency `s = j*omega + alpha` (`ABS-008`).

        Strictly used ONLY on the compact reduced affine model `A_hat(s)` during early homotopy
        optimization iterations; `alpha_rad_s == 0.0` reproduces exact real-axis physics.
        """
        alpha = float(alpha_rad_s)
        if alpha == 0.0:
            return self.eval_affine_coeffs(freq_hz)[0]
        f_complex = complex(float(freq_hz), -alpha / (2.0 * math.pi))
        return self.eval_affine_coeffs(f_complex)[0]

    def _copper_port_connectivity(self) -> tuple[bool, list[tuple[CopperPlaneSpec, float]]]:
        """Inspect actual 2D copper-plane triangle connectivity between Port 0 and Port 1."""
        if self.n_ports != 2 or not self.copper_planes:
            return False, []
        n_tris = int(self.tris.shape[0])
        n_layers = len(self.layers)
        if n_tris == 0 or n_layers == 0:
            return False, []

        # Map each port's free-DOF mode vector onto 2D triangles via owning prism DOFs
        port_tri_weights = np.zeros((2, n_tris), dtype=np.float64)
        for p_idx in range(2):
            v_full = np.zeros(self.n_total_dofs, dtype=np.float64)
            v_full[self.free_dofs] = np.abs(self.port_vecs[p_idx])
            for ell in range(n_layers):
                base_p = ell * n_tris
                for ti in range(n_tris):
                    dofs = self.prism_dofs_full[base_p + ti]
                    if len(dofs) > 0:
                        w_max = float(np.max(v_full[dofs]))
                        if w_max > port_tri_weights[p_idx, ti]:
                            port_tri_weights[p_idx, ti] = w_max

        # Precompute 2D triangle areas for effective trace width w_eff = Area / L
        p0 = self.verts_2d_m[self.tris[:, 0]]
        p1 = self.verts_2d_m[self.tris[:, 1]]
        p2 = self.verts_2d_m[self.tris[:, 2]]
        tri_areas = 0.5 * np.abs(
            (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
            - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
        )

        # Build edge-sharing adjacency among 2D triangles once
        edge_owners: dict[tuple[int, int], list[int]] = {}
        for ti in range(n_tris):
            a, b, c = int(self.tris[ti, 0]), int(self.tris[ti, 1]), int(self.tris[ti, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_owners.setdefault(key, []).append(ti)

        connected_planes: list[tuple[CopperPlaneSpec, float]] = []
        for cp in self.copper_planes:
            cu_mask = np.asarray(cp.tri_mask, dtype=bool)
            if cu_mask.shape[0] != n_tris or not bool(np.any(cu_mask)):
                continue
            cu_ids = np.flatnonzero(cu_mask)
            w0_cu = port_tri_weights[0, cu_ids]
            w1_cu = port_tri_weights[1, cu_ids]
            max_w0 = float(np.max(w0_cu)) if w0_cu.size > 0 else 0.0
            max_w1 = float(np.max(w1_cu)) if w1_cu.size > 0 else 0.0
            if max_w0 <= 1.0e-14 or max_w1 <= 1.0e-14:
                continue

            # Select strongly excited copper triangles at each port (excluding weak gap fringing)
            seeds_0 = {
                int(cu_ids[i]) for i in range(cu_ids.size) if float(w0_cu[i]) >= 0.45 * max_w0
            }
            targets_1 = {
                int(cu_ids[i]) for i in range(cu_ids.size) if float(w1_cu[i]) >= 0.45 * max_w1
            }

            # BFS over edge-adjacent copper triangles on this plane
            visited: set[int] = set(seeds_0)
            queue: list[int] = list(seeds_0)
            reached = bool(visited & targets_1)
            while queue:
                cur = queue.pop()
                a, b, c = int(self.tris[cur, 0]), int(self.tris[cur, 1]), int(self.tris[cur, 2])
                for u, v in ((a, b), (b, c), (c, a)):
                    key = (u, v) if u < v else (v, u)
                    for nb in edge_owners.get(key, ()):
                        if nb not in visited and bool(cu_mask[nb]):
                            visited.add(nb)
                            queue.append(nb)
                            if nb in targets_1:
                                reached = True
            if reached:
                conn_area = float(np.sum(tri_areas[list(visited)]))
                w_eff = max(conn_area / max(self.length_m, 1.0e-9), 1.0e-6)
                connected_planes.append((cp, w_eff))
        return len(connected_planes) > 0, connected_planes

    def dc_s_matrix(self) -> np.ndarray:
        """Exact `0 Hz` DC limit scattering matrix in the `self.port_z0_ohms` Kurokawa basis."""
        if self.n_ports == 2 and self.copper_planes:
            z1 = float(self.port_z0_ohms[0])
            z2 = float(self.port_z0_ohms[1])
            is_conn, conn_planes = self._copper_port_connectivity()
            if not is_conn:
                # Disconnected copper traces (e.g., coupled-line filter): DC open S = +I
                return np.eye(2, dtype=np.complex128)
            g_dc_total = 0.0
            for cp, w_eff in conn_planes:
                r_sheet = 1.0 / (
                    max(float(cp.sigma_s_per_m), 1.0) * max(float(cp.thickness_m), 1.0e-9)
                )
                r_dc_plane = r_sheet * (self.length_m / max(w_eff, 1.0e-6))
                g_dc_total += 1.0 / max(r_dc_plane, 1.0e-18)
            r_dc = 1.0 / max(g_dc_total, 1.0e-18)
            denom = z1 + z2 + r_dc
            s11 = (r_dc + z2 - z1) / denom
            s22 = (r_dc + z1 - z2) / denom
            s21 = (2.0 * math.sqrt(z1 * z2)) / denom
            return np.array([[s11, s21], [s21, s22]], dtype=np.complex128)
        if self.n_ports == 2:
            # Enclosed hollow waveguide is below cutoff at DC -> S = -I (PEC short).
            # Open-sidewall TEM parallel-plate/stripline conducts DC -> ideal through.
            pec_set = set(self.pec_walls)
            if {"x_min", "x_max", "z_bot", "z_top"}.issubset(pec_set):
                return -np.eye(2, dtype=np.complex128)
            z1 = float(self.port_z0_ohms[0])
            z2 = float(self.port_z0_ohms[1])
            denom = z1 + z2
            s11_0 = (z2 - z1) / denom
            s22_0 = (z1 - z2) / denom
            s21_0 = (2.0 * math.sqrt(z1 * z2)) / denom
            return np.array([[s11_0, s21_0], [s21_0, s22_0]], dtype=np.complex128)
        return np.eye(self.n_ports, dtype=np.complex128)

    def postprocess_s(
        self,
        freq_hz: float,
        x_sol: np.ndarray,
        *,
        target_port_z0_ohms: float | Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Extract exact scattering matrix in `port_z0_ohms` (or `target_port_z0_ohms`)."""
        alphas = self.port_alpha_fn(freq_hz)
        s = np.zeros((self.n_ports, self.n_ports), dtype=np.complex128)
        for q in range(self.n_ports):
            sq_a = math.sqrt(max(float(np.real(alphas[q])), 1.0e-30))
            vq = self.port_vecs[q]
            for p in range(self.n_ports):
                # Strictly unconjugated transpose v_q^T x_p (real v_q, complex x_p)
                s[q, p] = sq_a * complex(np.sum(vq * x_sol[:, p]))
            s[q, q] -= 1.0
        z_tgt = (
            _resolve_port_z0_array(self.n_ports, self.z0_ohms, target_port_z0_ohms)
            if target_port_z0_ohms is not None
            else self.port_z0_ohms
        )
        if z_tgt.size > 0 and not np.allclose(
            z_tgt, self._stamped_port_z0_ohms, rtol=1.0e-12, atol=1.0e-12
        ):
            from rfauto_helm.fem.mesh_solver_3d import renormalize_s_matrix_kurokawa

            s = renormalize_s_matrix_kurokawa(
                s,
                self._stamped_port_z0_ohms.astype(np.complex128),
                z_tgt.astype(np.complex128),
            )
        return s

    def solve_direct_ruiz(
        self,
        freq_hz: float,
        *,
        precision: str = "c32_gmres_ir",
        num_ruiz_iters: int = 8,
        tol_backward: float = 1.0e-10,
        max_gmres_iters: int = 10,
        backend: str = "auto",
    ) -> dict[str, Any]:
        """Solve single frequency via upper-CSC Ruiz equilibration (`mkl_pardiso` or `faer`)."""
        if backend not in ("auto", "mkl_pardiso", "faer_sparse"):
            raise ValueError(
                f"Unsupported board backend {backend!r}; expected 'auto', 'mkl_pardiso', "
                "or 'faer_sparse'"
            )
        a_mat, da_mat = self.assemble_at(freq_hz)
        b_mat = self.port_rhs_at(freq_hz)
        cp, ri, vals = _full_sym_csr_to_upper_csc(a_mat)
        if backend == "mkl_pardiso":
            mkl_p = get_mkl_rt_path()
            if not (mkl_p and _helm_core.has_pardiso_64(mkl_p)):
                raise RuntimeError(
                    "Requested backend 'mkl_pardiso' is not available in this environment."
                )
            pool = _MklSymPoolAdapter(
                mkl_p,
                int(self.n_free),
                cp,
                ri,
                precision="c64_direct" if precision == "c64_direct" else "c32_gmres_ir",
                num_ruiz_iters=int(num_ruiz_iters),
                maxfct=4,
            )
            try:
                pool.factorize_anchor(
                    np.ascontiguousarray(vals.real, dtype=np.float64),
                    np.ascontiguousarray(vals.imag, dtype=np.float64),
                )
                res = pool.solve_rhs(
                    np.ascontiguousarray(b_mat.real, dtype=np.float64),
                    np.ascontiguousarray(b_mat.imag, dtype=np.float64),
                )
            finally:
                pool.clear()
            x = np.asarray(res["x_re"], dtype=np.float64) + 1j * np.asarray(
                res["x_im"], dtype=np.float64
            )
            s = self.postprocess_s(freq_hz, x)
            return {
                "x": x,
                "s": s,
                "a_mat": a_mat,
                "da_mat": da_mat,
                "b_mat": b_mat,
                "ruiz_max_row_norm": float(res.get("max_row_norm_after", 1.0)),
                "ruiz_min_row_norm": float(res.get("min_row_norm_after", 1.0)),
                "gmres_ir_steps": int(res.get("gmres_ir_steps", 0)),
                "rel_backward_error_inf": float(res.get("rel_backward_error_inf", 0.0)),
                "backend": "mkl_pardiso_mtype6",
                "precision": str(res.get("precision", precision)),
            }
        res = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
            self.n_free,
            cp,
            ri,
            np.ascontiguousarray(vals.real, dtype=np.float64),
            np.ascontiguousarray(vals.imag, dtype=np.float64),
            np.ascontiguousarray(b_mat.real, dtype=np.float64),
            np.ascontiguousarray(b_mat.imag, dtype=np.float64),
            precision,
            num_ruiz_iters,
            tol_backward,
            max_gmres_iters,
        )
        x = np.asarray(res["x_re"], dtype=np.float64) + 1j * np.asarray(
            res["x_im"], dtype=np.float64
        )
        s = self.postprocess_s(freq_hz, x)
        return {
            "x": x,
            "s": s,
            "a_mat": a_mat,
            "da_mat": da_mat,
            "b_mat": b_mat,
            "ruiz_max_row_norm": float(res["max_row_norm_after"]),
            "ruiz_min_row_norm": float(res["min_row_norm_after"]),
            "gmres_ir_steps": int(res["gmres_ir_steps"]),
            "rel_backward_error_inf": float(res["rel_backward_error_inf"]),
            "backend": str(res["backend"]),
            "precision": str(res["precision"]),
        }

    def pml_wall_leakage(self, x_sol: np.ndarray) -> float:
        """Compute outer PML wall field leakage ratio `||x_wall||_2 / ||x_all||_2`."""
        if self.pml_outer_free_dofs.size == 0:
            return 0.0
        total_norm = float(np.linalg.norm(x_sol))
        if total_norm <= 1.0e-30:
            return 0.0
        wall_norm = float(np.linalg.norm(x_sol[self.pml_outer_free_dofs, :]))
        return wall_norm / total_norm

    def detect_mirror_symmetries(
        self,
        *,
        axes: tuple[int, ...] = (0, 1),
        tol: float = 1.0e-9,
        check_freq_hz: float = 5.0e9,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Detect algebraically verified X/Y mirror signed DOF permutations (`IDEA-83`).

        Verifies both exact geometric mirror correspondence (`v0 -> v0'`, `v1 <-> v2'`) and
        exact algebraic commutation `||S A(f) S^T - A(f)||_F / ||A(f)||_F < 1e-11`.
        """
        raw = self.raw
        if "plane_bot_tri_dofs" not in raw or "layer_h_mid_edge_dofs" not in raw:
            return [], []

        verts = self.verts_2d_m
        tris = self.tris
        cached_sym = getattr(self, "_sym_cache", None)
        if cached_sym is not None:
            return cached_sym
        if "plane_bot_edge_dofs" not in raw:
            return [], []
        edges = np.asarray(raw["edges_2d"], dtype=np.int64)
        n_v = int(verts.shape[0])
        n_e = int(edges.shape[0])
        n_t = int(tris.shape[0])
        n_layers = len(self.layers)
        if n_v == 0 or n_e == 0 or n_t == 0:
            return [], []

        pbe = raw["plane_bot_edge_dofs"]
        pte = raw["plane_top_edge_dofs"]
        pbt = raw["plane_bot_tri_dofs"]
        ptt = raw["plane_top_tri_dofs"]
        lme = raw["layer_h_mid_edge_dofs"]
        lmt = raw["layer_h_mid_tri_dofs"]
        lvd = raw["layer_vert_dofs"]

        span = max(
            float(np.max(verts[:, 0]) - np.min(verts[:, 0])),
            float(np.max(verts[:, 1]) - np.min(verts[:, 1])),
            1.0e-6,
        )
        inv_tol = 1.0 / max(tol * span, 1.0e-12)
        v_lookup: dict[tuple[int, int], int] = {
            (int(round(verts[i, 0] * inv_tol)), int(round(verts[i, 1] * inv_tol))): i
            for i in range(n_v)
        }
        e_lookup: dict[tuple[int, int], int] = {}
        for eid in range(n_e):
            u, v = int(edges[eid, 0]), int(edges[eid, 1])
            e_lookup[(u, v) if u < v else (v, u)] = eid
        t_lookup: dict[tuple[int, int, int], int] = {}
        for tid in range(n_t):
            a, b, c = int(tris[tid, 0]), int(tris[tid, 1]), int(tris[tid, 2])
            sk = tuple(sorted((a, b, c)))
            t_lookup[(sk[0], sk[1], sk[2])] = tid

        c_sym, _ = self.eval_affine_coeffs(check_freq_hz)
        w_sym = np.asarray(c_sym.real + 0.713 * c_sym.imag, dtype=np.float64)
        a_chk = float(w_sym[0]) * self.affine_blocks[0]
        for q_i, b_q in enumerate(self.affine_blocks[1:], start=1):
            wq = float(w_sym[q_i])
            if b_q.nnz > 0 and wq != 0.0:
                a_chk = a_chk + wq * b_q
        a_chk = a_chk.tocsr()
        a_norm = max(float(sparse.linalg.norm(a_chk)), 1.0e-30)

        valid_perms: list[np.ndarray] = []
        valid_signs: list[np.ndarray] = []

        for ax in axes:
            if ax not in (0, 1):
                continue
            c_ax = 0.5 * (float(np.min(verts[:, ax])) + float(np.max(verts[:, ax])))
            v_mir = np.full(n_v, -1, dtype=np.int64)
            ok = True
            for i in range(n_v):
                mx = 2.0 * c_ax - verts[i, 0] if ax == 0 else verts[i, 0]
                my = 2.0 * c_ax - verts[i, 1] if ax == 1 else verts[i, 1]
                key = (int(round(mx * inv_tol)), int(round(my * inv_tol)))
                j = v_lookup.get(key)
                if j is None:
                    ok = False
                    break
                v_mir[i] = j
            if not ok:
                continue

            e_mir = np.full(n_e, -1, dtype=np.int64)
            e_sgn = np.ones(n_e, dtype=np.float64)
            for eid in range(n_e):
                mu, mv = int(v_mir[edges[eid, 0]]), int(v_mir[edges[eid, 1]])
                me = e_lookup.get((mu, mv) if mu < mv else (mv, mu))
                if me is None:
                    ok = False
                    break
                e_mir[eid] = me
                e_sgn[eid] = (
                    1.0 if (mu == int(edges[me, 0]) and mv == int(edges[me, 1])) else -1.0
                )
            if not ok:
                continue

            t_mir = np.full(n_t, -1, dtype=np.int64)
            for tid in range(n_t):
                m0, m1, m2 = (
                    int(v_mir[tris[tid, 0]]),
                    int(v_mir[tris[tid, 1]]),
                    int(v_mir[tris[tid, 2]]),
                )
                sk = tuple(sorted((m0, m1, m2)))
                mt = t_lookup.get((sk[0], sk[1], sk[2]))
                if mt is None:
                    ok = False
                    break
                # Exact bubble permutation requires v0 -> v0' and (v1, v2) -> (v2', v1')!
                if not (
                    m0 == int(tris[mt, 0])
                    and m1 == int(tris[mt, 2])
                    and m2 == int(tris[mt, 1])
                ):
                    ok = False
                    break
                t_mir[tid] = mt
            if not ok:
                continue

            perm_full = np.full(self.n_total_dofs, -1, dtype=np.int64)
            sign_full = np.ones(self.n_total_dofs, dtype=np.float64)

            def _bind_vec(
                src_arr: np.ndarray,
                dst_arr: np.ndarray,
                sgn_arr: np.ndarray | float,
                _pf: np.ndarray = perm_full,
                _sf: np.ndarray = sign_full,
            ) -> bool:
                src_i = np.asarray(src_arr, dtype=np.int64)
                dst_i = np.asarray(dst_arr, dtype=np.int64)
                if isinstance(sgn_arr, (int, float)):
                    sgn_v = np.full(src_i.size, float(sgn_arr), dtype=np.float64)
                else:
                    sgn_v = np.asarray(sgn_arr, dtype=np.float64)
                prev = _pf[src_i]
                clash = (prev >= 0) & ((prev != dst_i) | (np.abs(_sf[src_i] - sgn_v) > 1e-12))
                if bool(np.any(clash)):
                    return False
                _pf[src_i] = dst_i
                _sf[src_i] = sgn_v
                return True

            vi_all = np.arange(n_v, dtype=np.int64)
            ei_all = np.arange(n_e, dtype=np.int64)
            for k in range(n_layers + 1):
                pbe_k = np.asarray(pbe[k], dtype=np.int64)
                pte_k = np.asarray(pte[k], dtype=np.int64)
                pbt_k = np.asarray(pbt[k], dtype=np.int64)
                ptt_k = np.asarray(ptt[k], dtype=np.int64)
                if not (
                    _bind_vec(pbe_k[:, 0], pbe_k[e_mir, 0], e_sgn)
                    and _bind_vec(pbe_k[:, 1], pbe_k[e_mir, 1], 1.0)
                    and _bind_vec(pte_k[:, 0], pte_k[e_mir, 0], e_sgn)
                    and _bind_vec(pte_k[:, 1], pte_k[e_mir, 1], 1.0)
                    and _bind_vec(pbt_k[:, 0], pbt_k[t_mir, 1], 1.0)
                    and _bind_vec(pbt_k[:, 1], pbt_k[t_mir, 0], 1.0)
                    and _bind_vec(ptt_k[:, 0], ptt_k[t_mir, 1], 1.0)
                    and _bind_vec(ptt_k[:, 1], ptt_k[t_mir, 0], 1.0)
                ):
                    ok = False
                    break
            if not ok:
                continue

            for ell in range(n_layers):
                me_arr = lme[ell]
                mt_arr = lmt[ell]
                if me_arr is not None:
                    me_i = np.asarray(me_arr, dtype=np.int64)
                    if not (
                        _bind_vec(me_i[:, 0], me_i[e_mir, 0], e_sgn)
                        and _bind_vec(me_i[:, 1], me_i[e_mir, 1], 1.0)
                    ):
                        ok = False
                        break
                if mt_arr is not None:
                    mt_i = np.asarray(mt_arr, dtype=np.int64)
                    if not (
                        _bind_vec(mt_i[:, 0], mt_i[t_mir, 1], 1.0)
                        and _bind_vec(mt_i[:, 1], mt_i[t_mir, 0], 1.0)
                    ):
                        ok = False
                        break
                for vd in lvd[ell]:
                    vd_i = np.asarray(vd, dtype=np.int64)
                    if not (
                        _bind_vec(vd_i[vi_all], vd_i[v_mir], 1.0)
                        and _bind_vec(vd_i[n_v + ei_all], vd_i[n_v + e_mir], 1.0)
                    ):
                        ok = False
                        break
                if not ok:
                    break

            if not ok or bool(np.any(perm_full < 0)):
                continue

            # Project onto free DOFs (must map free -> free!)
            dst_full = perm_full[self.free_dofs]
            perm_f = self.full_to_free[dst_full]
            if bool(np.any(perm_f < 0)):
                continue
            sign_f = sign_full[self.free_dofs]
            # Verify involution S^2 == I
            if not (
                np.array_equal(perm_f[perm_f], np.arange(self.n_free, dtype=np.int64))
                and float(np.max(np.abs(sign_f * sign_f[perm_f] - 1.0))) < 1e-12
            ):
                continue

            # Algebraic exactness gate: ||S A S^T - A||_F == ||S A - A S||_F (since S^2=I, S=S^T)
            s_mat = sparse.csr_matrix(
                (sign_f, (np.arange(self.n_free, dtype=np.int64), perm_f)),
                shape=(self.n_free, self.n_free),
            )
            comm_err = float(sparse.linalg.norm((s_mat @ a_chk) - (a_chk @ s_mat))) / a_norm
            if comm_err < 1.0e-11:
                valid_perms.append(np.ascontiguousarray(perm_f, dtype=np.int64))
                valid_signs.append(np.ascontiguousarray(sign_f, dtype=np.float64))

        self._sym_cache = (valid_perms, valid_signs)
        if "edges_2d" in self.raw and len(self.raw) > 2:
            self.raw = {
                "edges_2d": np.asarray(self.raw["edges_2d"], dtype=np.int64),
                "n_vec_dofs": self.n_total_dofs,
            }
        return valid_perms, valid_signs

    def sweep_affine_krylov(
        self,
        freqs_hz: np.ndarray,
        *,
        max_anchors: int = 8,
        min_anchors: int = 3,
        precision: str = "auto",
        tol_poynting: float = 1.0e-4,
        tol_residual: float = 1.0e-4,
        prefix_v_real: np.ndarray | None = None,
        seed_anchor_freqs_hz: Sequence[float] | None = None,
        solver_hints: str | Path | Mapping[str, Any] | None = None,
        use_loewner_passivity_selection: bool = True,
        enable_symmetry_folding: bool = True,
        backend: str = "auto",
    ) -> AffineRationalKrylovResult:
        """Run DC-anchored real-orthogonal affine rational Krylov sweep + Gram/Poynting audit."""
        if backend not in ("auto", "mkl_pardiso", "faer_sparse"):
            raise ValueError(
                f"Unsupported board backend {backend!r}; expected 'auto', 'mkl_pardiso', "
                "or 'faer_sparse'"
            )
        use_mkl_board = backend != "faer_sparse"
        if backend == "mkl_pardiso":
            _mkl_p = get_mkl_rt_path()
            if not (_mkl_p and _helm_core.has_pardiso_64(_mkl_p)):
                raise RuntimeError(
                    "Requested backend 'mkl_pardiso' is not available in this environment."
                )

        eff_seed_freqs: list[float] = (
            [float(f) for f in seed_anchor_freqs_hz] if seed_anchor_freqs_hz else []
        )
        eff_tol_res = float(tol_residual)
        if solver_hints is not None:
            from rfauto_helm.solver.contract_mask import load_solver_hints

            hints = load_solver_hints(solver_hints)
            for fh in hints.get("seed_anchors_hz", []):
                if float(fh) not in eff_seed_freqs:
                    eff_seed_freqs.append(float(fh))
            if hints.get("suggested_tol_rel") is not None:
                eff_tol_res = min(eff_tol_res, max(float(hints["suggested_tol_rel"]), 1.0e-10))

        if precision == "auto":
            eff_precision = "c32_gmres_ir" if self.n_free >= 20_000 else "c64_direct"
        else:
            eff_precision = precision
        if precision == "auto" and eff_precision == "c32_gmres_ir":
            eff_ir_tol = 1.0e-10
            max_ir_steps = 12
        else:
            eff_ir_tol = 1.0e-6 if eff_precision == "c32_gmres_ir" else 1.0e-12
            max_ir_steps = 4 if eff_precision == "c32_gmres_ir" else 12

        n_vol = sum(1 for flag in self.non_port_mask if flag)
        has_dissipative_interior = (
            any(
                float(ly.tan_delta) > 0.0
                or ly.dispersive is not None
                or ly.pml_sigma_x > 0.0
                or ly.pml_sigma_z > 0.0
                for ly in self.layers
            )
            or (len(self.copper_planes) > 0)
            or any(kd == "R" for kd in self._lumped_block_kinds)
        )
        dense_port_cliques = (
            0 < self.n_ports <= 128
            and n_vol + len(self._port_group_rep_indices) == len(self.affine_blocks)
            and all(self.non_port_mask[:n_vol])
            and not any(self.non_port_mask[n_vol:])
            and any(bp.nnz >= 256 for bp in self.port_blocks)
        )
        use_woodbury_ports = dense_port_cliques and has_dissipative_interior
        use_bordered_ports = dense_port_cliques and not has_dissipative_interior
        v_port_full = self.port_mode_mat if dense_port_cliques else None

        def _augment_bordered_blocks(
            vol_blks: Sequence[sparse.csr_matrix],
            v_mat: np.ndarray,
            n_base: int,
        ) -> list[sparse.csr_matrix]:
            n_p = int(v_mat.shape[1])
            n_aug = n_base + n_p
            out_blks: list[sparse.csr_matrix] = []
            for blk in vol_blks:
                b_csr = blk.tocsr()
                ip_pad = np.concatenate(
                    [
                        b_csr.indptr,
                        np.full(n_p, b_csr.indptr[-1], dtype=b_csr.indptr.dtype),
                    ]
                )
                out_blks.append(
                    sparse.csr_matrix((b_csr.data, b_csr.indices, ip_pad), shape=(n_aug, n_aug))
                )
            rows_v: list[np.ndarray] = []
            cols_v: list[np.ndarray] = []
            vals_v: list[np.ndarray] = []
            for p_i in range(n_p):
                nz_i = np.flatnonzero(v_mat[:, p_i] != 0.0)
                if nz_i.size > 0:
                    aux_i = np.full(nz_i.size, n_base + p_i, dtype=np.int64)
                    vv = np.asarray(v_mat[nz_i, p_i], dtype=np.float64)
                    rows_v.extend([nz_i.astype(np.int64), aux_i])
                    cols_v.extend([aux_i, nz_i.astype(np.int64)])
                    vals_v.extend([vv, vv])
            if rows_v:
                v_blk = sparse.coo_matrix(
                    (np.concatenate(vals_v), (np.concatenate(rows_v), np.concatenate(cols_v))),
                    shape=(n_aug, n_aug),
                ).tocsr()
            else:
                v_blk = sparse.csr_matrix((n_aug, n_aug), dtype=np.float64)
            out_blks.append(v_blk)
            for p_i in range(n_p):
                d_idx = np.array([n_base + p_i], dtype=np.int64)
                out_blks.append(
                    sparse.coo_matrix(
                        (np.array([1.0], dtype=np.float64), (d_idx, d_idx)),
                        shape=(n_aug, n_aug),
                    ).tocsr()
                )
            return out_blks

        # IDEA-83: Detect exact PEC/PMC mirror symmetry planes & pre-fold affine blocks once!
        sym_subspaces: list[dict[str, Any]] = []
        fold_blocks_src = (
            self.affine_blocks[:n_vol] if dense_port_cliques else self.affine_blocks
        )
        if enable_symmetry_folding and self.n_free >= 600:
            rf_pos = np.asarray(freqs_hz, dtype=np.float64).ravel()
            rf_pos = rf_pos[rf_pos > 0.0]
            f_chk = float(rf_pos[rf_pos.size // 2]) if rf_pos.size > 0 else 5.0e9
            s_perms, s_signs = self.detect_mirror_symmetries(check_freq_hz=f_chk)
            if s_perms:
                perms_arr = np.asarray(s_perms, dtype=np.int64)
                signs_arr = np.asarray(s_signs, dtype=np.float64)
                # Fold block 0 first to identify excited parity sectors without Q*4 temp dicts
                b0 = fold_blocks_src[0]
                z0_im = np.zeros(b0.nnz, dtype=np.float64)
                fl0 = _helm_core.fold_symmetric_csr_batch(
                    [b0.indptr.astype(np.int64)],
                    [b0.indices.astype(np.int64)],
                    [np.ascontiguousarray(b0.data.real, dtype=np.float64)],
                    [z0_im],
                    perms_arr,
                    signs_arr,
                )
                del z0_im
                b_probe = self.port_rhs_at(f_chk)
                b_norm = max(float(np.linalg.norm(b_probe)), 1.0e-30)
                active_sector_ids: list[int] = []
                for s_id, fmeta in enumerate(fl0):
                    n_red = int(fmeta["n_red"])
                    if n_red == 0:
                        continue
                    f2r = np.asarray(fmeta["full_to_red"], dtype=np.int64)
                    fsgn = np.asarray(fmeta["full_sign"], dtype=np.float64)
                    br, bi = _helm_core.fold_rhs(
                        np.ascontiguousarray(b_probe.real, dtype=np.float64),
                        np.ascontiguousarray(b_probe.imag, dtype=np.float64),
                        f2r,
                        fsgn,
                        n_red,
                    )
                    if float(np.linalg.norm(br + 1j * bi)) <= 1.0e-12 * b_norm:
                        continue
                    c0 = fmeta["components"][0]
                    blk0_red = sparse.csr_matrix(
                        (
                            np.asarray(c0["val_re"], dtype=np.float64),
                            np.asarray(c0["indices"], dtype=np.int32),
                            np.asarray(c0["indptr"], dtype=np.int32),
                        ),
                        shape=(n_red, n_red),
                    )
                    v_sub_mat: np.ndarray | None = None
                    if v_port_full is not None:
                        vr_p, _ = _helm_core.fold_rhs(
                            np.ascontiguousarray(v_port_full, dtype=np.float64),
                            np.zeros_like(v_port_full, dtype=np.float64),
                            f2r,
                            fsgn,
                            n_red,
                        )
                        v_sub_mat = np.ascontiguousarray(vr_p, dtype=np.float64)
                    valid_idx = np.flatnonzero(f2r >= 0)
                    active_sector_ids.append(s_id)
                    sym_subspaces.append(
                        {
                            "n_red": n_red,
                            "full_to_red": f2r,
                            "full_sign": fsgn,
                            "valid_idx": valid_idx,
                            "valid_red": f2r[valid_idx],
                            "valid_sgn": fsgn[valid_idx],
                            "blocks": [blk0_red],
                            "v_port": v_sub_mat,
                            "pool": None,
                            "cp": None,
                            "ri": None,
                        }
                    )
                n_total_sectors = len(fl0)
                del fl0
                # Fold remaining blocks one-by-one (zero multi-block peak memory!)
                for b_q in fold_blocks_src[1:]:
                    zq_im = np.zeros(b_q.nnz, dtype=np.float64)
                    flq = _helm_core.fold_symmetric_csr_batch(
                        [b_q.indptr.astype(np.int64)],
                        [b_q.indices.astype(np.int64)],
                        [np.ascontiguousarray(b_q.data.real, dtype=np.float64)],
                        [zq_im],
                        perms_arr,
                        signs_arr,
                    )
                    del zq_im
                    for sub_entry, s_id in zip(sym_subspaces, active_sector_ids, strict=True):
                        n_red = int(sub_entry["n_red"])
                        cq = flq[s_id]["components"][0]
                        sub_entry["blocks"].append(
                            sparse.csr_matrix(
                                (
                                    np.asarray(cq["val_re"], dtype=np.float64),
                                    np.asarray(cq["indices"], dtype=np.int32),
                                    np.asarray(cq["indptr"], dtype=np.int32),
                                ),
                                shape=(n_red, n_red),
                            )
                        )
                    del flq
                del perms_arr, signs_arr
                self.snap_meta["symmetry_folding"] = {
                    "n_planes": len(s_perms),
                    "n_subspaces_total": n_total_sectors,
                    "n_subspaces_active": len(sym_subspaces),
                    "reduced_dofs": [int(s["n_red"]) for s in sym_subspaces],
                    "full_dofs": int(self.n_free),
                }

        ruiz_pool: Any = None
        full_fell_back: bool = False
        full_bundle: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        used_pool_backends: set[str] = set()
        ir_tol = eff_ir_tol
        if sym_subspaces:
            for sub in sym_subspaces:
                n_red = int(sub["n_red"])
                if use_bordered_ports and sub["v_port"] is not None:
                    aug_blks = _augment_bordered_blocks(sub["blocks"], sub["v_port"], n_red)
                    n_pool = n_red + self.n_ports
                else:
                    aug_blks = sub["blocks"]
                    n_pool = n_red
                cp_s, ri_s, u_s = _build_frozen_upper_csc_bundle(aug_blks, n_pool)
                sub["n_pool"] = n_pool
                sub["cp"] = cp_s
                sub["ri"] = ri_s
                sub["u_mat"] = u_s
                sub["pool"] = None
                sub["blocks"] = []
                del aug_blks
        else:
            if use_bordered_ports and v_port_full is not None:
                aug_full = _augment_bordered_blocks(
                    self.affine_blocks[:n_vol], v_port_full, self.n_free
                )
                n_pool_f = self.n_free + self.n_ports
            elif use_woodbury_ports:
                aug_full = self.affine_blocks[:n_vol]
                n_pool_f = self.n_free
            else:
                aug_full = self.affine_blocks
                n_pool_f = self.n_free
            cp_f, ri_f, u_f = _build_frozen_upper_csc_bundle(aug_full, n_pool_f)
            full_bundle = (cp_f, ri_f, u_f)
            ruiz_pool = _build_sym_anchor_pool(
                n_pool_f,
                cp_f,
                ri_f,
                eff_precision,
                4,
                ir_tol,
                max_ir_steps,
                use_mkl_if_available=use_mkl_board,
            )
            used_pool_backends.add(
                "mkl_pardiso_mtype6"
                if isinstance(ruiz_pool, _MklSymPoolAdapter)
                else "faer_sparse"
            )

        def _woodbury_apply(
            z_mat: np.ndarray,
            v_mat: np.ndarray,
            d_vec: np.ndarray,
            y_mat: np.ndarray,
        ) -> np.ndarray:
            k_mat = (v_mat.T @ z_mat.real) + 1j * (v_mat.T @ z_mat.imag)
            w_mat = np.eye(d_vec.size, dtype=np.complex128) + d_vec[:, np.newaxis] * k_mat
            vty = (v_mat.T @ y_mat.real) + 1j * (v_mat.T @ y_mat.imag)
            u_mat_w = np.linalg.solve(w_mat, d_vec[:, np.newaxis] * vty)
            return np.asarray(y_mat - z_mat @ u_mat_w, dtype=np.complex128)

        def _solve_anchor_core(
            f_hz: float, *, need_deriv: bool
        ) -> tuple[np.ndarray, np.ndarray | None]:
            nonlocal ruiz_pool, full_fell_back
            b_mat = self.port_rhs_at(f_hz)
            c_vec, dc_vec = self.eval_affine_coeffs(f_hz)
            d_arr = (
                np.asarray(
                    [1j * complex(a) for a in self.port_alpha_fn(f_hz)],
                    dtype=np.complex128,
                )
                if dense_port_cliques
                else np.empty(0, dtype=np.complex128)
            )
            dd_p = (
                np.asarray(
                    [1j * complex(da) for da in self.port_dalpha_domega_fn(f_hz)],
                    dtype=np.complex128,
                )
                if dense_port_cliques
                else np.empty(0, dtype=np.complex128)
            )
            if use_bordered_ports:
                inv_neg_d = np.asarray(
                    [-1.0 / (dp if abs(dp) > 1.0e-18 else 1.0e-18j) for dp in d_arr],
                    dtype=np.complex128,
                )
                c_eff = np.concatenate(
                    [c_vec[:n_vol], np.array([1.0 + 0.0j]), inv_neg_d]
                )
            elif use_woodbury_ports:
                c_eff = c_vec[:n_vol]
            else:
                c_eff = c_vec
            cr = np.ascontiguousarray(c_eff.real, dtype=np.float64)
            ci = np.ascontiguousarray(c_eff.imag, dtype=np.float64)
            amps_f = (
                self.port_amp_at(f_hz)
                if use_woodbury_ports
                else np.empty(0, dtype=np.complex128)
            )
            if sym_subspaces:
                x_full = np.zeros((self.n_free, self.n_ports), dtype=np.complex128)
                dx_full = (
                    np.zeros((self.n_free, self.n_ports), dtype=np.complex128)
                    if need_deriv
                    else None
                )
                z_pad = np.zeros((self.n_ports, self.n_ports), dtype=np.float64)
                for sub in sym_subspaces:
                    n_red = int(sub["n_red"])
                    u_s = sub["u_mat"]
                    v_sub = sub["v_port"]
                    if sub["pool"] is None:
                        sub["pool"] = _build_sym_anchor_pool(
                            int(sub["n_pool"]),
                            sub["cp"],
                            sub["ri"],
                            eff_precision,
                            4,
                            ir_tol,
                            max_ir_steps,
                            use_mkl_if_available=use_mkl_board,
                        )
                        used_pool_backends.add(
                            "mkl_pardiso_mtype6"
                            if isinstance(sub["pool"], _MklSymPoolAdapter)
                            else "faer_sparse"
                        )
                    pool_s = sub["pool"]
                    vals_re = np.ascontiguousarray(cr @ u_s, dtype=np.float64)
                    vals_im = np.ascontiguousarray(ci @ u_s, dtype=np.float64)
                    pool_s.factorize_anchor(vals_re, vals_im)

                    sub_state: dict[str, Any] = {
                        "pool": pool_s,
                        "fell_back": bool(sub.get("fell_back", False)),
                    }

                    def _solve_sub_checked(
                        br_in: np.ndarray,
                        bi_in: np.ndarray,
                        _st: dict[str, Any] = sub_state,
                        _sub: dict[str, Any] = sub,
                        _vr: np.ndarray = vals_re,
                        _vi: np.ndarray = vals_im,
                    ) -> dict[str, Any]:
                        res_loc = _st["pool"].solve_rhs(br_in, bi_in)
                        if (
                            not _st["fell_back"]
                            and eff_precision == "c32_gmres_ir"
                            and float(res_loc.get("rel_backward_error_inf", 0.0)) > 1.0e-10
                        ):
                            _st["pool"].clear()
                            fb_s = _build_sym_anchor_pool(
                                int(_sub["n_pool"]),
                                _sub["cp"],
                                _sub["ri"],
                                "c64_direct",
                                4,
                                1.0e-12,
                                12,
                                use_mkl_if_available=use_mkl_board,
                            )
                            fb_s.factorize_anchor(_vr, _vi)
                            _st["pool"] = fb_s
                            _st["fell_back"] = True
                            _sub["pool"] = fb_s
                            _sub["fell_back"] = True
                            used_pool_backends.add(
                                "mkl_pardiso_mtype6"
                                if isinstance(fb_s, _MklSymPoolAdapter)
                                else "faer_sparse"
                            )
                            return dict(fb_s.solve_rhs(br_in, bi_in))
                        return dict(res_loc)

                    if use_woodbury_ports and v_sub is not None:
                        res_z = _solve_sub_checked(
                            np.ascontiguousarray(v_sub, dtype=np.float64),
                            np.zeros_like(v_sub, dtype=np.float64),
                        )
                        z_sub = np.asarray(res_z["x_re"], dtype=np.float64) + 1j * np.asarray(
                            res_z["x_im"], dtype=np.float64
                        )
                        y_sub = z_sub * amps_f[np.newaxis, :]
                        xs = _woodbury_apply(z_sub, v_sub, d_arr, y_sub)
                    else:
                        z_sub = np.empty((0, 0), dtype=np.complex128)
                        br, bi = _helm_core.fold_rhs(
                            np.ascontiguousarray(b_mat.real, dtype=np.float64),
                            np.ascontiguousarray(b_mat.imag, dtype=np.float64),
                            sub["full_to_red"],
                            sub["full_sign"],
                            n_red,
                        )
                        if use_bordered_ports:
                            br_in = np.ascontiguousarray(np.vstack([br, z_pad]), dtype=np.float64)
                            bi_in = np.ascontiguousarray(np.vstack([bi, z_pad]), dtype=np.float64)
                        else:
                            br_in = np.ascontiguousarray(br, dtype=np.float64)
                            bi_in = np.ascontiguousarray(bi, dtype=np.float64)
                        res = _solve_sub_checked(br_in, bi_in)
                        xs = (
                            np.asarray(res["x_re"], dtype=np.float64)
                            + 1j * np.asarray(res["x_im"], dtype=np.float64)
                        )[:n_red, :]
                    vi = sub["valid_idx"]
                    vr = sub["valid_red"]
                    vs = sub["valid_sgn"][:, np.newaxis]
                    x_full[vi, :] += vs * xs[vr, :]
                    if need_deriv and dx_full is not None:
                        dc_sub = dc_vec[:n_vol] if dense_port_cliques else dc_vec
                        if use_bordered_ports:
                            dc_pad = np.zeros(1 + self.n_ports, dtype=np.complex128)
                            dc_sub = np.concatenate([dc_sub, dc_pad])
                        dvr = np.ascontiguousarray(dc_sub.real @ u_s, dtype=np.float64)
                        dvi = np.ascontiguousarray(dc_sub.imag @ u_s, dtype=np.float64)
                        u_dc = sparse.csc_matrix(
                            (dvr + 1j * dvi, sub["ri"], sub["cp"]),
                            shape=(int(sub["n_pool"]), int(sub["n_pool"])),
                        )
                        xs_pad = (
                            np.vstack([xs, np.zeros((self.n_ports, self.n_ports), dtype=xs.dtype)])
                            if use_bordered_ports
                            else xs
                        )
                        diag_dc = u_dc.diagonal()[:, np.newaxis]
                        dax = (u_dc @ xs_pad) + (u_dc.T @ xs_pad) - (diag_dc * xs_pad)
                        rhs_ds = -np.asarray(dax[:n_red, :], dtype=np.complex128)
                        if dense_port_cliques and v_sub is not None:
                            xs_re = np.ascontiguousarray(xs.real, dtype=np.float64)
                            xs_im = np.ascontiguousarray(xs.imag, dtype=np.float64)
                            vt_xs = (v_sub.T @ xs_re) + 1j * (v_sub.T @ xs_im)
                            rhs_ds -= v_sub @ (dd_p[:, np.newaxis] * vt_xs)
                        if use_woodbury_ports and v_sub is not None:
                            res_yd = _solve_sub_checked(
                                np.ascontiguousarray(rhs_ds.real, dtype=np.float64),
                                np.ascontiguousarray(rhs_ds.imag, dtype=np.float64),
                            )
                            yd_sub = np.asarray(
                                res_yd["x_re"], dtype=np.float64
                            ) + 1j * np.asarray(res_yd["x_im"], dtype=np.float64)
                            dxs = _woodbury_apply(z_sub, v_sub, d_arr, yd_sub)
                        else:
                            if use_bordered_ports:
                                dr_in = np.ascontiguousarray(
                                    np.vstack([rhs_ds.real, z_pad]), dtype=np.float64
                                )
                                di_in = np.ascontiguousarray(
                                    np.vstack([rhs_ds.imag, z_pad]), dtype=np.float64
                                )
                            else:
                                dr_in = np.ascontiguousarray(rhs_ds.real, dtype=np.float64)
                                di_in = np.ascontiguousarray(rhs_ds.imag, dtype=np.float64)
                            res_d = _solve_sub_checked(dr_in, di_in)
                            dxs = (
                                np.asarray(res_d["x_re"], dtype=np.float64)
                                + 1j * np.asarray(res_d["x_im"], dtype=np.float64)
                            )[:n_red, :]
                        dx_full[vi, :] += vs * dxs[vr, :]
                    # Preserve lightweight SymbolicLu across anchors; release heavy numeric factor
                    sub_state["pool"].release_factor()
                return x_full, dx_full

            assert full_bundle is not None and ruiz_pool is not None
            _, _, u_f = full_bundle
            vals_re = np.ascontiguousarray(cr @ u_f, dtype=np.float64)
            vals_im = np.ascontiguousarray(ci @ u_f, dtype=np.float64)
            ruiz_pool.factorize_anchor(vals_re, vals_im)
            z_pad_f = np.zeros((self.n_ports, self.n_ports), dtype=np.float64)

            full_state: dict[str, Any] = {"pool": ruiz_pool, "fell_back": full_fell_back}

            def _solve_pool_checked(br_in: np.ndarray, bi_in: np.ndarray) -> dict[str, Any]:
                res_loc = full_state["pool"].solve_rhs(br_in, bi_in)
                if (
                    not full_state["fell_back"]
                    and eff_precision == "c32_gmres_ir"
                    and float(res_loc.get("rel_backward_error_inf", 0.0)) > 1.0e-10
                ):
                    # Automatic lossless fallback to c64_direct when c32 GMRES-IR cannot meet 1e-10
                    cp_f_loc, ri_f_loc, _ = full_bundle
                    full_state["pool"].clear()
                    fb_pool = _build_sym_anchor_pool(
                        int(br_in.shape[0]),
                        cp_f_loc,
                        ri_f_loc,
                        "c64_direct",
                        4,
                        1.0e-12,
                        12,
                        use_mkl_if_available=use_mkl_board,
                    )
                    fb_pool.factorize_anchor(vals_re, vals_im)
                    full_state["pool"] = fb_pool
                    full_state["fell_back"] = True
                    used_pool_backends.add(
                        "mkl_pardiso_mtype6"
                        if isinstance(fb_pool, _MklSymPoolAdapter)
                        else "faer_sparse"
                    )
                    return dict(fb_pool.solve_rhs(br_in, bi_in))
                return dict(res_loc)

            if use_woodbury_ports and v_port_full is not None:
                res_zf = _solve_pool_checked(
                    np.ascontiguousarray(v_port_full, dtype=np.float64),
                    np.zeros_like(v_port_full, dtype=np.float64),
                )
                z_f = np.asarray(res_zf["x_re"], dtype=np.float64) + 1j * np.asarray(
                    res_zf["x_im"], dtype=np.float64
                )
                x = _woodbury_apply(z_f, v_port_full, d_arr, z_f * amps_f[np.newaxis, :])
            else:
                z_f = np.empty((0, 0), dtype=np.complex128)
                if use_bordered_ports:
                    br_f = np.ascontiguousarray(
                        np.vstack([b_mat.real, z_pad_f]), dtype=np.float64
                    )
                    bi_f = np.ascontiguousarray(
                        np.vstack([b_mat.imag, z_pad_f]), dtype=np.float64
                    )
                else:
                    br_f = np.ascontiguousarray(b_mat.real, dtype=np.float64)
                    bi_f = np.ascontiguousarray(b_mat.imag, dtype=np.float64)
                res = _solve_pool_checked(br_f, bi_f)
                x = (
                    np.asarray(res["x_re"], dtype=np.float64)
                    + 1j * np.asarray(res["x_im"], dtype=np.float64)
                )[: self.n_free, :]
            if not need_deriv:
                full_state["pool"].clear()
                return x, None
            rhs_d = np.zeros_like(x, dtype=np.complex128)
            x_re = np.ascontiguousarray(x.real, dtype=np.float64)
            x_im = np.ascontiguousarray(x.imag, dtype=np.float64)
            vol_iter = (
                self.affine_blocks[:n_vol] if dense_port_cliques else self.affine_blocks
            )
            for q, blk in enumerate(vol_iter):
                dcq = complex(dc_vec[q])
                if dcq != 0.0 and blk.nnz > 0:
                    rhs_d -= dcq * ((blk @ x_re) + 1j * (blk @ x_im))
            if dense_port_cliques and v_port_full is not None:
                vt_x = (v_port_full.T @ x_re) + 1j * (v_port_full.T @ x_im)
                rhs_d -= v_port_full @ (dd_p[:, np.newaxis] * vt_x)
            if use_woodbury_ports and v_port_full is not None:
                res_ydf = _solve_pool_checked(
                    np.ascontiguousarray(rhs_d.real, dtype=np.float64),
                    np.ascontiguousarray(rhs_d.imag, dtype=np.float64),
                )
                yd_f = np.asarray(res_ydf["x_re"], dtype=np.float64) + 1j * np.asarray(
                    res_ydf["x_im"], dtype=np.float64
                )
                dx = _woodbury_apply(z_f, v_port_full, d_arr, yd_f)
            else:
                if use_bordered_ports:
                    dr_f = np.ascontiguousarray(
                        np.vstack([rhs_d.real, z_pad_f]), dtype=np.float64
                    )
                    di_f = np.ascontiguousarray(
                        np.vstack([rhs_d.imag, z_pad_f]), dtype=np.float64
                    )
                else:
                    dr_f = np.ascontiguousarray(rhs_d.real, dtype=np.float64)
                    di_f = np.ascontiguousarray(rhs_d.imag, dtype=np.float64)
                res_d = _solve_pool_checked(dr_f, di_f)
                dx = (
                    np.asarray(res_d["x_re"], dtype=np.float64)
                    + 1j * np.asarray(res_d["x_im"], dtype=np.float64)
                )[: self.n_free, :]
            # Persist fallback pool across anchors & release numeric factor (keep symbolic!)
            ruiz_pool = full_state["pool"]
            full_fell_back = bool(full_state["fell_back"])
            full_state["pool"].release_factor()
            return x, dx

        def _solve_anchor(f_hz: float) -> tuple[np.ndarray, np.ndarray]:
            x, dx = _solve_anchor_core(f_hz, need_deriv=True)
            assert dx is not None
            return x, dx

        def _solve_anchor_only(f_hz: float) -> np.ndarray:
            x, _ = _solve_anchor_core(f_hz, need_deriv=False)
            return x

        # Reuse precomputed 2D mesh edges from Rust assembly for ABS-001b Tree-Cotree DC topology
        if "edges_2d" in self.raw:
            edges_2d = np.asarray(self.raw["edges_2d"], dtype=np.int64)
        else:
            edge_set_2d: set[tuple[int, int]] = set()
            for tri in self.tris:
                a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                for u, v in ((a, b), (b, c), (c, a)):
                    edge_set_2d.add((u, v) if u < v else (v, u))
            edges_2d = np.asarray(sorted(edge_set_2d), dtype=np.int64)
        dc_topo_mesh: dict[str, Any] = {
            "n_vertices": int(self.verts_2d_m.shape[0]),
            "edges": edges_2d,
            "faces": np.asarray(self.tris, dtype=np.int64),
        }

        has_dc_freq = bool(np.any(np.asarray(freqs_hz, dtype=np.float64) <= 0.0))
        try:
            return run_affine_rational_krylov_sweep(
                freqs_hz,
                self.affine_blocks,
                self.eval_affine_coeffs,
                self.non_port_mask,
                self.port_rhs_at,
                self.postprocess_s,
                solve_anchor_fn=_solve_anchor,
                solve_anchor_only_fn=_solve_anchor_only,
                dc_g_grad_csr=self.g_grad_free_csr if has_dc_freq else None,
                dc_m_sigma_csr=self.m_total_free_csr if has_dc_freq else None,
                dc_s_exact_fn=self.dc_s_matrix,
                max_anchors=max_anchors,
                min_anchors=min_anchors,
                tol_poynting=tol_poynting,
                tol_residual=eff_tol_res,
                pml_wall_leakage_fn=(
                    self.pml_wall_leakage if self.pml_outer_free_dofs.size > 0 else None
                ),
                port_mode_vecs=self.port_mode_mat if self.n_ports > 0 else None,
                port_amp_fn=self.port_amp_at if self.n_ports > 0 else None,
                prefix_v_real=prefix_v_real,
                seed_anchor_freqs_hz=eff_seed_freqs if eff_seed_freqs else None,
                use_loewner_passivity_selection=use_loewner_passivity_selection,
                dc_topology_mesh=dc_topo_mesh,
            )
        finally:
            if used_pool_backends:
                if (
                    "mkl_pardiso_mtype6" in used_pool_backends
                    and "faer_sparse" in used_pool_backends
                ):
                    self.snap_meta["actual_backend_name"] = "mkl_pardiso_mtype6+faer_sparse"
                else:
                    self.snap_meta["actual_backend_name"] = sorted(used_pool_backends)[0]
            else:
                self.snap_meta["actual_backend_name"] = "faer_sparse"
            if ruiz_pool is not None:
                ruiz_pool.clear()
            for sub in sym_subspaces:
                if sub["pool"] is not None:
                    sub["pool"].clear()

    def compute_buffer_ring_gradient(
        self,
        freq_hz: float,
        x_sol: np.ndarray,
        vertex_velocity_m_per_p: np.ndarray,
        *,
        active_tris: np.ndarray | None = None,
        fd_step: float = 1.0e-7,
        alpha_rad_s: float = 0.0,
    ) -> dict[str, Any]:
        """Zero-extra-solve exact complex-symmetric gradient `dS / dp` on buffer prism rings.

        Perturbs ONLY the `50..300` buffer prisms adjacent to moving vertices (`velocity != 0`),
        extracts `dA_local / dp` via Rust `assemble_prism_buffer_ring_delta_rs`, and evaluates
        `dS/dp = (j/2) * X_local^T (dA_local/dp) X_local` via Rust
        `compute_reciprocal_port_s_gradient_rs` with strictly unconjugated transpose `^T`.
        Supports consistent complex-frequency damping `s = j*omega + alpha_rad_s` (`ABS-008`).
        """
        vel = np.asarray(vertex_velocity_m_per_p, dtype=np.float64)
        if vel.shape != self.verts_2d_m.shape:
            raise ValueError("vertex_velocity_m_per_p shape must match verts_2d_m")
        if active_tris is None:
            moved_v = set(int(i) for i in np.flatnonzero(np.linalg.norm(vel, axis=1) > 0.0))
            act_list = [
                ti
                for ti in range(self.tris.shape[0])
                if any(int(v) in moved_v for v in self.tris[ti])
            ]
            active_tris = np.asarray(act_list, dtype=np.int64)
        else:
            active_tris = np.asarray(active_tris, dtype=np.int64)

        omega = 2.0 * math.pi * float(freq_hz)
        alpha = max(0.0, float(alpha_rad_s))
        if alpha > 0.0:
            omega_c = complex(omega, -alpha)
            k0_hat_c = omega_c * L0_METERS / C0_M_PER_S
            k0_sq_c = k0_hat_c * k0_hat_c
            # Fold complex k0_sq_c into eps_eff and pass k0_sq = 1.0 for exact A(s) consistency
            k0_sq = 1.0
            eps_c_arr = np.array(
                [k0_sq_c * _eval_layer_eps_and_deriv(ly, freq_hz)[0] for ly in self.layers],
                dtype=np.complex128,
            )
            eps_re = np.ascontiguousarray(eps_c_arr.real, dtype=np.float64)
            eps_im = np.ascontiguousarray(eps_c_arr.imag, dtype=np.float64)
        else:
            k0_hat = omega * L0_METERS / C0_M_PER_S
            k0_sq = k0_hat * k0_hat
            eps_re = np.array(
                [_eval_layer_eps_and_deriv(ly, freq_hz)[0].real for ly in self.layers]
            )
            eps_im = np.array(
                [_eval_layer_eps_and_deriv(ly, freq_hz)[0].imag for ly in self.layers]
            )

        # Evaluate GSTC copper plane weights at freq_hz (and complex shift -j*alpha if damped)
        f_arr = np.array([float(freq_hz)], dtype=np.float64)
        cu_idx: list[int] | None = None
        cu_masks: list[list[bool]] | None = None
        we_re: list[float] | None = None
        we_im: list[float] | None = None
        wo_re: list[float] | None = None
        wo_im: list[float] | None = None
        wc_re: list[float] | None = None
        wc_im: list[float] | None = None
        if self.copper_planes:
            cu_idx = []
            cu_masks = []
            we_re, we_im, wo_re, wo_im, wc_re, wc_im = [], [], [], [], [], []
            for cp in self.copper_planes:
                g = _helm_core.eval_dual_sided_gstc_weights_rs(
                    f_arr,
                    cp.thickness_m,
                    cp.sigma_s_per_m,
                    L0_METERS,
                    cp.rough_top_radius_m,
                    cp.rough_top_area_ratio,
                    cp.rough_bot_radius_m,
                    cp.rough_bot_area_ratio,
                )
                cu_idx.append(int(cp.plane_index))
                cu_masks.append(cp.tri_mask.astype(bool).tolist())
                we_c = complex(float(g["w_even_re"][0]), float(g["w_even_im"][0]))
                wo_c = complex(float(g["w_odd_re"][0]), float(g["w_odd_im"][0]))
                wc_c = complex(float(g["w_cross_re"][0]), float(g["w_cross_im"][0]))
                if alpha > 0.0:
                    dwe_c = complex(
                        float(g["dw_even_domega_re"][0]), float(g["dw_even_domega_im"][0])
                    )
                    dwo_c = complex(
                        float(g["dw_odd_domega_re"][0]), float(g["dw_odd_domega_im"][0])
                    )
                    dwc_c = complex(
                        float(g["dw_cross_domega_re"][0]), float(g["dw_cross_domega_im"][0])
                    )
                    we_c += (-1j * alpha) * dwe_c
                    wo_c += (-1j * alpha) * dwo_c
                    wc_c += (-1j * alpha) * dwc_c
                we_re.append(float(we_c.real))
                we_im.append(float(we_c.imag))
                wo_re.append(float(wo_c.real))
                wo_im.append(float(wo_c.imag))
                wc_re.append(float(wc_c.real))
                wc_im.append(float(wc_c.imag))

        # Centered local matrix derivative dA_local / dp = (Delta(+h) - Delta(-h)) / (2 h)
        # Note: strictly zero remeshing and zero linear solves!
        h = float(fd_step)
        d_plus = _helm_core.assemble_prism_buffer_ring_delta_rs(
            self.verts_2d_m,
            self.verts_2d_m + h * vel,
            self.tris,
            active_tris,
            self.z_planes_m,
            self.layer_pz,
            eps_re,
            eps_im,
            k0_sq,
            self.prism_dofs_full,
            cu_idx,
            cu_masks,
            we_re,
            we_im,
            wo_re,
            wo_im,
            wc_re,
            wc_im,
        )
        d_minus = _helm_core.assemble_prism_buffer_ring_delta_rs(
            self.verts_2d_m,
            self.verts_2d_m - h * vel,
            self.tris,
            active_tris,
            self.z_planes_m,
            self.layer_pz,
            eps_re,
            eps_im,
            k0_sq,
            self.prism_dofs_full,
            cu_idx,
            cu_masks,
            we_re,
            we_im,
            wo_re,
            wo_im,
            wc_re,
            wc_im,
        )

        # Combine into free-DOF local upper-triangular (dA / dp) entries
        def _to_free_map(d_res: dict[str, Any]) -> dict[tuple[int, int], complex]:
            ld = np.asarray(d_res["local_dofs"], dtype=np.int64)
            li = np.asarray(d_res["local_i"], dtype=np.int64)
            lj = np.asarray(d_res["local_j"], dtype=np.int64)
            dr = np.asarray(d_res["da_re"], dtype=np.float64)
            di = np.asarray(d_res["da_im"], dtype=np.float64)
            out: dict[tuple[int, int], complex] = {}
            for k in range(li.size):
                fi = int(self.full_to_free[int(ld[int(li[k])])])
                fj = int(self.full_to_free[int(ld[int(lj[k])])])
                if fi >= 0 and fj >= 0:
                    key = (fi, fj) if fi <= fj else (fj, fi)
                    out[key] = out.get(key, 0.0 + 0.0j) + complex(dr[k], di[k])
            return out

        mp = _to_free_map(d_plus)
        mm = _to_free_map(d_minus)
        all_keys = sorted(set(mp.keys()) | set(mm.keys()))
        free_touched = sorted({k[0] for k in all_keys} | {k[1] for k in all_keys})
        f2l = {fd: idx for idx, fd in enumerate(free_touched)}

        loc_i = np.array([f2l[k[0]] for k in all_keys], dtype=np.int64)
        loc_j = np.array([f2l[k[1]] for k in all_keys], dtype=np.int64)
        da_vals = np.array(
            [(mp.get(k, 0.0j) - mm.get(k, 0.0j)) / (2.0 * h) for k in all_keys],
            dtype=np.complex128,
        )

        # For A X = 2 j V D^{1/2} and S = D^{1/2} V^T X - I:
        #   dS/dp = +(j/2) * X^T (dA/dp) X = -2 * (c X)^T (dA/dp) (c X), c = (1-j)/(2 sqrt(2))
        c_scale = (1.0 - 1.0j) / (2.0 * math.sqrt(2.0))
        x_scaled = c_scale * np.asarray(x_sol, dtype=np.complex128)
        w_ones = np.ones(self.n_ports, dtype=np.float64)

        gr, gi = _helm_core.compute_reciprocal_port_s_gradient_rs(
            w_ones,
            np.asarray(free_touched, dtype=np.int64),
            loc_i,
            loc_j,
            np.ascontiguousarray(da_vals.real, dtype=np.float64),
            np.ascontiguousarray(da_vals.imag, dtype=np.float64),
            np.ascontiguousarray(x_scaled.real, dtype=np.float64),
            np.ascontiguousarray(x_scaled.imag, dtype=np.float64),
        )
        grad_s = np.asarray(gr, dtype=np.float64) + 1j * np.asarray(gi, dtype=np.float64)
        return {
            "dS_dp": grad_s,
            "n_active_tris": int(active_tris.size),
            "min_det_ratio": float(min(d_plus["min_det_ratio"], d_minus["min_det_ratio"])),
            "max_det_ratio": float(max(d_plus["max_det_ratio"], d_minus["max_det_ratio"])),
        }

    def compute_sensitivity_attribution(
        self,
        freq_hz: float,
        x_sol: np.ndarray,
        vertex_velocity_m_per_p: np.ndarray,
        *,
        region_tri_groups: Mapping[str, np.ndarray] | None = None,
        fd_step: float = 1.0e-7,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Zero-extra-solve reciprocal adjoint region sensitivity attribution ranking (`ABS-004`).

        Partitions active deformed triangles into disjoint physical regions `{R_k}` and evaluates
        each region's exact complex-symmetric gradient contribution
            `dS_R / dp = (j / 2) * X^T (dA_R / dp) X`
        with strictly unconjugated transpose `^T` and ZERO extra linear solves. By linearity of
        element assembly, `sum_R (dS_R / dp) == dS_total / dp` to machine precision!
        Also ranks per-layer dielectric permittivity sensitivities `dS / d(eps_r_ell)` and
        copper GSTC sheet sensitivities with zero extra solves.
        """
        vel = np.asarray(vertex_velocity_m_per_p, dtype=np.float64)
        if vel.shape != self.verts_2d_m.shape:
            raise ValueError("vertex_velocity_m_per_p shape must match verts_2d_m")

        moved_v = set(int(i) for i in np.flatnonzero(np.linalg.norm(vel, axis=1) > 0.0))
        active_tris = np.asarray(
            [
                ti
                for ti in range(self.tris.shape[0])
                if any(int(v) in moved_v for v in self.tris[ti])
            ],
            dtype=np.int64,
        )
        if active_tris.size == 0:
            raise ValueError("No active triangles touched by non-zero vertex_velocity_m_per_p")

        total_res = self.compute_buffer_ring_gradient(
            freq_hz, x_sol, vel, active_tris=active_tris, fd_step=fd_step
        )
        ds_total = np.asarray(total_res["dS_dp"], dtype=np.complex128)

        # Build strictly disjoint region partition covering 100% of active_tris
        groups: dict[str, np.ndarray] = {}
        if region_tri_groups is not None:
            for rname, rtris in region_tri_groups.items():
                arr = np.unique(np.asarray(rtris, dtype=np.int64))
                if arr.size > 0:
                    groups[str(rname)] = arr
        else:
            cu_union = np.zeros(self.tris.shape[0], dtype=bool)
            for cp in self.copper_planes:
                cu_union |= np.asarray(cp.tri_mask, dtype=bool)
            x_mid = 0.5 * (
                float(np.min(self.verts_2d_m[:, 0])) + float(np.max(self.verts_2d_m[:, 0]))
            )
            y_lo = float(np.min(self.verts_2d_m[:, 1]))
            y_hi = float(np.max(self.verts_2d_m[:, 1]))
            y_t1 = y_lo + (y_hi - y_lo) / 3.0
            y_t2 = y_lo + 2.0 * (y_hi - y_lo) / 3.0

            buckets: dict[str, list[int]] = {}
            for ti_raw in active_tris.tolist():
                ti = int(ti_raw)
                pts_t = self.verts_2d_m[self.tris[ti]]
                cx = float(np.mean(pts_t[:, 0]))
                cy = float(np.mean(pts_t[:, 1]))
                side = "left" if cx <= x_mid else "right"
                zone = (
                    "port1_side"
                    if cy < y_t1
                    else ("center_section" if cy <= y_t2 else "port2_side")
                )
                mat_lbl = "copper_gstc" if bool(cu_union[ti]) else "dielectric_buffer"
                key = f"{mat_lbl}_{side}_{zone}"
                buckets.setdefault(key, []).append(ti)
            for k_name, tids in sorted(buckets.items()):
                groups[k_name] = np.asarray(tids, dtype=np.int64)

        ds_sum = np.zeros_like(ds_total)
        region_rows: list[dict[str, Any]] = []
        tot_norm = max(float(np.linalg.norm(ds_total)), 1.0e-30)
        for rname, rtris in groups.items():
            r_out = self.compute_buffer_ring_gradient(
                freq_hz, x_sol, vel, active_tris=rtris, fd_step=fd_step
            )
            ds_r = np.asarray(r_out["dS_dp"], dtype=np.complex128)
            ds_sum += ds_r
            r_norm = float(np.linalg.norm(ds_r))
            region_rows.append(
                {
                    "region": rname,
                    "n_tris": int(rtris.size),
                    "frobenius_norm": r_norm,
                    "relative_share": float(r_norm / tot_norm),
                    "dS11_dp_re": float(ds_r[0, 0].real),
                    "dS11_dp_im": float(ds_r[0, 0].imag),
                    "dS21_dp_re": float(ds_r[1, 0].real) if self.n_ports >= 2 else 0.0,
                    "dS21_dp_im": float(ds_r[1, 0].imag) if self.n_ports >= 2 else 0.0,
                }
            )
        region_rows.sort(key=lambda r: r["frobenius_norm"], reverse=True)
        max_region_norm = max((r["frobenius_norm"] for r in region_rows), default=0.0)
        sum_err = float(
            np.linalg.norm(ds_sum - ds_total) / max(tot_norm, max_region_norm, 1.0e-30)
        )

        # Per-layer dielectric & GSTC attributions (zero extra solves, unconjugated X^T M X!)
        omega = 2.0 * math.pi * float(freq_hz)
        k0_hat_sq = (omega * L0_METERS / C0_M_PER_S) ** 2
        x_c = np.asarray(x_sol, dtype=np.complex128)
        layer_rows: list[dict[str, Any]] = []
        ondemand_m_layers: list[sparse.csr_matrix] | None = None
        if len(self.mx_layers) != len(self.layers):
            cu_idx_a = [cp.plane_index for cp in self.copper_planes]
            cu_masks_a = [cp.tri_mask.astype(bool).tolist() for cp in self.copper_planes]
            raw_attr = _helm_core.assemble_prism_2p5d_rs(
                self.verts_2d_m,
                self.tris,
                self.z_planes_m,
                self.layer_pz,
                cu_idx_a if cu_idx_a else None,
                cu_masks_a if cu_masks_a else None,
                [False] * len(self.layers),
            )
            cp_a = np.asarray(raw_attr["col_ptr"], dtype=np.int64)
            ri_a = np.asarray(raw_attr["row_idx"], dtype=np.int64)
            m_iso_a = raw_attr["m_iso_by_layer"]
            ondemand_m_layers = []
            for ell_i in range(len(self.layers)):
                mf = _upper_csc_to_sym_csr(
                    self.n_total_dofs,
                    cp_a,
                    ri_a,
                    np.asarray(m_iso_a[ell_i], dtype=np.float64),
                )
                ondemand_m_layers.append(mf[self.free_dofs, :][:, self.free_dofs].tocsr())
        for ell, ly in enumerate(self.layers):
            if ondemand_m_layers is not None:
                m_ell = ondemand_m_layers[ell]
            else:
                m_ell = (self.mx_layers[ell] + self.my_layers[ell] + self.mz_layers[ell]).tocsr()
            # dA / d(eps_r_ell) = -k0_hat^2 * M_ell => dS / d(eps_r) = +(j/2) * X^T (-k0^2 M_ell) X
            ds_deps = 0.5j * (-k0_hat_sq) * (x_c.T @ (m_ell @ x_c))
            layer_rows.append(
                {
                    "layer_index": int(ell),
                    "z_range_m": [float(ly.z_bot_m), float(ly.z_top_m)],
                    "eps_r": float(ly.eps_r),
                    "frobenius_norm": float(np.linalg.norm(ds_deps)),
                    "dS11_deps_re": float(ds_deps[0, 0].real),
                    "dS11_deps_im": float(ds_deps[0, 0].imag),
                }
            )
        for c_idx, cp in enumerate(self.copper_planes):
            g_blk = (self.gstc_be[c_idx] + self.gstc_bo[c_idx]).tocsr()
            ds_dg = 0.5j * (x_c.T @ (g_blk @ x_c))
            layer_rows.append(
                {
                    "layer_index": int(cp.plane_index),
                    "kind": "copper_gstc_plane",
                    "thickness_m": float(cp.thickness_m),
                    "frobenius_norm": float(np.linalg.norm(ds_dg)),
                    "dS11_dw_re": float(ds_dg[0, 0].real),
                    "dS11_dw_im": float(ds_dg[0, 0].imag),
                }
            )
        layer_rows.sort(key=lambda r: r["frobenius_norm"], reverse=True)

        return {
            "method": "reciprocal adjoint region sensitivity attribution ranking",
            "freq_hz": float(freq_hz),
            "n_extra_solves": 0,
            "n_active_tris": int(active_tris.size),
            "dS_dp_total_re": ds_total.real.tolist(),
            "dS_dp_total_im": ds_total.imag.tolist(),
            "dS_dp_total_norm": float(np.linalg.norm(ds_total)),
            "sum_consistency_err": sum_err,
            "ranked_regions": region_rows[: max(1, int(top_k))],
            "all_regions_count": len(region_rows),
            "layer_attributions": layer_rows,
        }

    def build_deformed_copy(
        self,
        new_verts_2d_m: np.ndarray,
        *,
        name_suffix: str = "_deformed",
    ) -> PrismBoardModel:
        """Build a fresh `PrismBoardModel` with updated 2D vertices and identical topology/ports."""
        v_new = np.ascontiguousarray(new_verts_2d_m, dtype=np.float64)
        if v_new.shape != self.verts_2d_m.shape:
            raise ValueError("new_verts_2d_m shape must match self.verts_2d_m")
        # Re-expand free port vectors to full DOF space (rigid ports invariant under morph)
        full_port_vecs: list[np.ndarray] = []
        for vf in self.port_vecs:
            v_full = np.zeros(self.n_total_dofs, dtype=np.float64)
            v_full[self.free_dofs] = vf
            full_port_vecs.append(v_full)
        pml_outer_full = [int(self.free_dofs[int(d)]) for d in self.pml_outer_free_dofs]
        return PrismBoardModel(
            name=f"{self.name}{name_suffix}",
            verts_2d_m=v_new,
            tris=self.tris.copy(),
            layers=self.layers,
            copper_planes=self.copper_planes,
            pec_walls=self.pec_walls,
            port_mode_vectors=full_port_vecs,
            port_alpha_fn=self.port_alpha_fn,
            port_dalpha_domega_fn=self.port_dalpha_domega_fn,
            extra_pec_dofs=self.extra_pec_dofs,
            pml_outer_wall_dofs=pml_outer_full,
            z0_ohms=self.z0_ohms,
            reference_eps_eff=self.reference_eps_eff,
            length_m=self.length_m,
            snap_meta=self.snap_meta,
        )

    def optimize_with_homotopy_damping(
        self,
        freqs_hz: np.ndarray,
        vertex_velocity_m_per_p: np.ndarray,
        *,
        homotopy_alpha_schedule: Sequence[float] = (1.5e9, 0.5e9, 0.0),
        step_size: float = 1.5e-4,
        max_param_delta_m: float = 1.5e-4,
        min_trace_width_m: float = 1.0e-4,
        min_space_m: float = 1.0e-4,
        trace_width_m: float | None = None,
        coupling_gap_m: float | None = None,
        trace_width_rate: float | None = None,
        coupling_gap_rate: float | None = None,
        min_det_ratio: float = 0.25,
        max_anchors: int = 6,
        backend: str = "auto",
        deterministic: bool = False,
    ) -> dict[str, Any]:
        """High-Q complex-frequency artificial damping homotopy optimizer (`ABS-008` + `ABS-006`).

        Operates strictly on the compact reduced affine operator `A_hat(s)` (`s = j*omega + alpha`)
        during damped early stages (`alpha > 0`), annealing strictly back to `alpha = 0.0`,
        guarded at every step by 2.5D DRC + Rust `ale_cbf_morph_and_check`, and terminating with
        a mandatory real-frequency full-wave sweep + online Complex Poynting balance audit!
        """
        freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
        rf_freqs = freqs[freqs > 0.0]
        if rf_freqs.size < 2:
            raise ValueError("Require at least 2 positive RF frequencies for homotopy optimization")

        sched = [max(0.0, float(a)) for a in homotopy_alpha_schedule]
        if not sched or sched[-1] != 0.0:
            sched.append(0.0)

        vel = np.asarray(vertex_velocity_m_per_p, dtype=np.float64)
        cur_model = self
        cur_p = 0.0
        cur_tw = trace_width_m
        cur_gap = coupling_gap_m
        eff_tw_rate = (
            float(trace_width_rate)
            if trace_width_rate is not None
            else (1.0 if (trace_width_m is not None and coupling_gap_m is None) else 0.0)
        )
        eff_gap_rate = (
            float(coupling_gap_rate)
            if coupling_gap_rate is not None
            else (1.0 if coupling_gap_m is not None else 0.0)
        )
        prev_v_real: np.ndarray | None = None
        stage_history: list[dict[str, Any]] = []
        drc_all_legal = True
        min_det_seen = 1.0

        def _eval_reduced_damped_s(
            mod: PrismBoardModel, v_real: np.ndarray, alpha_s: float
        ) -> np.ndarray:
            hat_blocks = [
                np.asarray(v_real.T @ (b @ v_real), dtype=np.float64) for b in mod.affine_blocks
            ]
            v_port = v_real.T @ mod.port_mode_mat
            r_dim = v_real.shape[1]
            s_arr = np.empty((rf_freqs.size, mod.n_ports, mod.n_ports), dtype=np.complex128)
            for k, f_hz in enumerate(rf_freqs):
                c_vec = mod.eval_affine_coeffs_complex_s(float(f_hz), alpha_s)
                a_hat = np.zeros((r_dim, r_dim), dtype=np.complex128)
                for q in range(len(hat_blocks)):
                    cq = complex(c_vec[q])
                    if cq != 0.0:
                        a_hat += cq * hat_blocks[q]
                b_hat = v_port * mod.port_amp_at(float(f_hz))[np.newaxis, :]
                xh = np.linalg.solve(a_hat, b_hat)
                s_arr[k] = mod.postprocess_s(float(f_hz), v_real @ xh)
            return s_arr

        # Initial baseline sweep on real axis (alpha = 0)
        if deterministic:
            from rfauto_helm.backends.determinism import deterministic_execution

            with deterministic_execution(True):
                sw0 = cur_model.sweep_affine_krylov(
                    freqs, max_anchors=max_anchors, backend=backend
                )
        else:
            sw0 = cur_model.sweep_affine_krylov(
                freqs, max_anchors=max_anchors, backend=backend
            )
        prev_v_real = sw0.v_real
        init_obj = float(np.mean(np.abs(sw0.s_matrices[freqs > 0.0, 0, 0]) ** 2))
        mid_rf_idx = int(rf_freqs.size // 2)
        f_grad = float(rf_freqs[mid_rf_idx])

        for stage_i, alpha_val in enumerate(sched):
            s_stage = _eval_reduced_damped_s(cur_model, prev_v_real, alpha_val)
            obj_stage = float(np.mean(np.abs(s_stage[:, 0, 0]) ** 2))

            # Evaluate smooth gradient dJ/dp on damped reduced model (alpha > 0) or exact real-axis
            if alpha_val > 0.0:
                # Reconstruct field at mid frequency on damped reduced model for smooth gradient
                hat_blocks = [
                    np.asarray(prev_v_real.T @ (b @ prev_v_real), dtype=np.float64)
                    for b in cur_model.affine_blocks
                ]
                c_vec = cur_model.eval_affine_coeffs_complex_s(f_grad, alpha_val)
                a_hat = sum(
                    (
                        complex(c_vec[q]) * hat_blocks[q]
                        for q in range(len(hat_blocks))
                        if c_vec[q] != 0.0
                    ),
                    np.zeros((prev_v_real.shape[1], prev_v_real.shape[1]), dtype=np.complex128),
                )
                b_hat = (prev_v_real.T @ cur_model.port_mode_mat) * cur_model.port_amp_at(f_grad)[
                    np.newaxis, :
                ]
                x_mid = prev_v_real @ np.linalg.solve(a_hat, b_hat)
                s_mid = cur_model.postprocess_s(f_grad, x_mid)
            else:
                direct_mid = cur_model.solve_direct_ruiz(
                    f_grad, precision="c64_direct", backend=backend
                )
                x_mid = direct_mid["x"]
                s_mid = direct_mid["s"]

            g_info = cur_model.compute_buffer_ring_gradient(
                f_grad, x_mid, vel, alpha_rad_s=alpha_val
            )
            ds11_dp = complex(g_info["dS_dp"][0, 0])
            # d(|S11|^2) / dp = 2 Re(conj(S11) * dS11/dp)
            grad_j = 2.0 * float(np.real(np.conj(s_mid[0, 0]) * ds11_dp))

            raw_dp = 0.0
            if abs(grad_j) > 1.0e-18:
                raw_dp = -float(step_size) * math.copysign(1.0, grad_j) * min(
                    1.0, abs(grad_j) * 1.0e-2
                )
                raw_dp = max(-max_param_delta_m, min(max_param_delta_m, raw_dp))

            # Project step through 2.5D DRC + Rust ALE-CBF Jacobian guard (`ABS-006`)
            proj = project_2p5d_drc_and_ale_cbf(
                cur_model.verts_2d_m,
                cur_model.tris,
                raw_dp * vel,
                param_delta=raw_dp,
                trace_width_m=cur_tw,
                trace_width_rate=eff_tw_rate,
                coupling_gap_m=cur_gap,
                coupling_gap_rate=eff_gap_rate,
                min_trace_width_m=min_trace_width_m,
                min_space_m=min_space_m,
                min_det_ratio=min_det_ratio,
            )
            eff_dp = raw_dp * float(proj["step_scale_total"])
            drc_all_legal = drc_all_legal and bool(proj["drc_legal"])
            min_det_seen = min(min_det_seen, float(proj["min_det_ratio"]))

            # Accept step only if real-axis (or damped-stage) objective does not degrade
            cand_model = cur_model.build_deformed_copy(
                proj["verts_2d_new"], name_suffix=f"_hom_s{stage_i}"
            )
            sw_cand = cand_model.sweep_affine_krylov(
                freqs, max_anchors=max_anchors, prefix_v_real=prev_v_real
            )
            s_cand_stage = _eval_reduced_damped_s(cand_model, sw_cand.v_real, alpha_val)
            obj_cand = float(np.mean(np.abs(s_cand_stage[:, 0, 0]) ** 2))
            accepted = obj_cand <= obj_stage + 1.0e-12
            if accepted and abs(eff_dp) > 0.0:
                cur_model = cand_model
                prev_v_real = sw_cand.v_real
                cur_p += eff_dp
                if cur_tw is not None and eff_tw_rate != 0.0:
                    cur_tw += eff_tw_rate * eff_dp
                if cur_gap is not None and eff_gap_rate != 0.0:
                    cur_gap += eff_gap_rate * eff_dp
                obj_after = obj_cand
            else:
                obj_after = obj_stage
                eff_dp = 0.0

            stage_history.append(
                {
                    "stage": int(stage_i),
                    "alpha_rad_s": float(alpha_val),
                    "objective_before": obj_stage,
                    "objective_after": obj_after,
                    "grad_j": grad_j,
                    "delta_p_m": eff_dp,
                    "accepted": bool(accepted),
                    "drc_legal": bool(proj["drc_legal"]),
                    "min_det_ratio": float(proj["min_det_ratio"]),
                    "prefix_hit_rate": float(sw_cand.prefix_hit_rate),
                    "saved_factorizations": int(sw_cand.saved_factorizations),
                }
            )

        # Mandatory final full-wave real-frequency signoff at alpha == 0.0 + Poynting check!
        final_sweep = cur_model.sweep_affine_krylov(
            freqs, max_anchors=max_anchors, prefix_v_real=prev_v_real
        )
        final_obj = float(np.mean(np.abs(final_sweep.s_matrices[freqs > 0.0, 0, 0]) ** 2))
        return {
            "final_model": cur_model,
            "final_sweep": final_sweep,
            "homotopy_schedule_rad_s": sched,
            "final_alpha_rad_s": float(sched[-1]),
            "initial_objective_s11_l2": init_obj,
            "final_objective_s11_l2": final_obj,
            "total_delta_p_m": float(cur_p),
            "drc_all_legal": bool(drc_all_legal),
            "min_det_ratio": float(min_det_seen),
            "final_real_freq_poynting_passed": bool(final_sweep.poynting_audit.passed),
            "final_poynting_residual": float(final_sweep.poynting_audit.max_power_balance_residual),
            "final_trace_width_m": float(cur_tw) if cur_tw is not None else None,
            "final_coupling_gap_m": float(cur_gap) if cur_gap is not None else None,
            "stages": stage_history,
        }

    def solve_incremental_woodbury(
        self,
        freq_hz: float,
        local_free_dofs: np.ndarray,
        delta_a_local: np.ndarray,
        *,
        baseline_cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Woodbury low-rank incremental update (`k <= 300` modified DOFs) via Rust `faer`."""
        ld = np.asarray(local_free_dofs, dtype=np.int64)
        k = int(ld.size)
        if k > 300:
            raise ValueError(f"Woodbury route targets k <= 300 DOFs, got k={k}; use Schur hotbox")
        delta = np.asarray(delta_a_local, dtype=np.complex128)
        if baseline_cache is None:
            base = self.solve_direct_ruiz(freq_hz, precision="c64_direct")
            a0 = base["a_mat"]
            x0 = base["x"]
            cp, ri, vals = _full_sym_csr_to_upper_csc(a0)
            e_loc = np.zeros((self.n_free, k), dtype=np.float64)
            for idx, gd in enumerate(ld):
                e_loc[int(gd), idx] = 1.0
            res_u = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
                self.n_free,
                cp,
                ri,
                np.ascontiguousarray(vals.real, dtype=np.float64),
                np.ascontiguousarray(vals.imag, dtype=np.float64),
                e_loc,
                np.zeros_like(e_loc),
                "c64_direct",
                8,
                1.0e-12,
                6,
            )
            yu = np.asarray(res_u["x_re"], dtype=np.float64) + 1j * np.asarray(
                res_u["x_im"], dtype=np.float64
            )
        else:
            x0 = baseline_cache["x0"]
            yu = baseline_cache["yu"]

        xr, xi = _helm_core.woodbury_update_sym_rs(
            ld,
            np.ascontiguousarray(delta.real, dtype=np.float64),
            np.ascontiguousarray(delta.imag, dtype=np.float64),
            np.ascontiguousarray(x0.real, dtype=np.float64),
            np.ascontiguousarray(x0.imag, dtype=np.float64),
            np.ascontiguousarray(yu.real, dtype=np.float64),
            np.ascontiguousarray(yu.imag, dtype=np.float64),
        )
        x_new = np.asarray(xr, dtype=np.float64) + 1j * np.asarray(xi, dtype=np.float64)
        s_new = self.postprocess_s(freq_hz, x_new)
        return {"x": x_new, "s": s_new, "x0": x0, "yu": yu}

    def solve_incremental_schur_hotbox(
        self,
        freq_hz: float,
        hotbox_free_dofs: np.ndarray,
        delta_a_hot: np.ndarray,
        *,
        use_mkl_if_available: bool = True,
        rfjit_cache_dir: str | Path | None = None,
        cache_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Dense complex-symmetric Schur hotbox update (`S_bg + S_hot`) via Rust `faer`/MKL.

        Supports optional content-addressed `.rfjit` `mmap` caching of `S_bg` (`N26`) and
        factors the interior background block `A_II` strictly once (reused for back-substitution).
        """
        hot_dofs = np.unique(np.asarray(hotbox_free_dofs, dtype=np.int64))
        m = int(hot_dofs.size)
        is_hot = np.zeros(self.n_free, dtype=bool)
        is_hot[hot_dofs] = True
        bg_dofs = np.flatnonzero(~is_hot).astype(np.int64)
        perm = np.concatenate([bg_dofs, hot_dofs])
        n_bg = int(bg_dofs.size)

        a0, _ = self.assemble_at(freq_hz)
        b0 = self.port_rhs_at(freq_hz)
        a_perm = a0[perm, :][:, perm].tocsr()
        b_perm = b0[perm, :]

        # Check optional content-addressed .rfjit mmap cache for S_bg
        rfjit_cache = RfJitSchurCache(rfjit_cache_dir) if rfjit_cache_dir is not None else None
        cache_key: str | None = None
        cache_hit = False
        s_bg: np.ndarray | None = None
        schur_backend = "faer_sparse"
        if rfjit_cache is not None:
            cache_key = compute_rfjit_key(
                freq_hz=float(freq_hz),
                n_free=int(self.n_free),
                bg_dofs=bg_dofs,
                hot_dofs=hot_dofs,
                a_bg_csr=a_perm,
                b_rhs=b_perm,
                metadata=cache_metadata,
            )
            loaded = rfjit_cache.load(cache_key, expected_shape=(m, m))
            if loaded is not None:
                s_bg_mm, manifest = loaded
                s_bg = np.array(s_bg_mm, dtype=np.complex128, copy=True)
                del s_bg_mm
                schur_backend = f"{manifest.get('backend', 'faer_sparse')}+rfjit_mmap"
                cache_hit = True

        if s_bg is None:
            # Extract static background Schur complement S_bg = A_GG - A_GI A_II^{-1} A_IG
            cp, ri, vals = _full_sym_csr_to_upper_csc(a_perm)
            mkl_path = get_mkl_rt_path() if use_mkl_if_available else None
            schur_res = _helm_core.extract_dense_schur_sym_rs(
                self.n_free,
                cp,
                ri,
                np.ascontiguousarray(vals.real, dtype=np.float64),
                np.ascontiguousarray(vals.imag, dtype=np.float64),
                m,
                mkl_path,
            )
            s_bg = np.asarray(schur_res["s_re"], dtype=np.float64) + 1j * np.asarray(
                schur_res["s_im"], dtype=np.float64
            )
            schur_backend = str(schur_res["backend"])
            if rfjit_cache is not None and cache_key is not None:
                rfjit_cache.save(cache_key, s_bg, backend=schur_backend, freq_hz=float(freq_hz))

        s_hot = np.asarray(delta_a_hot, dtype=np.complex128)

        # Warm .rfjit companion sidecar skips A_II sparse factorization completely
        if cache_hit and rfjit_cache is not None and cache_key is not None and n_bg > 0:
            hotbox_op = rfjit_cache.load_hotbox_factors(cache_key, n_bg, m, self.n_ports)
            if hotbox_op is not None:
                x_bg_0, w_bg, b_gamma = hotbox_op
                xgr, xgi = _helm_core.solve_schur_hotbox_rs(
                    np.ascontiguousarray(s_bg.real, dtype=np.float64),
                    np.ascontiguousarray(s_bg.imag, dtype=np.float64),
                    np.ascontiguousarray(s_hot.real, dtype=np.float64),
                    np.ascontiguousarray(s_hot.imag, dtype=np.float64),
                    np.ascontiguousarray(b_gamma.real, dtype=np.float64),
                    np.ascontiguousarray(b_gamma.imag, dtype=np.float64),
                )
                x_hot = np.asarray(xgr, dtype=np.float64) + 1j * np.asarray(xgi, dtype=np.float64)
                x_full = np.zeros((self.n_free, self.n_ports), dtype=np.complex128)
                x_full[hot_dofs, :] = x_hot
                x_full[bg_dofs, :] = x_bg_0 - w_bg @ x_hot
                return {
                    "x": x_full,
                    "s": self.postprocess_s(freq_hz, x_full),
                    "schur_backend": schur_backend,
                    "s_bg": s_bg,
                    "rfjit_cache_hit": cache_hit,
                    "rfjit_key": cache_key,
                }

        # Factor A_II EXACTLY ONCE and reuse for RHS condensation, op cache, and back-substitution!
        b_bg = b_perm[:n_bg, :]
        b_hot = b_perm[n_bg:, :]
        pool_ii: Any = None
        x_bg_0_cold: np.ndarray | None = None
        w_bg_cold: np.ndarray | None = None
        if n_bg > 0:
            a_ii = a_perm[:n_bg, :n_bg].tocsr()
            a_gi = a_perm[n_bg:, :n_bg].tocsr()
            cp_ii, ri_ii, v_ii = _full_sym_csr_to_upper_csc(a_ii)
            pool_ii = _build_sym_anchor_pool(
                n_bg,
                cp_ii,
                ri_ii,
                "c64_direct",
                4,
                1.0e-12,
                6,
                use_mkl_if_available=use_mkl_if_available,
            )
            pool_ii.factorize_anchor(
                np.ascontiguousarray(v_ii.real, dtype=np.float64),
                np.ascontiguousarray(v_ii.imag, dtype=np.float64),
            )
            res_bg = pool_ii.solve_rhs(
                np.ascontiguousarray(b_bg.real, dtype=np.float64),
                np.ascontiguousarray(b_bg.imag, dtype=np.float64),
            )
            x_bg_0 = np.asarray(res_bg["x_re"], dtype=np.float64) + 1j * np.asarray(
                res_bg["x_im"], dtype=np.float64
            )
            x_bg_0_cold = x_bg_0
            b_gamma = b_hot - a_gi @ x_bg_0
            if (
                rfjit_cache is not None
                and cache_key is not None
                and n_bg * m <= 2_000_000
            ):
                a_ig_dense = a_perm[:n_bg, n_bg:].toarray()
                res_w = pool_ii.solve_rhs(
                    np.ascontiguousarray(a_ig_dense.real, dtype=np.float64),
                    np.ascontiguousarray(a_ig_dense.imag, dtype=np.float64),
                )
                w_bg_cold = np.asarray(res_w["x_re"], dtype=np.float64) + 1j * np.asarray(
                    res_w["x_im"], dtype=np.float64
                )
                rfjit_cache.save_hotbox_factors(cache_key, x_bg_0, w_bg_cold, b_gamma)
        else:
            b_gamma = b_hot

        # Solve condensed hotbox (S_bg + S_hot) X_G = b_gamma in pure-Rust faer dense LU
        xgr, xgi = _helm_core.solve_schur_hotbox_rs(
            np.ascontiguousarray(s_bg.real, dtype=np.float64),
            np.ascontiguousarray(s_bg.imag, dtype=np.float64),
            np.ascontiguousarray(s_hot.real, dtype=np.float64),
            np.ascontiguousarray(s_hot.imag, dtype=np.float64),
            np.ascontiguousarray(b_gamma.real, dtype=np.float64),
            np.ascontiguousarray(b_gamma.imag, dtype=np.float64),
        )
        x_hot = np.asarray(xgr, dtype=np.float64) + 1j * np.asarray(xgi, dtype=np.float64)

        # Back-substitute interior background DOFs reusing the already-factorized A_II pool!
        x_full = np.zeros((self.n_free, self.n_ports), dtype=np.complex128)
        x_full[hot_dofs, :] = x_hot
        if n_bg > 0 and pool_ii is not None:
            if w_bg_cold is not None and x_bg_0_cold is not None:
                pool_ii.clear()
                x_full[bg_dofs, :] = x_bg_0_cold - w_bg_cold @ x_hot
            else:
                a_ig = a_perm[:n_bg, n_bg:].tocsr()
                rhs_i = b_bg - a_ig @ x_hot
                res_i = pool_ii.solve_rhs(
                    np.ascontiguousarray(rhs_i.real, dtype=np.float64),
                    np.ascontiguousarray(rhs_i.imag, dtype=np.float64),
                )
                pool_ii.clear()
                x_bg = np.asarray(res_i["x_re"], dtype=np.float64) + 1j * np.asarray(
                    res_i["x_im"], dtype=np.float64
                )
                x_full[bg_dofs, :] = x_bg

        return {
            "x": x_full,
            "s": self.postprocess_s(freq_hz, x_full),
            "schur_backend": schur_backend,
            "s_bg": s_bg,
            "rfjit_cache_hit": cache_hit,
            "rfjit_key": cache_key,
        }


def list_sparse_direct_backends() -> dict[str, Any]:
    """Return honest capability metadata for all `SparseDirectBackend` targets."""
    return dict(_helm_core.list_sparse_direct_backends_rs())


def project_2p5d_drc_and_ale_cbf(
    verts_2d_m: np.ndarray,
    tris: np.ndarray,
    disp_2d_m: np.ndarray,
    *,
    param_delta: float | None = None,
    trace_width_m: float | None = None,
    coupling_gap_m: float | None = None,
    trace_width_rate: float = 0.0,
    coupling_gap_rate: float = 0.0,
    min_trace_width_m: float = 1.0e-4,
    min_space_m: float = 1.0e-4,
    min_det_ratio: float = 0.25,
    max_bisect: int = 24,
) -> dict[str, Any]:
    """2.5D Continuous-Geometry DRC projection + Rust ALE-CBF Jacobian guard (`ABS-006`).

    Enforces:
    1. Physical fabrication DRC limits (`trace_width >= min_trace_width_m`,
       `coupling_gap >= min_space_m`, and zero boundary-wall crossovers);
    2. Element-wise Jacobian barrier `det(J_K) / det(J_{K,0}) >= min_det_ratio` (`0.25`)
       using pure-Rust `_helm_core.extrude_tri_mesh_dompierre_rs` +
       `_helm_core.ale_cbf_morph_and_check` (guaranteed zero inverted prisms!).
    """
    v_ref = np.ascontiguousarray(verts_2d_m, dtype=np.float64)
    t_arr = np.ascontiguousarray(tris, dtype=np.int64)
    d_raw = np.ascontiguousarray(disp_2d_m, dtype=np.float64)
    if v_ref.shape != d_raw.shape or v_ref.ndim != 2 or v_ref.shape[1] != 2:
        raise ValueError("verts_2d_m and disp_2d_m must both have shape (Nv, 2)")

    # 1. DRC linear step scaling for trace width, coupling gap, and bounding box confinement
    beta_drc = 1.0
    max_disp = float(np.max(np.linalg.norm(d_raw, axis=1))) if d_raw.size > 0 else 0.0
    if max_disp > 0.0 or (param_delta is not None and param_delta != 0.0):
        x_lo, x_hi = float(np.min(v_ref[:, 0])), float(np.max(v_ref[:, 0]))
        y_lo, y_hi = float(np.min(v_ref[:, 1])), float(np.max(v_ref[:, 1]))
        if param_delta is not None:
            signed_disp = float(param_delta)
        else:
            # Preserve signed geometric expansion (+) vs contraction (-) from displacement field!
            v_mid = np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)], dtype=np.float64)
            span_xy = max(x_hi - x_lo, y_hi - y_lo, 1.0e-12)
            outward = float(np.sum((v_ref - v_mid) * d_raw))
            if abs(outward) > 1.0e-18 * span_xy * max_disp:
                sign_d = 1.0 if outward > 0.0 else -1.0
                dx_min = float(np.min(d_raw[:, 0]))
                dx_max = float(np.max(d_raw[:, 0]))
                dy_min = float(np.min(d_raw[:, 1]))
                dy_max = float(np.max(d_raw[:, 1]))
                # Symmetric two-sided edge motion spans (dx_max - dx_min) = 2 * single-side shift
                opp_x = (dx_min < -1.0e-12 * max_disp) and (dx_max > 1.0e-12 * max_disp)
                opp_y = (dy_min < -1.0e-12 * max_disp) and (dy_max > 1.0e-12 * max_disp)
                mag_d = max(
                    max_disp,
                    (dx_max - dx_min) if opp_x else 0.0,
                    (dy_max - dy_min) if opp_y else 0.0,
                )
                signed_disp = sign_d * mag_d
            else:
                idx_dom = int(np.argmax(np.abs(d_raw)))
                sign_d = 1.0 if float(d_raw.ravel()[idx_dom]) >= 0.0 else -1.0
                signed_disp = sign_d * max_disp

        if trace_width_m is not None and trace_width_rate != 0.0:
            d_tw = float(trace_width_rate) * signed_disp
            if trace_width_m + d_tw < min_trace_width_m:
                avail = max(0.0, float(trace_width_m) - float(min_trace_width_m))
                beta_drc = min(beta_drc, avail / max(abs(d_tw), 1.0e-30))
        if coupling_gap_m is not None and coupling_gap_rate != 0.0:
            d_gap = float(coupling_gap_rate) * signed_disp
            if coupling_gap_m + d_gap < min_space_m:
                avail = max(0.0, float(coupling_gap_m) - float(min_space_m))
                beta_drc = min(beta_drc, avail / max(abs(d_gap), 1.0e-30))

        wall_margin = 0.25 * min(float(min_space_m), 0.1 * min(x_hi - x_lo, y_hi - y_lo))
        for vi in range(v_ref.shape[0]):
            dx, dy = float(d_raw[vi, 0]), float(d_raw[vi, 1])
            if dx == 0.0 and dy == 0.0:
                continue
            vx, vy = float(v_ref[vi, 0]), float(v_ref[vi, 1])
            if vx + beta_drc * dx < x_lo + wall_margin and dx < 0.0:
                beta_drc = min(beta_drc, max(0.0, (vx - (x_lo + wall_margin)) / (-dx)))
            if vx + beta_drc * dx > x_hi - wall_margin and dx > 0.0:
                beta_drc = min(beta_drc, max(0.0, ((x_hi - wall_margin) - vx) / dx))
            if vy + beta_drc * dy < y_lo + wall_margin and dy < 0.0:
                beta_drc = min(beta_drc, max(0.0, (vy - (y_lo + wall_margin)) / (-dy)))
            if vy + beta_drc * dy > y_hi - wall_margin and dy > 0.0:
                beta_drc = min(beta_drc, max(0.0, ((y_hi - wall_margin) - vy) / dy))

    beta_drc = float(max(0.0, min(1.0, beta_drc)))
    d_drc = beta_drc * d_raw

    # 2. Lift 2D triangulation into a conforming 1-layer 3D tet mesh & call Rust ALE-CBF!
    span = max(
        float(np.max(v_ref[:, 0]) - np.min(v_ref[:, 0])),
        float(np.max(v_ref[:, 1]) - np.min(v_ref[:, 1])),
        1.0e-3,
    )
    levels = np.array([0.0, 0.1 * span], dtype=np.float64)
    ext = _helm_core.extrude_tri_mesh_dompierre_rs(v_ref, t_arr, levels, None, 2)
    verts_3d = np.ascontiguousarray(ext["vertices"], dtype=np.float64)
    tets_3d = np.ascontiguousarray(ext["tets"], dtype=np.int64)
    n_v2 = int(v_ref.shape[0])
    disp_3d = np.zeros_like(verts_3d)
    disp_3d[:n_v2, :2] = d_drc
    disp_3d[n_v2 : 2 * n_v2, :2] = d_drc

    v_morphed_raw, beta_cbf_raw, min_dr_raw = _helm_core.ale_cbf_morph_and_check(
        verts_3d,
        tets_3d,
        disp_3d,
        float(min_det_ratio),
        int(max_bisect),
    )
    v_morphed_3d = np.asarray(v_morphed_raw, dtype=np.float64)
    v_new_2d = np.ascontiguousarray(v_morphed_3d[:n_v2, :2], dtype=np.float64)
    beta_cbf = float(beta_cbf_raw)
    min_dr = float(min_dr_raw)
    n_inv = 0 if min_dr > 0.0 else 1

    return {
        "verts_2d_new": v_new_2d,
        "step_scale_drc": beta_drc,
        "step_scale_cbf": beta_cbf,
        "step_scale_total": float(beta_drc * beta_cbf),
        "min_det_ratio": min_dr,
        "n_inverted": n_inv,
        "drc_legal": bool(n_inv == 0 and min_dr >= float(min_det_ratio) - 1.0e-9),
    }


def evaluate_and_optimize_etch_corners(
    case: str,
    freqs_hz: np.ndarray,
    *,
    delta_um: float = 15.0,
    out_dir: str | Path | None = None,
    optimize_steps: int = 2,
    min_trace_width_m: float = 1.0e-4,
    min_space_m: float = 1.0e-4,
    spec_overrides: Mapping[str, Any] | None = None,
    max_anchors: int = 6,
    backend: str = "auto",
    deterministic: bool = False,
    layout_file: str | Path | None = None,
) -> dict[str, Any]:
    """3-Corner (`-Delta, 0, +Delta`) Etch Minimax & independent 3-mesh check (`ABS-009`).

    1. Evaluates smooth LogSumExp Minimax across 3 independently rebuilt fresh meshes
       (`-delta_um`, `0`, `+delta_um`) using buffer-ring nominal gradients (coupled lines) or
       corner slope (single traces) subject to explicit min-width/min-space DRC lower bounds;
    2. Performs mandatory final Poynting balance verification on all 3 independent fresh meshes;
    3. Optionally writes `nominal.s2p`, `corner_minus.s2p`, `corner_plus.s2p`, and
       `corner_manifest.json` (`schema_version="1.0"`, verifiable by `rfauto-contract 1.0.0`).
    """
    import json

    from rfauto_helm.io.neutral_contract import write_touchstone
    from rfauto_helm.spi import SParamData

    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    rf_mask = freqs > 0.0
    if int(np.sum(rf_mask)) < 2:
        raise ValueError("Require at least 2 positive RF frequencies for etch corner evaluation")
    delta_m = abs(float(delta_um)) * 1.0e-6
    ov = dict(spec_overrides) if spec_overrides is not None else {}
    if layout_file is not None or ov.get("layout_file") is not None:
        raise ValueError(
            "--etch-corners-um is not supported with --layout-file; use a parametric board case "
            "('microstrip_50ohm' or 'coupled_filter')."
        )
    if case not in (
        "microstrip_50ohm",
        "prism_microstrip_50ohm",
        "stripline_50ohm",
        "prism_stripline_50ohm",
        "coupled_filter",
        "prism_coupled_filter",
    ):
        raise ValueError(
            "--etch-corners-um is only supported for 'microstrip_50ohm', 'stripline_50ohm', "
            f"and 'coupled_filter', got {case!r}."
        )
    is_coupled = case in ("coupled_filter", "prism_coupled_filter")
    is_stripline = case in ("stripline_50ohm", "prism_stripline_50ohm")
    base_tw = float(
        ov.get("trace_width_m", 0.0010 if is_coupled else (0.0005 if is_stripline else 0.0011))
    )
    base_gap = float(ov.get("coupling_gap_m", 0.0005))

    def _build_fresh_board(tw_m: float, gap_m: float) -> tuple[PrismBoardModel, np.ndarray | None]:
        cur_ov = dict(ov)
        cur_ov["trace_width_m"] = float(tw_m)
        if is_coupled:
            cur_ov["coupling_gap_m"] = float(gap_m)
            allowed = {
                "board_width_m",
                "trace_width_m",
                "coupling_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "z0_ohms",
                "port_z0_ohm",
            }
            return build_prism_coupled_filter(**{k: v for k, v in cur_ov.items() if k in allowed})
        if is_stripline:
            allowed_sl = {
                "width_m",
                "height_m",
                "b_ground_spacing_m",
                "board_width_m",
                "trace_width_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "nx",
                "ny",
                "copper_thickness_m",
                "sigma_s_per_m",
                "use_gstc_copper",
                "rough_top_area_ratio",
                "rough_bot_area_ratio",
                "z0_ohms",
                "port_z0_ohm",
            }
            return (
                build_prism_stripline_50ohm(**{k: v for k, v in cur_ov.items() if k in allowed_sl}),
                None,
            )
        allowed_ms = {
            "board_width_m",
            "trace_width_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "rough_top_area_ratio",
            "rough_bot_area_ratio",
            "pml_sigma_z",
            "pml_thickness_m",
            "eps_snap_m",
            "use_snap_cdt",
            "use_voronoi_lfs",
            "lfs_scale",
            "use_edge_grading",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        # Inherit the same default mesh settings (edge grading / snap CDT) as run_board_case
        return (
            build_prism_microstrip_50ohm(**{k: v for k, v in cur_ov.items() if k in allowed_ms}),
            None,
        )

    def _corner_objective(s_mats: np.ndarray) -> float:
        return float(np.max(np.abs(s_mats[rf_mask, 0, 0])))

    def _smooth_minimax(vals: Sequence[float], tau: float = 25.0) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        m = float(np.max(arr))
        return m + float(np.log(np.mean(np.exp(tau * (arr - m))))) / tau

    # Step 1: Baseline 3-corner check & buffer-ring Minimax optimization steps
    cur_tw = base_tw
    cur_gap = base_gap
    history: list[dict[str, Any]] = []

    def _eval_3_corners_fresh(tw_nom: float, gap_nom: float) -> dict[str, Any]:
        # Under-etch (+delta per edge => width + 2*delta, gap - 2*delta)
        # Over-etch  (-delta per edge => width - 2*delta, gap + 2*delta)
        corners_spec = [
            ("etch_minus", max(min_trace_width_m, tw_nom - 2.0 * delta_m), gap_nom + 2.0 * delta_m),
            ("nominal", tw_nom, gap_nom),
            ("etch_plus", tw_nom + 2.0 * delta_m, max(min_space_m, gap_nom - 2.0 * delta_m)),
        ]
        results: dict[str, Any] = {}
        for cid, tw_c, gap_c in corners_spec:
            mod_c, vel_c = _build_fresh_board(tw_c, gap_c)
            if deterministic:
                from rfauto_helm.backends.determinism import deterministic_execution

                with deterministic_execution(True):
                    sw_c = mod_c.sweep_affine_krylov(
                        freqs, max_anchors=max_anchors, backend=backend
                    )
            else:
                sw_c = mod_c.sweep_affine_krylov(
                    freqs, max_anchors=max_anchors, backend=backend
                )
            results[cid] = {
                "model": mod_c,
                "vel": vel_c,
                "sweep": sw_c,
                "trace_width_m": tw_c,
                "coupling_gap_m": gap_c,
                "worst_abs_s11": _corner_objective(sw_c.s_matrices),
                "poynting_passed": bool(sw_c.poynting_audit.passed),
                "poynting_residual": float(sw_c.poynting_audit.max_power_balance_residual),
            }
        objs = [results[k]["worst_abs_s11"] for k in ("etch_minus", "nominal", "etch_plus")]
        return {
            "corners": results,
            "worst_corner_s11": float(max(objs)),
            "smooth_minimax_s11": _smooth_minimax(objs),
        }

    base_eval = _eval_3_corners_fresh(cur_tw, cur_gap)
    best_eval = base_eval
    best_tw, best_gap = cur_tw, cur_gap
    history.append(
        {
            "iter": 0,
            "trace_width_m": cur_tw,
            "coupling_gap_m": cur_gap,
            "worst_corner_s11": base_eval["worst_corner_s11"],
            "smooth_minimax_s11": base_eval["smooth_minimax_s11"],
        }
    )

    f_mid = float(freqs[rf_mask][int(np.sum(rf_mask)) // 2])
    for it in range(1, max(0, int(optimize_steps)) + 1):
        # Use buffer-ring gradient on nominal + worst corner to pick DRC-safe centering direction
        nom_c = best_eval["corners"]["nominal"]
        mod_nom: PrismBoardModel = nom_c["model"]
        vel_nom: np.ndarray | None = nom_c["vel"]
        step_dir = 0.0
        if vel_nom is not None:
            direct_nom = mod_nom.solve_direct_ruiz(
                f_mid, precision="c64_direct", backend=backend
            )
            g_nom = mod_nom.compute_buffer_ring_gradient(f_mid, direct_nom["x"], vel_nom)
            ds11 = complex(g_nom["dS_dp"][0, 0])
            grad_s11 = float(np.real(np.conj(direct_nom["s"][0, 0]) * ds11))
            step_dir = -1.0 if grad_s11 >= 0.0 else 1.0
        else:
            # Direction from etch_plus vs etch_minus worst-corner slope (zero extra solve!)
            s_plus = best_eval["corners"]["etch_plus"]["worst_abs_s11"]
            s_minus = best_eval["corners"]["etch_minus"]["worst_abs_s11"]
            step_dir = -1.0 if s_plus >= s_minus else 1.0

        step_mag = 1.5 * delta_m / float(it)
        if is_coupled:
            cand_tw = best_tw
            cand_gap = max(min_space_m + 2.0 * delta_m, best_gap + step_dir * step_mag)
        else:
            cand_tw = max(min_trace_width_m + 2.0 * delta_m, best_tw + step_dir * step_mag)
            cand_gap = best_gap

        cand_eval = _eval_3_corners_fresh(cand_tw, cand_gap)
        improved = cand_eval["worst_corner_s11"] <= best_eval["worst_corner_s11"]
        if improved:
            best_eval = cand_eval
            best_tw, best_gap = cand_tw, cand_gap
        history.append(
            {
                "iter": int(it),
                "trace_width_m": cand_tw,
                "coupling_gap_m": cand_gap,
                "worst_corner_s11": cand_eval["worst_corner_s11"],
                "smooth_minimax_s11": cand_eval["smooth_minimax_s11"],
                "accepted": bool(improved),
            }
        )

    # Step 2: Export rfauto-contract compatible corner_manifest.json + 3 independent .s2p files
    manifest_path_str: str | None = None
    manifest_obj: dict[str, Any] | None = None
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        corners_meta: list[dict[str, Any]] = []
        file_map = {
            "nominal": "nominal.s2p",
            "etch_minus": "corner_minus.s2p",
            "etch_plus": "corner_plus.s2p",
        }
        for cid, fname in file_map.items():
            c_rec = best_eval["corners"][cid]
            mod_c = c_rec["model"]
            sw_c = c_rec["sweep"]
            sp_c = SParamData(
                freqs_hz=sw_c.freqs_hz,
                s_matrix=sw_c.s_matrices,
                port_z=np.full(mod_c.n_ports, mod_c.z0_ohms, dtype=np.float64),
                source=f"rfauto-helm:etch_corner:{case}:{cid}",
            )
            write_touchstone(od / fname, sp_c)
            if cid != "nominal":
                corners_meta.append(
                    {
                        "id": cid,
                        "path": fname,
                        "params": {
                            "etch_delta_um": float(-delta_um if cid == "etch_minus" else delta_um),
                            "trace_width_m": float(c_rec["trace_width_m"]),
                            "coupling_gap_m": float(c_rec["coupling_gap_m"]),
                        },
                    }
                )
        manifest_obj = {
            "schema_version": "1.0",
            "source": "rfauto-helm",
            "nominal_path": "nominal.s2p",
            "corners": corners_meta,
        }
        mp = od / "corner_manifest.json"
        mp.write_text(json.dumps(manifest_obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        manifest_path_str = str(mp)

    all_poy_ok = all(
        bool(best_eval["corners"][k]["poynting_passed"])
        for k in ("etch_minus", "nominal", "etch_plus")
    )
    return {
        "case": case,
        "delta_um": float(delta_um),
        "independent_meshes_verified": 3,
        "all_corners_poynting_passed": all_poy_ok,
        "baseline_worst_corner_s11": float(base_eval["worst_corner_s11"]),
        "final_worst_corner_s11": float(best_eval["worst_corner_s11"]),
        "final_smooth_minimax_s11": float(best_eval["smooth_minimax_s11"]),
        "final_trace_width_m": float(best_tw),
        "final_coupling_gap_m": float(best_gap),
        "manifest_path": manifest_path_str,
        "manifest": manifest_obj,
        "corners_summary": {
            cid: {
                "trace_width_m": float(best_eval["corners"][cid]["trace_width_m"]),
                "coupling_gap_m": float(best_eval["corners"][cid]["coupling_gap_m"]),
                "worst_abs_s11": float(best_eval["corners"][cid]["worst_abs_s11"]),
                "poynting_passed": bool(best_eval["corners"][cid]["poynting_passed"]),
                "poynting_residual": float(best_eval["corners"][cid]["poynting_residual"]),
                "n_2d_tris": int(best_eval["corners"][cid]["model"].tris.shape[0]),
            }
            for cid in ("etch_minus", "nominal", "etch_plus")
        },
        "history": history,
    }


# ---------------------------------------------------------------------------
# Canonical Board-Level 2.5D Prism Builders (Waveguide, Stripline, Microstrip, Coupled Filter)
# ---------------------------------------------------------------------------


def _build_port_vertical_mode_vector(
    raw: dict[str, Any],
    verts_2d_m: np.ndarray,
    y_target_m: float,
    x_profile_fn: Any,
    layer_indices: Sequence[int],
    z_planes_m: np.ndarray,
    layer_pz: np.ndarray,
) -> np.ndarray:
    """Assemble exact 1D/2D port reaction mode vector `v_p = int_port E_mode * N_i dS` on `y=const`.

    For TE10 waveguide or TEM parallel-plate/stripline (`E_mode = f(x) z_hat`), integrates
    against vertical prism DOFs `phi_m(x) * (1/hz_hat) * z_hat` along the 1D port edge `y=const`
    and normalizes so `int_port |E_mode|^2 dA_hat == 1.0`.
    """
    n_vec = int(raw["n_vec_dofs"])
    n_v = int(raw["n_2d_verts"])
    n_e = int(raw["n_2d_edges"])
    edges_2d = np.asarray(raw["edges_2d"], dtype=np.int64)
    prism_dofs = raw["prism_dofs"]
    n_t = int(raw["n_2d_tris"])

    # Locate 1D boundary edges lying on y == y_target_m
    y_span = float(np.max(verts_2d_m[:, 1]) - np.min(verts_2d_m[:, 1]))
    tol = 1.0e-8 * max(y_span, 1.0)
    port_edges: list[tuple[int, int, int]] = []
    for eid in range(n_e):
        va, vb = int(edges_2d[eid, 0]), int(edges_2d[eid, 1])
        if (
            abs(verts_2d_m[va, 1] - y_target_m) <= tol
            and abs(verts_2d_m[vb, 1] - y_target_m) <= tol
        ):
            port_edges.append((eid, va, vb))

    # Extract vertical l=0 DOF mapping for each layer from prism_dofs
    # Remember in prism_2p5d.rs: vertical l=0 DOFs for triangle t are the first 6 vertical DOFs
    # (3 vertices + 3 edges) immediately after horizontal DOFs (16 for p_z=1, 24 for p_z=2)!
    # Even simpler: map directly from any prism touching vertex/edge!
    vert_dof_v: dict[tuple[int, int], int] = {}
    vert_dof_e: dict[tuple[int, int], int] = {}
    tris = np.empty((n_t, 3), dtype=np.int64)
    _ = tris  # use edge lookup from raw
    # Reconstruct per-layer l=0 vertical DOF IDs cleanly via prism_dofs layout
    # Note: In assemble_prism_2p5d_core, vertical DOFs are allocated sequentially right after
    # all plane horizontal DOFs + layer_h_mid DOFs; we can recover them directly from prism_dofs!
    # Wait: better to extract directly via (va, vb, eid) matching prism vertices/edges!
    # We know for each layer ell, prism (ell * n_t + ti) has:
    # nh = 24 if pz == 2 else 16; vertical l=0 block is prism_dofs[nh .. nh+6]:
    # [vd(t0), vd(t1), vd(t2), vd(n_v + te0), vd(n_v + te1), vd(n_v + te2)]!
    v_vec = np.zeros(n_vec, dtype=np.float64)
    norm_sq = 0.0

    # 3-pt Gauss-Legendre on [0, 1]
    gl_t = [0.5 * (1.0 - math.sqrt(3.0 / 5.0)), 0.5, 0.5 * (1.0 + math.sqrt(3.0 / 5.0))]
    gl_w = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0]

    # Build vertex/edge -> l=0 vertical DOF lookup per layer using prism_dofs + edges_2d
    # Wait: each layer's l=0 vertical DOFs are contiguous `[base .. base + n_v + n_e]`!
    # Let's verify exact `base` for each layer directly from `raw`:
    # Grab min vertical DOF in layer ell: vertex v -> base_ell + v, edge e -> base_ell + n_v + e.
    layer_base_vd: dict[int, int] = {}
    for ell in layer_indices:
        nh = 24 if int(layer_pz[ell]) == 2 else 16
        min_d = min(int(prism_dofs[ell * n_t + ti][nh + k]) for ti in range(n_t) for k in range(3))
        layer_base_vd[ell] = min_d
        for v in range(n_v):
            vert_dof_v[(ell, v)] = min_d + v
        for e in range(n_e):
            vert_dof_e[(ell, e)] = min_d + n_v + e

    for ell in layer_indices:
        hz_hat = (z_planes_m[ell + 1] - z_planes_m[ell]) / L0_METERS
        for eid, va, vb in port_edges:
            xa = verts_2d_m[va, 0]
            xb = verts_2d_m[vb, 0]
            len_hat = abs(xb - xa) / L0_METERS
            for t_q, w_q in zip(gl_t, gl_w, strict=True):
                x_q = (1.0 - t_q) * xa + t_q * xb
                f_q = float(x_profile_fn(x_q))
                da_hat = w_q * len_hat * hz_hat
                norm_sq += f_q * f_q * da_hat
                # N_{m,0}^v = phi_m(x) * (1/hz_hat) z_hat; z-integral cancels hz_hat.
                phi_a = 1.0 - t_q
                phi_b = t_q
                phi_e = phi_a * phi_b
                w_1d = w_q * len_hat * f_q
                v_vec[vert_dof_v[(ell, va)]] += w_1d * phi_a
                v_vec[vert_dof_v[(ell, vb)]] += w_1d * phi_b
                v_vec[vert_dof_e[(ell, eid)]] += w_1d * phi_e

    if norm_sq <= 1.0e-30:
        raise ValueError(f"Port mode norm is zero on y={y_target_m}")
    v_vec /= math.sqrt(norm_sq)
    return v_vec


def _build_port_qtem_mode_vector(
    raw: dict[str, Any],
    verts_2d_m: np.ndarray,
    tris: np.ndarray,
    layers: Sequence[PrismLayerSpec],
    z_planes_m: np.ndarray,
    layer_pz: np.ndarray,
    pec_walls: Sequence[str],
    y_target_m: float,
    trace_x_range: tuple[float, float],
    trace_plane_idx: int = 1,
    *,
    compute_dielectric: bool = True,
    coplanar_gnd_x_ranges: Sequence[tuple[float, float]] = (),
    neg_trace_x_range: tuple[float, float] | None = None,
    normal_axis: Literal[0, 1] = 1,
) -> tuple[np.ndarray, float, float]:
    """Exact 2D inhomogeneous quasi-TEM port reaction vector on `coord[normal_axis] == y_target_m`.

    Supports single-ended microstrip (`phi_trace = 1`), coplanar waveguide with ground `cpwg_50ohm`
    (`coplanar_gnd_x_ranges` clamped to `phi = 0`), and 2-conductor differential odd-mode
    `diff_microstrip_100ohm` (`phi_+ = +0.5`, `phi_- = -0.5` via `neg_trace_x_range`).
    `normal_axis=1` selects `z=y_target_m` edges (transverse along `x`), and `normal_axis=0`
    selects `x=y_target_m` edges (transverse along `z`).
    Solves the 2D port Laplacians sparsely via `scipy.sparse.linalg.spsolve` (zero `.toarray()`),
    and skips the second dielectric `phie` solve when `compute_dielectric=False` (Port 2).
    """
    from scipy.sparse import linalg as spla
    col_n = int(normal_axis)
    if col_n not in (0, 1):
        raise ValueError(f"normal_axis must be 0 or 1, got {normal_axis!r}")
    col_t = 1 - col_n
    n_v = int(raw["n_2d_verts"])
    n_e = int(raw["n_2d_edges"])
    n_t = int(raw["n_2d_tris"])
    n_vec = int(raw["n_vec_dofs"])
    n_sc = int(raw["n_scalar_dofs"])
    edges = np.asarray(raw["edges_2d"], dtype=np.int64)
    pbe = raw["plane_bot_edge_dofs"]
    pte = raw["plane_top_edge_dofs"]
    lvd = raw["layer_vert_dofs"]
    pdofs = raw["prism_dofs"]

    edge_tri: dict[tuple[int, int], tuple[int, int]] = {}
    for ti in range(n_t):
        t = tris[ti]
        for k_loc, (a, b) in enumerate(((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))):
            u, v = (int(a), int(b)) if a < b else (int(b), int(a))
            edge_tri[(u, v)] = (ti, k_loc)

    y_span = float(np.max(verts_2d_m[:, col_n]) - np.min(verts_2d_m[:, col_n]))
    tol = 1.0e-8 * max(y_span, 1.0)
    port_edges = [
        (eid, int(edges[eid, 0]), int(edges[eid, 1]))
        for eid in range(n_e)
        if abs(verts_2d_m[edges[eid, 0], col_n] - y_target_m) <= tol
        and abs(verts_2d_m[edges[eid, 1], col_n] - y_target_m) <= tol
    ]
    if not port_edges:
        raise ValueError(
            f"No 2D boundary edges found on port plane axis={col_n} coord={y_target_m}"
        )

    gl_z = (-0.7745966692414834, 0.0, 0.7745966692414834)
    gl_w = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)

    rm: list[int] = []
    cm: list[int] = []
    v1m: list[float] = []
    vem: list[float] = []
    pset: set[int] = set()

    for ell, ly in enumerate(layers):
        pz = int(layer_pz[ell])
        hz = (float(z_planes_m[ell + 1]) - float(z_planes_m[ell])) / L0_METERS
        er = max(float(ly.eps_r), 1.0)
        nl, npsi = (3, 2) if pz == 2 else (2, 1)
        ill = np.zeros((nl, nl), dtype=np.float64)
        ipp = np.zeros((npsi, npsi), dtype=np.float64)
        for zq, wq in zip(gl_z, gl_w, strict=True):
            lv = (0.5 * (1.0 - zq), 0.5 * (1.0 + zq), 0.25 * (1.0 - zq * zq))[:nl]
            pv = (0.5, -0.5 * zq)[:npsi]
            for a in range(nl):
                for b in range(nl):
                    ill[a, b] += wq * lv[a] * lv[b] * (0.5 * hz)
            for a in range(npsi):
                for b in range(npsi):
                    ipp[a, b] += wq * pv[a] * pv[b] * (2.0 / hz)

        for eid, va, vb in port_edges:
            lh = abs(float(verts_2d_m[vb, col_t]) - float(verts_2d_m[va, col_t])) / L0_METERS
            if lh <= 1.0e-15:
                continue
            mx1 = ((1.0 / lh, 0.0), (0.0, 1.0 / (3.0 * lh)))
            hd = [
                (int(pte[ell][eid, 0]), int(pte[ell][eid, 1])),
                (int(pbe[ell + 1][eid, 0]), int(pbe[ell + 1][eid, 1])),
            ]
            if pz == 2:
                ti, k_loc = edge_tri[(va, vb)]
                pd = pdofs[ell * n_t + ti]
                hd.append((int(pd[16 + 2 * k_loc]), int(pd[16 + 2 * k_loc + 1])))
            for ka in range(nl):
                for kb in range(nl):
                    for ia in range(2):
                        for ib in range(2):
                            val = ill[ka, kb] * mx1[ia][ib]
                            if val != 0.0:
                                da, db = hd[ka][ia], hd[kb][ib]
                                pset.add(da)
                                pset.add(db)
                                rm.append(da)
                                cm.append(db)
                                v1m.append(val)
                                vem.append(er * val)

            mz1 = np.zeros((3, 3), dtype=np.float64)
            for zq, wq in zip(gl_z, gl_w, strict=True):
                tq = 0.5 * (zq + 1.0)
                ph = (1.0 - tq, tq, tq * (1.0 - tq))
                for a in range(3):
                    for b in range(3):
                        mz1[a, b] += (0.5 * wq * lh) * ph[a] * ph[b]
            for la in range(npsi):
                vda = (
                    int(lvd[ell][la][va]),
                    int(lvd[ell][la][vb]),
                    int(lvd[ell][la][n_v + eid]),
                )
                for lb in range(npsi):
                    vdb = (
                        int(lvd[ell][lb][va]),
                        int(lvd[ell][lb][vb]),
                        int(lvd[ell][lb][n_v + eid]),
                    )
                    for a in range(3):
                        for b in range(3):
                            val = ipp[la, lb] * mz1[a, b]
                            if val != 0.0:
                                da, db = vda[a], vdb[b]
                                pset.add(da)
                                pset.add(db)
                                rm.append(da)
                                cm.append(db)
                                v1m.append(val)
                                vem.append(er * val)

    m1 = sparse.coo_matrix((v1m, (rm, cm)), shape=(n_vec, n_vec)).tocsr()
    me = (
        sparse.coo_matrix((vem, (rm, cm)), shape=(n_vec, n_vec)).tocsr()
        if compute_dielectric
        else None
    )
    g_csr = sparse.csr_matrix(
        (
            np.asarray(raw["g_data"], dtype=np.float64),
            np.asarray(raw["g_indices"], dtype=np.int64),
            np.asarray(raw["g_indptr"], dtype=np.int64),
        ),
        shape=(n_vec, n_sc),
    )

    p_dofs = np.array(sorted(pset), dtype=np.int64)
    g_p = g_csr[p_dofs, :].tocsc()
    active_sc = np.flatnonzero(np.diff(g_p.indptr) > 0)

    def _sc_of(dof_iter: Sequence[int] | set[int]) -> set[int]:
        out_s: set[int] = set()
        for d in dof_iter:
            out_s.update(int(c) for c in g_csr[int(d)].indices)
        return out_s

    pec_dofs_all: set[int] = set()
    for wname in pec_walls:
        wkey = f"{wname}_dofs"
        if wkey in raw:
            pec_dofs_all.update(int(d) for d in raw[wkey])
    pec_sc = _sc_of(pec_dofs_all & pset)

    if coplanar_gnd_x_ranges:
        cg_dofs: list[int] = []
        for eid, va, vb in port_edges:
            xm = 0.5 * (float(verts_2d_m[va, col_t]) + float(verts_2d_m[vb, col_t]))
            if any(gx0 - 1.0e-9 <= xm <= gx1 + 1.0e-9 for gx0, gx1 in coplanar_gnd_x_ranges):
                cg_dofs.extend(
                    [
                        int(pbe[trace_plane_idx][eid, 0]),
                        int(pte[trace_plane_idx][eid, 0]),
                        int(pbe[trace_plane_idx][eid, 1]),
                        int(pte[trace_plane_idx][eid, 1]),
                    ]
                )
        pec_sc.update(_sc_of(cg_dofs))

    tx0, tx1 = float(trace_x_range[0]), float(trace_x_range[1])
    tv_pos_dofs: list[int] = []
    te_pos_dofs: list[int] = []
    tv_neg_dofs: list[int] = []
    te_neg_dofs: list[int] = []
    for eid, va, vb in port_edges:
        xm = 0.5 * (float(verts_2d_m[va, col_t]) + float(verts_2d_m[vb, col_t]))
        if tx0 - 1.0e-9 <= xm <= tx1 + 1.0e-9:
            tv_pos_dofs.extend(
                [int(pbe[trace_plane_idx][eid, 0]), int(pte[trace_plane_idx][eid, 0])]
            )
            te_pos_dofs.extend(
                [int(pbe[trace_plane_idx][eid, 1]), int(pte[trace_plane_idx][eid, 1])]
            )
        elif neg_trace_x_range is not None and (
            float(neg_trace_x_range[0]) - 1.0e-9 <= xm <= float(neg_trace_x_range[1]) + 1.0e-9
        ):
            tv_neg_dofs.extend(
                [int(pbe[trace_plane_idx][eid, 0]), int(pte[trace_plane_idx][eid, 0])]
            )
            te_neg_dofs.extend(
                [int(pbe[trace_plane_idx][eid, 1]), int(pte[trace_plane_idx][eid, 1])]
            )

    tv_pos_sc = _sc_of(tv_pos_dofs) - pec_sc
    tv_neg_sc = (
        (_sc_of(tv_neg_dofs) - pec_sc - tv_pos_sc) if neg_trace_x_range is not None else set()
    )
    te_sc = (_sc_of(te_pos_dofs) | _sc_of(te_neg_dofs)) - pec_sc - tv_pos_sc - tv_neg_sc

    m1_p = m1[p_dofs, :][:, p_dofs].tocsr()
    g_pa = g_csr[p_dofs, :][:, active_sc].tocsr()
    l_air_csc = (g_pa.T @ m1_p @ g_pa).tocsc()

    v_pos = 0.5 if neg_trace_x_range is not None else 1.0
    v_neg = -0.5
    phi0 = np.zeros(len(active_sc), dtype=np.float64)
    dir_mask = np.zeros(len(active_sc), dtype=bool)
    for idx, sc in enumerate(active_sc):
        sc_i = int(sc)
        if sc_i in tv_pos_sc:
            phi0[idx] = v_pos
            dir_mask[idx] = True
        elif sc_i in tv_neg_sc:
            phi0[idx] = v_neg
            dir_mask[idx] = True
        elif sc_i in te_sc or sc_i in pec_sc:
            phi0[idx] = 0.0
            dir_mask[idx] = True

    free_sc = np.flatnonzero(~dir_mask)
    if free_sc.size > 0:
        rhs_air = -(l_air_csc[free_sc, :][:, dir_mask] @ phi0[dir_mask])
        phi0[free_sc] = np.asarray(
            spla.spsolve(l_air_csc[free_sc, :][:, free_sc], rhs_air), dtype=np.float64
        )

    e0 = -(g_pa @ phi0)
    c0_hat = float(e0 @ (m1_p @ e0))
    if c0_hat <= 1.0e-30:
        raise ValueError(f"Degenerate 2D quasi-TEM port mode on y={y_target_m}")
    v_p = np.zeros(n_vec, dtype=np.float64)
    v_p[p_dofs] = (m1_p @ e0) / math.sqrt(c0_hat)

    if not compute_dielectric or me is None:
        return v_p, 1.0, Z0_VAC_OHMS / c0_hat

    me_p = me[p_dofs, :][:, p_dofs].tocsr()
    l_die_csc = (g_pa.T @ me_p @ g_pa).tocsc()
    phie = phi0.copy()
    if free_sc.size > 0:
        rhs_die = -(l_die_csc[free_sc, :][:, dir_mask] @ phie[dir_mask])
        phie[free_sc] = np.asarray(
            spla.spsolve(l_die_csc[free_sc, :][:, free_sc], rhs_die), dtype=np.float64
        )
    ee_v = -(g_pa @ phie)
    ce_hat = float(ee_v @ (me_p @ ee_v))
    if ce_hat <= 1.0e-30:
        raise ValueError(f"Degenerate 2D dielectric quasi-TEM port mode on y={y_target_m}")
    eps_eff = ce_hat / c0_hat
    z0_ohm = Z0_VAC_OHMS / math.sqrt(ce_hat * c0_hat)
    return v_p, eps_eff, z0_ohm


def _require_board_pos_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return fv


def _require_board_nonneg_finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return fv


def _hammerstad_jensen_microstrip_z0(w_m: float, h_m: float, eps_r: float) -> float:
    """Standard Hammerstad-Jensen microstrip characteristic impedance (Ohm)."""
    u = max(float(w_m) / max(float(h_m), 1.0e-12), 1.0e-6)
    er = max(float(eps_r), 1.0)
    if u <= 1.0:
        eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (
            1.0 / math.sqrt(1.0 + 12.0 / u) + 0.04 * (1.0 - u) ** 2
        )
        z0 = (60.0 / math.sqrt(eps_eff)) * math.log(8.0 / u + 0.25 * u)
    else:
        eps_eff = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / math.sqrt(1.0 + 12.0 / u)
        z0 = (120.0 * math.pi / math.sqrt(eps_eff)) / (
            u + 1.393 + 0.667 * math.log(u + 1.444)
        )
    return float(z0)


def build_prism_waveguide_cavity(
    *,
    a_m: float = 0.02286,
    b_m: float = 0.01016,
    length_m: float = 0.025,
    eps_r: float = 1.0,
    tan_delta: float = 0.0,
    nx: int = 6,
    ny: int = 8,
    p_z: int = 2,
    z0_ohms: float = 50.0,
    port_z0_ohm: float | Sequence[float] | np.ndarray | None = None,
    dispersive: DjordjevicSarkarModel | None = None,
) -> PrismBoardModel:
    """Build WR-90 rectangular waveguide (`(p_xy=2, p_z=2)` thick cavity prisms) for `T06`/`T09`."""
    a_m = _require_board_pos_finite(a_m, "a_m")
    b_m = _require_board_pos_finite(b_m, "b_m")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    x_coords = np.linspace(0.0, a_m, nx + 1)
    y_coords = np.linspace(0.0, length_m, ny + 1)
    verts_2d, tris = _build_symmetric_2d_grid(x_coords, y_coords)
    layers = [
        PrismLayerSpec(
            z_bot_m=0.0,
            z_top_m=b_m,
            p_z=p_z,
            eps_r=eps_r,
            tan_delta=tan_delta,
            dispersive=dispersive,
        )
    ]
    z_planes = np.array([0.0, b_m], dtype=np.float64)
    layer_pz = np.array([p_z], dtype=np.int64)
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d, tris, z_planes, layer_pz, None, None, [False]
    )

    def _te10(x_m: float) -> float:
        return math.sin(math.pi * x_m / a_m)

    v1 = _build_port_vertical_mode_vector(raw, verts_2d, 0.0, _te10, [0], z_planes, layer_pz)
    v2 = _build_port_vertical_mode_vector(raw, verts_2d, length_m, _te10, [0], z_planes, layer_pz)

    kc_hat_sq = (math.pi * L0_METERS / a_m) ** 2

    def _alpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        eps_c, _ = _eval_layer_eps_and_deriv(layers[0], f_hz)
        beta_hat = np.sqrt(complex(k0_hat * k0_hat * eps_c.real - kc_hat_sq))
        return [beta_hat, beta_hat]

    def _dalpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        dk0_dw = L0_METERS / C0_M_PER_S
        eps_c, deps_dw = _eval_layer_eps_and_deriv(layers[0], f_hz)
        beta_hat = np.sqrt(complex(k0_hat * k0_hat * eps_c.real - kc_hat_sq))
        if abs(beta_hat) <= 1.0e-30:
            return [0.0j, 0.0j]
        dbeta_dw = (2.0 * k0_hat * dk0_dw * eps_c.real + k0_hat * k0_hat * deps_dw.real) / (
            2.0 * beta_hat
        )
        return [dbeta_dw, dbeta_dw]

    return PrismBoardModel(
        name="waveguide_prism",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=[],
        pec_walls=("x_min", "x_max", "z_bot", "z_top"),
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        reference_eps_eff=eps_r,
        length_m=length_m,
        raw_assembly=raw,
    )


def build_prism_stripline_50ohm(
    *,
    width_m: float = 0.0020,
    height_m: float = 0.000508,
    b_ground_spacing_m: float | None = None,
    board_width_m: float | None = None,
    trace_width_m: float | None = None,
    length_m: float = 0.015,
    eps_r: float = 3.48,
    tan_delta: float = 0.0037,
    nx: int = 3,
    ny: int = 8,
    copper_thickness_m: float = 18.0e-6,
    sigma_s_per_m: float = 5.8e7,
    use_gstc_copper: bool = True,
    dispersive: DjordjevicSarkarModel | None = None,
    rough_top_area_ratio: float = 0.0,
    rough_bot_area_ratio: float = 0.0,
    z0_ohms: float = 50.0,
    port_z0_ohm: float | Sequence[float] | None = None,
) -> PrismBoardModel:
    """Build homogeneous TEM stripline (`(p_xy=2, p_z=1)` thin layers + finite-strip GSTC copper).

    Models a finite center strip `[x0, x1]` surrounded by lateral dielectric margins on both
    sides (`0 < x0 < x1 < board_width_m`, resolving true 2D QTEM fringing capacitance and modal
    impedance `z0_mesh` renormalized to `z0_ohms`), and accepts `b_ground_spacing_m` (`= 2 * h`)
    alongside half-spacing `height_m`.
    """
    b_m = float(b_ground_spacing_m) if b_ground_spacing_m is not None else 2.0 * float(height_m)
    if not math.isfinite(b_m) or b_m <= 0.0:
        raise ValueError(f"Stripline ground spacing must be finite and > 0, got {b_m}")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    copper_thickness_m = _require_board_nonneg_finite(copper_thickness_m, "copper_thickness_m")
    sigma_s_per_m = _require_board_pos_finite(sigma_s_per_m, "sigma_s_per_m")
    h_half = 0.5 * b_m

    if trace_width_m is not None:
        w_strip = float(trace_width_m)
        w_board = (
            float(board_width_m)
            if board_width_m is not None
            else max(float(width_m), w_strip + 3.0 * b_m, 3.0 * w_strip)
        )
    elif board_width_m is not None:
        w_board = float(board_width_m)
        if abs(float(width_m) - 0.0020) > 1.0e-12 and float(width_m) < 0.85 * w_board:
            w_strip = float(width_m)
        else:
            w_strip = min(0.45 * b_m, 0.5 * w_board)
    elif abs(float(width_m) - 0.0020) > 1.0e-12:
        w_strip = float(width_m)
        w_board = max(w_strip + 3.0 * b_m, 3.5 * w_strip)
    else:
        # Fixed geometric 50-Ohm strip width for (b = 1.016 mm, eps_r = 3.48) with lateral margin
        # (independent of eps_r so material-update prefix_v_real sweeps keep fixed mesh DOFs!)
        w_strip = 0.45 * b_m
        w_board = max(float(width_m), w_strip + 3.0 * b_m)

    if w_strip <= 0.0 or w_strip >= w_board - 2.0e-5:
        raise ValueError(
            f"Stripline trace width {w_strip} must satisfy "
            f"0 < trace_width_m < board_width_m ({w_board})"
        )

    x0 = 0.5 * (w_board - w_strip)
    x1 = 0.5 * (w_board + w_strip)
    ny_min = max(int(ny), int(math.ceil(length_m / 0.00125))) if use_gstc_copper else int(ny)
    ny_even = max(2, ny_min + (ny_min % 2))
    y_coords = np.linspace(0.0, length_m, ny_even + 1, dtype=np.float64)

    layers = [
        PrismLayerSpec(
            z_bot_m=0.0,
            z_top_m=h_half,
            p_z=1,
            eps_r=eps_r,
            tan_delta=tan_delta,
            dispersive=dispersive,
        ),
        PrismLayerSpec(
            z_bot_m=h_half,
            z_top_m=b_m,
            p_z=1,
            eps_r=eps_r,
            tan_delta=tan_delta,
            dispersive=dispersive,
        ),
    ]
    z_planes = np.array([0.0, h_half, b_m], dtype=np.float64)
    layer_pz = np.array([1, 1], dtype=np.int64)

    if not use_gstc_copper:
        # Un-metallized homogeneous parallel-plate TEM slab fallback (`use_gstc_copper=False`)
        x_coords = np.linspace(0.0, w_board, max(int(nx), 2) + 1, dtype=np.float64)
        verts_2d, tris = _build_symmetric_2d_grid(x_coords, y_coords)
        raw = _helm_core.assemble_prism_2p5d_rs(
            verts_2d, tris, z_planes, layer_pz, None, None, [False, False]
        )
        v1_lo = _build_port_vertical_mode_vector(
            raw, verts_2d, 0.0, lambda _x: 1.0, [0], z_planes, layer_pz
        )
        v1_hi = _build_port_vertical_mode_vector(
            raw, verts_2d, 0.0, lambda _x: -1.0, [1], z_planes, layer_pz
        )
        v2_lo = _build_port_vertical_mode_vector(
            raw, verts_2d, length_m, lambda _x: 1.0, [0], z_planes, layer_pz
        )
        v2_hi = _build_port_vertical_mode_vector(
            raw, verts_2d, length_m, lambda _x: -1.0, [1], z_planes, layer_pz
        )
        v1 = (v1_lo + v1_hi) / math.sqrt(2.0)
        v2 = (v2_lo + v2_hi) / math.sqrt(2.0)
        z0_mesh = float(z0_ohms)
        eps_eff_mesh = float(eps_r)
        pec_walls: tuple[str, ...] = ("z_bot", "z_top")
        copper_planes: list[CopperPlaneSpec] = []
    else:
        if int(nx) <= 3:
            m_r = w_board - x1
            x_coords = np.array(
                [
                    0.0,
                    0.5 * x0,
                    0.85 * x0,
                    x0,
                    0.5 * (x0 + x1),
                    x1,
                    x1 + 0.15 * m_r,
                    x1 + 0.5 * m_r,
                    w_board,
                ],
                dtype=np.float64,
            )
        else:
            x_coords = _build_edge_graded_microstrip_x(
                w_board,
                w_strip,
                h_edge_m=max(45.0e-6, 0.08 * w_strip),
                grade_ratio=1.85,
            )
        verts_2d, tris = _build_symmetric_2d_grid(x_coords, y_coords)
        cx = np.mean(verts_2d[tris, 0], axis=1)
        mask = (cx > x0 + 1.0e-12) & (cx < x1 - 1.0e-12)
        copper_planes = [
            CopperPlaneSpec(
                plane_index=1,
                tri_mask=mask,
                thickness_m=copper_thickness_m,
                sigma_s_per_m=sigma_s_per_m,
                rough_top_area_ratio=rough_top_area_ratio,
                rough_bot_area_ratio=rough_bot_area_ratio,
            )
        ]
        raw = _helm_core.assemble_prism_2p5d_rs(
            verts_2d,
            tris,
            z_planes,
            layer_pz,
            [1],
            [mask.astype(bool).tolist()],
            [False, False],
        )
        pec_walls = ("z_bot", "z_top", "x_min", "x_max")
        v1, eps_eff_mesh, z0_mesh = _build_port_qtem_mode_vector(
            raw,
            verts_2d,
            tris,
            layers,
            z_planes,
            layer_pz,
            pec_walls,
            0.0,
            (x0, x1),
            1,
            compute_dielectric=True,
        )
        v2, _, _ = _build_port_qtem_mode_vector(
            raw,
            verts_2d,
            tris,
            layers,
            z_planes,
            layer_pz,
            pec_walls,
            length_m,
            (x0, x1),
            1,
            compute_dielectric=False,
        )

    def _alpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        eps_c, _ = _eval_layer_eps_and_deriv(layers[0], f_hz)
        beta_hat = complex(k0_hat * math.sqrt(max(eps_c.real, 1.0)))
        return [beta_hat, beta_hat]

    def _dalpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        dk0_dw = L0_METERS / C0_M_PER_S
        eps_c, deps_dw = _eval_layer_eps_and_deriv(layers[0], f_hz)
        er = max(eps_c.real, 1.0)
        dbeta = dk0_dw * math.sqrt(er) + k0_hat * deps_dw.real / (2.0 * math.sqrt(er))
        return [complex(dbeta), complex(dbeta)]

    snap_meta = {
        "mesher": "symmetric_stripline_finite_strip_2p5d",
        "trace_width_m": float(w_strip),
        "board_width_m": float(w_board),
        "b_ground_spacing_m": float(b_m),
        "port_qtem_eps_eff": float(eps_eff_mesh),
        "port_qtem_z0_ohms": float(z0_mesh),
    }

    return PrismBoardModel(
        name="stripline_50ohm",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=copper_planes,
        pec_walls=pec_walls,
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        port_modal_z0_ohms=[z0_mesh, z0_mesh],
        reference_eps_eff=eps_r,
        length_m=length_m,
        snap_meta=snap_meta,
        raw_assembly=raw,
    )


def build_prism_microstrip_50ohm(
    *,
    board_width_m: float = 0.008,
    trace_width_m: float = 0.0011,
    sub_height_m: float = 0.000508,
    air_height_m: float = 0.0025,
    length_m: float = 0.012,
    eps_r: float = 3.48,
    tan_delta: float = 0.0037,
    copper_thickness_m: float = 18.0e-6,
    sigma_s_per_m: float = 5.8e7,
    rough_top_area_ratio: float = 0.0,
    rough_bot_area_ratio: float = 0.0,
    dispersive: DjordjevicSarkarModel | None = None,
    pml_sigma_z: float = 0.0,
    pml_thickness_m: float = 0.0015,
    eps_snap_m: float = 2.0e-6,
    use_snap_cdt: bool = True,
    use_voronoi_lfs: bool = False,
    lfs_scale: float = 1.0,
    use_edge_grading: bool = True,
    edge_h_m: float = 50.0e-6,
    ny_edge_graded: int = 8,
    z0_ohms: float = 50.0,
    port_z0_ohm: float | Sequence[float] | None = None,
) -> PrismBoardModel:
    """Build 50-Ohm microstrip board with trace-edge singularity grading (`IDEA-21`/`IDEA-77`)
    and 4-layer graded Z stackup, or Snap-Rounding CDT + Voronoi LFS / PML when enabled."""
    board_width_m = _require_board_pos_finite(board_width_m, "board_width_m")
    trace_width_m = _require_board_pos_finite(trace_width_m, "trace_width_m")
    sub_height_m = _require_board_pos_finite(sub_height_m, "sub_height_m")
    air_height_m = _require_board_pos_finite(air_height_m, "air_height_m")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    copper_thickness_m = _require_board_nonneg_finite(copper_thickness_m, "copper_thickness_m")
    sigma_s_per_m = _require_board_pos_finite(sigma_s_per_m, "sigma_s_per_m")
    if trace_width_m >= board_width_m:
        raise ValueError(
            f"trace_width_m ({trace_width_m}) must be < board_width_m ({board_width_m})"
        )
    x0 = 0.5 * (board_width_m - trace_width_m)
    x1 = 0.5 * (board_width_m + trace_width_m)
    trace_poly = [[x0, 0.0], [x1, 0.0], [x1, length_m], [x0, length_m]]

    # Use symmetric edge-singularity graded grid + 4-layer Z around copper plane by default
    # when not explicitly requesting Voronoi LFS or top PML (fixes openEMS FSV GDM 5.81 -> <=0.6!).
    edge_graded_active = bool(
        use_edge_grading and use_snap_cdt and not use_voronoi_lfs and pml_sigma_z <= 0.0
    )

    snap_meta: dict[str, Any] = {}
    if edge_graded_active:
        xs = _build_edge_graded_microstrip_x(
            board_width_m, trace_width_m, h_edge_m=edge_h_m, grade_ratio=1.8
        )
        ny_even = max(4, int(ny_edge_graded) + (int(ny_edge_graded) % 2))
        ys = np.linspace(0.0, length_m, ny_even + 1, dtype=np.float64)
        verts_2d, tris = _build_symmetric_2d_grid(xs, ys)
        cx = np.mean(verts_2d[tris, 0], axis=1)
        cu_mask = (cx > x0 + 1.0e-12) & (cx < x1 - 1.0e-12)
        snap_meta = {
            "mesher": "symmetric_edge_graded_2p5d",
            "edge_grading": True,
            "edge_h_m": float(edge_h_m),
            "nx": int(xs.size - 1),
            "ny": int(ny_even),
            "use_voronoi_lfs": False,
        }
    elif use_snap_cdt:
        tri_res = _helm_core.snap_round_and_triangulate_2d_rs(
            0.0,
            board_width_m,
            0.0,
            length_m,
            [trace_poly],
            eps_snap_m,
            1.8,
            2,
            24.0,
            0.025 * board_width_m * length_m,
            bool(use_voronoi_lfs),
            float(lfs_scale),
        )
        verts_2d = np.asarray(tri_res["vertices"], dtype=np.float64)
        tris = np.asarray(tri_res["tris"], dtype=np.int64)
        cu_mask = np.asarray(tri_res["polygon_masks"][0], dtype=bool)
        snap_meta = {
            "min_angle_deg": float(tri_res["min_angle_deg"]),
            "max_angle_deg": float(tri_res["max_angle_deg"]),
            "n_snapped_merges": int(tri_res["n_snapped_merges"]),
            "use_voronoi_lfs": bool(use_voronoi_lfs),
        }
        if "voronoi_lfs" in tri_res:
            snap_meta["voronoi_lfs"] = {
                k: float(v) for k, v in dict(tri_res["voronoi_lfs"]).items()
            }
    else:
        xs = np.array(
            [0.0, 0.5 * x0, x0, 0.5 * (x0 + x1), x1, 0.5 * (x1 + board_width_m), board_width_m]
        )
        ys = np.linspace(0.0, length_m, 7)
        verts_2d, tris = _build_structured_2d_grid(xs, ys)
        cx = np.mean(verts_2d[tris, 0], axis=1)
        cu_mask = (cx > x0) & (cx < x1)

    if edge_graded_active:
        # 4-layer Z grading bracketing z = sub_height_m resolves vertical singularity at trace edges
        z_split = min(0.24 * sub_height_m, 120.0e-6, 0.25 * air_height_m)
        layers = [
            PrismLayerSpec(
                z_bot_m=0.0,
                z_top_m=sub_height_m - z_split,
                p_z=1,
                eps_r=eps_r,
                tan_delta=tan_delta,
                dispersive=dispersive,
            ),
            PrismLayerSpec(
                z_bot_m=sub_height_m - z_split,
                z_top_m=sub_height_m,
                p_z=1,
                eps_r=eps_r,
                tan_delta=tan_delta,
                dispersive=dispersive,
            ),
            PrismLayerSpec(
                z_bot_m=sub_height_m,
                z_top_m=sub_height_m + z_split,
                p_z=1,
                eps_r=1.0,
                tan_delta=0.0,
            ),
            PrismLayerSpec(
                z_bot_m=sub_height_m + z_split,
                z_top_m=sub_height_m + air_height_m,
                p_z=2,
                eps_r=1.0,
                tan_delta=0.0,
            ),
        ]
        trace_plane_idx = 2
    else:
        layers = [
            PrismLayerSpec(
                z_bot_m=0.0,
                z_top_m=sub_height_m,
                p_z=1,
                eps_r=eps_r,
                tan_delta=tan_delta,
                dispersive=dispersive,
            ),
            PrismLayerSpec(
                z_bot_m=sub_height_m,
                z_top_m=sub_height_m + air_height_m,
                p_z=2,
                eps_r=1.0,
                tan_delta=0.0,
            ),
        ]
        if pml_sigma_z > 0.0:
            layers.append(
                PrismLayerSpec(
                    z_bot_m=sub_height_m + air_height_m,
                    z_top_m=sub_height_m + air_height_m + pml_thickness_m,
                    p_z=1,
                    eps_r=1.0,
                    tan_delta=0.0,
                    pml_sigma_z=pml_sigma_z,
                )
            )
        trace_plane_idx = 1

    z_planes = np.array([layers[0].z_bot_m] + [ly.z_top_m for ly in layers], dtype=np.float64)
    layer_pz = np.array([ly.p_z for ly in layers], dtype=np.int64)
    copper_planes = [
        CopperPlaneSpec(
            plane_index=trace_plane_idx,
            tri_mask=cu_mask,
            thickness_m=copper_thickness_m,
            sigma_s_per_m=sigma_s_per_m,
            rough_top_area_ratio=rough_top_area_ratio,
            rough_bot_area_ratio=rough_bot_area_ratio,
        )
    ]
    layer_has_pml = [bool(ly.pml_sigma_x > 0.0 or ly.pml_sigma_z > 0.0) for ly in layers]
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d,
        tris,
        z_planes,
        layer_pz,
        [trace_plane_idx],
        [cu_mask.tolist()],
        layer_has_pml,
    )

    pml_outer = raw["z_top_dofs"] if pml_sigma_z > 0.0 else ()
    if pml_sigma_z > 0.0:
        pec_walls: tuple[str, ...] = ("z_bot",)
    elif edge_graded_active:
        pec_walls = ("z_bot", "z_top", "x_min", "x_max")
    else:
        pec_walls = ("z_bot", "z_top")

    v1, eps_eff_mesh, z0_mesh = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        0.0,
        (x0, x1),
        trace_plane_idx,
        compute_dielectric=True,
    )
    v2, _, _ = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        length_m,
        (x0, x1),
        trace_plane_idx,
        compute_dielectric=False,
    )
    er0_nom = max(float(eps_r), 1.0)
    # Exact geometric substrate filling factor q_sub = (eps_eff - 1) / (eps_r - 1)
    q_sub = (eps_eff_mesh - 1.0) / (er0_nom - 1.0) if er0_nom > 1.0 + 1.0e-9 else 0.5

    def _alpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        eps_c, _ = _eval_layer_eps_and_deriv(layers[0], f_hz)
        er = max(eps_c.real, 1.0)
        ee = 1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_mesh
        beta_hat = complex(k0_hat * math.sqrt(max(ee, 1.0)))
        return [beta_hat, beta_hat]

    def _dalpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * f_hz
        k0_hat = omega * L0_METERS / C0_M_PER_S
        dk0_dw = L0_METERS / C0_M_PER_S
        eps_c, deps_dw = _eval_layer_eps_and_deriv(layers[0], f_hz)
        er = max(eps_c.real, 1.0)
        ee = max(1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_mesh, 1.0)
        dbeta = dk0_dw * math.sqrt(ee) + k0_hat * (q_sub * deps_dw.real) / (2.0 * math.sqrt(ee))
        return [complex(dbeta), complex(dbeta)]

    snap_meta["port_qtem_eps_eff"] = float(eps_eff_mesh)
    snap_meta["port_qtem_z0_ohms"] = float(z0_mesh)

    return PrismBoardModel(
        name="microstrip_50ohm",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=copper_planes,
        pec_walls=pec_walls,
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        pml_outer_wall_dofs=pml_outer,
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        port_modal_z0_ohms=[z0_mesh, z0_mesh],
        reference_eps_eff=eps_eff_mesh,
        length_m=length_m,
        snap_meta=snap_meta,
        raw_assembly=raw,
    )


def _build_multiconductor_symmetric_x(
    board_width_m: float,
    half_edges: Sequence[float],
    *,
    h_edge_m: float = 55.0e-6,
    grade_ratio: float = 1.85,
) -> np.ndarray:
    """Symmetric geometric X-grid resolving multi-conductor/slot edges `u in [0, board_width/2]`."""
    xc = 0.5 * float(board_width_m)
    anchors = sorted(
        {0.0, xc} | {round(min(max(float(u), 0.0), xc), 11) for u in half_edges}
    )
    h0 = max(float(h_edge_m), 8.0e-6)
    q = max(float(grade_ratio), 1.25)
    pts_half: set[float] = {round(a, 11) for a in anchors}
    for i in range(len(anchors) - 1):
        a, b = anchors[i], anchors[i + 1]
        span = b - a
        if span <= 2.2 * h0:
            pts_half.add(round(0.5 * (a + b), 11))
            continue
        half_s = 0.5 * span
        off = 0.0
        step = min(h0, 0.25 * span)
        while off + step < half_s - 0.35 * step:
            off += step
            pts_half.add(round(a + off, 11))
            pts_half.add(round(b - off, 11))
            step *= q
        pts_half.add(round(0.5 * (a + b), 11))
    hp = sorted(pts_half)
    xs = [xc - u for u in reversed(hp[1:])] + [xc + u for u in hp]
    return np.asarray(xs, dtype=np.float64)


def build_prism_cpwg_50ohm(
    *,
    board_width_m: float = 0.006,
    trace_width_m: float = 0.00092,
    gap_m: float = 0.00030,
    sub_height_m: float = 0.000508,
    air_height_m: float = 0.0020,
    length_m: float = 0.008,
    eps_r: float = 3.48,
    tan_delta: float = 0.0037,
    copper_thickness_m: float = 18.0e-6,
    sigma_s_per_m: float = 5.8e7,
    edge_h_m: float = 55.0e-6,
    ny_edge_graded: int = 8,
    z0_ohms: float = 50.0,
    port_z0_ohm: float | Sequence[float] | None = None,
) -> PrismBoardModel:
    """Build 50-Ohm Coplanar Waveguide with Ground (`cpwg_50ohm`) with multi-conductor 2D QTEM."""
    board_width_m = _require_board_pos_finite(board_width_m, "board_width_m")
    trace_width_m = _require_board_pos_finite(trace_width_m, "trace_width_m")
    gap_m = _require_board_pos_finite(gap_m, "gap_m")
    sub_height_m = _require_board_pos_finite(sub_height_m, "sub_height_m")
    air_height_m = _require_board_pos_finite(air_height_m, "air_height_m")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    copper_thickness_m = _require_board_nonneg_finite(copper_thickness_m, "copper_thickness_m")
    sigma_s_per_m = _require_board_pos_finite(sigma_s_per_m, "sigma_s_per_m")
    xc = 0.5 * float(board_width_m)
    hw = 0.5 * float(trace_width_m)
    hg = hw + float(gap_m)
    if hg >= xc - 50.0e-6:
        raise ValueError("CPWG trace_width_m + 2*gap_m must fit strictly inside board_width_m")

    xs = _build_multiconductor_symmetric_x(board_width_m, (hw, hg), h_edge_m=edge_h_m)
    ny_even = max(4, int(ny_edge_graded) + (int(ny_edge_graded) % 2))
    ys = np.linspace(0.0, length_m, ny_even + 1, dtype=np.float64)
    verts_2d, tris = _build_symmetric_2d_grid(xs, ys)

    x_tl, x_tr = xc - hw, xc + hw
    x_gl, x_gr = xc - hg, xc + hg
    cx = np.mean(verts_2d[tris, 0], axis=1)
    cu_mask = (
        (cx < x_gl - 1.0e-12)
        | ((cx > x_tl + 1.0e-12) & (cx < x_tr - 1.0e-12))
        | (cx > x_gr + 1.0e-12)
    )

    z_split = min(0.24 * sub_height_m, 120.0e-6, 0.25 * air_height_m)
    layers = [
        PrismLayerSpec(0.0, sub_height_m - z_split, p_z=1, eps_r=eps_r, tan_delta=tan_delta),
        PrismLayerSpec(
            sub_height_m - z_split, sub_height_m, p_z=1, eps_r=eps_r, tan_delta=tan_delta
        ),
        PrismLayerSpec(sub_height_m, sub_height_m + z_split, p_z=1, eps_r=1.0, tan_delta=0.0),
        PrismLayerSpec(
            sub_height_m + z_split, sub_height_m + air_height_m, p_z=2, eps_r=1.0, tan_delta=0.0
        ),
    ]
    trace_plane_idx = 2
    z_planes = np.array([layers[0].z_bot_m] + [ly.z_top_m for ly in layers], dtype=np.float64)
    layer_pz = np.array([ly.p_z for ly in layers], dtype=np.int64)
    copper_planes = [
        CopperPlaneSpec(
            plane_index=trace_plane_idx,
            tri_mask=cu_mask,
            thickness_m=copper_thickness_m,
            sigma_s_per_m=sigma_s_per_m,
        )
    ]
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d,
        tris,
        z_planes,
        layer_pz,
        [trace_plane_idx],
        [cu_mask.tolist()],
        [False, False, False, False],
    )
    pec_walls = ("z_bot", "z_top", "x_min", "x_max")
    gnd_ranges = ((0.0, x_gl), (x_gr, board_width_m))

    edges_2d = np.asarray(raw["edges_2d"], dtype=np.int64)
    lvd = raw["layer_vert_dofs"]
    n_v2 = int(verts_2d.shape[0])
    cpwg_via_pec: set[int] = set()
    gnd_v_mask = (verts_2d[:, 0] <= x_gl + 1.0e-9) | (verts_2d[:, 0] >= x_gr - 1.0e-9)
    for vi in np.flatnonzero(gnd_v_mask):
        if (
            verts_2d[vi, 0] <= 0.5 * x_gl + 1.0e-9
            or verts_2d[vi, 0] >= 0.5 * (x_gr + board_width_m) - 1.0e-9
        ):
            for ell in range(trace_plane_idx):
                for vd_arr in lvd[ell]:
                    cpwg_via_pec.add(int(vd_arr[int(vi)]))
    for eid in range(edges_2d.shape[0]):
        va, vb = int(edges_2d[eid, 0]), int(edges_2d[eid, 1])
        xm = 0.5 * (verts_2d[va, 0] + verts_2d[vb, 0])
        if xm <= 0.5 * x_gl + 1.0e-9 or xm >= 0.5 * (x_gr + board_width_m) - 1.0e-9:
            for ell in range(trace_plane_idx):
                for vd_arr in lvd[ell]:
                    cpwg_via_pec.add(int(vd_arr[n_v2 + eid]))

    v1, eps_eff_mesh, z0_mesh = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        0.0,
        (x_tl, x_tr),
        trace_plane_idx,
        compute_dielectric=True,
        coplanar_gnd_x_ranges=gnd_ranges,
    )
    v2, _, _ = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        length_m,
        (x_tl, x_tr),
        trace_plane_idx,
        compute_dielectric=False,
        coplanar_gnd_x_ranges=gnd_ranges,
    )
    er0_nom = max(float(eps_r), 1.0)
    q_sub = (eps_eff_mesh - 1.0) / (er0_nom - 1.0) if er0_nom > 1.0 + 1.0e-9 else 0.5

    def _alpha_fn(f_hz: float) -> list[complex]:
        k0_hat = (2.0 * math.pi * f_hz) * L0_METERS / C0_M_PER_S
        er = max(_eval_layer_eps_and_deriv(layers[0], f_hz)[0].real, 1.0)
        ee = 1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_mesh
        b = complex(k0_hat * math.sqrt(max(ee, 1.0)))
        return [b, b]

    def _dalpha_fn(f_hz: float) -> list[complex]:
        er = max(_eval_layer_eps_and_deriv(layers[0], f_hz)[0].real, 1.0)
        ee = max(1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_mesh, 1.0)
        db = complex((L0_METERS / C0_M_PER_S) * math.sqrt(ee))
        return [db, db]

    snap_meta = {
        "mesher": "symmetric_cpwg_edge_graded_2p5d",
        "port_mode": "cpwg_qtem",
        "port_qtem_eps_eff": float(eps_eff_mesh),
        "port_qtem_z0_ohms": float(z0_mesh),
        "nx": int(xs.size - 1),
        "ny": int(ny_even),
    }
    return PrismBoardModel(
        name="cpwg_50ohm",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=copper_planes,
        pec_walls=pec_walls,
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        extra_pec_dofs=sorted(cpwg_via_pec),
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        port_modal_z0_ohms=[z0_mesh, z0_mesh],
        reference_eps_eff=eps_eff_mesh,
        length_m=length_m,
        snap_meta=snap_meta,
        raw_assembly=raw,
    )


def build_prism_diff_microstrip_100ohm(
    *,
    board_width_m: float = 0.008,
    trace_width_m: float = 0.00088,
    gap_m: float = 0.00034,
    sub_height_m: float = 0.000508,
    air_height_m: float = 0.0022,
    length_m: float = 0.008,
    eps_r: float = 3.48,
    tan_delta: float = 0.0037,
    copper_thickness_m: float = 18.0e-6,
    sigma_s_per_m: float = 5.8e7,
    edge_h_m: float = 55.0e-6,
    ny_edge_graded: int = 8,
    z0_ohms: float = 100.0,
    port_z0_ohm: float | Sequence[float] | None = None,
) -> PrismBoardModel:
    """Build 100-Ohm edge-coupled differential microstrip (`diff_microstrip_100ohm`, odd QTEM)."""
    board_width_m = _require_board_pos_finite(board_width_m, "board_width_m")
    trace_width_m = _require_board_pos_finite(trace_width_m, "trace_width_m")
    gap_m = _require_board_pos_finite(gap_m, "gap_m")
    sub_height_m = _require_board_pos_finite(sub_height_m, "sub_height_m")
    air_height_m = _require_board_pos_finite(air_height_m, "air_height_m")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    copper_thickness_m = _require_board_nonneg_finite(copper_thickness_m, "copper_thickness_m")
    sigma_s_per_m = _require_board_pos_finite(sigma_s_per_m, "sigma_s_per_m")
    xc = 0.5 * float(board_width_m)
    hs = 0.5 * float(gap_m)
    ho = hs + float(trace_width_m)
    if ho >= xc - 50.0e-6:
        raise ValueError("Differential pair 2*trace_width_m + gap_m must fit inside board_width_m")

    xs = _build_multiconductor_symmetric_x(board_width_m, (hs, ho), h_edge_m=edge_h_m)
    ny_even = max(4, int(ny_edge_graded) + (int(ny_edge_graded) % 2))
    ys = np.linspace(0.0, length_m, ny_even + 1, dtype=np.float64)
    verts_2d, tris = _build_symmetric_2d_grid(xs, ys)

    x_lo_out, x_lo_in = xc - ho, xc - hs
    x_hi_in, x_hi_out = xc + hs, xc + ho
    cx = np.mean(verts_2d[tris, 0], axis=1)
    cu_mask = ((cx > x_lo_out + 1.0e-12) & (cx < x_lo_in - 1.0e-12)) | (
        (cx > x_hi_in + 1.0e-12) & (cx < x_hi_out - 1.0e-12)
    )

    z_split = min(0.24 * sub_height_m, 120.0e-6, 0.25 * air_height_m)
    layers = [
        PrismLayerSpec(0.0, sub_height_m - z_split, p_z=1, eps_r=eps_r, tan_delta=tan_delta),
        PrismLayerSpec(
            sub_height_m - z_split, sub_height_m, p_z=1, eps_r=eps_r, tan_delta=tan_delta
        ),
        PrismLayerSpec(sub_height_m, sub_height_m + z_split, p_z=1, eps_r=1.0, tan_delta=0.0),
        PrismLayerSpec(
            sub_height_m + z_split, sub_height_m + air_height_m, p_z=2, eps_r=1.0, tan_delta=0.0
        ),
    ]
    trace_plane_idx = 2
    z_planes = np.array([layers[0].z_bot_m] + [ly.z_top_m for ly in layers], dtype=np.float64)
    layer_pz = np.array([ly.p_z for ly in layers], dtype=np.int64)
    copper_planes = [
        CopperPlaneSpec(
            plane_index=trace_plane_idx,
            tri_mask=cu_mask,
            thickness_m=copper_thickness_m,
            sigma_s_per_m=sigma_s_per_m,
        )
    ]
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d,
        tris,
        z_planes,
        layer_pz,
        [trace_plane_idx],
        [cu_mask.tolist()],
        [False, False, False, False],
    )
    pec_walls = ("z_bot", "z_top", "x_min", "x_max")

    v1, eps_eff_odd, z_diff_mesh = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        0.0,
        (x_lo_out, x_lo_in),
        trace_plane_idx,
        compute_dielectric=True,
        neg_trace_x_range=(x_hi_in, x_hi_out),
    )
    v2, _, _ = _build_port_qtem_mode_vector(
        raw,
        verts_2d,
        tris,
        layers,
        z_planes,
        layer_pz,
        pec_walls,
        length_m,
        (x_lo_out, x_lo_in),
        trace_plane_idx,
        compute_dielectric=False,
        neg_trace_x_range=(x_hi_in, x_hi_out),
    )
    er0_nom = max(float(eps_r), 1.0)
    q_sub = (eps_eff_odd - 1.0) / (er0_nom - 1.0) if er0_nom > 1.0 + 1.0e-9 else 0.5

    def _alpha_fn(f_hz: float) -> list[complex]:
        k0_hat = (2.0 * math.pi * f_hz) * L0_METERS / C0_M_PER_S
        er = max(_eval_layer_eps_and_deriv(layers[0], f_hz)[0].real, 1.0)
        ee = 1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_odd
        b = complex(k0_hat * math.sqrt(max(ee, 1.0)))
        return [b, b]

    def _dalpha_fn(f_hz: float) -> list[complex]:
        er = max(_eval_layer_eps_and_deriv(layers[0], f_hz)[0].real, 1.0)
        ee = max(1.0 + q_sub * (er - 1.0) if er0_nom > 1.0 + 1.0e-9 else eps_eff_odd, 1.0)
        db = complex((L0_METERS / C0_M_PER_S) * math.sqrt(ee))
        return [db, db]

    snap_meta = {
        "mesher": "symmetric_diff_edge_graded_2p5d",
        "port_mode": "diff_odd_qtem",
        "port_qtem_eps_eff": float(eps_eff_odd),
        "port_qtem_z0_ohms": float(z_diff_mesh),
        "port_qtem_z_odd_ohms": float(0.5 * z_diff_mesh),
        "nx": int(xs.size - 1),
        "ny": int(ny_even),
    }
    return PrismBoardModel(
        name="diff_microstrip_100ohm",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=copper_planes,
        pec_walls=pec_walls,
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        port_modal_z0_ohms=[z_diff_mesh, z_diff_mesh],
        reference_eps_eff=eps_eff_odd,
        length_m=length_m,
        snap_meta=snap_meta,
        raw_assembly=raw,
    )


def build_prism_coupled_filter(
    *,
    board_width_m: float = 0.010,
    trace_width_m: float = 0.0010,
    coupling_gap_m: float = 0.0005,
    sub_height_m: float = 0.000508,
    air_height_m: float = 0.0020,
    length_m: float = 0.010,
    eps_r: float = 3.48,
    tan_delta: float = 0.0037,
    z0_ohms: float = 50.0,
    port_z0_ohm: float | Sequence[float] | np.ndarray | None = None,
) -> tuple[PrismBoardModel, np.ndarray]:
    """Build parameterized 2-trace coupled microstrip filter + smooth buffer-ring gap velocity.

    Returns `(model, gap_vertex_velocity)` where shifting vertices by `delta_p * velocity`
    smoothly widens `coupling_gap_m` over a 2-ring interior buffer while keeping all port
    and outer boundary vertices strictly rigid (for `T07` & `T08`).
    """
    board_width_m = _require_board_pos_finite(board_width_m, "board_width_m")
    trace_width_m = _require_board_pos_finite(trace_width_m, "trace_width_m")
    coupling_gap_m = _require_board_pos_finite(coupling_gap_m, "coupling_gap_m")
    sub_height_m = _require_board_pos_finite(sub_height_m, "sub_height_m")
    air_height_m = _require_board_pos_finite(air_height_m, "air_height_m")
    length_m = _require_board_pos_finite(length_m, "length_m")
    eps_r = _require_board_pos_finite(eps_r, "eps_r")
    tan_delta = _require_board_nonneg_finite(tan_delta, "tan_delta")
    if 2.0 * trace_width_m + coupling_gap_m >= board_width_m:
        raise ValueError(
            "Coupled filter 2*trace_width_m + coupling_gap_m must fit inside board_width_m"
        )
    xc = 0.5 * board_width_m
    x_left_out = xc - 0.5 * coupling_gap_m - trace_width_m
    x_left_in = xc - 0.5 * coupling_gap_m
    x_right_in = xc + 0.5 * coupling_gap_m
    x_right_out = xc + 0.5 * coupling_gap_m + trace_width_m

    xs = np.array(
        [
            0.0,
            0.5 * x_left_out,
            x_left_out,
            x_left_in,
            xc,
            x_right_in,
            x_right_out,
            0.5 * (x_right_out + board_width_m),
            board_width_m,
        ],
        dtype=np.float64,
    )
    ys = np.linspace(0.0, length_m, 7)
    verts_2d, tris = _build_structured_2d_grid(xs, ys)
    cx = np.mean(verts_2d[tris, 0], axis=1)
    cu_mask = ((cx > x_left_out) & (cx < x_left_in)) | ((cx > x_right_in) & (cx < x_right_out))

    layers = [
        PrismLayerSpec(z_bot_m=0.0, z_top_m=sub_height_m, p_z=1, eps_r=eps_r, tan_delta=tan_delta),
        PrismLayerSpec(z_bot_m=sub_height_m, z_top_m=sub_height_m + air_height_m, p_z=1, eps_r=1.0),
    ]
    z_planes = np.array([0.0, sub_height_m, sub_height_m + air_height_m], dtype=np.float64)
    layer_pz = np.array([1, 1], dtype=np.int64)
    copper_planes = [
        CopperPlaneSpec(plane_index=1, tri_mask=cu_mask, thickness_m=18.0e-6, sigma_s_per_m=5.8e7)
    ]
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d, tris, z_planes, layer_pz, [1], [cu_mask.tolist()], [False, False]
    )

    u = trace_width_m / sub_height_m
    eps_eff = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) / math.sqrt(1.0 + 12.0 / u)

    def _left_prof(x_m: float) -> float:
        return 1.0 if (x_left_out <= x_m <= x_left_in) else math.exp(
            -min(abs(x_m - x_left_out), abs(x_m - x_left_in)) / (0.6 * sub_height_m)
        )

    def _right_prof(x_m: float) -> float:
        return 1.0 if (x_right_in <= x_m <= x_right_out) else math.exp(
            -min(abs(x_m - x_right_in), abs(x_m - x_right_out)) / (0.6 * sub_height_m)
        )

    v1 = _build_port_vertical_mode_vector(raw, verts_2d, 0.0, _left_prof, [0], z_planes, layer_pz)
    v2 = _build_port_vertical_mode_vector(
        raw, verts_2d, length_m, _right_prof, [0], z_planes, layer_pz
    )

    def _alpha_fn(f_hz: float) -> list[complex]:
        k0_hat = (2.0 * math.pi * f_hz) * L0_METERS / C0_M_PER_S
        b = complex(k0_hat * math.sqrt(eps_eff))
        return [b, b]

    def _dalpha_fn(_f_hz: float) -> list[complex]:
        db = complex((L0_METERS / C0_M_PER_S) * math.sqrt(eps_eff))
        return [db, db]

    model = PrismBoardModel(
        name="coupled_filter",
        verts_2d_m=verts_2d,
        tris=tris,
        layers=layers,
        copper_planes=copper_planes,
        pec_walls=("z_bot", "z_top", "x_min", "x_max"),
        port_mode_vectors=[v1, v2],
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        z0_ohms=z0_ohms,
        port_z0_ohms=port_z0_ohm,
        reference_eps_eff=eps_eff,
        length_m=length_m,
        raw_assembly=raw,
    )

    # Smooth interior buffer-ring vertex velocity: moves interior coupling-gap edges symmetrically
    # while keeping port planes (y == 0, y == length_m) and outer walls strictly rigid!
    vel = np.zeros_like(verts_2d)
    for vi in range(verts_2d.shape[0]):
        vx, vy = float(verts_2d[vi, 0]), float(verts_2d[vi, 1])
        # Rigid port ends (keep y=0 and y=length_m fixed so port vectors v1, v2 stay invariant!)
        if vy <= 1.0e-9 or vy >= length_m - 1.0e-9:
            continue
        # Smooth longitudinal envelope peaking in the interior coupling section
        w_y = math.sin(math.pi * vy / length_m)
        if abs(vx - x_left_in) < 1.0e-9:
            vel[vi, 0] = -0.5 * w_y
        elif abs(vx - x_right_in) < 1.0e-9:
            vel[vi, 0] = +0.5 * w_y
        elif abs(vx - x_left_out) < 1.0e-9:
            vel[vi, 0] = -0.25 * w_y
        elif abs(vx - x_right_out) < 1.0e-9:
            vel[vi, 0] = +0.25 * w_y
    return model, vel


def build_prism_board_from_layout_ir(
    ir: Any,
    *,
    copper_thickness_m: float = 18.0e-6,
    sigma_s_per_m: float = 5.8e7,
    eps_snap_m: float | None = None,
    max_2d_tris: int = 2400,
    max_ports: int = 8,
    use_voronoi_lfs: bool = False,
    smd_bindings: Mapping[str, Any] | Sequence[Any] | str | Path | None = None,
) -> tuple[PrismBoardModel, dict[str, Any]]:
    """Build a 2.5D `PrismBoardModel` directly from a cleaned `LayoutDesignIR` (`V2-05`/`ENH-01`).

    Bridges KiCad / GDSII / OASIS layouts into 2.5D triangular prism FEM with:
    - Per-plane dual-sided GSTC copper masks (respecting `cutouts_xz_m` & automatic via antipads);
    - 2.5D vertical via-barrel PEC DOFs spanning `[y_bot_m, y_top_m]` via `raw["layer_vert_dofs"]`;
    - `ENH-01` 2.5D lumped SMD `R`/`L`/`C` passive impedance loads;
    - Net-aware automatic RF excitation ports (`layout_ports.json`, `schema_version="1.0"`).
    """
    from rfauto_helm.io.layout_ir import _points_in_polygon_2d

    if not ir.layers:
        raise ValueError("LayoutDesignIR requires at least one dielectric stackup layer")
    sorted_layers = sorted(ir.layers, key=lambda ly: ly.y_bot_m)
    x_span = max(float(ir.x_span_m), 1e-4)
    z_span = max(float(ir.z_span_m), 1e-4)
    span_max = max(x_span, z_span)

    # 1. Build 2D triangulation (x, z) -> PrismBoardModel (x, y) with RF-Net / ROI auto-cropping
    from rfauto_helm.fem.smd_schur_cascade import SmdBindingSpec, parse_smd_bindings_arg
    from rfauto_helm.io.layout_importers import _is_gnd_net_name

    parsed_smd_binds: dict[str, SmdBindingSpec] = parse_smd_bindings_arg(smd_bindings)
    active_ports = list(ir.ports[:max_ports])

    eff_eps_snap = (
        float(eps_snap_m) if eps_snap_m is not None else max(2.0e-6, 1.5e-4 * span_max)
    )
    all_polys_raw: list[list[list[float]]] = []
    for tr in ir.traces:
        all_polys_raw.append(
            [
                [float(tr.x_min_m), float(tr.z_min_m)],
                [float(tr.x_max_m), float(tr.z_min_m)],
                [float(tr.x_max_m), float(tr.z_max_m)],
                [float(tr.x_min_m), float(tr.z_max_m)],
            ]
        )
    for tp in ir.trace_polys:
        if len(tp.vertices_xz_m) >= 3:
            all_polys_raw.append([[float(p[0]), float(p[1])] for p in tp.vertices_xz_m])
        for hole in tp.cutouts_xz_m:
            if len(hole) >= 3:
                all_polys_raw.append([[float(p[0]), float(p[1])] for p in hole])

    total_poly_verts = sum(len(p) for p in all_polys_raw)
    decimated_budget = False
    n_ly = max(len(sorted_layers), 1)
    eff_max_2d_tris = max(256, min(int(max_2d_tris), 1600 // n_ly))

    dom_x0, dom_x1 = 0.0, x_span
    dom_z0, dom_z1 = 0.0, z_span
    roi_cropped = False

    if total_poly_verts > 1200 or len(all_polys_raw) > 120:
        rf_nets: set[str] = {
            str(pt.signal_net)
            for pt in active_ports
            if pt.signal_net and not _is_gnd_net_name(pt.signal_net)
        }
        comp_pads_map: dict[str, list[dict[str, Any]]] = getattr(ir, "component_pads", {}) or {}
        for b_name in parsed_smd_binds:
            for pr in comp_pads_map.get(b_name, ()):
                nt = str(pr.get("net", ""))
                if nt and not _is_gnd_net_name(nt):
                    rf_nets.add(nt)
        if rf_nets:
            for le in ir.lumped_elements:
                n1_s, n2_s = str(le.net1), str(le.net2)
                if n1_s in rf_nets and n2_s and not _is_gnd_net_name(n2_s):
                    rf_nets.add(n2_s)
                elif n2_s in rf_nets and n1_s and not _is_gnd_net_name(n1_s):
                    rf_nets.add(n1_s)

        roi_xs: list[float] = []
        roi_zs: list[float] = []
        for pt in active_ports:
            roi_xs.extend([float(pt.signal_xz_m[0]), float(pt.ref_gnd_xz_m[0])])
            roi_zs.extend([float(pt.signal_xz_m[1]), float(pt.ref_gnd_xz_m[1])])
        for b_name in parsed_smd_binds:
            for pr in comp_pads_map.get(b_name, ()):
                px_b, pz_b = pr["xz"]
                roi_xs.append(float(px_b))
                roi_zs.append(float(pz_b))
        for le in ir.lumped_elements:
            if le.name in parsed_smd_binds or (
                rf_nets and (le.net1 in rf_nets or le.net2 in rf_nets)
            ):
                roi_xs.extend([float(le.pad1_xz_m[0]), float(le.pad2_xz_m[0])])
                roi_zs.extend([float(le.pad1_xz_m[1]), float(le.pad2_xz_m[1])])
        if rf_nets:
            for tp in ir.trace_polys:
                if tp.net in rf_nets and len(tp.vertices_xz_m) >= 3:
                    roi_xs.extend(float(p[0]) for p in tp.vertices_xz_m)
                    roi_zs.extend(float(p[1]) for p in tp.vertices_xz_m)
            for tr in ir.traces:
                if tr.net in rf_nets:
                    roi_xs.extend([float(tr.x_min_m), float(tr.x_max_m)])
                    roi_zs.extend([float(tr.z_min_m), float(tr.z_max_m)])

        total_h = max(float(sorted_layers[-1].y_top_m - sorted_layers[0].y_bot_m), 0.5e-3)
        roi_pad = max(3.0 * total_h, 2.5e-3)
        if roi_xs and roi_zs:
            cx0 = max(0.0, min(roi_xs) - roi_pad)
            cx1 = min(x_span, max(roi_xs) + roi_pad)
            cz0 = max(0.0, min(roi_zs) - roi_pad)
            cz1 = min(z_span, max(roi_zs) + roi_pad)
            if (
                (cx1 - cx0) >= 1.0e-3
                and (cz1 - cz0) >= 1.0e-3
                and (cx1 - cx0) * (cz1 - cz0) < 0.85 * (x_span * z_span)
            ):
                dom_x0, dom_x1 = cx0, cx1
                dom_z0, dom_z1 = cz0, cz1
                roi_cropped = True

        dom_w = max(dom_x1 - dom_x0, 1.0e-4)
        dom_h = max(dom_z1 - dom_z0, 1.0e-4)
        roi_area_target = (dom_w * dom_h) / float(max(min(eff_max_2d_tris, 600), 64))

        roi_sig_polys: list[list[list[float]]] = []
        clean_fn = getattr(_helm_core, "clean_layout_polygons_rs", None)
        for tp in ir.trace_polys:
            if rf_nets and tp.net not in rf_nets:
                continue
            if len(tp.vertices_xz_m) < 3:
                continue
            pxs = [float(p[0]) for p in tp.vertices_xz_m]
            pzs = [float(p[1]) for p in tp.vertices_xz_m]
            if max(pxs) < dom_x0 or min(pxs) > dom_x1 or max(pzs) < dom_z0 or min(pzs) > dom_z1:
                continue
            clamped = [
                [min(max(float(p[0]), dom_x0), dom_x1), min(max(float(p[1]), dom_z0), dom_z1)]
                for p in tp.vertices_xz_m
            ]
            roi_sig_polys.append(clamped)
        if clean_fn is not None and roi_sig_polys:
            cleaned_roi = clean_fn(
                roi_sig_polys,
                None,
                1.0e-9,
                1.0e-12,
                max(eff_eps_snap, 2.5e-5 * max(dom_w, dom_h)),
            )
            roi_sig_polys = [
                [[float(pt[0]), float(pt[1])] for pt in sh["outer"].tolist()]
                for sh in cleaned_roi
                if len(sh["outer"].tolist()) >= 3
            ]

        roi_sig_verts = sum(len(p) for p in roi_sig_polys)
        cdt_ok = False
        if 0 < len(roi_sig_polys) <= 64 and roi_sig_verts <= 640:
            try:
                snap = _helm_core.snap_round_and_triangulate_2d_rs(
                    dom_x0,
                    dom_x1,
                    dom_z0,
                    dom_z1,
                    roi_sig_polys,
                    max(eff_eps_snap, 2.0e-5 * max(dom_w, dom_h)),
                    1.8,
                    0,
                    22.0,
                    roi_area_target,
                    bool(use_voronoi_lfs),
                    1.0,
                )
                cand_v = np.asarray(snap["vertices"], dtype=np.float64)
                cand_t = np.asarray(snap["tris"], dtype=np.int64)
                if int(cand_t.shape[0]) <= int(eff_max_2d_tris * 1.4):
                    verts_2d, tris = cand_v, cand_t
                    cdt_ok = True
                    snap_meta: dict[str, Any] = {
                        "mesher": "rf_roi_i_overlay_cdt_2p5d",
                        "decimated_to_ram_budget": False,
                        "rf_roi_cropped": roi_cropped,
                        "roi_bounds_m": [dom_x0, dom_x1, dom_z0, dom_z1],
                        "raw_polygon_count": len(all_polys_raw),
                        "roi_signal_polygon_count": len(roi_sig_polys),
                        "min_angle_deg": float(snap["min_angle_deg"]),
                        "n_2d_tris": int(tris.shape[0]),
                        "n_2d_verts": int(verts_2d.shape[0]),
                    }
            except RuntimeError:
                cdt_ok = False

        if not cdt_ok:
            decimated_budget = not roi_cropped
            n_side = int(math.sqrt(max(min(eff_max_2d_tris, 320) // 2, 36)))
            nx_g = max(8, min(n_side, 14))
            ny_g = max(8, min(n_side, 14))
            xs_set = {float(v) for v in np.linspace(dom_x0, dom_x1, nx_g + 1)}
            ys_set = {float(v) for v in np.linspace(dom_z0, dom_z1, ny_g + 1)}
            for pt in active_ports:
                xs_set.add(min(max(float(pt.signal_xz_m[0]), dom_x0), dom_x1))
                ys_set.add(min(max(float(pt.signal_xz_m[1]), dom_z0), dom_z1))
            for poly_s in roi_sig_polys[:24]:
                pxs_s = [p[0] for p in poly_s]
                pzs_s = [p[1] for p in poly_s]
                xs_set.update([min(pxs_s), max(pxs_s)])
                ys_set.update([min(pzs_s), max(pzs_s)])
            xs_arr = np.array(sorted(xs_set), dtype=np.float64)
            ys_arr = np.array(sorted(ys_set), dtype=np.float64)
            min_dx = 0.55 * dom_w / max(nx_g, 1)
            min_dy = 0.55 * dom_h / max(ny_g, 1)
            xs_clean = [float(xs_arr[0])]
            for v in xs_arr[1:]:
                if float(v) - xs_clean[-1] >= min_dx or abs(float(v) - dom_x1) < 1e-12:
                    xs_clean.append(float(v))
            if xs_clean[-1] < dom_x1 - 1e-12:
                xs_clean.append(dom_x1)
            ys_clean = [float(ys_arr[0])]
            for v in ys_arr[1:]:
                if float(v) - ys_clean[-1] >= min_dy or abs(float(v) - dom_z1) < 1e-12:
                    ys_clean.append(float(v))
            if ys_clean[-1] < dom_z1 - 1e-12:
                ys_clean.append(dom_z1)
            verts_2d, tris = _build_structured_2d_grid(
                np.asarray(xs_clean, dtype=np.float64), np.asarray(ys_clean, dtype=np.float64)
            )
            snap_meta = {
                "mesher": "rf_roi_adaptive_2p5d",
                "decimated_to_ram_budget": decimated_budget,
                "rf_roi_cropped": roi_cropped,
                "roi_bounds_m": [dom_x0, dom_x1, dom_z0, dom_z1],
                "raw_polygon_count": len(all_polys_raw),
                "raw_vertex_count": total_poly_verts,
                "n_2d_tris": int(tris.shape[0]),
                "n_2d_verts": int(verts_2d.shape[0]),
            }
    else:
        area_cap_div = (
            min(eff_max_2d_tris, 650) if total_poly_verts > 200 else min(eff_max_2d_tris, 1400)
        )
        max_area_target = (x_span * z_span) / float(max(area_cap_div, 64))
        cap_tris = (
            min(eff_max_2d_tris, 700) if total_poly_verts > 200 else int(eff_max_2d_tris * 1.4)
        )
        snap_ok = False
        snap_else: dict[str, Any] = {}
        for attempt_ang, attempt_eps, attempt_area in (
            (22.0, eff_eps_snap, max_area_target),
            (14.0, max(eff_eps_snap * 2.0, 2.0e-5 * span_max), max_area_target * 1.8),
        ):
            try:
                cand_snap = _helm_core.snap_round_and_triangulate_2d_rs(
                    0.0,
                    x_span,
                    0.0,
                    z_span,
                    all_polys_raw,
                    attempt_eps,
                    1.8,
                    0,
                    attempt_ang,
                    attempt_area,
                    bool(use_voronoi_lfs),
                    1.0,
                    cap_tris,
                )
                cand_v = np.asarray(cand_snap["vertices"], dtype=np.float64)
                cand_t = np.asarray(cand_snap["tris"], dtype=np.int64)
                if int(cand_t.shape[0]) <= cap_tris:
                    verts_2d, tris = cand_v, cand_t
                    snap_else = cand_snap
                    snap_ok = True
                    break
            except RuntimeError:
                continue

        if snap_ok:
            snap_meta = {
                "mesher": "i_overlay_snap_cdt_2p5d",
                "decimated_to_ram_budget": False,
                "rf_roi_cropped": False,
                "roi_bounds_m": [0.0, x_span, 0.0, z_span],
                "raw_polygon_count": len(all_polys_raw),
                "raw_vertex_count": total_poly_verts,
                "min_angle_deg": float(snap_else["min_angle_deg"]),
                "n_snapped_merges": int(snap_else["n_snapped_merges"]),
                "n_2d_tris": int(tris.shape[0]),
                "n_2d_verts": int(verts_2d.shape[0]),
            }
        else:
            decimated_budget = True
            n_side = int(math.sqrt(max(min(eff_max_2d_tris, 320) // 2, 36)))
            nx_g = max(8, min(n_side, 14))
            ny_g = max(8, min(n_side, 14))
            xs_set = {float(v) for v in np.linspace(0.0, x_span, nx_g + 1)}
            ys_set = {float(v) for v in np.linspace(0.0, z_span, ny_g + 1)}
            for pt in active_ports:
                xs_set.add(min(max(float(pt.signal_xz_m[0]), 0.0), x_span))
                ys_set.add(min(max(float(pt.signal_xz_m[1]), 0.0), z_span))
            for poly_s in all_polys_raw[:24]:
                pxs_s = [p[0] for p in poly_s]
                pzs_s = [p[1] for p in poly_s]
                xs_set.update([min(pxs_s), max(pxs_s)])
                ys_set.update([min(pzs_s), max(pzs_s)])
            xs_arr = np.array(sorted(xs_set), dtype=np.float64)
            ys_arr = np.array(sorted(ys_set), dtype=np.float64)
            min_dx = 0.55 * x_span / max(nx_g, 1)
            min_dy = 0.55 * z_span / max(ny_g, 1)
            xs_clean = [float(xs_arr[0])]
            for v in xs_arr[1:]:
                if float(v) - xs_clean[-1] >= min_dx or abs(float(v) - x_span) < 1e-12:
                    xs_clean.append(float(v))
            if xs_clean[-1] < x_span - 1e-12:
                xs_clean.append(x_span)
            ys_clean = [float(ys_arr[0])]
            for v in ys_arr[1:]:
                if float(v) - ys_clean[-1] >= min_dy or abs(float(v) - z_span) < 1e-12:
                    ys_clean.append(float(v))
            if ys_clean[-1] < z_span - 1e-12:
                ys_clean.append(z_span)
            verts_2d, tris = _build_structured_2d_grid(
                np.asarray(xs_clean, dtype=np.float64), np.asarray(ys_clean, dtype=np.float64)
            )
            snap_meta = {
                "mesher": "rf_roi_adaptive_2p5d",
                "decimated_to_ram_budget": decimated_budget,
                "rf_roi_cropped": False,
                "roi_bounds_m": [0.0, x_span, 0.0, z_span],
                "raw_polygon_count": len(all_polys_raw),
                "raw_vertex_count": total_poly_verts,
                "n_2d_tris": int(tris.shape[0]),
                "n_2d_verts": int(verts_2d.shape[0]),
            }

    # 2. Build stackup PrismLayerSpecs & z_planes
    #    Auto-enable p_z=2 on thick air layers and optionally insert thin transition layers
    #    min(0.24*h, 120 um) bracketing dielectric/air copper interfaces when DOF budget allows.
    n_t = int(tris.shape[0])
    sub_heights = [
        float(ly.y_top_m) - float(ly.y_bot_m)
        for ly in sorted_layers
        if float(ly.eps_r) > 1.05 and (float(ly.y_top_m) - float(ly.y_bot_m)) > 0.0
    ]
    ref_sub_h = min(sub_heights) if sub_heights else 0.0
    raw_layer_count = len(sorted_layers)
    can_split_cu = (
        total_poly_verts <= 120
        and raw_layer_count <= 4
        and ref_sub_h > 1.0e-5
        and n_t <= 1200
        and n_t * (raw_layer_count + 2) <= 5000
    )
    did_cu_split = False
    prism_layers: list[PrismLayerSpec] = []
    # Track which plane indices belong to original stackup interfaces (never classify split planes!)
    orig_plane_flags: list[bool] = [True]

    for idx_ly, ly in enumerate(sorted_layers):
        zb = float(ly.y_bot_m)
        zt = float(ly.y_top_m)
        h_ly = zt - zb
        er_ly = float(ly.eps_r)
        td_ly = float(ly.tan_delta)
        is_air = er_ly <= 1.05
        is_thick_air = (
            is_air
            and total_poly_verts <= 120
            and n_t <= 1200
            and h_ly >= max(2.0 * max(ref_sub_h, 0.25e-3), 1.0e-3)
        )

        # Split bottom dielectric right below air layer and air layer right above copper interface
        next_is_thick_air = (
            can_split_cu
            and not did_cu_split
            and not is_air
            and idx_ly + 1 < raw_layer_count
            and float(sorted_layers[idx_ly + 1].eps_r) <= 1.05
        )
        prev_was_split_sub = (
            did_cu_split
            and is_air
            and idx_ly > 0
            and abs(zb - float(sorted_layers[idx_ly - 1].y_top_m)) <= 1.0e-9
            and len(prism_layers) >= 2
            and not orig_plane_flags[-2]
        )
        if next_is_thick_air:
            h_air_next = float(sorted_layers[idx_ly + 1].y_top_m) - float(
                sorted_layers[idx_ly + 1].y_bot_m
            )
            z_split = min(0.24 * h_ly, 120.0e-6, 0.25 * h_air_next)
            if z_split > 1.0e-6 and h_ly > 2.2 * z_split and h_air_next > 2.2 * z_split:
                prism_layers.append(
                    PrismLayerSpec(
                        z_bot_m=zb,
                        z_top_m=zt - z_split,
                        p_z=1,
                        eps_r=er_ly,
                        tan_delta=td_ly,
                    )
                )
                orig_plane_flags.append(False)
                prism_layers.append(
                    PrismLayerSpec(
                        z_bot_m=zt - z_split,
                        z_top_m=zt,
                        p_z=1,
                        eps_r=er_ly,
                        tan_delta=td_ly,
                    )
                )
                orig_plane_flags.append(True)
                did_cu_split = True
                continue
        if prev_was_split_sub:
            h_sub_prev = float(sorted_layers[idx_ly - 1].y_top_m) - float(
                sorted_layers[idx_ly - 1].y_bot_m
            )
            z_split = min(0.24 * h_sub_prev, 120.0e-6, 0.25 * h_ly)
            if z_split > 1.0e-6 and h_ly > 2.2 * z_split:
                prism_layers.append(
                    PrismLayerSpec(
                        z_bot_m=zb,
                        z_top_m=zb + z_split,
                        p_z=1,
                        eps_r=er_ly,
                        tan_delta=td_ly,
                    )
                )
                orig_plane_flags.append(False)
                prism_layers.append(
                    PrismLayerSpec(
                        z_bot_m=zb + z_split,
                        z_top_m=zt,
                        p_z=2 if is_thick_air else 1,
                        eps_r=er_ly,
                        tan_delta=td_ly,
                    )
                )
                orig_plane_flags.append(True)
                continue

        prism_layers.append(
            PrismLayerSpec(
                z_bot_m=zb,
                z_top_m=zt,
                p_z=2 if is_thick_air else 1,
                eps_r=er_ly,
                tan_delta=td_ly,
            )
        )
        orig_plane_flags.append(True)

    z_planes = np.array(
        [prism_layers[0].z_bot_m] + [ly.z_top_m for ly in prism_layers], dtype=np.float64
    )
    layer_pz = np.array([int(ly.p_z) for ly in prism_layers], dtype=np.int64)
    snap_meta["z_layer_pz"] = [int(p) for p in layer_pz.tolist()]
    snap_meta["copper_transition_split"] = bool(did_cu_split)

    # 3. Classify interior copper planes (1..n_layers-1) with cutouts & antipads
    tri_cens = verts_2d[tris].mean(axis=1)  # (n_t, 2)
    min_dz = float(np.min(np.diff(z_planes))) if z_planes.size >= 2 else 1.0e-4
    y_tol = min(max(1e-6, 0.02 * (z_planes[-1] - z_planes[0])), 0.45 * max(min_dz, 1e-6))
    copper_planes: list[CopperPlaneSpec] = []
    for p_idx in range(1, len(z_planes) - 1):
        if not orig_plane_flags[p_idx]:
            continue
        yp = float(z_planes[p_idx])
        mask = np.zeros(n_t, dtype=bool)
        for tr in ir.traces:
            if abs(float(tr.y_m) - yp) <= y_tol:
                mask |= (
                    (tri_cens[:, 0] >= tr.x_min_m)
                    & (tri_cens[:, 0] <= tr.x_max_m)
                    & (tri_cens[:, 1] >= tr.z_min_m)
                    & (tri_cens[:, 1] <= tr.z_max_m)
                )
        for tp in ir.trace_polys:
            if abs(float(tp.y_m) - yp) <= y_tol and len(tp.vertices_xz_m) >= 3:
                pxs = [p[0] for p in tp.vertices_xz_m]
                pzs = [p[1] for p in tp.vertices_xz_m]
                bbox = (
                    (tri_cens[:, 0] >= min(pxs))
                    & (tri_cens[:, 0] <= max(pxs))
                    & (tri_cens[:, 1] >= min(pzs))
                    & (tri_cens[:, 1] <= max(pzs))
                )
                idx_b = np.flatnonzero(bbox)
                if idx_b.size == 0:
                    continue
                sub_pts = tri_cens[idx_b]
                m_sub = _points_in_polygon_2d(sub_pts, tp.vertices_xz_m)
                for hole in tp.cutouts_xz_m:
                    if not np.any(m_sub) or len(hole) < 3:
                        continue
                    hxs = [p[0] for p in hole]
                    hzs = [p[1] for p in hole]
                    hb = (
                        m_sub
                        & (sub_pts[:, 0] >= min(hxs))
                        & (sub_pts[:, 0] <= max(hxs))
                        & (sub_pts[:, 1] >= min(hzs))
                        & (sub_pts[:, 1] <= max(hzs))
                    )
                    idx_h = np.flatnonzero(hb)
                    if idx_h.size > 0:
                        m_sub[idx_h] &= ~_points_in_polygon_2d(sub_pts[idx_h], hole)
                mask[idx_b[m_sub]] = True
        # Subtract explicit antipad cutouts on plane `yp`
        for ap in ir.antipads:
            if abs(float(ap.y_m) - yp) <= y_tol:
                d2 = (tri_cens[:, 0] - ap.x_m) ** 2 + (tri_cens[:, 1] - ap.z_m) ** 2
                mask &= d2 > (ap.radius_m * ap.radius_m)
        if np.any(mask):
            copper_planes.append(
                CopperPlaneSpec(
                    plane_index=p_idx,
                    tri_mask=mask,
                    thickness_m=float(copper_thickness_m),
                    sigma_s_per_m=float(sigma_s_per_m),
                )
            )

    cu_idx = [cp.plane_index for cp in copper_planes]
    cu_masks = [cp.tri_mask.astype(bool).tolist() for cp in copper_planes]
    raw = _helm_core.assemble_prism_2p5d_rs(
        verts_2d,
        tris,
        z_planes,
        layer_pz,
        cu_idx if cu_idx else None,
        cu_masks if cu_masks else None,
        [False] * len(prism_layers),
    )
    n_vec_total = int(raw["n_vec_dofs"])
    n_v2 = int(verts_2d.shape[0])
    layer_vert_dofs = raw["layer_vert_dofs"]
    edges_2d = np.asarray(raw["edges_2d"], dtype=np.int64)
    plane_bot_edge_dofs = raw["plane_bot_edge_dofs"]

    # 4. 2.5D Via-Barrel vertical PEC DOFs spanning [via.y_bot_m, via.y_top_m] (cropped to ROI)
    via_pec_dofs: set[int] = set()
    n_vias_bound = 0
    roi_tol_v = max(1.0e-4, 0.02 * max(dom_x1 - dom_x0, dom_z1 - dom_z0))
    for vv in ir.vias:
        if roi_cropped and (
            vv.x_m < dom_x0 - roi_tol_v
            or vv.x_m > dom_x1 + roi_tol_v
            or vv.z_m < dom_z0 - roi_tol_v
            or vv.z_m > dom_z1 + roi_tol_v
        ):
            continue
        d2_v = (verts_2d[:, 0] - vv.x_m) ** 2 + (verts_2d[:, 1] - vv.z_m) ** 2
        inside_v = np.flatnonzero(d2_v <= (vv.radius_m * 1.15) ** 2)
        if inside_v.size == 0:
            inside_v = np.array([int(np.argmin(d2_v))], dtype=np.int64)
        bound_this = False
        for ell, ly in enumerate(prism_layers):
            z_mid = 0.5 * (ly.z_bot_m + ly.z_top_m)
            if vv.y_bot_m - 1e-9 <= z_mid <= vv.y_top_m + 1e-9:
                for vd_arr in layer_vert_dofs[ell]:
                    for vi in inside_v:
                        via_pec_dofs.add(int(vd_arr[int(vi)]))
                        bound_this = True
        if bound_this:
            n_vias_bound += 1

    # 5. ENH-01 + IDEA-23/78 + v2.2.0 N-port: 2.5D lumped SMDs OR promoted Schur internal ports
    lumped_board_elems: list[LumpedBoardElement] = []
    promoted_smd_gap_vecs: list[tuple[SmdBindingSpec, np.ndarray]] = []
    promoted_smd_2p_specs: list[tuple[SmdBindingSpec, Any]] = []
    handled_smd_names: set[str] = set()

    if ir.lumped_elements and edges_2d.shape[0] > 0:
        e_mid = 0.5 * (verts_2d[edges_2d[:, 0]] + verts_2d[edges_2d[:, 1]])
        e_vec = verts_2d[edges_2d[:, 1]] - verts_2d[edges_2d[:, 0]]
        e_len = np.maximum(np.linalg.norm(e_vec, axis=1), 1e-12)
        for le in ir.lumped_elements:
            p1 = np.array(le.pad1_xz_m, dtype=np.float64)
            p2 = np.array(le.pad2_xz_m, dtype=np.float64)
            mid_pt = 0.5 * (p1 + p2)
            if (
                roi_cropped
                and le.name not in parsed_smd_binds
                and (
                    mid_pt[0] < dom_x0 - roi_tol_v
                    or mid_pt[0] > dom_x1 + roi_tol_v
                    or mid_pt[1] < dom_z0 - roi_tol_v
                    or mid_pt[1] > dom_z1 + roi_tol_v
                )
            ):
                continue
            gap_vec = p2 - p1
            gap_len = max(float(np.linalg.norm(gap_vec)), 1e-6)
            gap_hat = gap_vec / gap_len
            perp_hat = np.array([-gap_hat[1], gap_hat[0]], dtype=np.float64)
            p_plane = int(np.argmin(np.abs(z_planes - float(le.y_m))))
            # Select bridging edges inside the pad1->pad2 rectangular gap strip aligned with gap_vec
            rel_mid = e_mid - mid_pt[np.newaxis, :]
            proj_along = np.abs(rel_mid @ gap_hat)
            proj_perp = np.abs(rel_mid @ perp_hat)
            dot_align = (e_vec @ gap_hat) / e_len
            half_len = max(0.55 * gap_len, float(np.min(e_len)) * 0.75)
            half_wid = max(0.35 * gap_len, 1.0e-4)
            strip_mask = (
                (proj_along <= half_len)
                & (proj_perp <= half_wid)
                & (np.abs(dot_align) > 0.5)
            )
            v_l = np.zeros(n_vec_total, dtype=np.float64)
            if np.any(strip_mask):
                cand_e = np.flatnonzero(strip_mask)
                raw_w = np.abs(dot_align[cand_e]) * e_len[cand_e]
                w_sum = max(float(np.sum(raw_w)), 1.0e-30)
                for e_idx, w_val in zip(cand_e.tolist(), (raw_w / w_sum).tolist(), strict=True):
                    w_dof = int(plane_bot_edge_dofs[p_plane][e_idx, 0])
                    sgn = 1.0 if float(dot_align[e_idx]) >= 0.0 else -1.0
                    v_l[w_dof] += sgn * w_val
            else:
                d_e = np.linalg.norm(rel_mid, axis=1)
                best_e = int(np.argmin(d_e))
                w_dof = int(plane_bot_edge_dofs[p_plane][best_e, 0])
                sgn = 1.0 if float(dot_align[best_e]) >= 0.0 else -1.0
                v_l[w_dof] = sgn

            if le.name in parsed_smd_binds:
                handled_smd_names.add(le.name)
                bspec = parsed_smd_binds[le.name]
                if bspec.value_si is None and bspec.kind != "s2p":
                    bspec = SmdBindingSpec(
                        name=bspec.name,
                        kind=bspec.kind,
                        value_si=float(le.value_si),
                        s2p_path=bspec.s2p_path,
                        z0_ohm=bspec.z0_ohm,
                        tunable=bspec.tunable,
                        min_value_si=bspec.min_value_si,
                        max_value_si=bspec.max_value_si,
                        port_topology=bspec.port_topology,
                    )
                is_multi_pad = (
                    bspec.port_topology == "pad_2port"
                    or (
                        bspec.kind == "s2p"
                        and bspec.s2p_path is not None
                        and Path(bspec.s2p_path).suffix.lower() != ".s1p"
                    )
                )
                if is_multi_pad:
                    promoted_smd_2p_specs.append((bspec, le))
                else:
                    promoted_smd_gap_vecs.append((bspec, v_l))
            else:
                lumped_board_elems.append(
                    LumpedBoardElement(
                        name=le.name,
                        kind=le.kind,
                        value_si=float(le.value_si),
                        mode_vec=v_l,
                    )
                )

    # 6. Net-aware automatic port excitation vectors (never colliding with PEC walls or vias!)
    pec_walls_tuple = ("z_bot", "z_top")
    wall_pec_set: set[int] = set(int(d) for d in raw["z_bot_dofs"]) | set(
        int(d) for d in raw["z_top_dofs"]
    )
    active_ports = list(ir.ports[:max_ports])
    port_vecs: list[np.ndarray] = []
    # Pick primary substrate layer index (layer 0 = bottom dielectric)
    sub_ell = 0
    sub_er = max(float(prism_layers[sub_ell].eps_r), 1.0)
    eps_eff = 0.5 * (sub_er + 1.0)

    def _infer_port_width_and_dir(
        px: float,
        pz: float,
        y_port: float,
        *,
        width_hint_m: float | None = None,
        orient_deg_hint: float | None = None,
    ) -> tuple[float, tuple[float, float]]:
        """Infer transverse current-sheet width `W` and unit transverse vector `(tx, tz)`."""
        # Direction along the trace propagation axis (perpendicular to cross-section sheet).
        if orient_deg_hint is not None:
            ang = math.radians(float(orient_deg_hint))
            # Cross-section is perpendicular to trace axis
            t_hat = (-math.sin(ang), math.cos(ang))
        else:
            t_hat = (1.0, 0.0)
        w_found = float(width_hint_m) if width_hint_m is not None and width_hint_m > 0.0 else 0.0
        if w_found <= 0.0:
            # Check nearby trace rectangles on `y_port`
            for tr in ir.traces:
                if abs(float(tr.y_m) - y_port) <= max(y_tol * 2.0, 1.0e-5):
                    dx_tr = float(tr.x_max_m) - float(tr.x_min_m)
                    dz_tr = float(tr.z_max_m) - float(tr.z_min_m)
                    if (
                        float(tr.x_min_m) - 2.0e-4 <= px <= float(tr.x_max_m) + 2.0e-4
                        and float(tr.z_min_m) - 2.0e-4 <= pz <= float(tr.z_max_m) + 2.0e-4
                    ):
                        if dz_tr >= dx_tr:
                            w_found = dx_tr
                            if orient_deg_hint is None:
                                t_hat = (1.0, 0.0)
                        else:
                            w_found = dz_tr
                            if orient_deg_hint is None:
                                t_hat = (0.0, 1.0)
                        break
        if w_found <= 0.0:
            # Check nearby trace_polys bbox on `y_port`
            for tp in ir.trace_polys:
                if (
                    abs(float(tp.y_m) - y_port) <= max(y_tol * 2.0, 1.0e-5)
                    and len(tp.vertices_xz_m) >= 3
                ):
                    pxs_t = [float(p[0]) for p in tp.vertices_xz_m]
                    pzs_t = [float(p[1]) for p in tp.vertices_xz_m]
                    if (
                        min(pxs_t) - 2.0e-4 <= px <= max(pxs_t) + 2.0e-4
                        and min(pzs_t) - 2.0e-4 <= pz <= max(pzs_t) + 2.0e-4
                    ):
                        dx_p = max(pxs_t) - min(pxs_t)
                        dz_p = max(pzs_t) - min(pzs_t)
                        w_found = min(dx_p, dz_p)
                        if orient_deg_hint is None:
                            t_hat = (1.0, 0.0) if dz_p >= dx_p else (0.0, 1.0)
                        break
        if w_found <= 0.0:
            w_found = max(2.5e-4, 0.03 * max(dom_x1 - dom_x0, dom_z1 - dom_z0))
        return w_found, t_hat

    # Precompute vertex sets strictly lying on each classified copper plane to prevent
    # localized/P2 current sheets from leaking weight onto non-copper dielectric vertices.
    cu_plane_verts: dict[int, set[int]] = {}
    for cp in copper_planes:
        cp_tris = tris[np.asarray(cp.tri_mask, dtype=bool)]
        if cp_tris.size > 0:
            cu_plane_verts[int(cp.plane_index)] = {int(v) for v in np.unique(cp_tris).tolist()}

    def _make_localized_port_vec(
        px: float,
        pz: float,
        y_port: float,
        *,
        exclude_dofs: set[int] | None = None,
        width_m: float | None = None,
        orientation_deg: float | None = None,
    ) -> np.ndarray | None:
        """Build a pure copper-vertex anisotropic Gaussian vertical current sheet.

        Strictly confines weights to copper vertices on the port plane when present
        (zero edge selection, avoiding staggered diagonal edge bias across meshes):
          `sigma_n = max(0.14 * w_sheet, 0.12e-3)`
          `sigma_t = max(0.45 * w_sheet, 0.30e-3)`
          `d2 = (proj_n / sigma_n)**2 + (proj_t / sigma_t)**2`
        Selects free vertices with `d2 <= 18.0` (falling back to top-4 smallest `d2`),
        weighted by `exp(-0.5 * d2)` and normalized per layer so `sum == 1.0`.
        """
        # Find spanned layers from z_bot up to y_port (at least layer 0)
        ell_hi = 0
        for ell, ly in enumerate(prism_layers):
            if ly.z_top_m <= y_port + max(y_tol, 1.0e-6):
                ell_hi = ell
        cu_verts: set[int] = set()
        if cu_plane_verts:
            p_near = min(cu_plane_verts.keys(), key=lambda pi: abs(float(z_planes[pi]) - y_port))
            if abs(float(z_planes[p_near]) - y_port) <= max(y_tol * 2.0, 1.0e-5):
                cu_verts = cu_plane_verts[p_near]
        v_p = np.zeros(n_vec_total, dtype=np.float64)
        ex_set = exclude_dofs or set()
        blocked = wall_pec_set | via_pec_dofs | ex_set
        w_sheet, (tx, tz) = _infer_port_width_and_dir(
            px, pz, y_port, width_hint_m=width_m, orient_deg_hint=orientation_deg
        )
        # Normal to transverse sheet (along trace propagation axis)
        nx_s, nz_s = -tz, tx
        sigma_n = max(0.14 * w_sheet, 0.12e-3)
        sigma_t = max(0.45 * w_sheet, 0.30e-3)
        rel_v = verts_2d - np.array([px, pz], dtype=np.float64)[np.newaxis, :]
        proj_t = np.abs(rel_v[:, 0] * tx + rel_v[:, 1] * tz)
        proj_n = np.abs(rel_v[:, 0] * nx_s + rel_v[:, 1] * nz_s)
        d2_all = (proj_n / sigma_n) ** 2 + (proj_t / sigma_t) ** 2

        vertex_pools: tuple[list[int], ...] = (
            (sorted(cu_verts), list(range(n_v2))) if cu_verts else (list(range(n_v2)),)
        )
        used_any = False
        for pool in vertex_pools:
            if not pool:
                continue
            pool_arr = np.asarray(pool, dtype=np.int64)
            layer_assigned = False
            for ell in range(ell_hi + 1):
                lvd0 = layer_vert_dofs[ell][0]
                free_list = [
                    int(vi)
                    for vi in pool_arr.tolist()
                    if int(lvd0[int(vi)]) not in blocked
                ]
                if not free_list:
                    continue
                free_arr = np.asarray(free_list, dtype=np.int64)
                d2_sub = d2_all[free_arr]
                keep = d2_sub <= 18.0
                if np.any(keep):
                    sel_vi = free_arr[keep]
                    sel_d2 = d2_sub[keep]
                else:
                    order_k = np.argsort(d2_sub)[: min(4, free_arr.size)]
                    sel_vi = free_arr[order_k]
                    sel_d2 = d2_sub[order_k]
                raw_w = np.exp(-0.5 * sel_d2)
                w_sum = float(np.sum(raw_w))
                if w_sum <= 1.0e-30:
                    continue
                norm_w = raw_w / w_sum
                for vi_i, w_i in zip(sel_vi.tolist(), norm_w.tolist(), strict=True):
                    v_p[int(lvd0[vi_i])] = w_i
                layer_assigned = True
                used_any = True
            if layer_assigned:
                break
        if not used_any or not np.any(v_p != 0.0):
            return None
        return v_p

    used_ports_meta: list[Any] = []
    used_port_dofs: set[int] = set()
    # Track per-port kind tuple: ("ext"|"qtem"|"smd_gap"|"smd_pad", z0_ohm, eps_eff_qtem)
    port_kinds: list[tuple[str, float, float]] = []
    edge_tol_z = max(1.0e-4, 0.02 * max(dom_z1 - dom_z0, 1.0e-4))
    edge_tol_x = max(1.0e-4, 0.02 * max(dom_x1 - dom_x0, 1.0e-4))
    qtem_diel_cache: dict[tuple[int, int, int], float] = {}

    for ap in active_ports:
        ap_x = float(ap.signal_xz_m[0])
        ap_z = float(ap.signal_xz_m[1])
        ap_y = float(ap.y_m)
        ap_z0 = float(getattr(ap, "z0_ohm", 50.0) or 50.0)
        ap_w = getattr(ap, "width_m", None)
        ap_ang = getattr(ap, "orientation_deg", None)

        # Prefer exact 2D QTEM edge port when external port is flush with any of the 4 board edges
        vp_qtem: np.ndarray | None = None
        eps_eff_q = eps_eff
        z0_q = ap_z0
        flush_spec: tuple[Literal[0, 1], float, float, float, float] | None = None
        if abs(ap_z - dom_z0) <= edge_tol_z:
            flush_spec = (1, dom_z0, ap_x, dom_x0, dom_x1)
        elif abs(ap_z - dom_z1) <= edge_tol_z:
            flush_spec = (1, dom_z1, ap_x, dom_x0, dom_x1)
        elif abs(ap_x - dom_x0) <= edge_tol_x:
            flush_spec = (0, dom_x0, ap_z, dom_z0, dom_z1)
        elif abs(ap_x - dom_x1) <= edge_tol_x:
            flush_spec = (0, dom_x1, ap_z, dom_z0, dom_z1)
        if len(prism_layers) >= 2 and flush_spec is not None:
            norm_ax, y_flush, ap_t, dom_t0, dom_t1 = flush_spec
            w_inf, _ = _infer_port_width_and_dir(
                ap_x, ap_z, ap_y, width_hint_m=ap_w, orient_deg_hint=ap_ang
            )
            tr_lo = max(dom_t0, ap_t - 0.5 * w_inf)
            tr_hi = min(dom_t1, ap_t + 0.5 * w_inf)
            tp_idx = int(np.argmin(np.abs(z_planes - ap_y)))
            tp_idx = max(1, min(tp_idx, len(z_planes) - 2))
            if tr_hi - tr_lo > 1.0e-5 and orig_plane_flags[tp_idx]:
                cache_key_q = (int(norm_ax), tp_idx, int(round(w_inf * 1.0e7)))
                cached_ee = qtem_diel_cache.get(cache_key_q)
                try:
                    vp_cand, ee_cand, z0_cand = _build_port_qtem_mode_vector(
                        raw,
                        verts_2d,
                        tris,
                        prism_layers,
                        z_planes,
                        layer_pz,
                        pec_walls_tuple,
                        y_flush,
                        (tr_lo, tr_hi),
                        tp_idx,
                        compute_dielectric=(cached_ee is None),
                        normal_axis=norm_ax,
                    )
                    if np.all(np.isfinite(vp_cand)) and np.any(vp_cand != 0.0) and z0_cand > 1.0:
                        vp_qtem = vp_cand
                        if cached_ee is None:
                            qtem_diel_cache[cache_key_q] = float(ee_cand)
                            cached_ee = float(ee_cand)
                        eps_eff_q = float(cached_ee)
                        z0_q = float(z0_cand)
                except (ValueError, RuntimeError):
                    vp_qtem = None

        if vp_qtem is not None:
            port_vecs.append(vp_qtem)
            port_kinds.append(("qtem", z0_q, eps_eff_q))
            used_ports_meta.append(ap)
            used_port_dofs.update(int(i) for i in np.flatnonzero(np.abs(vp_qtem) > 0.0))
            continue

        vp = _make_localized_port_vec(
            ap_x,
            ap_z,
            ap_y,
            width_m=float(ap_w) if ap_w is not None else None,
            orientation_deg=float(ap_ang) if ap_ang is not None else None,
        )
        if vp is not None:
            port_vecs.append(vp)
            port_kinds.append(("ext", ap_z0, eps_eff))
            used_ports_meta.append(ap)
            used_port_dofs.update(int(i) for i in np.flatnonzero(np.abs(vp) > 0.0))

    if not port_vecs:
        for px_f, pz_f in (
            (0.5 * (dom_x0 + dom_x1), dom_z0 + 0.1 * (dom_z1 - dom_z0)),
            (0.5 * (dom_x0 + dom_x1), dom_z0 + 0.9 * (dom_z1 - dom_z0)),
        ):
            vp = _make_localized_port_vec(px_f, pz_f, prism_layers[0].z_top_m)
            if vp is not None:
                port_vecs.append(vp)
                port_kinds.append(("ext", 50.0, eps_eff))
                used_port_dofs.update(int(i) for i in np.flatnonzero(np.abs(vp) > 0.0))

    n_ext_ports = len(port_vecs)
    # Append internal SMD Schur ports (1-port gap or 2-port pad-pair) after external ports!
    smd_schur_slots: list[tuple[SmdBindingSpec, tuple[int, ...]]] = []
    int_cursor = 0

    for bspec, v_l in promoted_smd_gap_vecs:
        if float(np.linalg.norm(v_l)) <= 0.0:
            continue
        port_vecs.append(v_l)
        port_kinds.append(("smd_gap", float(bspec.z0_ohm), eps_eff))
        smd_schur_slots.append((bspec, (int_cursor,)))
        int_cursor += 1

    for bspec, le in promoted_smd_2p_specs:
        le_w = float(getattr(le, "width_m", 0.0) or 0.0) or None
        vp1 = _make_localized_port_vec(
            float(le.pad1_xz_m[0]),
            float(le.pad1_xz_m[1]),
            float(le.y_m),
            exclude_dofs=used_port_dofs,
            width_m=le_w,
        )
        if vp1 is None:
            continue
        d1 = {int(i) for i in np.flatnonzero(np.abs(vp1) > 0.0)}
        vp2 = _make_localized_port_vec(
            float(le.pad2_xz_m[0]),
            float(le.pad2_xz_m[1]),
            float(le.y_m),
            exclude_dofs=used_port_dofs | d1,
            width_m=le_w,
        )
        if vp2 is None:
            continue
        d2 = {int(i) for i in np.flatnonzero(np.abs(vp2) > 0.0)}
        used_port_dofs.update(d1 | d2)
        port_vecs.append(vp1)
        port_vecs.append(vp2)
        port_kinds.append(("smd_pad", float(bspec.z0_ohm), eps_eff))
        port_kinds.append(("smd_pad", float(bspec.z0_ohm), eps_eff))
        smd_schur_slots.append((bspec, (int_cursor, int_cursor + 1)))
        int_cursor += 2

    comp_pads_all: dict[str, list[dict[str, Any]]] = getattr(ir, "component_pads", {}) or {}
    for b_name, bspec in parsed_smd_binds.items():
        if b_name in handled_smd_names:
            continue
        cp_list = comp_pads_all.get(b_name, [])
        if not cp_list:
            continue
        target_np = len(cp_list)
        if bspec.kind == "s2p" and bspec.s2p_path is not None:
            from rfauto_helm.io.neutral_contract import read_touchstone

            sp_hdr = read_touchstone(bspec.s2p_path)
            target_np = int(sp_hdr.s_matrix.shape[1])
        non_gnd_cp = [
            p for p in cp_list if not _is_gnd_net_name(str(p.get("net", "")))
        ]
        sel_pads = non_gnd_cp if len(non_gnd_cp) == target_np else cp_list[:target_np]
        if len(sel_pads) != target_np:
            continue
        loc_vecs: list[np.ndarray] = []
        loc_dofs: set[int] = set()
        for pr in sel_pads:
            pr_w_raw = pr.get("width_m") or pr.get("pad_width_m")
            pr_w = float(pr_w_raw) if pr_w_raw is not None and float(pr_w_raw) > 0.0 else None
            pr_ang_raw = pr.get("orientation_deg")
            pr_ang = float(pr_ang_raw) if pr_ang_raw is not None else None
            vp_n = _make_localized_port_vec(
                float(pr["xz"][0]),
                float(pr["xz"][1]),
                float(pr["y_m"]),
                exclude_dofs=used_port_dofs | loc_dofs,
                width_m=pr_w,
                orientation_deg=pr_ang,
            )
            if vp_n is None:
                break
            loc_vecs.append(vp_n)
            loc_dofs.update(int(i) for i in np.flatnonzero(np.abs(vp_n) > 0.0))
        if len(loc_vecs) == target_np:
            used_port_dofs.update(loc_dofs)
            slot_ids = tuple(range(int_cursor, int_cursor + target_np))
            for vp_n in loc_vecs:
                port_vecs.append(vp_n)
                port_kinds.append(("smd_pad", float(bspec.z0_ohm), eps_eff))
            smd_schur_slots.append((bspec, slot_ids))
            int_cursor += target_np

    def _alpha_fn(f_hz: float) -> list[complex]:
        omega = 2.0 * math.pi * float(f_hz)
        k0_hat = omega * L0_METERS / C0_M_PER_S
        out_a: list[complex] = []
        for pk, z0_p, ee_p in port_kinds:
            if pk == "qtem":
                out_a.append(complex(max(k0_hat * math.sqrt(max(ee_p, 1.0)), 1e-12)))
            else:
                out_a.append(complex(max(omega * MU0_H_PER_M * L0_METERS / max(z0_p, 1e-6), 1e-12)))
        return out_a

    def _dalpha_fn(_f_hz: float) -> list[complex]:
        dk0_dw = L0_METERS / C0_M_PER_S
        out_da: list[complex] = []
        for pk, z0_p, ee_p in port_kinds:
            if pk == "qtem":
                out_da.append(complex(dk0_dw * math.sqrt(max(ee_p, 1.0))))
            else:
                out_da.append(complex(MU0_H_PER_M * L0_METERS / max(z0_p, 1e-6)))
        return out_da

    snap_meta["n_vias_bound"] = n_vias_bound
    vias_ir = getattr(ir, "vias", ()) or ()
    snap_meta["max_via_length_m"] = (
        float(max(abs(float(v.y_top_m) - float(v.y_bot_m)) for v in vias_ir))
        if vias_ir
        else None
    )
    snap_meta["x_span_m"] = float(x_span)
    snap_meta["z_span_m"] = float(z_span)
    snap_meta["sub_height_m"] = float(sorted_layers[0].y_top_m - sorted_layers[0].y_bot_m)
    snap_meta["encl_height_m"] = float(
        max(float(ly.y_top_m) for ly in sorted_layers)
        - min(float(ly.y_bot_m) for ly in sorted_layers)
    )
    snap_meta["n_lumped_elements"] = len(lumped_board_elems)
    snap_meta["n_auto_ports"] = n_ext_ports
    snap_meta["n_ext_ports"] = n_ext_ports
    snap_meta["n_qtem_edge_ports"] = sum(1 for pk, _, _ in port_kinds if pk == "qtem")
    snap_meta["n_smd_internal_ports"] = int_cursor
    snap_meta["smd_schur_slots"] = smd_schur_slots

    port_z_list = [float(z0_p) for _pk, z0_p, _ee in port_kinds]
    ext_z0 = float(port_z_list[0]) if port_z_list else 50.0
    model = PrismBoardModel(
        name=str(ir.name),
        verts_2d_m=verts_2d,
        tris=tris,
        layers=prism_layers,
        copper_planes=copper_planes,
        pec_walls=pec_walls_tuple,
        port_mode_vectors=port_vecs,
        port_alpha_fn=_alpha_fn,
        port_dalpha_domega_fn=_dalpha_fn,
        extra_pec_dofs=sorted(via_pec_dofs),
        lumped_elements=lumped_board_elems,
        z0_ohms=ext_z0,
        port_z0_ohms=port_z_list if port_z_list else None,
        port_modal_z0_ohms=port_z_list if port_z_list else None,
        reference_eps_eff=eps_eff,
        length_m=max(dom_z1 - dom_z0, 1.0e-4),
        snap_meta=snap_meta,
        raw_assembly=raw,
    )
    ports_receipt = ir.layout_ports_receipt()
    ports_receipt["n_ports_bound"] = n_ext_ports
    ports_receipt["n_smd_internal_ports"] = int_cursor
    ports_receipt["n_vias_bound"] = n_vias_bound
    ports_receipt["n_lumped_elements_bound"] = len(lumped_board_elems)
    ports_receipt["decimated_to_ram_budget"] = decimated_budget
    return model, ports_receipt


def compute_kicad_edge_sensitivity_and_patch(
    model: PrismBoardModel,
    x_sol: np.ndarray,
    freq_hz: float,
    ir: Any,
    *,
    min_trace_width_m: float = 1.0e-4,
    max_shift_m: float = 5.0e-5,
    max_segments: int = 16,
    fd_step: float = 1.0e-7,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Zero-extra-solve per-trace-segment edge-shift sensitivity & DRC layout patch (`IDEA-22`).

    For each KiCad `(segment ...)` recorded in `ir.trace_segments`, builds smooth localized
    width-widening (`vel_w`) and length-shift (`vel_l`) mesh velocities keeping all port/outer
    vertices rigid, evaluates exact reciprocal adjoint `dS/d(width)` and `dS/d(length)` via
    `model.compute_buffer_ring_gradient`, and emits a structured DRC-bounded patch JSON ready
    for `apply_kicad_layout_patch(src_pcb, patch, dst_pcb)`.
    """
    verts = model.verts_2d_m
    x_lo, x_hi = float(np.min(verts[:, 0])), float(np.max(verts[:, 0]))
    y_lo, y_hi = float(np.min(verts[:, 1])), float(np.max(verts[:, 1]))
    span = max(x_hi - x_lo, y_hi - y_lo, 1.0e-4)
    tol_b = 1.0e-7 * span
    interior_mask = (
        (verts[:, 0] > x_lo + tol_b)
        & (verts[:, 0] < x_hi - tol_b)
        & (verts[:, 1] > y_lo + tol_b)
        & (verts[:, 1] < y_hi - tol_b)
    )

    # Identify port-supporting vertices so port modes stay strictly rigid!
    port_verts: set[int] = set()
    for ap in getattr(ir, "ports", ()):
        px, pz = float(ap.signal_xz_m[0]), float(ap.signal_xz_m[1])
        d2 = (verts[:, 0] - px) ** 2 + (verts[:, 1] - pz) ** 2
        if d2.size > 0:
            port_verts.add(int(np.argmin(d2)))
    for pv in port_verts:
        interior_mask[pv] = False

    s_cur = model.postprocess_s(freq_hz, x_sol)
    s11_cur = complex(s_cur[0, 0]) if model.n_ports >= 1 else 0.0 + 0.0j

    raw_segs = list(getattr(ir, "trace_segments", ()))
    sig_segs = [
        sg for sg in raw_segs if str(sg.net).upper() not in ("GND", "AGND", "DGND", "VSS", "PGND")
    ]
    cand_segs = sig_segs if sig_segs else raw_segs
    cand_segs.sort(
        key=lambda sg: math.hypot(
            sg.local_end_xz_m[0] - sg.local_start_xz_m[0],
            sg.local_end_xz_m[1] - sg.local_start_xz_m[1],
        ),
        reverse=True,
    )
    selected_segs = cand_segs[: max(1, int(max_segments))]

    # Characteristic 2D mesh pitch so localized velocity smoothly touches adjacent triangles
    e_arr = np.asarray(model.raw["edges_2d"], dtype=np.int64)
    med_h = (
        float(np.median(np.linalg.norm(verts[e_arr[:, 1]] - verts[e_arr[:, 0]], axis=1)))
        if e_arr.size > 0
        else 0.05 * span
    )
    infl_r = max(1.6 * med_h, 0.05 * span)

    seg_rows: list[dict[str, Any]] = []
    patch_rows: list[dict[str, Any]] = []
    min_w_mm = float(min_trace_width_m) * 1.0e3
    max_shift_mm = float(max_shift_m) * 1.0e3

    for sg in selected_segs:
        p0 = np.array(sg.local_start_xz_m, dtype=np.float64)
        p1 = np.array(sg.local_end_xz_m, dtype=np.float64)
        dvec = p1 - p0
        seg_len = float(np.linalg.norm(dvec))
        if seg_len <= 1.0e-7:
            continue
        t_hat = dvec / seg_len
        n_hat = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)
        w_m = max(float(sg.width_mm) * 1.0e-3, 1.0e-5)

        rel = verts - p0[np.newaxis, :]
        s_proj = rel @ t_hat
        n_proj = rel @ n_hat
        s_clamp = np.clip(s_proj, 0.0, seg_len)
        closest = p0[np.newaxis, :] + s_clamp[:, np.newaxis] * t_hat[np.newaxis, :]
        dist = np.linalg.norm(verts - closest, axis=1)

        # Smooth localized velocity for transverse width (d/dw) & longitudinal shift (d/dl)
        rad = max(infl_r, 1.2 * w_m)
        w_decay = np.clip(1.0 - dist / rad, 0.0, 1.0) ** 2
        w_decay[~interior_mask] = 0.0

        # Transverse widening: +0.5*n_hat on +side, -0.5*n_hat on -side
        side_sgn = np.tanh(n_proj / max(0.25 * w_m, 0.25 * med_h))
        vel_w = (0.5 * w_decay * side_sgn)[:, np.newaxis] * n_hat[np.newaxis, :]

        # Longitudinal length extension near end p1 (zero at p0)
        end_w = np.clip(s_proj / max(seg_len, 1e-6), 0.0, 1.0)
        vel_l = (w_decay * end_w)[:, np.newaxis] * t_hat[np.newaxis, :]

        if float(np.max(np.linalg.norm(vel_w, axis=1))) <= 1.0e-12:
            # Fallback to nearest interior vertex to segment midpoint so patch is always actionable
            mid_p = 0.5 * (p0 + p1)
            int_ids = np.flatnonzero(interior_mask)
            if int_ids.size == 0:
                continue
            near_v = int(int_ids[int(np.argmin(np.linalg.norm(verts[int_ids] - mid_p, axis=1)))])
            vel_w[near_v] = 0.5 * n_hat
            vel_l[near_v] = 0.5 * t_hat

        gw = model.compute_buffer_ring_gradient(freq_hz, x_sol, vel_w, fd_step=fd_step)
        gl = model.compute_buffer_ring_gradient(freq_hz, x_sol, vel_l, fd_step=fd_step)
        ds_dw = np.asarray(gw["dS_dp"], dtype=np.complex128)
        ds_dl = np.asarray(gl["dS_dp"], dtype=np.complex128)

        d_s11sq_dw = float(2.0 * np.real(np.conj(s11_cur) * ds_dw[0, 0]))
        d_s11sq_dl = float(2.0 * np.real(np.conj(s11_cur) * ds_dl[0, 0]))
        sens_mag = float(
            math.hypot(float(np.linalg.norm(ds_dw)), float(np.linalg.norm(ds_dl)))
        )

        # Propose DRC-bounded micro-adjustment moving along steepest descent of |S11|^2
        raw_dw_m = (
            -math.copysign(min(max_shift_m, 1.0e-7 * abs(d_s11sq_dw)), d_s11sq_dw)
            if abs(d_s11sq_dw) > 1e-18
            else 0.0
        )
        raw_dl_m = (
            -math.copysign(min(max_shift_m, 1.0e-7 * abs(d_s11sq_dl)), d_s11sq_dl)
            if abs(d_s11sq_dl) > 1e-18
            else 0.0
        )
        # Ensure non-trivial bounded suggestion when gradient is non-zero
        if abs(d_s11sq_dw) > 1e-12 and abs(raw_dw_m) < 1.0e-6:
            raw_dw_m = -math.copysign(min(max_shift_m, 5.0e-6), d_s11sq_dw)
        if abs(d_s11sq_dl) > 1e-12 and abs(raw_dl_m) < 1.0e-6:
            raw_dl_m = -math.copysign(min(max_shift_m, 5.0e-6), d_s11sq_dl)

        dw_mm = max(-max_shift_mm, min(max_shift_mm, raw_dw_m * 1.0e3))
        new_w_mm = max(min_w_mm, float(sg.width_mm) + dw_mm)
        dw_mm_eff = new_w_mm - float(sg.width_mm)

        dl_mm = max(-max_shift_mm, min(max_shift_mm, raw_dl_m * 1.0e3))
        new_end_mm = (
            float(sg.end_mm[0]) + dl_mm * float(t_hat[0]),
            float(sg.end_mm[1]) + dl_mm * float(t_hat[1]),
        )

        seg_rows.append(
            {
                "seg_id": sg.seg_id,
                "index_in_file": int(sg.index_in_file),
                "layer": sg.layer_name,
                "net": sg.net,
                "width_mm": float(sg.width_mm),
                "length_mm": float(seg_len * 1.0e3),
                "sensitivity_norm": sens_mag,
                "d_s11_sq_d_width_per_m": d_s11sq_dw,
                "d_s11_sq_d_length_per_m": d_s11sq_dl,
                "dS11_dw_re": float(ds_dw[0, 0].real),
                "dS11_dw_im": float(ds_dw[0, 0].imag),
                "dS11_dl_re": float(ds_dl[0, 0].real),
                "dS11_dl_im": float(ds_dl[0, 0].imag),
                "proposed_delta_width_mm": float(dw_mm_eff),
                "proposed_delta_length_mm": float(dl_mm),
            }
        )
        patch_rows.append(
            {
                "seg_id": sg.seg_id,
                "index_in_file": int(sg.index_in_file),
                "layer": sg.layer_name,
                "net": sg.net,
                "old_width_mm": float(sg.width_mm),
                "new_width_mm": float(new_w_mm),
                "delta_width_mm": float(dw_mm_eff),
                "old_start_mm": [float(sg.start_mm[0]), float(sg.start_mm[1])],
                "old_end_mm": [float(sg.end_mm[0]), float(sg.end_mm[1])],
                "new_end_mm": [float(new_end_mm[0]), float(new_end_mm[1])],
                "delta_length_mm": float(dl_mm),
                "drc_legal": bool(new_w_mm >= min_w_mm - 1e-12),
            }
        )

    order = sorted(
        range(len(seg_rows)), key=lambda i: seg_rows[i]["sensitivity_norm"], reverse=True
    )
    seg_rows = [seg_rows[i] for i in order]
    patch_rows = [patch_rows[i] for i in order]

    sens_out: dict[str, Any] = {
        "method": "kicad_segment_edge_shift_reciprocal_adjoint",
        "freq_hz": float(freq_hz),
        "n_extra_solves": 0,
        "n_segments_evaluated": len(seg_rows),
        "segment_sensitivities": seg_rows,
    }
    patch_out: dict[str, Any] = {
        "schema_version": "1.0",
        "source_method": "reciprocal_adjoint_kicad_edge_patch_v210",
        "layout_name": str(getattr(ir, "name", model.name)),
        "freq_hz": float(freq_hz),
        "min_trace_width_mm": float(min_w_mm),
        "max_shift_mm": float(max_shift_mm),
        "n_segments_patched": len(patch_rows),
        "drc_all_legal": all(bool(p["drc_legal"]) for p in patch_rows),
        "segment_patches": patch_rows,
        "derived": True,
        "is_health_verdict": False,
    }
    return sens_out, patch_out


def run_board_case(
    case: str,
    freqs_hz: np.ndarray,
    *,
    layout_file: str | Path | None = None,
    compute_adjoint: bool = False,
    compute_sensitivity_map: bool = False,
    emit_layout_patch: str | Path | None = None,
    smd_bindings: Mapping[str, Any] | Sequence[Any] | str | Path | None = None,
    smd_tune: bool = False,
    deterministic: bool = False,
    export_spice_subckt_path: str | None = None,
    max_anchors: int = 8,
    spec_overrides: Mapping[str, Any] | None = None,
    use_voronoi_lfs: bool = False,
    prefix_v_real: np.ndarray | None = None,
    solver_hints: str | Path | Mapping[str, Any] | None = None,
    contract_mask: str | Path | Mapping[str, Any] | None = None,
    optimize_homotopy_alpha: float | None = None,
    etch_corners_um: float | None = None,
    etch_out_dir: str | Path | None = None,
    rfjit_cache_dir: str | Path | None = None,
    backend: str = "auto",
) -> dict[str, Any]:
    """High-level entry point executing a canonical or layout-imported 2.5D board prism sweep."""
    t_rbc_start = time.perf_counter()
    if backend not in ("auto", "mkl_pardiso", "faer_sparse"):
        raise ValueError(
            f"Unsupported board backend {backend!r}; expected 'auto', 'mkl_pardiso', "
            "or 'faer_sparse'"
        )
    _mkl_rt_avail = False
    if backend != "faer_sparse":
        _mkl_p_chk = get_mkl_rt_path()
        _mkl_rt_avail = bool(_mkl_p_chk and _helm_core.has_pardiso_64(_mkl_p_chk))
    if backend == "mkl_pardiso" and not _mkl_rt_avail:
        raise RuntimeError(
            "Requested backend 'mkl_pardiso' is not available in this environment."
        )
    ov = dict(spec_overrides) if spec_overrides is not None else {}
    if use_voronoi_lfs:
        ov["use_voronoi_lfs"] = True
    vel: np.ndarray | None = None
    layout_ports_out: dict[str, Any] | None = None
    ir_obj: Any = None
    eff_layout = layout_file if layout_file is not None else ov.get("layout_file")
    eff_smd_bindings = smd_bindings if smd_bindings is not None else ov.get("smd_bindings")

    # Also parse optional JSON `dispersive` dict into Debye/DjordjevicSarkar model
    if isinstance(ov.get("dispersive"), Mapping):
        ov["dispersive"] = resolve_dispersion_model(dict(ov["dispersive"]))
    if ov.get("dispersive") is not None and not isinstance(
        ov["dispersive"], (DjordjevicSarkarModel, DebyeModel)
    ):
        ov["dispersive"] = resolve_dispersion_model(ov["dispersive"])
    if ov.get("dispersive") is not None:
        f_lo_aud = max(float(freqs_hz[0]) if freqs_hz.size else 1.0e6, 1.0e6)
        f_hi_aud = max(float(freqs_hz[-1]) if freqs_hz.size else 1.0e10, f_lo_aud * 10.0)
        aud_d = validate_material_passivity_causality(
            ov["dispersive"], np.geomspace(f_lo_aud, f_hi_aud, 16)
        )
        if not aud_d["passed"]:
            raise ValueError(
                f"Dispersive material failed passivity/causality audit: {aud_d['violations']}"
            )

    if eff_layout is not None:
        from rfauto_helm.io.layout_importers import load_any_layout_or_cam_to_ir
        from rfauto_helm.io.layout_ir import StackupLayer

        lp = Path(eff_layout)
        ly_objs = (
            [StackupLayer(**d) for d in ov["layers"]]
            if isinstance(ov.get("layers"), list) and ov["layers"]
            else None
        )
        ly_map = ov.get("layer_y_map") if isinstance(ov.get("layer_y_map"), dict) else None
        ir_obj = load_any_layout_or_cam_to_ir(
            lp,
            layer_y_map=ly_map,
            layers=ly_objs,
            stackup_spec=(
                ov
                if (ly_objs or ly_map or "stackup" in ov or "eps_r" in ov or "tan_delta" in ov)
                else None
            ),
            name=lp.stem,
            margin_x_m=float(
                ov.get(
                    "margin_x_m",
                    0.5e-3 if lp.suffix.lower() in (".xml", ".cvg", ".ipc2581") else 0.0,
                )
            ),
            clean_boolean=bool(ov.get("clean_boolean", True)),
            simplify_tol_m=float(
                ov.get(
                    "simplify_tol_m",
                    2.0e-6 if lp.suffix.lower() in (".xml", ".cvg", ".ipc2581") else 0.0,
                )
            ),
        )
        model, layout_ports_out = build_prism_board_from_layout_ir(
            ir_obj,
            copper_thickness_m=float(ov.get("copper_thickness_m", 18.0e-6)),
            sigma_s_per_m=float(ov.get("sigma_s_per_m", 5.8e7)),
            max_2d_tris=int(ov.get("max_2d_tris", 2400)),
            use_voronoi_lfs=bool(ov.get("use_voronoi_lfs", False)),
            smd_bindings=eff_smd_bindings,
        )
        if ov.get("port_z0_ohm") is not None or ov.get("z0_ohms") is not None:
            model.port_z0_ohms = _resolve_port_z0_array(
                model.n_ports,
                float(ov.get("z0_ohms", model.z0_ohms)),
                ov.get("port_z0_ohm"),
            )
            if model.port_z0_ohms.size > 0 and np.allclose(
                model.port_z0_ohms, model.port_z0_ohms[0]
            ):
                model.z0_ohms = float(model.port_z0_ohms[0])
        if ov.get("dispersive") is not None:
            raise ValueError(
                f"Dispersive material model is not supported for board case {case!r} with "
                "layout_file; apply dispersion per-layer in the Layout IR stackup."
            )
    elif case in ("microstrip_50ohm", "prism_microstrip_50ohm"):
        allowed = {
            "board_width_m",
            "trace_width_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "dispersive",
            "copper_thickness_m",
            "sigma_s_per_m",
            "rough_top_area_ratio",
            "rough_bot_area_ratio",
            "pml_sigma_z",
            "pml_thickness_m",
            "eps_snap_m",
            "use_snap_cdt",
            "use_voronoi_lfs",
            "lfs_scale",
            "use_edge_grading",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        model = build_prism_microstrip_50ohm(**{k: v for k, v in ov.items() if k in allowed})
    elif case in ("stripline_50ohm", "prism_stripline_50ohm"):
        allowed = {
            "width_m",
            "height_m",
            "b_ground_spacing_m",
            "board_width_m",
            "trace_width_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "dispersive",
            "nx",
            "ny",
            "copper_thickness_m",
            "sigma_s_per_m",
            "use_gstc_copper",
            "rough_top_area_ratio",
            "rough_bot_area_ratio",
            "z0_ohms",
            "port_z0_ohm",
        }
        model = build_prism_stripline_50ohm(**{k: v for k, v in ov.items() if k in allowed})
    elif case in ("coupled_filter", "prism_coupled_filter"):
        if ov.get("dispersive") is not None:
            raise ValueError(
                f"Dispersive material model is not supported for board case {case!r}; "
                "use microstrip_50ohm, stripline_50ohm, or waveguide_prism."
            )
        allowed = {
            "board_width_m",
            "trace_width_m",
            "coupling_gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "z0_ohms",
            "port_z0_ohm",
        }
        model, vel = build_prism_coupled_filter(**{k: v for k, v in ov.items() if k in allowed})
    elif case in ("cpwg_50ohm", "prism_cpwg_50ohm"):
        if ov.get("dispersive") is not None:
            raise ValueError(
                f"Dispersive material model is not supported for board case {case!r}; "
                "use microstrip_50ohm, stripline_50ohm, or waveguide_prism."
            )
        cpwg_ov = dict(ov)
        if "gap_m" not in cpwg_ov and "signal_ground_gap_m" in cpwg_ov:
            cpwg_ov["gap_m"] = cpwg_ov["signal_ground_gap_m"]
        allowed = {
            "board_width_m",
            "trace_width_m",
            "gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        model = build_prism_cpwg_50ohm(**{k: v for k, v in cpwg_ov.items() if k in allowed})
    elif case in ("diff_microstrip_100ohm", "prism_diff_microstrip_100ohm"):
        if ov.get("dispersive") is not None:
            raise ValueError(
                f"Dispersive material model is not supported for board case {case!r}; "
                "use microstrip_50ohm, stripline_50ohm, or waveguide_prism."
            )
        diff_ov = dict(ov)
        if "gap_m" not in diff_ov and "coupling_gap_m" in diff_ov:
            diff_ov["gap_m"] = diff_ov["coupling_gap_m"]
        allowed = {
            "board_width_m",
            "trace_width_m",
            "gap_m",
            "sub_height_m",
            "air_height_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "copper_thickness_m",
            "sigma_s_per_m",
            "edge_h_m",
            "ny_edge_graded",
            "z0_ohms",
            "port_z0_ohm",
        }
        model = build_prism_diff_microstrip_100ohm(
            **{k: v for k, v in diff_ov.items() if k in allowed}
        )
    elif case in ("waveguide_prism", "prism_waveguide_cavity"):
        allowed = {
            "a_m",
            "b_m",
            "length_m",
            "eps_r",
            "tan_delta",
            "dispersive",
            "nx",
            "ny",
            "p_z",
            "z0_ohms",
            "port_z0_ohm",
        }
        model = build_prism_waveguide_cavity(**{k: v for k, v in ov.items() if k in allowed})
    else:
        raise ValueError(
            f"Unknown board case {case!r}; expected microstrip_50ohm, cpwg_50ohm, "
            "diff_microstrip_100ohm, stripline_50ohm, coupled_filter, or waveguide_prism"
        )

    f_arr = np.asarray(freqs_hz, dtype=np.float64).ravel()
    t_mesh_assemble_s = time.perf_counter() - t_rbc_start
    t_sweep_start = time.perf_counter()

    def _default_interior_velocity(mod: PrismBoardModel) -> np.ndarray:
        v_gen = np.zeros_like(mod.verts_2d_m)
        x_min = float(np.min(mod.verts_2d_m[:, 0]))
        x_max = float(np.max(mod.verts_2d_m[:, 0]))
        y_min = float(np.min(mod.verts_2d_m[:, 1]))
        y_max = float(np.max(mod.verts_2d_m[:, 1]))
        for vi in range(mod.verts_2d_m.shape[0]):
            vx, vy = float(mod.verts_2d_m[vi, 0]), float(mod.verts_2d_m[vi, 1])
            if (
                vx > x_min + 1e-9
                and vx < x_max - 1e-9
                and vy > y_min + 1e-9
                and vy < y_max - 1e-9
            ):
                # Symmetric trace-width breathing mode (left expands -x, right expands +x):
                # produces non-zero physical dS/dW without artificial cancellation on mirror meshes.
                wx = -math.sin(2.0 * math.pi * (vx - x_min) / (x_max - x_min))
                wy = math.sin(math.pi * (vy - y_min) / (y_max - y_min))
                v_gen[vi, 0] = 0.5 * wx * wy
        return v_gen

    homotopy_out: dict[str, Any] | None = None
    rfjit_cache: RfJitSchurCache | None = (
        RfJitSchurCache(rfjit_cache_dir) if rfjit_cache_dir is not None else None
    )
    rfjit_key: str | None = None
    rfjit_cache_hit = False
    eff_prefix_v_real = prefix_v_real
    if rfjit_cache is not None and optimize_homotopy_alpha is None and eff_prefix_v_real is None:
        rfjit_key = compute_board_rfjit_key(
            case_name=str(case),
            model_name=str(model.name),
            n_free=int(model.n_free),
            n_ports=int(model.n_ports),
            z0_ohms=float(model.z0_ohms),
            port_z0_ohms=np.asarray(model.port_z0_ohms, dtype=np.float64),
            affine_blocks=model.affine_blocks,
            freqs_hz=f_arr,
            max_anchors=int(max_anchors),
            use_voronoi_lfs=bool(ov.get("use_voronoi_lfs", False)),
            port_mode_mat=model.port_mode_mat if model.n_ports > 0 else None,
        )
        loaded_rfjit = rfjit_cache.load(rfjit_key)
        if loaded_rfjit is not None:
            v_real_mm, manifest_rfjit = loaded_rfjit
            if (
                v_real_mm.ndim == 2
                and int(v_real_mm.shape[0]) == int(model.n_free)
                and int(v_real_mm.shape[1]) > 0
                and manifest_rfjit.get("backend") == "affine_krylov_v_real"
            ):
                eff_prefix_v_real = np.array(v_real_mm, dtype=np.float64, copy=True)
                rfjit_cache_hit = True
            del v_real_mm

    if optimize_homotopy_alpha is not None:
        a0 = max(0.0, float(optimize_homotopy_alpha))
        if vel is None:
            vel = _default_interior_velocity(model)
        sched = (a0, 0.35 * a0, 0.0) if a0 > 0.0 else (0.0,)
        homotopy_out = model.optimize_with_homotopy_damping(
            f_arr,
            vel,
            homotopy_alpha_schedule=sched,
            trace_width_m=float(ov["trace_width_m"]) if "trace_width_m" in ov else None,
            coupling_gap_m=float(ov["coupling_gap_m"]) if "coupling_gap_m" in ov else None,
            max_anchors=max_anchors,
            backend=backend,
            deterministic=deterministic,
        )
        model = homotopy_out["final_model"]
        sweep = homotopy_out["final_sweep"]
    else:
        if deterministic:
            from rfauto_helm.backends.determinism import deterministic_execution

            with deterministic_execution(True):
                sweep = model.sweep_affine_krylov(
                    f_arr,
                    max_anchors=max_anchors,
                    prefix_v_real=eff_prefix_v_real,
                    solver_hints=solver_hints,
                    backend=backend,
                )
        else:
            sweep = model.sweep_affine_krylov(
                f_arr,
                max_anchors=max_anchors,
                prefix_v_real=eff_prefix_v_real,
                solver_hints=solver_hints,
                backend=backend,
            )
        if (
            rfjit_cache is not None
            and rfjit_key is not None
            and not rfjit_cache_hit
            and sweep.v_real.ndim == 2
            and int(sweep.v_real.shape[0]) == int(model.n_free)
            and int(sweep.v_real.shape[1]) > 0
        ):
            rfjit_cache.save(
                rfjit_key,
                np.ascontiguousarray(sweep.v_real, dtype=np.float64),
                backend="affine_krylov_v_real",
                freq_hz=float(f_arr[-1]) if f_arr.size > 0 else 0.0,
            )

    t_sweep_s = time.perf_counter() - t_sweep_start
    t_post_start = time.perf_counter()

    # IDEA-23 + IDEA-78: Millisecond multi-port SMD .s2p / tunable R-L-C Schur cascade
    smd_schur_out: dict[str, Any] | None = None
    smd_tuner: Any = None
    schur_slots = model.snap_meta.get("smd_schur_slots")
    if schur_slots:
        from rfauto_helm.fem.smd_schur_cascade import BoardSmdSchurTuner
        n_ext_p = int(model.snap_meta.get("n_ext_ports", model.n_ports))
        smd_tuner = BoardSmdSchurTuner(
            sweep.freqs_hz,
            sweep.s_matrices,
            n_ext_p,
            schur_slots,
            z0_ext_ohm=model.z0_ohms,
        )
        if smd_tune:
            tune_res = smd_tuner.tune_matching()
            sweep.s_matrices = tune_res["s_matrix"]
            smd_schur_out = {
                "n_ext_ports": n_ext_p,
                "n_smd_internal_ports": int(model.snap_meta.get("n_smd_internal_ports", 0)),
                "n_em_resolves": 0,
                "tuned": bool(tune_res["tuned"]),
                "n_evals": int(tune_res["n_evals"]),
                "wall_time_ms": float(tune_res["wall_time_ms"]),
                "initial_params": tune_res["initial_params"],
                "optimized_params": tune_res["optimized_params"],
                "initial_s11_mean_db": float(tune_res.get("initial_s11_mean_db", 0.0)),
                "optimized_s11_mean_db": float(tune_res.get("optimized_s11_mean_db", 0.0)),
                "bindings": [
                    {
                        "name": sp.name,
                        "kind": sp.kind,
                        "s2p_path": sp.s2p_path,
                        "ports": list(pts),
                    }
                    for sp, pts in schur_slots
                ],
            }
        else:
            cas_res = smd_tuner.cascade(compute_gradients=True)
            sweep.s_matrices = cas_res["s_matrix"]
            smd_schur_out = {
                "n_ext_ports": n_ext_p,
                "n_smd_internal_ports": int(model.snap_meta.get("n_smd_internal_ports", 0)),
                "n_em_resolves": 0,
                "tuned": False,
                "cascade_time_ms": float(cas_res["cascade_time_ms"]),
                "param_values": cas_res["param_values"],
                "grad_max_abs": {
                    k: float(np.max(np.abs(v))) for k, v in cas_res["dS_dp"].items()
                },
                "bindings": [
                    {
                        "name": sp.name,
                        "kind": sp.kind,
                        "s2p_path": sp.s2p_path,
                        "ports": list(pts),
                    }
                    for sp, pts in schur_slots
                ],
            }
        # Live Bug B fix: recompute Poynting passivity max singular value on cascaded S-matrix
        if sweep.s_matrices.size > 0 and sweep.poynting_audit is not None:
            from dataclasses import replace as _dc_replace

            bare_max_sv = float(sweep.poynting_audit.max_s_singular_value)
            casc_max_sv = float(np.max(np.linalg.svd(sweep.s_matrices, compute_uv=False)))
            sweep.poynting_audit = _dc_replace(
                sweep.poynting_audit,
                max_s_singular_value=casc_max_sv,
                max_s_singular_value_bare=bare_max_sv,
                passed=bool(sweep.poynting_audit.passed and casc_max_sv <= 1.0 + 1.0e-6),
            )

    fsi_out: dict[str, Any] | None = None
    if contract_mask is not None:
        from rfauto_helm.solver.contract_mask import (
            evaluate_fsi_early_kill,
            load_contract_mask,
        )

        mask_obj = load_contract_mask(contract_mask)
        fsi_out = evaluate_fsi_early_kill(sweep.freqs_hz, sweep.s_matrices, mask_obj)

    adjoint_out: dict[str, Any] | None = None
    sens_map_out: dict[str, Any] | None = None
    layout_patch_out: dict[str, Any] | None = None
    if compute_adjoint or compute_sensitivity_map or emit_layout_patch is not None:
        mid_f = float(f_arr[f_arr.size // 2])
        if mid_f <= 0.0:
            pos = f_arr[f_arr > 0.0]
            mid_f = float(pos[pos.size // 2])
        direct = model.solve_direct_ruiz(mid_f, precision="c64_direct")
        if vel is None:
            vel = _default_interior_velocity(model)
        if compute_adjoint:
            adjoint_out = model.compute_buffer_ring_gradient(mid_f, direct["x"], vel)
            adjoint_out["freq_hz"] = mid_f
        if compute_sensitivity_map:
            sens_map_out = model.compute_sensitivity_attribution(mid_f, direct["x"], vel)
        if ir_obj is not None and getattr(ir_obj, "trace_segments", None):
            edge_sens, layout_patch_out = compute_kicad_edge_sensitivity_and_patch(
                model,
                direct["x"],
                mid_f,
                ir_obj,
                min_trace_width_m=float(ov.get("min_trace_width_m", 1.0e-4)),
                max_shift_m=float(ov.get("max_patch_shift_m", 5.0e-5)),
            )
            if sens_map_out is not None:
                sens_map_out["kicad_segment_edge_sensitivities"] = edge_sens[
                    "segment_sensitivities"
                ]
            elif compute_sensitivity_map or emit_layout_patch is not None:
                sens_map_out = edge_sens
        if emit_layout_patch is not None and layout_patch_out is not None:
            import json as _json

            lp_out = Path(emit_layout_patch)
            lp_out.parent.mkdir(parents=True, exist_ok=True)
            lp_out.write_text(
                _json.dumps(layout_patch_out, allow_nan=False, indent=2) + "\n", encoding="utf-8"
            )

    etch_out: dict[str, Any] | None = None
    if etch_corners_um is not None:
        etch_ov = dict(ov)
        if homotopy_out is not None:
            if homotopy_out.get("final_trace_width_m") is not None:
                etch_ov["trace_width_m"] = float(homotopy_out["final_trace_width_m"])
            if homotopy_out.get("final_coupling_gap_m") is not None:
                etch_ov["coupling_gap_m"] = float(homotopy_out["final_coupling_gap_m"])
        etch_out = evaluate_and_optimize_etch_corners(
            case,
            f_arr,
            delta_um=float(etch_corners_um),
            out_dir=etch_out_dir,
            spec_overrides=etch_ov,
            max_anchors=min(max_anchors, 6),
            backend=backend,
            deterministic=deterministic,
            layout_file=eff_layout,
        )

    # Honest analytical modal Z0 telemetry (reported in JSON without altering S-param renorm)
    reported_modal_z0: list[float | None] = [float(z) for z in model.port_modal_z0_ohms]
    if eff_layout is not None and ir_obj is not None:
        sub_ly = sorted(ir_obj.layers, key=lambda ly: ly.y_bot_m)[0] if ir_obj.layers else None
        h_sub_m = (
            max(float(sub_ly.y_top_m - sub_ly.y_bot_m), 1.0e-6)
            if sub_ly is not None
            else 0.0
        )
        er_sub = float(sub_ly.eps_r) if sub_ly is not None else 1.0
        w_est_m: float | None = None
        if getattr(ir_obj, "trace_segments", None):
            widths_m = [
                float(sg.width_mm) * 1.0e-3
                for sg in ir_obj.trace_segments
                if float(sg.width_mm) > 0.0
            ]
            if widths_m:
                w_est_m = float(np.median(widths_m))
        elif getattr(ir_obj, "traces", None):
            tr0 = ir_obj.traces[0]
            w_est_m = float(min(abs(tr0.x_max_m - tr0.x_min_m), abs(tr0.z_max_m - tr0.z_min_m)))
        if w_est_m is not None and w_est_m > 0.0 and h_sub_m > 0.0:
            z0_est = _hammerstad_jensen_microstrip_z0(w_est_m, h_sub_m, er_sub)
            n_ext_r = int(model.snap_meta.get("n_ext_ports", model.n_ports))
            reported_modal_z0 = [z0_est] * n_ext_r + reported_modal_z0[n_ext_r:]
    elif case in ("waveguide_prism", "prism_waveguide_cavity"):
        a_wg = float(ov.get("a_m", 0.02286))
        er_wg = float(ov.get("eps_r", 1.0))
        pos_f = f_arr[f_arr > 0.0]
        f_mid_wg = float(0.5 * (pos_f[0] + pos_f[-1])) if pos_f.size > 0 else 10.3e9
        fc_wg = C0_M_PER_S / (2.0 * a_wg * math.sqrt(er_wg))
        if f_mid_wg > fc_wg:
            z_te_mid = (376.730313668 / math.sqrt(er_wg)) / math.sqrt(
                1.0 - (fc_wg / f_mid_wg) ** 2
            )
            reported_modal_z0 = [float(z_te_mid)] * model.n_ports
        else:
            reported_modal_z0 = [None] * model.n_ports
    elif case in ("coupled_filter", "prism_coupled_filter"):
        w_cf = float(ov.get("trace_width_m", 0.0010))
        h_cf = float(ov.get("sub_height_m", 0.000508))
        er_cf = float(ov.get("eps_r", 3.48))
        z0_cf = _hammerstad_jensen_microstrip_z0(w_cf, h_cf, er_cf)
        reported_modal_z0 = [float(z0_cf)] * model.n_ports

    spice_info: dict[str, Any] | None = None
    if export_spice_subckt_path is not None:
        from rfauto_helm.io.passive_spice_rom import (
            build_passive_spice_rom,
            export_passive_spice_subckt,
        )

        rom = build_passive_spice_rom(sweep.freqs_hz, sweep.s_matrices, z0_ohms=model.z0_ohms)
        export_passive_spice_subckt(
            rom, export_spice_subckt_path, subckt_name=f"HELM_{model.name.upper()}"
        )
        rom_warnings: list[str] = []
        if float(rom.fit_rel_err) > 0.05:
            rom_warnings.append(
                f"SPICE ROM fit_rel_err={rom.fit_rel_err:.3f} exceeds 5%; "
                "increase sweep frequency density or pole count before transient signoff."
            )
        spice_info = {
            "path": str(export_spice_subckt_path),
            "n_states": int(rom.A.shape[0]),
            "fit_rel_err": float(rom.fit_rel_err),
            "n_hamiltonian_violations": int(rom.n_hamiltonian_violations),
            "n_half_hamiltonian_violations": int(rom.n_hamiltonian_violations),
            "max_sv_over_axis": float(rom.max_sv_over_axis),
            "warnings": rom_warnings,
        }

    t_post_s = time.perf_counter() - t_post_start
    t_total_board_s = max(
        time.perf_counter() - t_rbc_start, t_mesh_assemble_s + t_sweep_s + t_post_s
    )
    board_backend_name = str(
        model.snap_meta.get("actual_backend_name")
        or (
            "mkl_pardiso_mtype6"
            if (backend != "faer_sparse" and _mkl_rt_avail and int(model.n_free) >= 64)
            else "faer_sparse"
        )
    )
    return {
        "model": model,
        "sweep": sweep,
        "poynting_audit": sweep.poynting_audit,
        "backend_name": board_backend_name,
        "adjoint": adjoint_out,
        "sensitivity_map": sens_map_out,
        "layout_patch": layout_patch_out,
        "smd_schur": smd_schur_out,
        "smd_tuner": smd_tuner,
        "symmetry_folding": model.snap_meta.get("symmetry_folding"),
        "homotopy_optimization": (
            {
                k: v
                for k, v in homotopy_out.items()
                if k not in ("final_model", "final_sweep")
            }
            if homotopy_out is not None
            else None
        ),
        "etch_corners": etch_out,
        "fsi_early_kill": fsi_out,
        "spice_rom": spice_info,
        "layout_ports": layout_ports_out,
        "reported_modal_z0_ohms": reported_modal_z0,
        "rfjit_cache_dir": str(rfjit_cache_dir) if rfjit_cache_dir is not None else None,
        "rfjit_cache_hit": bool(rfjit_cache_hit),
        "rfjit_key": rfjit_key,
        "backends": list_sparse_direct_backends(),
        "timing": {
            "t_mesh_assemble_s": float(t_mesh_assemble_s),
            "t_sweep_s": float(t_sweep_s),
            "t_online_sweep_s": float(sweep.online_sweep_ms) * 1.0e-3,
            "t_anchor_factor_s": max(0.0, float(t_sweep_s) - float(sweep.online_sweep_ms) * 1.0e-3),
            "t_post_s": float(t_post_s),
            "t_total_e2e_s": float(t_total_board_s),
        },
    }


__all__ = [
    "CopperPlaneSpec",
    "LumpedBoardElement",
    "PoyntingAuditCertificate",
    "PrismBoardModel",
    "PrismLayerSpec",
    "audit_subspace_poynting",
    "build_prism_board_from_layout_ir",
    "build_prism_coupled_filter",
    "build_prism_cpwg_50ohm",
    "build_prism_diff_microstrip_100ohm",
    "build_prism_microstrip_50ohm",
    "build_prism_stripline_50ohm",
    "build_prism_waveguide_cavity",
    "compute_kicad_edge_sensitivity_and_patch",
    "evaluate_and_optimize_etch_corners",
    "list_sparse_direct_backends",
    "project_2p5d_drc_and_ale_cbf",
    "run_board_case",
]
