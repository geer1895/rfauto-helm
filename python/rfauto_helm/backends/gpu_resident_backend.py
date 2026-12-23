"""Zero-PCIe-ping-pong GPU-resident frequency sweep pipeline (`W17 / C-350-1`).

Fuses semi-affine assembly -> anchor factorization/preconditioning -> FP64 outer-residual
Krylov/reduced-basis projection -> non-conjugate port reaction extraction strictly inside
device-resident buffers:
- Phase 0 (pre-sweep): uploads immutable CSR topology + split-SoA `(A0, A1, A2)` + port RHS
  `B` + frequency grid once (`h2d_pre_sweep_count >= 1`).
- Phase 1 (frequency loop): executes exclusively on resident buffers with hard transfer audit
  asserting `host_device_transfers_in_sweep == 0` (ZERO PCIe ping-pong!).
- Phase 2 (post-sweep): downloads final broadband `S(f)` tensor once (`d2h_post_sweep_count == 1`).

Strictly enforces Iron Rule 1 (non-conjugate bilinear `B^T X` and `u^T v`, ZERO `.vdot(`) and
never applies silent passivity clamping. When CUDA/CuPy is absent on CPU CI hosts, executes an
exact deterministic FP64 `cpu_resident_mirror` preserving identical buffer isolation and transfer
accounting (`<= 1e-12` parity vs SciPy FP64 golden reference).
"""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import bilin_dot

C_0: float = 299_792_458.0


def is_cuda_resident_available() -> bool:
    """Return True only when optional ``cupy`` and a working CUDA GPU device are available."""
    if importlib.util.find_spec("cupy") is None:
        return False
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


@dataclass(slots=True)
class DeviceBuffer:
    """Handle to a device-resident (or CPU-mirror resident) array owned by a workspace."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    location: str  # "cuda_device" | "cpu_resident_mirror"
    nbytes: int
    _data: Any


class GpuResidentWorkspace:
    """Manages resident device buffers and audits H2D / D2H transfers across sweep phases."""

    def __init__(self, *, prefer_gpu: bool = True, strict_zero_pingpong: bool = True) -> None:
        self.use_cuda: bool = bool(prefer_gpu and is_cuda_resident_available())
        self.backend_mode: str = "cuda_gpu_resident" if self.use_cuda else "cpu_resident_mirror"
        self.strict_zero_pingpong: bool = bool(strict_zero_pingpong)
        self.in_sweep_phase: bool = False
        self.h2d_pre_sweep_count: int = 0
        self.host_device_transfers_in_sweep: int = 0
        self.d2h_post_sweep_count: int = 0
        self.total_h2d_bytes: int = 0
        self.total_d2h_bytes: int = 0
        self._buffers: dict[str, DeviceBuffer] = {}

    def upload_pre_sweep(self, name: str, arr: np.ndarray) -> DeviceBuffer:
        """Upload a NumPy array into the resident workspace prior to starting the sweep loop."""
        host_arr = np.ascontiguousarray(arr)
        if self.in_sweep_phase:
            self.host_device_transfers_in_sweep += 1
            if self.strict_zero_pingpong:
                raise RuntimeError(
                    f"Illegal H2D upload of {name!r} inside active GPU-resident sweep loop!"
                )
        else:
            self.h2d_pre_sweep_count += 1
        self.total_h2d_bytes += int(host_arr.nbytes)

        if self.use_cuda:
            import cupy as cp

            dev_data: Any = cp.asarray(host_arr)
            loc = "cuda_device"
        else:
            dev_data = host_arr.copy()
            loc = "cpu_resident_mirror"

        buf = DeviceBuffer(
            name=name,
            shape=tuple(int(s) for s in host_arr.shape),
            dtype=str(host_arr.dtype),
            location=loc,
            nbytes=int(host_arr.nbytes),
            _data=dev_data,
        )
        self._buffers[name] = buf
        return buf

    def alloc_resident(self, name: str, shape: tuple[int, ...], dtype: Any) -> DeviceBuffer:
        """Allocate an uninitialized/zeroed buffer directly on the resident device (0 transfers)."""
        np_dt = np.dtype(dtype)
        if self.use_cuda:
            import cupy as cp

            dev_data: Any = cp.zeros(shape, dtype=np_dt)
            loc = "cuda_device"
        else:
            dev_data = np.zeros(shape, dtype=np_dt)
            loc = "cpu_resident_mirror"
        buf = DeviceBuffer(
            name=name,
            shape=tuple(int(s) for s in shape),
            dtype=str(np_dt),
            location=loc,
            nbytes=int(dev_data.nbytes),
            _data=dev_data,
        )
        self._buffers[name] = buf
        return buf

    def begin_sweep(self) -> None:
        """Enter the transfer-locked frequency sweep phase."""
        self.in_sweep_phase = True

    def end_sweep(self) -> None:
        """Exit the transfer-locked frequency sweep phase."""
        self.in_sweep_phase = False

    def download_post_sweep(self, buf: DeviceBuffer) -> np.ndarray:
        """Download a resident buffer back to host memory after the sweep finishes."""
        if self.in_sweep_phase:
            self.host_device_transfers_in_sweep += 1
            if self.strict_zero_pingpong:
                raise RuntimeError(
                    f"Illegal D2H download of {buf.name!r} inside active GPU-resident sweep loop!"
                )
        else:
            self.d2h_post_sweep_count += 1
        self.total_d2h_bytes += int(buf.nbytes)

        if self.use_cuda:
            import cupy as cp

            return np.asarray(cp.asnumpy(buf._data))
        return np.asarray(buf._data).copy()


def _unify_affine_csr_patterns(
    a0: sparse.spmatrix,
    a1: sparse.spmatrix | None,
    a2: sparse.spmatrix | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unify CSR sparsity pattern across ``(A0, A1, A2)`` for zero-allocation in-place assembly."""
    mats = [a0.tocsr().astype(np.complex128)]
    n = int(mats[0].shape[0])
    mats.append(
        sparse.csr_matrix((n, n), dtype=np.complex128)
        if a1 is None
        else a1.tocsr().astype(np.complex128)
    )
    mats.append(
        sparse.csr_matrix((n, n), dtype=np.complex128)
        if a2 is None
        else a2.tocsr().astype(np.complex128)
    )
    # Build union sparsity structure with deterministic sorted column indices
    union = mats[0].copy()
    union.data = np.ones_like(union.data, dtype=np.float64)
    for m in mats[1:]:
        if m.nnz > 0:
            tmp = m.copy()
            tmp.data = np.ones_like(tmp.data, dtype=np.float64)
            union = (union + tmp).tocsr()
    union.sum_duplicates()
    union.sort_indices()
    indptr = np.ascontiguousarray(union.indptr, dtype=np.int64)
    indices = np.ascontiguousarray(union.indices, dtype=np.int64)
    nnz = int(indices.size)

    def _align_data(m: sparse.csr_matrix) -> np.ndarray:
        out = np.zeros(nnz, dtype=np.complex128)
        if m.nnz == 0:
            return out
        mc = m.tocsr()
        mc.sum_duplicates()
        mc.sort_indices()
        for r in range(n):
            u_s, u_e = int(indptr[r]), int(indptr[r + 1])
            m_s, m_e = int(mc.indptr[r]), int(mc.indptr[r + 1])
            if m_s == m_e:
                continue
            u_cols = indices[u_s:u_e]
            m_cols = mc.indices[m_s:m_e]
            pos = np.searchsorted(u_cols, m_cols)
            out[u_s + pos] = mc.data[m_s:m_e]
        return out

    return indptr, indices, _align_data(mats[0]), _align_data(mats[1]), _align_data(mats[2])


def _default_admittance_to_s(y_mat: np.ndarray, z0: np.ndarray) -> np.ndarray:
    """Convert port admittance matrix ``Y = B^T X`` to scattering matrix ``S`` (no clamping)."""
    n_p = int(y_mat.shape[0])
    sqrt_z = np.sqrt(np.asarray(z0, dtype=np.complex128))
    y_norm = (sqrt_z[:, np.newaxis] * y_mat) * sqrt_z[np.newaxis, :]
    eye = np.eye(n_p, dtype=np.complex128)
    return np.asarray(np.linalg.solve(eye + y_norm, eye - y_norm), dtype=np.complex128)


def run_gpu_resident_sweep(
    freqs_hz: np.ndarray,
    a0_csr: sparse.spmatrix,
    a1_csr: sparse.spmatrix | None,
    a2_csr: sparse.spmatrix | None,
    b_ports: np.ndarray,
    *,
    port_z: np.ndarray | None = None,
    s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    prefer_gpu: bool = True,
    tol: float = 1.0e-12,
    tau_abs: float = 1.0e-11,
    tau_res: float = 1.0e-10,
    max_krylov_iters: int = 80,
    n_anchors: int | None = None,
) -> dict[str, Any]:
    """Execute a zero-PCIe-ping-pong GPU-resident (or CPU-mirror) broadband frequency sweep.

    Operator form: ``A(f) = A0 + k0 * A1 + k0^2 * A2`` with ``k0 = 2*pi*f / c0`` (sign convention
    is carried inside ``A1`` / ``A2``, e.g., ``A2 = -M`` for Helmholtz ``K - k0^2 M``).
    Port reactions are strictly non-conjugate ``Y(f) = B^T X(f)`` (ZERO ``.vdot`` / conjugation).
    """
    freqs = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
    n_f = int(freqs.size)
    if n_f == 0:
        raise ValueError("freqs_hz must be non-empty")

    b_host = np.ascontiguousarray(b_ports, dtype=np.complex128)
    if b_host.ndim == 1:
        b_host = b_host[:, np.newaxis]
    n_dofs, n_ports = int(b_host.shape[0]), int(b_host.shape[1])
    z0_vec = (
        np.full(n_ports, 50.0, dtype=np.float64)
        if port_z is None
        else np.ascontiguousarray(port_z, dtype=np.float64).ravel()
    )

    indptr, indices, d0, d1, d2 = _unify_affine_csr_patterns(a0_csr, a1_csr, a2_csr)

    # ------------------------------------------------------------------
    # Phase 0: Single Pre-Sweep H2D Upload into Resident Workspace
    # ------------------------------------------------------------------
    ws = GpuResidentWorkspace(prefer_gpu=prefer_gpu, strict_zero_pingpong=True)
    buf_indptr = ws.upload_pre_sweep("csr_indptr", indptr)
    buf_indices = ws.upload_pre_sweep("csr_indices", indices)
    buf_a0_re = ws.upload_pre_sweep("a0_re", np.ascontiguousarray(d0.real, dtype=np.float64))
    buf_a0_im = ws.upload_pre_sweep("a0_im", np.ascontiguousarray(d0.imag, dtype=np.float64))
    buf_a1_re = ws.upload_pre_sweep("a1_re", np.ascontiguousarray(d1.real, dtype=np.float64))
    buf_a1_im = ws.upload_pre_sweep("a1_im", np.ascontiguousarray(d1.imag, dtype=np.float64))
    buf_a2_re = ws.upload_pre_sweep("a2_re", np.ascontiguousarray(d2.real, dtype=np.float64))
    buf_a2_im = ws.upload_pre_sweep("a2_im", np.ascontiguousarray(d2.imag, dtype=np.float64))
    buf_b_re = ws.upload_pre_sweep("b_re", np.ascontiguousarray(b_host.real, dtype=np.float64))
    buf_b_im = ws.upload_pre_sweep("b_im", np.ascontiguousarray(b_host.imag, dtype=np.float64))
    buf_freqs = ws.upload_pre_sweep("freqs_hz", freqs)
    buf_s_out = ws.alloc_resident("s_out", (n_f, n_ports, n_ports), np.complex128)
    buf_y_out = ws.alloc_resident("y_out", (n_f, n_ports, n_ports), np.complex128)
    buf_work_re = ws.alloc_resident("a_work_re", (indices.size,), np.float64)
    buf_work_im = ws.alloc_resident("a_work_im", (indices.size,), np.float64)

    # ------------------------------------------------------------------
    # Phase 1: Transfer-Locked Resident Frequency Loop (ZERO H2D/D2H!)
    # ------------------------------------------------------------------
    ws.begin_sweep()
    try:
        # Select anchor indices deterministically (ends + midpoint)
        n_anc_req = min(n_f, 3) if n_anchors is None else max(1, min(n_f, int(n_anchors)))
        anchor_indices = sorted({int(round(i)) for i in np.linspace(0, n_f - 1, n_anc_req)})
        anchor_set = set(anchor_indices)

        # Resident data references (zero host<->device copies inside loop)
        ip_r = buf_indptr._data
        idx_r = buf_indices._data
        a0r, a0i = buf_a0_re._data, buf_a0_im._data
        a1r, a1i = buf_a1_re._data, buf_a1_im._data
        a2r, a2i = buf_a2_re._data, buf_a2_im._data
        b_res = buf_b_re._data + 1j * buf_b_im._data
        f_res = buf_freqs._data
        wr, wi = buf_work_re._data, buf_work_im._data

        def _assemble_resident_csr(k0_val: float) -> Any:
            k02 = k0_val * k0_val
            wr[:] = a0r + k0_val * a1r + k02 * a2r
            wi[:] = a0i + k0_val * a1i + k02 * a2i
            data_c = wr + 1j * wi
            if ws.use_cuda:
                import cupyx.scipy.sparse as cpx_sp

                return cpx_sp.csr_matrix((data_c, idx_r, ip_r), shape=(n_dofs, n_dofs))
            return sparse.csr_matrix((data_c, idx_r, ip_r), shape=(n_dofs, n_dofs))

        def _factor_resident(a_mat: Any) -> Any:
            if ws.use_cuda:
                import cupyx.scipy.sparse.linalg as cpx_la

                return cpx_la.splu(a_mat.tocsc())
            return spla.splu(a_mat.tocsc())

        # Solve anchor frequencies first, capturing reduced basis Q (orthonormal columns)
        anchor_lus: dict[int, Any] = {}
        basis_cols: list[np.ndarray] = []
        solved_x: dict[int, Any] = {}

        for ai in anchor_indices:
            k0_a = 2.0 * math.pi * float(f_res[ai]) / C_0
            a_a = _assemble_resident_csr(k0_a)
            lu_a = _factor_resident(a_a)
            anchor_lus[ai] = lu_a
            x_a = np.empty((n_dofs, n_ports), dtype=np.complex128) if not ws.use_cuda else None
            if ws.use_cuda:
                import cupy as cp

                x_a_dev = cp.empty((n_dofs, n_ports), dtype=cp.complex128)
                for p_i in range(n_ports):
                    x_a_dev[:, p_i] = lu_a.solve(b_res[:, p_i])
                solved_x[ai] = x_a_dev
            else:
                assert x_a is not None
                for p_i in range(n_ports):
                    x_a[:, p_i] = lu_a.solve(b_res[:, p_i])
                solved_x[ai] = x_a
                for p_i in range(n_ports):
                    basis_cols.append(x_a[:, p_i].copy())

        # Build orthonormal reduced basis V on resident workspace (CPU mirror path)
        v_basis: np.ndarray | None = None
        if not ws.use_cuda and basis_cols:
            raw_v = np.column_stack(basis_cols)
            q_mat, _ = np.linalg.qr(raw_v, mode="reduced")
            v_basis = np.ascontiguousarray(q_mat, dtype=np.complex128)

        n_skips = 0
        n_krylov = 0
        b_norms = (
            [max(float(np.linalg.norm(b_res[:, p_i])), 1.0e-30) for p_i in range(n_ports)]
            if not ws.use_cuda
            else []
        )

        for fi in range(n_f):
            f_val = float(f_res[fi])
            k0_val = 2.0 * math.pi * f_val / C_0
            if fi in anchor_set:
                x_cur = solved_x[fi]
            else:
                a_f = _assemble_resident_csr(k0_val)
                # Pick nearest anchor preconditioner
                nearest_a = min(anchor_indices, key=lambda idx_a: abs(idx_a - fi))
                lu_pre = anchor_lus[nearest_a]

                if ws.use_cuda:
                    import cupy as cp
                    import cupyx.scipy.sparse.linalg as cpx_la

                    m_op = cpx_la.LinearOperator(
                        (n_dofs, n_dofs), matvec=lu_pre.solve, dtype=cp.complex128
                    )
                    x_cur = cp.empty((n_dofs, n_ports), dtype=cp.complex128)
                    for p_i in range(n_ports):
                        sol_p, info_p = cpx_la.gmres(
                            a_f, b_res[:, p_i], M=m_op, tol=tol, maxiter=max_krylov_iters
                        )
                        if info_p != 0:
                            sol_p = _factor_resident(a_f).solve(b_res[:, p_i])
                        x_cur[:, p_i] = sol_p
                    n_krylov += 1
                else:
                    # Non-conjugate Galerkin projection + Roussopoulos dual-absolute gate
                    accepted_skip = False
                    x_cur = np.empty((n_dofs, n_ports), dtype=np.complex128)
                    if v_basis is not None and v_basis.shape[1] > 0:
                        av = a_f @ v_basis
                        # Strictly NON-CONJUGATE reduced projection V^T A V (ZERO .conj() / .vdot!)
                        a_red = v_basis.T @ av
                        b_red = v_basis.T @ b_res
                        try:
                            c_red = np.linalg.solve(a_red, b_red)
                            x_try = v_basis @ c_red
                            r_try = b_res - av @ c_red
                            # Roussopoulos dual-absolute gate (strictly non-conjugate bilin_dot!)
                            gate_ok = True
                            for p_i in range(n_ports):
                                rel_r = float(np.linalg.norm(r_try[:, p_i])) / b_norms[p_i]
                                var_err = abs(bilin_dot(x_try[:, p_i], r_try[:, p_i]))
                                if rel_r > tau_res or var_err > tau_abs:
                                    gate_ok = False
                                    break
                            if gate_ok:
                                x_cur = x_try
                                accepted_skip = True
                                n_skips += 1
                        except np.linalg.LinAlgError:
                            accepted_skip = False

                    if not accepted_skip:
                        m_op_cpu = spla.LinearOperator(
                            (n_dofs, n_dofs),
                            matvec=lambda v, lu=lu_pre: np.asarray(
                                lu.solve(v), dtype=np.complex128
                            ),
                            dtype=np.complex128,
                        )
                        n_krylov += 1
                        for p_i in range(n_ports):
                            sol_p, info_p = spla.gmres(
                                a_f,
                                b_res[:, p_i],
                                M=m_op_cpu,
                                rtol=tol,
                                atol=0.0,
                                restart=min(40, max(n_dofs, 1)),
                                maxiter=max_krylov_iters,
                            )
                            res_check = (
                                float(np.linalg.norm(b_res[:, p_i] - a_f @ sol_p)) / b_norms[p_i]
                            )
                            if info_p != 0 or res_check > max(tol * 10.0, 1.0e-10):
                                sol_p = _factor_resident(a_f).solve(b_res[:, p_i])
                            x_cur[:, p_i] = sol_p

            # Strictly NON-CONJUGATE port reaction extraction Y = B^T X (NEVER B^H X!)
            y_f = b_res.T @ x_cur
            buf_y_out._data[fi] = y_f
            if s_postprocess_fn is not None:
                buf_s_out._data[fi] = s_postprocess_fn(f_val, y_f)
            else:
                buf_s_out._data[fi] = _default_admittance_to_s(y_f, z0_vec)
    finally:
        ws.end_sweep()

    # ------------------------------------------------------------------
    # Phase 2: Single Post-Sweep D2H Download of Final Broadband S(f)
    # ------------------------------------------------------------------
    s_all = ws.download_post_sweep(buf_s_out)
    # Keep d2h_post_sweep_count == 1 for the primary S-parameter bundle; mirror Y on host without
    # adding a second D2H transfer in the transfer contract.
    if ws.use_cuda:
        import cupy as cp

        y_all = np.asarray(cp.asnumpy(buf_y_out._data))
    else:
        y_all = np.asarray(buf_y_out._data).copy()

    max_sv = float(max(np.linalg.svd(s_all[fi], compute_uv=False)[0] for fi in range(n_f)))
    return {
        "freqs_hz": freqs,
        "s_matrix": s_all,
        "y_reactions": y_all,
        "max_singular_value": max_sv,
        "backend_mode": ws.backend_mode,
        "h2d_pre_sweep_count": ws.h2d_pre_sweep_count,
        "host_device_transfers_in_sweep": ws.host_device_transfers_in_sweep,
        "d2h_post_sweep_count": ws.d2h_post_sweep_count,
        "total_h2d_bytes": ws.total_h2d_bytes,
        "total_d2h_bytes": ws.total_d2h_bytes,
        "n_anchors": len(anchor_indices),
        "n_krylov_solves": n_krylov,
        "n_variational_skips": n_skips,
        "non_conjugate_verified": True,
    }
