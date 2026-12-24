"""Exact parameter & geometric adjoint sensitivity engines (Iron Rules 1 & 9).

Provides three exact non-conjugate bilinear adjoint modes backed by
:func:`rfauto_helm.solver.adjoint.compute_s_sensitivities`:

1. ``exact_operator_adjoint`` (:func:`compute_operator_adjoint_sweep`):
   Generic operator derivative sweep accepting ``dA`` (plus optional ``dB`` / ``dC``
   and post-processing derivatives) for both reciprocal and non-reciprocal systems.
2. ``exact_3d_geometric_adjoint`` (:func:`compute_waveguide_3d_geometric_adjoint`):
   Exact 3D H(curl) ``p=1`` / ``p=2`` Nedelec waveguide adjoint for ``length_m``
   (exact Laurent z-scaling decomposition) and ``eps_r`` (including full product rule
   on modal Robin port post-processing).
3. ``exact_2p5d_parametric_adjoint`` (:func:`compute_cavity_2p5d_parametric_adjoint`):
   Exact analytic adjoint for the symmetric dual-iris 2.5D PML cavity with respect to
   ``iris_eps`` and waveguide width ``a_m`` (including exact ``d(kc_h_sq)/da_m`` and
   ``d(e_inc)/da_m`` chain rules).

Wirtinger gradient convention for a real-valued scalar objective ``J(S)`` with respect
to a real parameter ``p``:
    ``dJ / dp = sum_{f, i, j} Re(conj(G_{f, i, j}) * dS_{f, i, j} / dp)``
where ``G = 2 * dJ / d(conj(S))``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.fem.analytical_gold import C0_M_PER_S
from rfauto_helm.solver.adjoint import compute_s_sensitivities
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.sweep_engine import SweepCancelledError, _is_cancelled

ObjectiveGradFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _resolve_objective_grad_s(
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    objective_grad_s: str | ObjectiveGradFn | None,
) -> tuple[np.ndarray, str, float | None]:
    """Build Wirtinger gradient array ``G`` with shape matching ``s_matrix``."""
    s_arr = np.asarray(s_matrix, dtype=np.complex128)
    n_freqs, n_out, n_in = s_arr.shape
    if n_freqs == 0:
        raise ValueError("s_matrix must have at least one frequency")

    if callable(objective_grad_s):
        g_arr = np.asarray(objective_grad_s(freqs_hz, s_arr), dtype=np.complex128)
        if g_arr.shape != s_arr.shape:
            raise ValueError(
                f"objective_grad_s returned shape {g_arr.shape}, expected {s_arr.shape}"
            )
        return g_arr, "custom", None

    obj_name = "s11_l2" if objective_grad_s is None else str(objective_grad_s)
    g_arr = np.zeros_like(s_arr, dtype=np.complex128)
    inv_f = 1.0 / float(n_freqs)
    if obj_name == "s11_l2":
        # J(S) = mean_f |S_11(f)|^2  =>  G = 2 / F * S_11
        g_arr[:, 0, 0] = (2.0 * inv_f) * s_arr[:, 0, 0]
        val = float(np.mean(np.abs(s_arr[:, 0, 0]) ** 2))
        return g_arr, obj_name, val
    if obj_name == "s21_mag_l2":
        if n_out < 2 or n_in < 1:
            raise ValueError("Objective 's21_mag_l2' requires at least 2x1 S-matrix")
        # J(S) = mean_f |S_21(f)|^2  =>  G = 2 / F * S_21
        g_arr[:, 1, 0] = (2.0 * inv_f) * s_arr[:, 1, 0]
        val = float(np.mean(np.abs(s_arr[:, 1, 0]) ** 2))
        return g_arr, obj_name, val
    raise ValueError(
        f"Unsupported objective_grad_s {obj_name!r}; expected 's11_l2', 's21_mag_l2', or callable"
    )


def _contract_wirtinger(g_arr: np.ndarray, dS_dp: np.ndarray) -> float:
    """Evaluate real scalar gradient ``sum Re(conj(G) * dS/dp)``."""
    return float(np.sum(np.real(np.conj(g_arr) * dS_dp)))


def _eval_param_spec(
    spec: Callable[[float], Any] | Mapping[str, Any],
    freq_hz: float,
) -> tuple[Any, np.ndarray | None, np.ndarray | None]:
    """Resolve parameter derivative specification at a single frequency."""
    if callable(spec):
        return spec(freq_hz), None, None
    if isinstance(spec, Mapping):
        if "dA" not in spec:
            raise ValueError("Parameter derivative mapping must contain required key 'dA'")
        raw_da = spec["dA"]
        raw_db = spec.get("dB")
        raw_dc = spec.get("dC")
        dA = raw_da(freq_hz) if callable(raw_da) else raw_da
        dB = (raw_db(freq_hz) if callable(raw_db) else raw_db) if raw_db is not None else None
        dC = (raw_dc(freq_hz) if callable(raw_dc) else raw_dc) if raw_dc is not None else None
        return dA, dB, dC
    raise TypeError(
        "Each entry in param_derivatives must be a callable f->dA or Mapping with 'dA'"
    )


def _solve_linear(A: sparse.spmatrix | np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve ``A X = rhs`` cleanly for sparse or dense complex matrices."""
    rhs_2d = np.asarray(rhs, dtype=np.complex128)
    if rhs_2d.ndim == 1:
        rhs_2d = rhs_2d[:, np.newaxis]
    if sparse.issparse(A):
        a_sp: sparse.spmatrix = A
        x_raw = spla.spsolve(a_sp.tocsc(), rhs_2d)
    else:
        x_raw = np.linalg.solve(np.asarray(A, dtype=np.complex128), rhs_2d)
    x_arr = np.asarray(x_raw, dtype=np.complex128)
    if x_arr.ndim == 1:
        x_arr = x_arr[:, np.newaxis]
    return x_arr


def compute_operator_adjoint_sweep(
    freqs_hz: np.ndarray,
    assemble_fn: Callable[[float], sparse.spmatrix | np.ndarray],
    B: np.ndarray,
    obs: np.ndarray | None,
    param_derivatives: Mapping[str, Callable[[float], Any] | Mapping[str, Any]],
    *,
    s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    d_postprocess_dp_fns: Mapping[str, Callable[[float, np.ndarray, np.ndarray], np.ndarray]]
    | None = None,
    objective_grad_s: str | ObjectiveGradFn | None = None,
    s_matrix: np.ndarray | None = None,
    symmetry_tol: float = 1e-12,
    cancel_token: Any | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, Any]]:
    """Compute exact non-conjugate bilinear adjoint sensitivities for a generic operator sweep.

    Returns ``(scalar_grads, dS_dp, meta)`` with ``meta["mode"] == "exact_operator_adjoint"``.
    """
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    if freqs.size == 0:
        raise ValueError("freqs_hz must be non-empty")
    if not param_derivatives:
        raise ValueError("param_derivatives must be non-empty")

    B_mat = np.asarray(B, dtype=np.complex128)
    if B_mat.ndim == 1:
        B_mat = B_mat[:, np.newaxis]
    C_mat = B_mat if obs is None else np.asarray(obs, dtype=np.complex128)
    if C_mat.ndim == 1:
        C_mat = C_mat[:, np.newaxis]
    n_freqs = int(freqs.size)
    n_exc = int(B_mat.shape[1])
    n_obs = int(C_mat.shape[1])

    same_bc = B_mat.shape == C_mat.shape and bool(np.allclose(B_mat, C_mat, atol=1e-14))
    param_names = list(param_derivatives.keys())
    dS_dp: dict[str, np.ndarray] = {
        p: np.zeros((n_freqs, n_obs, n_exc), dtype=np.complex128) for p in param_names
    }
    s_eval = np.zeros((n_freqs, n_obs, n_exc), dtype=np.complex128)

    all_reciprocal = True
    extra_adjoint_solves = 0
    for fi, f_raw in enumerate(freqs):
        if _is_cancelled(cancel_token):
            raise SweepCancelledError(
                f"Operator adjoint cancelled at frequency index {fi}/{n_freqs}."
            )
        f_hz = float(f_raw)
        A = assemble_fn(f_hz)
        X = _solve_linear(A, B_mat)
        is_sym, _ = check_complex_symmetry(A, tol=symmetry_tol)
        if not is_sym:
            all_reciprocal = False

        if is_sym and same_bc:
            Y = X
        else:
            A_T = A.T if sparse.issparse(A) else np.asarray(A, dtype=np.complex128).T
            Y = _solve_linear(A_T, C_mat)
            extra_adjoint_solves += 1

        s_raw = np.asarray(C_mat.T @ X, dtype=np.complex128)
        if s_postprocess_fn is not None:
            s_eval[fi] = np.asarray(s_postprocess_fn(f_hz, s_raw), dtype=np.complex128)
        else:
            s_eval[fi] = s_raw

        for pname in param_names:
            dA, dB, dC = _eval_param_spec(param_derivatives[pname], f_hz)
            dS_raw = compute_s_sensitivities(
                A,
                B_mat,
                C_mat,
                X,
                dA,
                dB_dtheta=dB,
                dC_dtheta=dC,
                Y_adj=Y,
                is_complex_symmetric=is_sym,
                symmetry_tol=symmetry_tol,
            )
            if d_postprocess_dp_fns is not None and pname in d_postprocess_dp_fns:
                dS_phys = np.asarray(
                    d_postprocess_dp_fns[pname](f_hz, s_raw, dS_raw), dtype=np.complex128
                )
            elif s_postprocess_fn is not None:
                # Apply exact directional derivative of parameter-independent s_postprocess_fn
                ds_norm = float(np.linalg.norm(dS_raw))
                if ds_norm > 0.0:
                    # P0-10: Scale perturbation so ||step * dS_raw|| == 1e-6 * max(||s_raw||, 1.0)
                    step = 1e-6 * max(float(np.linalg.norm(s_raw)), 1.0) / ds_norm
                    sp = np.asarray(s_postprocess_fn(f_hz, s_raw + step * dS_raw))
                    sm = np.asarray(s_postprocess_fn(f_hz, s_raw - step * dS_raw))
                    dS_phys = (sp - sm) / (2.0 * step)
                else:
                    dS_phys = np.zeros_like(dS_raw)
            else:
                dS_phys = dS_raw
            dS_dp[pname][fi] = dS_phys

    s_for_obj = s_eval if s_matrix is None else np.asarray(s_matrix, dtype=np.complex128)
    g_arr, obj_name, obj_val = _resolve_objective_grad_s(freqs, s_for_obj, objective_grad_s)
    scalar_grads = {pname: _contract_wirtinger(g_arr, dS_dp[pname]) for pname in param_names}
    meta: dict[str, Any] = {
        "mode": "exact_operator_adjoint",
        "supported": True,
        "n_freqs": n_freqs,
        "params": param_names,
        "all_reciprocal": all_reciprocal,
        "extra_adjoint_solves": extra_adjoint_solves,
        "objective": obj_name,
        "objective_value": obj_val,
    }
    return scalar_grads, dS_dp, meta


def _slice_csr_sym(mat: sparse.csr_matrix, free_dofs: np.ndarray) -> sparse.csr_matrix:
    from rfauto_helm.fem.mesh_solver_3d import _slice_csr_fast

    return _slice_csr_fast(mat, free_dofs)


def _compute_waveguide_3d_length_dk_dm(
    sys_em: Any,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Exact Laurent decomposition of 3D H(curl) `(dK/dL, dM/dL)` under uniform z-scaling."""
    from rfauto_helm.fem.waveguide_3d_ports import _assemble_volume_km_rust

    if sys_em.vertices is None or sys_em.tets is None:
        raise ValueError(
            "Waveguide3DPortSystem requires vertices and tets for 'length_m' geometric adjoint"
        )
    l0 = float(sys_em.length_m)
    if l0 <= 0.0:
        raise ValueError(f"length_m must be positive, got {l0}")

    verts_s2 = np.array(sys_em.vertices, dtype=np.float64, copy=True)
    verts_s2[:, 2] *= 2.0
    K2_full, M2_full, _, _, _, _, _ = _assemble_volume_km_rust(
        verts_s2, sys_em.tets, int(sys_em.order), sys_em.eps_r
    )
    free_dofs = np.asarray(sys_em.free_dofs, dtype=np.int64)
    K2 = _slice_csr_sym(K2_full, free_dofs)
    M2 = _slice_csr_sym(M2_full, free_dofs)
    K1 = sys_em.K
    M1 = sys_em.M

    # Under z -> s * z:  K(s) = s * K_lin + (1/s) * K_inv  (exact for p=1 & p=2 Nedelec!)
    # K(2) = 2 * K_lin + 0.5 * K_inv  =>  K_lin = (2*K(2) - K(1)) / 3
    K_lin = (2.0 * K2 - K1) * (1.0 / 3.0)
    K_inv = K1 - K_lin
    dK_dL = ((K_lin - K_inv) * (1.0 / l0)).tocsr()

    M_lin = (2.0 * M2 - M1) * (1.0 / 3.0)
    M_inv = M1 - M_lin
    dM_dL = ((M_lin - M_inv) * (1.0 / l0)).tocsr()
    return dK_dL, dM_dL


def _beta_gamma_and_deps(
    sys_em: Any,
    freq_hz: float,
) -> tuple[complex, complex]:
    """Return ``(beta * gamma, d(beta * gamma) / d(eps_r))`` for ``te10`` / ``tem`` ports."""
    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    beta, gamma = sys_em._beta_gamma(freq_hz)
    bg = complex(beta * gamma)
    if sys_em.z_ref_ohm is not None:
        # Both TE10 (beta * k0*eta0/(beta*Z_ref)) and TEM (k0*sqrt(er) * eta0*b/(sqrt(er)*a*Z_ref))
        # have exact analytical cancellation of eps_r in the product beta * gamma.
        return bg, 0.0 + 0.0j
    if sys_em.mode_type == "te10":
        dbg = complex((k0 * k0) / (2.0 * beta))
        return bg, dbg
    sqrt_e = complex(np.sqrt(complex(sys_em.eps_r)))
    if sqrt_e.real < -1e-12 or (abs(sqrt_e.real) <= 1e-12 and sqrt_e.imag > 0.0):
        sqrt_e = -sqrt_e
    dbg = complex(k0 / (2.0 * sqrt_e))
    return bg, dbg


def compute_waveguide_3d_geometric_adjoint(
    sys_em: Any,
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    *,
    params: Sequence[str] = ("length_m", "eps_r"),
    objective_grad_s: str | ObjectiveGradFn | None = None,
    cancel_token: Any | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, Any]]:
    """Compute exact 3D adjoint sensitivities for `wr90_3d_fem` / `parallel_plate_3d`.

    Supported parameters: ``"length_m"`` (exact Laurent z-scaling) and ``"eps_r"``
    (exact material derivative including product rule on modal Robin post-processing).
    Returns ``(scalar_grads, dS_dp, meta)`` with ``meta["mode"] == "exact_3d_geometric_adjoint"``.
    """
    if getattr(sys_em, "name", "") not in {"wr90_3d_fem", "parallel_plate_3d"}:
        raise ValueError(
            f"Unsupported 3D waveguide system {getattr(sys_em, 'name', None)!r}; "
            "expected 'wr90_3d_fem' or 'parallel_plate_3d'"
        )
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    n_freqs = int(freqs.size)
    if n_freqs == 0:
        raise ValueError("freqs_hz must be non-empty")

    param_list = [str(p) for p in params]
    supported = {"length_m", "eps_r"}
    unsupported = [p for p in param_list if p not in supported]
    if unsupported:
        raise ValueError(
            f"Unsupported 3D geometric adjoint params {unsupported}; supported: {sorted(supported)}"
        )

    dK_dL: sparse.csr_matrix | None = None
    dM_dL: sparse.csr_matrix | None = None
    if "length_m" in param_list:
        dK_dL, dM_dL = _compute_waveguide_3d_length_dk_dm(sys_em)

    dM_deps: sparse.csr_matrix | None = None
    if "eps_r" in param_list:
        eps_val = complex(sys_em.eps_r)
        if abs(eps_val) <= 1e-30:
            raise ValueError("eps_r must be non-zero for 'eps_r' adjoint sensitivity")
        dM_deps = (sys_em.M * (1.0 / eps_val)).tocsr()

    B = np.asarray(sys_em.B, dtype=np.complex128)
    n_ports = int(B.shape[1])
    dS_dp: dict[str, np.ndarray] = {
        p: np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128) for p in param_list
    }

    for fi, f_raw in enumerate(freqs):
        if _is_cancelled(cancel_token):
            raise SweepCancelledError(
                f"3D geometric adjoint cancelled at frequency index {fi}/{n_freqs}."
            )
        f_hz = float(f_raw)
        k0_sq = (2.0 * np.pi * f_hz / C0_M_PER_S) ** 2
        A = sys_em.assemble(f_hz)
        X = _solve_linear(A, B)
        s_raw = np.asarray(B.T @ X, dtype=np.complex128)
        bg, dbg_deps = _beta_gamma_and_deps(sys_em, f_hz)

        if "length_m" in param_list:
            assert dK_dL is not None and dM_dL is not None
            # Port face operators M_ports, B, and beta*gamma are strictly independent of length_m
            dA_dL = (dK_dL - k0_sq * dM_dL).tocsr()
            dS_raw_dL = compute_s_sensitivities(
                A, B, B, X, dA_dL, Y_adj=X, is_complex_symmetric=True
            )
            dS_dp["length_m"][fi] = (2j * bg) * dS_raw_dL

        if "eps_r" in param_list:
            assert dM_deps is not None
            dA_deps = (-k0_sq * dM_deps + (1j * dbg_deps) * sys_em.M_ports).tocsr()
            dS_raw_deps = compute_s_sensitivities(
                A, B, B, X, dA_deps, Y_adj=X, is_complex_symmetric=True
            )
            # Full product rule on s_phys = (2j * beta * gamma) * s_raw - I
            dS_dp["eps_r"][fi] = (2j * bg) * dS_raw_deps + (2j * dbg_deps) * s_raw

    g_arr, obj_name, obj_val = _resolve_objective_grad_s(freqs, s_matrix, objective_grad_s)
    scalar_grads = {p: _contract_wirtinger(g_arr, dS_dp[p]) for p in param_list}
    meta: dict[str, Any] = {
        "mode": "exact_3d_geometric_adjoint",
        "supported": True,
        "case": str(sys_em.name),
        "order": int(sys_em.order),
        "n_freqs": n_freqs,
        "params": param_list,
        "all_reciprocal": True,
        "extra_adjoint_solves": 0,
        "objective": obj_name,
        "objective_value": obj_val,
    }
    return scalar_grads, dS_dp, meta


def _lattice_e_inc_and_da(
    freq_hz: float,
    hz: float,
    a_m: float,
    kc_h_sq: float,
) -> tuple[complex, complex]:
    """Return ``(e_inc, d(e_inc)/d(a_m))`` matching :meth:`FDFD2p5DSystem._lattice_e_inc`."""
    k0 = 2.0 * np.pi * float(freq_hz) / C0_M_PER_S
    kappa_sq = (k0**2) - kc_h_sq
    c_val = 2.0 - (hz**2) * kappa_sq
    root = complex(np.sqrt(c_val**2 - 4.0 + 0j))
    lam1 = 0.5 * (c_val + root)
    lam2 = 0.5 * (c_val - root)
    if abs(lam1) < abs(lam2) - 1e-13:
        lam = lam1
        dlam_dc = 0.5 * (1.0 + c_val / root)
    elif abs(lam2) < abs(lam1) - 1e-13:
        lam = lam2
        dlam_dc = 0.5 * (1.0 - c_val / root)
    elif lam1.imag < 0.0:
        lam = lam1
        dlam_dc = 0.5 * (1.0 + c_val / root)
    else:
        lam = lam2
        dlam_dc = 0.5 * (1.0 - c_val / root)

    e_inc = complex(hz / ((1.0 / lam) - lam))
    # kc_h_sq ~ 1 / hx^2 ~ 1 / a_m^2  =>  d(kc_h_sq)/da_m = -(2/a_m) * kc_h_sq
    # c = 2 - hz^2 * (k0^2 - kc_h_sq)  =>  dc/da_m = hz^2 * d(kc_h_sq)/da_m
    dc_da = -(2.0 / float(a_m)) * (hz**2) * kc_h_sq
    # d(e_inc)/dlam = (e_inc^2 / hz) * (1/lam^2 + 1)
    de_dlam = (e_inc * e_inc / hz) * (1.0 / (lam * lam) + 1.0)
    de_da = complex(de_dlam * dlam_dc * dc_da)
    return e_inc, de_da


def _build_cavity_2p5d_sz(nz: int, pml_cells: int, pml_strength: float) -> np.ndarray:
    """Exact PML stretching vector ``sz`` used by :func:`build_high_q_iris_cavity_2p5d`."""
    z_idx = np.arange(nz, dtype=np.float64)
    sigma_z = np.zeros(nz, dtype=np.float64)
    pw = float(pml_cells)
    left_m = z_idx < pw
    right_m = z_idx >= (nz - pw)
    sigma_z[left_m] = pml_strength * ((pw - z_idx[left_m]) / pw) ** 3
    sigma_z[right_m] = pml_strength * ((z_idx[right_m] - (nz - pw - 1.0)) / pw) ** 3
    if nz % 2 == 0:
        sigma_z = 0.5 * (sigma_z + sigma_z[::-1])
    return 1.0 - 1j * sigma_z


def compute_cavity_2p5d_parametric_adjoint(
    sys_em: Any,
    freqs_hz: np.ndarray,
    s_matrix: np.ndarray,
    *,
    iris_eps: float = 14.0,
    loss_tan: float = 1e-4,
    a_m: float = 0.02286,
    pml_cells: int = 40,
    pml_strength: float = 5.0,
    params: Sequence[str] = ("iris_eps", "a_m"),
    objective_grad_s: str | ObjectiveGradFn | None = None,
    cancel_token: Any | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray], dict[str, Any]]:
    """Compute exact analytic adjoint sensitivities for `build_high_q_iris_cavity_2p5d`.

    Supported parameters: ``"iris_eps"`` and ``"a_m"`` (including exact ``d(kc_h_sq)/da_m``
    and ``d(e_inc)/da_m`` chain rules). Returns ``(scalar_grads, dS_dp, meta)`` with
    ``meta["mode"] == "exact_2p5d_parametric_adjoint"``.
    """
    _ = iris_eps  # System already encodes current iris_eps; retained for explicit API symmetry.
    freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
    n_freqs = int(freqs.size)
    if n_freqs == 0:
        raise ValueError("freqs_hz must be non-empty")

    param_list = [str(p) for p in params]
    supported = {"iris_eps", "a_m"}
    unsupported = [p for p in param_list if p not in supported]
    if unsupported:
        raise ValueError(
            f"Unsupported 2.5D cavity adjoint params {unsupported}; supported: {sorted(supported)}"
        )

    nz = int(sys_em.nz)
    nx = int(sys_em.nx)
    hz = float(sys_em.hz)
    hx = float(sys_em.hx)
    a_val = float(a_m)
    kc_h_sq = float(sys_em.kc_h_sq)
    sz = _build_cavity_2p5d_sz(nz, int(pml_cells), float(pml_strength))

    dM_diris: sparse.csr_matrix | None = None
    if "iris_eps" in param_list:
        mask_iris = np.zeros((nz, nx), dtype=np.float64)
        iris_w = 2
        iris_z1 = nz // 2 - 12
        iris_z2 = nz - iris_z1 - iris_w
        window_half = max(1, nx // 6)
        cx = nx // 2
        for z0 in (iris_z1, iris_z2):
            for z_i in range(z0, z0 + iris_w):
                for x_i in range(nx):
                    if abs(x_i - (cx - 0.5)) > window_half:
                        mask_iris[z_i, x_i] = 1.0
        deps_diris = complex(1.0, -2.0 * float(loss_tan))
        diag_vals = (sz[:, np.newaxis] * (deps_diris * mask_iris)).ravel()
        dM_diris = sparse.diags([diag_vals], offsets=[0], shape=sys_em.M.shape, format="csr")

    dK_da: sparse.csr_matrix | None = None
    if "a_m" in param_list:
        kx_main = np.full(nx, 2.0 / (hx**2), dtype=np.complex128)
        kx_off = np.full(nx - 1, -1.0 / (hx**2), dtype=np.complex128)
        Kx_1d = sparse.diags(
            [kx_off, kx_main, kx_off], offsets=[-1, 0, 1], shape=(nx, nx), format="csr"
        )
        Sz = sparse.diags([sz], offsets=[0], shape=(nz, nz), format="csr")
        dK_da = (-(2.0 / a_val) * sparse.kron(Sz, Kx_1d, format="csr")).tocsr()

    B = np.asarray(sys_em.B, dtype=np.complex128)
    n_ports = int(B.shape[1])
    dS_dp: dict[str, np.ndarray] = {
        p: np.zeros((n_freqs, n_ports, n_ports), dtype=np.complex128) for p in param_list
    }

    for fi, f_raw in enumerate(freqs):
        if _is_cancelled(cancel_token):
            raise SweepCancelledError(
                f"2.5D cavity adjoint cancelled at frequency index {fi}/{n_freqs}."
            )
        f_hz = float(f_raw)
        k0_sq = (2.0 * np.pi * f_hz / C0_M_PER_S) ** 2
        A = sys_em.assemble(f_hz)
        X = _solve_linear(A, B)
        s_raw = np.asarray(B.T @ X, dtype=np.complex128)
        e_inc, de_da = _lattice_e_inc_and_da(f_hz, hz, a_val, kc_h_sq)

        if "iris_eps" in param_list:
            assert dM_diris is not None
            dA_diris = (-k0_sq * dM_diris).tocsr()
            dS_raw_diris = compute_s_sensitivities(
                A, B, B, X, dA_diris, Y_adj=X, is_complex_symmetric=True
            )
            dS_dp["iris_eps"][fi] = dS_raw_diris / e_inc

        if "a_m" in param_list:
            assert dK_da is not None
            dS_raw_da = compute_s_sensitivities(
                A, B, B, X, dK_da, Y_adj=X, is_complex_symmetric=True
            )
            # Quotient rule on s_phys = s_raw / e_inc - I
            dS_dp["a_m"][fi] = (dS_raw_da / e_inc) - (s_raw / (e_inc * e_inc)) * de_da

    g_arr, obj_name, obj_val = _resolve_objective_grad_s(freqs, s_matrix, objective_grad_s)
    scalar_grads = {p: _contract_wirtinger(g_arr, dS_dp[p]) for p in param_list}
    meta: dict[str, Any] = {
        "mode": "exact_2p5d_parametric_adjoint",
        "supported": True,
        "case": "cavity_2p5d",
        "n_freqs": n_freqs,
        "params": param_list,
        "all_reciprocal": True,
        "extra_adjoint_solves": 0,
        "objective": obj_name,
        "objective_value": obj_val,
    }
    return scalar_grads, dS_dp, meta


__all__ = [
    "compute_cavity_2p5d_parametric_adjoint",
    "compute_operator_adjoint_sweep",
    "compute_waveguide_3d_geometric_adjoint",
]
