"""Optional ``[diff]`` implicit automatic differentiation bridge (Wave W18 / C-360-1).

Wraps exact non-conjugate bilinear adjoints (Iron Rule 1, strictly ``bilin_dot``,
zero ``.vdot``) behind implicit differentiation interfaces (``jax.custom_vjp``,
``torch.autograd.Function``, and optional ``Diffrax``/``torchdiffeq`` ODE adjoint
hooks) with ZERO mandatory third-party dependencies.

Red-Card #19 Hard Guardrail
---------------------------
NEVER unroll sparse Krylov iterations, direct sparse LU factorizations, or
``wp.Tape`` through an automatic differentiation tape. Every entry point enforces
``RED_CARD_19_NO_UNROLLED_SOLVER = True`` and raises
``ImplicitDiffViolationError`` on any attempt to differentiate through an unrolled
linear/ODE solver loop.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.bilin import bilin_dot, check_complex_symmetry

RED_CARD_19_NO_UNROLLED_SOLVER: bool = True

_FORBIDDEN_UNROLLED_SOLVER_CALLS: frozenset[str] = frozenset(
    {
        "gmres",
        "bicgstab",
        "lgmres",
        "gcrotmk",
        "minres",
        "cg",
        "spsolve",
        "splu",
        "block_gcro_dr_solve",
        "block_gcro_dr",
    }
)
_AD_TRACE_CALLS: frozenset[str] = frozenset(
    {"grad", "value_and_grad", "jacrev", "jacfwd", "vjp", "backward"}
)


class ImplicitDiffViolationError(ValueError):
    """Raised when code violates Red-Card #19 (unrolled solver AD or wp.Tape)."""


def is_jax_available() -> bool:
    """Return True if optional ``jax`` is installed."""
    return importlib.util.find_spec("jax") is not None


def is_torch_available() -> bool:
    """Return True if optional ``torch`` is installed."""
    return importlib.util.find_spec("torch") is not None


def is_diffrax_available() -> bool:
    """Return True if optional ``diffrax`` is installed."""
    return importlib.util.find_spec("diffrax") is not None


def is_torchdiffeq_available() -> bool:
    """Return True if optional ``torchdiffeq`` is installed."""
    return importlib.util.find_spec("torchdiffeq") is not None


def probe_diff_backends() -> dict[str, Any]:
    """Probe installed optional AD & differentiable ODE backends cleanly."""
    return {
        "red_card_19_enforced": RED_CARD_19_NO_UNROLLED_SOLVER,
        "jax_available": is_jax_available(),
        "torch_available": is_torch_available(),
        "diffrax_available": is_diffrax_available(),
        "torchdiffeq_available": is_torchdiffeq_available(),
        "default_fallback": "numpy_implicit_vjp",
    }


def _extract_call_name(node: ast.Call) -> tuple[str, str]:
    """Return ``(qual_prefix, func_name)`` for an AST Call node."""
    fn = node.func
    if isinstance(fn, ast.Name):
        return "", fn.id
    if isinstance(fn, ast.Attribute):
        prefix = fn.value.id if isinstance(fn.value, ast.Name) else ""
        return prefix, fn.attr
    return "", ""


def assert_no_unrolled_solver_trace(fn_or_source: Callable[..., Any] | str) -> dict[str, Any]:
    """Audit source or callable against Red-Card #19 and Iron Rule 1.

    Rejects:
      1. Any ``wp.Tape`` / ``warp.Tape`` / ``ScopedTape`` usage (Red-Card #19);
      2. Unrolling sparse Krylov/LU calls inside a raw AD tracer without an
         implicit ``custom_vjp`` / ``autograd.Function`` / ``ImplicitHelmholtzOperator``;
      3. Any ``.vdot`` call in adjoint code (Iron Rule 1).
    """
    if isinstance(fn_or_source, str):
        source = fn_or_source
        label = "<source>"
    else:
        label = getattr(fn_or_source, "__qualname__", repr(fn_or_source))
        try:
            source = inspect.getsource(fn_or_source)
        except (OSError, TypeError):
            if getattr(fn_or_source, "_red_card_19_implicit_guarded", False):
                return {"compliant": True, "target": label, "red_card_19": True}
            raise ImplicitDiffViolationError(
                f"Cannot inspect unguarded callable {label!r} for Red-Card #19 compliance."
            ) from None

    # Dedent in case a nested function was inspected (preserve block indentation)
    source = textwrap.dedent(source)
    tree = ast.parse(source)

    has_implicit_boundary = (
        "custom_vjp" in source
        or "autograd.Function" in source
        or "ImplicitHelmholtzOperator" in source
    )
    found_solver_calls: list[str] = []
    found_ad_tracers: list[str] = []

    for node in ast.walk(tree):
        # Iron Rule 1: zero .vdot in adjoint bridge code
        if isinstance(node, ast.Attribute) and node.attr == "vdot":
            raise ImplicitDiffViolationError(
                f"Iron Rule 1 violation in {label}: forbidden .vdot attribute access "
                "(use non-conjugate bilin_dot)."
            )
        if isinstance(node, ast.Name) and node.id == "vdot":
            raise ImplicitDiffViolationError(
                f"Iron Rule 1 violation in {label}: forbidden vdot reference "
                "(use non-conjugate bilin_dot)."
            )
        # Red-Card #19: forbid wp.Tape / warp.Tape anywhere
        if isinstance(node, ast.Attribute) and node.attr == "Tape":
            raise ImplicitDiffViolationError(
                f"Red-Card #19 violation in {label}: wp.Tape / Tape automatic "
                "differentiation through sparse solvers is strictly forbidden."
            )
        if isinstance(node, ast.Call):
            prefix, name = _extract_call_name(node)
            if name == "Tape" or (prefix in ("wp", "warp") and "tape" in name.lower()):
                raise ImplicitDiffViolationError(
                    f"Red-Card #19 violation in {label}: Tape tracing is forbidden."
                )
            if name in _FORBIDDEN_UNROLLED_SOLVER_CALLS:
                found_solver_calls.append(name)
            if name in _AD_TRACE_CALLS:
                found_ad_tracers.append(name)

    if found_solver_calls and found_ad_tracers and not has_implicit_boundary:
        raise ImplicitDiffViolationError(
            f"Red-Card #19 violation in {label}: raw AD tracer(s) {found_ad_tracers} "
            f"unrolling sparse solver(s) {found_solver_calls} without an implicit "
            "adjoint boundary (custom_vjp / autograd.Function)."
        )

    return {
        "compliant": True,
        "target": label,
        "red_card_19": True,
        "has_implicit_boundary": has_implicit_boundary,
    }


@dataclass(slots=True)
class ImplicitSolveResult:
    """Result of an implicit forward + non-conjugate adjoint evaluation."""

    x: np.ndarray
    loss: float
    grad_theta: np.ndarray
    is_complex_symmetric: bool
    rel_asymmetry: float
    used_transposed_adjoint: bool
    n_primal_solves: int
    n_adjoint_solves: int
    backend: str


AssemblyCallback = Callable[
    [np.ndarray],
    tuple[
        sparse.spmatrix,
        np.ndarray,
        Sequence[sparse.spmatrix],
        Sequence[np.ndarray] | None,
    ],
]
LossAndGradXCallback = Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray, np.ndarray]]


class ImplicitHelmholtzOperator:
    """Pure-NumPy/SciPy implicit differentiation engine for A(theta) x(theta) = b(theta).

    Uses the implicit function theorem with strictly non-conjugate bilinear
    inner products (``bilin_dot``, zero ``.vdot``). Unconditionally checks
    ``||A - A^T||_F / ||A||_F > sym_tol``:
      - Complex-symmetric systems (``A^T = A != A^H``) reuse the primal LU
        factorization for ``A^T lambda = g_x``.
      - Non-reciprocal systems (``A^T != A``, e.g., magnetized ferrites)
        automatically disable the symmetric shortcut and factorize the explicit
        non-conjugate transpose ``A^T`` (never Hermitian ``A^H``).
    """

    def __init__(self, assemble_fn: AssemblyCallback, *, sym_tol: float = 1.0e-12) -> None:
        self._assemble_fn = assemble_fn
        self._sym_tol = float(sym_tol)

    def solve_primal(self, theta: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Solve A(theta) x = b(theta) in FP64 and return solution + cached adjoint context."""
        theta_arr = np.asarray(theta, dtype=np.float64).ravel()
        a_mat, b_vec, da_list, db_list = self._assemble_fn(theta_arr)
        a_csc = sparse.csc_matrix(a_mat, dtype=np.complex128)
        b_arr = np.asarray(b_vec, dtype=np.complex128)
        if b_arr.ndim != 1 or a_csc.shape[0] != a_csc.shape[1] or a_csc.shape[0] != b_arr.shape[0]:
            raise ValueError(f"Incompatible linear system shapes: A={a_csc.shape}, b={b_arr.shape}")
        is_sym, rel_asym = check_complex_symmetry(a_csc, tol=self._sym_tol)
        lu_primal = spla.splu(a_csc)
        x = np.asarray(lu_primal.solve(b_arr), dtype=np.complex128)
        ctx = {
            "theta": theta_arr,
            "a_csc": a_csc,
            "lu_primal": lu_primal,
            "x": x,
            "da_list": [sparse.csr_matrix(m, dtype=np.complex128) for m in da_list],
            "db_list": (
                None if db_list is None else [np.asarray(v, dtype=np.complex128) for v in db_list]
            ),
            "is_sym": is_sym,
            "rel_asym": rel_asym,
        }
        return x, ctx

    def vjp_from_holomorphic_cotangent(
        self,
        ctx: dict[str, Any],
        g_x: np.ndarray,
        grad_theta_explicit: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Compute exact dL/dtheta given holomorphic cotangent g_x where dL = Re[g_x^T dx].

        Returns ``(grad_theta, used_transposed_adjoint)``.
        """
        theta_arr: np.ndarray = ctx["theta"]
        x: np.ndarray = ctx["x"]
        da_list: list[sparse.csr_matrix] = ctx["da_list"]
        db_list: list[np.ndarray] | None = ctx["db_list"]
        is_sym: bool = bool(ctx["is_sym"])

        gx = np.asarray(g_x, dtype=np.complex128).ravel()
        if is_sym:
            # A^T = A -> reuse primal LU factorization directly without conjugation
            lam = np.asarray(ctx["lu_primal"].solve(gx), dtype=np.complex128)
            used_transposed = False
        else:
            # Non-reciprocal A^T != A -> explicit non-conjugate transpose (NEVER A^H!)
            a_t_csc = sparse.csc_matrix(ctx["a_csc"].T, dtype=np.complex128)
            lam = np.asarray(spla.spsolve(a_t_csc, gx), dtype=np.complex128)
            used_transposed = True

        n_params = len(theta_arr)
        if len(da_list) != n_params:
            raise ValueError(f"Expected {n_params} dA matrices, got {len(da_list)}")
        grad = (
            np.zeros(n_params, dtype=np.float64)
            if grad_theta_explicit is None
            else np.asarray(grad_theta_explicit, dtype=np.float64).copy()
        )
        for k in range(n_params):
            rhs_deriv = -(da_list[k] @ x)
            if db_list is not None:
                rhs_deriv = db_list[k] + rhs_deriv
            # Iron Rule 1: strictly non-conjugate bilinear inner product
            grad[k] += float(np.real(bilin_dot(lam, rhs_deriv)))
        return grad, used_transposed

    def vjp_from_real_imag_cotangent(
        self,
        ctx: dict[str, Any],
        cotangent_re: np.ndarray,
        cotangent_im: np.ndarray,
        grad_theta_explicit: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Convert split real/imag cotangents ``(dL/dx_re, dL/dx_im)`` to holomorphic ``g_x``."""
        v_re = np.asarray(cotangent_re, dtype=np.float64)
        v_im = np.asarray(cotangent_im, dtype=np.float64)
        # Re[(v_re - j*v_im)^T (dx_re + j*dx_im)] = v_re^T dx_re + v_im^T dx_im
        g_x = v_re - 1.0j * v_im
        return self.vjp_from_holomorphic_cotangent(
            ctx, g_x, grad_theta_explicit=grad_theta_explicit
        )

    def forward_and_vjp(
        self,
        theta: np.ndarray,
        loss_and_grad_x: LossAndGradXCallback,
        *,
        backend_label: str = "numpy_implicit_vjp",
    ) -> ImplicitSolveResult:
        """Execute implicit forward solve + exact non-conjugate adjoint gradient."""
        theta_arr = np.asarray(theta, dtype=np.float64).ravel()
        x, ctx = self.solve_primal(theta_arr)
        loss_val, g_x, grad_explicit = loss_and_grad_x(x, theta_arr)
        grad_theta, used_transposed = self.vjp_from_holomorphic_cotangent(
            ctx, g_x, grad_theta_explicit=grad_explicit
        )
        return ImplicitSolveResult(
            x=x,
            loss=float(loss_val),
            grad_theta=grad_theta,
            is_complex_symmetric=bool(ctx["is_sym"]),
            rel_asymmetry=float(ctx["rel_asym"]),
            used_transposed_adjoint=used_transposed,
            n_primal_solves=1,
            n_adjoint_solves=1,
            backend=backend_label,
        )


class _NumPyImplicitSolverBridge:
    """Zero-dependency fallback bridge exposing uniform API when JAX/Torch is absent."""

    _red_card_19_implicit_guarded: bool = True

    def __init__(self, op: ImplicitHelmholtzOperator, target_framework: str) -> None:
        self._op = op
        self.target_framework = target_framework
        self.backend = "numpy_implicit_vjp"
        self.red_card_19_compliant = True

    def __call__(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, _ = self._op.solve_primal(np.asarray(theta, dtype=np.float64))
        return np.ascontiguousarray(x.real), np.ascontiguousarray(x.imag)

    def value_and_grad(
        self, theta: np.ndarray, loss_and_grad_x: LossAndGradXCallback
    ) -> ImplicitSolveResult:
        return self._op.forward_and_vjp(
            np.asarray(theta, dtype=np.float64),
            loss_and_grad_x,
            backend_label=self.backend,
        )


def make_jax_custom_vjp_solver(
    op: ImplicitHelmholtzOperator,
    *,
    unroll_solver: bool = False,
) -> Any:
    """Wrap ``ImplicitHelmholtzOperator`` in ``jax.custom_vjp`` (or NumPy fallback).

    Raises ``ImplicitDiffViolationError`` immediately if ``unroll_solver=True``.
    """
    if unroll_solver or not RED_CARD_19_NO_UNROLLED_SOLVER:
        raise ImplicitDiffViolationError(
            "Red-Card #19 violation: unroll_solver=True is permanently forbidden; "
            "JAX differentiation MUST pass through jax.custom_vjp implicit adjoints."
        )
    if not is_jax_available():
        return _NumPyImplicitSolverBridge(op, target_framework="jax")

    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def _solve_split(theta_j: Any) -> tuple[Any, Any]:
        theta_np = np.asarray(theta_j, dtype=np.float64)
        x, _ = op.solve_primal(theta_np)
        return jnp.asarray(x.real), jnp.asarray(x.imag)

    def _fwd(theta_j: Any) -> tuple[tuple[Any, Any], np.ndarray]:
        theta_np = np.asarray(theta_j, dtype=np.float64)
        x, _ = op.solve_primal(theta_np)
        return (jnp.asarray(x.real), jnp.asarray(x.imag)), theta_np

    def _bwd(theta_np: np.ndarray, cotangents: tuple[Any, Any]) -> tuple[Any]:
        v_re, v_im = cotangents
        _, ctx = op.solve_primal(theta_np)
        grad, _ = op.vjp_from_real_imag_cotangent(
            ctx, np.asarray(v_re, dtype=np.float64), np.asarray(v_im, dtype=np.float64)
        )
        return (jnp.asarray(grad),)

    _solve_split.defvjp(_fwd, _bwd)
    _solve_split._red_card_19_implicit_guarded = True
    _solve_split.backend = "jax_custom_vjp"
    _solve_split.red_card_19_compliant = True
    return _solve_split


def make_torch_autograd_solver(
    op: ImplicitHelmholtzOperator,
    *,
    unroll_solver: bool = False,
) -> Any:
    """Wrap ``ImplicitHelmholtzOperator`` in ``torch.autograd.Function`` (or NumPy fallback).

    Raises ``ImplicitDiffViolationError`` immediately if ``unroll_solver=True``.
    """
    if unroll_solver or not RED_CARD_19_NO_UNROLLED_SOLVER:
        raise ImplicitDiffViolationError(
            "Red-Card #19 violation: unroll_solver=True is permanently forbidden; "
            "PyTorch differentiation MUST pass through torch.autograd.Function implicit adjoints."
        )
    if not is_torch_available():
        return _NumPyImplicitSolverBridge(op, target_framework="torch")

    import torch

    class _ImplicitHelmholtzFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx_t: Any, theta_t: Any) -> tuple[Any, Any]:
            theta_np = theta_t.detach().cpu().numpy().astype(np.float64)
            x, solve_ctx = op.solve_primal(theta_np)
            ctx_t.solve_ctx = solve_ctx
            ctx_t.dtype = theta_t.dtype
            ctx_t.device = theta_t.device
            return (
                torch.as_tensor(x.real, dtype=theta_t.dtype, device=theta_t.device),
                torch.as_tensor(x.imag, dtype=theta_t.dtype, device=theta_t.device),
            )

        @staticmethod
        def backward(ctx_t: Any, grad_re: Any, grad_im: Any) -> Any:
            v_re = grad_re.detach().cpu().numpy().astype(np.float64)
            v_im = grad_im.detach().cpu().numpy().astype(np.float64)
            grad, _ = op.vjp_from_real_imag_cotangent(ctx_t.solve_ctx, v_re, v_im)
            return torch.as_tensor(grad, dtype=ctx_t.dtype, device=ctx_t.device)

    def _apply(theta_t: Any) -> tuple[Any, Any]:
        return _ImplicitHelmholtzFn.apply(theta_t)

    _apply._red_card_19_implicit_guarded = True  # type: ignore[attr-defined]
    _apply.backend = "torch_autograd_function"  # type: ignore[attr-defined]
    _apply.red_card_19_compliant = True  # type: ignore[attr-defined]
    return _apply


def make_ode_adjoint_hook(
    rhs_fn: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    jac_y_fn: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    jac_theta_fn: Callable[[np.ndarray, float, np.ndarray], np.ndarray],
    *,
    unroll_ode: bool = False,
) -> Callable[
    [
        np.ndarray,
        np.ndarray,
        tuple[float, float],
        int,
        Callable[[np.ndarray], tuple[float, np.ndarray]],
    ],
    dict[str, Any],
]:
    """Create a continuous adjoint ODE hook (Diffrax/torchdiffeq-compatible, NumPy fallback).

    Integrates ``dy/dt = f(y, t, theta)`` forward with RK4 and solves the continuous
    adjoint ODE ``-dlam/dt = (df/dy)^T lam`` backward to compute exact terminal loss
    gradients without unrolling the time-stepper through an AD tape (Red-Card #19).
    """
    if unroll_ode or not RED_CARD_19_NO_UNROLLED_SOLVER:
        raise ImplicitDiffViolationError(
            "Red-Card #19 violation: unrolling ODE time steps through an AD tape is "
            "forbidden; use continuous adjoint integration."
        )

    def _run_adjoint_ode(
        y0: np.ndarray,
        theta: np.ndarray,
        t_span: tuple[float, float],
        n_steps: int,
        terminal_loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    ) -> dict[str, Any]:
        t0, t1 = float(t_span[0]), float(t_span[1])
        if n_steps < 2:
            raise ValueError("n_steps must be >= 2")
        dt = (t1 - t0) / float(n_steps)
        theta_arr = np.asarray(theta, dtype=np.float64).ravel()
        y_traj = np.zeros((n_steps + 1, len(y0)), dtype=np.float64)
        y_traj[0] = np.asarray(y0, dtype=np.float64)

        # Forward RK4 trajectory
        for k in range(n_steps):
            tk = t0 + k * dt
            yk = y_traj[k]
            k1 = rhs_fn(yk, tk, theta_arr)
            k2 = rhs_fn(yk + 0.5 * dt * k1, tk + 0.5 * dt, theta_arr)
            k3 = rhs_fn(yk + 0.5 * dt * k2, tk + 0.5 * dt, theta_arr)
            k4 = rhs_fn(yk + dt * k3, tk + dt, theta_arr)
            y_traj[k + 1] = yk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        loss_val, lam = terminal_loss_and_grad(y_traj[-1])
        lam = np.asarray(lam, dtype=np.float64).copy()
        grad_theta = np.zeros_like(theta_arr)

        # Backward continuous adjoint RK4 with Simpson-consistent midpoint state interpolation
        for k in range(n_steps - 1, -1, -1):
            t_hi = t0 + (k + 1) * dt
            t_lo = t0 + k * dt
            t_mid = 0.5 * (t_lo + t_hi)
            y_lo = y_traj[k]
            y_hi = y_traj[k + 1]
            # Cubic Hermite midpoint interpolation for O(dt^4) adjoint accuracy
            f_lo = rhs_fn(y_lo, t_lo, theta_arr)
            f_hi = rhs_fn(y_hi, t_hi, theta_arr)
            y_mid = 0.5 * (y_lo + y_hi) + (dt / 8.0) * (f_lo - f_hi)

            def _adj_rhs(l_vec: np.ndarray, y_val: np.ndarray, t_val: float) -> np.ndarray:
                # Integrating backward in time (s = -t): dl/ds = (df/dy)^T l
                return np.asarray(jac_y_fn(y_val, t_val, theta_arr).T @ l_vec, dtype=np.float64)

            l1 = _adj_rhs(lam, y_hi, t_hi)
            g1 = np.asarray(jac_theta_fn(y_hi, t_hi, theta_arr).T @ lam, dtype=np.float64)

            lam_2 = lam + 0.5 * dt * l1
            l2 = _adj_rhs(lam_2, y_mid, t_mid)
            g2 = np.asarray(jac_theta_fn(y_mid, t_mid, theta_arr).T @ lam_2, dtype=np.float64)

            lam_3 = lam + 0.5 * dt * l2
            l3 = _adj_rhs(lam_3, y_mid, t_mid)
            g3 = np.asarray(jac_theta_fn(y_mid, t_mid, theta_arr).T @ lam_3, dtype=np.float64)

            lam_4 = lam + dt * l3
            l4 = _adj_rhs(lam_4, y_lo, t_lo)
            g4 = np.asarray(jac_theta_fn(y_lo, t_lo, theta_arr).T @ lam_4, dtype=np.float64)

            lam = lam + (dt / 6.0) * (l1 + 2.0 * l2 + 2.0 * l3 + l4)
            grad_theta += (dt / 6.0) * (g1 + 2.0 * g2 + 2.0 * g3 + g4)

        return {
            "y_final": y_traj[-1],
            "loss": float(loss_val),
            "grad_theta": grad_theta,
            "grad_y0": lam,
            "backend": "numpy_continuous_adjoint_rk4",
            "diffrax_available": is_diffrax_available(),
            "torchdiffeq_available": is_torchdiffeq_available(),
            "red_card_19_compliant": True,
        }

    _run_adjoint_ode._red_card_19_implicit_guarded = True  # type: ignore[attr-defined]
    return _run_adjoint_ode
