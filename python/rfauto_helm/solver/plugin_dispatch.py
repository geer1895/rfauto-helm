"""Real callable solver plugin dispatcher backed by `rfauto_helm.solvers` entry points.

Note: `entry_points` intentionally target callable plugin functions here (never passive
metadata dictionaries like `plugins_registry`). Every dispatched plugin invokes live
verified physics code.
"""

from __future__ import annotations

import importlib.metadata
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

SOLVER_ENTRY_POINT_GROUP = "rfauto_helm.solvers"


@dataclass(slots=True, frozen=True)
class SolverPluginSpec:
    """Metadata and callable dispatcher for an opt-in heavyweight solver plugin."""

    name: str
    runner: Callable[..., dict[str, Any]]
    description: str
    cli_command: str | None = None
    source: str = "builtin"


def pixel_schur_3d_plugin(
    *,
    assemble_bg: Callable[[float], sparse.spmatrix],
    B_ports: np.ndarray,
    pixel_dof_groups: list[np.ndarray],
    freqs_hz: np.ndarray,
    binary_mask: np.ndarray | None = None,
    s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
    compute_gradient: bool = False,
    y_max: float | str = "auto",
    simp_p: float = 1.0,
) -> dict[str, Any]:
    """Execute exact 3D Local Patch / Differentiable Pixel Schur reanalysis."""
    from rfauto_helm.solver.diff_pixel_schur import DifferentiablePixelSchur
    from rfauto_helm.solver.pixel_schur_3d import LocalPatchSchur3D

    mask = (
        np.ones(len(pixel_dof_groups), dtype=bool)
        if binary_mask is None
        else np.asarray(binary_mask, dtype=bool)
    )
    freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
    b_arr = np.asarray(B_ports, dtype=np.complex128)

    if compute_gradient:
        engine = DifferentiablePixelSchur(
            assemble_bg,
            b_arr,
            pixel_dof_groups,
            freqs,
            s_postprocess_fn=s_postprocess_fn,
            y_max="auto" if y_max == "auto" else float(y_max),
            simp_p=float(simp_p),
        )
        rho = mask.astype(np.float64)

        def _norm_loss(s_phys: np.ndarray) -> tuple[float, np.ndarray]:
            val = float(np.sum(np.abs(s_phys) ** 2))
            return val, 2.0 * np.conj(s_phys)

        loss_val, grad, s_cont = engine.eval_continuous_with_grad(rho, _norm_loss)
        return {
            "plugin": "pixel_schur_3d",
            "mode": "differentiable",
            "s_matrix": s_cont,
            "loss": float(loss_val),
            "grad": grad,
            "n_pixels": len(pixel_dof_groups),
        }

    schur = LocalPatchSchur3D(
        assemble_bg,
        b_arr,
        pixel_dof_groups,
        freqs,
        s_postprocess_fn=s_postprocess_fn,
    )
    s_disc = schur.eval_mask(mask)
    return {
        "plugin": "pixel_schur_3d",
        "mode": "exact_lagrange_pec",
        "s_matrix": s_disc,
        "n_pixels": len(pixel_dof_groups),
    }


def electro_thermal_plugin(
    *,
    vertices: np.ndarray,
    tets: np.ndarray,
    k_thermal: np.ndarray,
    q_vol: np.ndarray,
    dirichlet_nodes: np.ndarray | None = None,
    t_ambient_c: float = 25.0,
    conv_tris: np.ndarray | None = None,
    h_conv: float | np.ndarray = 0.0,
    q_surface_rhs: np.ndarray | None = None,
    use_rust: bool = True,
) -> dict[str, Any]:
    """Execute same-mesh pure-Rust P1 steady-state thermal conduction (+ optional Robin BC)."""
    from rfauto_helm.multiphysics.electro_thermal import solve_steady_state_thermal

    t_node, t_tet = solve_steady_state_thermal(
        vertices=np.asarray(vertices, dtype=np.float64),
        tets=np.asarray(tets, dtype=np.int64),
        k_thermal=np.asarray(k_thermal, dtype=np.float64),
        q_vol=np.asarray(q_vol, dtype=np.float64),
        dirichlet_nodes=(
            None if dirichlet_nodes is None else np.asarray(dirichlet_nodes, dtype=np.int64)
        ),
        t_ambient_c=float(t_ambient_c),
        conv_tris=None if conv_tris is None else np.asarray(conv_tris, dtype=np.int64),
        h_conv=h_conv,
        q_surface_rhs=(
            None if q_surface_rhs is None else np.asarray(q_surface_rhs, dtype=np.float64)
        ),
        use_rust=bool(use_rust),
    )
    return {
        "plugin": "electro_thermal",
        "t_node_c": t_node,
        "t_tet_c": t_tet,
        "t_min_c": float(np.min(t_node)),
        "t_max_c": float(np.max(t_node)),
        "n_nodes": int(t_node.size),
    }


def ddm_3d_plugin(
    *,
    A: sparse.spmatrix,
    B: np.ndarray,
    dof_partition: np.ndarray,
    mode: str = "dense",
    overlap_layers: int = 1,
    tol: float = 1.0e-12,
    maxiter: int = 200,
    use_geneo: bool = True,
) -> dict[str, Any]:
    """Execute exact 3D Domain Decomposition (`SubdomainSchur3D` or `ORASDDMSolver3D`)."""
    from rfauto_helm.solver.ddm_3d import ORASDDMSolver3D, SubdomainSchur3D

    a_csr = A.tocsr().astype(np.complex128)
    b_arr = np.asarray(B, dtype=np.complex128)
    if b_arr.ndim == 1:
        b_arr = b_arr[:, np.newaxis]
    pids = np.asarray(dof_partition, dtype=np.int64).ravel()

    if mode == "oras_robin":
        with ORASDDMSolver3D(
            a_csr, pids, overlap_layers=int(overlap_layers), use_geneo=bool(use_geneo)
        ) as solver_oras:
            x = solver_oras.solve(b_arr, tol=float(tol), maxiter=int(maxiter))
            return {
                "plugin": "ddm_3d",
                "mode": "oras_robin",
                "solution": x,
                "s_raw": b_arr.T @ x,
                "krylov_iters": int(solver_oras.last_krylov_iters),
                "rel_residual": float(solver_oras.last_rel_residual),
                "n_subdomains": int(solver_oras.n_subdomains),
            }

    solver = SubdomainSchur3D(a_csr, b_arr, pids, mode=mode)  # type: ignore[arg-type]
    try:
        s_raw = solver.solve_raw_s()
        return {
            "plugin": "ddm_3d",
            "mode": str(mode),
            "s_raw": s_raw,
            "n_subdomains": int(len(solver.sub_labels)),
            "n_factorizations": int(solver.n_factorizations),
        }
    finally:
        solver.close()


class SolverModuleRegistry:
    """Registry of real callable heavyweight solver plugins backed by `entry_points`."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._specs: dict[str, SolverPluginSpec] = {}
        self._ep_discovered: bool = False
        self._ep_errors: list[dict[str, str]] = []
        if load_builtins:
            for spec in (
                SolverPluginSpec(
                    name="pixel_schur_3d",
                    runner=pixel_schur_3d_plugin,
                    description=(
                        "Exact 3D Local Patch & Differentiable Pixel Schur reanalysis engine."
                    ),
                    cli_command="solve-pixel",
                ),
                SolverPluginSpec(
                    name="electro_thermal",
                    runner=electro_thermal_plugin,
                    description=(
                        "Same-mesh pure-Rust P1 steady-state electro-thermal conduction plugin."
                    ),
                    cli_command="solve-thermal",
                ),
                SolverPluginSpec(
                    name="ddm_3d",
                    runner=ddm_3d_plugin,
                    description=(
                        "3D Domain Decomposition (SubdomainSchur3D / ORASDDMSolver3D / "
                        "EliminationTreeSchur3D)."
                    ),
                    cli_command="solve-ddm",
                ),
            ):
                self._specs[spec.name] = spec

    @property
    def discovery_errors(self) -> list[dict[str, str]]:
        """Return diagnostics for any `rfauto_helm.solvers` entry points that failed to load."""
        return list(self._ep_errors)

    def register(self, spec: SolverPluginSpec, *, replace: bool = True) -> None:
        if not replace and spec.name in self._specs:
            return
        self._specs[spec.name] = spec

    def discover_entry_points(
        self,
        group: str = SOLVER_ENTRY_POINT_GROUP,
        *,
        force: bool = False,
    ) -> list[str]:
        """Discover callable solver plugins from `importlib.metadata.entry_points`."""
        if self._ep_discovered and not force:
            return []
        self._ep_discovered = True
        if force:
            self._ep_errors.clear()
        discovered: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_name = str(ep.name)
            if ep_name in self._specs and self._specs[ep_name].source == "builtin":
                discovered.append(ep_name)
                continue

            try:
                loaded = ep.load()
                if isinstance(loaded, SolverPluginSpec):
                    self._specs[ep_name] = SolverPluginSpec(
                        name=ep_name,
                        runner=loaded.runner,
                        description=loaded.description,
                        cli_command=loaded.cli_command,
                        source=f"entry_point:{group}",
                    )
                elif callable(loaded):
                    self._specs[ep_name] = SolverPluginSpec(
                        name=ep_name,
                        runner=loaded,
                        description=(
                            f"Entry-point solver plugin discovered from {group}:{ep_name}."
                        ),
                        source=f"entry_point:{group}",
                    )
                else:
                    raise TypeError(
                        f"Expected SolverPluginSpec or callable, got {type(loaded).__name__}"
                    )
                discovered.append(ep_name)
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
                self._ep_errors.append({"name": ep_name, "group": group, "error": err_msg})
                warnings.warn(
                    f"Failed to load entry point {group}:{ep_name!r}: {err_msg}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return sorted(discovered)

    def get(self, name: str) -> SolverPluginSpec:
        self.discover_entry_points()
        if name not in self._specs:
            raise KeyError(f"Unknown solver plugin: {name!r}")
        return self._specs[name]

    def list_solvers(self) -> list[str]:
        self.discover_entry_points()
        return sorted(self._specs)

    def describe_all(self) -> list[dict[str, Any]]:
        self.discover_entry_points()
        return [
            {
                "name": s.name,
                "cli_command": s.cli_command,
                "description": s.description,
                "source": s.source,
            }
            for s in (self._specs[k] for k in sorted(self._specs))
        ]

    def dispatch(self, name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.get(name).runner(*args, **kwargs)


solver_module_registry = SolverModuleRegistry()

__all__ = [
    "SOLVER_ENTRY_POINT_GROUP",
    "SolverModuleRegistry",
    "SolverPluginSpec",
    "ddm_3d_plugin",
    "electro_thermal_plugin",
    "pixel_schur_3d_plugin",
    "solver_module_registry",
]
