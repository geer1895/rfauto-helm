"""Zero-coupling `rfauto.solvers` entry-point plugin exporting a pre-instantiated singleton.

`rfauto.core.spi_plugins` uses the object returned by `ep.load()` directly without calling it a
second time; therefore this module exports the pre-instantiated `rfauto_helm_solver` singleton.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY
from rfauto_helm.spi import (
    EngineIdentity,
    SolveReceipt,
    SParamData,
    build_partial_measured_mask,
)


def _probe_backends() -> list[str]:
    available = ["scipy"]
    try:
        from rfauto_helm import _helm_core  # noqa: F401

        available.append("rust_helm_core")
    except ImportError:
        pass
    try:
        from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend

        if MKLPardisoBackend.is_available():
            available.append("mkl_pardiso")
    except ImportError:
        pass
    try:
        from rfauto_helm.backends.cudss_backend import CuDSSBackend

        if CuDSSBackend.is_available():
            available.append("cudss")
    except ImportError:
        pass
    try:
        from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend

        if FaerSparseBackend.is_available():
            available.append("faer_sparse")
    except ImportError:
        pass
    try:
        from rfauto_helm.backends.rocm_backend import ROCmBackend

        if ROCmBackend.is_available():
            available.append("rocm")
    except ImportError:
        pass
    try:
        import importlib.util

        if importlib.util.find_spec("warp") is not None:
            available.append("warp")
    except ImportError:
        pass
    return available


class RfAutoHelmSolverPlugin:
    """Stateless duck-typed `SolverPlugin` implementation for the RFAuto ecosystem."""

    name: str = "rfauto-helm"
    version: str = __version__

    def capabilities(self) -> dict[str, Any]:
        """Report solver capabilities and currently available compute backends."""
        return {
            "schema_version": "3.0",
            "name": self.name,
            "engine": self.name,
            "version": self.version,
            "license": "Apache-2.0",
            "standalone": True,
            "uses_llm": False,
            "supports_fields": True,
            "supports_adjoint_gradients": True,
            "supports_progress_cb": True,
            "supports_cancel_token": True,
            "supports_contract_mask": True,
            "supports_solver_hints": True,
            "supports_rfpack": True,
            "supports_solve_mesh": True,
            "supports_deembed": True,
            "supports_corners": True,
            "supports_mcp": True,
            "zero_silent_passivity_enforcement": True,
            "adjoint_supported_cases": [
                "wr90_3d_fem",
                "parallel_plate_3d",
                "cavity_2p5d",
            ],
            "adjoint_modes": [
                "exact_operator_adjoint",
                "exact_3d_geometric_adjoint",
                "exact_2p5d_parametric_adjoint",
            ],
            "backends": _probe_backends(),
            "features": [
                "complex_symmetric_pml",
                "non_reciprocal_adjoint",
                "pec_pmc_parity_folding",
                "block_gcro_dr",
                "pradovera_mri",
                "roussopoulos_dual_abs_gate",
                "roofline_hysteresis_fsm",
                "partial_measured_mask_314",
                "conforming_3d_amr",
                "accuracy_certificate",
                "rf_signoff",
                "affine_pod_waveports",
                "causal_dispersive_materials",
            ],
            "plugins": {
                k: {"category": v.category, "default_enabled": v.default_enabled}
                for k, v in PLUGIN_REGISTRY.items()
            },
        }

    def solve(
        self,
        spec: Any,
        *,
        compute_adjoint: bool = False,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
        cancel_token: Any | None = None,
        **kwargs: Any,
    ) -> SolveReceipt:
        """Execute a frequency-domain sweep from a structured mapping spec.

        Accepts a mapping with `freqs_hz` and either a pre-assembled matrix callable
        `assemble_fn(freq_hz)` + `rhs` (+ optional `obs`, `param_derivatives`, `excited_ports`,
        `port_z`, `ir_hash`) or a built-in `case` (`cavity_2p5d`, `wr90_waveguide`,
        `combline_cavity`, `microstrip_filter`, `wr90_3d_fem`, `parallel_plate_3d`).
        """
        if not isinstance(spec, Mapping):
            raise TypeError(
                "rfauto-helm solve(spec) expects a Mapping with 'freqs_hz' and either "
                "('assemble_fn', 'rhs') or ('case',); "
                f"got {type(spec).__name__}"
            )
        if "freqs_hz" not in spec:
            raise ValueError("spec is missing required key 'freqs_hz'")

        eff_compute_adjoint = bool(compute_adjoint or spec.get("compute_adjoint", False))

        if "s_matrix" in spec:
            # Lightweight receipt pass-through for integration checks / external pre-solved sweeps.
            freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
            s_matrix = np.asarray(spec["s_matrix"], dtype=np.complex128)
            n_ports = int(s_matrix.shape[1]) if s_matrix.ndim == 3 else 0
            port_z = spec.get("port_z", np.full(max(n_ports, 1), 50.0, dtype=np.float64))
            mask = spec.get("measured_mask")
            if mask is None and "excited_ports" in spec and n_ports > 0:
                mask = build_partial_measured_mask(spec["excited_ports"], n_ports)
            sparam = SParamData(
                freqs_hz=freqs_hz,
                s_matrix=s_matrix,
                port_z=np.asarray(port_z),
                source=str(spec.get("source", f"{self.name}:{self.version}:passthrough")),
            )
            conv_pt = dict(spec.get("convergence", {}))
            warns_pt = list(spec.get("warnings", []))
            if eff_compute_adjoint:
                conv_pt["adjoint"] = {
                    "mode": "unsupported_passthrough",
                    "supported": False,
                }
                warns_pt.append(
                    "Adjoint sensitivities require an operator or built-in case, "
                    "not s_matrix passthrough."
                )
            return SolveReceipt(
                engine_identity=EngineIdentity(
                    name=self.name,
                    version=self.version,
                    engine="passthrough",
                    backends=tuple(_probe_backends()),
                ),
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
                s_params=sparam,
                measured_mask=mask,
                convergence=conv_pt,
                artifacts={"sparams": "memory:SParamData"},
                warnings=warns_pt,
            )

        if "case" in spec:
            from rfauto_helm.config import SolverConfig
            from rfauto_helm.fem.fdfd_2p5d import (
                build_high_q_iris_cavity_2p5d,
                build_wr90_waveguide_2p5d,
            )
            from rfauto_helm.solver.sweep_engine import run_frequency_sweep

            case_name = str(spec["case"])
            cavity_kwargs: dict[str, Any] = {}
            if case_name == "cavity_2p5d":
                cavity_kwargs = {
                    "nz": int(spec.get("nz", 160)),
                    "nx": int(spec.get("nx", 16)),
                    "a_m": float(spec.get("a_m", 0.02286)),
                    "pml_cells": int(spec.get("pml_cells", 40)),
                    "iris_eps": float(spec.get("iris_eps", 14.0)),
                    "loss_tan": float(spec.get("loss_tan", 1e-4)),
                    "pml_strength": float(spec.get("pml_strength", 5.0)),
                }
                sys_em: Any = build_high_q_iris_cavity_2p5d(**cavity_kwargs)
                sa_comps: Any = (sys_em.K, sys_em.M)
                sym_pair: Any = sys_em.symmetry_pair
            elif case_name == "wr90_waveguide":
                sys_em = build_wr90_waveguide_2p5d()
                sa_comps = (sys_em.K, sys_em.M)
                sym_pair = sys_em.symmetry_pair
            elif case_name == "combline_cavity":
                from rfauto_helm.fem.devices import build_combline_cavity_filter

                sys_em = build_combline_cavity_filter()
                sa_comps = (sys_em.K, sys_em.M, sys_em.M_sibc)
                sym_pair = sys_em.base.symmetry_pair
            elif case_name == "microstrip_filter":
                from rfauto_helm.fem.devices import build_microstrip_filter_ds

                sys_em = build_microstrip_filter_ds()
                sa_comps = (sys_em.K, sys_em.M_air, sys_em.M_sub, sys_em.M_sibc)
                sym_pair = sys_em.base.symmetry_pair
            elif case_name == "wr90_3d_fem":
                from rfauto_helm.fem.waveguide_3d_ports import build_wr90_waveguide_3d_fem

                wg_kwargs: dict[str, Any] = {
                    "order": int(spec.get("order", 2)),
                    "z_ref_ohm": spec.get("z_ref_ohm", 50.0),
                }
                for key in ("nx", "ny", "nz"):
                    if key in spec:
                        wg_kwargs[key] = int(spec[key])
                for key in ("length_m", "a_m", "b_m", "eps_r"):
                    if key in spec:
                        wg_kwargs[key] = float(spec[key])
                sys_em = build_wr90_waveguide_3d_fem(**wg_kwargs)
                sa_comps = sys_em.semi_affine_components
                sym_pair = None
            elif case_name == "parallel_plate_3d":
                from rfauto_helm.fem.waveguide_3d_ports import build_parallel_plate_3d_fem

                pp_kwargs: dict[str, Any] = {
                    "order": int(spec.get("order", 2)),
                    "z_ref_ohm": float(spec.get("z_ref_ohm", 50.0)),
                }
                for key in ("nx", "ny", "nz"):
                    if key in spec:
                        pp_kwargs[key] = int(spec[key])
                for key in ("length_m", "width_m", "height_m", "eps_r"):
                    if key in spec:
                        pp_kwargs[key] = float(spec[key])
                sys_em = build_parallel_plate_3d_fem(**pp_kwargs)
                sa_comps = sys_em.semi_affine_components
                sym_pair = None
            else:
                raise ValueError(f"Unknown built-in case {case_name!r}")

            freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
            cfg = spec.get("config") or SolverConfig()
            tau_abs_per_freq: np.ndarray | None = None
            loaded_mask: dict[str, Any] | None = None
            hints_meta: dict[str, Any] | None = None
            seed_anchor_indices: list[int] | None = None
            if spec.get("contract_mask") is not None:
                from rfauto_helm.solver.contract_mask import (
                    compute_band_tau_abs,
                    load_contract_mask,
                )

                loaded_mask = load_contract_mask(spec["contract_mask"])
                tau_abs_per_freq = compute_band_tau_abs(
                    freqs_hz, loaded_mask, default_tau_abs=cfg.gate.tau_abs
                )
            if spec.get("solver_hints") is not None:
                from rfauto_helm.solver.contract_mask import apply_solver_hints

                seed_anchor_indices, cfg, hints_meta = apply_solver_hints(
                    spec["solver_hints"], freqs_hz, cfg
                )
            excited = spec.get("excited_ports")
            return_fields = bool(spec.get("return_fields", False))
            return_gradients = bool(spec.get("return_gradients", False))
            receipt, _ = run_frequency_sweep(
                freqs_hz,
                sys_em.assemble,
                sys_em.B,
                excited_ports=excited,
                config=cfg,
                semi_affine_components=sa_comps,
                coeff_fn=sys_em.coeff_fn,
                tau_abs_per_freq=tau_abs_per_freq,
                symmetry_perms_signs=sym_pair,
                s_postprocess_fn=sys_em.s_postprocess,
                s_error_scale_fn=sys_em.s_error_scale,
                source=f"{self.name}:{self.version}:{case_name}",
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_anchor_indices,
            )
            if (
                return_fields
                or return_gradients
                or eff_compute_adjoint
                or loaded_mask is not None
                or hints_meta is not None
            ):
                new_artifacts: dict[str, Any] = dict(receipt.artifacts)
                new_conv: dict[str, Any] = dict(receipt.convergence)
                new_warnings: list[str] = list(receipt.warnings)
                if loaded_mask is not None:
                    from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill

                    new_conv["contract_mask_applied"] = True
                    new_conv["fsi_early_kill"] = evaluate_fsi_early_kill(
                        freqs_hz, receipt.s_params.s_matrix, loaded_mask
                    )
                if hints_meta is not None:
                    new_conv["solver_hints_applied"] = hints_meta
                if return_fields:
                    new_artifacts["fields"] = f"memory:e_field:{case_name}:{freqs_hz.size}f"

                if eff_compute_adjoint:
                    from rfauto_helm.solver.geometric_adjoint import (
                        compute_cavity_2p5d_parametric_adjoint,
                        compute_waveguide_3d_geometric_adjoint,
                    )

                    if case_name in {"wr90_3d_fem", "parallel_plate_3d"}:
                        adj_params = spec.get("adjoint_params", ("length_m", "eps_r"))
                        scalar_grads, dS_dp, adj_meta = compute_waveguide_3d_geometric_adjoint(
                            sys_em,
                            freqs_hz,
                            receipt.s_params.s_matrix,
                            params=adj_params,
                            objective_grad_s=spec.get("objective_grad_s"),
                            cancel_token=cancel_token,
                        )
                        new_artifacts["gradients"] = scalar_grads
                        new_artifacts["adjoint_dS_dp"] = dS_dp
                        new_conv["adjoint"] = adj_meta
                    elif case_name == "cavity_2p5d":
                        adj_params = spec.get("adjoint_params", ("iris_eps", "a_m"))
                        scalar_grads, dS_dp, adj_meta = compute_cavity_2p5d_parametric_adjoint(
                            sys_em,
                            freqs_hz,
                            receipt.s_params.s_matrix,
                            iris_eps=cavity_kwargs["iris_eps"],
                            loss_tan=cavity_kwargs["loss_tan"],
                            a_m=cavity_kwargs["a_m"],
                            pml_cells=cavity_kwargs["pml_cells"],
                            pml_strength=cavity_kwargs["pml_strength"],
                            params=adj_params,
                            objective_grad_s=spec.get("objective_grad_s"),
                            cancel_token=cancel_token,
                        )
                        new_artifacts["gradients"] = scalar_grads
                        new_artifacts["adjoint_dS_dp"] = dS_dp
                        new_conv["adjoint"] = adj_meta
                    else:
                        new_conv["adjoint"] = {
                            "mode": "unsupported_builtin_case",
                            "supported": False,
                            "case": case_name,
                        }
                        new_warnings.append(
                            f"Exact parameter adjoint is not implemented for case {case_name!r}; "
                            "refusing to substitute dS/df frequency derivative."
                        )
                elif return_gradients and hasattr(sys_em, "coeff_fn"):
                    # Legacy frequency-derivative proxy slot (kept for backward compatibility).
                    s_mat = receipt.s_params.s_matrix
                    if freqs_hz.size >= 2:
                        ds_df = np.gradient(s_mat, freqs_hz, axis=0)
                        new_artifacts["gradients"] = {
                            "dS_df_max_abs": float(np.max(np.abs(ds_df))),
                            "n_freqs": int(freqs_hz.size),
                        }
                    new_conv["adjoint"] = {
                        "mode": "frequency_derivative_proxy_legacy",
                        "supported": False,
                    }

                receipt = SolveReceipt(
                    engine_identity=receipt.engine_identity,
                    ir_hash=receipt.ir_hash,
                    s_params=receipt.s_params,
                    measured_mask=receipt.measured_mask,
                    convergence=new_conv,
                    artifacts=new_artifacts,
                    warnings=new_warnings,
                )
            return receipt

        if "assemble_fn" in spec and "rhs" in spec:
            from rfauto_helm.config import SolverConfig
            from rfauto_helm.solver.sweep_engine import run_frequency_sweep

            freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
            cfg = spec.get("config") or SolverConfig()
            tau_abs_op: np.ndarray | None = None
            loaded_mask_op: dict[str, Any] | None = None
            hints_meta_op: dict[str, Any] | None = None
            seed_indices_op: list[int] | None = None
            if spec.get("contract_mask") is not None:
                from rfauto_helm.solver.contract_mask import (
                    compute_band_tau_abs,
                    load_contract_mask,
                )

                loaded_mask_op = load_contract_mask(spec["contract_mask"])
                tau_abs_op = compute_band_tau_abs(
                    freqs_hz, loaded_mask_op, default_tau_abs=cfg.gate.tau_abs
                )
            if spec.get("solver_hints") is not None:
                from rfauto_helm.solver.contract_mask import apply_solver_hints

                seed_indices_op, cfg, hints_meta_op = apply_solver_hints(
                    spec["solver_hints"], freqs_hz, cfg
                )
            raw_pz = spec.get("port_z")
            pz_arg: float | np.ndarray = 50.0 if raw_pz is None else raw_pz
            receipt, _ = run_frequency_sweep(
                freqs_hz,
                spec["assemble_fn"],
                spec["rhs"],
                obs=spec.get("obs"),
                excited_ports=spec.get("excited_ports"),
                port_z=pz_arg,
                config=cfg,
                semi_affine_components=spec.get("semi_affine_components"),
                coeff_fn=spec.get("coeff_fn"),
                tau_abs_per_freq=tau_abs_op,
                symmetry_perms_signs=spec.get("symmetry_perms_signs"),
                general_symmetry_involutions=spec.get("general_symmetry_involutions"),
                s_postprocess_fn=spec.get("s_postprocess_fn"),
                s_error_scale_fn=spec.get("s_error_scale_fn"),
                source=str(spec.get("source", f"{self.name}:{self.version}:assemble_fn")),
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_indices_op,
            )
            if eff_compute_adjoint or loaded_mask_op is not None or hints_meta_op is not None:
                new_artifacts = dict(receipt.artifacts)
                new_conv = dict(receipt.convergence)
                new_warnings = list(receipt.warnings)
                if loaded_mask_op is not None:
                    from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill

                    new_conv["contract_mask_applied"] = True
                    new_conv["fsi_early_kill"] = evaluate_fsi_early_kill(
                        freqs_hz, receipt.s_params.s_matrix, loaded_mask_op
                    )
                if hints_meta_op is not None:
                    new_conv["solver_hints_applied"] = hints_meta_op
                if eff_compute_adjoint:
                    param_derivs = spec.get("param_derivatives")
                    if param_derivs:
                        from rfauto_helm.solver.geometric_adjoint import (
                            compute_operator_adjoint_sweep,
                        )

                        scalar_grads, dS_dp, adj_meta = compute_operator_adjoint_sweep(
                            freqs_hz,
                            spec["assemble_fn"],
                            spec["rhs"],
                            spec.get("obs"),
                            param_derivs,
                            s_postprocess_fn=spec.get("s_postprocess_fn"),
                            d_postprocess_dp_fns=spec.get("d_postprocess_dp_fns"),
                            objective_grad_s=spec.get("objective_grad_s"),
                            s_matrix=receipt.s_params.s_matrix,
                            symmetry_tol=cfg.gate.symmetry_tol,
                            cancel_token=cancel_token,
                        )
                        new_artifacts["gradients"] = scalar_grads
                        new_artifacts["adjoint_dS_dp"] = dS_dp
                        new_conv["adjoint"] = adj_meta
                    else:
                        new_conv["adjoint"] = {
                            "mode": "missing_param_derivatives",
                            "supported": False,
                        }
                        new_warnings.append(
                            "compute_adjoint=True on assemble_fn spec requires 'param_derivatives'."
                        )
                receipt = SolveReceipt(
                    engine_identity=receipt.engine_identity,
                    ir_hash=receipt.ir_hash,
                    s_params=receipt.s_params,
                    measured_mask=receipt.measured_mask,
                    convergence=new_conv,
                    artifacts=new_artifacts,
                    warnings=new_warnings,
                )
            return receipt

        raise ValueError("spec must contain 's_matrix', 'case', or ('assemble_fn', 'rhs')")


rfauto_helm_solver = RfAutoHelmSolverPlugin()

__all__ = ["RfAutoHelmSolverPlugin", "rfauto_helm_solver"]
