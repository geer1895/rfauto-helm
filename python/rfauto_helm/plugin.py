"""Zero-coupling `rfauto.solvers` entry-point plugin exporting a pre-instantiated singleton.

`rfauto.core.spi_plugins` uses the object returned by `ep.load()` directly without calling it a
second time; therefore this module exports the pre-instantiated `rfauto_helm_solver` singleton.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from rfauto_helm import __version__
from rfauto_helm.config import coerce_bool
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
            "supports_solve_board": True,
            "supports_poynting_audit": True,
            "supports_passive_spice_rom": True,
            "supports_deembed": True,
            "supports_corners": True,
            "supports_mcp": True,
            "supports_ir_v2": True,
            "supports_layout_ir": True,
            "zero_silent_passivity_enforcement": True,
            "adjoint_supported_cases": [
                "wr90_3d_fem",
                "parallel_plate_3d",
                "cavity_2p5d",
                "prism_coupled_filter",
                "prism_microstrip_50ohm",
                "prism_stripline_50ohm",
                "prism_waveguide_cavity",
            ],
            "adjoint_modes": [
                "exact_operator_adjoint",
                "exact_3d_geometric_adjoint",
                "exact_2p5d_parametric_adjoint",
                "exact_prism_buffer_ring_adjoint",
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
                "prism_2p5d_board_solver",
                "dual_sided_gstc_thin_copper",
                "affine_rational_krylov_dc",
                "complex_poynting_audit",
                "schur_hotbox_woodbury",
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
        Honors optional `threads` and `max_rss_mb` resource caps.
        """
        if not isinstance(spec, Mapping):
            raise TypeError(
                "rfauto-helm solve(spec) expects a Mapping with 'freqs_hz' and either "
                "('assemble_fn', 'rhs') or ('case',); "
                f"got {type(spec).__name__}"
            )
        raw_threads = spec.get("threads")
        raw_max_rss = spec.get("max_rss_mb")
        det_flag = coerce_bool(spec.get("deterministic", False), field="deterministic")
        from rfauto_helm.limits import check_memory_budget, resource_guard

        if raw_max_rss is not None:
            from rfauto_helm.solver.preflight import _estimate_dofs

            mode_est = "hb" if str(spec.get("mode", "")).lower().startswith("hb") else (
                "board" if str(spec.get("case", "")).startswith("prism_") or spec.get("case") in {
                    "microstrip_50ohm", "stripline_50ohm", "coupled_filter",
                    "waveguide_prism", "cpwg_50ohm", "diff_microstrip_100ohm",
                } else "geom"
            )
            est_d, est_nz = _estimate_dofs(mode_est, spec, None)
            check_memory_budget(est_d, nnz=est_nz, max_rss_mb=float(raw_max_rss))

        with resource_guard(
            threads=int(raw_threads) if raw_threads is not None else None,
            max_rss_mb=float(raw_max_rss) if raw_max_rss is not None else None,
            deterministic=det_flag,
        ):
            return self._solve_impl(
                spec,
                compute_adjoint=compute_adjoint,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                **kwargs,
            )

    def _solve_impl(
        self,
        spec: Mapping[str, Any],
        *,
        compute_adjoint: bool = False,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None = None,
        cancel_token: Any | None = None,
        **kwargs: Any,
    ) -> SolveReceipt:
        eff_compute_adjoint = bool(compute_adjoint) or coerce_bool(
            spec.get("compute_adjoint", False), field="compute_adjoint"
        )
        mode_raw = str(spec.get("mode", "")).strip().lower()
        if mode_raw in {"hb", "hb_load_pull", "hb_oscillator"}:
            return self._solve_hb_mode(
                spec,
                mode=mode_raw,
                eff_compute_adjoint=eff_compute_adjoint,
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
            )
        if mode_raw == "floquet_unit_cell":
            from rfauto_helm.fem.operators.floquet import (
                BlochFloquetUnitCellSpec,
                solve_bloch_floquet_unit_cell,
            )

            freqs_fl = np.asarray(spec["freqs_hz"], dtype=np.float64).ravel()
            fl_spec = BlochFloquetUnitCellSpec(
                dx_m=float(spec.get("dx_m", 0.015)),
                dz_m=float(spec.get("dz_m", 0.015)),
                length_y_m=float(spec.get("length_y_m", 0.010)),
                nx=int(spec.get("nx", 2)),
                ny=int(spec.get("ny", 6)),
                nz=int(spec.get("nz", 2)),
                sub_thickness_m=float(spec.get("sub_thickness_m", 0.0)),
                sub_eps_r=float(spec.get("sub_eps_r", 1.0)),
                sub_tan_delta=float(spec.get("sub_tan_delta", 0.0)),
                grounded_slab=bool(spec.get("grounded_slab", False)),
                patch_wx_m=float(spec.get("patch_wx_m", 0.0)),
                patch_wz_m=float(spec.get("patch_wz_m", 0.0)),
                patch_rects_xz=tuple(
                    (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                    for r in spec.get("patch_rects_xz", ())
                ),
                n_harmonics_x=int(spec.get("n_harmonics_x", 1)),
                n_harmonics_z=int(spec.get("n_harmonics_z", 1)),
                name=str(spec.get("name", "floquet_unit_cell")),
            )
            fl_res = solve_bloch_floquet_unit_cell(
                fl_spec,
                freqs_fl,
                theta_deg=float(spec.get("theta_deg", 0.0)),
                phi_deg=float(spec.get("phi_deg", 0.0)),
                detect_scan_blindness=bool(spec.get("detect_scan_blindness", False)),
            )
            n_p = int(fl_res["s_matrices"].shape[1])
            sp_fl = SParamData(
                freqs_hz=freqs_fl,
                s_matrix=fl_res["s_matrices"],
                port_z=np.full(n_p, 376.730_313_668, dtype=np.float64),
                source=f"{self.name}:{self.version}:floquet_unit_cell",
            )
            return SolveReceipt(
                engine_identity=EngineIdentity(
                    name=self.name,
                    version=self.version,
                    engine="floquet_unit_cell",
                    backends=tuple(_probe_backends()),
                ),
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
                s_params=sp_fl,
                convergence={
                    "mode": "floquet_unit_cell",
                    "n_dofs_full": int(fl_res["n_dofs_full"]),
                    "n_dofs_reduced": int(fl_res["n_dofs_reduced"]),
                    "grating_lobe_present": bool(fl_res["grating_lobe_present"]),
                    "is_complex_symmetric": bool(fl_res["is_complex_symmetric"]),
                },
                artifacts={"floquet": fl_res},
            )

        if "freqs_hz" not in spec:
            raise ValueError("spec is missing required key 'freqs_hz'")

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
            import time as _time

            t_plugin_0 = _time.perf_counter()
            from rfauto_helm.config import SolverConfig
            from rfauto_helm.fem.fdfd_2p5d import (
                build_high_q_iris_cavity_2p5d,
                build_wr90_waveguide_2p5d,
            )
            from rfauto_helm.solver.sweep_engine import run_frequency_sweep

            case_name = str(spec["case"])
            board_cases = {
                "prism_microstrip_50ohm",
                "prism_stripline_50ohm",
                "prism_coupled_filter",
                "prism_waveguide_cavity",
                "prism_cpwg_50ohm",
                "prism_diff_microstrip_100ohm",
                "microstrip_50ohm",
                "stripline_50ohm",
                "coupled_filter",
                "waveguide_prism",
                "cpwg_50ohm",
                "diff_microstrip_100ohm",
            }
            if case_name in board_cases:
                import time

                from rfauto_helm.fem.prism_board_solver import run_board_case
                from rfauto_helm.solver.sweep_engine import (
                    SweepCancelledError,
                    _is_cancelled,
                    run_unified_frequency_sweep,
                )

                if _is_cancelled(cancel_token):
                    raise SweepCancelledError("Prism Krylov sweep cancelled before launch.")
                freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
                cfg = spec.get("config") or SolverConfig(
                    deterministic=coerce_bool(
                        spec.get("deterministic", False), field="deterministic"
                    )
                )
                t0_board = time.perf_counter()
                res_b = run_board_case(
                    case_name,
                    freqs_hz,
                    compute_adjoint=eff_compute_adjoint,
                    export_spice_subckt_path=spec.get("export_spice_subckt_path"),
                    max_anchors=int(spec.get("max_anchors", 8)),
                    spec_overrides=spec.get("spec_overrides"),
                    deterministic=bool(cfg.deterministic),
                )
                elapsed_board = time.perf_counter() - t0_board
                receipt, _ = run_unified_frequency_sweep(
                    "prism_krylov",
                    freqs_hz,
                    res_b,
                    config=cfg,
                    max_anchors=int(spec.get("max_anchors", 8)),
                    precomputed_elapsed_s=elapsed_board,
                    source=str(spec.get("source", f"{self.name}:{self.version}:{case_name}")),
                    ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
                    progress_cb=progress_cb,
                    cancel_token=cancel_token,
                )
                board_artifacts = dict(receipt.artifacts)
                board_conv = dict(receipt.convergence)
                if res_b.get("adjoint") is not None:
                    adj = res_b["adjoint"]
                    ds_single = np.asarray(adj["dS_dp"], dtype=np.complex128)
                    ds_1f = ds_single[np.newaxis, :, :]
                    board_artifacts["adjoint_dS_dp"] = {"buffer_shape_param": ds_1f}
                    board_artifacts["adjoint_freqs_hz"] = np.array(
                        [float(adj["freq_hz"])], dtype=np.float64
                    )
                    board_artifacts["gradients"] = {
                        "buffer_shape_param": float(np.linalg.norm(ds_single))
                    }
                    board_conv["adjoint"] = {
                        "mode": "exact_prism_buffer_ring_adjoint",
                        "supported": True,
                        "case": case_name,
                        "freq_hz": float(adj["freq_hz"]),
                        "n_active_tris": int(adj["n_active_tris"]),
                        "min_det_ratio": float(adj["min_det_ratio"]),
                        "max_det_ratio": float(adj["max_det_ratio"]),
                    }
                if res_b.get("spice_rom") is not None:
                    board_conv["spice_rom"] = res_b["spice_rom"]
                b_timing = dict(res_b.get("timing") or {})
                board_conv["t_load_s"] = float(b_timing.get("t_mesh_assemble_s", 0.0))
                board_conv["t_sweep_only_s"] = float(b_timing.get("t_sweep_s", elapsed_board))
                board_conv["t_post_s"] = float(b_timing.get("t_post_s", 0.0))
                board_conv["t_total_e2e_s"] = max(
                    _time.perf_counter() - t_plugin_0, elapsed_board
                )
                return SolveReceipt(
                    engine_identity=receipt.engine_identity,
                    ir_hash=receipt.ir_hash,
                    s_params=receipt.s_params,
                    measured_mask=receipt.measured_mask,
                    convergence=board_conv,
                    artifacts=board_artifacts,
                    warnings=receipt.warnings,
                )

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
            cfg = spec.get("config") or SolverConfig(
                deterministic=coerce_bool(spec.get("deterministic", False), field="deterministic")
            )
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
            return_fields = coerce_bool(
                spec.get("return_fields", False), field="return_fields"
            )
            return_gradients = coerce_bool(
                spec.get("return_gradients", False), field="return_gradients"
            )
            receipt, acc_case = run_frequency_sweep(
                freqs_hz,
                sys_em.assemble,
                sys_em.B,
                excited_ports=excited,
                port_z=getattr(sys_em, "port_z_refs", 50.0),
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
            t_load_case = max(
                0.0, (_time.perf_counter() - t_plugin_0) - float(acc_case.t_total_e2e_s)
            )
            if True:
                new_artifacts: dict[str, Any] = dict(receipt.artifacts)
                new_conv: dict[str, Any] = dict(receipt.convergence)
                new_warnings: list[str] = list(receipt.warnings)
                new_conv["t_load_s"] = float(t_load_case)
                new_conv["t_sweep_only_s"] = float(acc_case.t_total_e2e_s)
                if eff_compute_adjoint:
                    t_adj_c0 = _time.perf_counter()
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
                    new_conv["t_adjoint_s"] = float(_time.perf_counter() - t_adj_c0)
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
                new_conv["t_total_e2e_s"] = max(
                    _time.perf_counter() - t_plugin_0,
                    float(new_conv["t_load_s"])
                    + float(new_conv["t_sweep_only_s"])
                    + float(new_conv.get("t_adjoint_s", 0.0)),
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

        if "assemble_fn" in spec and "rhs" in spec:
            from rfauto_helm.config import SolverConfig
            from rfauto_helm.solver.sweep_engine import run_frequency_sweep

            freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
            cfg = spec.get("config") or SolverConfig(
                deterministic=coerce_bool(spec.get("deterministic", False), field="deterministic")
            )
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

        arch_raw = spec.get("archetype")
        arch_supported = {
            "coax_ogrid",
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "patch_antenna",
            "rect_patch_antenna",
        }
        has_layout_ir = "layout_ir" in spec or (
            "layers" in spec and ("traces" in spec or "trace_polys" in spec)
        )
        if (isinstance(arch_raw, str) and arch_raw in arch_supported) or has_layout_ir:
            return self._solve_archetype_or_layout_ir(
                spec,
                eff_compute_adjoint=eff_compute_adjoint,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                ir_hash=str(spec.get("ir_hash", kwargs.get("ir_hash", ""))),
            )

        raise ValueError(
            "spec must contain 's_matrix', 'case', ('assemble_fn', 'rhs'), "
            "'archetype', or 'layout_ir'"
        )

    def _solve_hb_mode(
        self,
        spec: Mapping[str, Any],
        *,
        mode: str,
        eff_compute_adjoint: bool,
        ir_hash: str,
    ) -> SolveReceipt:
        """Execute `mode='hb'` or `mode='hb_load_pull'` returning a standard `SolveReceipt`."""
        from rfauto_helm.signoff.thermal_noise import compute_twiss_bosma_noise_correlation
        from rfauto_helm.solver.piecewise_hb import (
            compute_hb_conversion_matrix,
            compute_hb_cyclostationary_noise,
            extract_phd_x_parameters,
            run_hb_case,
            run_hb_load_pull,
        )

        hb_case = str(spec.get("case", "hemt_pa_match"))
        hb_spec = spec.get("hb_spec")
        f0_hz = spec.get("f0_hz")
        if f0_hz is None and spec.get("f0_ghz") is not None:
            f0_hz = float(spec["f0_ghz"]) * 1.0e9
        n_harm = spec.get("n_harmonics")
        pin_dbm = spec.get("pin_dbm")
        tol_rel = float(spec.get("tol_rel", 1.0e-11))
        em_snp = spec.get("em_snp")
        z_bb_ohm = spec.get("z_bb_ohm")
        two_tone_df = spec.get("two_tone_df_hz")

        artifacts: dict[str, Any] = {}
        conv: dict[str, Any] = {"mode": mode, "case": hb_case}
        warnings: list[str] = []

        if mode == "hb_oscillator":
            raise ValueError(
                "Autonomous oscillator harmonic balance has no passive linear SParamData "
                "(refusing to emit a fake all-zero 1x1 S-matrix). Call "
                "`rfauto_helm.solver.piecewise_hb.solve_autonomous_oscillator_hb(...)` or "
                "`rfauto-helm solve-hb --autonomous --json` directly."
            )

        if mode == "hb_load_pull":
            lp_out = run_hb_load_pull(
                hb_case,
                spec=hb_spec,
                f0_hz=float(f0_hz) if f0_hz is not None else None,
                n_harmonics=int(n_harm) if n_harm is not None else None,
                pin_dbm=float(pin_dbm) if pin_dbm is not None else None,
                pull_mode=str(spec.get("pull_mode", "load")),
                gamma_max=float(spec.get("gamma_max", 0.85)),
                n_rings=int(spec.get("n_rings", 3)),
                n_angles=int(spec.get("n_angles", 8)),
                gammas=spec.get("gammas"),
                two_tone_df_hz=float(two_tone_df) if two_tone_df is not None else None,
                z_bb_ohm=float(z_bb_ohm) if z_bb_ohm is not None else None,
                tol_rel=tol_rel,
                em_snp=em_snp,
            )
            freqs_hz = np.asarray(lp_out["freqs_hz"], dtype=np.float64)
            s_nom = lp_out.get("s_em_nominal")
            if s_nom is None:
                raise ValueError(
                    f"HB load-pull case {hb_case!r} returned no nominal EM S-parameters "
                    "(refusing to emit a fake all-zero 1x1 SParamData)."
                )
            z0 = float(lp_out.get("z0_ohm", 50.0))
            artifacts["load_pull_receipt"] = lp_out["load_pull_receipt"]
            artifacts["hb_receipt"] = {
                "schema_version": "1.0",
                "case": hb_case,
                "mode": "hb_load_pull",
                "n_points": int(lp_out["n_points"]),
                "all_converged": bool(lp_out["all_converged"]),
                "opt_pae": lp_out["opt_pae"],
                "opt_pout": lp_out["opt_pout"],
            }
            conv["converged"] = bool(lp_out["all_converged"])
            conv["max_rel_residual"] = float(lp_out["max_rel_residual"])
            conv["load_pull"] = {
                "n_points": int(lp_out["n_points"]),
                "n_converged": int(lp_out["n_converged"]),
                "opt_pae": lp_out["opt_pae"],
                "opt_pout": lp_out["opt_pout"],
            }
            if (
                coerce_bool(spec.get("compute_noise", False), field="compute_noise")
                and s_nom.shape[1] == s_nom.shape[2]
            ):
                tb = compute_twiss_bosma_noise_correlation(
                    freqs_hz, s_nom, t0_k=float(spec.get("temp_k", 290.0))
                )
                artifacts["hb_noise"] = {
                    "mode": tb["mode"],
                    "t0_k": tb["t0_k"],
                    "noise_temp_k_diag": tb["noise_temp_k_diag"],
                }
            sparam = SParamData(
                freqs_hz=freqs_hz,
                s_matrix=np.asarray(s_nom, dtype=np.complex128),
                port_z=np.full(int(s_nom.shape[1]), z0, dtype=np.float64),
                source=f"{self.name}:{self.version}:hb_load_pull:{hb_case}",
            )
            return SolveReceipt(
                engine_identity=EngineIdentity(
                    name=self.name,
                    version=self.version,
                    engine="piecewise_hb_load_pull",
                    backends=tuple(_probe_backends()),
                ),
                ir_hash=ir_hash,
                s_params=sparam,
                convergence=conv,
                artifacts=artifacts,
                warnings=warnings,
            )

        em_s_raw = spec.get("em_s_params")
        if em_s_raw is not None and hasattr(em_s_raw, "freqs_hz") and hasattr(em_s_raw, "s_matrix"):
            em_s_raw = (
                np.asarray(em_s_raw.freqs_hz, dtype=np.float64),
                np.asarray(em_s_raw.s_matrix, dtype=np.complex128),
            )
        hb_out = run_hb_case(
            hb_case,
            spec=hb_spec,
            f0_hz=float(f0_hz) if f0_hz is not None else None,
            n_harmonics=int(n_harm) if n_harm is not None else None,
            pin_dbm=float(pin_dbm) if pin_dbm is not None else None,
            pin_sweep=spec.get("pin_sweep"),
            two_tone_df_hz=float(two_tone_df) if two_tone_df is not None else None,
            z_bb_ohm=float(z_bb_ohm) if z_bb_ohm is not None else None,
            compute_adjoint=eff_compute_adjoint,
            tol_rel=tol_rel,
            em_snp=em_snp,
            em_s_params=em_s_raw,
            em_adjoint_dS_dp=spec.get("em_adjoint_dS_dp"),
            em_z0_ohm=float(spec.get("em_z0_ohm", 50.0)),
        )
        res_hb = hb_out["result"]
        freqs_hz = np.asarray(hb_out["freqs_hz"], dtype=np.float64)
        s_nom = hb_out.get("s_em_nominal")
        if s_nom is None:
            raise ValueError(
                f"HB case {hb_case!r} returned no nominal EM S-parameters "
                "(refusing to emit a fake all-zero 1x1 SParamData)."
            )
        z0 = float(hb_out.get("z0_ohm", 50.0))

        artifacts["hb_receipt"] = hb_out["hb_receipt"]
        artifacts["layout_adjoint_gradients"] = hb_out["layout_adjoint_gradients"]
        conv["converged"] = bool(hb_out["converged"])
        conv["rel_residual"] = float(hb_out["rel_residual"])
        conv["newton_iters"] = int(hb_out["newton_iters"])
        conv["metrics"] = hb_out["metrics"]
        if hb_out.get("layout_adjoint_gradients"):
            conv["layout_adjoint_gradients"] = hb_out["layout_adjoint_gradients"]

        if coerce_bool(spec.get("compute_xparams", False), field="compute_xparams"):
            xp = extract_phd_x_parameters(res_hb, z0_ohm=z0)
            artifacts["xparam_nonlinear"] = xp.to_dict()
            conv["xparam_nonlinear"] = {
                "model_kind": "phd_x_parameters",
                "n_ports": int(xp.x_fb.shape[0]),
                "max_harmonic": int(xp.x_fb.shape[1] - 1),
            }

        if coerce_bool(spec.get("compute_noise", False), field="compute_noise"):
            noise_res = compute_hb_cyclostationary_noise(
                hb_out,
                f_ss_hz=spec.get("f_ss_hz"),
                temp_k=float(spec.get("temp_k", 290.0)),
                target_port=spec.get("target_port"),
                target_sideband=int(spec.get("target_sideband", 0)),
                input_port=int(spec.get("input_port", 0)),
                input_sideband=int(spec.get("input_sideband", 0)),
                flicker_kf=float(spec.get("flicker_kf", 0.0)),
                flicker_af=float(spec.get("flicker_af", 1.0)),
            )
            artifacts["hb_noise"] = noise_res
            conv["hb_noise"] = {
                "nf_ssb_db": noise_res["nf_ssb_db"],
                "nf_dsb_db": noise_res["nf_dsb_db"],
                "conversion_gain_db": noise_res["conversion_gain_db"],
            }

        if coerce_bool(spec.get("compute_ndf", False), field="compute_ndf"):
            f_ss_ndf = np.asarray(
                spec.get("f_ss_hz", np.linspace(0.1 * hb_out["f0_hz"], 1.5 * hb_out["f0_hz"], 9)),
                dtype=np.float64,
            )
            n_h_ndf = int(hb_out["n_harmonics"])
            n_sb_ndf = 2 * n_h_ndf + 1
            n_ext_ndf = int(res_hb.v_ext.shape[1])
            y_ss_ndf = np.zeros(
                (f_ss_ndf.size * n_sb_ndf, n_ext_ndf, n_ext_ndf), dtype=np.complex128
            )
            for idx in range(y_ss_ndf.shape[0]):
                y_ss_ndf[idx] = np.eye(n_ext_ndf, dtype=np.complex128) / z0
            dk_ndf = str(hb_out.get("device_kind", "angelov_hemt"))
            if dk_ndf.startswith("multi_device"):
                ndf_out = compute_hb_conversion_matrix(
                    hb_out["f0_hz"],
                    n_h_ndf,
                    res_hb.x_vec,
                    f_ss_ndf,
                    y_ss_ndf,
                    n_ext_ports=n_ext_ndf,
                    devices=hb_out.get("devices"),
                )
            else:
                ndf_out = compute_hb_conversion_matrix(
                    hb_out["f0_hz"],
                    n_h_ndf,
                    res_hb.x_vec,
                    f_ss_ndf,
                    y_ss_ndf,
                    device_kind="angelov_hemt" if dk_ndf.startswith("osdi") else dk_ndf,
                    n_ext_ports=n_ext_ndf,
                )
            ndf_payload = {
                "freqs_hz": ndf_out["freqs_hz"].tolist(),
                "ndf": [[float(z.real), float(z.imag)] for z in ndf_out["ndf"]],
            }
            artifacts["ndf"] = ndf_payload
            conv["ndf"] = {"n_freqs": int(f_ss_ndf.size)}

        sparam = SParamData(
            freqs_hz=freqs_hz,
            s_matrix=np.asarray(s_nom, dtype=np.complex128),
            port_z=np.full(int(s_nom.shape[1]), z0, dtype=np.float64),
            source=f"{self.name}:{self.version}:hb:{hb_case}",
        )
        return SolveReceipt(
            engine_identity=EngineIdentity(
                name=self.name,
                version=self.version,
                engine="piecewise_hb",
                backends=tuple(_probe_backends()),
            ),
            ir_hash=ir_hash,
            s_params=sparam,
            convergence=conv,
            artifacts=artifacts,
            warnings=warnings,
        )

    def _solve_archetype_or_layout_ir(
        self,
        spec: Mapping[str, Any],
        *,
        eff_compute_adjoint: bool,
        progress_cb: Callable[[Mapping[str, Any]], Any] | None,
        cancel_token: Any | None,
        ir_hash: str,
    ) -> SolveReceipt:
        """Solve a neutral SI RF archetype dict or `LayoutDesignIR` / neutral layout dict."""
        import time as _time

        t_plugin_0 = _time.perf_counter()
        from rfauto_helm.config import SolverConfig
        from rfauto_helm.fem.rf_mesher import audit_tet_mesh_quality, build_rf_system_from_spec
        from rfauto_helm.io.layout_ir import build_layout_3d_system
        from rfauto_helm.solver.sweep_engine import (
            run_frequency_sweep,
            run_unified_frequency_sweep,
        )

        freqs_hz = np.asarray(spec["freqs_hz"], dtype=np.float64)
        if freqs_hz.ndim != 1 or freqs_hz.size == 0:
            raise ValueError("freqs_hz must be a non-empty 1D array")
        f_lo = float(np.min(freqs_hz))
        f_hi = float(np.max(freqs_hz))
        mode_freq = float(spec.get("mode_freq_hz", 0.5 * (f_lo + f_hi)))
        port_range = (f_lo, f_hi) if f_hi > f_lo else None

        arch_raw = spec.get("archetype")
        arch_supported = {
            "coax_ogrid",
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "patch_antenna",
            "rect_patch_antenna",
        }
        want_curved = coerce_bool(spec.get("curved_p2", False), field="curved_p2")
        target_geom_obj: Any = None
        t_load_0 = _time.perf_counter()
        if isinstance(arch_raw, str) and arch_raw in arch_supported:
            geom_obj, max_er, label = _build_archetype_spec_from_mapping(arch_raw, spec, mode_freq)
            target_geom_obj = geom_obj
            sys_em, mesh = build_rf_system_from_spec(
                geom_obj,
                mode_freq_hz=mode_freq,
                port_freq_range_hz=port_range,
                curved_p2=want_curved,
            )
        else:
            ir, max_er, cu_um = _build_layout_ir_from_mapping(spec)
            target_geom_obj = ir
            label = f"layout_ir:{ir.name}"
            sys_em, mesh = build_layout_3d_system(
                ir,
                copper_thickness_um=cu_um,
                nx=int(spec["nx"]) if spec.get("nx") is not None else None,
                nz=int(spec["nz"]) if spec.get("nz") is not None else None,
                ny_per_layer=int(spec.get("ny_per_layer", 1)),
                mode_freq_hz=mode_freq,
                port_freq_range_hz=port_range,
                sibc_sigma=spec.get("sibc_sigma"),
                huray_radius_m=float(spec.get("huray_radius_m", 0.0)),
                z_ref_ohm=spec.get("z_ref_ohm"),
                edge_grading=coerce_bool(spec.get("edge_grading", True), field="edge_grading"),
                auto_air_cushion=coerce_bool(
                    spec.get("auto_air_cushion", True), field="auto_air_cushion"
                ),
                hybrid_hp=coerce_bool(spec.get("hybrid_hp", False), field="hybrid_hp"),
                curved_p2=want_curved,
            )
        t_load_s = _time.perf_counter() - t_load_0

        qa = audit_tet_mesh_quality(mesh, f_max_hz=f_hi, max_eps_r=max_er)
        geom_spec = dict(mesh.get("geometry_spec", {}))

        cfg = spec.get("config") or SolverConfig(
            deterministic=coerce_bool(spec.get("deterministic", False), field="deterministic")
        )
        tau_abs_per_freq: np.ndarray | None = None
        loaded_mask: dict[str, Any] | None = None
        hints_meta: dict[str, Any] | None = None
        seed_anchor_indices: list[int] | None = None
        if spec.get("contract_mask") is not None:
            from rfauto_helm.solver.contract_mask import compute_band_tau_abs, load_contract_mask

            loaded_mask = load_contract_mask(spec["contract_mask"])
            tau_abs_per_freq = compute_band_tau_abs(
                freqs_hz, loaded_mask, default_tau_abs=cfg.gate.tau_abs
            )
        if spec.get("solver_hints") is not None:
            from rfauto_helm.solver.contract_mask import apply_solver_hints

            seed_anchor_indices, cfg, hints_meta = apply_solver_hints(
                spec["solver_hints"], freqs_hz, cfg
            )

        want_ff = coerce_bool(spec.get("compute_farfield", False), field="compute_farfield")
        captured_fields: dict[str, np.ndarray] = {}
        if getattr(sys_em, "has_febi", False):
            receipt, acc_arch = run_unified_frequency_sweep(
                "febi",
                freqs_hz,
                sys_em,
                config=cfg,
                source=str(spec.get("source", f"{self.name}:{self.version}:{label}")),
                ir_hash=ir_hash,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
            )
        else:
            receipt, acc_arch = run_frequency_sweep(
                freqs_hz,
                sys_em.assemble,
                sys_em.B,
                excited_ports=spec.get("excited_ports"),
                port_z=sys_em.port_z_refs,
                config=cfg,
                semi_affine_components=sys_em.semi_affine_components,
                coeff_fn=sys_em.coeff_fn,
                tau_abs_per_freq=tau_abs_per_freq,
                s_postprocess_fn=sys_em.s_postprocess,
                s_error_scale_fn=sys_em.s_error_scale,
                source=str(spec.get("source", f"{self.name}:{self.version}:{label}")),
                ir_hash=ir_hash,
                progress_cb=progress_cb,
                cancel_token=cancel_token,
                seed_anchor_indices=seed_anchor_indices,
                capture_fields=want_ff,
                captured_fields_out=captured_fields if want_ff else None,
            )

        new_artifacts = dict(receipt.artifacts)
        new_conv = dict(receipt.convergence)
        new_warnings = list(receipt.warnings)
        new_artifacts["mesh_quality"] = qa
        new_artifacts["geometry_spec"] = geom_spec
        new_conv["mesh_quality"] = qa
        hybrid_stats = mesh.get("hybrid_hp_stats")
        if hybrid_stats is not None:
            new_conv["hybrid_hp"] = hybrid_stats
        curved_stats = mesh.get("curved_p2_stats")
        if curved_stats is not None:
            new_conv["curved_p2"] = curved_stats
        new_conv["t_load_s"] = float(t_load_s)
        new_conv["t_sweep_only_s"] = float(acc_arch.t_total_e2e_s)
        t_adj_s = 0.0
        t_ff_s = 0.0
        if loaded_mask is not None:
            from rfauto_helm.solver.contract_mask import evaluate_fsi_early_kill

            new_conv["contract_mask_applied"] = True
            new_conv["fsi_early_kill"] = evaluate_fsi_early_kill(
                freqs_hz, receipt.s_params.s_matrix, loaded_mask
            )
        if hints_meta is not None:
            new_conv["solver_hints_applied"] = hints_meta
        if eff_compute_adjoint:
            if getattr(sys_em, "has_febi", False):
                new_conv["adjoint"] = {
                    "mode": "use_harmonic_ale_session",
                    "supported": False,
                    "case": label,
                }
                new_warnings.append(
                    f"Direct compute_adjoint on FE-BI plugin {label!r} is not supported; "
                    "use enclosure_kind='abc' or 'pec'."
                )
            else:
                t_adj_0 = _time.perf_counter()
                from rfauto_helm.fem.harmonic_ale import (
                    HarmonicALEMorpher,
                    ParametricMorphSession,
                    resolve_3d_adjoint_modes,
                )

                verts = sys_em.vertices
                tets = sys_em.tets
                tri_tags_arr = np.asarray(mesh.get("tri_tags", []), dtype=np.int64)
                lp_tags = (
                    sorted(
                        {
                            int(t)
                            for t in tri_tags_arr[(tri_tags_arr >= 100) & (tri_tags_arr < 200)]
                        }
                    )
                    if tri_tags_arr.size > 0
                    else []
                )
                rigid_tags = [10, 11, 12, 14, 16, *lp_tags]
                rigid_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, rigid_tags)
                mode_specs_in = spec.get("adjoint_modes")
                resolved_modes = resolve_3d_adjoint_modes(
                    target_geom_obj, mesh, verts, rigid_mask, mode_specs=mode_specs_in
                )
                if resolved_modes:
                    morpher = HarmonicALEMorpher(
                        verts, tets, rigid_mask=rigid_mask, min_det_ratio=0.25
                    )
                    reg_names: list[str] = []
                    for m_name, d_mask, d_disp, e_lock in resolved_modes:
                        morpher.add_mode(
                            m_name,
                            d_mask,
                            d_disp,
                            extra_rigid_mask=e_lock if bool(np.any(e_lock)) else None,
                            strict_rigid=False,
                        )
                        reg_names.append(m_name)
                    max_eval_raw = spec.get("adjoint_max_eval_freqs")
                    max_eval_f = int(max_eval_raw) if max_eval_raw is not None else 5
                    max_eval_f = max(1, max_eval_f)
                    idx_adj = (
                        np.arange(freqs_hz.size, dtype=np.int64)
                        if freqs_hz.size <= max_eval_f
                        else np.linspace(0, freqs_hz.size - 1, max_eval_f, dtype=np.int64)
                    )
                    f_adj = freqs_hz[idx_adj]
                    obj_grad_s = spec.get("objective_grad_s", "s11_l2")
                    with ParametricMorphSession(sys_em, morpher, backend="faer_sparse") as sess:
                        ev = sess.evaluate(
                            f_adj,
                            {mn: 0.0 for mn in reg_names},
                            compute_gradients=True,
                            objective_grad_s=obj_grad_s,
                        )
                    dS_full: dict[str, np.ndarray] = {}
                    for pname, arr_sub in ev.dS_dtheta.items():
                        if f_adj.size == freqs_hz.size:
                            dS_full[pname] = arr_sub
                        else:
                            full_a = np.zeros(
                                (freqs_hz.size, sys_em.n_ports, sys_em.n_ports),
                                dtype=np.complex128,
                            )
                            for p_i in range(sys_em.n_ports):
                                for p_j in range(sys_em.n_ports):
                                    full_a[:, p_i, p_j] = np.interp(
                                        freqs_hz, f_adj, arr_sub[:, p_i, p_j].real
                                    ) + 1j * np.interp(
                                        freqs_hz, f_adj, arr_sub[:, p_i, p_j].imag
                                    )
                            dS_full[pname] = full_a
                    new_artifacts["gradients"] = ev.scalar_grads
                    new_artifacts["adjoint_dS_dp"] = dS_full
                    new_conv["adjoint"] = {
                        "mode": "harmonic_ale_exact_p2_adjoint",
                        "supported": True,
                        "case": label,
                        "params": reg_names,
                        "scalar_grads": ev.scalar_grads,
                        "objective_grad_s": obj_grad_s if isinstance(obj_grad_s, str) else "custom",
                        "symbolic_reuses": int(ev.accounting.get("symbolic_reuses", 0)),
                        "n_eval_freqs": int(f_adj.size),
                    }
                else:
                    new_conv["adjoint"] = {
                        "mode": "use_harmonic_ale_session",
                        "supported": False,
                        "case": label,
                    }
                    new_warnings.append(
                        f"No movable interior vertices available for 3D adjoint on {label!r}."
                    )
                t_adj_s = float(_time.perf_counter() - t_adj_0)
                new_conv["t_adjoint_s"] = t_adj_s

        if want_ff:
            h_tris = mesh.get("huygens_tris")
            if h_tris is None or int(np.asarray(h_tris).shape[0]) == 0:
                new_warnings.append(
                    f"compute_farfield requested on {label!r} without open Huygens box surface."
                )
            else:
                import math as _math

                from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
                from rfauto_helm.radiation.huygens_ntff_3d import MU0 as _FF_MU0
                from rfauto_helm.radiation.huygens_ntff_3d import (
                    compute_antenna_farfield_metrics,
                    extract_huygens_currents_p2,
                    rotate_y_up_to_z_up,
                )

                t_ff_0 = _time.perf_counter()
                s11 = receipt.s_params.s_matrix[:, 0, 0]
                idx_res = int(np.argmin(np.abs(s11)))
                f_res = float(freqs_hz[idx_res])
                if "fields" in captured_fields:
                    x_free = np.asarray(
                        captured_fields["fields"][idx_res, :, 0], dtype=np.complex128
                    )
                elif getattr(sys_em, "has_febi", False):
                    x_sol_fb, _, _ = sys_em.solve_febi_at_freq(f_res)
                    x_free = np.asarray(x_sol_fb[:, 0], dtype=np.complex128)
                else:
                    bk_ff = FaerSparseBackend()
                    bk_ff.factorize(
                        sys_em.assemble(f_res),
                        is_complex_symmetric=True,
                        precision="complex128",
                    )
                    x_free = np.asarray(bk_ff.solve(sys_em.B[:, 0]), dtype=np.complex128)
                    bk_ff.close()
                sol_full = sys_em.expand_full_field(x_free)
                pos, nrm, wts, e_t, h_t = extract_huygens_currents_p2(
                    sys_em.vertices,
                    sys_em.tets,
                    sys_em.elem_dofs,
                    sys_em.elem_signs,
                    sys_em.inv_mu_diag,
                    sol_full,
                    np.asarray(h_tris, dtype=np.int64),
                    f_res,
                    quadrature_order=7,
                    outward_center=mesh.get("huygens_box_center"),
                )
                if mesh.get("huygens_up_axis") == "y":
                    pos, nrm, e_t, h_t = rotate_y_up_to_z_up(pos, nrm, e_t, h_t)
                omega_res = 2.0 * _math.pi * f_res
                k0_res = omega_res / 299792458.0
                a_port_x = np.zeros_like(x_free)
                if getattr(sys_em, "_has_lumped_ports", False) and sys_em.M_ports is not None:
                    a_port_x = a_port_x + (1j * k0_res) * (sys_em.M_ports @ x_free)
                if (
                    getattr(sys_em, "P_groups", None)
                    and not getattr(sys_em, "affine_pod_ports", False)
                ):
                    betas_res = sys_em._port_betas_at(f_res)
                    for grp, pmat in zip(
                        sys_em.port_group_indices, sys_em.P_groups, strict=True
                    ):
                        a_port_x = a_port_x + (1j * complex(betas_res[grp[0]])) * (pmat @ x_free)
                p_acc_raw = float(
                    np.imag(np.sum(np.conj(x_free) * (sys_em.B[:, 0] - a_port_x)))
                ) / (2.0 * omega_res * _FF_MU0)
                p_acc_w = p_acc_raw if p_acc_raw > 1e-30 else None
                ff_payload = compute_antenna_farfield_metrics(
                    pos,
                    nrm,
                    wts,
                    e_t,
                    h_t,
                    f_res,
                    s11_complex=complex(s11[idx_res]),
                    accepted_power_w=p_acc_w,
                    n_theta_cut=91,
                )
                new_artifacts["farfield"] = ff_payload
                new_conv["farfield"] = {
                    "freq_hz": ff_payload["freq_hz"],
                    "s11_min_db": ff_payload["s11_min_db"],
                    "max_directivity_dbi": ff_payload["max_directivity_dbi"],
                    "gain_dbi": ff_payload["gain_dbi"],
                    "realized_gain_dbi": ff_payload["realized_gain_dbi"],
                    "rad_efficiency": ff_payload["rad_efficiency"],
                    "front_to_back_db": ff_payload["front_to_back_db"],
                }
                t_ff_s = float(_time.perf_counter() - t_ff_0)
                new_conv["t_farfield_s"] = t_ff_s

        cma_n_modes = int(spec.get("cma_modes", 0) or 0)
        if cma_n_modes > 0:
            from rfauto_helm.radiation.cma_rwg import (
                extract_cma_conductor_surface_from_mesh,
                run_rwg_cma_sweep,
            )

            cma_tags_raw = spec.get("cma_tags")
            cma_tags = [int(t) for t in cma_tags_raw] if cma_tags_raw else None
            cma_v, cma_t, cma_surf_meta = extract_cma_conductor_surface_from_mesh(
                mesh, surface_tags=cma_tags
            )
            cma_res = run_rwg_cma_sweep(
                cma_v,
                cma_t,
                freqs_hz,
                n_modes=cma_n_modes,
                compute_farfield=coerce_bool(
                    spec.get("cma_farfield", True), field="cma_farfield"
                ),
            )
            cma_res["surface_selection"] = cma_surf_meta
            new_artifacts["cma_report"] = cma_res
            new_conv["cma"] = {
                "n_modes": int(cma_res["n_modes"]),
                "resonant_freq_hz": cma_res["resonant_freq_hz"],
                "power_orthogonality_max_err": float(cma_res["power_orthogonality_max_err"]),
                "farfield_orthogonality_max_err": float(cma_res["farfield_orthogonality_max_err"]),
            }

        new_conv["t_total_e2e_s"] = max(
            _time.perf_counter() - t_plugin_0,
            float(t_load_s) + float(acc_arch.t_total_e2e_s) + t_adj_s + t_ff_s,
        )

        return SolveReceipt(
            engine_identity=receipt.engine_identity,
            ir_hash=receipt.ir_hash,
            s_params=receipt.s_params,
            measured_mask=receipt.measured_mask,
            convergence=new_conv,
            artifacts=new_artifacts,
            warnings=new_warnings,
        )


def _extract_dielectric_er_tand(
    spec: Mapping[str, Any], *, default_er: float = 1.0
) -> tuple[float, float]:
    """Extract primary dielectric `(eps_r, tan_delta)` from neutral SI `layers` or top-level."""
    layers = spec.get("layers")
    if isinstance(layers, list):
        for ly in layers:
            if not isinstance(ly, Mapping):
                continue
            kind = str(ly.get("kind", ly.get("role", ly.get("type", "")))).lower()
            name = str(ly.get("name", "")).lower()
            if kind in {"conductor", "metal", "pec", "copper"}:
                continue
            if (
                any(tok in name for tok in ("metal", "copper", "cu_", "_cu", "gnd", "ground"))
                and "er" not in ly
                and "eps_r" not in ly
            ):
                continue
            er_raw = ly.get("eps_r", ly.get("er"))
            if er_raw is not None and float(er_raw) > 1.05:
                td_raw = ly.get("tan_delta", ly.get("tan_d", 0.0))
                return float(er_raw), float(td_raw)
    er = float(spec.get("eps_r", spec.get("er", default_er)))
    td = float(spec.get("tan_delta", spec.get("tan_d", 0.0)))
    return er, td


def _get_si_m(
    spec: Mapping[str, Any],
    meta: Mapping[str, Any],
    direct_keys: tuple[str, ...],
    um_keys: tuple[str, ...],
    default: float,
) -> float:
    for k in direct_keys:
        if k in spec and spec[k] is not None:
            return float(spec[k])
        if k in meta and meta[k] is not None:
            return float(meta[k])
    for k in um_keys:
        if k in spec and spec[k] is not None:
            return float(spec[k]) * 1e-6
        if k in meta and meta[k] is not None:
            return float(meta[k]) * 1e-6
    return float(default)


def _parse_optional_z_ref_ohm(
    spec: Mapping[str, Any], default: float | None = None
) -> float | None:
    if "z_ref_ohm" not in spec:
        return default
    raw = spec["z_ref_ohm"]
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() == "modal":
        return None
    val = float(raw)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"z_ref_ohm must be finite and positive (or 'modal'/None), got {raw!r}")
    return val


def _build_archetype_spec_from_mapping(
    arch: str, spec: Mapping[str, Any], mode_freq_hz: float
) -> tuple[Any, float, str]:
    """Build a canonical `rf_geometry` spec from a neutral SI mapping."""
    from rfauto_helm.fem.mesh_gold_ref import design_rect_patch_cavity
    from rfauto_helm.fem.rf_geometry import (
        CoaxOGridSpec,
        MultilayerMicrostripSpec,
        RectPatchAntennaSpec,
        RectWaveguideIrisSpec,
    )

    meta_raw = spec.get("metadata")
    meta: Mapping[str, Any] = meta_raw if isinstance(meta_raw, Mapping) else {}

    if arch == "coax_ogrid":
        er, td = _extract_dielectric_er_tand(spec, default_er=2.1)
        r_in = _get_si_m(spec, meta, ("r_inner_m",), ("r_inner_um",), 0.0005)
        r_out = _get_si_m(spec, meta, ("r_outer_m",), ("r_outer_um",), 0.001675)
        length = _get_si_m(spec, meta, ("length_m", "z_span_m"), ("length_um",), 0.010)
        sp_cx = CoaxOGridSpec(
            r_inner_m=r_in,
            r_outer_m=max(r_out, r_in * 1.1),
            length_m=max(length, 1e-4),
            eps_r=er,
            tan_delta=td,
            n_radial=int(spec.get("n_radial", 3)),
            n_theta_per_quad=int(spec.get("n_theta_per_quad", 4)),
            n_z=int(spec.get("n_z", 4)),
            z_ref_ohm=_parse_optional_z_ref_ohm(spec),
            name=str(spec.get("name", "coax_ogrid")),
        )
        return sp_cx, er, "coax_ogrid"

    if arch == "rect_waveguide_iris":
        er, td = _extract_dielectric_er_tand(spec, default_er=1.0)
        a_m = _get_si_m(spec, meta, ("a_m", "x_span_m"), ("a_um",), 0.02286)
        b_m = _get_si_m(spec, meta, ("b_m", "y_span_m"), ("b_um",), 0.01016)
        length = _get_si_m(spec, meta, ("length_m", "z_span_m"), ("length_um",), 0.030)
        iris_pos_raw = spec.get("iris_positions_z_m", ())
        iris_pos = (
            tuple(float(z) for z in iris_pos_raw)
            if isinstance(iris_pos_raw, (list, tuple))
            else ()
        )
        sp_wg = RectWaveguideIrisSpec(
            a_m=a_m,
            b_m=b_m,
            length_m=length,
            eps_r=er,
            tan_delta=td,
            iris_positions_z_m=iris_pos,
            iris_gap_m=float(spec.get("iris_gap_m", spec.get("iris_aperture_m", 0.5 * a_m))),
            nx=int(spec.get("nx", 4)),
            ny=int(spec.get("ny", 2)),
            nz=int(spec.get("nz", 6)),
            name=str(spec.get("name", "rect_waveguide_iris")),
        )
        return sp_wg, er, "rect_waveguide_iris"

    if arch == "multilayer_microstrip":
        er, td = _extract_dielectric_er_tand(spec, default_er=3.66)
        w_tr = _get_si_m(spec, meta, ("w_trace_m", "w_m"), ("w_trace_um", "w_um"), 0.001113)
        sub_h = _get_si_m(spec, meta, ("sub_h_m", "h_m"), ("sub_h_um", "h_um"), 0.000508)
        length = _get_si_m(spec, meta, ("length_m", "z_span_m"), ("length_um",), 0.012)
        t_cu = _get_si_m(spec, meta, ("copper_thickness_m",), ("copper_thickness_um",), 17.0e-6)
        sp_ms = MultilayerMicrostripSpec(
            w_trace_m=w_tr,
            sub_h_m=sub_h,
            length_m=length,
            copper_thickness_m=t_cu,
            eps_r_sub=er,
            tan_delta_sub=td,
            nx_side=int(spec.get("nx_side", 2)),
            nx_trace=int(spec.get("nx_trace", 3)),
            ny_sub=int(spec.get("ny_sub", 1)),
            ny_air_top=int(spec.get("ny_air_top", 2)),
            nz=int(spec.get("nz", 5)),
            z_ref_ohm=_parse_optional_z_ref_ohm(spec),
            name=str(spec.get("name", "multilayer_microstrip")),
        )
        return sp_ms, er, "multilayer_microstrip"

    # patch_antenna / rect_patch_antenna
    er, td = _extract_dielectric_er_tand(spec, default_er=3.48)
    sub_h = _get_si_m(spec, meta, ("sub_h_m", "h_m"), ("sub_h_um", "h_um"), 0.000762)
    des = design_rect_patch_cavity(
        max(mode_freq_hz, 1.0e8), eps_r=er, sub_height_m=sub_h, z_target_ohm=50.0
    )
    p_len = _get_si_m(
        spec, meta, ("patch_length_m", "L_m"), ("patch_length_um", "L_um"), des.patch_length_m
    )
    p_wid = _get_si_m(
        spec, meta, ("patch_width_m", "W_m"), ("patch_width_um", "W_um"), des.patch_width_m
    )
    feed_inset = _get_si_m(
        spec,
        meta,
        ("feed_inset_from_edge_m",),
        ("feed_inset_from_edge_um",),
        0.28 * p_len,
    )
    sp_pa = RectPatchAntennaSpec(
        patch_length_m=p_len,
        patch_width_m=p_wid,
        sub_h_m=sub_h,
        eps_r=er,
        tan_delta=td,
        sub_margin_m=float(spec.get("sub_margin_m", 0.004)),
        air_margin_xy_m=float(spec.get("air_margin_xy_m", 0.007)),
        air_top_m=float(spec.get("air_top_m", 0.0085)),
        air_bot_m=float(spec.get("air_bot_m", 0.0035)),
        feed_inset_from_edge_m=feed_inset,
        feed_width_m=float(spec.get("feed_width_m", 0.0008)),
        n_patch_x=int(spec.get("n_patch_x", 4)),
        n_patch_y=int(spec.get("n_patch_y", 4)),
        n_sub_z=int(spec.get("n_sub_z", 1)),
        n_air_xy=int(spec.get("n_air_xy", 2)),
        n_air_top=int(spec.get("n_air_top", 2)),
        n_air_bot=int(spec.get("n_air_bot", 1)),
        name=str(spec.get("name", "patch_antenna")),
    )
    return sp_pa, er, "patch_antenna"


def _build_layout_ir_from_mapping(spec: Mapping[str, Any]) -> tuple[Any, float, float]:
    """Accept `LayoutDesignIR` or translate a neutral SI layout dict into `LayoutDesignIR`."""
    from rfauto_helm.io.layout_ir import (
        AutoPortSpec,
        CircularAntipad,
        DielectricCutout,
        KeepoutPoly,
        LayoutDesignIR,
        LumpedElement,
        StackupLayer,
        TracePoly,
        TraceRect,
        TraceSegmentRef,
        ViaCyl,
    )

    cu_um = float(spec.get("copper_thickness_um", float(spec.get("copper_thickness_m", 0.0)) * 1e6))
    raw_ir = spec.get("layout_ir")
    if isinstance(raw_ir, LayoutDesignIR):
        max_er = max((float(ly.eps_r) for ly in raw_ir.layers), default=1.0)
        return raw_ir, max_er, cu_um

    raw: Mapping[str, Any] = raw_ir if isinstance(raw_ir, Mapping) else spec
    name = str(raw.get("name", spec.get("name", "neutral_layout_ir")))

    # 1. Translate dielectric/air stackup layers (y_bot_m/y_top_m or z_bottom_m/thickness_m)
    stack_layers: list[StackupLayer] = []
    used_tags: set[int] = set()
    next_diel_tag = 2
    for idx, ly in enumerate(raw.get("layers", []), start=1):
        if not isinstance(ly, Mapping):
            continue
        kind = str(ly.get("kind", ly.get("role", ly.get("type", "")))).lower()
        lname = str(ly.get("name", f"layer_{idx}"))
        if kind in {"conductor", "metal", "pec", "copper"}:
            continue
        if any(tok in lname.lower() for tok in ("ground", "gnd", "copper", "metal")) and (
            "er" not in ly and "eps_r" not in ly
        ):
            continue
        if "y_bot_m" in ly and "y_top_m" in ly:
            yb = float(ly["y_bot_m"])
            yt = float(ly["y_top_m"])
        else:
            yb = float(ly.get("y_bottom_m", ly.get("z_bottom_m", 0.0)))
            if "y_top_m" in ly:
                yt = float(ly["y_top_m"])
            elif "z_top_m" in ly:
                yt = float(ly["z_top_m"])
            else:
                yt = yb + float(ly.get("thickness_m", 0.0))
        if yt <= yb + 1e-12:
            continue
        er = float(ly.get("eps_r", ly.get("er", 1.0)))
        td = float(ly.get("tan_delta", ly.get("tan_d", 0.0)))
        raw_tag = ly.get("tag")
        if raw_tag is not None and int(raw_tag) not in used_tags:
            tag = int(raw_tag)
        elif er <= 1.05 and 1 not in used_tags:
            tag = 1
        else:
            while next_diel_tag in used_tags:
                next_diel_tag += 1
            tag = next_diel_tag
            next_diel_tag += 1
        used_tags.add(tag)
        stack_layers.append(
            StackupLayer(
                name=lname,
                y_bot_m=yb,
                y_top_m=yt,
                eps_r=er,
                tan_delta=td,
                tag=tag,
                dispersion_kind=(
                    str(ly["dispersion_kind"]) if ly.get("dispersion_kind") is not None else None
                ),
                dispersion_f_ref_hz=(
                    float(ly["dispersion_f_ref_hz"])
                    if ly.get("dispersion_f_ref_hz") is not None
                    else None
                ),
            )
        )

    if not stack_layers:
        stack_layers = [
            StackupLayer("substrate", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
            StackupLayer("air", 0.000508, 0.003508, eps_r=1.0, tan_delta=0.0, tag=1),
        ]
    else:
        stack_layers.sort(key=lambda s: s.y_bot_m)
        # Ensure an air layer sits above the top dielectric substrate if none was provided
        if stack_layers[-1].eps_r > 1.05:
            y_top_sub = stack_layers[-1].y_top_m
            sub_h_tot = max(y_top_sub - stack_layers[0].y_bot_m, 1e-4)
            meta_obj = raw.get("metadata")
            meta_raw: Mapping[str, Any] = meta_obj if isinstance(meta_obj, Mapping) else {}
            spec_meta_obj = spec.get("metadata")
            spec_meta: Mapping[str, Any] = (
                spec_meta_obj if isinstance(spec_meta_obj, Mapping) else {}
            )
            fam_hint = " ".join(
                [
                    name.lower(),
                    str(meta_raw.get("recipe_family", "")).lower(),
                    str(spec_meta.get("recipe_family", "")).lower(),
                ]
            )
            raw_ports = list(raw.get("ports", []))
            raw_traces = list(raw.get("traces", []))
            has_wide_patch_trace = any(
                isinstance(tr, Mapping)
                and "x_min_m" in tr
                and "x_max_m" in tr
                and "z_min_m" in tr
                and "z_max_m" in tr
                and min(
                    float(tr["x_max_m"]) - float(tr["x_min_m"]),
                    float(tr["z_max_m"]) - float(tr["z_min_m"]),
                )
                >= 10.0 * sub_h_tot
                for tr in raw_traces
            )
            is_radiating_patch = ("patch" in fam_hint) or (
                len(raw_ports) == 1 and has_wide_patch_trace
            )
            if is_radiating_patch:
                raw_freqs = spec.get("freqs_hz")
                if raw_freqs is not None and len(raw_freqs) > 0:
                    f_mid_hz = float(np.median(np.asarray(raw_freqs, dtype=np.float64)))
                else:
                    f_mid_hz = float(spec.get("mode_freq_hz", 2.4e9))
                lam_0_mid = 299_792_458.0 / max(f_mid_hz, 5.0e8)
                air_h = min(max(0.20 * lam_0_mid, 12.0 * sub_h_tot, 0.015), 0.035)
            else:
                air_h = max(8.0 * sub_h_tot, 0.004)
            air_tag = 1 if 1 not in used_tags else (max(used_tags) + 1)
            stack_layers.append(
                StackupLayer(
                    name="air",
                    y_bot_m=y_top_sub,
                    y_top_m=y_top_sub + air_h,
                    eps_r=1.0,
                    tan_delta=0.0,
                    tag=air_tag,
                )
            )

    y_lo = stack_layers[0].y_bot_m
    y_hi = stack_layers[-1].y_top_m
    default_sig_y = stack_layers[0].y_top_m

    # 2. Collect raw coordinates to compute shift to [0, x_span_m] x [0, z_span_m]
    xs_all: list[float] = []
    zs_all: list[float] = []
    for tr in raw.get("traces", []):
        if isinstance(tr, Mapping) and "x_min_m" in tr and "x_max_m" in tr:
            xs_all.extend([float(tr["x_min_m"]), float(tr["x_max_m"])])
            zs_all.extend([float(tr["z_min_m"]), float(tr["z_max_m"])])
    for tp in raw.get("trace_polys", []):
        if isinstance(tp, Mapping):
            verts = tp.get("vertices_xz_m", tp.get("vertices_m", tp.get("points_xz_m", [])))
            for pt in verts:
                xs_all.append(float(pt[0]))
                zs_all.append(float(pt[1]))
    for vv in raw.get("vias", []):
        if isinstance(vv, Mapping):
            rad = float(vv.get("radius_m", 0.0))
            xs_all.extend([float(vv["x_m"]) - rad, float(vv["x_m"]) + rad])
            zs_all.extend([float(vv["z_m"]) - rad, float(vv["z_m"]) + rad])

    if "x_min_m" in raw:
        x_off = float(raw["x_min_m"])
    elif xs_all and min(xs_all) < -1e-12:
        x_off = min(xs_all)
    else:
        x_off = 0.0

    if "z_min_m" in raw:
        z_off = float(raw["z_min_m"])
    elif zs_all and min(zs_all) < -1e-12:
        z_off = min(zs_all)
    else:
        z_off = 0.0

    if "x_span_m" in raw and float(raw["x_span_m"]) > 0.0:
        x_span = float(raw["x_span_m"])
    elif "x_max_m" in raw:
        x_span = max(float(raw["x_max_m"]) - x_off, 1e-6)
    elif xs_all:
        x_span = max(max(xs_all) - x_off, 1e-6)
    else:
        x_span = 0.010

    if "z_span_m" in raw and float(raw["z_span_m"]) > 0.0:
        z_span = float(raw["z_span_m"])
    elif "z_max_m" in raw:
        z_span = max(float(raw["z_max_m"]) - z_off, 1e-6)
    elif zs_all:
        z_span = max(max(zs_all) - z_off, 1e-6)
    else:
        z_span = 0.010

    def _is_excluded_box(
        obj: Mapping[str, Any], y_m: float, x0: float, x1: float, z0: float, z1: float
    ) -> bool:
        nm = str(obj.get("name", "")).lower()
        role = str(obj.get("role", obj.get("kind", ""))).lower()
        if role in {"ground", "ground_plane", "substrate", "dielectric", "air", "enclosure"}:
            return True
        if any(tok in nm for tok in ("groundplane", "ground_plane", "substrate", "airbox")):
            return True
        full_x = (x1 - x0) >= 0.98 * x_span
        full_z = (z1 - z0) >= 0.98 * z_span
        return bool(full_x and full_z and (abs(y_m - y_lo) <= 1e-9 or abs(y_m - y_hi) <= 1e-9))

    # 3. Translate traces, trace_polys, antipads, and cylindrical vias
    traces: list[TraceRect] = []
    for idx, tr in enumerate(raw.get("traces", [])):
        if not isinstance(tr, Mapping):
            continue
        x0 = float(tr["x_min_m"]) - x_off
        x1 = float(tr["x_max_m"]) - x_off
        z0 = float(tr["z_min_m"]) - z_off
        z1 = float(tr["z_max_m"]) - z_off
        ym = float(tr.get("y_m", tr.get("y_bottom_m", default_sig_y)))
        if _is_excluded_box(tr, ym, x0, x1, z0, z1):
            continue
        if x1 > x0 + 1e-12 and z1 > z0 + 1e-12:
            traces.append(
                TraceRect(
                    name=str(tr.get("name", f"tr_{idx}")),
                    x_min_m=x0,
                    x_max_m=x1,
                    z_min_m=z0,
                    z_max_m=z1,
                    y_m=ym,
                )
            )

    trace_polys: list[TracePoly] = []
    for idx, tp in enumerate(raw.get("trace_polys", [])):
        if not isinstance(tp, Mapping):
            continue
        raw_verts = tp.get("vertices_xz_m", tp.get("vertices_m", tp.get("points_xz_m", [])))
        verts_xz = [(float(p[0]) - x_off, float(p[1]) - z_off) for p in raw_verts]
        if len(verts_xz) < 3:
            continue
        ym = float(tp.get("y_m", tp.get("y_bottom_m", default_sig_y)))
        xs_p = [p[0] for p in verts_xz]
        zs_p = [p[1] for p in verts_xz]
        if _is_excluded_box(tp, ym, min(xs_p), max(xs_p), min(zs_p), max(zs_p)):
            continue
        cutouts_xz = [
            [(float(p[0]) - x_off, float(p[1]) - z_off) for p in hole]
            for hole in tp.get("cutouts_xz_m", [])
        ]
        trace_polys.append(
            TracePoly(
                name=str(tp.get("name", f"poly_{idx}")),
                vertices_xz_m=verts_xz,
                y_m=ym,
                cutouts_xz_m=cutouts_xz,
            )
        )

    antipads: list[CircularAntipad] = []
    for idx, ap in enumerate(raw.get("antipads", [])):
        if not isinstance(ap, Mapping):
            continue
        antipads.append(
            CircularAntipad(
                name=str(ap.get("name", f"antipad_{idx}")),
                x_m=float(ap["x_m"]) - x_off,
                z_m=float(ap["z_m"]) - z_off,
                y_m=float(ap.get("y_m", ap.get("y_bottom_m", y_lo))),
                radius_m=float(ap["radius_m"]),
                n_sides=max(int(ap.get("n_sides", 16)), 12),
            )
        )

    vias: list[ViaCyl] = []
    for idx, vv in enumerate(raw.get("vias", [])):
        if not isinstance(vv, Mapping):
            continue
        vy0 = float(vv.get("y_bot_m", vv.get("y_bottom_m", vv.get("z_bottom_m", y_lo))))
        vy1 = float(vv.get("y_top_m", vv.get("z_top_m", default_sig_y)))
        vias.append(
            ViaCyl(
                name=str(vv.get("name", f"via_{idx}")),
                x_m=float(vv["x_m"]) - x_off,
                z_m=float(vv["z_m"]) - z_off,
                y_bot_m=vy0,
                y_top_m=vy1,
                radius_m=float(vv["radius_m"]),
                n_sides=max(int(vv.get("n_sides", 16)), 12),
                net=str(vv.get("net", "")),
                backdrill_y_bot_m=(
                    float(vv["backdrill_y_bot_m"])
                    if vv.get("backdrill_y_bot_m") is not None
                    else None
                ),
                backdrill_y_top_m=(
                    float(vv["backdrill_y_top_m"])
                    if vv.get("backdrill_y_top_m") is not None
                    else None
                ),
                backdrill_radius_m=(
                    float(vv["backdrill_radius_m"])
                    if vv.get("backdrill_radius_m") is not None
                    else None
                ),
            )
        )

    keepouts: list[KeepoutPoly] = []
    for idx, ko in enumerate(raw.get("keepouts", [])):
        if not isinstance(ko, Mapping):
            continue
        raw_verts = ko.get("vertices_xz_m", ko.get("vertices_m", ko.get("points_xz_m", [])))
        verts_ko = [(float(p[0]) - x_off, float(p[1]) - z_off) for p in raw_verts]
        if len(verts_ko) >= 3:
            keepouts.append(
                KeepoutPoly(
                    name=str(ko.get("name", f"keepout_{idx}")),
                    vertices_xz_m=verts_ko,
                    y_m=float(ko.get("y_m", ko.get("y_bottom_m", default_sig_y))),
                    layer_name=str(ko.get("layer_name", "")),
                )
            )

    lumped_elements: list[LumpedElement] = []
    for idx, le in enumerate(raw.get("lumped_elements", [])):
        if not isinstance(le, Mapping):
            continue
        p1 = le.get("pad1_xz_m", [0.0, 0.0])
        p2 = le.get("pad2_xz_m", [0.0, 0.0])
        lumped_elements.append(
            LumpedElement(
                name=str(le.get("name", f"lumped_{idx}")),
                kind=str(le["kind"]),
                value_si=float(le["value_si"]),
                pad1_xz_m=(float(p1[0]) - x_off, float(p1[1]) - z_off),
                pad2_xz_m=(float(p2[0]) - x_off, float(p2[1]) - z_off),
                y_m=float(le.get("y_m", default_sig_y)),
                net1=str(le.get("net1", "")),
                net2=str(le.get("net2", "")),
                width_m=float(le.get("width_m", 0.5e-3)),
                layer_name=str(le.get("layer_name", "")),
            )
        )

    ports: list[AutoPortSpec] = []
    for idx, pt in enumerate(raw.get("ports", []), start=1):
        if not isinstance(pt, Mapping):
            continue
        s_pt = pt.get("signal_xz_m", [0.0, 0.0])
        g_pt = pt.get("ref_gnd_xz_m", [0.0, 0.0])
        ports.append(
            AutoPortSpec(
                port_id=int(pt.get("port_id", idx)),
                name=str(pt.get("name", f"P{idx}")),
                signal_net=str(pt.get("signal_net", "")),
                ref_gnd_net=str(pt.get("ref_gnd_net", "")),
                signal_xz_m=(float(s_pt[0]) - x_off, float(s_pt[1]) - z_off),
                ref_gnd_xz_m=(float(g_pt[0]) - x_off, float(g_pt[1]) - z_off),
                y_m=float(pt.get("y_m", default_sig_y)),
                z0_ohm=float(pt.get("z0_ohm", 50.0)),
                source=str(pt.get("source", "auto_connector")),
                layer_name=str(pt.get("layer_name", "")),
                width_m=(float(pt["width_m"]) if pt.get("width_m") is not None else None),
                orientation_deg=(
                    float(pt["orientation_deg"]) if pt.get("orientation_deg") is not None else None
                ),
                port_kind=str(pt.get("port_kind", "auto")),
                orientation=str(pt.get("orientation", "vertical")),
                ref_y_m=(float(pt["ref_y_m"]) if pt.get("ref_y_m") is not None else None),
            )
        )

    trace_segments: list[TraceSegmentRef] = []
    for idx, sg in enumerate(raw.get("trace_segments", [])):
        if not isinstance(sg, Mapping):
            continue
        ls = sg.get("local_start_xz_m", [0.0, 0.0])
        le_p = sg.get("local_end_xz_m", [0.0, 0.0])
        sm = sg.get("start_mm", [0.0, 0.0])
        em = sg.get("end_mm", [0.0, 0.0])
        trace_segments.append(
            TraceSegmentRef(
                seg_id=str(sg.get("seg_id", f"seg_{idx}")),
                index_in_file=int(sg.get("index_in_file", idx)),
                start_mm=(float(sm[0]), float(sm[1])),
                end_mm=(float(em[0]), float(em[1])),
                width_mm=float(sg.get("width_mm", 0.0)),
                layer_name=str(sg.get("layer_name", "")),
                net=str(sg.get("net", "")),
                local_start_xz_m=(float(ls[0]) - x_off, float(ls[1]) - z_off),
                local_end_xz_m=(float(le_p[0]) - x_off, float(le_p[1]) - z_off),
            )
        )

    comp_pads_raw = raw.get("component_pads", {})
    comp_pads: dict[str, list[dict[str, Any]]] = {}
    if isinstance(comp_pads_raw, Mapping):
        for rk, plist in comp_pads_raw.items():
            if isinstance(plist, list):
                comp_pads[str(rk)] = [dict(p) for p in plist if isinstance(p, Mapping)]

    src_meta_raw = raw.get("source_meta", {})
    src_meta = dict(src_meta_raw) if isinstance(src_meta_raw, Mapping) else {}

    ir = LayoutDesignIR(
        name=name,
        x_span_m=x_span,
        z_span_m=z_span,
        layers=stack_layers,
        traces=traces,
        vias=vias,
        trace_polys=trace_polys,
        antipads=antipads,
        keepouts=keepouts,
        dielectric_cutouts=[
            DielectricCutout(
                name=str(d["name"]),
                vertices_xz_m=[(float(p[0]), float(p[1])) for p in d.get("vertices_xz_m", [])],
                y_bot_m=float(d["y_bot_m"]),
                y_top_m=float(d["y_top_m"]),
                eps_r=float(d.get("eps_r", 1.0)),
                tan_delta=float(d.get("tan_delta", 0.0)),
            )
            for d in raw.get("dielectric_cutouts", [])
            if isinstance(d, Mapping)
        ],
        lumped_elements=lumped_elements,
        ports=ports,
        trace_segments=trace_segments,
        component_pads=comp_pads,
        source_meta=src_meta,
        enclosure_kind=(
            str(raw.get("enclosure_kind", spec.get("enclosure_kind", "pec"))).strip().lower()
            or "pec"
        ),
    )
    max_er = max((float(ly.eps_r) for ly in stack_layers), default=1.0)
    return ir, max_er, cu_um


rfauto_helm_solver = RfAutoHelmSolverPlugin()

__all__ = ["RfAutoHelmSolverPlugin", "rfauto_helm_solver"]
