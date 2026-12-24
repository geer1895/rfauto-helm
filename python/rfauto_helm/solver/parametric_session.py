"""Cross-round persistent parametric sweep session reusing symbolic pool + POD reduced basis.

Designed for multi-round RF design optimization loops (e.g., 10-500 rounds of broadband sweeps
varying dielectric/loss/material parameters on a fixed mesh topology):
- One-shot `rayon`-parallel Rust batch symmetry folding (`fold_symmetric_csr_batch`)
- Persistent `MKLPardisoSymbolicPool` (`phase=11` ONCE across the entire multi-round session!)
- Persistent `SemiAffineReducedBasis` (`V`, `U_q`, `G_pq`) with automatic exact POD compression
  when `basis.size >= max_basis - 2` so memory stays strictly bounded while every frequency in
  every round is still rigorously certified by the Dual-Absolute Roussopoulos Gate!
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.config import SolverConfig, SweepAccounting
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.radix_cache import (
    RadixOperatorTree,
    compute_algebraic_operator_key,
    compute_algebraic_topology_key,
    get_global_radix_cache,
)
from rfauto_helm.solver.reduced_basis import SemiAffineReducedBasis
from rfauto_helm.solver.sweep_engine import (
    _merge_accounting,
    _SemiAffineSubspaceTemplate,
    _solve_single_space,
)
from rfauto_helm.spi import (
    EngineIdentity,
    SolveReceipt,
    SParamData,
    build_partial_measured_mask,
)


@dataclass(slots=True)
class _SessionSubspaceState:
    sub_idx: int
    components: list[sparse.csr_matrix]
    template: _SemiAffineSubspaceTemplate
    rb: SemiAffineReducedBasis
    pools: list[Any]
    B_sub: np.ndarray
    C_sub: np.ndarray
    is_sym: bool


class ParametricSweepSession:
    """Persistent multi-round frequency-sweep engine with cross-round recycling & POD capping."""

    def __init__(
        self,
        semi_affine_components: Sequence[sparse.spmatrix],
        rhs: np.ndarray,
        *,
        obs: np.ndarray | None = None,
        port_z: np.ndarray | float = 50.0,
        excited_ports: Sequence[int] | None = None,
        config: SolverConfig | None = None,
        symmetry_perms_signs: tuple[list[np.ndarray], list[np.ndarray]] | None = None,
        general_symmetry_involutions: Sequence[sparse.spmatrix] | None = None,
        max_basis: int = 64,
        pod_target_r: int = 36,
        radix_cache: RadixOperatorTree | None = None,
    ) -> None:
        if not semi_affine_components:
            raise ValueError("semi_affine_components must be non-empty")
        self._cfg = config or SolverConfig()
        self._port_z = np.asarray(port_z)
        self._max_basis = max(6, int(max_basis))
        self._pod_target_r = max(2, min(int(pod_target_r), self._max_basis - 2))
        self._radix_cache = radix_cache if radix_cache is not None else get_global_radix_cache()
        sym_tag = "sym" if (self._cfg.enable_symmetry_folding and symmetry_perms_signs) else "full"
        self._topo_key = compute_algebraic_topology_key(
            semi_affine_components,
            symmetry_tag=sym_tag,
        )

        B_raw = np.asarray(rhs, dtype=np.complex128)
        self._B_all = B_raw[:, np.newaxis] if B_raw.ndim == 1 else B_raw
        obs_raw = self._B_all if obs is None else np.asarray(obs, dtype=np.complex128)
        self._obs_all = obs_raw[:, np.newaxis] if obs_raw.ndim == 1 else obs_raw
        self._n_ports = int(self._B_all.shape[1])

        if excited_ports is None:
            self._excited_cols = list(range(self._n_ports))
            self._measured_mask: np.ndarray | None = None
        else:
            self._excited_cols = [int(p) for p in excited_ports]
            self._measured_mask = build_partial_measured_mask(self._excited_cols, self._n_ports)

        self._subspaces: list[_SessionSubspaceState] = []
        self._n_subspaces_total = 1
        self._n_rounds = 0
        self._total_anchors = 0
        self._total_skips = 0
        self._closed = False
        self._executor: ThreadPoolExecutor | None = None

        comps_csr = [c.tocsr() for c in semi_affine_components]
        is_sym_all = all(
            check_complex_symmetry(c, tol=self._cfg.gate.symmetry_tol)[0] for c in comps_csr
        )

        if self._cfg.enable_symmetry_folding and general_symmetry_involutions:
            from rfauto_helm.fem.symmetry_p2 import build_general_parity_subspaces

            gen_subs = build_general_parity_subspaces(
                comps_csr, self._B_all, self._obs_all, general_symmetry_involutions
            )
            if gen_subs:
                b_sc = max(float(np.max(np.abs(self._B_all[:, self._excited_cols]))), 1e-30)
                c_sc = max(float(np.max(np.abs(self._obs_all))), 1e-30)
                active_g = [
                    so
                    for so in gen_subs
                    if float(np.max(np.abs(so.B[:, self._excited_cols]))) > 1e-14 * b_sc
                    and float(np.max(np.abs(so.C))) > 1e-14 * c_sc
                ]
                self._n_subspaces_total = len(gen_subs)
                for s_idx, sub_obj in enumerate(active_g):
                    sub_comps = [c.tocsr() for c in sub_obj.components]
                    sub_sym = all(
                        check_complex_symmetry(c, tol=self._cfg.gate.symmetry_tol)[0]
                        for c in sub_comps
                    )
                    tpl = _SemiAffineSubspaceTemplate(sub_comps, is_sym=sub_sym)
                    rb = SemiAffineReducedBasis(
                        sub_comps,
                        is_complex_symmetric=sub_sym,
                        max_basis=self._max_basis,
                        enable_mla_latent=self._cfg.enable_mla_latent,
                        enable_srht_prescreen=self._cfg.enable_srht_prescreen,
                    )
                    self._subspaces.append(
                        _SessionSubspaceState(
                            sub_idx=s_idx,
                            components=sub_comps,
                            template=tpl,
                            rb=rb,
                            pools=[],
                            B_sub=np.ascontiguousarray(sub_obj.B, dtype=np.complex128),
                            C_sub=np.ascontiguousarray(sub_obj.C, dtype=np.complex128),
                            is_sym=sub_sym,
                        )
                    )
        elif self._cfg.enable_symmetry_folding and symmetry_perms_signs is not None:
            from rfauto_helm import _helm_core

            perms, signs = symmetry_perms_signs
            perms_arr = [np.ascontiguousarray(p, dtype=np.int64) for p in perms]
            signs_arr = [np.ascontiguousarray(s, dtype=np.float64) for s in signs]
            ip_l = [np.ascontiguousarray(c.indptr, dtype=np.int64) for c in comps_csr]
            ix_l = [np.ascontiguousarray(c.indices, dtype=np.int64) for c in comps_csr]
            vr_l = [np.ascontiguousarray(c.data.real, dtype=np.float64) for c in comps_csr]
            vi_l = [np.ascontiguousarray(c.data.imag, dtype=np.float64) for c in comps_csr]
            op_key = compute_algebraic_operator_key(
                comps_csr,
                symmetry_tag=sym_tag,
                extra_arrays=[*perms_arr, *signs_arr],
            )
            subs_meta = self._radix_cache.get(("fold_batch", op_key))
            if subs_meta is None:
                subs_meta = _helm_core.fold_symmetric_csr_batch(
                    ip_l, ix_l, vr_l, vi_l, perms_arr, signs_arr
                )
                self._radix_cache.put(("fold_batch", op_key), subs_meta)
            self._n_subspaces_total = len(subs_meta)
            for s_idx, meta in enumerate(subs_meta):
                n_red = int(meta["n_red"])
                if n_red == 0:
                    continue
                f2r = meta["full_to_red"]
                fs = meta["full_sign"]
                br, bi = _helm_core.fold_rhs(
                    np.ascontiguousarray(self._B_all.real),
                    np.ascontiguousarray(self._B_all.imag),
                    f2r,
                    fs,
                    n_red,
                )
                cr, ci = _helm_core.fold_rhs(
                    np.ascontiguousarray(self._obs_all.real),
                    np.ascontiguousarray(self._obs_all.imag),
                    f2r,
                    fs,
                    n_red,
                )
                sub_comps = [
                    sparse.csr_matrix(
                        (mc["val_re"] + 1j * mc["val_im"], mc["indices"], mc["indptr"]),
                        shape=(n_red, n_red),
                    )
                    for mc in meta["components"]
                ]
                sub_sym = all(
                    check_complex_symmetry(c, tol=self._cfg.gate.symmetry_tol)[0]
                    for c in sub_comps
                )
                tpl = _SemiAffineSubspaceTemplate(sub_comps, is_sym=sub_sym)
                rb = SemiAffineReducedBasis(
                    sub_comps,
                    is_complex_symmetric=sub_sym,
                    max_basis=self._max_basis,
                    enable_mla_latent=self._cfg.enable_mla_latent,
                    enable_srht_prescreen=self._cfg.enable_srht_prescreen,
                )
                self._subspaces.append(
                    _SessionSubspaceState(
                        sub_idx=s_idx,
                        components=sub_comps,
                        template=tpl,
                        rb=rb,
                        pools=[],
                        B_sub=br + 1j * bi,
                        C_sub=cr + 1j * ci,
                        is_sym=sub_sym,
                    )
                )
        else:
            tpl = _SemiAffineSubspaceTemplate(comps_csr, is_sym=is_sym_all)
            rb = SemiAffineReducedBasis(
                comps_csr,
                is_complex_symmetric=is_sym_all,
                max_basis=self._max_basis,
                enable_mla_latent=self._cfg.enable_mla_latent,
                enable_srht_prescreen=self._cfg.enable_srht_prescreen,
            )
            self._subspaces.append(
                _SessionSubspaceState(
                    sub_idx=0,
                    components=comps_csr,
                    template=tpl,
                    rb=rb,
                    pools=[],
                    B_sub=self._B_all,
                    C_sub=self._obs_all,
                    is_sym=is_sym_all,
                )
            )

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "n_rounds": self._n_rounds,
            "total_anchors": self._total_anchors,
            "total_skips": self._total_skips,
            "basis_sizes": [s.rb.size for s in self._subspaces],
            "n_subspaces": self._n_subspaces_total,
        }

    def sweep(
        self,
        freqs_hz: np.ndarray,
        coeff_fn: Callable[[float], Sequence[complex]],
        *,
        s_postprocess_fn: Callable[[float, np.ndarray], np.ndarray] | None = None,
        s_error_scale_fn: Callable[[float], float] | None = None,
        tau_abs_per_freq: np.ndarray | None = None,
        ir_hash: str = "",
        source: str | None = None,
    ) -> tuple[SolveReceipt, SweepAccounting]:
        """Execute one broadband sweep reusing persistent symbolic pools & reduced basis."""
        if self._closed:
            raise RuntimeError("ParametricSweepSession is closed.")
        eff_source = f"rfauto-helm:{__version__}:parametric" if source is None else source
        t0 = time.perf_counter()
        freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if freqs.size == 0:
            raise ValueError("freqs_hz must be non-empty")

        # Keep basis bounded via Resonance-Sink POD compression before hitting max_basis ceiling
        sink_c = [
            coeff_fn(float(freqs[0])),
            coeff_fn(float(freqs[len(freqs) // 2])),
            coeff_fn(float(freqs[-1])),
        ]
        for st in self._subspaces:
            if st.rb.size >= self._max_basis - 2:
                st.rb.compress_basis(self._pod_target_r, sink_coeffs=sink_c)

        accounting = SweepAccounting(n_freqs=int(freqs.size), n_subspaces=self._n_subspaces_total)

        base_tau = (
            np.asarray(tau_abs_per_freq, dtype=np.float64)
            if tau_abs_per_freq is not None
            else np.full(freqs.size, self._cfg.gate.tau_abs, dtype=np.float64)
        )
        if s_error_scale_fn is not None:
            scales = np.array([max(float(s_error_scale_fn(float(f))), 1e-30) for f in freqs])
            eff_tau = base_tau * scales
        else:
            eff_tau = base_tau
        sub_tau = eff_tau / max(self._n_subspaces_total, 1)

        def _run_sub(st: _SessionSubspaceState) -> tuple[int, np.ndarray, SweepAccounting]:
            loc_acc = SweepAccounting(n_freqs=int(freqs.size))

            def _asm_sub(f_hz: float) -> sparse.csr_matrix:
                return st.template.assemble_full(coeff_fn(f_hz))

            S_sub, _ = _solve_single_space(
                freqs,
                _asm_sub,
                st.B_sub,
                st.C_sub,
                self._excited_cols,
                config=self._cfg,
                accounting=loc_acc,
                semi_affine_components=st.components,
                coeff_fn=coeff_fn,
                tau_abs_per_freq=sub_tau,
                persistent_rb=st.rb,
                persistent_template=st.template,
                persistent_pools=st.pools,
                is_sym_override=st.is_sym,
            )
            return st.sub_idx, S_sub, loc_acc

        use_par = (
            self._cfg.enable_parallel_subspaces
            and len(self._subspaces) >= 2
            and self._B_all.shape[0] >= 12_000
        )
        if use_par:
            import os as _os

            from rfauto_helm.backends.mkl_pardiso_backend import mkl_local_threads

            n_w = min(len(self._subspaces), 4)
            phys_est = max((_os.cpu_count() or 2) // 2, 1)
            quota = max(1, phys_est // n_w)

            def _run_sub_q(
                st: _SessionSubspaceState, _q: int = quota
            ) -> tuple[int, np.ndarray, SweepAccounting]:
                with mkl_local_threads(_q):
                    return _run_sub(st)

            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=n_w)
            results = list(self._executor.map(_run_sub_q, self._subspaces))
        else:
            results = [_run_sub(st) for st in self._subspaces]

        results.sort(key=lambda item: item[0])
        S_total = np.zeros((freqs.size, self._n_ports, self._n_ports), dtype=np.complex128)
        for _, S_sub, loc_acc in results:
            S_total += S_sub
            _merge_accounting(accounting, loc_acc)

        if s_postprocess_fn is not None:
            S_phys = np.empty_like(S_total)
            for fi, f_hz in enumerate(freqs):
                S_phys[fi] = s_postprocess_fn(float(f_hz), S_total[fi])
            S_total = S_phys

        accounting.t_total_e2e_s = time.perf_counter() - t0
        self._n_rounds += 1
        self._total_anchors += accounting.n_anchors
        self._total_skips += accounting.n_variational_skips

        # V2-10: Release per-round numeric Lu factors while preserving cached SymbolicLu
        # across parametric optimization rounds so peak RAM stays strictly bounded.
        from rfauto_helm.backends.faer_sparse_backend import FaerSymbolicPool

        for st in self._subspaces:
            for pool in st.pools:
                if isinstance(pool, FaerSymbolicPool):
                    pool.clear_slots()

        receipt = SolveReceipt(
            engine_identity=EngineIdentity(
                name="rfauto-helm",
                version=__version__,
                engine=accounting.backend_name or self._cfg.backend,
                backends=(accounting.backend_name or self._cfg.backend,),
            ),
            ir_hash=ir_hash,
            s_params=SParamData(
                freqs_hz=freqs,
                s_matrix=S_total,
                port_z=self._port_z,
                source=eff_source,
            ),
            measured_mask=self._measured_mask,
            convergence=accounting.to_dict(),
            artifacts={"sparams": "memory:SParamData"},
            warnings=[],
        )
        return receipt, accounting

    def predict_sensitivities_r2(
        self,
        freqs_hz: np.ndarray,
        coeff_fn: Callable[[float], Sequence[complex]],
        dcoeff_dtheta_fn: Callable[[float], np.ndarray],
        *,
        s_scale_per_freq: np.ndarray | None = None,
        dscale_dtheta_per_freq: np.ndarray | None = None,
        s_raw_per_freq: np.ndarray | None = None,
        dB_dtheta: np.ndarray | None = None,
        dC_dtheta: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Zero-extra-solve O(r^2) full-term sensitivities (S5 fix: includes dscale/dB/dC)."""
        if self._closed:
            raise RuntimeError("ParametricSweepSession is closed.")
        freqs = np.ascontiguousarray(np.asarray(freqs_hz, dtype=np.float64).ravel())
        if freqs.size == 0:
            raise ValueError("freqs_hz must be non-empty")
        C_mat = np.array([list(coeff_fn(float(f))) for f in freqs], dtype=np.complex128)
        dC_mat = np.array([dcoeff_dtheta_fn(float(f)) for f in freqs], dtype=np.complex128)
        total: np.ndarray | None = None
        for st in self._subspaces:
            dS_sub = st.rb.predict_sensitivities_r2_batch(
                C_mat,
                dC_mat,
                st.B_sub,
                obs_C=None if (st.is_sym and self._obs_all is self._B_all) else st.C_sub,
                dB_dtheta=dB_dtheta if len(self._subspaces) == 1 else None,
                dC_dtheta=dC_dtheta if len(self._subspaces) == 1 else None,
            )
            if dS_sub is None:
                return None
            total = dS_sub.copy() if total is None else (total + dS_sub)
        if total is None:
            return None
        if s_scale_per_freq is not None:
            sc = np.asarray(s_scale_per_freq, dtype=np.complex128)
            total = total * sc[:, np.newaxis, np.newaxis, np.newaxis]
        # Full product-rule term: d(scale(theta)) / dtheta * S_raw (Iron Rule 9 / S5 fix!)
        if dscale_dtheta_per_freq is not None and s_raw_per_freq is not None:
            dsc = np.asarray(dscale_dtheta_per_freq, dtype=np.complex128)
            sr = np.asarray(s_raw_per_freq, dtype=np.complex128)
            total = total + dsc * sr[:, np.newaxis, :, :]
        return total

    def close(self) -> None:
        if self._closed:
            return
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        for st in self._subspaces:
            for pool in st.pools:
                pool.close()
            st.pools.clear()
        self._closed = True

    def __enter__(self) -> ParametricSweepSession:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


__all__ = ["ParametricSweepSession"]
