"""Reproducible <60s full-ledger public benchmark for rfauto-helm (v1.0.0).

Evaluates built-in deterministic cases (``cavity_2p5d``, ``wr90_3d_fem``, ``parallel_plate_3d``)
end-to-end and prints wall time, anchor ratio, worst complex error ``E_max_dB`` vs direct FP64,
and exact adjoint vs centered finite-difference relative errors.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm import __version__
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.fem.waveguide_3d_ports import (
    build_parallel_plate_3d_fem,
    build_wr90_waveguide_3d_fem,
)
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.solver.bilin import bilin_batch_dot


def _direct_fp64_sweep(sys_em: Any, freqs_hz: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    B = np.asarray(sys_em.B, dtype=np.complex128)
    n_p = int(B.shape[1])
    S = np.empty((freqs_hz.size, n_p, n_p), dtype=np.complex128)
    for fi, f in enumerate(freqs_hz):
        X = np.asarray(spla.spsolve(sys_em.assemble(float(f)).tocsc(), B), dtype=np.complex128)
        X = X.reshape(B.shape)
        S[fi] = sys_em.s_postprocess(float(f), bilin_batch_dot(B, X))
    return S, time.perf_counter() - t0


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


def run_arena() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # 1. High-Q 2.5D PML iris cavity (51 freqs)
    f_cav = np.linspace(8.2e9, 12.4e9, 51, dtype=np.float64)
    kw_cav: dict[str, Any] = {
        "nz": 128,
        "nx": 12,
        "a_m": 0.02286,
        "pml_cells": 32,
        "iris_eps": 14.0,
        "loss_tan": 1e-4,
        "pml_strength": 5.0,
    }
    sys_cav = build_high_q_iris_cavity_2p5d(**kw_cav)
    S_ref_cav, t_ref_cav = _direct_fp64_sweep(sys_cav, f_cav)
    rec_cav = rfauto_helm_solver.solve(
        {"case": "cavity_2p5d", "freqs_hz": f_cav, **kw_cav},
        compute_adjoint=True,
    )
    e_cav_db = float(
        20.0 * np.log10(max(float(np.max(np.abs(rec_cav.s_params.s_matrix - S_ref_cav))), 1e-30))
    )
    h_ie = 1e-5 * kw_cav["iris_eps"]
    f_fd = f_cav[::25]
    Sp_c, _ = _direct_fp64_sweep(
        build_high_q_iris_cavity_2p5d(**{**kw_cav, "iris_eps": kw_cav["iris_eps"] + h_ie}), f_fd
    )
    Sm_c, _ = _direct_fp64_sweep(
        build_high_q_iris_cavity_2p5d(**{**kw_cav, "iris_eps": kw_cav["iris_eps"] - h_ie}), f_fd
    )
    err_cav_adj = _rel_err(
        rec_cav.artifacts["adjoint_dS_dp"]["iris_eps"][::25], (Sp_c - Sm_c) / (2.0 * h_ie)
    )
    rows.append(
        {
            "case": "cavity_2p5d",
            "n_freqs": int(f_cav.size),
            "wall_s": float(rec_cav.convergence["t_total_e2e_s"]),
            "ref_s": t_ref_cav,
            "anchor_ratio": float(rec_cav.convergence["anchor_ratio"]),
            "e_max_db": e_cav_db,
            "adjoint_param": "iris_eps",
            "adjoint_fd_rel_err": err_cav_adj,
        }
    )

    # 2. 3D p=2 WR-90 waveguide (21 freqs)
    f_wg = np.linspace(8.2e9, 12.4e9, 21, dtype=np.float64)
    kw_wg: dict[str, Any] = {
        "nx": 2,
        "ny": 1,
        "nz": 4,
        "order": 2,
        "length_m": 0.040,
        "eps_r": 1.0,
        "z_ref_ohm": 50.0,
    }
    sys_wg = build_wr90_waveguide_3d_fem(**kw_wg)
    S_ref_wg, t_ref_wg = _direct_fp64_sweep(sys_wg, f_wg)
    rec_wg = rfauto_helm_solver.solve(
        {"case": "wr90_3d_fem", "freqs_hz": f_wg, **kw_wg},
        compute_adjoint=True,
    )
    e_wg_db = float(
        20.0 * np.log10(max(float(np.max(np.abs(rec_wg.s_params.s_matrix - S_ref_wg))), 1e-30))
    )
    h_l = 1e-5 * kw_wg["length_m"]
    f_wg_fd = f_wg[::10]
    Sp_w, _ = _direct_fp64_sweep(
        build_wr90_waveguide_3d_fem(**{**kw_wg, "length_m": kw_wg["length_m"] + h_l}), f_wg_fd
    )
    Sm_w, _ = _direct_fp64_sweep(
        build_wr90_waveguide_3d_fem(**{**kw_wg, "length_m": kw_wg["length_m"] - h_l}), f_wg_fd
    )
    err_wg_adj = _rel_err(
        rec_wg.artifacts["adjoint_dS_dp"]["length_m"][::10], (Sp_w - Sm_w) / (2.0 * h_l)
    )
    rows.append(
        {
            "case": "wr90_3d_fem",
            "n_freqs": int(f_wg.size),
            "wall_s": float(rec_wg.convergence["t_total_e2e_s"]),
            "ref_s": t_ref_wg,
            "anchor_ratio": float(rec_wg.convergence["anchor_ratio"]),
            "e_max_db": e_wg_db,
            "adjoint_param": "length_m",
            "adjoint_fd_rel_err": err_wg_adj,
        }
    )

    # 3. 3D p=2 parallel-plate TEM (21 freqs)
    f_pp = np.linspace(6.0e9, 14.0e9, 21, dtype=np.float64)
    kw_pp: dict[str, Any] = {
        "nx": 2,
        "ny": 1,
        "nz": 4,
        "order": 2,
        "length_m": 0.020,
        "eps_r": 2.1,
        "z_ref_ohm": 50.0,
    }
    sys_pp = build_parallel_plate_3d_fem(**kw_pp)
    S_ref_pp, t_ref_pp = _direct_fp64_sweep(sys_pp, f_pp)
    rec_pp = rfauto_helm_solver.solve(
        {"case": "parallel_plate_3d", "freqs_hz": f_pp, **kw_pp},
        compute_adjoint=True,
    )
    e_pp_db = float(
        20.0 * np.log10(max(float(np.max(np.abs(rec_pp.s_params.s_matrix - S_ref_pp))), 1e-30))
    )
    h_e = 1e-5 * kw_pp["eps_r"]
    f_pp_fd = f_pp[::10]
    Sp_p, _ = _direct_fp64_sweep(
        build_parallel_plate_3d_fem(**{**kw_pp, "eps_r": kw_pp["eps_r"] + h_e}), f_pp_fd
    )
    Sm_p, _ = _direct_fp64_sweep(
        build_parallel_plate_3d_fem(**{**kw_pp, "eps_r": kw_pp["eps_r"] - h_e}), f_pp_fd
    )
    err_pp_adj = _rel_err(
        rec_pp.artifacts["adjoint_dS_dp"]["eps_r"][::10], (Sp_p - Sm_p) / (2.0 * h_e)
    )
    rows.append(
        {
            "case": "parallel_plate_3d",
            "n_freqs": int(f_pp.size),
            "wall_s": float(rec_pp.convergence["t_total_e2e_s"]),
            "ref_s": t_ref_pp,
            "anchor_ratio": float(rec_pp.convergence["anchor_ratio"]),
            "e_max_db": e_pp_db,
            "adjoint_param": "eps_r",
            "adjoint_fd_rel_err": err_pp_adj,
        }
    )
    return rows


def main() -> int:
    t0 = time.perf_counter()
    rows = run_arena()
    total_s = time.perf_counter() - t0
    print(f"rfauto-helm {__version__} Public Arena ({total_s:.2f} s total)")
    print(json.dumps(rows, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
