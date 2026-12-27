"""End-to-end 2.5D EM sweep & 100-round Woodbury local tuning benchmark demo (Iron Rule 10).

Reports honest, zero-concealment end-to-end wall-time accounting (from operator assembly
through `.s2p` and Loop Bench v3.1 HTML report write) and worst-case complex error E_max_dB.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.io.neutral_contract import write_touchstone
from rfauto_helm.report_html import write_sweep_report_html
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def run_demo(out_dir: Path | None = None) -> dict[str, float]:
    out_root = out_dir or (Path(__file__).resolve().parents[1] / "runs")
    out_root.mkdir(parents=True, exist_ok=True)

    # Benchmark 1: 201-frequency high-Q 2.5D complex-symmetric PML dual-iris cavity sweep
    sys_em = build_high_q_iris_cavity_2p5d(nz=160, nx=24, pml_cells=40, pml_strength=5.0)
    freqs_hz = np.linspace(8.2e9, 12.4e9, 201, dtype=np.float64)

    t_base_start = time.perf_counter()
    S_ref = np.empty((freqs_hz.size, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs_hz):
        A_f = sys_em.assemble(float(f_hz)).tocsc()
        X_f = spla.spsolve(A_f, sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X_f))
    t_base = time.perf_counter() - t_base_start

    cfg = SolverConfig(
        backend="auto",
        anchor_precision="complex64",
        outer_tol=1e-10,
        enable_symmetry_folding=True,
        enable_reduced_basis=True,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )
    receipt, acc = run_frequency_sweep(
        freqs_hz,
        sys_em.assemble,
        sys_em.B,
        config=cfg,
        semi_affine_components=(sys_em.K, sys_em.M),
        coeff_fn=sys_em.coeff_fn,
        symmetry_perms_signs=sys_em.symmetry_pair,
        s_postprocess_fn=sys_em.s_postprocess,
        s_error_scale_fn=sys_em.s_error_scale,
    )
    t_io0 = time.perf_counter()
    s2p_path = write_touchstone(out_root / "cavity_201f.s2p", receipt.s_params)
    max_abs_err = float(np.max(np.abs(receipt.s_params.s_matrix - S_ref)))
    e_max_db = float(20.0 * np.log10(max(max_abs_err, 1e-30)))
    acc.e_max_db = e_max_db
    html_path = write_sweep_report_html(
        out_root / "cavity_201f_report.html",
        receipt,
        acc,
        title="rfauto-helm · 201-Freq High-Q Dual-Iris Cavity",
        baseline_wall_s=t_base,
    )
    acc.t_io_s = time.perf_counter() - t_io0
    acc.t_total_e2e_s += acc.t_io_s
    sweep_speedup = t_base / max(acc.t_total_e2e_s, 1e-9)

    print("=== Benchmark 1: 201-Freq High-Q 2.5D PML Dual-Iris Cavity ===")
    print(
        f"  DOFs: {sys_em.B.shape[0]} (folded subspaces={acc.n_subspaces}) "
        f"| Backend: {acc.backend_name}"
    )
    print(f"  Baseline (per-freq FP64 SuperLU): {t_base:.4f} s")
    print(
        f"  rfauto-helm E2E (incl. IO):       {acc.t_total_e2e_s:.4f} s  "
        f"({sweep_speedup:.2f}x speedup)"
    )
    print(
        f"    assemble={acc.t_assemble_s*1e3:.1f}ms  equil={acc.t_equilibrate_s*1e3:.1f}ms  "
        f"anchor_LU={acc.t_anchor_factor_s*1e3:.1f}ms  draft={acc.t_draft_s*1e3:.1f}ms  "
        f"verify={acc.t_verify_s*1e3:.1f}ms  iter={acc.t_iter_s*1e3:.1f}ms  "
        f"io={acc.t_io_s*1e3:.1f}ms"
    )
    print(
        f"  Anchors (all subspaces): {acc.n_anchors} / {acc.n_freqs * acc.n_subspaces} "
        f"({acc.n_anchors / (acc.n_freqs * acc.n_subspaces):.1%}) | "
        f"Skips: {acc.n_variational_skips} | E_max_dB: {e_max_db:.2f} dB"
    )
    print(f"  Artifacts: {s2p_path.name}, {html_path.name}")

    # Benchmark 2: 100-round local iris tuning via APF Schur complement Woodbury reanalysis
    f0 = 10.0e9
    A_bg = sys_em.assemble(f0).tocsr()
    # Select 24 local DOFs in the first iris region
    iris_z = sys_em.nz // 2 - 12
    opt_dofs = [iris_z * sys_em.nx + ix for ix in range(sys_em.nx)]
    rng = np.random.default_rng(42)
    deltas = [
        rng.uniform(-500.0, 500.0, len(opt_dofs)) - 1j * rng.uniform(0.0, 20.0, len(opt_dofs))
        for _ in range(100)
    ]

    t_apf_base0 = time.perf_counter()
    S_apf_ref = []
    for d_vec in deltas:
        D_mat = sparse.coo_matrix(
            (d_vec, (opt_dofs, opt_dofs)), shape=A_bg.shape, dtype=np.complex128
        ).tocsc()
        Xr = spla.spsolve(A_bg.tocsc() + D_mat, sys_em.B)
        S_apf_ref.append(sys_em.s_postprocess(f0, bilin_batch_dot(sys_em.B, Xr)))
    t_apf_base = time.perf_counter() - t_apf_base0

    t_apf0 = time.perf_counter()
    lu_bg = spla.splu(A_bg.tocsc())
    k_opt = len(opt_dofs)
    rhs_e = np.zeros((A_bg.shape[0], k_opt), dtype=np.complex128)
    rhs_e[opt_dofs, np.arange(k_opt)] = 1.0
    G_e = lu_bg.solve(rhs_e)
    X_0 = lu_bg.solve(sys_em.B)
    G_oo = G_e[opt_dofs, :]
    X_o0 = X_0[opt_dofs, :]
    # For general A: B^T G_e = (n_ports, k_opt); avoids assuming A == A^T
    Bt_G = np.asarray(sys_em.B, dtype=np.complex128).T @ G_e
    S_0 = bilin_batch_dot(sys_em.B, X_0)
    eye_k = np.eye(k_opt, dtype=np.complex128)
    max_apf_err = 0.0
    for idx, d_vec in enumerate(deltas):
        d_arr = np.asarray(d_vec, dtype=np.complex128)
        # Woodbury: S = S_0 - (B^T G_e) (I + diag(d) G_oo)^{-1} diag(d) X_o0
        z_mat = np.linalg.solve(eye_k + d_arr[:, None] * G_oo, d_arr[:, None] * X_o0)
        S_raw_apf = S_0 - (Bt_G @ z_mat)
        S_p = sys_em.s_postprocess(f0, S_raw_apf)
        max_apf_err = max(max_apf_err, float(np.max(np.abs(S_p - S_apf_ref[idx]))))
    t_apf = time.perf_counter() - t_apf0
    apf_speedup = t_apf_base / max(t_apf, 1e-9)
    apf_db = float(20.0 * np.log10(max(max_apf_err, 1e-30)))

    print("\n=== Benchmark 2: 100-Round Local Iris Tuning (Exact Woodbury / Schur) ===")
    print(f"  DOFs: {sys_em.B.shape[0]} | Local tunable DOFs: {len(opt_dofs)}")
    print(f"  Baseline (100 full FP64 solves): {t_apf_base:.4f} s")
    print(f"  Woodbury (1 LU + 100 updates):   {t_apf:.4f} s  ({apf_speedup:.2f}x speedup)")
    print(f"  Worst complex error E_max_dB:     {apf_db:.2f} dB")

    return {
        "sweep_baseline_s": t_base,
        "sweep_helm_s": acc.t_total_e2e_s,
        "sweep_speedup": sweep_speedup,
        "sweep_e_max_db": e_max_db,
        "apf_baseline_s": t_apf_base,
        "apf_helm_s": t_apf,
        "apf_speedup": apf_speedup,
        "apf_e_max_db": apf_db,
    }


if __name__ == "__main__":
    run_demo()
