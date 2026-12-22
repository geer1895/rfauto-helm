"""End-to-End Gate: T-13 (101-frequency high-Q 2.5D sweep + Touchstone/HDF5/MTX IO)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d
from rfauto_helm.io.neutral_contract import (
    read_matrix_market,
    read_sparse_hdf5,
    read_touchstone,
    write_matrix_market,
    write_sparse_hdf5,
    write_touchstone,
)
from rfauto_helm.solver.bilin import bilin_batch_dot
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def test_t13_end_to_end_101_freq_high_q_sweep(tmp_path: Path) -> None:
    """T-13: <20% anchors, E_max_dB <= -55 dB, passive & reciprocal .s2p + HDF5/MTX roundtrip."""
    sys_em = build_high_q_iris_cavity_2p5d(nz=160, nx=12)
    freqs_hz = np.linspace(8.2e9, 12.4e9, 101, dtype=np.float64)

    # Full FP64 direct reference across all 101 frequencies
    S_ref = np.empty((101, 2, 2), dtype=np.complex128)
    for fi, f_hz in enumerate(freqs_hz):
        A = sys_em.assemble(float(f_hz)).tocsc()
        X = spla.spsolve(A, sys_em.B)
        S_ref[fi] = sys_em.s_postprocess(float(f_hz), bilin_batch_dot(sys_em.B, X))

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
    S_got = receipt.s_params.s_matrix
    max_abs_err = float(np.max(np.abs(S_got - S_ref)))
    e_max_db = 20.0 * np.log10(max(max_abs_err, 1e-30))

    # Passivity & reciprocity (raw physical output, zero silent enforcement!)
    svals = np.linalg.svd(S_got, compute_uv=False)
    max_sigma = float(np.max(svals))
    rec_err = float(np.max(np.abs(S_got[:, 1, 0] - S_got[:, 0, 1])))

    # With 2-plane/1-plane folding, n_anchors sums across subspaces -> normalize by n_subspaces
    per_sub_anchor_ratio = acc.n_anchors / (acc.n_freqs * max(acc.n_subspaces, 1))
    assert per_sub_anchor_ratio < 0.20, (
        f"Per-subspace anchor ratio too high: {per_sub_anchor_ratio:.3f}"
    )
    assert e_max_db <= -55.0, f"E_max_dB={e_max_db:.2f} dB exceeds -55 dB"
    assert max_sigma <= 1.0 + 5e-4, f"Passivity violation: max sigma = {max_sigma:.6f}"
    assert rec_err <= 1e-4, f"Reciprocity violation: {rec_err:.3e}"

    # Touchstone .s2p round-trip
    s2p_path = write_touchstone(tmp_path / "cavity.s2p", receipt.s_params)
    s_back = read_touchstone(s2p_path)
    assert float(np.max(np.abs(s_back.s_matrix - S_got))) <= 1e-12
    assert float(np.max(np.abs(s_back.freqs_hz - freqs_hz))) <= 1e-3

    # HDF5 & Matrix Market round-trip
    A0 = sys_em.assemble(float(freqs_hz[0]))
    h5_path = write_sparse_hdf5(tmp_path / "mat.h5", A0, sys_em.B, {"case": "cavity_2p5d"})
    A_h5, B_h5 = read_sparse_hdf5(h5_path)
    assert float(spla.norm(A_h5 - A0, ord="fro") / spla.norm(A0, ord="fro")) <= 1e-14
    assert B_h5.flags.f_contiguous
    assert float(np.linalg.norm(B_h5 - sys_em.B)) <= 1e-14

    mtx_path = write_matrix_market(tmp_path / "mat.mtx", A0)
    A_mtx = read_matrix_market(mtx_path)
    assert float(spla.norm(A_mtx - A0, ord="fro") / spla.norm(A0, ord="fro")) <= 1e-12
