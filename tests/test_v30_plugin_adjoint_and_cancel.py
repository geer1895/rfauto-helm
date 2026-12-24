"""Tests for v3.0.1 plugin adjoints, cooperative cancellation, progress_cb & tiny matrix guard."""

from __future__ import annotations

import ast
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.plugin import rfauto_helm_solver
from rfauto_helm.solver.sweep_engine import SweepCancelledError

REPO_ROOT = Path(__file__).resolve().parents[1]


def _rel_err(a: np.ndarray | float, b: np.ndarray | float) -> float:
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    denom = max(float(np.linalg.norm(b_arr)), 1e-12)
    return float(np.linalg.norm(a_arr - b_arr) / denom)


def _solve_direct_s(sys_em: Any, freqs_hz: np.ndarray) -> np.ndarray:
    from scipy.sparse import linalg as spla

    B = np.asarray(sys_em.B, dtype=np.complex128)
    n_ports = int(B.shape[1])
    S = np.zeros((freqs_hz.size, n_ports, n_ports), dtype=np.complex128)
    for fi, f in enumerate(freqs_hz):
        A = sys_em.assemble(float(f)).tocsc()
        X = np.asarray(spla.spsolve(A, B), dtype=np.complex128).reshape(B.shape)
        s_raw = B.T @ X
        S[fi] = sys_em.s_postprocess(float(f), s_raw)
    return S


def test_capabilities_and_version_single_source() -> None:
    caps = rfauto_helm_solver.capabilities()
    assert caps["engine"] == "rfauto-helm"
    assert caps["version"] == __version__
    assert caps["supports_fields"] is True
    assert caps["supports_adjoint_gradients"] is True
    assert caps["supports_progress_cb"] is True
    assert caps["supports_cancel_token"] is True
    assert caps["zero_silent_passivity_enforcement"] is True
    assert set(caps["adjoint_supported_cases"]) == {
        "wr90_3d_fem",
        "parallel_plate_3d",
        "cavity_2p5d",
        "prism_coupled_filter",
        "prism_microstrip_50ohm",
        "prism_stripline_50ohm",
        "prism_waveguide_cavity",
    }
    assert set(caps["adjoint_modes"]) == {
        "exact_operator_adjoint",
        "exact_3d_geometric_adjoint",
        "exact_2p5d_parametric_adjoint",
        "exact_prism_buffer_ring_adjoint",
    }


def test_ast_zero_vdot_in_geometric_adjoint_and_plugin() -> None:
    targets = [
        REPO_ROOT / "python" / "rfauto_helm" / "solver" / "geometric_adjoint.py",
        REPO_ROOT / "python" / "rfauto_helm" / "plugin.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "vdot"
        ]
        assert not hits, f"Forbidden .vdot attribute in {path.name} lines {hits}"


@pytest.mark.parametrize(
    ("order", "z_ref_ohm"),
    [
        (1, 50.0),
        (2, 50.0),
        (2, None),
    ],
)
def test_wr90_3d_geometric_adjoint_vs_centered_fd(order: int, z_ref_ohm: float | None) -> None:
    from rfauto_helm.fem.waveguide_3d_ports import build_wr90_waveguide_3d_fem

    freqs = np.array([9.0e9, 10.5e9, 11.8e9], dtype=np.float64)
    l0 = 0.040
    er0 = 1.25
    rec = rfauto_helm_solver.solve(
        {
            "case": "wr90_3d_fem",
            "freqs_hz": freqs,
            "order": order,
            "z_ref_ohm": z_ref_ohm,
            "nx": 2,
            "ny": 1,
            "nz": 3,
            "length_m": l0,
            "eps_r": er0,
        },
        compute_adjoint=True,
    )
    assert rec.engine_identity.version == __version__
    assert rec.convergence["adjoint"]["mode"] == "exact_3d_geometric_adjoint"
    assert rec.convergence["adjoint"]["supported"] is True

    dS_adj = rec.artifacts["adjoint_dS_dp"]
    grads_adj = rec.artifacts["gradients"]

    # Centered FD for length_m
    h_l = 1e-5 * l0
    sys_lp = build_wr90_waveguide_3d_fem(
        nx=2, ny=1, nz=3, order=order, length_m=l0 + h_l, eps_r=er0, z_ref_ohm=z_ref_ohm
    )
    sys_lm = build_wr90_waveguide_3d_fem(
        nx=2, ny=1, nz=3, order=order, length_m=l0 - h_l, eps_r=er0, z_ref_ohm=z_ref_ohm
    )
    S_lp = _solve_direct_s(sys_lp, freqs)
    S_lm = _solve_direct_s(sys_lm, freqs)
    dS_dL_fd = (S_lp - S_lm) / (2.0 * h_l)
    j_lp = float(np.mean(np.abs(S_lp[:, 0, 0]) ** 2))
    j_lm = float(np.mean(np.abs(S_lm[:, 0, 0]) ** 2))
    dj_dL_fd = (j_lp - j_lm) / (2.0 * h_l)

    assert _rel_err(dS_adj["length_m"], dS_dL_fd) < 1e-5
    if z_ref_ohm is not None:
        assert _rel_err(grads_adj["length_m"], dj_dL_fd) < 1e-5
    else:
        assert abs(grads_adj["length_m"] - dj_dL_fd) < 1e-5

    # Centered FD for eps_r
    h_e = 1e-5 * er0
    sys_ep = build_wr90_waveguide_3d_fem(
        nx=2, ny=1, nz=3, order=order, length_m=l0, eps_r=er0 + h_e, z_ref_ohm=z_ref_ohm
    )
    sys_em = build_wr90_waveguide_3d_fem(
        nx=2, ny=1, nz=3, order=order, length_m=l0, eps_r=er0 - h_e, z_ref_ohm=z_ref_ohm
    )
    S_ep = _solve_direct_s(sys_ep, freqs)
    S_em = _solve_direct_s(sys_em, freqs)
    dS_de_fd = (S_ep - S_em) / (2.0 * h_e)
    j_ep = float(np.mean(np.abs(S_ep[:, 0, 0]) ** 2))
    j_em = float(np.mean(np.abs(S_em[:, 0, 0]) ** 2))
    dj_de_fd = (j_ep - j_em) / (2.0 * h_e)

    assert _rel_err(dS_adj["eps_r"], dS_de_fd) < 1e-5
    if z_ref_ohm is not None:
        assert _rel_err(grads_adj["eps_r"], dj_de_fd) < 1e-5
    else:
        assert abs(grads_adj["eps_r"] - dj_de_fd) < 1e-5


def test_parallel_plate_3d_order2_adjoint_vs_centered_fd() -> None:
    from rfauto_helm.fem.waveguide_3d_ports import build_parallel_plate_3d_fem

    freqs = np.array([6.0e9, 10.0e9, 14.0e9], dtype=np.float64)
    l0 = 0.020
    er0 = 2.1
    rec = rfauto_helm_solver.solve(
        {
            "case": "parallel_plate_3d",
            "freqs_hz": freqs,
            "order": 2,
            "nx": 2,
            "ny": 1,
            "nz": 3,
            "length_m": l0,
            "eps_r": er0,
            "z_ref_ohm": 50.0,
        },
        compute_adjoint=True,
    )
    assert rec.convergence["adjoint"]["mode"] == "exact_3d_geometric_adjoint"
    dS_adj = rec.artifacts["adjoint_dS_dp"]
    grads_adj = rec.artifacts["gradients"]

    h_l = 1e-5 * l0
    S_lp = _solve_direct_s(
        build_parallel_plate_3d_fem(nx=2, ny=1, nz=3, order=2, length_m=l0 + h_l, eps_r=er0),
        freqs,
    )
    S_lm = _solve_direct_s(
        build_parallel_plate_3d_fem(nx=2, ny=1, nz=3, order=2, length_m=l0 - h_l, eps_r=er0),
        freqs,
    )
    dS_dL_fd = (S_lp - S_lm) / (2.0 * h_l)
    dj_dL_fd = float(np.mean(np.abs(S_lp[:, 0, 0]) ** 2) - np.mean(np.abs(S_lm[:, 0, 0]) ** 2)) / (
        2.0 * h_l
    )
    assert _rel_err(dS_adj["length_m"], dS_dL_fd) < 1e-5
    assert _rel_err(grads_adj["length_m"], dj_dL_fd) < 1e-5

    h_e = 1e-5 * er0
    S_ep = _solve_direct_s(
        build_parallel_plate_3d_fem(nx=2, ny=1, nz=3, order=2, length_m=l0, eps_r=er0 + h_e),
        freqs,
    )
    S_em = _solve_direct_s(
        build_parallel_plate_3d_fem(nx=2, ny=1, nz=3, order=2, length_m=l0, eps_r=er0 - h_e),
        freqs,
    )
    dS_de_fd = (S_ep - S_em) / (2.0 * h_e)
    dj_de_fd = float(np.mean(np.abs(S_ep[:, 0, 0]) ** 2) - np.mean(np.abs(S_em[:, 0, 0]) ** 2)) / (
        2.0 * h_e
    )
    assert _rel_err(dS_adj["eps_r"], dS_de_fd) < 1e-5
    assert _rel_err(grads_adj["eps_r"], dj_de_fd) < 1e-5


def test_cavity_2p5d_parametric_adjoint_vs_centered_fd() -> None:
    from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d

    freqs = np.array([8.5e9, 10.0e9, 11.5e9], dtype=np.float64)
    kw = {
        "nz": 80,
        "nx": 12,
        "a_m": 0.02286,
        "pml_cells": 20,
        "iris_eps": 14.0,
        "loss_tan": 1e-4,
        "pml_strength": 5.0,
    }
    rec = rfauto_helm_solver.solve(
        {"case": "cavity_2p5d", "freqs_hz": freqs, **kw},
        compute_adjoint=True,
    )
    assert rec.convergence["adjoint"]["mode"] == "exact_2p5d_parametric_adjoint"
    dS_adj = rec.artifacts["adjoint_dS_dp"]
    grads_adj = rec.artifacts["gradients"]

    # iris_eps FD
    h_ie = 1e-5 * kw["iris_eps"]
    S_ip = _solve_direct_s(
        build_high_q_iris_cavity_2p5d(**{**kw, "iris_eps": kw["iris_eps"] + h_ie}), freqs
    )
    S_im = _solve_direct_s(
        build_high_q_iris_cavity_2p5d(**{**kw, "iris_eps": kw["iris_eps"] - h_ie}), freqs
    )
    dS_di_fd = (S_ip - S_im) / (2.0 * h_ie)
    dj_di_fd = float(np.mean(np.abs(S_ip[:, 0, 0]) ** 2) - np.mean(np.abs(S_im[:, 0, 0]) ** 2)) / (
        2.0 * h_ie
    )
    assert _rel_err(dS_adj["iris_eps"], dS_di_fd) < 1e-5
    assert _rel_err(grads_adj["iris_eps"], dj_di_fd) < 1e-5

    # a_m FD
    h_a = 1e-5 * kw["a_m"]
    S_ap = _solve_direct_s(build_high_q_iris_cavity_2p5d(**{**kw, "a_m": kw["a_m"] + h_a}), freqs)
    S_am = _solve_direct_s(build_high_q_iris_cavity_2p5d(**{**kw, "a_m": kw["a_m"] - h_a}), freqs)
    dS_da_fd = (S_ap - S_am) / (2.0 * h_a)
    dj_da_fd = float(np.mean(np.abs(S_ap[:, 0, 0]) ** 2) - np.mean(np.abs(S_am[:, 0, 0]) ** 2)) / (
        2.0 * h_a
    )
    assert _rel_err(dS_adj["a_m"], dS_da_fd) < 1e-5
    assert _rel_err(grads_adj["a_m"], dj_da_fd) < 1e-5


@pytest.mark.parametrize("reciprocal", [True, False])
def test_operator_adjoint_reciprocal_and_nonreciprocal_vs_fd(reciprocal: bool) -> None:
    freqs = np.array([1.0e9, 1.5e9, 2.0e9], dtype=np.float64)
    p0 = 1.7
    q0 = 0.4

    def make_system(p: float, q: float) -> tuple[Any, np.ndarray, np.ndarray]:
        def asm(f_hz: float) -> sparse.csr_matrix:
            w = f_hz / 1.0e9
            base = np.array(
                [
                    [4.0 + p - w**2 - 0.3j, -0.5 + 0.1j, 0.2],
                    [-0.5 + 0.1j, 5.0 + 0.5 * p - w**2 - 0.4j, -0.3 + 0.2j],
                    [0.2, -0.3 + 0.2j, 6.0 - w**2 - 0.2j],
                ],
                dtype=np.complex128,
            )
            if not reciprocal:
                # Non-reciprocal gyrotropic off-diagonal coupling
                base[0, 1] += 0.35j
                base[1, 0] -= 0.35j
            return sparse.csr_matrix(base)

        B = np.array([[1.0 + 0.1 * q, 0.0], [0.0, 1.0], [0.2, 0.3]], dtype=np.complex128)
        C = np.array([[1.0 + 0.1 * q, 0.0], [0.0, 1.0], [0.2, 0.3]], dtype=np.complex128)
        return asm, B, C

    asm0, B0, C0 = make_system(p0, q0)
    dA_dp = sparse.csr_matrix(np.diag([1.0, 0.5, 0.0]).astype(np.complex128))
    dB_dq = np.array([[0.1, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.complex128)

    rec = rfauto_helm_solver.solve(
        {
            "freqs_hz": freqs,
            "assemble_fn": asm0,
            "rhs": B0,
            "obs": C0,
            "objective_grad_s": "s21_mag_l2",
            "param_derivatives": {
                "p": lambda _f: dA_dp,
                "q": {
                    "dA": sparse.csr_matrix((3, 3), dtype=np.complex128),
                    "dB": dB_dq,
                    "dC": dB_dq,
                },
            },
        },
        compute_adjoint=True,
    )
    meta = rec.convergence["adjoint"]
    assert meta["mode"] == "exact_operator_adjoint"
    assert meta["all_reciprocal"] is reciprocal
    assert (meta["extra_adjoint_solves"] == 0) is reciprocal

    def eval_s(p: float, q: float) -> np.ndarray:
        asm_pq, B_pq, C_pq = make_system(p, q)
        out = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
        for fi, f in enumerate(freqs):
            X = np.linalg.solve(asm_pq(float(f)).toarray(), B_pq)
            out[fi] = C_pq.T @ X
        return out

    h = 1e-6
    for pname, sp, sm in [
        ("p", eval_s(p0 + h, q0), eval_s(p0 - h, q0)),
        ("q", eval_s(p0, q0 + h), eval_s(p0, q0 - h)),
    ]:
        dS_fd = (sp - sm) / (2.0 * h)
        dj_fd = float(np.mean(np.abs(sp[:, 1, 0]) ** 2) - np.mean(np.abs(sm[:, 1, 0]) ** 2)) / (
            2.0 * h
        )
        assert _rel_err(rec.artifacts["adjoint_dS_dp"][pname], dS_fd) < 1e-6
        assert _rel_err(rec.artifacts["gradients"][pname], dj_fd) < 1e-6


def test_combline_cavity_honestly_reports_unsupported_adjoint() -> None:
    freqs = np.linspace(2.0e9, 2.2e9, 3, dtype=np.float64)
    rec = rfauto_helm_solver.solve(
        {"case": "combline_cavity", "freqs_hz": freqs},
        compute_adjoint=True,
    )
    assert rec.convergence["adjoint"]["mode"] == "unsupported_builtin_case"
    assert rec.convergence["adjoint"]["supported"] is False
    assert rec.convergence["adjoint"]["case"] == "combline_cavity"
    assert "gradients" not in rec.artifacts
    assert any("combline_cavity" in w for w in rec.warnings)


def test_assemble_fn_missing_param_derivatives_honest_reporting() -> None:
    K = sparse.diags([4.0, 5.0, 6.0], format="csr", dtype=np.complex128)
    M = sparse.eye(3, format="csr", dtype=np.complex128)
    rhs = np.array([[1.0], [0.5], [0.0]], dtype=np.complex128)
    rec = rfauto_helm_solver.solve(
        {
            "freqs_hz": np.array([1.0e9, 2.0e9]),
            "assemble_fn": lambda f: K - ((f / 1e9) ** 2 + 0.1j) * M,
            "rhs": rhs,
        },
        compute_adjoint=True,
    )
    assert rec.convergence["adjoint"]["mode"] == "missing_param_derivatives"
    assert rec.convergence["adjoint"]["supported"] is False
    assert "gradients" not in rec.artifacts


def test_progress_cb_and_cancel_token() -> None:
    freqs = np.linspace(8.2e9, 12.4e9, 15, dtype=np.float64)
    events: list[dict[str, Any]] = []

    rec = rfauto_helm_solver.solve(
        {
            "case": "cavity_2p5d",
            "freqs_hz": freqs,
            "nz": 60,
            "nx": 10,
            "pml_cells": 15,
        },
        progress_cb=lambda ev: events.append(dict(ev)),
    )
    assert rec.s_params.s_matrix.shape == (15, 2, 2)
    stages = {e["stage"] for e in events}
    assert "setup" in stages and "anchor" in stages and "complete" in stages
    required_keys = {"stage", "progress", "message", "iteration", "residual"}
    for ev in events:
        assert required_keys.issubset(ev.keys())
        assert 0.0 <= ev["progress"] <= 1.0

    # Pre-cancelled tokens (all supported interfaces)
    class _MethodToken:
        def is_cancelled(self) -> bool:
            return True

    class _AttrToken:
        cancelled = True

    evt_token = threading.Event()
    evt_token.set()

    for tok in (_MethodToken(), _AttrToken(), evt_token, lambda: True):
        with pytest.raises(SweepCancelledError):
            rfauto_helm_solver.solve(
                {"case": "cavity_2p5d", "freqs_hz": freqs, "nz": 60, "nx": 10, "pml_cells": 15},
                cancel_token=tok,
            )

    # Mid-sweep cancel triggered via progress_cb
    flag = {"stop": False}

    def _cb_cancel(ev: Any) -> None:
        if ev["stage"] == "anchor":
            flag["stop"] = True

    with pytest.raises(SweepCancelledError):
        rfauto_helm_solver.solve(
            {"case": "cavity_2p5d", "freqs_hz": freqs, "nz": 60, "nx": 10, "pml_cells": 15},
            progress_cb=_cb_cancel,
            cancel_token=lambda: flag["stop"],
        )


def test_tiny_2x2_assemble_fn_regression() -> None:
    """Regression: PradoveraMRI must not crash when snapshot matrix has rows < cols (2x2)."""
    freqs = np.linspace(1.0e9, 3.0e9, 7, dtype=np.float64)
    K = sparse.csr_matrix(np.array([[4.0 - 0.1j, -0.5], [-0.5, 5.0 - 0.1j]], dtype=np.complex128))
    M = sparse.eye(2, format="csr", dtype=np.complex128)
    rhs = np.eye(2, dtype=np.complex128)
    rec = rfauto_helm_solver.solve(
        {
            "freqs_hz": freqs,
            "assemble_fn": lambda f: K - (f / 1.0e9) ** 2 * M,
            "rhs": rhs,
        }
    )
    assert rec.s_params.s_matrix.shape == (7, 2, 2)
    assert np.all(np.isfinite(rec.s_params.s_matrix))
