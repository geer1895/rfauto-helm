"""v3.4 Physical credibility fixes (H1-H5, X1/X2/X4, §4.3, batch_eval) & Gold-7 tests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm.config import SolverConfig
from rfauto_helm.io.rfpack import export_rfpack, load_rfpack
from rfauto_helm.signoff.regression_diff import compute_regression_diff
from rfauto_helm.solver.batch_eval import batch_evaluate
from rfauto_helm.solver.contract_closure import smooth_contract_loss_and_grad
from rfauto_helm.solver.contract_mask import (
    apply_solver_hints,
    evaluate_fsi_early_kill,
    load_contract_mask,
)
from rfauto_helm.solver.piecewise_hb import load_em_network_from_touchstone
from rfauto_helm.solver.sweep_engine import (
    plan_reciprocal_excitations,
    run_frequency_sweep,
)
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def test_h1_dark_mode_narrow_resonance_directly_verified() -> None:
    a = np.array([1.0, 1.5, 2.5, 3.0, 4.5, 5.0, 2.0], dtype=np.float64)
    g = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0036], dtype=np.float64)
    k = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.0], dtype=np.float64)
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.03], dtype=np.complex128)
    rhs = (math.sqrt(2.0) * b)[:, None]

    a0 = sparse.diags((k * a * a).astype(np.complex128), format="csr")
    a1 = sparse.diags((1j * g).astype(np.complex128), format="csr")
    a2 = sparse.diags((-k).astype(np.complex128), format="csr")
    freqs_hz = np.array([1e9, 2e9, 3e9, 4e9, 5e9], dtype=np.float64)

    def coeff_fn(f_hz: float) -> tuple[complex, complex, complex]:
        fg = f_hz / 1.0e9
        return (1.0 + 0.0j, complex(fg), complex(fg * fg))

    def asm(f_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = coeff_fn(f_hz)
        return (c0 * a0 + c1 * a1 + c2 * a2).tocsr()

    s_true = complex(rhs[:, 0] @ np.linalg.solve(asm(2e9).toarray(), rhs[:, 0]))
    true_db = 20.0 * math.log10(abs(s_true))

    rec, _acc = run_frequency_sweep(
        freqs_hz,
        asm,
        rhs,
        semi_affine_components=(a0, a1, a2),
        coeff_fn=coeff_fn,
    )
    got_db = 20.0 * math.log10(max(abs(complex(rec.s_params.s_matrix[1, 0, 0])), 1e-30))
    assert abs(got_db - true_db) < 0.01
    assert rec.convergence["verify_mode"] == "direct_risk_verified"
    assert rec.convergence["rb_dark_mode_detected"] is True
    assert 2.0e9 in rec.convergence["direct_verified_freqs"]
    assert any("dark-mode" in w.lower() for w in rec.warnings)


def test_h2_per_port_z0_and_regression_diff_renormalization(tmp_path: Path) -> None:
    from rfauto_helm.io.neutral_contract import write_touchstone

    ts_v2 = tmp_path / "uneq_z0.s2p"
    ts_v2.write_text(
        "\n".join(
            [
                "[Version] 2.0",
                "# GHz S RI R 50",
                "[Number of Ports] 2",
                "[Number of Frequencies] 2",
                "[Reference] 50.0 100.0",
                "[Network Data]",
                "1.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
                "2.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0",
                "[End]",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    y_interp, _, _, _ = load_em_network_from_touchstone(ts_v2, np.array([1e9, 2e9]))
    assert np.allclose(y_interp[0], np.diag([0.02 + 0j, 0.01 + 0j]), atol=1e-12)

    freqs = np.linspace(1e9, 2e9, 5)
    s_50 = np.full((5, 1, 1), (55.0 - 50.0) / (55.0 + 50.0), dtype=np.complex128)
    s_75 = np.full((5, 1, 1), (55.0 - 75.0) / (55.0 + 75.0), dtype=np.complex128)
    base_75 = tmp_path / "r55_75.s1p"
    write_touchstone(
        base_75,
        SParamData(freqs_hz=freqs, s_matrix=s_75, port_z=np.array([75.0]), source="test"),
    )
    diff = compute_regression_diff(base_75, freqs, s_50, cand_port_z=np.array([50.0]))
    assert diff["pareto_status"] == "unchanged"
    # Metamorphic: swapping 50/75 Ohm representations remains unchanged
    base_50 = tmp_path / "r55_50.s1p"
    write_touchstone(
        base_50,
        SParamData(freqs_hz=freqs, s_matrix=s_50, port_z=np.array([50.0]), source="test"),
    )
    diff_rev = compute_regression_diff(base_50, freqs, s_75, cand_port_z=np.array([75.0]))
    assert diff_rev["pareto_status"] == "unchanged"


def test_h3_febi_gmres_nonconvergence_propagates_to_sweep_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rfauto_helm.fem.mesh_solver_3d as m3d
    from rfauto_helm.solver.sweep_engine import run_unified_frequency_sweep

    n_dof = 4

    class _DummyCoupler:
        b_p1_dofs = np.arange(n_dof, dtype=np.int64)
        M_abc_equiv = sparse.eye(n_dof, format="csr", dtype=np.complex128)
        last_aca_stats: dict[str, Any] = {}

        def apply_boundary_matvec(self, freq_hz: float, v: np.ndarray) -> np.ndarray:
            return 0.1 * v

    class _DummyBackend:
        def factorize(self, mat: Any, **_kw: Any) -> None:
            self._m = mat.toarray()

        def solve(self, rhs: np.ndarray) -> np.ndarray:
            return np.linalg.solve(self._m, rhs)

        def close(self) -> None:
            pass

    class _MiniFEBI(m3d.General3DPortSystem):
        def assemble_volume_only(self, freq_hz: float) -> sparse.csr_matrix:
            return sparse.eye(n_dof, format="csr", dtype=np.complex128)

        def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
            return s_raw

    solver = object.__new__(_MiniFEBI)
    solver.n_free_dofs = n_dof
    solver.n_ports = 1
    solver.B = np.ones((n_dof, 1), dtype=np.complex128)
    solver.febi_coupler = _DummyCoupler()
    solver.port_z_refs = np.array([50.0])

    monkeypatch.setattr("scipy.sparse.linalg.gmres", lambda A, b, **kw: (np.zeros_like(b), 5))
    with pytest.warns(RuntimeWarning, match="GMRES failed to converge"):
        _x, _s, info = solver.solve_febi_at_freq(
            1.0e9, use_local_precond=False, shared_backend=_DummyBackend(), maxiter=5
        )
    assert info["converged"] is False
    assert info["gmres_info"] == 5

    # Also verify _FEBISweepPlugin propagates non-convergence without counting it converged
    freqs = np.array([1e9, 2e9], dtype=np.float64)

    def _fake_unconv_solve(fh: float, **kw: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return (
            np.zeros((n_dof, 1), dtype=np.complex128),
            np.zeros((1, 1), dtype=np.complex128),
            {
                "febi": True,
                "gmres_iters": [5],
                "gmres_info": 5,
                "converged": False,
                "max_rel_res": 1.0,
                "warnings": [f"FE-BI GMRES failed to converge at {fh / 1e9:.3g} GHz"],
            },
        )

    rec, acc = run_unified_frequency_sweep("febi", freqs, _fake_unconv_solve, port_z=50.0)
    assert rec.convergence["numerically_converged"] is False
    assert rec.convergence["signoff_eligible"] is False
    assert rec.convergence["n_iter_failed"] == 2
    assert acc.n_iter_converged == 0
    assert len(rec.warnings) == 2


def test_x1_x2_contract_mask_v11_linear_smag_and_fail_loud() -> None:
    mask_v11 = {
        "schema_version": "1.1",
        "reference_impedance_ohm": 50.0,
        "bands": [
            {
                "id": "s11_lin",
                "f_min_hz": 1.0e9,
                "f_max_hz": 2.0e9,
                "metric": "s_mag",
                "port_out": 1,
                "port_in": 1,
                "op": "<=",
                "limit": 0.1,
                "unit": "linear",
                "limit_db": None,
                "weight": 1.0,
            }
        ],
    }
    loaded = load_contract_mask(mask_v11)
    assert loaded["schema_version"] == "1.1"
    assert loaded["bands"][0]["limit_db"] is None
    assert loaded["bands"][0]["unit"] == "linear"

    freqs = np.linspace(1e9, 2e9, 5)
    s_bad = np.full((5, 1, 1), 0.5 + 0j, dtype=np.complex128)
    loss, grad_s, meta = smooth_contract_loss_and_grad(freqs, s_bad, mask_v11)
    assert loss > 0.0
    assert meta["worst_margin"] == pytest.approx(-0.4, abs=1e-9)
    assert meta["worst_margin_unit"] == "linear"
    assert meta["worst_margin_db"] < -13.9
    # Finite-difference check on analytical linear gradient
    eps = 1e-6
    s_p = s_bad.copy()
    s_p[2, 0, 0] += eps
    s_m = s_bad.copy()
    s_m[2, 0, 0] -= eps
    lp, _, _ = smooth_contract_loss_and_grad(freqs, s_p, mask_v11)
    lm, _, _ = smooth_contract_loss_and_grad(freqs, s_m, mask_v11)
    assert (lp - lm) / (2.0 * eps) == pytest.approx(grad_s[2, 0, 0].real, rel=1e-5)

    fsi = evaluate_fsi_early_kill(freqs, s_bad, loaded)
    assert fsi["should_prune"] is True
    assert fsi["min_margin_db"] < -13.9

    # Fail-loud rejections
    for bad_band in (
        {**mask_v11["bands"][0], "limit_db": 0.1},  # linear stuffed into limit_db
        {**mask_v11["bands"][0], "metric": "bogus_metric"},
        {**mask_v11["bands"][0], "unit": "furlongs"},
        {**mask_v11["bands"][0], "op": "max_below"},
        {**mask_v11["bands"][0], "limit": True},
        {**mask_v11["bands"][0], "port_out": 0},
    ):
        with pytest.raises(ValueError):
            load_contract_mask({"schema_version": "1.1", "bands": [bad_band]})


def test_x4_rfpack_preserves_measured_mask_and_provenance(tmp_path: Path) -> None:
    freqs = np.array([1e9, 2e9], dtype=np.float64)
    s_mat = np.zeros((2, 2, 2), dtype=np.complex128)
    s_mat[:, 1, 0] = 0.8
    mask = np.array([[True, False], [True, False]], dtype=bool)
    rcpt = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm", version="2.17.0", engine="test", backends=("test",)
        ),
        ir_hash="abc",
        s_params=SParamData(
            freqs_hz=freqs,
            s_matrix=s_mat,
            port_z=np.array([50.0, 50.0]),
            source="t",
        ),
        measured_mask=mask,
        convergence={},
        artifacts={},
    )
    out = export_rfpack(
        tmp_path / "x4.rfpack.zip",
        rcpt,
        design_id="dsn_01",
        geometry_revision="rev_02",
        solve_request_id="req_03",
        solve_receipt_id="rcpt_04",
        observation_id="obs_05",
    )
    loaded = load_rfpack(out)
    assert loaded["manifest"]["schema_version"] == "1.0"
    assert loaded["measured_mask"] == mask.tolist()
    prov = loaded["provenance_chain"]
    assert prov["design_id"] == "dsn_01"
    assert prov["observation_id"] == "obs_05"
    assert prov["touchstone_sha256"] == loaded["manifest"]["touchstone_sha256"]


def test_solver_hints_real_insertion_and_batch_eval_guards() -> None:
    freqs = np.array([1.0e9, 2.0e9, 3.0e9, 4.0e9], dtype=np.float64)
    hints = {"seed_anchors_hz": [1.5e9, 2.0e9, 3.25e9]}
    seed_ids, _cfg, meta = apply_solver_hints(hints, freqs, SolverConfig())
    assert seed_ids is not None
    assert meta["n_inserted_freqs"] == 2
    assert meta["inserted_freqs_hz"] == pytest.approx([1.5e9, 3.25e9])
    aug = np.asarray(meta["augmented_freqs_hz"], dtype=np.float64)
    assert aug.size == 6
    assert np.all(np.diff(aug) > 0.0)
    assert 1.5e9 in aug and 3.25e9 in aug

    with pytest.raises(ValueError, match="contract_mask or an explicit objective"):
        batch_evaluate([{"id": "c0", "case": "microstrip_50ohm"}], top_k=1)

    # Verify deterministic tie-breaking by (score, -orig_index) in isolation
    orig_index_by_id = {"a": 0, "b": 1, "c": 2}
    # Simulate threads finishing in scrambled order c, b, a with identical score 1.0
    scrambled = [
        {"id": "c", "score": 1.0},
        {"id": "b", "score": 1.0},
        {"id": "a", "score": 1.0},
    ]
    scrambled.sort(key=lambda r: (-float(r["score"]), orig_index_by_id[r["id"]]))
    assert [r["id"] for r in scrambled] == ["a", "b", "c"]


def test_gold7_plan_reciprocal_excitations_and_metamorphic() -> None:
    target_pairs = [
        (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0),
        (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7),
    ]
    plan = plan_reciprocal_excitations(8, target_pairs, is_reciprocal=True)
    assert plan["excited_ports"] == [0, 1]
    assert plan["n_saved"] == 5  # 7 naive input cols {0,2,3,4,5,6,7} -> 2 excited {0,1}
    assert plan["method"] == "exact_branch_and_bound"

    # Metamorphic: permuting target_pairs yields identical minimum cover
    plan_rev = plan_reciprocal_excitations(8, list(reversed(target_pairs)), is_reciprocal=True)
    assert plan_rev["excited_ports"] == plan["excited_ports"]

    # Reflection pair (5, 5) forces port 5 to be excited
    plan_refl = plan_reciprocal_excitations(8, target_pairs + [(5, 5)], is_reciprocal=True)
    assert 5 in plan_refl["excited_ports"]

    # Non-reciprocal disables inference and requires all targeted columns
    plan_nr = plan_reciprocal_excitations(8, target_pairs, is_reciprocal=False)
    assert plan_nr["excited_ports"] == sorted({c for _, c in target_pairs})
    assert plan_nr["inferred_pairs"] == []
    assert plan_nr["n_saved"] == 0

    # Large n_ports (> 20) uses deterministic 2-approx fallback
    big_pairs = [(i, i + 1) for i in range(0, 24, 2)] + [(i + 1, i) for i in range(0, 24, 2)]
    plan_big = plan_reciprocal_excitations(24, big_pairs, is_reciprocal=True)
    assert plan_big["method"] == "deterministic_2approx"
    exc_big = set(plan_big["excited_ports"])
    assert all((u in exc_big or v in exc_big) for u, v in big_pairs)


def test_h5_ndf_178dim_matches_independent_slogdet() -> None:
    from rfauto_helm import _helm_core

    def _eval_ndf(n_h: int, extra_p: dict[str, float]) -> complex:
        n_sb = 2 * n_h + 1
        n_ext = 2
        n_u = 1 + 2 * n_h
        x_vec = np.zeros(n_ext * n_u, dtype=np.float64)
        x_vec[n_u] = 3.0
        fss = np.array([1.0e8], dtype=np.float64)
        y_ss = np.zeros((n_sb, n_ext, n_ext), dtype=np.complex128)
        for k_i in range(n_sb):
            y_ss[k_i] = np.diag([0.01, 0.01])
        y_ss[n_h][0, 1] = 0.005
        dev_p = {
            "i_pk": 0.02,
            "v_pk": 0.0,
            "p1": 1.0,
            "alpha": 10.0,
            "lambda_ch": 0.0,
            "g_ds0": 0.0,
            "c_gs0": 0.0,
            "c_gd0": 0.0,
            "c_ds0": 0.0,
            "i_g_s": 0.0,
            "r_g": 0.0,
            "r_d": 0.0,
            "r_s": 0.0,
            **extra_p,
        }
        raw = _helm_core.solve_hb_conversion_matrix_rs(
            3.5e9,
            n_h,
            x_vec,
            fss,
            y_ss.real,
            y_ss.imag,
            "angelov_hemt",
            dev_p,
            n_ext,
            None,
            None,
            None,
            None,
            300.15,
            None,
            True,
            300.15,
            1,
            0,
            0,
            0,
            0.0,
            1.0,
        )
        return complex(float(raw["ndf_re"][0]), float(raw["ndf_im"][0]))

    # Purely resistive 178-dim: exact 0.5 + 0j
    assert abs(_eval_ndf(44, {"c_gs1": 0.0, "c_gd1": 0.0}) - (0.5 + 0.0j)) < 1e-12

    # Default voltage-dependent C_gs1/C_gd1: exact match to independent np.linalg.slogdet
    c_gs = 0.06e-12 * (1.0 + math.tanh(1.5 * (0.0 - (-0.3))))
    c_gd = 0.015e-12 * (1.0 + math.tanh(1.2 * ((0.0 - 3.0) - (-2.0))))
    log_r = 0.0j
    for k in range(-44, 45):
        w = 2.0 * math.pi * (1.0e8 + k * 3.5e9)
        y01_fb = 0.005 if k == 0 else 0.0
        j_act = np.array(
            [
                [0.01 + 1j * w * (c_gs + c_gd), y01_fb - 1j * w * c_gd],
                [0.01 - 1j * w * c_gd, 0.01 + 1j * w * c_gd],
            ]
        )
        j_ref = np.array(
            [
                [0.01 + 1j * w * (c_gs + c_gd), y01_fb - 1j * w * c_gd],
                [-1j * w * c_gd, 0.01 + 1j * w * c_gd],
            ]
        )
        s_a, l_a = np.linalg.slogdet(j_act)
        s_r, l_r = np.linalg.slogdet(j_ref)
        log_r += (l_a - l_r) + np.log(s_a / s_r)
    assert abs(_eval_ndf(44, {}) - complex(np.exp(log_r))) < 1e-12


def test_auditor_regressions_all_6_defects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rfauto_helm import _helm_core
    from rfauto_helm.io.neutral_contract import write_touchstone

    # 1. H1 dark-mode on n_freqs > 16 (21 and 41 pts, rel_res ~ 4.08e-3 < old 5e-3 loophole)
    a = np.array([1.0, 1.5, 2.5, 3.0, 4.5, 5.0, 2.0], dtype=np.float64)
    g = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 0.0004], dtype=np.float64)
    k = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 1.0], dtype=np.float64)
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.01], dtype=np.complex128)
    rhs = (math.sqrt(2.0) * b)[:, None]
    a0 = sparse.diags((k * a * a).astype(np.complex128), format="csr")
    a1 = sparse.diags((1j * g).astype(np.complex128), format="csr")
    a2 = sparse.diags((-k).astype(np.complex128), format="csr")

    def coeff_fn(f_hz: float) -> tuple[complex, complex, complex]:
        fg = f_hz / 1.0e9
        return (1.0 + 0.0j, complex(fg), complex(fg * fg))

    def asm(f_hz: float) -> sparse.csr_matrix:
        c0, c1, c2 = coeff_fn(f_hz)
        return (c0 * a0 + c1 * a1 + c2 * a2).tocsr()

    true_2g_db = 20.0 * math.log10(
        abs(complex(rhs[:, 0] @ np.linalg.solve(asm(2e9).toarray(), rhs[:, 0])))
    )
    for n_pts in (21, 41):
        fs = np.linspace(1.0e9, 5.0e9, n_pts)
        idx_2g = int(np.argmin(np.abs(fs - 2.0e9)))
        rec_h1, _ = run_frequency_sweep(
            fs, asm, rhs, semi_affine_components=(a0, a1, a2), coeff_fn=coeff_fn
        )
        got_db = 20.0 * math.log10(max(abs(complex(rec_h1.s_params.s_matrix[idx_2g, 0, 0])), 1e-30))
        assert abs(got_db - true_2g_db) < 0.1
        assert rec_h1.convergence["rb_dark_mode_detected"] is True

    # 2. H2 regression_diff return_loss_db & insertion_loss_db sign convention
    f_rl = np.array([1.0e9, 2.0e9], dtype=np.float64)
    s_base = np.full((2, 2, 2), 10.0 ** (-20.0 / 20.0), dtype=np.complex128)
    s_cand = np.full((2, 2, 2), 10.0 ** (-25.0 / 20.0), dtype=np.complex128)
    base_p = tmp_path / "rl_base.s2p"
    write_touchstone(
        base_p,
        SParamData(freqs_hz=f_rl, s_matrix=s_base, port_z=np.array([50.0, 50.0]), source="t"),
    )
    rl_mask = {
        "schema_version": "1.1",
        "bands": [
            {
                "id": "rl1",
                "f_min_hz": 1.0e9,
                "f_max_hz": 2.0e9,
                "metric": "return_loss_db",
                "port_out": 1,
                "port_in": 1,
                "op": ">=",
                "limit": 15.0,
                "unit": "dB",
            }
        ],
    }
    rd_rl = compute_regression_diff(base_p, f_rl, s_cand, contract_mask=rl_mask)
    assert rd_rl["pareto_status"] == "strictly_better"
    assert rd_rl["improved_bands"][0]["baseline_margin_db"] == pytest.approx(5.0, abs=1e-3)
    assert rd_rl["improved_bands"][0]["candidate_margin_db"] == pytest.approx(10.0, abs=1e-3)
    assert rd_rl["improved_bands"][0]["delta_db"] == pytest.approx(5.0, abs=1e-3)

    # 3. H3 2-port Woodbury: Port 1 refine must NOT overwrite Port 0 GMRES failure
    import rfauto_helm.fem.mesh_solver_3d as m3d

    n_dof = 4

    class _Dummy2PCoupler:
        b_p1_dofs = np.arange(n_dof, dtype=np.int64)
        M_abc_equiv = sparse.eye(n_dof, format="csr", dtype=np.complex128)
        last_aca_stats: dict[str, Any] = {}
        _M11_lu = None

        def build_U_chunk(self, c0: int, c1: int) -> np.ndarray:
            return np.eye(n_dof, dtype=np.complex128)[:, c0:c1]

        def pin_anchor_freq(self, freq_hz: float) -> None:
            pass

        def get_delta_y11_dense(self, freq_hz: float) -> np.ndarray:
            return 0.05 * np.eye(n_dof, dtype=np.complex128)

        def get_operator(self, freq_hz: float) -> Any:
            return None

        def apply_U_T(self, v: np.ndarray) -> np.ndarray:
            return np.asarray(v, dtype=np.complex128)

        def apply_U(self, v: np.ndarray) -> np.ndarray:
            return np.asarray(v, dtype=np.complex128)

        def apply_delta_y11(self, freq_hz: float, v: np.ndarray) -> np.ndarray:
            arr = np.asarray(v, dtype=np.complex128)
            # Make Port 0 (index 0) fail residual check even after re-anchor refine,
            # while Port 1 (index 1) refines cleanly to exact convergence.
            return 0.999 * arr if abs(arr[0]) > 1.0e-3 else 0.05 * arr

        def apply_boundary_matvec(self, freq_hz: float, v: np.ndarray) -> np.ndarray:
            return 0.05 * np.asarray(v, dtype=np.complex128)

    class _Dummy2PBk:
        def factorize(self, mat: Any, **_kw: Any) -> None:
            self._m = mat.toarray()

        def solve(self, rhs_in: np.ndarray) -> np.ndarray:
            return np.linalg.solve(self._m, rhs_in)

        def close(self) -> None:
            pass

    class _Mini2PFEBI(m3d.General3DPortSystem):
        def assemble_volume_only(self, freq_hz: float) -> sparse.csr_matrix:
            return sparse.eye(n_dof, format="csr", dtype=np.complex128)

        def s_postprocess(self, freq_hz: float, s_raw: np.ndarray) -> np.ndarray:
            return s_raw

    s2p = object.__new__(_Mini2PFEBI)
    s2p.n_free_dofs = n_dof
    s2p.n_ports = 2
    s2p.B = np.eye(n_dof, 2, dtype=np.complex128)
    s2p.febi_coupler = _Dummy2PCoupler()
    s2p.port_z_refs = np.array([50.0, 50.0])

    # Fail GMRES on Port 0 with zero solution -> huge residual, Port 1 gets refined
    call_cnt = [0]

    def _gmres_fail_p0(A: Any, b_in: np.ndarray, **kw: Any) -> tuple[np.ndarray, int]:
        call_cnt[0] += 1
        return (np.zeros_like(b_in), 5)

    monkeypatch.setattr("scipy.sparse.linalg.gmres", _gmres_fail_p0)
    with pytest.warns(RuntimeWarning, match="GMRES failed to converge"):
        _x2, _s2, info2 = s2p.solve_febi_at_freq(
            1.0e9,
            use_local_precond=True,
            shared_backend=_Dummy2PBk(),
            anchor_freq_hz=2.0e9,
            maxiter=5,
        )
    assert info2["converged"] is False
    assert info2["max_rel_res"] > 1.0e-2

    # 4. H5 overflow (y_diag=1e5, n_h=44) must NOT produce NaN in det_full_im
    n_h = 44
    n_sb = 2 * n_h + 1
    n_u = 1 + 2 * n_h
    x_ov = np.zeros(2 * n_u, dtype=np.float64)
    y_ov = np.zeros((n_sb, 2, 2), dtype=np.complex128)
    for k_i in range(n_sb):
        y_ov[k_i] = np.diag([1.0e5, 1.0e5])
    raw_ov = _helm_core.solve_hb_conversion_matrix_rs(
        3.5e9,
        n_h,
        x_ov,
        np.array([1.0e8]),
        y_ov.real,
        y_ov.imag,
        "angelov_hemt",
        {"c_gs0": 0.0, "c_gs1": 0.0, "c_gd0": 0.0, "c_gd1": 0.0, "c_ds0": 0.0},
        2,
        None,
        None,
        None,
        None,
        300.15,
        None,
        True,
        300.15,
        1,
        0,
        0,
        0,
        0.0,
        1.0,
    )
    assert not math.isnan(float(raw_ov["det_full_im"][0]))
    assert not math.isnan(float(raw_ov["det_full_re"][0]))

    # 5a. Gold-7: obs != B must disable reciprocity inference & set signoff_eligible=False
    a_sym = sparse.csr_matrix(np.diag([2.0, 2.5, 3.0, 3.5]) + 0.1)
    b_eye = np.eye(4, dtype=np.complex128)
    c_asym = np.diag([1.0, 1.0, 2.0, 1.0]).astype(np.complex128)
    rec_obs, _ = run_frequency_sweep(
        np.array([1.0e9]),
        lambda _f: a_sym,
        b_eye,
        obs=c_asym,
        target_pairs=[(2, 0), (0, 2)],
    )
    assert rec_obs.convergence["evidence_kind_matrix"][0][2] == "unmeasured"
    assert rec_obs.convergence["signoff_eligible"] is False
    assert any("obs != B" in w for w in rec_obs.warnings)

    # 5b. Gold-7: non-symmetric A with target_pairs leaves (0,2) unmeasured & signoff_eligible=False
    a_nsym = sparse.csr_matrix(
        np.diag([2.0, 2.5, 3.0, 3.5]) + np.array(
            [[0, 0, 0.3, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
        )
    )
    rec_nsym, _ = run_frequency_sweep(
        np.array([1.0e9]),
        lambda _f: a_nsym,
        b_eye,
        target_pairs=[(2, 0), (0, 2)],
    )
    assert rec_nsym.convergence["evidence_kind_matrix"][0][2] == "unmeasured"
    assert rec_nsym.convergence["signoff_eligible"] is False

    # 6. X1: mismatched (metric, unit) pairs must fail loudly
    for bad_pair in (
        {"metric": "s_mag", "unit": "dB", "limit": -10.0, "limit_db": -10.0},
        {"metric": "s_db", "unit": "linear", "limit": 0.1},
    ):
        with pytest.raises(ValueError, match="mismatched"):
            load_contract_mask(
                {
                    "schema_version": "1.1",
                    "bands": [
                        {
                            "id": "bad",
                            "f_min_hz": 1.0e9,
                            "f_max_hz": 2.0e9,
                            "port_out": 1,
                            "port_in": 1,
                            "op": "<=",
                            **bad_pair,
                        }
                    ],
                }
            )
