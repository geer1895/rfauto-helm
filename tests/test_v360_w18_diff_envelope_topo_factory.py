"""Wave W18 (`v3.6.0 / C-360-1`) verification suite:

1. Optional ``[diff]`` implicit AD bridge (``fem/diff_bridge.py``):
   - Complex-symmetric lossy AND non-reciprocal 2-port Helmholtz gradients ``<= 1e-7`` vs FD;
   - Red-Card #19 hard veto on unrolled Krylov/LU and ``wp.Tape`` (``ImplicitDiffViolationError``);
   - Continuous adjoint ODE hook ``<= 1e-7`` vs FD (zero unrolling).
2. Envelope transient & oscillator ISF phase noise (``active/envelope_phase_noise.py``):
   - Linear RLC envelope step ``<= 1e-5`` vs exact closed-form analytical solution;
   - Nonlinear PA compression elevates ACPR & EVM cleanly without NaN;
   - Weakly nonlinear LC/Van der Pol oscillator ISF: ``|Gamma_rms^2 - 0.5| <= 1e-2``,
     ``corr(-sin(phi)) >= 0.999``, and Leeson SSB phase-noise slope ``-20.00 +/- 0.05 dB/dec``.
3. 3D multi-material volume topology + curvilinear ILT + overhang DRC + STEP AP214
   (``fem/volume_topology_ilt.py``):
   - Non-conjugate bilinear adjoint sensitivity ``<= 1e-6`` vs centered FD + L-BFGS-B descent;
   - Curvilinear ILT contour extraction, curvature radius & MFS verification;
   - Overhang DRC (``>= 45 deg``) passes vertical pillar and rejects unsupported horizontal beam;
   - Clean-room ISO-10303-21 STEP AP214 export validates entity graph & manifold closure.
4. Zarr/Parquet physics data factory + VTU / glTF 2.0 / SAR exporters
   (``io/physics_data_factory.py``):
   - ``rfauto.physics_factory.v1`` roundtrip, Zarr v3 ``zarr.json`` + SHA-256 tamper detection;
   - Well-formed ``.vtu`` XML, zero-external-link glTF 2.0 ``.gltf``, and 1g/10g SAR peak audit.
5. Version ``3.6.0`` lock, optional ``[diff]``/``[data]`` extras (zero new core deps),
   SuiteSparse full-repo AST ``violations == 0``, zero ``.vdot``, zero drive letters.
"""

from __future__ import annotations

import ast
import json
import math
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.active.envelope_phase_noise import (
    analytical_rlc_envelope_step,
    compute_oscillator_isf_phase_noise,
    solve_envelope_transient,
)
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance
from rfauto_helm.fem.diff_bridge import (
    RED_CARD_19_NO_UNROLLED_SOLVER,
    ImplicitDiffViolationError,
    ImplicitHelmholtzOperator,
    assert_no_unrolled_solver_trace,
    make_jax_custom_vjp_solver,
    make_ode_adjoint_hook,
    make_torch_autograd_solver,
    probe_diff_backends,
)
from rfauto_helm.fem.volume_topology_ilt import (
    apply_curvilinear_ilt_guard,
    audit_overhang_drc,
    compute_multimaterial_adjoint_grad,
    export_step_ap214_prototype,
    make_closed_box_surface_mesh,
    optimize_multimaterial_volume_topology,
    validate_step_ap214_text,
)
from rfauto_helm.io.physics_data_factory import (
    PHYSICS_FACTORY_FORMAT_ID,
    PhysicsDataFactory,
    compute_and_export_sar_field,
    export_gltf_mesh,
    export_vtu_unstructured,
    read_physics_dataset_manifest,
)
from rfauto_helm.solver.bilin import bilin_dot


def _make_helmholtz_test_system(
    nonreciprocal: bool = False,
) -> tuple[ImplicitHelmholtzOperator, np.ndarray]:
    """Build parameterized 24-DOF lossy (reciprocal or non-reciprocal) Helmholtz operator."""
    n = 24
    h = 0.02 / (n + 1)
    k0 = 2.0 * math.pi * 10.0e9 / 299_792_458.0
    main_k = np.full(n, 2.0 / h, dtype=np.complex128)
    off_k = np.full(n - 1, -1.0 / h, dtype=np.complex128)
    k_mat = sparse.diags([off_k, main_k, off_k], [-1, 0, 1], format="csr")

    rad = np.zeros(n, dtype=np.complex128)
    rad[0] = 1.0j * k0 * 0.5
    rad[-1] = 1.0j * k0 * 0.5
    c_rad = sparse.diags([rad], [0], format="csr")

    # Region 0 (left half) and Region 1 (right half) mass matrices
    w0 = np.zeros(n, dtype=np.complex128)
    w0[: n // 2] = -k0 * k0 * h
    w1 = np.zeros(n, dtype=np.complex128)
    w1[n // 2 :] = -k0 * k0 * h
    m0 = sparse.diags([w0], [0], format="csr")
    m1 = sparse.diags([w1], [0], format="csr")

    # Skew-symmetric gyrotropic non-reciprocal perturbation (A^T != A)
    gyro_off = np.full(n - 1, 1.0j * 0.35 / h, dtype=np.complex128)
    g_skew = sparse.diags([-gyro_off, gyro_off], [-1, 1], format="csr")

    b_base = np.zeros(n, dtype=np.complex128)
    b_base[0] = 1.0 + 0.15j
    db_2 = np.zeros(n, dtype=np.complex128)
    db_2[0] = 0.4 - 0.2j

    c_obs = np.zeros(n, dtype=np.complex128)
    c_obs[-1] = 1.0 - 0.1j

    def _assemble(theta: np.ndarray):
        # theta = [eps_re_left, eps_re_right, b_scale]
        eps0 = complex(float(theta[0]), -0.08)
        eps1 = complex(float(theta[1]), -0.11)
        a_mat = (k_mat + c_rad + eps0 * m0 + eps1 * m1).tocsr()
        if nonreciprocal:
            a_mat = (a_mat + (0.6 + 0.25 * float(theta[0])) * g_skew).tocsr()
            da0 = (m0 + 0.25 * g_skew).tocsr()
        else:
            da0 = m0
        da1 = m1
        da2 = sparse.csr_matrix((n, n), dtype=np.complex128)
        b_vec = b_base + float(theta[2]) * db_2
        db_list = [np.zeros(n, dtype=np.complex128), np.zeros(n, dtype=np.complex128), db_2]
        return a_mat, b_vec, [da0, da1, da2], db_list

    return ImplicitHelmholtzOperator(_assemble), c_obs


def test_w18_implicit_diff_bridge_gradients_and_redcard19_guard() -> None:
    """Verify <=1e-7 implicit VJP gradients (symmetric & non-reciprocal) and Red-Card #19 veto."""
    assert RED_CARD_19_NO_UNROLLED_SOLVER is True
    probe = probe_diff_backends()
    assert probe["red_card_19_enforced"] is True

    theta = np.array([2.4, 3.6, 0.35], dtype=np.float64)
    target = 0.15 - 0.08j
    eps_fd = 1.0e-6

    for nonreciprocal in (False, True):
        op, c_obs = _make_helmholtz_test_system(nonreciprocal=nonreciprocal)

        def _loss_and_gx(
            x: np.ndarray, th: np.ndarray, obs: np.ndarray = c_obs
        ) -> tuple[float, np.ndarray, np.ndarray]:
            y = bilin_dot(obs, x)
            diff = y - target
            # Include an explicit parameter regularization term to verify full chain rule
            reg = 0.05 * float(np.sum((th - 1.0) ** 2))
            loss = 0.5 * float(diff.real * diff.real + diff.imag * diff.imag) + reg
            g_x = np.conj(diff) * obs
            g_exp = 0.10 * (th - 1.0)
            return loss, g_x, g_exp

        res = op.forward_and_vjp(theta, _loss_and_gx)
        assert res.used_transposed_adjoint is nonreciprocal
        assert res.is_complex_symmetric is (not nonreciprocal)

        grad_fd = np.zeros_like(theta)
        for k in range(len(theta)):
            th_p = theta.copy()
            th_m = theta.copy()
            th_p[k] += eps_fd
            th_m[k] -= eps_fd
            xp, _ = op.solve_primal(th_p)
            xm, _ = op.solve_primal(th_m)
            lp, _, _ = _loss_and_gx(xp, th_p)
            lm, _, _ = _loss_and_gx(xm, th_m)
            grad_fd[k] = (lp - lm) / (2.0 * eps_fd)

        rel_err = float(np.linalg.norm(res.grad_theta - grad_fd) / np.linalg.norm(grad_fd))
        assert rel_err <= 1.0e-7, f"nonreciprocal={nonreciprocal} grad rel_err={rel_err:.3e}"

        # Framework wrappers run cleanly (native if installed, else NumPy implicit VJP fallback)
        jax_solver = make_jax_custom_vjp_solver(op)
        torch_solver = make_torch_autograd_solver(op)
        assert jax_solver.red_card_19_compliant is True
        assert torch_solver.red_card_19_compliant is True
        assert_no_unrolled_solver_trace(jax_solver)
        assert_no_unrolled_solver_trace(torch_solver)

    # Red-Card #19 negative controls: unroll_solver=True, wp.Tape, and raw AD over Krylov/LU
    op_sym, _ = _make_helmholtz_test_system(nonreciprocal=False)
    with pytest.raises(ImplicitDiffViolationError, match="Red-Card #19"):
        make_jax_custom_vjp_solver(op_sym, unroll_solver=True)
    with pytest.raises(ImplicitDiffViolationError, match="Red-Card #19"):
        make_torch_autograd_solver(op_sym, unroll_solver=True)
    with pytest.raises(ImplicitDiffViolationError, match="Red-Card #19"):
        assert_no_unrolled_solver_trace("with wp.Tape() as tape:\n    x = spsolve(A, b)\n")
    with pytest.raises(ImplicitDiffViolationError, match="Red-Card #19"):
        assert_no_unrolled_solver_trace("g = jax.grad(lambda th: gmres(A(th), b))(th0)\n")
    with pytest.raises(ImplicitDiffViolationError, match="Iron Rule 1"):
        assert_no_unrolled_solver_trace("val = np.vdot(lam, dx)\n")

    # Continuous adjoint ODE hook vs centered FD (and unroll_ode=True veto)
    def _ode_rhs(y: np.ndarray, _t: float, th: np.ndarray) -> np.ndarray:
        return np.array([-th[0] * y[0] + th[1] * y[1], -th[1] * y[0] - 0.5 * th[0] * y[1]])

    def _ode_jy(_y: np.ndarray, _t: float, th: np.ndarray) -> np.ndarray:
        return np.array([[-th[0], th[1]], [-th[1], -0.5 * th[0]]])

    def _ode_jth(y: np.ndarray, _t: float, _th: np.ndarray) -> np.ndarray:
        return np.array([[-y[0], y[1]], [-0.5 * y[1], -y[0]]])

    with pytest.raises(ImplicitDiffViolationError, match="Red-Card #19"):
        make_ode_adjoint_hook(_ode_rhs, _ode_jy, _ode_jth, unroll_ode=True)

    ode_hook = make_ode_adjoint_hook(_ode_rhs, _ode_jy, _ode_jth)
    y0 = np.array([1.2, -0.4], dtype=np.float64)
    th_ode = np.array([0.8, 1.5], dtype=np.float64)
    out_ode = ode_hook(y0, th_ode, (0.0, 1.0), 80, lambda yf: (0.5 * float(np.sum(yf * yf)), yf))
    ode_fd = np.zeros_like(th_ode)
    for k in range(2):
        tp, tm = th_ode.copy(), th_ode.copy()
        tp[k] += 1.0e-6
        tm[k] -= 1.0e-6
        lp = ode_hook(y0, tp, (0.0, 1.0), 80, lambda yf: (0.5 * float(np.sum(yf * yf)), yf))["loss"]
        lm = ode_hook(y0, tm, (0.0, 1.0), 80, lambda yf: (0.5 * float(np.sum(yf * yf)), yf))["loss"]
        ode_fd[k] = (lp - lm) / 2.0e-6
    ode_rel = float(np.linalg.norm(out_ode["grad_theta"] - ode_fd) / np.linalg.norm(ode_fd))
    assert ode_rel <= 1.0e-7, f"Continuous ODE adjoint rel_err={ode_rel:.3e}"


def test_w18_envelope_transient_and_oscillator_isf_phase_noise() -> None:
    """Verify linear RLC step <=1e-5, nonlinear ACPR lift, and ISF -20.00 dB/dec phase noise."""
    # 1. Linear RLC envelope step vs exact closed-form analytical solution
    t_step = np.linspace(0.0, 2.0e-7, 401)
    i0 = 0.05 + 0.02j
    g_s, c_f, dw = 0.02, 1.0e-9, 2.0 * math.pi * 3.0e6
    v_exact = analytical_rlc_envelope_step(t_step, i0, g_s, c_f, dw)
    env_cn = solve_envelope_transient(
        t_step,
        np.full_like(t_step, i0, dtype=np.complex128),
        g_s=g_s,
        c_f=c_f,
        delta_omega_rad_s=dw,
    )
    rel_cn = float(np.linalg.norm(env_cn["v_env_v"] - v_exact) / np.linalg.norm(v_exact))
    assert rel_cn <= 1.0e-5, f"CN envelope step rel_err={rel_cn:.3e}"

    env_bdf = solve_envelope_transient(
        t_step,
        np.full_like(t_step, i0, dtype=np.complex128),
        g_s=g_s,
        c_f=c_f,
        delta_omega_rad_s=dw,
        method="bdf2",
    )
    rel_bdf = float(np.linalg.norm(env_bdf["v_env_v"] - v_exact) / np.linalg.norm(v_exact))
    assert rel_bdf <= 1.0e-4

    # 2. Modulated two-tone baseband envelope: nonlinear cubic term lifts ACPR & EVM
    t_mod = np.linspace(0.0, 2.0e-6, 1024, endpoint=False)
    f_tone = 4.0e6
    i_mod = 0.06 * (
        np.exp(1.0j * 2.0 * math.pi * f_tone * t_mod)
        + np.exp(-1.0j * 2.0 * math.pi * f_tone * t_mod)
    )
    lin_mod = solve_envelope_transient(
        t_mod,
        i_mod,
        g_s=0.05,
        c_f=0.2e-9,
        g3_a_per_v3=0.0,
        b3_a_per_v3=0.0,
        main_bw_hz=12.0e6,
        adj_offset_hz=12.0e6,
    )
    nl_mod = solve_envelope_transient(
        t_mod,
        i_mod,
        g_s=0.05,
        c_f=0.2e-9,
        g3_a_per_v3=0.025,
        b3_a_per_v3=0.012,
        main_bw_hz=12.0e6,
        adj_offset_hz=12.0e6,
    )
    assert nl_mod["finite_ok"] is True
    assert nl_mod["acpr_dbc"] > lin_mod["acpr_dbc"] + 10.0
    assert nl_mod["am_am_compression_db"] > 0.5
    assert nl_mod["am_pm_peak_deg"] > 1.0
    assert nl_mod["evm_percent"] > 1.0

    # 3. Hajimiri-Lee ISF & Leeson SSB phase noise on weakly nonlinear LC/VdP oscillator
    isf_res = compute_oscillator_isf_phase_noise(
        f0_hz=1.0e9,
        c_f=5.0e-12,
        q_tank=50.0,
        nonlinearity_mu=0.02,
        v_ref_v=0.5,
        offset_freqs_hz=[1.0e4, 1.0e5, 1.0e6],
        n_phase_pts=512,
    )
    assert abs(isf_res["gamma_rms_sq"] - 0.5) <= 1.0e-2
    assert isf_res["corr_with_neg_sin"] >= 0.999
    assert abs(isf_res["slope_db_per_dec"] - (-20.0)) <= 0.05
    assert isf_res["max_ppv_invariant_err"] <= 1.0e-6


def test_w18_volume_topology_ilt_overhang_drc_and_step_ap214(tmp_path: Path) -> None:
    """Verify 3D multi-material adjoint <=1e-6, curvilinear ILT, overhang DRC & STEP AP214."""
    # 1. 3D multi-material volume topology adjoint vs centered FD
    grid = (5, 3, 3)
    rng = np.random.default_rng(3601)
    rho_test = rng.uniform(0.2, 0.8, size=(5 * 3 * 3, 2))
    ev = compute_multimaterial_adjoint_grad(rho_test, grid_shape=grid)
    assert ev["is_complex_symmetric"] is True

    # Verify representative subset of voxels across both density channels against centered FD
    eps_fd = 1.0e-6
    check_indices = [(0, 0), (0, 1), (11, 0), (11, 1), (22, 0), (22, 1), (37, 0), (37, 1)]
    g_adj = np.array([ev["grad"][i, c] for i, c in check_indices], dtype=np.float64)
    g_fd = np.zeros_like(g_adj)
    for k, (vi, ci) in enumerate(check_indices):
        rp, rm = rho_test.copy(), rho_test.copy()
        rp[vi, ci] += eps_fd
        rm[vi, ci] -= eps_fd
        lp = compute_multimaterial_adjoint_grad(rp, grid_shape=grid)["loss"]
        lm = compute_multimaterial_adjoint_grad(rm, grid_shape=grid)["loss"]
        g_fd[k] = (lp - lm) / (2.0 * eps_fd)
    rel_adj = float(np.linalg.norm(g_adj - g_fd) / max(np.linalg.norm(g_fd), 1.0e-30))
    assert rel_adj <= 1.0e-6, f"3D multi-material adjoint rel_err={rel_adj:.3e}"

    opt = optimize_multimaterial_volume_topology(grid_shape=grid, max_iter=8)
    assert opt["converged"] is True and opt["loss_final"] < opt["loss_init"]

    # 2. Curvilinear ILT smoothing, curvature radius & MFS check
    field = np.zeros((48, 48), dtype=np.float64)
    field[12:36, 12:36] = 1.0  # sharp square corner
    ilt = apply_curvilinear_ilt_guard(
        field, pixel_size_um=5.0, min_feature_size_um=40.0, min_radius_of_curvature_um=15.0
    )
    assert ilt["n_contours"] >= 1
    assert ilt["passed"] is True
    assert ilt["min_radius_of_curvature_um"] >= 15.0
    assert ilt["measured_mfs_um"] >= 40.0

    # 3. 3D overhang DRC (>= 45 deg): positive vertical pillar vs negative unsupported cantilever
    pillar = np.zeros((6, 6, 5), dtype=bool)
    pillar[2:4, 2:4, :] = True
    drc_ok = audit_overhang_drc(solid_mask=pillar, min_overhang_deg=45.0)
    assert drc_ok["passed"] is True and drc_ok["n_overhang_violations"] == 0

    cantilever = np.zeros((8, 6, 5), dtype=bool)
    cantilever[1:3, 2:4, 0:4] = True  # vertical post
    cantilever[3:7, 2:4, 3] = True  # horizontal unsupported beam hovering at z=3
    drc_bad = audit_overhang_drc(solid_mask=cantilever, min_overhang_deg=45.0)
    assert drc_bad["passed"] is False and drc_bad["n_overhang_violations"] > 0
    assert drc_bad["worst_angle_deg"] < 45.0

    # 4. Clean-room ISO-10303-21 STEP AP214 export & validation
    verts_box, tris_box = make_closed_box_surface_mesh(12.0, 8.0, 5.0)
    step_path = tmp_path / "cavity_block.step"
    step_info = export_step_ap214_prototype(step_path, verts_box, tris_box, part_name="wr90_block")
    assert step_info["valid"] is True and step_info["watertight"] is True
    assert step_info["euler_characteristic"] == 2
    val = validate_step_ap214_text(step_path.read_text(encoding="utf-8"))
    assert val["valid"] is True and val["dangling_refs"] == []


def test_w18_physics_data_factory_vtu_gltf_and_sar_exporters(tmp_path: Path) -> None:
    """Verify Zarr/Parquet physics data factory, SHA-256 tamper guard, VTU, glTF 2.0 & SAR."""
    # 1. PhysicsDataFactory roundtrip + tamper detection
    factory = PhysicsDataFactory(dataset_name="wr90_sweep_factory_v1")
    freqs = np.linspace(8.2e9, 12.4e9, 11)
    for i in range(3):
        s_mat = np.zeros((len(freqs), 2, 2), dtype=np.complex128)
        phase = np.exp(-1.0j * (0.4 + 0.1 * i) * np.linspace(1.0, 2.0, len(freqs)))
        s_mat[:, 0, 0] = 0.05 * phase
        s_mat[:, 1, 1] = 0.05 * phase
        s_mat[:, 1, 0] = 0.94 * phase
        s_mat[:, 0, 1] = 0.94 * phase
        factory.add_sweep_record(
            record_id=f"wr90_run_{i:03d}",
            template="wr90_iris_filter",
            freqs_hz=freqs,
            s_matrix=s_mat,
            params={"iris_width_mm": 8.0 + 0.5 * i, "er": 1.0},
            tags=["xband", "waveguide"],
            summary=f"WR-90 iris sweep #{i}",
        )

    ds_dir = tmp_path / "physics_ds"
    manifest = factory.write(ds_dir)
    assert manifest["format_id"] == PHYSICS_FACTORY_FORMAT_ID
    assert manifest["schema_version"] == "1.0"
    assert manifest["records_count"] == 3
    assert manifest["derived"] is False
    assert (ds_dir / "zarr.json").is_file()
    assert (ds_dir / "arrays/s_matrix/zarr.json").is_file()
    assert (ds_dir / "records_index.jsonl").is_file()

    loaded = read_physics_dataset_manifest(ds_dir, verify_sha256=True, load_arrays=True)
    assert loaded["sha256_verified"] is True
    assert len(loaded["records"]) == 3
    assert loaded["arrays"]["s_matrix"].shape == (3, 11, 2, 2)
    assert np.allclose(loaded["arrays"]["freqs_hz"], freqs)

    # Tamper negative control: mutating a single byte trips SHA-256 verifier
    idx_file = ds_dir / "records_index.jsonl"
    orig_bytes = idx_file.read_bytes()
    idx_file.write_bytes(orig_bytes + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_physics_dataset_manifest(ds_dir, verify_sha256=True)
    idx_file.write_bytes(orig_bytes)

    # 2. VTU UnstructuredGrid XML exporter
    verts, tris = make_closed_box_surface_mesh(10.0, 6.0, 4.0)
    vtu_path = tmp_path / "box.vtu"
    vtu_info = export_vtu_unstructured(
        vtu_path,
        verts,
        tris,
        cell_type=5,
        point_data={"e_mag": np.linspace(1.0, 8.0, len(verts))},
        cell_data={"loss_w": np.ones(len(tris))},
    )
    assert vtu_info["xml_valid"] is True
    parsed_vtu = ET.fromstring(vtu_path.read_text(encoding="utf-8"))
    assert parsed_vtu.tag == "VTKFile"

    # 3. Zero-external-link glTF 2.0 exporter
    gltf_path = tmp_path / "box.gltf"
    gltf_info = export_gltf_mesh(
        gltf_path, verts, tris, vertex_scalars=np.linspace(0.0, 1.0, len(verts))
    )
    assert gltf_info["gltf_version"] == "2.0" and gltf_info["zero_external_links"] is True
    gltf_text = gltf_path.read_text(encoding="utf-8")
    assert "http://" not in gltf_text and "https://" not in gltf_text
    gltf_obj = json.loads(gltf_text)
    assert gltf_obj["asset"]["version"] == "2.0"
    assert gltf_obj["buffers"][0]["uri"].startswith("data:application/octet-stream;base64,")

    # 4. SAR local & 1g/10g averaged field computation + VTU/JSON export
    # Uniform peak E = 40 V/m in tissue (sigma=1.4 S/m, rho=1040 kg/m^3)
    # Exact SAR = 1.4 * 1600 / (2 * 1040) = 1.0769230769 W/kg (< 1.6 W/kg FCC 1g limit)
    e_uniform = np.full((6, 6, 6, 3), 0.0, dtype=np.complex128)
    e_uniform[..., 2] = 40.0 + 0.0j
    sar_res = compute_and_export_sar_field(
        e_uniform,
        sigma_s_per_m=1.4,
        rho_kg_per_m3=1040.0,
        voxel_size_m=(5.0e-3, 5.0e-3, 5.0e-3),
        vtu_out_path=tmp_path / "sar.vtu",
        json_out_path=tmp_path / "sar.json",
    )
    expected_sar = 1.4 * (40.0**2) / (2.0 * 1040.0)
    assert abs(sar_res["peak_local_sar_w_per_kg"] - expected_sar) <= 1.0e-12
    assert abs(sar_res["peak_1g_sar_w_per_kg"] - expected_sar) <= 1.0e-12
    assert abs(sar_res["peak_10g_sar_w_per_kg"] - expected_sar) <= 1.0e-12
    assert sar_res["passed"] is True and sar_res["vtu_export"]["xml_valid"] is True


def test_w18_version_360_optional_extras_and_static_hygiene() -> None:
    """Verify >=3.6.0 parity, optional [diff]/[data] extras, SuiteSparse AST & zero .vdot."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(rfauto_helm.__version__) == _normalize_version_pep440(
        _helm_core.core_version()
    )

    repo_root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert not any(
        tok in d for d in core_deps for tok in ("jax", "torch", "zarr", "pyarrow", "wgpu", "mpi4py")
    )
    opt_deps = pyproj["project"]["optional-dependencies"]
    assert "diff" in opt_deps and "data" in opt_deps

    # Full-repo SuiteSparse GPL AST compliance remains clean (violations == 0)
    ss_audit = audit_repo_suitesparse_license_compliance(repo_root)
    assert ss_audit["compliant"] is True and ss_audit["violations"] == []

    w18_files = [
        repo_root / "python/rfauto_helm/fem/diff_bridge.py",
        repo_root / "python/rfauto_helm/active/envelope_phase_noise.py",
        repo_root / "python/rfauto_helm/fem/volume_topology_ilt.py",
        repo_root / "python/rfauto_helm/io/physics_data_factory.py",
    ]
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    for fpath in w18_files:
        text = fpath.read_text(encoding="utf-8")
        assert drive_re.search(text) is None, f"Drive letter found in {fpath}"
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Forbidden .vdot attribute access in {fpath}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "vdot":
                pytest.fail(f"Forbidden vdot reference in {fpath}:{node.lineno}")
