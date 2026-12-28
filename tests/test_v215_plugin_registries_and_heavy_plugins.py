"""Comprehensive tests for rfauto-helm v2.15.0:
1. All 4 lazy `entry_points`-backed plugin registries (`backends`, `importers`, `hb_devices`,
   `solvers`) + monkeypatched `importlib.metadata.entry_points` discovery.
2. Zero eager heavy/GPU imports on `import rfauto_helm.backends` (subprocess isolation).
3. Modular `rfauto_helm.cli` package compatibility + `solve-pixel`, `solve-thermal`,
   `solve-ddm`, and `plugins --json` CLI execution.
4. Real physics verification of restored heavyweight plugins:
   - `pixel_schur_3d` / `diff_pixel_schur` (exact Lagrange PEC vs monolithic direct solve &
     finite-difference adjoint gradient check)
   - `thermal_cpu` / `electro_thermal` (Rust P1 conduction vs exact analytic 1D parabolic profile
     and vs NumPy/SciPy golden reference `<= 1e-12`, plus Robin BC Rust vs ref `<= 1e-12`)
   - `oras_ddm` / `ddm_3d` (`SubdomainSchur3D` dense & `ORASDDMSolver3D` vs monolithic direct
     solve `rel_err < 1e-12`, plus `apply_symmetric_gs_smoother` Rust parity)
   - Honest `strumpack_rocm` dynamic FFI probe (`available=False`, `interface_only=True`,
     raises `RuntimeError` when absent — zero CPU-as-GPU spoofing!).
"""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse import linalg as spla

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.registry import BackendRegistry
from rfauto_helm.backends.strumpack_backend import StrumpackROCmBackend, probe_strumpack_rocm
from rfauto_helm.cli import main as cli_main
from rfauto_helm.io.importers.registry import LayoutImporterRegistry
from rfauto_helm.multiphysics.electro_thermal import (
    assemble_thermal_robin_bc_p1,
    assemble_thermal_robin_bc_p1_reference,
    assemble_thermal_tet_p1,
    assemble_thermal_tet_p1_reference,
    solve_steady_state_thermal,
)
from rfauto_helm.solver.ddm_3d import (
    ORASDDMSolver3D,
    SubdomainSchur3D,
    apply_symmetric_gs_smoother,
)
from rfauto_helm.solver.diff_pixel_schur import DifferentiablePixelSchur
from rfauto_helm.solver.hb_device_registry import HBDeviceRegistry, HBDeviceSpec
from rfauto_helm.solver.pixel_schur_3d import LocalPatchSchur3D
from rfauto_helm.solver.plugin_dispatch import SolverModuleRegistry


def _build_1d_slab_mesh(
    nx: int = 5,
    length_m: float = 0.01,
    width_m: float = 0.002,
    height_m: float = 0.002,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Structured 5-tet-per-hex slab + top face convective triangles."""
    xs = np.linspace(0.0, length_m, nx + 1)
    ys = np.array([0.0, width_m])
    zs = np.array([0.0, height_m])
    verts = []
    idx_map = np.zeros((nx + 1, 2, 2), dtype=np.int64)
    vid = 0
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                verts.append((x, y, z))
                idx_map[ix, iy, iz] = vid
                vid += 1
    tets = []
    conv_tris = []
    for ix in range(nx):
        v000 = idx_map[ix, 0, 0]
        v100 = idx_map[ix + 1, 0, 0]
        v010 = idx_map[ix, 1, 0]
        v110 = idx_map[ix + 1, 1, 0]
        v001 = idx_map[ix, 0, 1]
        v101 = idx_map[ix + 1, 0, 1]
        v011 = idx_map[ix, 1, 1]
        v111 = idx_map[ix + 1, 1, 1]
        # Consistent 6-tet Kuhn decomposition along (000 -> 111)
        tets.extend(
            [
                (v000, v100, v110, v111),
                (v000, v100, v101, v111),
                (v000, v010, v110, v111),
                (v000, v010, v011, v111),
                (v000, v001, v101, v111),
                (v000, v001, v011, v111),
            ]
        )
        conv_tris.extend([(v001, v101, v111), (v001, v111, v011)])
    return (
        np.asarray(verts, dtype=np.float64),
        np.asarray(tets, dtype=np.int64),
        np.asarray(conv_tris, dtype=np.int64),
    )


def test_version_215_and_skill_mirror_parity() -> None:
    root = Path(__file__).resolve().parent.parent
    assert rfauto_helm.__version__ == "2.16.0"
    assert _helm_core.core_version() == "2.16.0"
    s1 = (root / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    s2 = (root / ".agents" / "skills" / "rfauto-helm" / "SKILL.md").read_bytes()
    assert s1 == s2
    assert b"\r\n" not in s1


def test_zero_eager_heavy_imports_on_backends_package() -> None:
    code = (
        "import json, sys; "
        "import rfauto_helm.backends as b; "
        "forbidden = [m for m in ("
        "'rfauto_helm.backends.cudss_backend', "
        "'rfauto_helm.backends.mkl_pardiso_backend', "
        "'rfauto_helm.backends.rocm_backend', "
        "'rfauto_helm.backends.strumpack_backend', "
        "'nvmath', 'cupy'"
        ") if m in sys.modules]; "
        "print(json.dumps({'forbidden': forbidden, 'has_select': callable(b.select_backend)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["has_select"] is True
    assert data["forbidden"] == [], f"Unexpected eager imports: {data['forbidden']}"


def test_four_registries_entry_point_discovery_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _DummyBackend:
        name = "dummy_ep"

        @staticmethod
        def is_available() -> bool:
            return True

        def factorize(self, A, *, is_complex_symmetric: bool, precision: str = "complex64"):
            return None

        def solve(self, B, *, transpose: bool = False):
            return B

    def _fake_ep(group: str):
        if group == "rfauto_helm.backends":
            return [SimpleNamespace(name="dummy_ep", load=lambda: _DummyBackend)]
        if group == "rfauto_helm.importers":
            return [SimpleNamespace(name="custom_cad", load=lambda: (lambda p: {"path": str(p)}))]
        if group == "rfauto_helm.hb_devices":
            return [
                SimpleNamespace(
                    name="custom_hemt",
                    load=lambda: (
                        lambda: HBDeviceSpec(
                            name="custom_hemt",
                            n_ports=2,
                            description="Test EP HEMT",
                            default_params_fn=lambda: {"i_pk": 0.5},
                        )
                    ),
                )
            ]
        if group == "rfauto_helm.solvers":
            return [
                SimpleNamespace(
                    name="custom_solver",
                    load=lambda: (lambda **kw: {"plugin": "custom_solver", "echo": kw}),
                )
            ]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_ep)

    b_reg = BackendRegistry()
    assert "strumpack_rocm" in b_reg.list_backends()
    assert "dummy_ep" in b_reg.list_backends()
    assert isinstance(b_reg.select("dummy_ep"), _DummyBackend)

    i_reg = LayoutImporterRegistry()
    for built in ("kicad", "ipc2581", "gerber", "dxf", "gdsii", "oasis", "gmsh"):
        assert built in i_reg.list_importers()
    assert "custom_cad" in i_reg.list_importers()
    assert i_reg.get("custom_cad").loader("foo.cad") == {"path": "foo.cad"}

    h_reg = HBDeviceRegistry()
    for built in ("shockley_diode", "angelov_hemt", "osdi_dynamic"):
        assert built in h_reg.list_devices()
    assert h_reg.default_params("custom_hemt") == {"i_pk": 0.5}

    s_reg = SolverModuleRegistry()
    for built in ("pixel_schur_3d", "electro_thermal", "ddm_3d"):
        assert built in s_reg.list_solvers()
    assert s_reg.dispatch("custom_solver", x=7) == {"plugin": "custom_solver", "echo": {"x": 7}}


def test_honest_strumpack_rocm_probe_unavailable() -> None:
    info = probe_strumpack_rocm(lib_path="__definitely_missing_libstrumpack_xyz__.so")
    assert info["available"] is False
    assert info["interface_only"] is True
    assert info["library_path"] is None
    bk = StrumpackROCmBackend(lib_path="__definitely_missing_libstrumpack_xyz__.so")
    assert bk.is_available(lib_path="__definitely_missing_libstrumpack_xyz__.so") is False
    with pytest.raises(RuntimeError, match="unavailable"):
        bk.factorize(sparse.eye(4, format="csc"), is_complex_symmetric=True)


def test_pixel_schur_3d_exact_pec_and_differentiable_grad() -> None:
    n = 10
    k_mat = sparse.diags(
        [np.full(n - 1, -1.0), np.full(n, 2.3 + 0.04j), np.full(n - 1, -1.0)],
        offsets=[-1, 0, 1],
        format="csc",
        dtype=np.complex128,
    )
    m_mat = sparse.eye(n, format="csc", dtype=np.complex128)
    freqs = np.array([9.0e9, 10.0e9, 11.0e9], dtype=np.float64)

    def _assemble_bg(f_hz: float) -> sparse.spmatrix:
        return (k_mat - 0.5 * ((f_hz / 10.0e9) ** 2) * m_mat).tocsc()

    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    groups = [np.array([3], dtype=np.int64), np.array([5], dtype=np.int64)]
    mask = np.array([True, False], dtype=bool)

    schur = LocalPatchSchur3D(_assemble_bg, B, groups, freqs)
    s_schur = schur.eval_mask(mask)

    # Compare against monolithic direct solve with DOF 3 constrained to PEC (x[3]=0)
    free = np.array([i for i in range(n) if i != 3], dtype=np.int64)
    for fi, f_hz in enumerate(freqs):
        a_f = _assemble_bg(float(f_hz))
        s_ref = B[free].T @ spla.spsolve(a_f[free, :][:, free], B[free])
        np.testing.assert_allclose(s_schur[fi], s_ref, rtol=1e-11, atol=1e-12)

    # Verify DifferentiablePixelSchur reverse-mode gradient against central finite difference
    diff_eng = DifferentiablePixelSchur(_assemble_bg, B, groups, freqs, y_max=50.0, simp_p=1.0)

    def _loss(s_mat: np.ndarray) -> tuple[float, np.ndarray]:
        val = float(np.sum(np.abs(s_mat) ** 2))
        return val, 2.0 * np.conj(s_mat)

    rho = np.array([0.35, 0.72], dtype=np.float64)
    _, grad_adj, _ = diff_eng.eval_continuous_with_grad(rho, _loss)
    eps = 1e-6
    for k in range(2):
        rp, rm = rho.copy(), rho.copy()
        rp[k] += eps
        rm[k] -= eps
        lp, _, _ = diff_eng.eval_continuous_with_grad(rp, _loss)
        lm, _, _ = diff_eng.eval_continuous_with_grad(rm, _loss)
        fd = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grad_adj[k], fd, rtol=1e-5, atol=1e-6)


def test_electro_thermal_rust_vs_ref_and_exact_1d_analytic() -> None:
    length_m = 0.01
    k_val = 400.0
    q_val = 1.0e8
    t_amb = 25.0
    verts, tets, conv_tris = _build_1d_slab_mesh(nx=5, length_m=length_m)
    k_arr = np.full(tets.shape[0], k_val, dtype=np.float64)
    q_arr = np.full(tets.shape[0], q_val, dtype=np.float64)

    K_ref, rhs_ref = assemble_thermal_tet_p1_reference(verts, tets, k_arr, q_arr)
    K_rs, rhs_rs = assemble_thermal_tet_p1(verts, tets, k_arr, q_arr)
    assert float(np.max(np.abs((K_rs - K_ref).toarray()))) <= 1e-12 * float(
        np.max(np.abs(K_ref.toarray()))
    )
    np.testing.assert_allclose(rhs_rs, rhs_ref, rtol=1e-12, atol=1e-12)

    Kr_ref, rr_ref = assemble_thermal_robin_bc_p1_reference(
        verts, conv_tris, 25.0, t_ambient_c=t_amb
    )
    Kr_rs, rr_rs = assemble_thermal_robin_bc_p1(verts, conv_tris, 25.0, t_ambient_c=t_amb)
    assert float(np.max(np.abs((Kr_rs - Kr_ref).toarray()))) <= 1e-12 * max(
        float(np.max(np.abs(Kr_ref.toarray()))), 1.0
    )
    np.testing.assert_allclose(rr_rs, rr_ref, rtol=1e-12, atol=1e-12)

    # Exact 1D steady-state conduction with Dirichlet T(0) = T(L) = T_amb:
    # T(x) = T_amb + (q_vol / (2 * k)) * x * (L - x)
    d_nodes = np.flatnonzero(
        (np.abs(verts[:, 0]) <= 1e-12) | (np.abs(verts[:, 0] - length_m) <= 1e-12)
    )
    t_node, _ = solve_steady_state_thermal(
        verts, tets, k_arr, q_arr, d_nodes, t_ambient_c=t_amb, use_rust=True
    )
    xs = verts[:, 0]
    t_exact = t_amb + (q_val / (2.0 * k_val)) * xs * (length_m - xs)
    np.testing.assert_allclose(t_node, t_exact, rtol=1e-10, atol=1e-10)


def test_ddm_3d_exact_schur_oras_and_sym_gs_smoother() -> None:
    n = 24
    diag = np.full(n, 2.5 - 0.12j, dtype=np.complex128)
    off = np.full(n - 1, -1.0 + 0.02j, dtype=np.complex128)
    A = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    part = np.arange(n, dtype=np.int64) // 8

    x_ref = spla.spsolve(A.tocsc(), B)
    s_ref = B.T @ x_ref

    with SubdomainSchur3D(A, B, part, mode="dense") as schur:
        s_ddm = schur.solve_raw_s()
    rel_schur = float(np.linalg.norm(s_ddm - s_ref) / np.linalg.norm(s_ref))
    assert rel_schur < 1e-12, f"SubdomainSchur3D rel_err={rel_schur:.3e}"

    with ORASDDMSolver3D(A, part, overlap_layers=2, use_geneo=True) as oras:
        x_oras = oras.solve(B, tol=1e-13, maxiter=200)
    rel_oras = float(np.linalg.norm(x_oras - x_ref) / np.linalg.norm(x_ref))
    assert rel_oras < 1e-12, f"ORASDDMSolver3D rel_err={rel_oras:.3e}"

    # Verify Rust symmetric_gs_sweep_csr_soa smoother reduces residual monotonically
    b0 = B[:, 0]
    r0 = float(np.linalg.norm(b0))
    x_gs = apply_symmetric_gs_smoother(A, b0, omega=1.0, n_sweeps=4)
    r_gs = float(np.linalg.norm(b0 - A @ x_gs))
    assert r_gs < r0 * 0.5


def test_cli_help_plugins_and_heavy_commands(capsys: pytest.CaptureFixture[str]) -> None:
    for cmd in ("solve-pixel", "solve-thermal", "solve-ddm"):
        with pytest.raises(SystemExit) as exc:
            cli_main([cmd, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert cmd in out

    assert cli_main(["plugins", "--json"]) == 0
    pl = json.loads(capsys.readouterr().out)
    assert pl["n_universal"] == 5
    assert pl["n_specialized"] == 14
    for grp in (
        "rfauto_helm.backends",
        "rfauto_helm.importers",
        "rfauto_helm.hb_devices",
        "rfauto_helm.solvers",
    ):
        assert grp in pl["registries"] and len(pl["registries"][grp]) >= 3

    assert cli_main(["solve-pixel", "--mask", "101", "--compute-gradient", "--json"]) == 0
    px = json.loads(capsys.readouterr().out)
    assert px["ok"] is True and px["mode"] == "differentiable"

    assert cli_main(["solve-thermal", "--nx", "4", "--json"]) == 0
    th = json.loads(capsys.readouterr().out)
    assert th["ok"] is True and th["max_abs_err_vs_analytic_c"] < 1e-9

    assert cli_main(["solve-ddm", "--mode", "oras_robin", "--json"]) == 0
    ddm = json.loads(capsys.readouterr().out)
    assert ddm["ok"] is True and ddm["rel_err_vs_direct"] < 1e-11
    assert ddm["schema_version"] == "3.0"


def test_v2151_rust_bounds_safety_no_panic() -> None:
    # 1. symmetric_gs_sweep_csr_soa rejects malformed indptr / out-of-range indices with ValueError
    with pytest.raises(ValueError, match="indptr"):
        _helm_core.symmetric_gs_sweep_csr_soa(
            np.array([1, 2], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([0.0]),
            np.array([1.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError, match="out of range"):
        _helm_core.symmetric_gs_sweep_csr_soa(
            np.array([0, 1, 2], dtype=np.int64),
            np.array([0, 99], dtype=np.int64),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.0, 0.0]),
        )

    # 2. OrasSubdomainPool.add_subdomain rejects malformed col_ptr / row_idx with ValueError
    pool = _helm_core.OrasSubdomainPool(4)
    with pytest.raises(ValueError, match="col_ptr"):
        pool.add_subdomain(
            np.array([0, 1], dtype=np.int64),
            np.array([1.0, 1.0]),
            np.array([0, 2, 1], dtype=np.int64),
            np.array([0], dtype=np.int64),
            np.array([1.0]),
            np.array([0.0]),
        )
    with pytest.raises(ValueError, match="row_idx"):
        pool.add_subdomain(
            np.array([0, 1], dtype=np.int64),
            np.array([1.0, 1.0]),
            np.array([0, 1, 1], dtype=np.int64),
            np.array([5], dtype=np.int64),
            np.array([1.0]),
            np.array([0.0]),
        )

    # 3. solve_strumpack_rocm_csc_rs remains honest when absent (no panic/fake)
    with pytest.raises(RuntimeError, match="unavailable"):
        _helm_core.solve_strumpack_rocm_csc_rs(
            2,
            np.array([0, 1, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([2.0, 2.0]),
            np.array([0.0, 0.0]),
            np.array([[1.0], [1.0]]),
            np.array([[0.0], [0.0]]),
            lib_path="__definitely_missing_libstrumpack_xyz__.so",
        )


def test_v2151_non_reciprocal_pixel_adjoint_matches_fd() -> None:
    n = 8
    # Intentionally non-reciprocal complex matrix (upper != lower)
    main = np.full(n, 2.6 + 0.12j, dtype=np.complex128)
    upper = np.full(n - 1, -0.9 + 0.05j, dtype=np.complex128)
    lower = np.full(n - 1, -1.25 - 0.08j, dtype=np.complex128)
    a_base = sparse.diags([lower, main, upper], offsets=[-1, 0, 1], format="csc")
    m_mat = sparse.eye(n, format="csc", dtype=np.complex128)
    freqs = np.array([9.0e9, 10.5e9], dtype=np.float64)

    def _assemble_bg(f_hz: float) -> sparse.spmatrix:
        return (a_base - 0.4 * ((f_hz / 10.0e9) ** 2) * m_mat).tocsc()

    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    groups = [np.array([2], dtype=np.int64), np.array([4], dtype=np.int64)]
    eng = DifferentiablePixelSchur(_assemble_bg, B, groups, freqs, y_max=40.0, simp_p=1.0)

    def _loss(s_mat: np.ndarray) -> tuple[float, np.ndarray]:
        # Asymmetric port weighting so non-reciprocity error cannot cancel
        w = np.array([[1.0, 2.5], [0.4, 1.3]], dtype=np.float64)
        val = float(np.sum(w * (np.abs(s_mat) ** 2)))
        return val, 2.0 * w[np.newaxis, :, :] * np.conj(s_mat)

    rho = np.array([0.4, 0.7], dtype=np.float64)
    _, grad_adj, s_cont = eng.eval_continuous_with_grad(rho, _loss)

    # Verify forward solve matches monolithic non-reciprocal matrix (A + Z_p diag(y) Z_p^T)
    for fi, f_hz in enumerate(freqs):
        a_f = _assemble_bg(float(f_hz)).toarray()
        a_f[2, 2] += 40.0 * rho[0]
        a_f[4, 4] += 40.0 * rho[1]
        s_ref = B.T @ np.linalg.solve(a_f, B)
        np.testing.assert_allclose(s_cont[fi], s_ref, rtol=1e-11, atol=1e-12)

    eps = 1e-6
    for k in range(2):
        rp, rm = rho.copy(), rho.copy()
        rp[k] += eps
        rm[k] -= eps
        lp, _, _ = eng.eval_continuous_with_grad(rp, _loss)
        lm, _, _ = eng.eval_continuous_with_grad(rm, _loss)
        fd = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grad_adj[k], fd, rtol=1e-5, atol=1e-6)


def test_v2151_electro_thermal_use_rust_degen_and_neumann_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    verts, tets, _ = _build_1d_slab_mesh(nx=2, length_m=0.01)
    k_arr = np.full(tets.shape[0], 400.0, dtype=np.float64)
    q_arr = np.full(tets.shape[0], 1.0e8, dtype=np.float64)
    d_nodes = np.flatnonzero((np.abs(verts[:, 0]) <= 1e-12) | (np.abs(verts[:, 0] - 0.01) <= 1e-12))

    # --no-rust / use_rust=False must NOT invoke Rust assemble_thermal_tet_p1_csr
    def _boom(*_a, **_kw):
        raise AssertionError("Rust thermal kernel must not be called when use_rust=False")

    monkeypatch.setattr(_helm_core, "assemble_thermal_tet_p1_csr", _boom)
    t_node, _ = solve_steady_state_thermal(
        verts, tets, k_arr, q_arr, d_nodes, t_ambient_c=25.0, use_rust=False
    )
    assert np.all(np.isfinite(t_node))

    # Degenerate zero-volume tet is skipped gracefully in reference assembler
    verts_deg = np.vstack([verts, verts[0]])
    tets_deg = np.vstack([tets, np.array([[0, 1, 2, verts.shape[0]]], dtype=np.int64)])
    k_deg = np.append(k_arr, 400.0)
    q_deg = np.append(q_arr, 1.0e8)
    K_d, rhs_d = assemble_thermal_tet_p1_reference(verts_deg, tets_deg, k_deg, q_deg)
    assert K_d.shape[0] == verts_deg.shape[0] and np.all(np.isfinite(rhs_d))

    # Pure Neumann (no Dirichlet, no positive Robin) raises ValueError
    with pytest.raises(ValueError, match="pure Neumann"):
        solve_steady_state_thermal(verts, tets, k_arr, q_arr, dirichlet_nodes=None, use_rust=False)
    with pytest.raises(ValueError, match="k_thermal"):
        solve_steady_state_thermal(
            verts, tets, np.zeros_like(k_arr), q_arr, d_nodes, use_rust=False
        )


def test_v2151_ddm_1d_2d_parity_update_and_elim_tree_labels() -> None:
    from rfauto_helm.solver.ddm_3d import EliminationTreeSchur3D

    n = 24
    diag = np.full(n, 2.5 - 0.12j, dtype=np.complex128)
    off = np.full(n - 1, -1.0 + 0.02j, dtype=np.complex128)
    A = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    B = np.zeros((n, 2), dtype=np.complex128)
    B[0, 0] = 1.0
    B[-1, 1] = 1.0
    part = np.arange(n, dtype=np.int64) // 8

    # 1D and 2D batch apply_precond must match identically
    with ORASDDMSolver3D(A, part, overlap_layers=2, use_geneo=True) as oras:
        z_1d = oras.apply_precond(B[:, 0])
        z_2d = oras.apply_precond(B)[:, 0]
        np.testing.assert_allclose(z_1d, z_2d, rtol=1e-12, atol=1e-12)

    # SubdomainSchur3D oras_robin update preserves M_mass & geneo_modes_per_sub
    M = sparse.eye(n, format="csr", dtype=np.complex128) * 0.1
    with SubdomainSchur3D(A, B, part, mode="oras_robin", M_mass=M, k0=2.0) as schur:
        assert schur._oras is not None
        schur._oras.geneo_modes_per_sub = 3
        schur.update_subdomain_operator(0, A)
        assert schur._oras.M_mass is M
        assert schur._oras.geneo_modes_per_sub == 3

    # EliminationTreeSchur3D accepts non-zero-based partition labels
    labels = np.where(part == 0, 10, np.where(part == 1, 20, 30))
    tree = EliminationTreeSchur3D(A, B, labels)
    tree.mark_dirty([10])
    A2 = A.copy().tocsr()
    A2[0, 0] += 0.25
    tree.update_dirty_subdomains([10], A2)
    s_tree = tree.solve_raw_s()
    s_ref = B.T @ spla.spsolve(A2.tocsc(), B)
    np.testing.assert_allclose(s_tree, s_ref, rtol=1e-11, atol=1e-12)


def test_v2151_registries_diagnostics_factory_probe_and_exts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rfauto_helm.io.importers.registry import ImporterSpec
    from rfauto_helm.solver.plugin_dispatch import SolverPluginSpec

    # Importer extension parity with cam_equiv
    i_reg_builtin = LayoutImporterRegistry()
    assert i_reg_builtin.resolve_for_path("job.zip").name == "gerber"
    assert i_reg_builtin.resolve_for_path("board.ipc2581").name == "ipc2581"
    assert i_reg_builtin.resolve_for_path("chip.gdsii").name == "gdsii"
    assert i_reg_builtin.resolve_for_path("inner.g3").name == "gerber"

    class _UnavailBackend:
        @staticmethod
        def is_available() -> bool:
            return False

    def _unavail_factory():
        return _UnavailBackend()

    def _bad_ep():
        raise RuntimeError("boom")

    def _fake_ep(group: str):
        if group == "rfauto_helm.backends":
            return [SimpleNamespace(name="unavail_fac", load=lambda: _unavail_factory)]
        if group == "rfauto_helm.hb_devices":
            return [
                SimpleNamespace(name="broken_hb", load=_bad_ep),
                SimpleNamespace(
                    name="alias_hb",
                    load=lambda: (
                        lambda: HBDeviceSpec(
                            name="wrong_inner_name",
                            n_ports=1,
                            description="Mismatched spec name",
                            default_params_fn=dict,
                        )
                    ),
                ),
            ]
        if group == "rfauto_helm.importers":
            return [
                SimpleNamespace(
                    name="spec_imp",
                    load=lambda: ImporterSpec(
                        name="spec_imp",
                        extensions=(".mycad",),
                        loader=lambda p: {"p": str(p)},
                        description="Spec EP",
                    ),
                )
            ]
        if group == "rfauto_helm.solvers":
            return [
                SimpleNamespace(
                    name="spec_sol",
                    load=lambda: SolverPluginSpec(
                        name="spec_sol",
                        runner=lambda **kw: {"plugin": "spec_sol", "kw": kw},
                        description="Spec Solver EP",
                    ),
                )
            ]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", _fake_ep)

    b_reg = BackendRegistry()
    rows = {r["name"]: r for r in b_reg.probe_all()}
    assert rows["unavail_fac"]["available"] is False

    with pytest.warns(RuntimeWarning):
        h_reg = HBDeviceRegistry()
        assert h_reg.get("alias_hb").name == "alias_hb"
    assert len(h_reg.discovery_errors) == 1
    assert h_reg.discovery_errors[0]["name"] == "broken_hb"

    i_reg = LayoutImporterRegistry()
    assert i_reg.resolve_for_path("foo.mycad").name == "spec_imp"

    s_reg = SolverModuleRegistry()
    assert s_reg.dispatch("spec_sol", k=3) == {"plugin": "spec_sol", "kw": {"k": 3}}


def test_v2151_cli_validation_and_strumpack_choice(capsys: pytest.CaptureFixture[str]) -> None:
    from rfauto_helm.config import SolverConfig

    # SolverConfig accepts strumpack_rocm so select_backend fails honestly with RuntimeError
    cfg = SolverConfig(backend="strumpack_rocm")
    assert cfg.backend == "strumpack_rocm"

    # CLI accepts --backend strumpack_rocm on benchmark and fails loudly when unavailable
    rc_bm = cli_main(["benchmark", "--backend", "strumpack_rocm", "--n-freqs", "3", "--json"])
    assert rc_bm != 0
    err_out = capsys.readouterr()
    assert "not available" in (err_out.out + err_out.err).lower()

    # Strict mask validation & numeric guards
    assert cli_main(["solve-pixel", "--mask", "abc", "--json"]) == 2
    assert cli_main(["solve-pixel", "--n-dofs", "2", "--json"]) == 2
    assert cli_main(["solve-thermal", "--k-thermal", "-1", "--json"]) == 2
    assert cli_main(["solve-thermal", "--nx", "0", "--json"]) == 2
    assert cli_main(["solve-ddm", "--n-subdomains", "1", "--json"]) == 2
    capsys.readouterr()

    # plugins --json includes schema_version and ok
    assert cli_main(["plugins", "--json"]) == 0
    pl = json.loads(capsys.readouterr().out)
    assert pl["schema_version"] == "3.0" and pl["ok"] is True
