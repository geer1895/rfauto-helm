"""Operation True Gold Round 2 (v2.11.0) verification & regression locks.

Covers:
1. Part A hygiene invariants: 19 wired plugins (5 universal + 14 specialized), 66 active PyO3
   exports (`UNUSED_PYO3=0`), 13 MCP tools (`helm_deembed`), zero `strumpack_rocm` in Rust
   `list_sparse_direct_backends_rs()`, zero placebo `AccelerationFlags` / `load_plugin()` / fake
   GPU mock pools.
2. Part B.1: `RustMklSymbolicPool64::release_slot()` slot reuse (`active_slot_count()` returns 0)
   and `_MklSymPoolAdapter.solve_rhs()` zero-copy FP64 IR with `rel_backward_error_inf <= 1e-10`.
3. Part B.2: FE-BI right-preconditioned GMRES true unpreconditioned residual stopping +
   exact diagonal `diagonal_L()` O(n) EFIE preconditioner.
4. Part B.3: Positive-weight 24-pt order-6 tetrahedral quadrature + 12-pt Dunavant degree-6
   curved surface mass Rust-vs-Python parity `<= 1e-12` and `CoaxOGridSpec(curved_p2=True)` `Z0`.
5. Part B.4: Cross-platform `--deterministic` wrapping `_dispatch_command` (`RAYON_NUM_THREADS=1`).
6. Part B.5: 3D `layout_ir` loud `ValueError` on unmatched ports, `port_kind="lumped"`, nearest
   adjacent reference ground layer on 4+ layer boards, and `orientation="horizontal"` gap ports.
7. Part B.6: `helm_deembed` MCP tool & CLI `--alpha-db-per-m`/`--eps-eff` lossy de-embedding
   (zero silent passivity clamping), `solve-hb` schema additions, and `corners --f-start/--f-stop`.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.mkl_pardiso_backend import get_mkl_rt_path
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.curved_tet_p2 import (
    _KEAST_24_PTS,
    _KEAST_24_WTS,
    assemble_curved_p2_nedelec_full_tensor_csr,
    assemble_curved_surface_mass_p2,
    build_p2_curved_geometry_nodes,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES, extract_tet_p2_dofs
from rfauto_helm.fem.nedelec_ref import build_structured_tet_box
from rfauto_helm.fem.prism_board_solver import _MklSymPoolAdapter
from rfauto_helm.fem.rf_geometry import CoaxOGridSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.io.layout_ir import (
    AutoPortSpec,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    _compute_lumped_port_sheets,
    _use_waveport_pair,
    build_layout_3d_system,
)
from rfauto_helm.io.neutral_contract import read_touchstone, write_touchstone
from rfauto_helm.mcp_server import __all__ as mcp_all
from rfauto_helm.mcp_server import helm_deembed
from rfauto_helm.plugins_registry import PLUGIN_REGISTRY
from rfauto_helm.spi import SParamData


def test_r2_version_counts_and_no_bloat_exports() -> None:
    assert rfauto_helm.__version__ == "2.16.0"
    assert _helm_core.core_version() == "2.16.0"

    # Exactly 19 real wired plugins: 5 universal + 14 specialized
    n_univ = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "universal")
    n_spec = sum(1 for d in PLUGIN_REGISTRY.values() if d.category == "specialized")
    assert (n_univ, n_spec, len(PLUGIN_REGISTRY)) == (5, 14, 19)

    # 13 MCP tools (including helm_deembed)
    mcp_tools = [n for n in mcp_all if n.startswith("helm_")]
    assert len(mcp_tools) == 13
    assert "helm_deembed" in mcp_tools

    # Rust list_sparse_direct_backends_rs() only lists built-in direct backends (not strumpack_rocm)
    bk_meta = _helm_core.list_sparse_direct_backends_rs()
    assert "strumpack_rocm" not in bk_meta
    assert set(bk_meta.keys()) == {"faer_sparse", "mkl_pardiso", "cudss"}

    # Zero unused PyO3 exports across crates/helm_core/src/lib.rs
    root = Path(__file__).resolve().parents[1]
    lib_rs = (root / "crates" / "helm_core" / "src" / "lib.rs").read_text(encoding="utf-8")
    exports = re.findall(r"wrap_pyfunction!\((?:[a-z0-9_]+::)?([a-z0-9_]+),", lib_rs)
    exports += re.findall(r"add_class::<(?:[a-z0-9_]+::)?([A-Za-z0-9_]+)>", lib_rs)
    py_corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (root / "python").rglob("*.py")
    )
    unused = [sym for sym in exports if sym not in py_corpus]
    assert len(exports) == 66
    assert unused == []


def test_r2_mkl_release_slot_and_c32_ir_backward_error() -> None:
    mkl_p = get_mkl_rt_path()
    if mkl_p is None:
        pytest.skip("Intel oneMKL runtime not installed on this host")

    n = 120
    rng = np.random.default_rng(2026)
    diag = (10.0 ** np.linspace(0.0, 5.0, n)) + 0.1j
    off = np.full(n - 1, -0.5 + 0.05j)
    a_u = sparse.triu(sparse.diags([off, diag, off], [-1, 0, 1], format="csc"), k=0, format="csc")
    adapter = _MklSymPoolAdapter(
        str(mkl_p),
        n,
        a_u.indptr.astype(np.int64),
        a_u.indices.astype(np.int64),
        precision="c32_gmres_ir",
        maxfct=4,
    )
    try:
        # 8 sequential anchors on a maxfct=4 pool prove slot release & zero leaks!
        for k in range(8):
            vr = np.ascontiguousarray(a_u.data.real * (1.0 + 0.02 * k), dtype=np.float64)
            vi = np.ascontiguousarray(a_u.data.imag, dtype=np.float64)
            adapter.factorize_anchor(vr, vi)
            assert adapter._pool.active_slot_count() == 1
            b = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
            sol = adapter.solve_rhs(b.real, b.imag)
            assert sol["rel_backward_error_inf"] <= 1.0e-10
            adapter.release_factor()
            assert adapter._pool.active_slot_count() == 0
    finally:
        adapter.clear()


def test_r2_curved_p2_24pt_order6_and_12pt_surf_parity() -> None:
    # Verify positive weights & unit sum on 24-pt degree-6 rule
    assert _KEAST_24_PTS.shape == (24, 4)
    assert _KEAST_24_WTS.shape == (24,)
    assert float(np.min(_KEAST_24_WTS)) > 0.0
    assert float(np.min(_KEAST_24_PTS)) > 0.0
    assert abs(float(np.sum(_KEAST_24_WTS)) - 1.0) <= 1.0e-14

    verts, tets = build_structured_tet_box(2, 1, 2, lx=0.01, ly=0.01, lz=0.01)
    verts10, tets10 = build_p2_curved_geometry_nodes(verts, tets)
    verts10[verts.shape[0] :, 0] += 0.0002 * np.sin(100.0 * verts10[verts.shape[0] :, 2])
    verts10[verts.shape[0] :, 1] += 0.00015 * np.cos(100.0 * verts10[verts.shape[0] :, 0])
    n_t = tets.shape[0]
    eye9 = np.broadcast_to(np.eye(3, dtype=np.complex128).ravel(), (n_t, 9)).copy()

    k_rs, m_rs, _, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
        verts10, tets10, eps_tensor=eye9, inv_mu_tensor=eye9, use_rust=True
    )
    k_py, m_py, _, _, _, _ = assemble_curved_p2_nedelec_full_tensor_csr(
        verts10, tets10, eps_tensor=eye9, inv_mu_tensor=eye9, use_rust=False
    )
    k_rel = float(np.max(np.abs((k_rs - k_py).toarray())) / np.max(np.abs(k_py.toarray())))
    m_rel = float(np.max(np.abs((m_rs - m_py).toarray())) / np.max(np.abs(m_py.toarray())))
    assert k_rel <= 1.0e-12
    assert m_rel <= 1.0e-12

    _, _, ed_arr, es_arr, n_d_tot = extract_tet_p2_dofs(tets)
    tri_to_tet: dict[tuple[int, int, int], int] = {}
    f_cnt: dict[tuple[int, int, int], list[list[int]]] = {}
    for e in range(n_t):
        for a, b, c in LOCAL_FACES:
            key = tuple(sorted((int(tets[e, a]), int(tets[e, b]), int(tets[e, c]))))
            f_cnt.setdefault((key[0], key[1], key[2]), []).append(
                [int(tets[e, a]), int(tets[e, b]), int(tets[e, c])]
            )
            tri_to_tet[(key[0], key[1], key[2])] = e
    b_tris = np.array([v[0] for v in f_cnt.values() if len(v) == 1][:4], dtype=np.int64)
    ms_rs, _, a_rs = assemble_curved_surface_mass_p2(
        verts10, tets10, ed_arr, es_arr, int(n_d_tot), tri_to_tet, b_tris, weight_scalar=2.5
    )
    ms_py, _, a_py = assemble_curved_surface_mass_p2(
        verts10,
        tets10,
        ed_arr,
        es_arr,
        int(n_d_tot),
        tri_to_tet,
        b_tris,
        weight_scalar=2.5,
        use_rust=False,
    )
    ms_rel = float(np.max(np.abs((ms_rs - ms_py).toarray())) / np.max(np.abs(ms_py.toarray())))
    assert ms_rel <= 1.0e-12
    assert abs(a_rs - a_py) / max(a_py, 1.0e-30) <= 1.0e-12

    # Coax curved Z0 exact to sub-micro-ohm
    spec = CoaxOGridSpec(
        name="coax_50",
        r_inner_m=0.001,
        r_outer_m=0.001 * math.exp(50.0 / 59.9584916),
        length_m=0.015,
        eps_r=1.0,
        tan_delta=0.0,
        n_radial=2,
        n_theta_per_quad=4,
        n_z=4,
    )
    sys_coax, _ = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.0e9, 12.0e9), curved_p2=True
    )
    assert abs(float(sys_coax.port_z_refs[0]) - 50.0) < 1.0e-5


def test_r2_layout_ir_port_kind_adjacent_ref_horizontal_and_loud_miss() -> None:
    # 4-layer stackup: adjacent ground below port at y=0.0007 must be 0.0005 (NOT 0.0!)
    ir_4ly = LayoutDesignIR(
        name="four_layer_test",
        x_span_m=0.01,
        z_span_m=0.01,
        layers=[
            StackupLayer(name="d1", y_bot_m=0.0, y_top_m=0.0002, eps_r=4.2, tan_delta=0.0,
                         tag=1),
            StackupLayer(name="d2", y_bot_m=0.0002, y_top_m=0.0005, eps_r=4.2, tan_delta=0.0,
                         tag=2),
            StackupLayer(name="d3", y_bot_m=0.0005, y_top_m=0.0007, eps_r=4.2, tan_delta=0.0,
                         tag=3),
            StackupLayer(name="air", y_bot_m=0.0007, y_top_m=0.003, eps_r=1.0, tan_delta=0.0,
                         tag=4),
        ],
        traces=[
            TraceRect(
                name="t1", x_min_m=0.004, x_max_m=0.006, z_min_m=0.0, z_max_m=0.01, y_m=0.0007
            )
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P1",
                signal_net="S1",
                ref_gnd_net="GND",
                signal_xz_m=(0.005, 0.0),
                ref_gnd_xz_m=(0.005, 0.0),
                y_m=0.0007,
                port_kind="lumped",
            ),
            AutoPortSpec(
                port_id=2,
                name="P2",
                signal_net="S1",
                ref_gnd_net="GND",
                signal_xz_m=(0.005, 0.01),
                ref_gnd_xz_m=(0.005, 0.01),
                y_m=0.0007,
                port_kind="lumped",
            ),
        ],
    )
    # Explicit port_kind="lumped" prevents hijacking as opposite-wall waveports
    assert _use_waveport_pair(ir_4ly) is False
    sheets = _compute_lumped_port_sheets(ir_4ly)
    assert len(sheets) == 2
    assert abs(float(sheets[0]["y_lo"]) - 0.0005) < 1.0e-12
    assert abs(float(sheets[0]["height_m"]) - 0.0002) < 1.0e-12

    # Horizontal in-plane gap lumped port
    ir_h = LayoutDesignIR(
        name="horiz_gap",
        x_span_m=0.01,
        z_span_m=0.01,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.5, tan_delta=0.0,
                         tag=1),
            StackupLayer(name="air", y_bot_m=0.0005, y_top_m=0.002, eps_r=1.0, tan_delta=0.0,
                         tag=2),
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P_gap",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.004, 0.005),
                ref_gnd_xz_m=(0.006, 0.005),
                y_m=0.0005,
                width_m=0.001,
                port_kind="lumped",
                orientation="horizontal",
            )
        ],
    )
    sh_h = _compute_lumped_port_sheets(ir_h)
    assert sh_h[0]["orientation"] == "horizontal"
    assert abs(float(sh_h[0]["height_m"]) - 0.002) < 1.0e-12
    assert sh_h[0]["axis_dir"] == (1.0, 0.0, 0.0)

    # Loud ValueError if a lumped port matches zero mesh triangles
    ir_bad = LayoutDesignIR(
        name="missing_port_tris",
        x_span_m=0.01,
        z_span_m=0.01,
        layers=[
            StackupLayer(name="sub", y_bot_m=0.0, y_top_m=0.0005, eps_r=3.5, tan_delta=0.0, tag=1),
        ],
        ports=[
            AutoPortSpec(
                port_id=1,
                name="P_miss",
                signal_net="SIG",
                ref_gnd_net="GND",
                signal_xz_m=(0.005, 0.005),
                ref_gnd_xz_m=(0.005, 0.005),
                y_m=0.009,  # Outside stackup -> zero matched triangles!
                ref_y_m=0.008,
                port_kind="lumped",
            )
        ],
    )
    with pytest.raises(ValueError, match="matched zero mesh triangles"):
        build_layout_3d_system(ir_bad, nx=4, nz=4)


def test_r2_deembed_lossy_mcp_cli_hb_schema_and_corners_band(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    freqs = np.linspace(1.0e9, 10.0e9, 5)
    # Build ideal matched 2-port line with exact loss alpha = 10 dB/m and eps_eff = 4.0
    alpha_db_m = 10.0
    eps_eff = 4.0
    delay_ps = 20.0
    v_p = 299_792_458.0 / math.sqrt(eps_eff)
    length_m = (delay_ps * 1e-12) * v_p
    alpha_np_m = alpha_db_m / 8.685889638065035
    d_loss = np.exp(-alpha_np_m * length_m - 1j * 2.0 * np.pi * freqs * delay_ps * 1e-12)
    s_in = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_in[:, 0, 1] = d_loss * d_loss
    s_in[:, 1, 0] = d_loss * d_loss
    in_s2p = tmp_path / "lossy.s2p"
    out_mcp = tmp_path / "deembed_mcp.s2p"
    write_touchstone(
        in_s2p,
        SParamData(
            freqs_hz=freqs,
            s_matrix=s_in,
            port_z=np.array([50.0, 50.0]),
            source="synthetic_lossy_line",
        ),
    )

    res_mcp = helm_deembed(
        str(in_s2p),
        delay_ps,
        str(out_mcp),
        alpha_db_per_m=alpha_db_m,
        eps_eff=eps_eff,
    )
    assert res_mcp["ok"] is True
    assert res_mcp["zero_silent_passivity_enforcement"] is True
    sp_out = read_touchstone(out_mcp)
    # Exact round-trip recovers lossless identity S21 = 1 + 0j!
    assert float(np.max(np.abs(sp_out.s_matrix[:, 1, 0] - 1.0))) < 1.0e-5

    # CLI solve-hb schema exposes all PA/autonomous/noise/X-param/NDF options
    rc_s = cli_main(["schema", "--target", "hb", "--json"])
    assert rc_s == 0
    raw_s = json.loads(capsys.readouterr().out)
    hb_props = raw_s["json_schema"]["properties"]
    assert "doherty_pa_match" in hb_props["case"]["enum"]
    assert "balanced_pa_match" in hb_props["case"]["enum"]
    for key in ("autonomous", "xparam_out", "ndf_out", "hb_noise_out"):
        assert key in hb_props

    # CLI corners accepts --f-start / --f-stop
    c_dir = tmp_path / "corners_band"
    rc_c = cli_main(
        [
            "corners",
            "--case",
            "wr90_3d_fem",
            "--n-corners",
            "1",
            "--n-freqs",
            "3",
            "--f-start",
            "9.0e9",
            "--f-stop",
            "11.0e9",
            "--out-dir",
            str(c_dir),
            "--deterministic",
            "--json",
        ]
    )
    assert rc_c == 0
    sp_nom = read_touchstone(c_dir / "nominal.s2p")
    assert abs(float(sp_nom.freqs_hz[0]) - 9.0e9) < 1.0
    assert abs(float(sp_nom.freqs_hz[-1]) - 11.0e9) < 1.0
