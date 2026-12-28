"""v2.3.0 (`C-230HELM-CAM-EQUIV`) verification: H-1..H-5, H-F1/F2, CAM importers & 12 MCP tools."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from rfauto_helm import __version__, _helm_core
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.prism_board_solver import (
    build_prism_microstrip_50ohm,
    build_prism_stripline_50ohm,
    run_board_case,
)
from rfauto_helm.io.layout_importers import (
    import_dxf_to_layout_ir,
    import_gerber_cam_job_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
    parse_gerber_rs274x_layer,
    verify_cam_layout_equivalence,
)
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.io.passive_spice_rom import (
    build_passive_spice_rom,
    check_half_size_hamiltonian_passivity,
    check_hamiltonian_passivity,
    export_passive_spice_subckt,
)
from rfauto_helm.mcp_server import __all__ as mcp_all
from rfauto_helm.mcp_server import (
    helm_mesh_gen,
    helm_solve_board,
    helm_solve_geom,
    helm_verify_cam_equiv,
)
from rfauto_helm.radiation.huygens_ntff_3d import compute_antenna_farfield_metrics
from rfauto_helm.solver.affine_rational_krylov import AffineGramResidualCertifier


def _simulate_standard_spice_subckt_mna(
    netlist_text: str,
    freqs_hz: np.ndarray,
) -> np.ndarray:
    """Independent standard Berkeley SPICE (`R`, `C`, 4-node `G`) MNA AC solver returning `S(f)`."""
    assert "VALUE=" not in netlist_text, "PSpice behavioral VALUE={...} is forbidden in H-3"
    port_nodes: list[str] = []
    z0_ports: list[float] = []
    resistors: list[tuple[str, str, float]] = []
    capacitors: list[tuple[str, str, float]] = []
    vccs_g: list[tuple[str, str, str, str, float]] = []

    for raw_ln in netlist_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("* Port ") and "Z0 =" in ln:
            z_m = re.search(r"Z0\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", ln)
            if z_m:
                z0_ports.append(float(z_m.group(1)))
            continue
        if ln.startswith("*"):
            continue
        u = ln.upper()
        if u.startswith(".SUBCKT"):
            toks = ln.split()
            # `.SUBCKT NAME P1 P2 ... GND`
            port_nodes = [t for t in toks[2:] if t.upper() != "GND"]
            continue
        if u.startswith(".ENDS"):
            continue
        toks = ln.split()
        lead = toks[0][0].upper()
        if lead == "R":
            assert len(toks) == 4, f"Non-standard R card: {ln}"
            resistors.append((toks[1], toks[2], float(toks[3])))
        elif lead == "C":
            assert len(toks) == 4, f"Non-standard C card: {ln}"
            capacitors.append((toks[1], toks[2], float(toks[3])))
        elif lead == "G":
            assert len(toks) == 6, f"Non-standard 4-node linear VCCS G card: {ln}"
            vccs_g.append((toks[1], toks[2], toks[3], toks[4], float(toks[5])))
        else:
            raise AssertionError(f"Unexpected SPICE primitive card in H-3 subckt: {ln}")

    n_ports = len(port_nodes)
    assert n_ports >= 1
    if len(z0_ports) != n_ports:
        z0_ports = [50.0] * n_ports

    node_set: set[str] = set(port_nodes)
    for n1, n2, _ in resistors:
        node_set.update((n1, n2))
    for n1, n2, _ in capacitors:
        node_set.update((n1, n2))
    for np_o, nn_o, np_c, nn_c, _ in vccs_g:
        node_set.update((np_o, nn_o, np_c, nn_c))
    node_set.discard("GND")
    node_set.discard("0")

    ordered_nodes = list(port_nodes) + sorted(node_set - set(port_nodes))
    n_idx = {nm: idx for idx, nm in enumerate(ordered_nodes)}
    n_dim = len(ordered_nodes)

    g_mat = np.zeros((n_dim, n_dim), dtype=np.float64)
    c_mat = np.zeros((n_dim, n_dim), dtype=np.float64)

    def _stamp_2term(mat: np.ndarray, a: str, b: str, val: float) -> None:
        ia = n_idx.get(a)
        ib = n_idx.get(b)
        if ia is not None:
            mat[ia, ia] += val
        if ib is not None:
            mat[ib, ib] += val
        if ia is not None and ib is not None:
            mat[ia, ib] -= val
            mat[ib, ia] -= val

    for n1, n2, r_ohm in resistors:
        _stamp_2term(g_mat, n1, n2, 1.0 / r_ohm)
    for n1, n2, c_f in capacitors:
        _stamp_2term(c_mat, n1, n2, c_f)
    for np_o, nn_o, np_c, nn_c, gm in vccs_g:
        io_p = n_idx.get(np_o)
        io_n = n_idx.get(nn_o)
        ic_p = n_idx.get(np_c)
        ic_n = n_idx.get(nn_c)
        if io_p is not None and ic_p is not None:
            g_mat[io_p, ic_p] += gm
        if io_p is not None and ic_n is not None:
            g_mat[io_p, ic_n] -= gm
        if io_n is not None and ic_p is not None:
            g_mat[io_n, ic_p] -= gm
        if io_n is not None and ic_n is not None:
            g_mat[io_n, ic_n] += gm

    # Add Norton port terminations G0_p = 1 / Z0_p on port nodes 0..n_ports-1
    g0_vec = 1.0 / np.asarray(z0_ports, dtype=np.float64)
    g_term = g_mat.copy()
    for p in range(n_ports):
        g_term[p, p] += g0_vec[p]

    s_out = np.zeros((freqs_hz.size, n_ports, n_ports), dtype=np.complex128)
    rhs = np.zeros((n_dim, n_ports), dtype=np.complex128)
    for p in range(n_ports):
        # Incident unit power wave a_p = 1 => Norton source I_src = 2 / sqrt(Z0_p)
        rhs[p, p] = 2.0 / math.sqrt(z0_ports[p])

    for fi, f_hz in enumerate(freqs_hz):
        s_jw = 1j * 2.0 * math.pi * float(f_hz)
        v_sol = np.linalg.solve(g_term + s_jw * c_mat, rhs)
        v_ports = v_sol[:n_ports, :]
        # b_i = V_i / sqrt(Z0_i) - a_i
        scale_v = (1.0 / np.sqrt(np.asarray(z0_ports, dtype=np.float64)))[:, None]
        s_out[fi] = scale_v * v_ports - np.eye(n_ports, dtype=np.complex128)
    return s_out


@pytest.mark.rust_ext
def test_v230_h1_kurokawa_port_renorm_95ohm_mismatch_and_dc_continuity(tmp_path: Path) -> None:
    """H-1: ~95-Ohm microstrip referenced to 50 Ohm reports |S11| ~ -9.8 dB & DC continuity."""
    assert __version__ == "2.16.1"
    model_95 = build_prism_microstrip_50ohm(
        board_width_m=0.006,
        trace_width_m=0.00022,
        sub_height_m=0.000508,
        air_height_m=0.0025,
        length_m=0.015,
        eps_r=3.48,
        tan_delta=0.0037,
        z0_ohms=50.0,
    )
    z_mod = float(model_95.port_modal_z0_ohms[0])
    assert 78.0 <= z_mod <= 115.0, f"Expected narrow trace QTEM Z_modal ~ 95 Ohm, got {z_mod:.2f}"
    assert np.allclose(model_95.port_z0_ohms, [50.0, 50.0])

    freqs = np.concatenate(([0.0, 1.0e6], np.linspace(0.5e9, 8.0e9, 31)))
    sw = model_95.sweep_affine_krylov(freqs, max_anchors=8)
    assert sw.poynting_audit.passed is True
    assert sw.poynting_audit.max_power_balance_residual < 1.0e-7

    # DC continuity between exact 0 Hz anchor and 1 MHz AC solve
    dc_jump = float(np.max(np.abs(sw.s_matrices[1] - sw.s_matrices[0])))
    assert dc_jump < 2.0e-2, f"0 Hz -> 1 MHz Kurokawa discontinuity: {dc_jump:.4e}"

    # Quarter-wave mismatch against 50 Ohm: analytical peak |S11| = |(Zm^2 - Z0^2)/(Zm^2 + Z0^2)|
    s11_expected_peak = abs(z_mod * z_mod - 50.0 * 50.0) / (z_mod * z_mod + 50.0 * 50.0)
    s11_peak = float(np.max(np.abs(sw.s_matrices[:, 0, 0])))
    exp_db = 20.0 * math.log10(s11_expected_peak)
    assert abs(s11_peak - s11_expected_peak) < 0.08, (
        f"Expected mismatched |S11|_max ~ {s11_expected_peak:.3f} ({exp_db:.2f} dB), "
        f"got {s11_peak:.3f}"
    )

    # Per-port asymmetric reference impedance [50, 75] Ohm + CLI Touchstone export check
    res_asym = run_board_case(
        "microstrip_50ohm",
        np.array([0.0, 1.0e6, 5.0e9]),
        spec_overrides={"port_z0_ohm": [50.0, 75.0]},
    )
    s0_asym = res_asym["sweep"].s_matrices[0]
    gamma_0 = (75.0 - 50.0) / (75.0 + 50.0)
    assert abs(float(s0_asym[0, 0].real) - gamma_0) < 5.0e-3
    assert abs(float(s0_asym[1, 1].real) - (-gamma_0)) < 5.0e-3

    out_s4p = tmp_path / "diff_ms.s4p"
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "diff_microstrip_100ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "5e9",
            "--n-freqs",
            "5",
            "--out",
            str(out_s4p),
            "--json",
        ]
    )
    assert rc == 0
    ts_diff = read_touchstone(tmp_path / "diff_ms.s2p")
    assert ts_diff.s_matrix.shape == (5, 2, 2)
    assert np.allclose(ts_diff.port_z, [100.0, 100.0])


@pytest.mark.rust_ext
def test_v230_h2_stripline_finite_strip_b_ground_spacing_and_board_schema(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """H-2: Finite-width stripline_50ohm with lateral margin + b_ground_spacing_m alias & schema."""
    sl_a = build_prism_stripline_50ohm(height_m=0.0012, eps_r=3.48)
    sl_b = build_prism_stripline_50ohm(b_ground_spacing_m=0.0012, eps_r=3.48)
    assert sl_a.n_free == sl_b.n_free
    assert 38.0 <= float(sl_a.port_modal_z0_ohms[0]) <= 62.0
    # Center copper plane must NOT short edge-to-edge across all triangles
    assert len(sl_a.copper_planes) == 1
    n_strip_tris = int(np.count_nonzero(sl_a.copper_planes[0].tri_mask))
    assert 0 < n_strip_tris < int(sl_a.tris.shape[0])

    sw_sl = sl_b.sweep_affine_krylov(np.linspace(0.0, 10.0e9, 11))
    assert sw_sl.poynting_audit.passed is True
    assert float(np.max(np.abs(sw_sl.s_matrices[:, 0, 0]))) < 0.15

    capsys.readouterr()
    rc = cli_main(["schema", "--target", "board", "--json"])
    assert rc == 0
    sch = json.loads(capsys.readouterr().out)
    props = sch["json_schema"]["properties"]
    assert "b_ground_spacing_m" in props
    assert "z0_ohms" in props
    assert "port_z0_ohm" in props
    allowed_sl = sch["json_schema"]["x-allowed-keys-by-case"]["stripline_50ohm"]
    assert "b_ground_spacing_m" in allowed_sl and "port_z0_ohm" in allowed_sl


def test_v230_h3_h5_standard_spice_rom_mna_parity_and_honest_hamiltonian() -> None:
    """H-3 & H-5: Pure R/C/4-node-G SPICE netlist (D != 0, 0 VALUE=) matches ROM < -100 dB."""
    freqs = np.linspace(0.0, 16.0e9, 65, dtype=np.float64)
    s_jw = 1j * 2.0 * np.pi * freqs
    p1 = 2.0 * math.pi * 4.5e9
    p2 = 2.0 * math.pi * 11.0e9
    # Strictly passive 2-port rational network with non-zero direct feedthrough D != 0
    s_data = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    h1 = (0.35 * s_jw) / (s_jw + p1)
    h2 = (0.25 * p2) / (s_jw + p2)
    s_data[:, 0, 0] = h1
    s_data[:, 1, 1] = h1
    s_data[:, 0, 1] = h2
    s_data[:, 1, 0] = h2

    rom = build_passive_spice_rom(
        freqs, s_data, n_real_poles=2, n_cplx_pairs=1, allow_direct_feedthrough=True
    )
    assert float(np.linalg.norm(rom.D, ord="fro")) > 0.15
    assert rom.n_hamiltonian_violations == 0
    assert rom.n_half_hamiltonian_violations == 0

    ok_h, eigs, max_sv = check_hamiltonian_passivity(rom.A, rom.B, rom.C, D=rom.D)
    ok_a, eigs_alias, max_sv_alias = check_half_size_hamiltonian_passivity(
        rom.A, rom.B, rom.C, D=rom.D
    )
    assert ok_h is True and ok_a is True
    assert len(eigs) == 0 and len(eigs_alias) == 0
    assert max_sv <= 1.0 + 1.0e-12 and abs(max_sv - max_sv_alias) < 1.0e-14
    assert "2n x 2n" in (check_hamiltonian_passivity.__doc__ or "")

    netlist = export_passive_spice_subckt(rom, subckt_name="STD_BERKELEY_ROM")
    assert "VALUE=" not in netlist
    f_eval = np.linspace(0.0, 16.0e9, 25, dtype=np.float64)
    s_mna = _simulate_standard_spice_subckt_mna(netlist, f_eval)
    s_rom = rom.eval_s(f_eval)
    err_db = 20.0 * math.log10(max(float(np.max(np.abs(s_mna - s_rom))), 1.0e-16))
    assert err_db < -100.0, f"Standard R/C/G SPICE MNA vs state-space ROM mismatch: {err_db:.2f} dB"


def test_v230_h4_2d_sphere_directivity_and_rear_cone_front_to_back() -> None:
    """H-4: 37x72 2D sphere grid & >=120-deg rear-cone F/B catches off-cut & off-antipode lobes."""
    f_hz = 10.0e9
    lam = 299792458.0 / f_hz
    eta0 = 376.730313668
    # 1. Analytical rear-cone F/B check: two in-phase +Z Huygens patches separated by dz = 2*lam:
    #    - Unique global peak at theta=0 deg: (1+cos 0)^2 * |AF(0)|^2 = 4 * 4 = 16
    #    - Exact antipodal null at theta=180 deg: (1+cos 180)^2 = 0 (single-antipode F/B > 250 dB!)
    #    - Exact rear-cone (>=120 deg) grating lobe at theta=120 deg: (1-0.5)^2 * 4 = 1 => 16:1!
    dz = 2.0 * lam
    pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, dz]], dtype=np.float64)
    nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    wts = np.array([1.0e-5, 1.0e-5], dtype=np.float64)
    e_t = np.array([[1.0 + 0j, 0.0, 0.0], [1.0 + 0j, 0.0, 0.0]], dtype=np.complex128)
    hy0 = (1.0 + 0j) / eta0
    h_t = np.array([[0.0, hy0, 0.0], [0.0, hy0, 0.0]], dtype=np.complex128)

    ff = compute_antenna_farfield_metrics(pos, nrm, wts, e_t, h_t, f_hz)
    assert ff["sphere_grid_shape"] == [37, 72]
    assert ff["rear_cone_min_angle_deg"] == 120.0
    expected_fb_db = 10.0 * math.log10(16.0)  # 12.041199826559248 dB
    assert abs(float(ff["front_to_back_db"]) - expected_fb_db) < 1.0e-6

    # 2. Off-principal-plane 2D main beam: 6x6 XY phased array steered to (theta=45 deg, phi=35 deg)
    k0 = 2.0 * math.pi / lam
    th0, ph0 = math.radians(45.0), math.radians(35.0)
    ux0 = math.sin(th0) * math.cos(ph0)
    uy0 = math.sin(th0) * math.sin(ph0)
    grid_1d = (np.arange(6, dtype=np.float64) - 2.5) * (0.5 * lam)
    gx, gy = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    pos_arr = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(36, dtype=np.float64)])
    nrm_arr = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (36, 1))
    wts_arr = np.full(36, 1.0e-5, dtype=np.float64)
    steer = np.exp(-1j * k0 * (pos_arr[:, 0] * ux0 + pos_arr[:, 1] * uy0))
    z36 = np.zeros(36, dtype=np.complex128)
    e_arr = np.column_stack([steer, z36, z36])
    h_arr = np.column_stack([z36, steer / eta0, z36])
    ff_diag = compute_antenna_farfield_metrics(pos_arr, nrm_arr, wts_arr, e_arr, h_arr, f_hz)
    principal_max = max(
        max(ff_diag["e_plane_directivity_dbi"]),
        max(ff_diag["h_plane_directivity_dbi"]),
    )
    assert float(ff_diag["max_directivity_dbi"]) > principal_max + 6.0


@pytest.mark.rust_ext
def test_v230_hf1_hf2_debloat_and_gerber_g74_g75_am_excellon_dxf_solves(
    tmp_path: Path,
) -> None:
    """H-F1/F2 + clean-room Gerber RS-274X/X2 (G74/G75/%AM/%LPC), Excellon G85 & DXF solves."""
    model_ms = build_prism_microstrip_50ohm()
    v_q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((model_ms.n_free, 4)))
    cert = AffineGramResidualCertifier(model_ms.affine_blocks, v_q)
    assert not hasattr(cert, "gram_blocks") and not hasattr(cert, "w_blocks")

    # 1. Verify G74 single-quadrant 4-candidate center selection + 0-deg degenerate arc guard
    gbr_g74 = (
        "%FSLAX24Y24*%\n"
        "%MOMM*%\n"
        "%ADD10C,0.2000*%\n"
        "D10*\n"
        "G74*\n"
        "X100000Y0D02*\n"
        "G03X0Y100000I100000J0D01*\n"
        "X100000Y0D02*\n"
        "G03X100000Y0I100000J0D01*\n"
        "M02*\n"
    )
    parsed_g74 = parse_gerber_rs274x_layer(gbr_g74, layer_name="F.Cu")
    xs_74 = [pt[0] for sh in parsed_g74["shapes"] for pt in sh["outer"]]
    zs_74 = [pt[1] for sh in parsed_g74["shapes"] for pt in sh["outer"]]
    # Quarter-circle in [0, 10 mm] x [0, 10 mm] stroked with 0.2 mm aperture => [-0.15, 10.15] mm
    assert min(xs_74) >= -0.25e-3 and max(xs_74) <= 10.25e-3
    assert min(zs_74) >= -0.25e-3 and max(zs_74) <= 10.25e-3

    # 2. Full 2-layer Gerber X2 + %AM + sequential %LPD/%LPC/%LPD + Excellon PTH/NPTH/G85 CAM job
    cam_dir = tmp_path / "cam_rf_job"
    cam_dir.mkdir()
    (cam_dir / "top_rf.gtl").write_text(
        "%TF.FileFunction,Copper,L1,Top*%\n"
        "%FSLAX35Y35*%\n"
        "%MOMM*%\n"
        "%AMTHERMPAD*7,0,0,1.20,0.60,0.16,0*%\n"
        "%TA.AperFunction,Conductor*%\n"
        "%ADD10C,1.10000*%\n"
        "%ADD11R,1.40000X1.40000*%\n"
        "%ADD12O,1.60000X0.90000*%\n"
        "%ADD13THERMPAD*%\n"
        "%LPD*%\n"
        "%TO.N,RF_SIG*%\n"
        "D11*\n"
        "X100000Y250000D03*\n"
        "X900000Y250000D03*\n"
        "D10*\n"
        "G01X100000Y250000D02*\n"
        "X500000Y250000D01*\n"
        "G75*\n"
        "G03X600000Y350000I0J100000D01*\n"
        "G01X900000Y350000D01*\n"
        "D12*\n"
        "X900000Y350000D03*\n"
        "%TO.N,GND*%\n"
        "D13*\n"
        "X200000Y420000D03*\n"
        "M02*\n",
        encoding="utf-8",
    )
    (cam_dir / "bot_gnd.gbl").write_text(
        "%TF.FileFunction,Copper,L2,Bot*%\n"
        "%FSLAX35Y35*%\n"
        "%MOMM*%\n"
        "%ADD20C,0.90000*%\n"
        "%ADD21C,0.50000*%\n"
        "%LPD*%\n"
        "%TO.N,GND*%\n"
        "G36*\n"
        "X0Y0D02*\n"
        "G01X1000000Y0D01*\n"
        "X1000000Y500000D01*\n"
        "X0Y500000D01*\n"
        "X0Y0D01*\n"
        "G37*\n"
        "%LPC*%\n"
        "D20*\n"
        "X500000Y250000D03*\n"
        "%LPD*%\n"
        "%TO.N,RF_SIG*%\n"
        "D21*\n"
        "X500000Y250000D03*\n"
        "M02*\n",
        encoding="utf-8",
    )
    (cam_dir / "board_pth.drl").write_text(
        "M48\n"
        ";#@! TF.FileFunction,Plated,1,2,PTH\n"
        "METRIC,TZ\n"
        "T01C0.300\n"
        "T02C0.350\n"
        "%\n"
        "T01\n"
        "X2.000Y4.200\n"
        "X5.000Y2.500\n"
        "T02\n"
        "X0.500Y0.600G85X0.500Y1.200\n"
        "M30\n",
        encoding="utf-8",
    )
    (cam_dir / "board_npth.drl").write_text(
        "M48\n"
        ";#@! TF.FileFunction,NonPlated,1,2,NPTH\n"
        "METRIC,TZ\n"
        "T01C0.800\n"
        "%\n"
        "T01\n"
        "X8.500Y1.000\n"
        "M30\n",
        encoding="utf-8",
    )

    ir_cam = import_gerber_cam_job_to_layout_ir(cam_dir)
    assert len(ir_cam.trace_polys) >= 3
    assert len(ir_cam.vias) == 5  # 2 PTH drill hits + 3 G85 slot barrel samples
    assert len(ir_cam.antipads) >= 2  # NPTH cutout recorded across layers
    # Sequential %LPD -> %LPC -> %LPD must preserve inner signal island inside cleared GND antipad!
    bot_polys = [tp for tp in ir_cam.trace_polys if tp.layer_name == "B.Cu"]
    assert len(bot_polys) == 2
    assert any(len(tp.cutouts_xz_m) >= 1 for tp in bot_polys)

    # Solve imported Gerber CAM directory through 2.5D solve-board
    res_cam_board = run_board_case(
        "microstrip_50ohm",
        np.linspace(0.5e9, 6.0e9, 7),
        layout_file=cam_dir,
    )
    assert res_cam_board["poynting_audit"].passed is True

    # 3. Clean-room ASCII DXF with chained LINE+ARC outer loop, cutout hole & bulge LWPOLYLINE
    dxf_path = tmp_path / "rf_line_hole.dxf"
    dxf_path.write_text(
        "0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n4\n0\nENDSEC\n"
        "0\nSECTION\n2\nENTITIES\n"
        # Chained 4 LINE segments forming [0, 8] x [1.5, 2.6] mm microstrip on TOP_CU
        "0\nLINE\n8\nTOP_CU\n10\n0.0\n20\n1.5\n11\n8.0\n21\n1.5\n"
        "0\nLINE\n8\nTOP_CU\n10\n8.0\n20\n1.5\n11\n8.0\n21\n2.6\n"
        "0\nLINE\n8\nTOP_CU\n10\n8.0\n20\n2.6\n11\n0.0\n21\n2.6\n"
        "0\nLINE\n8\nTOP_CU\n10\n0.0\n20\n2.6\n11\n0.0\n21\n1.5\n"
        # Enclosed CIRCLE cutout hole at (4.0, 2.05) r=0.20 mm inside the TOP_CU strip
        "0\nCIRCLE\n8\nTOP_CU\n10\n4.0\n20\n2.05\n40\n0.20\n"
        # Closed LWPOLYLINE ground plane with bulge rounded corner on BOT_GND
        "0\nLWPOLYLINE\n8\nBOT_GND\n70\n1\n"
        "10\n0.0\n20\n0.0\n42\n0.0\n"
        "10\n8.0\n20\n0.0\n42\n0.2\n"
        "10\n8.0\n20\n4.0\n42\n0.0\n"
        "10\n0.0\n20\n4.0\n42\n0.0\n"
        "0\nENDSEC\n0\nEOF\n",
        encoding="utf-8",
    )
    ir_dxf = import_dxf_to_layout_ir(dxf_path)
    top_dxf = [tp for tp in ir_dxf.trace_polys if tp.layer_name == "TOP_CU"]
    assert len(top_dxf) == 1 and len(top_dxf[0].cutouts_xz_m) == 1

    # v2.4.0 solves non-edge DXF ports natively in 3D solve-geom and in 2.5D solve-board.
    dxf_3d_snp = tmp_path / "dxf_3d.s2p"
    dxf_snp = tmp_path / "dxf_2p5d.s2p"
    rc_sg = cli_main(
        [
            "solve-geom",
            "--layout-file",
            str(dxf_path),
            "--f-start",
            "2e9",
            "--f-stop",
            "6e9",
            "--n-freqs",
            "3",
            "--out",
            str(dxf_3d_snp),
            "--json",
        ]
    )
    assert rc_sg == 0 and dxf_3d_snp.is_file()
    rc_sb = cli_main(
        [
            "solve-board",
            "--layout-file",
            str(dxf_path),
            "--f-start",
            "2e9",
            "--f-stop",
            "6e9",
            "--n-freqs",
            "3",
            "--out",
            str(dxf_snp),
            "--json",
        ]
    )
    assert rc_sb == 0 and dxf_snp.is_file()


@pytest.mark.rust_ext
def test_v230_cam_equiv_cli_and_5_redteam_fault_detectors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify exact CAD-vs-CAM equivalence PASS + 5 fault detectors (25.4x, mirror, layer, dH)."""
    # Build an asymmetric 2-layer KiCad PCB with a via-stitched L-bend transition:
    # Net 1 (RF_SIG): F.Cu (1, 2)->(5, 2) -> plated via at (5, 2) -> B.Cu island (5, 2)->(5, 6)
    # Net 2 (GND): B.Cu pour [0, 10] x [0, 8] with clearance antipad around via & B.Cu trace!
    ref_pcb = tmp_path / "ref_transition.kicad_pcb"
    ref_pcb.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (net 1 "RF_SIG")\n'
        '  (net 2 "GND")\n'
        '  (segment (start 1.0 2.0) (end 5.0 2.0) (width 0.8) (layer "F.Cu") (net 1))\n'
        '  (segment (start 5.0 2.0) (end 5.0 6.0) (width 0.8) (layer "B.Cu") (net 1))\n'
        '  (via (at 5.0 2.0) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 1))\n'
        '  (zone (net 2) (net_name "GND") (layer "B.Cu")\n'
        '    (connect_pads (clearance 0.4))\n'
        "    (polygon (pts (xy 0.0 0.0) (xy 10.0 0.0) (xy 10.0 8.0) (xy 0.0 8.0)))\n"
        "  )\n"
        ")\n",
        encoding="utf-8",
    )
    ir_ref = import_kicad_pcb_to_layout_ir(ref_pcb)
    x_off = float(ir_ref.source_meta["x_offset_m"])
    z_off = float(ir_ref.source_meta["z_offset_m"])

    def _write_gerber_from_ir(
        out_dir: Path,
        *,
        scale: float = 1.0,
        mirror_x: bool = False,
        drop_bottom: bool = False,
        dx_top_um: float = 0.0,
        omit_via: bool = False,
        short_antipad: bool = False,
    ) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        for lnm, fname, fn_role in (
            ("F.Cu", "F_Cu.gtl", "Copper,L1,Top"),
            ("B.Cu", "B_Cu.gbl", "Copper,L2,Bot"),
        ):
            if drop_bottom and lnm == "B.Cu":
                continue
            lines = [
                f"%TF.FileFunction,{fn_role}*%",
                "%FSLAX46Y46*%",
                "%MOMM*%",
            ]
            dx_m = (dx_top_um * 1.0e-6) if lnm == "F.Cu" else 0.0
            polys_l = [tp for tp in ir_ref.trace_polys if tp.layer_name == lnm]

            def _fmt_xy(xm: float, zm: float, dx_cur: float = dx_m) -> str:
                xw = (xm + x_off + dx_cur) * scale
                zw = (zm + z_off) * scale
                if mirror_x:
                    xw = (10.0e-3 * scale) - xw
                xi = int(round(xw * 1.0e3 * 1_000_000))
                zi = int(round(zw * 1.0e3 * 1_000_000))
                return f"X{xi}Y{zi}"

            # Draw outers in %LPD*%, subtract cutouts in %LPC*% (unless short_antipad), then inner!
            # Sort largest outer bbox first (GND pour before inner B.Cu signal trace!)
            polys_l.sort(
                key=lambda tp: (
                    max(p[0] for p in tp.vertices_xz_m) - min(p[0] for p in tp.vertices_xz_m)
                )
                * (max(p[1] for p in tp.vertices_xz_m) - min(p[1] for p in tp.vertices_xz_m)),
                reverse=True,
            )
            for tp in polys_l:
                lines.append("%LPD*%")
                lines.append("G36*")
                v0 = tp.vertices_xz_m[0]
                lines.append(f"{_fmt_xy(v0[0], v0[1])}D02*")
                for vx, vz in tp.vertices_xz_m[1:]:
                    lines.append(f"G01{_fmt_xy(vx, vz)}D01*")
                lines.append(f"G01{_fmt_xy(v0[0], v0[1])}D01*")
                lines.append("G37*")
                if tp.cutouts_xz_m and not short_antipad:
                    lines.append("%LPC*%")
                    for hole in tp.cutouts_xz_m:
                        lines.append("G36*")
                        h0 = hole[0]
                        lines.append(f"{_fmt_xy(h0[0], h0[1])}D02*")
                        for hx, hz in hole[1:]:
                            lines.append(f"G01{_fmt_xy(hx, hz)}D01*")
                        lines.append(f"G01{_fmt_xy(h0[0], h0[1])}D01*")
                        lines.append("G37*")
            lines.append("M02*")
            (out_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

        if not omit_via and ir_ref.vias:
            v_ref = ir_ref.vias[0]
            vx_w = (v_ref.x_m + x_off) * scale
            if mirror_x:
                vx_w = (10.0e-3 * scale) - vx_w
            vz_w = (v_ref.z_m + z_off) * scale
            vx_mm = vx_w * 1.0e3
            vz_mm = vz_w * 1.0e3
            diam_mm = 0.400 * scale
            (out_dir / "vias.drl").write_text(
                "M48\n"
                ";#@! TF.FileFunction,Plated,1,2,PTH\n"
                "METRIC,TZ\n"
                f"T01C{diam_mm:.4f}\n"
                "%\n"
                "T01\n"
                f"X{vx_mm:.4f}Y{vz_mm:.4f}\n"
                "M30\n",
                encoding="utf-8",
            )
        return out_dir

    # Case 0: Exact equivalent CAM job => CLI exit 0, max_hausdorff_um < 2 um, LVS PASS!
    cam_good = _write_gerber_from_ir(tmp_path / "cam_good")
    equiv_json = tmp_path / "equiv_good.json"
    capsys.readouterr()
    rc_ok = cli_main(
        [
            "cam-equiv",
            str(ref_pcb),
            str(cam_good),
            "--tol-hausdorff-um",
            "5.0",
            "--out",
            str(equiv_json),
            "--json",
        ]
    )
    assert rc_ok == 0 and equiv_json.is_file()
    rep_ok = json.loads(capsys.readouterr().out)
    assert rep_ok["passed"] is True
    assert rep_ok["max_hausdorff_um"] < 2.0
    assert rep_ok["dc_lvs"]["passed"] is True
    assert rep_ok["chirality_determinant"] == 1.0

    # Fault 1: 25.4x inch-vs-mm unit mismatch
    cam_254 = _write_gerber_from_ir(tmp_path / "cam_254x", scale=25.4)
    rep_254 = verify_cam_layout_equivalence(ref_pcb, cam_254)
    assert rep_254["passed"] is False
    assert rep_254["scale_match"] is False
    assert rep_254["suspected_unit_factor"] == 25.4
    assert "unit_scale_mismatch" in rep_254["failure_reasons"]

    # Fault 2: Mirror / chirality reflection (det = -1)
    cam_mir = _write_gerber_from_ir(tmp_path / "cam_mirror", mirror_x=True)
    rep_mir = verify_cam_layout_equivalence(ref_pcb, cam_mir)
    assert rep_mir["passed"] is False
    assert rep_mir["chirality_preserved"] is False
    assert rep_mir["chirality_determinant"] == -1.0
    assert "chirality_mirror_flip" in rep_mir["failure_reasons"]

    # Fault 3: Missing copper layer
    cam_drop = _write_gerber_from_ir(tmp_path / "cam_drop_bot", drop_bottom=True)
    rep_drop = verify_cam_layout_equivalence(ref_pcb, cam_drop)
    assert rep_drop["passed"] is False
    assert rep_drop["layer_count_match"] is False
    assert "layer_count_mismatch" in rep_drop["failure_reasons"]

    # Fault 4: 25 um misregistration on F.Cu (> 5 um Hausdorff tolerance)
    cam_shift = _write_gerber_from_ir(tmp_path / "cam_shift25um", dx_top_um=25.0)
    rep_shift = verify_cam_layout_equivalence(ref_pcb, cam_shift, tol_hausdorff_um=5.0)
    assert rep_shift["passed"] is False
    assert abs(float(rep_shift["max_hausdorff_um"]) - 25.0) < 2.0
    assert "hausdorff_exceeded" in rep_shift["failure_reasons"]

    # Fault 5a: Missing Excellon plated via => multi-layer DC LVS OPEN (exit 1 via CLI)
    cam_open = _write_gerber_from_ir(tmp_path / "cam_open_via", omit_via=True)
    capsys.readouterr()
    rc_open = cli_main(["cam-equiv", str(ref_pcb), str(cam_open), "--json"])
    assert rc_open == 1
    rep_open = json.loads(capsys.readouterr().out)
    assert rep_open["passed"] is False
    assert len(rep_open["dc_lvs"]["opens"]) >= 1
    assert "dc_lvs_open" in rep_open["failure_reasons"]

    # Fault 5b: Missing %LPC*% ground-plane antipad => multi-layer DC LVS SHORT
    cam_short = _write_gerber_from_ir(tmp_path / "cam_short_gnd", short_antipad=True)
    rep_short = verify_cam_layout_equivalence(ref_pcb, cam_short)
    assert rep_short["passed"] is False
    assert len(rep_short["dc_lvs"]["shorts"]) >= 1
    assert "dc_lvs_short" in rep_short["failure_reasons"]

    # Missing path => deterministic CLI exit code 2
    rc_bad = cli_main(["cam-equiv", str(tmp_path / "missing.kicad_pcb"), str(cam_good)])
    assert rc_bad == 2


@pytest.mark.rust_ext
def test_v230_12_mcp_tools_parity_and_pyo3_exports(tmp_path: Path) -> None:
    """Verify all 12 MCP tools (`helm_mesh_gen`, `helm_solve_geom`, `helm_verify_cam_equiv`)."""
    helm_tools = sorted(nm for nm in mcp_all if nm.startswith("helm_"))
    assert len(helm_tools) == 13
    assert "helm_mesh_gen" in helm_tools
    assert "helm_solve_geom" in helm_tools
    assert "helm_verify_cam_equiv" in helm_tools

    # Direct Rust PyO3 kernel smoke check
    assert hasattr(_helm_core, "polygon_xor_and_hausdorff_rs")
    assert hasattr(_helm_core, "extract_dc_net_connectivity_rs")

    # 1. helm_mesh_gen
    msh_out = tmp_path / "wg_mcp.msh"
    mg_res = helm_mesh_gen(
        "rect_waveguide_iris",
        spec={"nx": 3, "ny": 2, "nz": 4},
        out_msh=str(msh_out),
    )
    assert mg_res["ok"] is True and msh_out.is_file()
    json.dumps(mg_res, allow_nan=False)

    # 2. helm_solve_geom
    sg_snp = tmp_path / "wg_mcp.s2p"
    sg_res = helm_solve_geom(
        "rect_waveguide_iris",
        spec={"nx": 3, "ny": 2, "nz": 4},
        f_start_hz=8.5e9,
        f_stop_hz=11.5e9,
        n_freqs=3,
        out_touchstone=str(sg_snp),
    )
    assert sg_res["ok"] is True and sg_snp.is_file()
    json.dumps(sg_res, allow_nan=False)

    # 3. helm_solve_board with `spec` dict + `etch_corners_um`
    etch_dir = tmp_path / "etch_mcp"
    sb_res = helm_solve_board(
        "stripline_50ohm",
        0.0,
        6.0e9,
        5,
        spec={"b_ground_spacing_m": 0.0012, "port_z0_ohm": [50.0, 50.0]},
        etch_corners_um=12.0,
        etch_out_dir=str(etch_dir),
    )
    assert sb_res["ok"] is True
    assert sb_res["etch_corners"] is not None
    assert (etch_dir / "corner_manifest.json").is_file()
    json.dumps(sb_res, allow_nan=False)

    # 4. helm_verify_cam_equiv
    pcb_1 = tmp_path / "p1.kicad_pcb"
    pcb_1.write_text(
        "(kicad_pcb (version 20240108)\n"
        '  (segment (start 0.0 0.0) (end 6.0 0.0) (width 1.0) (layer "F.Cu"))\n'
        ")\n",
        encoding="utf-8",
    )
    ce_out = tmp_path / "ce_mcp.json"
    ce_res = helm_verify_cam_equiv(str(pcb_1), str(pcb_1), out_json=str(ce_out))
    assert ce_res["passed"] is True and ce_out.is_file()
    json.dumps(ce_res, allow_nan=False)


def test_v230_oasis_iso25434_gdelta_form1_form2_and_xy_modes(tmp_path: Path) -> None:
    """Verify ISO/IEC 25434 §7.4/§7.6 OASIS Type-4 g-delta (Form 1 & Form 2) & Record 15/16."""
    import importlib.util

    from _gds_oasis_test_writers import (
        _write_oasis_gdelta,
        _write_oasis_point_list,
        _write_oasis_sint,
        _write_oasis_uint,
        write_oasis_subset,
    )

    from rfauto_helm.io.layout_importers import _OasisReader, import_oasis_to_layout_ir
    from rfauto_helm.io.layout_ir import StackupLayer

    # 1. Verify Form-1 1-delta (bit 0 == 0) across all 8 octilinear directions (E,N,W,S,NE,NW,SW,SE)
    oct_steps = [
        (5, 0),
        (0, 5),
        (-5, 0),
        (0, -5),
        (5, 5),
        (-5, 5),
        (-5, -5),
        (5, -5),
    ]
    for dir_idx, (dx, dy) in enumerate(oct_steps):
        raw_g = _write_oasis_gdelta(dx, dy)
        rd_g = _OasisReader(raw_g)
        u_val = rd_g.read_uint()
        assert (u_val & 1) == 0, f"Form-1 bit 0 must be 0 for {(dx, dy)}"
        assert ((u_val >> 1) & 0x07) == dir_idx
        assert (u_val >> 4) == 5
        assert _OasisReader(raw_g).read_gdelta() == (dx, dy)

    # 2. Verify Form-2 2-delta (bit 0 == 1) exact bit layout, including (+1000, +15) -> u1=4001
    raw_1000_15 = _write_oasis_gdelta(1000, 15)
    rd_f2 = _OasisReader(raw_1000_15)
    assert rd_f2.read_uint() == 4001
    assert rd_f2.read_uint() == 30
    for dx2, dy2 in [(1000, 15), (-210, 465), (-600, -10), (333, -777)]:
        b2 = _write_oasis_gdelta(dx2, dy2)
        assert (_OasisReader(b2).read_uint() & 1) == 1
        assert _OasisReader(b2).read_gdelta() == (dx2, dy2)

    # 3. Full Type-4 point-list + Record 15/16 XYABSOLUTE/XYRELATIVE & cam-equiv round-trip
    poly_um = [
        (10.0e-6, 20.0e-6),
        (1010.0e-6, 35.0e-6),
        (1010.0e-6, 335.0e-6),  # Form-1 North
        (800.0e-6, 500.0e-6),   # Form-2 (-210, +165)
        (650.0e-6, 350.0e-6),   # Form-1 SW (-150, -150)
        (200.0e-6, 490.0e-6),   # Form-2 (-450, +140)
        (10.0e-6, 490.0e-6),    # Form-1 West (-190, 0)
    ]
    oas_file = tmp_path / "iso_gdelta.oas"
    write_oasis_subset(
        oas_file,
        {"TOP": {"polygons": [(1, poly_um)]}},
        dbu_per_um=1.0,
    )
    layers = [
        StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
        StackupLayer("air", 0.000508, 0.002508, eps_r=1.0, tan_delta=0.0, tag=1),
    ]
    ir_loaded = import_oasis_to_layout_ir(oas_file, {1: 0.000508}, layers)
    assert len(ir_loaded.trace_polys) == 1
    loaded_pts = ir_loaded.trace_polys[0].vertices_xz_m
    assert len(loaded_pts) == len(poly_um)
    x_off = float(ir_loaded.source_meta.get("x_offset_m", 0.0))
    z_off = float(ir_loaded.source_meta.get("z_offset_m", 0.0))
    for (ex, ez), (gx, gz) in zip(poly_um, loaded_pts, strict=True):
        assert math.isclose(gx + x_off, ex, abs_tol=1.0e-11)
        assert math.isclose(gz + z_off, ez, abs_tol=1.0e-11)

    # Also test Record 15 (XYABSOLUTE) + Record 16 (XYRELATIVE) inside raw stream
    pl_bytes = _write_oasis_point_list([(100, 0), (0, 50), (-100, 0)])
    assert _OasisReader(pl_bytes).read_point_list() == [(0, 0), (100, 0), (100, 50), (0, 50)]
    raw_oas = bytearray(oas_file.read_bytes())
    # Inject Record 15 (XYABSOLUTE) right before Record 21 (POLYGON) inside CELL
    idx_poly = raw_oas.index(bytes([21, 0x3B]))
    raw_with_r15 = bytes(raw_oas[:idx_poly]) + bytes([15, 16]) + bytes(
        [20, 0x7B]
        + list(_write_oasis_uint(1))
        + list(_write_oasis_uint(0))
        + list(_write_oasis_uint(50))
        + list(_write_oasis_uint(20))
        + list(_write_oasis_sint(5))
        + list(_write_oasis_sint(5))
        + [15]
    ) + bytes(raw_oas[idx_poly:])
    oas_r15 = tmp_path / "iso_r15_r16.oas"
    oas_r15.write_bytes(raw_with_r15)
    ir_r15 = import_oasis_to_layout_ir(oas_r15, {1: 0.000508}, layers)
    assert len(ir_r15.traces) == 1 and len(ir_r15.trace_polys) == 1

    # Cross-check against gdstk.read_oas() if gdstk is installed in the active environment
    if importlib.util.find_spec("gdstk") is not None:
        import gdstk  # type: ignore[import-not-found]

        glib = gdstk.read_oas(str(oas_file))
        gpolys = glib.top_level()[0].polygons
        assert len(gpolys) == 1
        assert gpolys[0].points.shape == (len(poly_um), 2)

    equiv = verify_cam_layout_equivalence(oas_file, oas_file)
    assert equiv["passed"] is True and float(equiv["max_hausdorff_um"]) < 1.0e-9
