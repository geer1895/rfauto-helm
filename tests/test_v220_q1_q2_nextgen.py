"""v2.2.0 Q1 Memory/Speed + Q2 Next-Gen Feature Regression Suite (`C-220HELM-12M`).

Covers:
1. Q1 memory & speed architectural invariants:
   - Untuned 2-terminal SMD R/L/C grouping (`<= 3` affine blocks) + equal-alpha port block merging
     keeping `Q <= 11` with machine-precision parity (`< 1e-12`) against individual outer products;
   - `~0 MB` streaming `AffineGramResidualCertifier` (`_lazy_gram_blocks is None`, parity `< 1e-13`)
     and `n_freqs <= n_seed_baseline` direct anchor bypass (`0` `dx_a` solves);
   - KiCad unfilled `(zone ...)` `i_overlay` polygon fill (trace clearance + via antipad cutouts)
     and RF-Net / ROI auto-cropping replacing whole-board `18x18` Cartesian decimation;
   - `patch_antenna` H-plane mirror symmetry (`detect_symmetry_involutions() >= 1`), `MKLPardiso`
     bounded LRU slot eviction + lazy refactorization, and `solve-geom --farfield` field reuse;
   - `microstrip_50ohm` non-PML compact assembly (`kx_layers == []`) and sparse single-dielectric
     2D QTEM port solve.
2. Q2 next-gen RF/EM/HB/CAD features:
   - Multi-conductor QTEM port modes: `cpwg_50ohm` and 4-port `diff_microstrip_100ohm`;
   - General N-port `.sNp` (`N >= 3`) Schur cascade with Kurokawa `Z0` renormalization and
     frequency-proportional `"smd_pad"` lumped admittance scaling;
   - 2-tone HB `--z-bb-ohm`, `imd3_asymmetry_db`, Load-Pull `opt_imd3` & `two_tone_summary`
     (`raw2` convergence/timing), and `solve-hb --rfpack` on custom `y_em` specs;
   - `passive_spice_rom` proper `D != 0` direct-feedthrough support with half-size Hamiltonian
     passivity certification;
   - CLI `rfauto-helm eigen` + 9th MCP tool `helm_extract_poles_q` (CORK & FEAST) and
     `helm_solve_board` `layout_ports` / `gradients_path` exposure;
   - Clean-room IPC-2581 Rev B/C XML PCB importer (`import_ipc2581_to_layout_ir` + `solve-board
     --layout-file` + XXE `DOCTYPE`/`ENTITY` rejection).
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from rfauto_helm import __version__
from rfauto_helm.backends.faer_sparse_backend import FaerSparseBackend
from rfauto_helm.backends.mkl_pardiso_backend import MKLPardisoBackend, MKLPardisoSymbolicPool
from rfauto_helm.cli import main as cli_main
from rfauto_helm.fem.prism_board_solver import (
    LumpedBoardElement,
    PrismBoardModel,
    build_prism_board_from_layout_ir,
    build_prism_cpwg_50ohm,
    build_prism_diff_microstrip_100ohm,
    build_prism_microstrip_50ohm,
)
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec
from rfauto_helm.fem.smd_schur_cascade import BoardSmdSchurTuner, parse_smd_bindings_arg
from rfauto_helm.io.layout_importers import (
    import_ipc2581_to_layout_ir,
    import_kicad_pcb_to_layout_ir,
)
from rfauto_helm.io.passive_spice_rom import (
    build_passive_spice_rom,
    export_passive_spice_subckt,
    simulate_spice_rom_nonlinear_transient,
)
from rfauto_helm.mcp_server import helm_extract_poles_q, helm_solve_board
from rfauto_helm.solver.affine_rational_krylov import AffineGramResidualCertifier

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.rust_ext
def test_v220_q1_lumped_port_grouping_streaming_certifier_and_direct_bypass() -> None:
    """Verify Q <= 11 with 66 lumped R/L/C SMDs, ~0 MB streaming certifier, and <=5f bypass."""
    assert __version__ == "2.11.0"
    base = build_prism_microstrip_50ohm(board_width_m=0.006, length_m=0.008)
    assert base.kx_layers == [], "Non-PML board model must not retain 24 directional PML matrices"

    rng = np.random.default_rng(20261225)
    _ = rng
    n_free = base.n_free
    lumped_66: list[LumpedBoardElement] = []
    for k in range(22):
        rlc_specs = (
            ("R", 50.0 + k),
            ("L", (1.5 + 0.1 * k) * 1e-9),
            ("C", (0.5 + 0.05 * k) * 1e-12),
        )
        for kind, val in rlc_specs:
            mv = np.zeros(base.n_total_dofs, dtype=np.float64)
            d0 = int(base.free_dofs[(7 * k + len(lumped_66)) % n_free])
            d1 = int(base.free_dofs[(7 * k + len(lumped_66) + 3) % n_free])
            mv[d0] = 0.25
            mv[d1] = -0.15
            lumped_66.append(LumpedBoardElement(f"{kind}{k + 1}", kind, val, mv))

    # Build 4-port board with 66 R/L/C lumped elements (would have been Q = 75+ before v2.2.0!)
    p_vecs = [
        base.port_vecs[0],
        base.port_vecs[1],
        base.port_vecs[0] * 0.5,
        base.port_vecs[1] * 0.5,
    ]

    def _beta_fn(f_hz: float) -> float:
        return 2.0 * math.pi * f_hz * math.sqrt(2.85) / 299792458.0 * 1.0e-3

    model4 = PrismBoardModel(
        name="ms_4p_66smd",
        verts_2d_m=base.verts_2d_m,
        tris=base.tris,
        layers=base.layers,
        copper_planes=base.copper_planes,
        pec_walls=base.pec_walls,
        extra_pec_dofs=base.extra_pec_dofs,
        port_mode_vectors=p_vecs,
        port_alpha_fn=lambda f_hz: [_beta_fn(f_hz)] * 4,
        port_dalpha_domega_fn=lambda _f_hz: [math.sqrt(2.85) / 299792458.0 * 1.0e-3] * 4,
        lumped_elements=lumped_66,
    )
    assert len(model4.lumped_blocks) == 3
    assert len(model4.affine_blocks) <= 11, f"Expected Q <= 11, got Q={len(model4.affine_blocks)}"

    # Verify grouped R/L/C + merged ports matches explicit 66-element + 4-port assembly to < 1e-12
    f_test = 3.5e9
    omega = 2.0 * math.pi * f_test
    mu_l0 = 4.0e-7 * math.pi * 1.0e-3
    a_grp, _ = model4.assemble_at(f_test)
    a_base_4p = base.affine_blocks[0] * 0.0
    # Reconstruct ungrouped reference from base dielectric/GSTC + 4 individual ports + 66 SMDs
    c_b, _ = base.eval_affine_coeffs(f_test)
    n_base_np = sum(1 for flag in base.non_port_mask if flag)
    for q_b in range(n_base_np):
        a_base_4p = a_base_4p + complex(c_b[q_b]) * base.affine_blocks[q_b]
    for bp in model4.port_blocks:
        a_base_4p = a_base_4p + (1j * _beta_fn(f_test)) * bp
    for le in model4.lumped_elements:
        vf = le.mode_vec
        nz = np.flatnonzero(np.abs(vf) > 0.0)
        mat_le = sparse.coo_matrix(
            (np.outer(vf[nz], vf[nz]).ravel(), (np.repeat(nz, nz.size), np.tile(nz, nz.size))),
            shape=(n_free, n_free),
        ).tocsr()
        if le.kind == "R":
            c_le = 1j * omega * mu_l0 / le.value_si
        elif le.kind == "L":
            c_le = mu_l0 / le.value_si
        else:
            c_le = -(omega * omega) * mu_l0 * le.value_si
        a_base_4p = a_base_4p + c_le * mat_le
    rel_asm_diff = float(sparse.linalg.norm(a_grp - a_base_4p)) / max(
        float(sparse.linalg.norm(a_grp)), 1.0e-30
    )
    assert rel_asm_diff < 1.0e-12, f"Grouped affine block mismatch: {rel_asm_diff:.3e}"

    # Verify streaming AffineGramResidualCertifier exposes zero 5.58 GB gram_blocks/w_blocks
    v_rand, _ = np.linalg.qr(rng.standard_normal((n_free, 6)))
    cert = AffineGramResidualCertifier(
        model4.affine_blocks, v_rand, port_mode_vecs=model4.port_mode_mat
    )
    assert not hasattr(cert, "gram_blocks")
    assert not hasattr(cert, "w_blocks")
    c_mat = np.array([model4.eval_affine_coeffs(f)[0] for f in (1.5e9, 3.0e9, 4.5e9)])
    amps_mat = np.array([model4.port_amp_at(f) for f in (1.5e9, 3.0e9, 4.5e9)])
    b_list = [model4.port_rhs_at(f) for f in (1.5e9, 3.0e9, 4.5e9)]
    xh_b = rng.standard_normal((3, 6, 4)) + 1j * rng.standard_normal((3, 6, 4))
    res_stream = cert.eval_rel_residual_batch(c_mat, xh_b, amps_mat)
    assert not hasattr(cert, "gram_blocks"), "Streaming batch must not expose 4D Gram!"
    for idx_f, f_v in enumerate((1.5e9, 3.0e9, 4.5e9)):
        a_f, _ = model4.assemble_at(f_v)
        xf = v_rand @ xh_b[idx_f]
        bf = b_list[idx_f]
        exact_r = float(np.linalg.norm(bf - a_f @ xf)) / float(np.linalg.norm(bf))
        assert abs(float(res_stream[idx_f]) - exact_r) / max(exact_r, 1.0) < 1.0e-13

    # Verify n_freqs <= 5 direct anchor bypass skips derivative solves completely
    sw_5f = base.sweep_affine_krylov(np.linspace(1.0e9, 5.0e9, 5), max_anchors=8, min_anchors=3)
    assert sw_5f.n_factorizations == 5
    assert sw_5f.gram_residual_max == 0.0
    assert sw_5f.poynting_audit.passed is True


@pytest.mark.rust_ext
def test_v220_q1_kicad_unfilled_zone_ioverlay_fill_and_roi_crop(tmp_path: Path) -> None:
    """Verify unfilled KiCad `(zone ...)` i_overlay boolean fill & RF-Net/ROI auto-cropping."""
    # Generate a 60 mm x 50 mm board with an RF section in [2..16, 4..10] mm, an unfilled GND
    # copper pour zone (no `filled_polygon`!), and >130 far-away digital pads to trigger ROI crop.
    far_pads = "\n".join(
        f'  (footprint "C_0402" (layer "F.Cu") (at {25.0 + (i % 15) * 2.0:.2f} '
        f'{18.0 + (i // 15) * 2.5:.2f}) (attr smd)\n'
        f'    (fp_text reference "CD{i + 1}" (at 0 0) (layer "F.SilkS"))\n'
        f'    (fp_text value "100nF" (at 0 0) (layer "F.Fab"))\n'
        f'    (pad "1" smd rect (at -0.4 0) (size 0.5 0.5) (layers "F.Cu") (net 3 "VDD"))\n'
        f'    (pad "2" smd rect (at 0.4 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "GND"))\n'
        f"  )"
        for i in range(70)
    )
    pcb_txt = f"""(kicad_pcb (version 20221018) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.508)
        (material "RO4350B") (epsilon_r 3.48) (loss_tangent 0.0037))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "RF_IN")
  (net 3 "VDD")
  (footprint "Connector_Coaxial:SMA_Edge" (layer "F.Cu") (at 3.0 7.0)
    (fp_text reference "J1" (at 0 0) (layer "F.SilkS"))
    (fp_text value "SMA" (at 0 0) (layer "F.Fab"))
    (pad "1" smd rect (at 0 0) (size 1.1 1.1) (layers "F.Cu") (net 2 "RF_IN"))
    (pad "2" thru_hole circle (at 0 2.2) (size 1.4 1.4) (drill 0.7) (layers "*.Cu") (net 1 "GND"))
  )
  (footprint "Connector_Coaxial:SMA_Edge" (layer "F.Cu") (at 14.0 7.0)
    (fp_text reference "J2" (at 0 0) (layer "F.SilkS"))
    (fp_text value "SMA" (at 0 0) (layer "F.Fab"))
    (pad "1" smd rect (at 0 0) (size 1.1 1.1) (layers "F.Cu") (net 2 "RF_IN"))
    (pad "2" thru_hole circle (at 0 2.2) (size 1.4 1.4) (drill 0.7) (layers "*.Cu") (net 1 "GND"))
  )
  (segment (start 3.0 7.0) (end 14.0 7.0) (width 1.1) (layer "F.Cu") (net 2))
  (via (at 8.5 8.5) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu") (net 3))
  (zone (net 1) (net_name "GND") (layer "F.Cu") (connect_pads (clearance 0.35))
    (polygon (pts (xy 2.0 4.5) (xy 15.0 4.5) (xy 15.0 9.8) (xy 2.0 9.8)))
  )
{far_pads}
)
"""
    pcb_path = tmp_path / "unfilled_zone_rf.kicad_pcb"
    pcb_path.write_text(pcb_txt, encoding="utf-8")

    ir = import_kicad_pcb_to_layout_ir(pcb_path, None, None, clean_boolean=True)
    zone_polys = [tp for tp in ir.trace_polys if tp.name.startswith("zone_fill_")]
    assert len(zone_polys) >= 1, "Unfilled KiCad (zone ...) must be filled via i_overlay!"
    assert any(len(tp.cutouts_xz_m) >= 1 for tp in zone_polys) or len(zone_polys) >= 2

    model, ports_meta = build_prism_board_from_layout_ir(ir, max_2d_tris=1200)
    assert model.snap_meta.get("rf_roi_cropped") is True
    assert ports_meta["n_ports"] == 2
    sw = model.sweep_affine_krylov(np.linspace(1.0e9, 5.0e9, 5), max_anchors=5)
    assert sw.poynting_audit.passed is True


@pytest.mark.rust_ext
def test_v220_q1_patch_symmetry_mkl_lru_and_farfield_reuse(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify patch_antenna H-plane symmetry, zero-extra-LU --farfield, and MKL bounded LRU."""
    spec = RectPatchAntennaSpec(
        patch_length_m=0.0076,
        patch_width_m=0.0092,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        n_patch_x=4,
        n_patch_y=4,
        n_sub_z=1,
        n_air_xy=2,
        n_air_top=2,
        n_air_bot=1,
    )
    sys_em, _ = build_rf_system_from_spec(
        spec, mode_freq_hz=9.8e9, port_freq_range_hz=(9.0e9, 10.6e9)
    )
    invs = sys_em.detect_symmetry_involutions()
    assert len(invs) >= 1, "Mirrored Kuhn patch mesh must admit H-plane mirror symmetry!"

    # Verify CLI solve-geom --farfield does NOT call FaerSparseBackend.factorize in postprocessing
    spec_path = tmp_path / "patch_small.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "patch_antenna",
                "patch_length_m": 0.0076,
                "patch_width_m": 0.0092,
                "sub_h_m": 0.000762,
                "eps_r": 3.48,
                "tan_delta": 0.0037,
                "n_patch_x": 4,
                "n_patch_y": 4,
                "n_sub_z": 1,
                "n_air_xy": 2,
                "n_air_top": 2,
                "n_air_bot": 1,
            }
        ),
        encoding="utf-8",
    )
    orig_fac = FaerSparseBackend.factorize
    faer_direct_calls: list[int] = []

    def _spy_fac(self: FaerSparseBackend, *args: object, **kwargs: object) -> None:
        faer_direct_calls.append(1)
        orig_fac(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(FaerSparseBackend, "factorize", _spy_fac)
    ff_json = tmp_path / "ff.json"
    rc = cli_main(
        [
            "solve-geom",
            "--spec",
            str(spec_path),
            "--f-start",
            "9.2e9",
            "--f-stop",
            "10.4e9",
            "--n-freqs",
            "5",
            "--farfield",
            str(ff_json),
            "--json",
        ]
    )
    assert rc == 0
    out_j = json.loads(capsys.readouterr().out)
    assert out_j["ok"] is True
    assert len(faer_direct_calls) == 0, "--farfield must reuse solved field without 2nd Faer LU!"
    ff_data = json.loads(ff_json.read_text(encoding="utf-8"))
    assert math.isfinite(float(ff_data["gain_dbi"]))
    assert 0.0 < float(ff_data["rad_efficiency"]) <= 1.05

    # Verify MKLPardisoSymbolicPool bounded LRU slot eviction + lazy refactorization on revisit
    if MKLPardisoBackend.is_available():
        n_m = 32
        ia = np.arange(n_m + 1, dtype=np.int32)
        ja = np.arange(n_m, dtype=np.int32)
        v0 = np.linspace(2.0, 5.0, n_m, dtype=np.complex128) + 0.2j
        pool = MKLPardisoSymbolicPool(
            n_m,
            ia,
            ja,
            is_complex_symmetric=True,
            precision="complex128",
            maxfct=2,
            max_live_slots=2,
            a_init=v0,
        )
        try:
            slots = [pool.factorize_values(v0 * (1.0 + 0.3 * k)) for k in range(4)]
            assert pool.eviction_count >= 2
            rhs = np.ones(n_m, dtype=np.complex128)
            # Slot 0 was evicted; calling solve() must lazily refactorize and return exact answer!
            x0 = slots[0].solve(rhs)
            assert float(np.max(np.abs(x0 - rhs / v0))) < 1.0e-12
        finally:
            pool.close()


@pytest.mark.rust_ext
def test_v220_q2_cpwg_50ohm_and_diff_microstrip_100ohm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify multi-conductor QTEM `cpwg_50ohm` and 4-port `diff_microstrip_100ohm` modes."""
    # 1. CPWG 50 Ohm
    cpwg = build_prism_cpwg_50ohm(length_m=0.006)
    sw_cpwg = cpwg.sweep_affine_krylov(np.linspace(1.0e9, 12.0e9, 12), max_anchors=6)
    assert sw_cpwg.poynting_audit.passed is True
    s11_max_lin = max(float(np.max(np.abs(sw_cpwg.s_matrices[:, 0, 0]))), 1e-15)
    s21_min_lin = max(float(np.min(np.abs(sw_cpwg.s_matrices[:, 1, 0]))), 1e-15)
    max_s11_cpwg_db = float(20.0 * np.log10(s11_max_lin))
    min_s21_cpwg_db = float(20.0 * np.log10(s21_min_lin))
    assert max_s11_cpwg_db < -18.0, f"CPWG S11 too high: {max_s11_cpwg_db:.2f} dB"
    assert min_s21_cpwg_db > -0.35, f"CPWG S21 insertion loss too high: {min_s21_cpwg_db:.2f} dB"

    # 2. Differential microstrip 100 Ohm (2-port odd-mode QTEM +0.5 V / -0.5 V, Z_diff = 100 Ohm!)
    diff_m = build_prism_diff_microstrip_100ohm(length_m=0.006)
    assert diff_m.n_ports == 2
    assert abs(diff_m.z0_ohms - 100.0) < 1.0e-9
    sw_diff = diff_m.sweep_affine_krylov(np.linspace(1.0e9, 10.0e9, 10), max_anchors=6)
    assert sw_diff.poynting_audit.passed is True
    s_dd11 = sw_diff.s_matrices[:, 0, 0]
    s_dd21 = sw_diff.s_matrices[:, 1, 0]
    max_sdd11_db = float(20.0 * np.log10(max(float(np.max(np.abs(s_dd11))), 1e-15)))
    min_sdd21_db = float(20.0 * np.log10(max(float(np.min(np.abs(s_dd21))), 1e-15)))
    assert max_sdd11_db < -18.0, f"Diff microstrip Sdd11 too high: {max_sdd11_db:.2f} dB"
    assert min_sdd21_db > -0.35, f"Diff microstrip Sdd21 too low: {min_sdd21_db:.2f} dB"

    # CLI check for new board cases
    rc = cli_main(
        [
            "solve-board",
            "--case",
            "cpwg_50ohm",
            "--f-start",
            "1e9",
            "--f-stop",
            "8e9",
            "--n-freqs",
            "5",
            "--out",
            str(tmp_path / "cpwg.s2p"),
            "--json",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()


@pytest.mark.rust_ext
def test_v220_q2_nport_s3p_schur_kurokawa_renorm_and_smd_pad_admittance(tmp_path: Path) -> None:
    """Verify 3-port `.s3p` Schur cascade with 75->50 Ohm Kurokawa renorm & smd_pad scaling."""
    # Build a passive reciprocal 3-port resistive star/tee network in 75-Ohm Touchstone format:
    # Three 25-Ohm series resistors meeting at a central node -> symmetric passive 3-port!
    z_ref_ts = 75.0
    r_arm = 25.0
    # Y-matrix of 3 resistors r_arm meeting at floating center node (sum G_i = 3/r_arm):
    g_a = 1.0 / r_arm
    y3 = np.full((3, 3), -(g_a * g_a) / (3.0 * g_a), dtype=np.complex128)
    np.fill_diagonal(y3, g_a - (g_a * g_a) / (3.0 * g_a))
    # S in 75-Ohm reference vs 50-Ohm reference
    s75 = np.linalg.solve(
        (np.eye(3) + z_ref_ts * y3).T, (np.eye(3) - z_ref_ts * y3).T
    ).T
    s50_expected = np.linalg.solve(
        (np.eye(3) + 50.0 * y3).T, (np.eye(3) - 50.0 * y3).T
    ).T

    s3p_lines = ["# GHZ S RI R 75"]
    for f_ghz in (0.0, 2.0, 6.0):
        vals = " ".join(
            f"{s75[r, c].real:.12e} {s75[r, c].imag:.12e}"
            for r in range(3)
            for c in range(3)
        )
        s3p_lines.append(f"{f_ghz:.6f} {vals}")
    s3p_path = tmp_path / "tee_75ohm.s3p"
    s3p_path.write_text("\n".join(s3p_lines) + "\n", encoding="utf-8")

    specs = parse_smd_bindings_arg(f"U1={s3p_path}")
    assert specs["U1"].kind == "s2p"

    # Synthetic 5-port full EM S-matrix (2 external ports + 3 internal U1 pads at 50 Ohm)
    freqs = np.array([1.0e9, 3.0e9, 5.0e9], dtype=np.float64)
    s_full = np.zeros((3, 5, 5), dtype=np.complex128)
    # Port 0 -> internal pad 2, Port 1 -> internal pad 3, pad 4 terminated inside EM
    for k in range(3):
        s_full[k, 0, 2] = s_full[k, 2, 0] = 0.95
        s_full[k, 1, 3] = s_full[k, 3, 1] = 0.95
        s_full[k, 4, 4] = 0.10  # passive reflection at 3rd branch
    tuner = BoardSmdSchurTuner(
        freqs_hz=freqs,
        s_em_full=s_full,
        n_ext_ports=2,
        slot_bindings=[(specs["U1"], (0, 1, 2))],
        z0_ext_ohm=50.0,
    )
    # Verify Kurokawa 75->50 Ohm renormalization happened accurately inside BoardSmdSchurTuner!
    s_blk, pz_raw = tuner._s2p_cache["U1"]
    assert np.allclose(pz_raw, 75.0)
    assert float(np.max(np.abs(s_blk[0] - s50_expected))) < 1.0e-11
    cas_res = tuner.cascade(compute_gradients=False)
    s_casc = np.asarray(cas_res["s_matrix"], dtype=np.complex128)
    assert s_casc.shape == (3, 2, 2)
    assert float(np.max(np.linalg.svd(s_casc, compute_uv=False))) <= 1.0 + 1.0e-12

    # Verify KiCad 3-pin component U1 promotes to 3 internal "smd_pad" ports with lumped scaling
    pcb_3p = tmp_path / "u1_3port.kicad_pcb"
    pcb_3p.write_text(
        """(kicad_pcb (version 20221018) (generator pcbnew)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 0 "") (net 1 "GND") (net 2 "RF1") (net 3 "RF2") (net 4 "BIAS")
  (footprint "Connector:SMA" (layer "F.Cu") (at 2.0 5.0)
    (fp_text reference "J1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 1.0 1.0) (layers "F.Cu") (net 2 "RF1"))
    (pad "2" thru_hole circle (at 0 2.0) (size 1.2 1.2) (drill 0.6) (layers "*.Cu") (net 1 "GND"))
  )
  (footprint "Connector:SMA" (layer "F.Cu") (at 12.0 5.0)
    (fp_text reference "J2" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 1.0 1.0) (layers "F.Cu") (net 3 "RF2"))
    (pad "2" thru_hole circle (at 0 2.0) (size 1.2 1.2) (drill 0.6) (layers "*.Cu") (net 1 "GND"))
  )
  (footprint "Package_TO_SOT_SMD:SOT-23" (layer "F.Cu") (at 7.0 5.0)
    (fp_text reference "U1" (at 0 0) (layer "F.SilkS"))
    (fp_text value "TEE" (at 0 0) (layer "F.Fab"))
    (pad "1" smd rect (at -1.0 0) (size 0.6 0.6) (layers "F.Cu") (net 2 "RF1"))
    (pad "2" smd rect (at 1.0 0) (size 0.6 0.6) (layers "F.Cu") (net 3 "RF2"))
    (pad "3" smd rect (at 0 1.1) (size 0.6 0.6) (layers "F.Cu") (net 4 "BIAS"))
  )
  (segment (start 2.0 5.0) (end 6.0 5.0) (width 1.0) (layer "F.Cu") (net 2))
  (segment (start 8.0 5.0) (end 12.0 5.0) (width 1.0) (layer "F.Cu") (net 3))
)
""",
        encoding="utf-8",
    )
    ir_3p = import_kicad_pcb_to_layout_ir(pcb_3p, None, None, clean_boolean=True)
    assert "U1" in ir_3p.component_pads and len(ir_3p.component_pads["U1"]) == 3
    m_3p, _meta_3p = build_prism_board_from_layout_ir(ir_3p, smd_bindings={"U1": str(s3p_path)})
    assert m_3p.n_ports == 5
    assert m_3p.snap_meta["n_ext_ports"] == 2
    assert m_3p.snap_meta["n_smd_internal_ports"] == 3
    slots_3p = m_3p.snap_meta["smd_schur_slots"]
    assert len(slots_3p) == 1 and slots_3p[0][0].name == "U1" and slots_3p[0][1] == (0, 1, 2)
    a_1g = m_3p.port_alpha_fn(1.0e9)
    a_2g = m_3p.port_alpha_fn(2.0e9)
    # Internal "smd_pad" ports [2, 3, 4] scale linearly with omega * mu0 * L0 / Z0!
    ratio_smd = complex(a_2g[2]) / complex(a_1g[2])
    assert abs(ratio_smd - 2.0) < 1.0e-12


@pytest.mark.rust_ext
def test_v220_q2_twotone_hb_zbb_asymmetry_optimd3_and_custom_yem_rfpack(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify 2-tone `--z-bb-ohm`, `imd3_asymmetry_db`, `opt_imd3`, `raw2`, & `y_em` rfpack."""
    rc1 = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "4.0",
            "--two-tone-df-mhz",
            "25.0",
            "--z-bb-ohm",
            "8.0",
            "--json",
        ]
    )
    assert rc1 == 0
    j_bb8 = json.loads(capsys.readouterr().out)

    rc2 = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "4.0",
            "--two-tone-df-mhz",
            "25.0",
            "--z-bb-ohm",
            "400.0",
            "--json",
        ]
    )
    assert rc2 == 0
    j_bb400 = json.loads(capsys.readouterr().out)
    assert "imd3_asymmetry_db" in j_bb8["metrics"]
    assert "memory_asymmetry_flag" in j_bb8["metrics"]
    assert j_bb8["two_tone"]["z_bb_ohm"] == 8.0
    assert j_bb400["two_tone"]["z_bb_ohm"] == 400.0
    assert abs(float(j_bb8["metrics"]["imd3_dbc"]) - float(j_bb400["metrics"]["imd3_dbc"])) > 1.0e-4

    # 2-tone Load-Pull: opt_imd3 & raw2 two_tone_summary
    rc_lp = cli_main(
        [
            "solve-hb",
            "--case",
            "hemt_pa_match",
            "--f0-ghz",
            "3.5",
            "--n-harmonics",
            "3",
            "--pin-dbm",
            "4.0",
            "--two-tone-df-mhz",
            "20.0",
            "--z-bb-ohm",
            "25.0",
            "--load-pull",
            "--lp-rings",
            "2",
            "--lp-angles",
            "6",
            "--json",
        ]
    )
    assert rc_lp == 0
    j_lp = json.loads(capsys.readouterr().out)
    assert j_lp["opt_imd3"] is not None
    assert j_lp["two_tone_summary"] is not None
    assert j_lp["two_tone_summary"]["n_converged"] == j_lp["n_points"]
    assert j_lp["two_tone_summary"]["wall_time_ms"] > 0.0
    all_imd3 = [
        float(pt["imd3_dbc"])
        for pt in j_lp["load_pull_receipt"]["points"]
        if pt["converged"] and pt.get("two_tone_converged", True)
    ]
    assert abs(float(j_lp["opt_imd3"]["imd3_dbc"]) - min(all_imd3)) < 1.0e-12

    # Custom y_em spec + --rfpack (previously failed because s_em_nominal was None!)
    rfp_hb = tmp_path / "hb_custom_yem.rfpack.zip"
    rc_sp = cli_main(
        [
            "solve-hb",
            "--spec",
            str(REPO_ROOT / "examples" / "specs" / "hb_diode_min.json"),
            "--rfpack",
            str(rfp_hb),
            "--json",
        ]
    )
    assert rc_sp == 0
    j_sp = json.loads(capsys.readouterr().out)
    assert j_sp["ok"] is True and rfp_hb.is_file()
    with zipfile.ZipFile(rfp_hb) as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["schema_version"] == "1.0"
        assert "hb_receipt" in manifest["files"]
        assert manifest["touchstone"] == "nominal.s1p"
        assert "nominal.s1p" in zf.namelist()


def test_v220_q2_passive_spice_rom_direct_feedthrough_d_nonzero() -> None:
    """Verify `D != 0` proper state-space fitting & half-size Hamiltonian passivity enforcement."""
    freqs = np.linspace(0.0, 20.0e9, 81, dtype=np.float64)
    w = 2.0 * np.pi * freqs
    # Analytic passive reciprocal 2-port with non-zero high-frequency feedthrough D_inf:
    # S(s) = D_inf + C_true (s I - A_true)^{-1} B_true  (broadband resistive attenuator + pole)
    d_inf = np.array([[0.18, 0.52], [0.52, 0.18]], dtype=np.float64)
    p0 = 2.0 * np.pi * 4.0e9
    s_samples = np.empty((freqs.size, 2, 2), dtype=np.complex128)
    for k, wk in enumerate(w):
        frac = p0 / (p0 + 1j * wk)
        s_samples[k] = d_inf + frac * np.array([[0.05, 0.22], [0.22, 0.05]], dtype=np.complex128)

    rom_proper = build_passive_spice_rom(
        freqs, s_samples, n_real_poles=2, n_cplx_pairs=2, allow_direct_feedthrough=True
    )
    rom_strict = build_passive_spice_rom(
        freqs, s_samples, n_real_poles=2, n_cplx_pairs=2, allow_direct_feedthrough=False
    )
    assert float(np.linalg.norm(rom_proper.D, ord="fro")) > 0.25
    assert rom_proper.n_half_hamiltonian_violations == 0
    assert rom_proper.max_sv_over_axis <= 1.0 + 1.0e-12
    assert rom_proper.fit_rel_err < 1.0e-3
    assert rom_proper.fit_rel_err < 0.05 * rom_strict.fit_rel_err

    netlist = export_passive_spice_subckt(rom_proper, subckt_name="ROM_D_NONZERO")
    assert "VALUE=" not in netlist and "RPORT1 " in netlist and "CX1 " in netlist
    tr = simulate_spice_rom_nonlinear_transient(rom_proper, n_steps=200, dt_s=3.0e-12)
    assert tr["stable"] is True and tr["converged_all_steps"] is True


@pytest.mark.rust_ext
def test_v220_q2_eigen_cli_9th_mcp_and_board_mcp_ports_gradients(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify `rfauto-helm eigen` CLI, 9th MCP `helm_extract_poles_q`, and board MCP outputs."""
    eig_out = tmp_path / "eigen_cork.json"
    rc = cli_main(
        [
            "eigen",
            "--case",
            "cavity_2p5d",
            "--f-start",
            "8.2e9",
            "--f-stop",
            "9.2e9",
            "--n-modes",
            "2",
            "--method",
            "cork",
            "--out",
            str(eig_out),
            "--json",
        ]
    )
    assert rc == 0
    j_cork = json.loads(capsys.readouterr().out)
    assert j_cork["ok"] is True and j_cork["n_modes_found"] >= 1 and eig_out.is_file()
    f0_cork = float(j_cork["modes"][0]["freq_real_hz"])
    q0_cork = float(j_cork["modes"][0]["q_unloaded"])
    assert 8.2e9 <= f0_cork <= 9.2e9 and q0_cork > 10.0
    assert float(j_cork["modes"][0]["rel_residual"]) < 1.0e-6

    # Cross-check via 9th MCP tool helm_extract_poles_q using FEAST contour integration
    mcp_feast = helm_extract_poles_q(
        case="cavity_2p5d",
        f_start_hz=8.2e9,
        f_stop_hz=9.2e9,
        n_modes=2,
        method="feast",
        n_contour_pts=10,
    )
    assert mcp_feast["ok"] is True and mcp_feast["n_modes_found"] >= 1
    f0_feast = float(mcp_feast["modes"][0]["freq_real_hz"])
    assert abs(f0_cork - f0_feast) / f0_cork < 1.0e-4

    # Invalid eigen args exit deterministically with code 2
    rc_bad = cli_main(["eigen", "--f-start", "12e9", "--f-stop", "10e9", "--json"])
    assert rc_bad == 2
    _ = capsys.readouterr()

    # Verify helm_solve_board exposes layout_ports, ports_path, gradients_path & packs them
    ports_p = tmp_path / "mcp_ports.json"
    grads_p = tmp_path / "mcp_grads.json"
    rfpack_p = tmp_path / "mcp_board.rfpack.zip"
    res_b = helm_solve_board(
        case="coupled_filter",
        f_start_hz=2.0e9,
        f_stop_hz=6.0e9,
        n_freqs=5,
        compute_adjoint=True,
        out_ports=str(ports_p),
        out_gradients=str(grads_p),
        out_rfpack=str(rfpack_p),
    )
    assert res_b["ok"] is True
    assert res_b["gradients_path"] == str(grads_p) and grads_p.is_file()
    assert "layout_ports" in res_b and "ports_path" in res_b
    with zipfile.ZipFile(rfpack_p) as zf:
        mf = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert "gradients" in mf["files"]


@pytest.mark.rust_ext
def test_v220_q2_cleanroom_ipc2581_rev_bc_importer_and_xxe_guard(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify clean-room IPC-2581 Rev B/C XML PCB importer, solve-board wiring, and XXE guard."""
    # 1. XXE / DOCTYPE rejection
    bad_xml = tmp_path / "xxe.xml"
    bad_xml.write_text(
        '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><IPC-2581/>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        import_ipc2581_to_layout_ir(bad_xml)

    # 2. Realistic IPC-2581 Rev C PCB in MIL units (20 mil RO4003C er=3.55, tan_delta=0.0027)
    ipc_xml = tmp_path / "ro4003c_filter.xml"
    ipc_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<IPC-2581 revision="C" xmlns="http://webstds.ipc.org/2581">
  <Content roleRef="Owner"/>
  <LogisticHeader/>
  <HistoryRecord number="1"/>
  <Bom name="RF_BOM"/>
  <Ecad name="RF_FILTER_2581">
    <CadHeader units="MIL"/>
    <CadData>
      <Layer name="TOP_CU" layerFunction="CONDUCTOR" side="TOP"/>
      <Layer name="DIEL_1" layerFunction="DIELECTRIC" side="INTERNAL"/>
      <Layer name="BOT_GND" layerFunction="PLANE" side="BOTTOM"/>
      <Spec name="SPEC_RO4003C">
        <General type="MATERIAL" comment="RO4003C"/>
        <Dielectric type="DIELECTRIC_CONSTANT" value="3.55"/>
        <Dielectric type="LOSS_TANGENT" value="0.0027"/>
      </Spec>
      <Stackup name="MAIN_STACK" overallThickness="22.8">
        <StackupGroup name="GRP1" thickness="22.8">
          <StackupLayer layerOrGroupRef="TOP_CU" thickness="1.4"/>
          <StackupLayer layerOrGroupRef="DIEL_1" thickness="20.0">
            <SpecRef id="SPEC_RO4003C"/>
          </StackupLayer>
          <StackupLayer layerOrGroupRef="BOT_GND" thickness="1.4"/>
        </StackupGroup>
      </Stackup>
      <Step name="PCB_STEP">
        <DictionaryStandard units="MIL">
          <EntryStandard id="RECT_44">
            <RectCenter width="44.0" height="44.0"/>
          </EntryStandard>
          <EntryStandard id="CIRC_55">
            <Circle diameter="55.0"/>
          </EntryStandard>
          <EntryStandard id="SMD_24">
            <RectCenter width="24.0" height="24.0"/>
          </EntryStandard>
        </DictionaryStandard>
        <DictionaryLineDesc units="MIL">
          <EntryLineDesc id="W_44">
            <LineDesc lineEnd="ROUND" lineWidth="44.0"/>
          </EntryLineDesc>
        </DictionaryLineDesc>
        <Component refDes="J1" layerRef="TOP_CU" part="SMA_EDGE">
          <Location x="60.0" y="120.0"/>
        </Component>
        <Component refDes="J2" layerRef="TOP_CU" part="SMA_EDGE">
          <Location x="340.0" y="120.0"/>
        </Component>
        <Component refDes="R1" layerRef="TOP_CU" part="RES_0402" value="100R">
          <Location x="200.0" y="145.0"/>
        </Component>
        <LayerFeature layerRef="TOP_CU">
          <Set net="RF_SIG">
            <Features>
              <Line startX="60.0" startY="120.0" endX="340.0" endY="120.0">
                <LineDescRef id="W_44"/>
              </Line>
            </Features>
            <Pad padstackDefRef="P1">
              <Location x="60.0" y="120.0"/>
              <StandardPrimitiveRef id="RECT_44"/>
              <PinRef componentRef="J1" pin="1"/>
            </Pad>
            <Pad padstackDefRef="P2">
              <Location x="340.0" y="120.0"/>
              <StandardPrimitiveRef id="RECT_44"/>
              <PinRef componentRef="J2" pin="1"/>
            </Pad>
            <Pad padstackDefRef="PR1">
              <Location x="200.0" y="125.0"/>
              <StandardPrimitiveRef id="SMD_24"/>
              <PinRef componentRef="R1" pin="1"/>
            </Pad>
          </Set>
          <Set net="GND">
            <Pad padstackDefRef="PG1">
              <Location x="60.0" y="185.0"/>
              <StandardPrimitiveRef id="CIRC_55"/>
              <PinRef componentRef="J1" pin="2"/>
            </Pad>
            <Pad padstackDefRef="PG2">
              <Location x="340.0" y="185.0"/>
              <StandardPrimitiveRef id="CIRC_55"/>
              <PinRef componentRef="J2" pin="2"/>
            </Pad>
            <Pad padstackDefRef="PR2">
              <Location x="200.0" y="175.0"/>
              <StandardPrimitiveRef id="SMD_24"/>
              <PinRef componentRef="R1" pin="2"/>
            </Pad>
            <Hole name="V1" diameter="16.0" platingStatus="PLATED" x="60.0" y="185.0"/>
            <Hole name="V2" diameter="16.0" platingStatus="PLATED" x="340.0" y="185.0"/>
            <Hole name="V3" diameter="16.0" platingStatus="PLATED" x="200.0" y="185.0"/>
            <Features>
              <Contour>
                <Polygon>
                  <PolyBegin x="20.0" y="160.0"/>
                  <PolyStepSegment x="380.0" y="160.0"/>
                  <PolyStepSegment x="380.0" y="230.0"/>
                  <PolyStepSegment x="20.0" y="230.0"/>
                  <PolyStepSegment x="20.0" y="160.0"/>
                </Polygon>
                <Cutout>
                  <PolyBegin x="140.0" y="170.0"/>
                  <PolyStepSegment x="170.0" y="170.0"/>
                  <PolyStepSegment x="170.0" y="200.0"/>
                  <PolyStepSegment x="140.0" y="200.0"/>
                  <PolyStepSegment x="140.0" y="170.0"/>
                </Cutout>
              </Contour>
            </Features>
          </Set>
        </LayerFeature>
      </Step>
    </CadData>
  </Ecad>
</IPC-2581>
""",
        encoding="utf-8",
    )

    ir_ipc = import_ipc2581_to_layout_ir(ipc_xml)
    # 20 MIL = 0.508 mm = 5.08e-4 m; er = 3.55, tan_delta = 0.0027
    sub_ly = ir_ipc.layers[0]
    assert abs((sub_ly.y_top_m - sub_ly.y_bot_m) - 0.508e-3) < 1.0e-9
    assert abs(sub_ly.eps_r - 3.55) < 1.0e-9
    assert abs(sub_ly.tan_delta - 0.0027) < 1.0e-9
    assert len(ir_ipc.vias) == 3
    assert len(ir_ipc.lumped_elements) == 1 and ir_ipc.lumped_elements[0].kind == "R"
    assert len(ir_ipc.ports) == 2

    ports_out = tmp_path / "ipc_ports.json"
    out_s2p = tmp_path / "ipc_board.s2p"
    rc_ipc = cli_main(
        [
            "solve-board",
            "--layout-file",
            str(ipc_xml),
            "--f-start",
            "1e9",
            "--f-stop",
            "4e9",
            "--n-freqs",
            "4",
            "--ports-out",
            str(ports_out),
            "--out",
            str(out_s2p),
            "--json",
        ]
    )
    assert rc_ipc == 0
    j_ipc = json.loads(capsys.readouterr().out)
    assert j_ipc["ok"] is True and j_ipc["n_ports"] == 2
    assert ports_out.is_file() and out_s2p.is_file()


def test_v220_q1_mkl_dynamic_restore_hermite_determinism_and_febi_outward_normals() -> None:
    """Referee guard: MKL_Set_Dynamic restored on exit, deterministic Hermite, & 0 inward FE-BI."""
    import ctypes
    import importlib.util

    from rfauto_helm.backends.mkl_pardiso_backend import _load_mkl_rt, mkl_local_threads
    from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec
    from rfauto_helm.fem.rf_mesher import mesh_rect_patch_antenna

    t22_path = Path(__file__).with_name("test_v03_metal_and_hermite.py")
    t22_spec = importlib.util.spec_from_file_location("_helm_test_v03_t22", t22_path)
    assert t22_spec is not None and t22_spec.loader is not None
    t22_mod = importlib.util.module_from_spec(t22_spec)
    t22_spec.loader.exec_module(t22_mod)

    lib = _load_mkl_rt()
    if lib is not None:
        get_dyn = getattr(lib, "MKL_Get_Dynamic", None) or getattr(lib, "mkl_get_dynamic", None)
        if get_dyn is not None:
            get_dyn.argtypes = []
            get_dyn.restype = ctypes.c_int32
            before_dyn = int(get_dyn())
            with mkl_local_threads(1):
                inside_dyn = int(get_dyn())
                assert inside_dyn == 0
            after_dyn = int(get_dyn())
            assert after_dyn == before_dyn

    # Must deterministically satisfy acc.n_iter_converged == 0 even right after mkl_local_threads!
    with mkl_local_threads(1):
        pass
    t22_mod.test_t22_incremental_qr_and_hermite_sweeps()

    # FE-BI patch outer radiation triangles (tag=14) must be 100% outward-oriented (0 inward!)
    spec_febi = RectPatchAntennaSpec(enclosure_kind="febi")
    mesh_fb, _, _ = mesh_rect_patch_antenna(spec_febi, hilbert_order=False)
    verts = np.asarray(mesh_fb["vertices"], dtype=np.float64)
    tris = np.asarray(mesh_fb["tris"], dtype=np.int64)
    tags = np.asarray(mesh_fb["tri_tags"], dtype=np.int64)
    outer_tris = tris[tags == 14]
    assert outer_tris.shape[0] > 0
    center = verts.mean(axis=0)
    pts = verts[outer_tris]
    nrm = np.cross(pts[:, 1] - pts[:, 0], pts[:, 2] - pts[:, 0])
    inward_count = int(np.sum(np.einsum("ij,ij->i", nrm, pts[:, 0] - center[np.newaxis, :]) < 0.0))
    assert inward_count == 0
