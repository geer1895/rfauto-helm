"""Regression tests for rfauto-helm 2.8.0: DXF/Gerber filtering, contract bridges,
3D DielectricCutout, hexagonal+ via fences, CLI --version, and Windows BOM/encoding I/O."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import __version__, cli, mcp_server
from rfauto_helm.io.layout_importers import (
    _classify_dxf_layer_role,
    _classify_gerber_cam_file,
    import_dxf_to_layout_ir,
    import_gerber_cam_job_to_layout_ir,
    load_any_layout_or_cam_to_ir,
    verify_cam_layout_equivalence,
)
from rfauto_helm.io.layout_ir import (
    DielectricCutout,
    LayoutDesignIR,
    StackupLayer,
    TraceRect,
    ViaCyl,
    _regular_polygon_xz,
    build_layout_3d_system,
    extrude_layout_ir_to_3d_tagged_mesh,
)
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.io.rfpack import RFPACK_ALL_REGISTERED_KEYS, export_rfpack, load_rfpack
from rfauto_helm.io.text_io import decode_text_bytes
from rfauto_helm.solver.gsm_brick_cache import GSMBrick, GSMBrickCache
from rfauto_helm.solver.piecewise_hb import PHDXParamsResult, export_ndf_stability_json
from rfauto_helm.solver.radix_cache import RadixOperatorTree
from rfauto_helm.spi import EngineIdentity, SolveReceipt, SParamData


def _dxf_lwpoly_rect(
    layer: str, x0: float, y0: float, x1: float, y1: float
) -> str:
    return (
        f"0\nLWPOLYLINE\n8\n{layer}\n70\n1\n"
        f"10\n{x0}\n20\n{y0}\n"
        f"10\n{x1}\n20\n{y0}\n"
        f"10\n{x1}\n20\n{y1}\n"
        f"10\n{x0}\n20\n{y1}\n"
    )


def _dxf_circle(layer: str, cx: float, cy: float, r: float) -> str:
    return f"0\nCIRCLE\n8\n{layer}\n10\n{cx}\n20\n{cy}\n40\n{r}\n"


def _dxf_lwpoly_circle(layer: str, cx: float, cy: float, r: float) -> str:
    # Two semicircular bulge=1.0 arcs forming a closed circle
    return (
        f"0\nLWPOLYLINE\n8\n{layer}\n70\n1\n"
        f"10\n{cx + r}\n20\n{cy}\n42\n1.0\n"
        f"10\n{cx - r}\n20\n{cy}\n42\n1.0\n"
    )


def _wrap_dxf(entities_body: str, insunits: int = 4) -> str:
    return (
        f"0\nSECTION\n2\nHEADER\n9\n$INSUNITS\n70\n{insunits}\n0\nENDSEC\n"
        f"0\nSECTION\n2\nENTITIES\n{entities_body}0\nENDSEC\n0\nEOF\n"
    )


def _minimal_rect_gerber(x0_mm: float, y0_mm: float, x1_mm: float, y1_mm: float) -> str:
    def _q(v: float) -> str:
        return str(int(round(v * 1000.0)))

    return (
        "%FSLAX33Y33*%\n"
        "%MOMM*%\n"
        "%LPD*%\n"
        "G36*\n"
        f"X{_q(x0_mm)}Y{_q(y0_mm)}D02*\n"
        f"X{_q(x1_mm)}Y{_q(y0_mm)}D01*\n"
        f"X{_q(x1_mm)}Y{_q(y1_mm)}D01*\n"
        f"X{_q(x0_mm)}Y{_q(y1_mm)}D01*\n"
        f"X{_q(x0_mm)}Y{_q(y0_mm)}D01*\n"
        "G37*\n"
        "M02*\n"
    )


def test_v280_version_and_dxf_gerber_layer_filtering(tmp_path: Path) -> None:
    assert __version__ == "2.9.0"
    assert rfauto_helm.__version__ == "2.9.0"

    # NPTH must be checked BEFORE PTH!
    for nm in ("NPTH", "SLOT_NPTH", "NONPLATED_HOLE", "UNPLATED_DRILL"):
        assert _classify_dxf_layer_role(nm) == "npth", nm
    for nm in ("VIA", "PTH_DRILL", "DRILL_HOLE", "GND_VIA"):
        assert _classify_dxf_layer_role(nm) == "drill_via", nm
    for nm in (
        "BOARD_OUTLINE",
        "Edge.Cuts",
        "SILKSCREEN_TOP",
        "SOLDERMASK",
        "LEGEND",
        "MECH_BRACKET",
        "DIM_MM",
        "KEEPOUT_ZONE",
        "COURTYARD",
        "ASSEMBLY",
        "REFDES",
        "CAVITY_GUIDE",
        "CUTOUT",
        "BORDER",
    ):
        assert _classify_dxf_layer_role(nm) == "non_copper", nm
    for nm in ("0", "G1", "G2", "L1", "L2", "TOP_CU", "BOT_GND", "F.Cu", "B.Cu", "SIG", "RF"):
        assert _classify_dxf_layer_role(nm) == "copper", nm

    # Hardened Gerber classification
    assert _classify_gerber_cam_file("MECH_G1.gbr", "%FSLAX33Y33*%")[0] != "copper"
    assert _classify_gerber_cam_file("BOARD_L1.gbr", "%FSLAX33Y33*%")[0] != "copper"
    assert _classify_gerber_cam_file("LEGEND1.gbr", "%FSLAX33Y33*%")[0] != "copper"
    assert _classify_gerber_cam_file("TOP_CU.gbr", "%FSLAX33Y33*%")[0] == "copper"
    assert _classify_gerber_cam_file("IN1.gbr", "%FSLAX33Y33*%")[0] == "copper"
    assert _classify_gerber_cam_file("G2.gbr", "%FSLAX33Y33*%")[0] == "copper"

    # DXF with copper + non-copper + drill_via (CIRCLE & LWPOLYLINE circle) + NPTH
    dxf_txt = _wrap_dxf(
        _dxf_lwpoly_rect("TOP_CU", 0.0, 0.0, 10.0, 4.0)
        + _dxf_lwpoly_rect("BOARD_OUTLINE", -1.0, -1.0, 11.0, 5.0)
        + _dxf_lwpoly_rect("SILKSCREEN_TOP", 1.0, 1.0, 2.0, 2.0)
        + _dxf_circle("NPTH_HOLES", 5.0, 2.0, 0.6)
        + _dxf_circle("PTH_VIA", 2.0, 2.0, 0.25)
        + _dxf_lwpoly_circle("GND_VIA", 8.0, 2.0, 0.25)
        + "0\nLINE\n8\nEMPTY_CU\n10\n0\n20\n0\n11\n1\n21\n0\n"
    )
    dxf_p = tmp_path / "board_mixed.dxf"
    dxf_p.write_text(dxf_txt, encoding="utf-8")

    ir = import_dxf_to_layout_ir(dxf_p)
    assert ir.source_meta["copper_layers"] == ["TOP_CU"]
    assert "BOARD_OUTLINE" in ir.source_meta["ignored_non_copper_layers"]
    assert "SILKSCREEN_TOP" in ir.source_meta["ignored_non_copper_layers"]
    assert "NPTH_HOLES" in ir.source_meta["ignored_non_copper_layers"]
    assert len(ir.vias) == 2  # PTH_VIA circle + GND_VIA lwpolyline circle; NOT NPTH_HOLES!
    assert all(tp.layer_name == "TOP_CU" for tp in ir.trace_polys)

    # Zero remaining copper layers -> clear ValueError mentioning --copper-layers
    only_nc = tmp_path / "only_non_copper.dxf"
    only_nc.write_text(
        _wrap_dxf(
            _dxf_lwpoly_rect("BOARD_OUTLINE", 0.0, 0.0, 10.0, 5.0)
            + _dxf_lwpoly_rect("SILKSCREEN", 1.0, 1.0, 2.0, 2.0)
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"--copper-layers"):
        import_dxf_to_layout_ir(only_nc)

    # Explicit copper_layers override brings back a layer name classified as non_copper
    ir_ov = import_dxf_to_layout_ir(only_nc, copper_layers=["BOARD_OUTLINE"])
    assert ir_ov.source_meta["copper_layers"] == ["BOARD_OUTLINE"]

    # Gerber directory filtering + copper_layers override
    cam_dir = tmp_path / "cam_filter"
    cam_dir.mkdir()
    (cam_dir / "TOP.gbr").write_text(_minimal_rect_gerber(0.0, 0.0, 10.0, 4.0), encoding="utf-8")
    (cam_dir / "BOT.gbr").write_text(_minimal_rect_gerber(0.0, 0.0, 10.0, 4.0), encoding="utf-8")
    (cam_dir / "MECH_G1.gbr").write_text(
        _minimal_rect_gerber(-1.0, -1.0, 11.0, 5.0), encoding="utf-8"
    )
    (cam_dir / "BOARD_L1.gbr").write_text(
        _minimal_rect_gerber(-1.0, -1.0, 11.0, 5.0), encoding="utf-8"
    )
    (cam_dir / "LEGEND1.gbr").write_text(
        _minimal_rect_gerber(0.5, 0.5, 2.0, 2.0), encoding="utf-8"
    )
    ir_cam = import_gerber_cam_job_to_layout_ir(cam_dir)
    assert set(ir_cam.source_meta["copper_layers"]) == {"F.Cu", "B.Cu"}
    assert "MECH_G1.gbr" in ir_cam.source_meta["ignored_non_copper_layers"]
    assert "BOARD_L1.gbr" in ir_cam.source_meta["ignored_non_copper_layers"]
    assert "LEGEND1.gbr" in ir_cam.source_meta["ignored_non_copper_layers"]

    # load_any_layout_or_cam_to_ir forwards copper_layers & stackup_spec
    ir_loaded = load_any_layout_or_cam_to_ir(
        cam_dir,
        copper_layers=["F.Cu"],
        stackup_spec={"layers": [{"name": "ro4350", "thickness_mm": 0.762, "eps_r": 3.48}]},
    )
    assert ir_loaded.source_meta["copper_layers"] == ["F.Cu"]
    assert any(abs(ly.eps_r - 3.48) < 1e-6 for ly in ir_loaded.layers)


def test_v280_cam_signoff_and_xparam_ndf_bridges(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dxf_ref = tmp_path / "ref_line.dxf"
    dxf_ref.write_text(
        _wrap_dxf(
            _dxf_lwpoly_rect("TOP_CU", 0.0, 0.0, 10.0, 4.0)
            + _dxf_lwpoly_rect("BOARD_OUTLINE", -1.0, -1.0, 11.0, 5.0)
        ),
        encoding="utf-8",
    )
    # Anisotropically stretched candidate along Z to test max(|scale-1|) selection
    dxf_cand = tmp_path / "cand_line.dxf"
    dxf_cand.write_text(
        _wrap_dxf(
            _dxf_lwpoly_rect("TOP_CU", 0.0, 0.0, 10.0, 4.0)
            + _dxf_lwpoly_rect("SILK", 1.0, 1.0, 2.0, 2.0)
        ),
        encoding="utf-8",
    )
    res = verify_cam_layout_equivalence(dxf_ref, dxf_cand)
    assert res["passed"] is True
    gs = res["geometric_equiv_spec"]
    assert gs["expected_layer_count"] == 1
    assert gs["actual_layer_count"] == 1
    assert gs["scale_tol"] >= 0.02
    assert gs["chirality_det"] == 1.0
    assert gs["hausdorff_um"] == pytest.approx(res["max_hausdorff_um"])
    assert gs["max_hausdorff_um"] == pytest.approx(5.0)
    assert 0.0 <= gs["xor_ratio"] <= 1.0
    assert 0.0 <= gs["max_xor_ratio"] <= 1.0

    # CLI cam-equiv --copper-layers & --emit-cam-signoff
    manifest_cli = tmp_path / "cam_signoff_cli.json"
    rc = cli.main(
        [
            "cam-equiv",
            str(dxf_ref),
            str(dxf_cand),
            "--copper-layers",
            "TOP_CU",
            "--emit-cam-signoff",
            str(manifest_cli),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    m_data = json.loads(manifest_cli.read_text(encoding="utf-8"))
    assert m_data["schema_version"] == "1.0"
    assert m_data["geometric_equiv"] == payload["geometric_equiv_spec"]

    # MCP helm_verify_cam_equiv
    manifest_mcp = tmp_path / "cam_signoff_mcp.json"
    m_res = mcp_server.helm_verify_cam_equiv(
        str(dxf_ref),
        str(dxf_cand),
        copper_layers=["TOP_CU"],
        out_cam_signoff_manifest=str(manifest_mcp),
    )
    assert m_res["passed"] is True
    assert manifest_mcp.is_file()

    # PHD X-parameter "points" bridge
    x_s = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    x_t = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    x_s[1, 1, 0, 1] = 3.0 - 1.5j
    x_t[1, 1, 0, 1] = 0.2 + 0.4j
    phd = PHDXParamsResult(
        freqs_hz=np.array([0.0, 3.5e9], dtype=np.float64),
        z0_ohm=50.0,
        phase_ref=1.0 + 0.0j,
        x_fb=np.zeros((2, 2), dtype=np.complex128),
        x_s=x_s,
        x_t=x_t,
        a_large=np.array([[0.0, 0.5 + 0.0j], [0.0, 0.0]], dtype=np.complex128),
        b_large=np.zeros((2, 2), dtype=np.complex128),
        a_jac_cond=12.0,
        reference_port=0,
    )
    d_phd = phd.to_dict()
    assert "x_s_re" in d_phd and "x_t_re" in d_phd and "points" in d_phd
    assert len(d_phd["points"]) == 1
    pt0 = d_phd["points"][0]
    assert pt0["freq_hz"] == pytest.approx(3.5e9)
    assert pt0["a_mag"] == pytest.approx(0.5)
    assert pt0["x_s"][1][0] == [3.0, -1.5]
    assert pt0["x_t"][1][0] == [0.2, 0.4]

    # export_ndf_stability_json enforces allow_nan=False
    with pytest.raises(ValueError):
        export_ndf_stability_json(
            np.array([1.0e9]),
            np.array([complex(float("nan"), 0.0)]),
            tmp_path / "bad_ndf.json",
        )


def test_v280_cli_version_enclosure_kind_and_schema(capsys: pytest.CaptureFixture[str]) -> None:
    # --version / -V
    assert cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"rfauto-helm {__version__}"
    assert cli.main(["-V"]) == 0
    assert capsys.readouterr().out.strip() == f"rfauto-helm {__version__}"

    # --version --json and --json --version
    for args in (["--version", "--json"], ["--json", "--version"]):
        assert cli.main(args) == 0
        vp = json.loads(capsys.readouterr().out)
        assert vp == {
            "ok": True,
            "name": "rfauto-helm",
            "version": __version__,
            "engine_version": __version__,
            "exit_code": 0,
        }
        assert "help" not in vp

    # Empty args still exit 2
    with pytest.raises(SystemExit) as exc_empty:
        cli.main([])
    assert exc_empty.value.code == 2
    capsys.readouterr()

    # --help --json preserved
    assert cli.main(["--help", "--json"]) == 0
    hp = json.loads(capsys.readouterr().out)
    assert hp["ok"] is True and "help" in hp

    # Subcommand --help still raises SystemExit(0)
    with pytest.raises(SystemExit) as exc_sub:
        cli.build_parser().parse_args(["info", "--help"])
    assert exc_sub.value.code == 0
    capsys.readouterr()

    # _load_geometry_target preserves enclosure_kind and dielectric_cutouts
    spec_dict = {
        "archetype": "layout_ir",
        "name": "cavity_enc",
        "x_span_m": 0.008,
        "z_span_m": 0.012,
        "enclosure_kind": "abc",
        "layers": [
            {"name": "sub", "y_bot_m": 0.0, "y_top_m": 0.000508, "eps_r": 3.48, "tag": 2},
            {"name": "air", "y_bot_m": 0.000508, "y_top_m": 0.002508, "eps_r": 1.0, "tag": 1},
        ],
        "traces": [
            {
                "name": "t1",
                "x_min_m": 0.0034,
                "x_max_m": 0.0046,
                "z_min_m": 0.0,
                "z_max_m": 0.012,
                "y_m": 0.000508,
            }
        ],
        "dielectric_cutouts": [
            {
                "name": "air_cav",
                "vertices_xz_m": [[0.001, 0.003], [0.0025, 0.003], [0.0025, 0.006], [0.001, 0.006]],
                "y_bot_m": 0.0,
                "y_top_m": 0.000508,
                "eps_r": 1.0,
                "tan_delta": 0.0,
            }
        ],
    }
    arch, ir_obj, _, _ = cli._load_geometry_target(None, spec_dict)
    assert arch == "layout_ir"
    assert ir_obj.enclosure_kind == "abc"
    assert len(ir_obj.dielectric_cutouts) == 1


def test_v280_dielectric_cutout_and_octagonal_vias() -> None:
    # _regular_polygon_xz min sides relaxed 12 -> 6
    poly6 = _regular_polygon_xz(0.005, 0.005, 0.0003, 6, 0.01, 0.01)
    poly8 = _regular_polygon_xz(0.005, 0.005, 0.0003, 8, 0.01, 0.01)
    assert len(poly6) == 6
    assert len(poly8) == 8

    ir = LayoutDesignIR(
        name="cutout_demo",
        x_span_m=0.008,
        z_span_m=0.010,
        layers=[
            StackupLayer("sub", 0.0, 0.000508, eps_r=3.48, tan_delta=0.0037, tag=2),
            StackupLayer("air", 0.000508, 0.002008, eps_r=1.0, tan_delta=0.0, tag=1),
        ],
        traces=[TraceRect("ms", 0.0035, 0.0045, 0.0, 0.010, 0.000508)],
        vias=[ViaCyl("vf", 0.0065, 0.005, 0.0, 0.000508, 0.0002, n_sides=8)],
        dielectric_cutouts=[
            DielectricCutout(
                name="air_pocket",
                vertices_xz_m=[(0.0008, 0.002), (0.0025, 0.002), (0.0025, 0.005), (0.0008, 0.005)],
                y_bot_m=0.0,
                y_top_m=0.000508,
                eps_r=1.0,
                tan_delta=0.0,
            ),
            DielectricCutout(
                name="highk_plug",
                vertices_xz_m=[
                    (0.0008, 0.006),
                    (0.0025, 0.006),
                    (0.0025, 0.0085),
                    (0.0008, 0.0085),
                ],
                y_bot_m=0.0,
                y_top_m=0.000508,
                eps_r=6.15,
                tan_delta=0.002,
            ),
        ],
    )
    ir_rt = LayoutDesignIR.from_json(ir.to_json())
    assert len(ir_rt.dielectric_cutouts) == 2
    assert ir_rt.dielectric_cutouts[1].eps_r == pytest.approx(6.15)

    mesh = extrude_layout_ir_to_3d_tagged_mesh(ir_rt, nx=4, nz=5, ny_per_layer=1)
    tags = set(int(t) for t in np.unique(mesh["tet_tags"]))
    assert 99 in tags
    assert 901 in tags

    sys_em, _ = build_layout_3d_system(ir_rt, nx=4, nz=5, ny_per_layer=1, mode_freq_hz=5.0e9)
    assert sys_em.n_free_dofs > 0
    assert math.isfinite(float(np.abs(sys_em.B).max()))


def test_v280_bom_and_non_utf8_io_hardening(tmp_path: Path) -> None:
    # 1. decode_text_bytes GB18030 & CP1252 fallback when errors="replace"
    gbk_name = "顶层铜"
    assert decode_text_bytes(gbk_name.encode("gb18030"), errors="replace") == gbk_name
    cp_str = "µm 50 Ohm café"
    assert decode_text_bytes(cp_str.encode("cp1252"), errors="replace") == cp_str

    # 2. Touchstone with Latin-1 comment
    snp = tmp_path / "latin1.s1p"
    snp.write_bytes(
        b"! Measurement temp: 25 \xb0C, trace width: 100 \xb5m\n"
        b"# GHz S RI R 50\n"
        b"1.0 0.1 -0.2\n"
        b"2.0 0.2 -0.3\n"
    )
    sp = read_touchstone(snp)
    assert sp.s_matrix.shape == (2, 1, 1)

    # 3. rfpack solver_hints key + UTF-8 BOM manifest loading
    assert "solver_hints" in RFPACK_ALL_REGISTERED_KEYS
    rec = SolveReceipt(
        engine_identity=EngineIdentity(
            name="rfauto-helm", version=__version__, engine="test"
        ),
        ir_hash="deadbeef",
        s_params=SParamData(
            freqs_hz=np.array([1.0e9, 2.0e9]),
            s_matrix=np.zeros((2, 2, 2), dtype=np.complex128),
            port_z=np.array([50.0, 50.0]),
            source="test",
        ),
    )
    rp = tmp_path / "plain.rfpack.zip"
    export_rfpack(rp, rec, extra_payloads={"solver_hints": {"anchor_count": 3}})
    import hashlib

    rp_bom = tmp_path / "bom.rfpack.zip"
    with zipfile.ZipFile(rp, "r") as zin, zipfile.ZipFile(rp_bom, "w") as zout:
        manifest_obj = json.loads(zin.read("manifest.json").decode("utf-8"))
        for nm in zin.namelist():
            if nm == "manifest.json":
                continue
            data = zin.read(nm)
            if nm.endswith(".json"):
                data = b"\xef\xbb\xbf" + data
                for fkey, mname in manifest_obj.get("files", {}).items():
                    if mname == nm:
                        manifest_obj["files_sha256"][fkey] = hashlib.sha256(data).hexdigest()
            zout.writestr(nm, data)
        bom_manifest = b"\xef\xbb\xbf" + json.dumps(manifest_obj, indent=2).encode("utf-8")
        zout.writestr("manifest.json", bom_manifest)
    loaded = load_rfpack(rp_bom)
    assert loaded["files"]["solver_hints"] == {"anchor_count": 3}

    # 4. GSMBrickCache & RadixOperatorTree read UTF-8 BOM metadata
    gdir = tmp_path / "gsm"
    cache = GSMBrickCache(gdir)
    brick = GSMBrick(
        key="abc123",
        freqs_hz=np.array([1.0e9]),
        s11=np.zeros((1, 1, 1), dtype=np.complex128),
        s12=np.ones((1, 1, 1), dtype=np.complex128),
        s21=np.ones((1, 1, 1), dtype=np.complex128),
        s22=np.zeros((1, 1, 1), dtype=np.complex128),
        metadata={"note": "ok"},
    )
    cache.put(brick)
    meta_p = gdir / "abc123.json"
    meta_p.write_bytes(b"\xef\xbb\xbf" + meta_p.read_bytes())
    assert cache.get("abc123") is not None

    rdir = tmp_path / "radix"
    tree = RadixOperatorTree()
    tree.put(["a", "b"], {"v": 42})
    assert tree.save_disk(rdir) == 1
    for jp in rdir.glob("*.json"):
        jp.write_bytes(b"\xef\xbb\xbf" + jp.read_bytes())
    tree2 = RadixOperatorTree()
    assert tree2.load_disk(rdir) == 1
    assert tree2.get(["a", "b"]) == {"v": 42}

    # 5. Rust mesh_io.rs decodes UTF-8 BOM, UTF-16 LE BOM, UTF-16 BE BOM
    from rfauto_helm import _helm_core

    msh_txt = (
        "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
        "$PhysicalNames\n2\n2 10 \"pec\"\n3 1 \"air\"\n$EndPhysicalNames\n"
        "$Entities\n0 0 1 1\n10 0 0 0 1 1 1 1 10 0\n1 0 0 0 1 1 1 1 1 0\n$EndEntities\n"
        "$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n"
        "0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n"
        "$Elements\n2 2 1 2\n2 10 2 1\n1 1 2 3\n3 1 4 1\n2 1 2 3 4\n$EndElements\n"
    )
    for label, payload in (
        ("utf8_bom", b"\xef\xbb\xbf" + msh_txt.encode("utf-8")),
        ("utf16_le", b"\xff\xfe" + msh_txt.encode("utf-16-le")),
        ("utf16_be", b"\xfe\xff" + msh_txt.encode("utf-16-be")),
    ):
        mp = tmp_path / f"mesh_{label}.msh"
        mp.write_bytes(payload)
        out = _helm_core.read_gmsh_v41_tagged_mesh(str(mp))
        assert out["tets"].shape == (1, 4)
        v_arr, t_arr, _ = _helm_core.read_gmsh_v41_tet_mesh(str(mp))
        assert v_arr.shape == (4, 3) and t_arr.shape == (1, 4)
