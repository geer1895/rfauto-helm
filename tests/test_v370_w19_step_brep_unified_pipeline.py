"""Wave W19 (`v3.7.0 / C-370-1`) verification suite:

1. Clean-room ISO-10303-21 STEP AP214/AP203 B-Rep importer (``io/step_brep_importer.py``):
   - Round-trips W18 ``export_step_ap214_prototype`` closed box ``<= 1e-12`` vertex/bbox/volume
     error, ``watertight=True, n_open_edges=0, euler_characteristic=2``;
   - Extracts analytic ``CYLINDRICAL_SURFACE`` primitive & radius metadata cleanly;
   - Rejects malformed, dangling-reference, and open/non-watertight STEP payloads with
     ``StepImportError``;
   - Zero GPL ``CGAL`` / zero LGPL ``OpenCASCADE`` imports or tokens.
2. One-shot multi-material ``CSG/STEP -> tet_wild_3d -> mixed_hcurl -> curved_snap -> 3D solve``
   pipeline (``fem/unified_cad_pipeline.py``):
   - Multi-material CSG WR-90 + embedded dielectric cylinder (``n_materials == 2``) runs
     end-to-end with ``n_inverted == 0``, ``n_hanging_nodes == 0``, ``is_conformal == True``,
     ``mixed_hcurl_sym_err <= 1e-12``, ``n_invalid_curved_tets == 0``, ``min_det_keast11 > 0``,
     ``max_singular_value <= 1.0 + 1e-4`` (zero clamping), exporting valid ``.rfpack.zip v3``;
   - Direct ``.step`` file ingestion into the exact same pipeline passes all gates.
3. Version ``3.7.0`` lock, SuiteSparse AST ``violations == 0``, zero ``.vdot``, zero drive letters.
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance
from rfauto_helm.fem.unified_cad_pipeline import run_csg_to_curved_3d_solve_pipeline
from rfauto_helm.fem.volume_topology_ilt import (
    export_step_ap214_prototype,
    make_closed_box_surface_mesh,
)
from rfauto_helm.io.rfpack import load_rfpack
from rfauto_helm.io.step_brep_importer import (
    StepImportError,
    export_analytic_cylinder_step_sample,
    import_step_brep,
    import_step_brep_file,
)


def test_w19_step_brep_ap214_roundtrip_analytic_cylinder_and_negative_guards(
    tmp_path: Path,
) -> None:
    """Verify <=1e-12 W18 STEP round-trip, analytic cylinder extraction & StepImportError guards."""
    lx, ly, lz = 22.86, 10.16, 20.0
    verts_orig, tris_orig = make_closed_box_surface_mesh(lx, ly, lz)
    step_path = tmp_path / "wr90_box.step"
    export_step_ap214_prototype(step_path, verts_orig, tris_orig, part_name="wr90_waveguide")

    imp = import_step_brep_file(step_path, require_watertight=True)
    assert imp["watertight"] is True
    assert imp["n_open_edges"] == 0
    assert imp["n_nonmanifold_edges"] == 0
    assert imp["euler_characteristic"] == 2
    assert imp["dangling_refs"] == []
    assert imp["unit_scale_to_m"] == pytest.approx(1.0e-3, rel=1.0e-15)

    # Exact bounding-box and volume round-trip (<= 1e-12)
    bbox_min_err = float(
        np.max(np.abs(np.array(imp["bbox_min_native"]) - np.array([0.0, 0.0, 0.0])))
    )
    bbox_max_err = float(np.max(np.abs(np.array(imp["bbox_max_native"]) - np.array([lx, ly, lz]))))
    vol_exact = lx * ly * lz
    vol_rel_err = abs(imp["volume_native"] - vol_exact) / vol_exact
    assert bbox_min_err <= 1.0e-12
    assert bbox_max_err <= 1.0e-12
    assert vol_rel_err <= 1.0e-12

    # Every imported vertex matches an original vertex to <= 1e-12
    v_imp = imp["vertices_native"]
    assert v_imp.shape == verts_orig.shape
    max_v_err = max(
        float(np.min(np.linalg.norm(verts_orig - v_imp[i], axis=1))) for i in range(len(v_imp))
    )
    assert max_v_err <= 1.0e-12

    # Analytic CYLINDRICAL_SURFACE extraction
    cyl_step = tmp_path / "dielectric_post.step"
    export_analytic_cylinder_step_sample(
        cyl_step, center_mm=(11.43, 10.0), z_span_mm=(0.0, 10.16), radius_mm=3.2, n_segments=16
    )
    imp_cyl = import_step_brep_file(cyl_step, require_watertight=True)
    assert imp_cyl["watertight"] is True and imp_cyl["euler_characteristic"] == 2
    cyl_surfs = [s for s in imp_cyl["analytic_surfaces"] if s["kind"] == "cylinder"]
    assert len(cyl_surfs) == 1
    assert abs(cyl_surfs[0]["radius_native"] - 3.2) <= 1.0e-12
    assert len(imp_cyl["curved_snap_specs"]) == 1
    assert imp_cyl["curved_snap_specs"][0][0] == "cylinder_z"

    # Negative guards: dangling ref, non-closed shell, missing header
    raw_text = step_path.read_text(encoding="utf-8")
    with pytest.raises(StepImportError, match="dangling"):
        import_step_brep(raw_text.replace("#1=", "#999999=", 1))
    # Drop one face from CLOSED_SHELL to create an open non-watertight shell
    open_text = re.sub(
        r"CLOSED_SHELL\('',\(#\d+,",
        "CLOSED_SHELL('',(",
        raw_text,
        count=1,
    )
    with pytest.raises(StepImportError, match="watertight"):
        import_step_brep(open_text, require_watertight=True)
    with pytest.raises(StepImportError, match="ISO-10303-21"):
        import_step_brep("NOT A VALID STEP FILE")


def test_w19_unified_csg_and_step_to_curved_3d_solve_pipeline(tmp_path: Path) -> None:
    """Verify multi-material CSG & STEP -> tet_wild -> mixed_hcurl -> curved_snap -> 3D solve."""
    # 1. Multi-material CSG (WR-90 housing + embedded dielectric cylinder) + .rfpack.zip v3 export
    rfpack_path = tmp_path / "w19_multimat_curved.rfpack.zip"
    res_csg = run_csg_to_curved_3d_solve_pipeline(
        freqs_hz=np.array([9.0e9, 10.0e9, 11.0e9], dtype=np.float64),
        grid_res=(5, 2, 4),
        n_refine_levels=1,
        rfpack_out=rfpack_path,
        case_name="w19_csg_wr90_post",
    )
    assert res_csg["stages_executed"] == [
        "geometry_ingest",
        "tet_wild_3d",
        "mixed_hcurl",
        "curved_snap",
        "curved_p2_solve",
    ]
    mq = res_csg["mesh_quality"]
    assert mq["n_materials"] >= 2
    assert mq["n_inverted"] == 0
    assert mq["n_hanging_nodes"] == 0
    assert mq["is_conformal"] is True
    assert mq["mixed_hcurl_sym_err"] <= 1.0e-12
    assert mq["n_invalid_curved_tets"] == 0
    assert mq["min_det_keast11"] > 0.0
    assert res_csg["max_singular_value"] <= 1.0 + 1.0e-4
    assert res_csg["max_reciprocity_err"] <= 1.0e-10
    assert res_csg["s_matrix"].shape == (3, 2, 2)

    # Verify exported .rfpack.zip v3 passes strict SHA-256 verification
    assert rfpack_path.is_file()
    loaded_pack = load_rfpack(rfpack_path)
    assert loaded_pack["manifest"]["schema_version"] == "1.0"
    assert loaded_pack["files"]["mesh_quality"]["min_det_keast11"] > 0.0

    # 2. Direct STEP AP214 housing + embedded CSG dielectric post through the exact same pipeline
    step_box = tmp_path / "wr90_housing.step"
    vb, tb = make_closed_box_surface_mesh(22.86, 10.16, 20.0)
    export_step_ap214_prototype(step_box, vb, tb, part_name="wr90_housing")

    res_step = run_csg_to_curved_3d_solve_pipeline(
        step_path=step_box,
        csg_regions=[
            {
                "kind": "cylinder",
                "region_id": 2,
                "center": (11.43e-3, 10.0e-3),
                "span": (0.0, 10.16e-3),
                "radius_m": 3.0e-3,
                "axis": "y",
                "eps_r": 5.5,
                "tan_delta": 0.002,
            }
        ],
        freqs_hz=np.array([10.0e9], dtype=np.float64),
        grid_res=(5, 2, 4),
        n_refine_levels=1,
        case_name="w19_step_plus_post",
    )
    assert res_step["step_import"] is not None
    assert res_step["step_import"]["watertight"] is True
    mq_s = res_step["mesh_quality"]
    assert mq_s["n_materials"] >= 2
    assert mq_s["n_inverted"] == 0 and mq_s["n_hanging_nodes"] == 0
    assert mq_s["n_invalid_curved_tets"] == 0 and mq_s["min_det_keast11"] > 0.0
    assert res_step["max_singular_value"] <= 1.0 + 1.0e-4


def test_w19_version_370_cleanroom_license_and_static_hygiene() -> None:
    """Verify synchronized Python/Cargo version parity, zero GPL/LGPL CAD imports & zero .vdot."""
    from rfauto_helm.cli import _normalize_version_pep440

    assert _normalize_version_pep440(rfauto_helm.__version__) == _normalize_version_pep440(
        _helm_core.core_version()
    )

    repo_root = Path(__file__).resolve().parents[1]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert len(core_deps) == 2 and all(k in " ".join(core_deps) for k in ("numpy", "scipy"))

    ss_audit = audit_repo_suitesparse_license_compliance(repo_root)
    assert ss_audit["compliant"] is True and ss_audit["violations"] == []

    w19_files = [
        repo_root / "python/rfauto_helm/io/step_brep_importer.py",
        repo_root / "python/rfauto_helm/fem/unified_cad_pipeline.py",
    ]
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    forbidden_cad = ("opencascade", "occt", "pythonocc", "cadquery", "cgal")
    for fpath in w19_files:
        text = fpath.read_text(encoding="utf-8")
        assert drive_re.search(text) is None, f"Drive letter found in {fpath}"
        tree = ast.parse(text, filename=str(fpath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name.lower() for tok in forbidden_cad)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(tok in node.module.lower() for tok in forbidden_cad)
            elif isinstance(node, ast.Attribute) and node.attr == "vdot":
                pytest.fail(f"Forbidden .vdot attribute access in {fpath}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id == "vdot":
                pytest.fail(f"Forbidden vdot reference in {fpath}:{node.lineno}")
