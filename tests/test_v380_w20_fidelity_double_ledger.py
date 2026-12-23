"""Wave W20 (`v3.8.0 / C-380-1`) anti-drift verification gate for the fidelity double ledger.

Enforces permanent machine-verifiable consistency between ``docs/FIDELITY.md`` and the
live ``rfauto-helm`` codebase:
1. Zero stale ``v3.2.0`` section headings in ``docs/FIDELITY.md`` (updated cleanly to ``v3.8.0``).
2. Complete 13-family double ledger (``F01``–``F13``, covering Waves ``W7–W19``) where every
   row includes verified repo-relative ``.py``/``.rs`` module paths (all checked on disk),
   quantitative accuracy numbers, speed/memory/fallback disclosure (honestly marking
   CPU-fallback / unmeasured discrete GPU & multi-node MPI paths), and explicit blind spots.
3. Zero banned marketing/hype terms and zero Windows drive letters in ``docs/FIDELITY.md``.
4. Fast live numerical verification of representative kernels across families:
   - ``F01``: Rust/Python ``SparseTensorIR`` (``CSR``/``SELL-C-sigma`` SpMV & non-conjugate
     bilinear contraction ``u^T A v`` ``<= 1e-13`` vs SciPy FP64 gold, zero ``.vdot``);
   - ``F04``/``F12``: unconditional non-reciprocal transposed adjoint guard
     (``ImplicitHelmholtzOperator`` switches to explicit ``A^T`` without conjugation when
     ``||A - A^T||_F / ||A||_F > 1e-12``, matching centered FD ``<= 1e-8``);
   - ``F08``: cryogenic ``superconducting_epr`` exact ``T -> 0+`` dirty-limit BCS identity &
     exact single-mode Transmon ``|alpha| = E_C / h`` (``<= 1e-14``);
   - ``F09``: ``sbr_po_utd`` ``assess_asymptotic_validity`` honestly flags ``0.25 * lambda``
     targets as ``OUT_OF_ASYMPTOTIC_REGIME_WARNING`` with explicit blind spots;
   - ``F10``: full-repo SuiteSparse GPL license firewall AST audit (``violations == 0``).
5. Synchronized Python/Cargo ``3.8.0`` version lock & ``.github/workflows/ci.yml`` ``@v0.6.0`` pin.
"""

from __future__ import annotations

import ast
import math
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

import rfauto_helm
from rfauto_helm import _helm_core
from rfauto_helm.backends.suitesparse_adapter import audit_repo_suitesparse_license_compliance
from rfauto_helm.fem.diff_bridge import ImplicitHelmholtzOperator
from rfauto_helm.quantum.superconducting_epr import (
    HBAR,
    SUPERCONDUCTOR_MATERIALS,
    compute_quantum_epr_bbq,
    eval_kinetic_inductance_sheet,
    eval_mattis_bardeen_surface_impedance,
)
from rfauto_helm.radiation.sbr_po_utd import C_0, assess_asymptotic_validity
from rfauto_helm.solver.bilin import check_complex_symmetry
from rfauto_helm.solver.sparse_tensor_ir import (
    SparseTensorIR,
    bilin_contract_gold_ref,
    spmv_gold_ref,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIDELITY_PATH = REPO_ROOT / "docs" / "FIDELITY.md"

EXPECTED_FAMILIES: dict[str, tuple[str, ...]] = {
    "F01": ("sparse_tensor_ir.rs", "mosaic_binder.py", "mkl_bridge.rs", "sweep_engine.py"),
    "F02": ("tet_wild_3d.rs", "layout_importers.py"),
    "F03": ("aniso_remesh_3d.rs", "curved_snap.rs", "mixed_hcurl.rs"),
    "F04": ("assembly_p2.rs", "curved_p2.rs", "nedelec_p3.rs", "ferrite_circulator.py"),
    "F05": ("floquet_port_3d.py", "floquet_dispersion_3d.py", "rwg_cma.rs"),
    "F06": ("materials.py", "dispersive.py", "full_chain_adjoint.py"),
    "F07": ("thermo_elastic_p2.rs", "electro_thermal.py", "multipactor.py"),
    "F08": ("superconducting_epr.py", "q3d_pdn.rs", "q3d_pdn.py"),
    "F09": ("dgtd_lts.rs", "sbr_po_utd.py", "dwr_hp_amr.rs"),
    "F10": (
        "matrix_free.rs",
        "matrix_free_hcurl.py",
        "triton_kernels.py",
        "suitesparse_adapter.py",
    ),
    "F11": ("gpu_resident_backend.py", "wgpu_metal_backend.py", "distributed_ddm.py"),
    "F12": (
        "diff_bridge.py",
        "envelope_phase_noise.py",
        "volume_topology_ilt.py",
        "physics_data_factory.py",
    ),
    "F13": ("step_brep_importer.py", "unified_cad_pipeline.py", "curved_snap.rs"),
}


def _extract_double_ledger_rows(text: str) -> dict[str, list[str]]:
    """Parse ``F01``–``F13`` Markdown table rows from the v3.8.0 double-ledger section."""
    heading = (
        "## End-to-End Full-Wave & Multiphysics "
        "Accuracy–Speed–Memory–Blind-Spot Double Ledger"
    )
    idx = text.find(heading)
    assert idx >= 0, f"Missing double-ledger heading in {FIDELITY_PATH}"
    tail = text[idx:]
    next_h2 = re.search(r"\n##\s+", tail[len(heading) :])
    section = tail if next_h2 is None else tail[: len(heading) + next_h2.start()]

    rows: dict[str, list[str]] = {}
    row_re = re.compile(r"^\|\s*\*\*`(F\d{2})`\*\*.*\|$")
    for line in section.splitlines():
        m = row_re.match(line.strip())
        if not m:
            continue
        fid = m.group(1)
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        assert len(cells) == 5, f"Row {fid} expected 5 columns, got {len(cells)}: {cells}"
        rows[fid] = cells
    return rows


def test_w20_fidelity_double_ledger_structure_and_anti_drift() -> None:
    """Audit docs/FIDELITY.md: zero stale v3.2.0 headings, all 13 families & real source files."""
    raw_bytes = FIDELITY_PATH.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "docs/FIDELITY.md must be UTF-8 without BOM"
    text = raw_bytes.decode("utf-8")

    # (a) Zero stale v3.2.0 headings anywhere in docs/FIDELITY.md; v3.8.0 headings present
    stale_headings = re.findall(r"^#{1,6}\s+.*v3\.2\.0.*$", text, flags=re.MULTILINE)
    assert stale_headings == [], f"Stale v3.2.0 headings found: {stale_headings}"
    assert "## Verified Physical Domains (v3.8.0)" in text
    assert "### v1.1.0–v3.8.0 " in text

    # (b) Zero banned marketing words and zero Windows drive letters
    lower = text.lower()
    for banned in ("empower", "seamless", "next-generation", "all-in-one", "game-changing"):
        assert banned not in lower, f"Banned marketing term {banned!r} in docs/FIDELITY.md"
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    assert drive_re.search(text) is None, "Windows drive letter found in docs/FIDELITY.md"

    # (c) All 13 W7-W19 capability families (F01-F13) present with complete columns & real files
    rows = _extract_double_ledger_rows(text)
    assert sorted(rows.keys()) == sorted(EXPECTED_FAMILIES.keys()), (
        f"Double-ledger family mismatch: got {sorted(rows.keys())}"
    )

    path_re = re.compile(r"`((?:python|crates)/[^`\s]+\.(?:py|rs))`")
    num_re = re.compile(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?")
    total_verified_paths = 0
    for fid, required_basenames in EXPECTED_FAMILIES.items():
        fam_col, mod_col, acc_col, spd_col, blind_col = rows[fid]
        assert fam_col and mod_col and acc_col and spd_col and blind_col

        referenced_paths = path_re.findall(mod_col)
        assert len(referenced_paths) >= len(required_basenames), (
            f"{fid} must cite explicit repo-relative source paths, got {referenced_paths}"
        )
        for rel_path in referenced_paths:
            full = REPO_ROOT / rel_path
            assert full.is_file(), f"Drift detected in {fid}: referenced file missing: {rel_path}"
            total_verified_paths += 1

        basenames_present = {Path(p).name for p in referenced_paths}
        for req in required_basenames:
            assert req in basenames_present, (
                f"{fid} missing required source module {req!r}; found {sorted(basenames_present)}"
            )

        # Quantitative accuracy, speed/memory/fallback & explicit blind spots must all be populated
        assert num_re.search(acc_col) is not None, f"{fid} accuracy column lacks quantitative value"
        assert len(spd_col) >= 35, f"{fid} speed/memory/fallback disclosure is too terse"
        assert len(blind_col) >= 40, f"{fid} blind-spot disclosure is too terse"

    assert total_verified_paths >= 45

    # (d) Honest CPU-fallback disclosure on discrete GPU / multi-node MPI rows (F10, F11)
    assert "cpu fallback" in rows["F10"][3].lower() and "unmeasured" in rows["F10"][3].lower()
    assert "cpu fallback" in rows["F11"][3].lower() and "unmeasured" in rows["F11"][3].lower()
    assert "cpu_resident_mirror" in rows["F11"][3]


def test_w20_live_representative_kernel_consistency() -> None:
    """Fast live numerical cross-check across F01, F04/F12, F08, F09 & F10."""
    rng = np.random.default_rng(20261223)

    # 1. F01: SparseTensorIR (CSR + SELL-C-sigma) SpMV & non-conjugate bilinear contraction
    n = 32
    diag = (4.0 - 0.3j) + rng.normal(0.0, 0.2, n)
    off1 = (-1.0 + 0.15j) + 0.05 * rng.normal(size=n - 1)
    off3 = (0.3 - 0.08j) + 0.02 * rng.normal(size=n - 3)
    a_sym = sparse.diags([off3, off1, diag, off1, off3], [-3, -1, 0, 1, 3], format="csr")
    u = rng.normal(size=n) + 1j * rng.normal(size=n)
    v = rng.normal(size=n) + 1j * rng.normal(size=n)

    y_gold = spmv_gold_ref(a_sym, v)
    b_gold = complex(bilin_contract_gold_ref(a_sym, u, v))
    for fmt in ("csr", "sell_c_sigma"):
        ir = SparseTensorIR(a_sym, sparse_format=fmt, n_rhs_hint=2, slice_c=8, sigma=16)
        assert ir.uses_rust is True
        y_ir = ir.spmv(v)
        b_ir = complex(ir.bilin_contract(u, v))
        assert float(np.linalg.norm(y_ir - y_gold) / np.linalg.norm(y_gold)) <= 1.0e-13
        assert abs(b_ir - b_gold) / max(abs(b_gold), 1.0e-15) <= 1.0e-13

    # 2. F04 / F12: Unconditional non-reciprocal transposed adjoint guard (A^T != A, zero .vdot)
    base_sym = a_sym.tocsr()
    skew = sparse.diags([np.ones(n - 1), -np.ones(n - 1)], [1, -1], format="csr") * (0.45j)
    b_rhs = rng.normal(size=n) + 1j * rng.normal(size=n)

    def _assemble_nonrec(theta: np.ndarray) -> tuple[
        sparse.spmatrix, np.ndarray, list[sparse.spmatrix], None
    ]:
        a_mat = base_sym + complex(theta[0]) * skew
        return a_mat, b_rhs, [skew], None

    a0, _, _, _ = _assemble_nonrec(np.array([1.2]))
    is_sym, rel_asym = check_complex_symmetry(a0)
    assert is_sym is False and rel_asym > 0.05

    op = ImplicitHelmholtzOperator(_assemble_nonrec)
    theta0 = np.array([1.2], dtype=np.float64)
    x0, ctx = op.solve_primal(theta0)
    w_obs = rng.normal(size=n) + 1j * rng.normal(size=n)
    grad_adj, used_transposed = op.vjp_from_holomorphic_cotangent(ctx, w_obs)
    assert used_transposed is True

    eps = 1.0e-6
    xp, _ = op.solve_primal(theta0 + eps)
    xm, _ = op.solve_primal(theta0 - eps)
    loss_p = float(np.real(np.sum(w_obs * xp)))
    loss_m = float(np.real(np.sum(w_obs * xm)))
    grad_fd = (loss_p - loss_m) / (2.0 * eps)
    assert abs(float(grad_adj[0]) - grad_fd) / max(abs(grad_fd), 1.0e-15) <= 1.0e-8

    # 3. F08: Cryogenic superconducting BCS T -> 0+ exact limit & single-mode Transmon identity
    al = SUPERCONDUCTOR_MATERIALS["aluminum"]
    lk_zero = eval_kinetic_inductance_sheet(0.0, al)
    lk_analytic = (HBAR * al.r_sq_normal_ohm) / (math.pi * al.delta_0_j())
    assert abs(lk_zero - lk_analytic) / lk_analytic <= 1.0e-15
    mb = eval_mattis_bardeen_surface_impedance(5.0e9, 0.02, al)
    assert mb.is_passive is True and mb.r_s_ohm >= 0.0

    lj_nh = 10.0
    f_q_ghz = 5.0
    bbq = compute_quantum_epr_bbq(modes_ghz=[f_q_ghz], epr_matrix=[[1.0]], l_j_nh=lj_nh)
    ej_ghz = bbq.e_j_ghz[0]
    ec_mhz_exact = ((f_q_ghz**2) / (8.0 * ej_ghz)) * 1.0e3
    assert abs(abs(bbq.anharmonicity_mhz[0]) - ec_mhz_exact) / ec_mhz_exact <= 1.0e-14

    # 4. F09: SBR-PO/UTD honest asymptotic validity warning on subwavelength 0.25*lambda target
    freq_hz = 10.0e9
    lam = C_0 / freq_hz
    side = 0.25 * lam / math.sqrt(2.0)
    verts = np.array(
        [[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side, side, 0.0], [0.0, side, 0.0]],
        dtype=np.float64,
    )
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    val_rep = assess_asymptotic_validity(verts, tris, freq_hz)
    assert val_rep.validity_regime == "OUT_OF_ASYMPTOTIC_REGIME_WARNING"
    assert val_rep.asymptotic_approximation is True
    assert len(val_rep.blind_spots) >= 2

    # 5. F10: Full-repo SuiteSparse GPL license firewall AST audit
    ss_audit = audit_repo_suitesparse_license_compliance(REPO_ROOT)
    assert ss_audit["compliant"] is True
    assert ss_audit["violations"] == []
    assert int(ss_audit["files_scanned"]) >= 137


def test_w20_version_380_lock_ci_pin_and_hygiene() -> None:
    """Verify synchronized Python/Cargo parity, ci.yml @v0.6.0 pin, zero .vdot & zero drives."""
    from rfauto_helm.cli import _normalize_version_pep440

    py_ver = _normalize_version_pep440(rfauto_helm.__version__)
    rs_ver = _normalize_version_pep440(_helm_core.core_version())
    assert py_ver == rs_ver

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert _normalize_version_pep440(str(pyproj["project"]["version"])) == py_ver
    core_deps = [str(d).lower() for d in pyproj["project"]["dependencies"]]
    assert len(core_deps) == 2 and all(k in " ".join(core_deps) for k in ("numpy", "scipy"))

    cargo_text = (REPO_ROOT / "crates" / "helm_core" / "Cargo.toml").read_text(encoding="utf-8")
    assert f'version = "{_helm_core.core_version()}"' in cargo_text

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "@v0.6.0" in ci_text

    # Self-audit this test file for zero .vdot and zero Windows drive letters
    this_text = Path(__file__).read_text(encoding="utf-8")
    drive_re = re.compile(r"(?<![A-Za-z0-9_])[CDEcde]:[/\\]")
    assert drive_re.search(this_text) is None
    tree = ast.parse(this_text, filename=str(Path(__file__)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "vdot":
            pytest.fail(f"Forbidden .vdot access at line {node.lineno}")
        if isinstance(node, ast.Name) and node.id == "vdot":
            pytest.fail(f"Forbidden vdot identifier at line {node.lineno}")
