"""Modular CLI package (`rfauto-helm`) with `--json` output and neutral §10 interchange."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from rfauto_helm import __version__
from rfauto_helm.cli.batch import _cmd_batch_eval
from rfauto_helm.cli.board import _cmd_solve_board
from rfauto_helm.cli.cam import _cmd_cam_equiv
from rfauto_helm.cli.common import _normalize_version_pep440
from rfauto_helm.cli.geom import (
    _cmd_audit_mesh,
    _cmd_eigen,
    _cmd_mesh_gen,
    _cmd_solve_geom,
    _cmd_solve_mesh,
    _execute_mesh_gen,
    _execute_solve_geom,
    _load_geometry_target,
    _resolve_eigen_operator,
)
from rfauto_helm.cli.hb import _cmd_solve_hb
from rfauto_helm.cli.heavy_plugins import (
    _cmd_solve_ddm,
    _cmd_solve_pixel,
    _cmd_solve_thermal,
)
from rfauto_helm.cli.misc import (
    _cmd_audit_snp,
    _cmd_benchmark,
    _cmd_corners,
    _cmd_deembed,
    _cmd_info,
    _cmd_mcp,
    _cmd_self_test,
)
from rfauto_helm.cli.plugins_cmd import _cmd_plugins
from rfauto_helm.cli.schemas import _build_cli_spec_schemas, _cmd_schema


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rfauto-helm", description="Clean-room EM sweep engine")
    p.add_argument(
        "-V",
        "--version",
        action="store_true",
        dest="show_version",
        help="Show rfauto-helm version and exit",
    )
    sub = p.add_subparsers(dest="command", required=False)

    p_info = sub.add_parser("info", help="Show version and available backends")
    p_info.add_argument("--json", action="store_true")

    p_pl = sub.add_parser("plugins", help="List universal default-ON and opt-in plugins")
    p_pl.add_argument("--json", action="store_true")

    p_st = sub.add_parser("self-test", help="Run built-in math & physics self-test")
    p_st.add_argument("--json", action="store_true")

    p_au = sub.add_parser(
        "audit-snp", help="Audit a Touchstone .sNp for passivity/reciprocity/causality"
    )
    p_au.add_argument("path", type=str)
    p_au.add_argument("--json", action="store_true")

    p_bm = sub.add_parser("benchmark", help="Run built-in 2.5D PML sweep benchmark")
    p_bm.add_argument(
        "--case",
        choices=(
            "cavity_2p5d",
            "wr90_waveguide",
            "combline_cavity",
            "microstrip_filter",
            "wr90_3d_fem",
            "parallel_plate_3d",
        ),
        default="cavity_2p5d",
    )
    p_bm.add_argument("--f-start", type=float, default=None)
    p_bm.add_argument("--f-stop", type=float, default=None)
    p_bm.add_argument("--n-freqs", type=int, default=101)
    p_bm.add_argument("--out", type=str, default=None)
    p_bm.add_argument("--report", type=str, default=None)
    p_bm.add_argument("--manifest", type=str, default=None)
    p_bm.add_argument("--adjoint", action="store_true")
    p_bm.add_argument("--gradients-out", type=str, default=None)
    p_bm.add_argument("--rfpack", type=str, default=None)
    p_bm.add_argument("--contract-mask", type=str, default=None)
    p_bm.add_argument("--solver-hints", type=str, default=None)
    p_bm.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
            "strumpack_rocm",
        ),
        default="auto",
    )
    p_bm.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_bm.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_bm.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_bm.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_bm.add_argument("--threads", type=int, default=None, help="Thread budget (0=auto, >=1 cap)")
    p_bm.add_argument("--max-rss-mb", type=float, default=None, help="Pre-flight peak RSS cap MiB")
    p_bm.add_argument(
        "--baseline", type=str, default=None, help="Baseline .sNp for regression_diff (§64)"
    )
    p_bm.add_argument("--json", action="store_true")

    p_am = sub.add_parser(
        "audit-mesh", help="Audit an external tagged Gmsh v4.1 .msh (+ optional ports.json)"
    )
    p_am.add_argument("mesh", type=str)
    p_am.add_argument("--ports", type=str, default=None)
    p_am.add_argument("--f-max", type=float, default=None)
    p_am.add_argument("--estimate-memory", action="store_true")
    p_am.add_argument("--json", action="store_true")

    p_sm = sub.add_parser(
        "solve-mesh", help="Solve an external tagged Gmsh v4.1 .msh with ports.json"
    )
    p_sm.add_argument("mesh", type=str)
    p_sm.add_argument("--ports", type=str, required=True)
    p_sm.add_argument("--f-start", type=float, required=True)
    p_sm.add_argument("--f-stop", type=float, required=True)
    p_sm.add_argument("--n-freqs", type=int, default=21)
    p_sm.add_argument("--out", type=str, required=True)
    p_sm.add_argument("--manifest", type=str, default=None)
    p_sm.add_argument("--report", type=str, default=None)
    p_sm.add_argument("--rfpack", type=str, default=None)
    p_sm.add_argument("--max-delta-s", type=float, default=None)
    p_sm.add_argument("--max-amr-passes", type=int, default=4)
    p_sm.add_argument("--max-dofs", type=int, default=None)
    p_sm.add_argument(
        "--order",
        choices=("1", "mixed", "2"),
        default="2",
        help="Basis order: 1 (coarse), mixed (hybrid p=1/p=2), or 2 (default signoff)",
    )
    p_sm.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
            "strumpack_rocm",
        ),
        default="auto",
    )
    p_sm.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_sm.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_sm.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_sm.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sm.add_argument("--threads", type=int, default=None, help="Thread budget (0=auto, >=1 cap)")
    p_sm.add_argument("--max-rss-mb", type=float, default=None, help="Pre-flight peak RSS cap MiB")
    p_sm.add_argument("--json", action="store_true")

    p_cn = sub.add_parser("corners", help="Generate nominal + Gaussian corner .s2p & manifest")
    p_cn.add_argument(
        "--case",
        choices=("cavity_2p5d", "wr90_3d_fem", "parallel_plate_3d"),
        default="wr90_3d_fem",
    )
    p_cn.add_argument("--n-corners", type=int, default=5)
    p_cn.add_argument("--sigma-frac", type=float, default=0.02)
    p_cn.add_argument("--n-freqs", type=int, default=21)
    p_cn.add_argument("--seed", type=int, default=0)
    p_cn.add_argument("--f-start", type=float, default=None, help="Optional start frequency [Hz]")
    p_cn.add_argument("--f-stop", type=float, default=None, help="Optional stop frequency [Hz]")
    p_cn.add_argument("--out-dir", type=str, required=True)
    p_cn.add_argument("--deterministic", action="store_true")
    p_cn.add_argument("--json", action="store_true")

    p_de = sub.add_parser(
        "deembed",
        help="Deterministic phase/lossy dispersive de-embedding (zero passivity enforcement)",
    )
    p_de.add_argument("input", type=str)
    p_de.add_argument("--delay-ps", type=str, required=True)
    p_de.add_argument(
        "--alpha-db-per-m",
        type=float,
        default=0.0,
        help="Optional conductor/dielectric attenuation [dB/m] for lossy dispersive de-embedding",
    )
    p_de.add_argument(
        "--eps-eff",
        type=float,
        default=1.0,
        help="Effective permittivity to convert delay-ps to length for alpha",
    )
    p_de.add_argument("--out", type=str, required=True)
    p_de.add_argument("--json", action="store_true")

    p_mg = sub.add_parser(
        "mesh-gen", help="Generate & audit clean-room 3D RF tetrahedral mesh (zero Gmsh/GPL)"
    )
    p_mg.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
        ),
        default=None,
    )
    p_mg.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec or LayoutDesignIR "
            "(run `rfauto-helm schema --target geom` or see examples/specs/geom_waveguide_min.json)"
        ),
    )
    p_mg.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb layout file imported to LayoutDesignIR",
    )
    p_mg.add_argument("--out", type=str, default=None, help="Optional output Gmsh v4.1 ASCII .msh")
    p_mg.add_argument("--quality-out", type=str, default=None)
    p_mg.add_argument("--spec-out", type=str, default=None)
    p_mg.add_argument("--f-max", type=float, default=None)
    p_mg.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_mg.add_argument(
        "--use-voronoi-lfs",
        action="store_true",
        help="Enable dual-Voronoi medial axis / Local Feature Size Step-0 sizing",
    )
    p_mg.add_argument(
        "--curved-p2",
        action="store_true",
        help="Project cylindrical coax/via edge midpoints onto exact P2 analytic arcs",
    )
    p_mg.add_argument("--deterministic", action="store_true")
    p_mg.add_argument("--json", action="store_true")

    p_sg = sub.add_parser(
        "solve-geom", help="Autonomous end-to-end 3D RF geometry -> mesh -> p=2 sweep -> S-params"
    )
    p_sg.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
            "floquet_unit_cell",
        ),
        default=None,
    )
    p_sg.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec or LayoutDesignIR "
            "(run `rfauto-helm schema --target geom` or see examples/specs/geom_waveguide_min.json)"
        ),
    )
    p_sg.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb layout file imported to LayoutDesignIR",
    )
    p_sg.add_argument("--f-start", type=float, default=None)
    p_sg.add_argument("--f-stop", type=float, default=None)
    p_sg.add_argument("--n-freqs", type=int, default=21)
    p_sg.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_sg.add_argument("--use-voronoi-lfs", action="store_true")
    p_sg.add_argument(
        "--cascadic-dwr",
        action="store_true",
        help="Run p=1 coarse screening -> Reciprocal DWR -> Rust NVB -> p=2 signoff",
    )
    p_sg.add_argument(
        "--max-delta-s",
        type=float,
        default=None,
        help="Enable multi-pass 3D H(curl)+NVB AMR converging when max|Delta S| <= threshold",
    )
    p_sg.add_argument(
        "--max-amr-passes",
        type=int,
        default=4,
        help="Maximum adaptive refinement passes when --max-delta-s is set (default: 4)",
    )
    p_sg.add_argument(
        "--hybrid-hp",
        action="store_true",
        help="Alias for --order mixed (on-demand conformal hybrid p=1/p=2 H(curl) assembly)",
    )
    p_sg.add_argument(
        "--order",
        choices=("1", "mixed", "2"),
        default="2",
        help="Basis order: 1 (coarse), mixed (hybrid p=1/p=2), or 2 (default signoff)",
    )
    p_sg.add_argument(
        "--curved-p2",
        action="store_true",
        help="Project cylindrical coax/via edge midpoints onto exact P2 analytic arcs",
    )
    p_sg.add_argument(
        "--cma",
        type=int,
        default=0,
        help="Compute N RWG Characteristic Mode Analysis modes on conductor surface",
    )
    p_sg.add_argument(
        "--cma-out",
        type=str,
        default=None,
        help="Optional output JSON path for RWG CMA report",
    )
    p_sg.add_argument(
        "--cma-tags",
        type=str,
        default=None,
        help="Optional comma-separated surface tags for CMA conductor selection (e.g. '13')",
    )
    p_sg.add_argument(
        "--renorm-ohm",
        type=str,
        default=None,
        help=(
            "Target port renormalization Z0 in Ohms (positive float) or 'modal' to keep "
            "modal waveport normalization (defaults to spec z_ref_ohm=None / modal)"
        ),
    )
    p_sg.add_argument("--out", type=str, default=None)
    p_sg.add_argument("--report", type=str, default=None)
    p_sg.add_argument("--manifest", type=str, default=None)
    p_sg.add_argument("--rfpack", type=str, default=None)
    p_sg.add_argument("--adjoint", action="store_true")
    p_sg.add_argument("--gradients-out", type=str, default=None)
    p_sg.add_argument("--farfield", type=str, default=None)
    p_sg.add_argument(
        "--backend",
        choices=(
            "auto",
            "mkl_pardiso",
            "mkl_pardiso_64",
            "mkl_pardiso_64_ooc",
            "faer_sparse",
            "scipy",
            "cudss",
            "rocm",
            "strumpack_rocm",
        ),
        default="auto",
    )
    p_sg.add_argument(
        "--anchor-precision",
        choices=("auto", "complex64", "complex128"),
        default="auto",
    )
    p_sg.add_argument("--ooc", action="store_true", help="Enable out-of-core MKL PARDISO 64-bit")
    p_sg.add_argument("--ooc-max-core-mb", type=int, default=2000)
    p_sg.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sg.add_argument("--threads", type=int, default=None, help="Thread budget (0=auto, >=1 cap)")
    p_sg.add_argument("--max-rss-mb", type=float, default=None, help="Pre-flight peak RSS cap MiB")
    p_sg.add_argument("--contract-mask", type=str, default=None)
    p_sg.add_argument(
        "--baseline", type=str, default=None, help="Baseline .sNp for regression_diff (§64)"
    )
    p_sg.add_argument(
        "--dry-run", action="store_true", help="Run <20 ms preflight checks without solving"
    )
    p_sg.add_argument(
        "--detail", choices=("full", "verdict", "diagnostic"), default="full"
    )
    p_sg.add_argument("--json", action="store_true")

    p_sb = sub.add_parser(
        "solve-board",
        help="Board-level 2.5D triangular prism FEM + DC-anchored Krylov + Poynting audit",
    )
    p_sb.add_argument(
        "--case",
        choices=(
            "microstrip_50ohm",
            "stripline_50ohm",
            "coupled_filter",
            "waveguide_prism",
            "cpwg_50ohm",
            "diff_microstrip_100ohm",
        ),
        default="microstrip_50ohm",
    )
    p_sb.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON board spec overrides (run `rfauto-helm schema --target board` "
            "or see examples/specs/board_microstrip_min.json)"
        ),
    )
    p_sb.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help=(
            "Optional .kicad_pcb / .gds / .oas / .xml / .cvg (IPC-2581) layout cleaned via "
            "i_overlay for 2.5D prism solve"
        ),
    )
    p_sb.add_argument(
        "--ports-out",
        type=str,
        default=None,
        help="Optional output JSON path for auto-generated net-aware layout_ports.json",
    )
    p_sb.add_argument("--f-start", type=float, default=0.0)
    p_sb.add_argument("--f-stop", type=float, default=20.0e9)
    p_sb.add_argument("--n-freqs", type=int, default=51)
    p_sb.add_argument("--max-anchors", type=int, default=8)
    p_sb.add_argument(
        "--backend",
        choices=("auto", "mkl_pardiso", "faer_sparse"),
        default="auto",
        help="Sparse direct anchor backend for 2.5D prism solves (default: auto)",
    )
    p_sb.add_argument("--use-voronoi-lfs", action="store_true")
    p_sb.add_argument("--out", type=str, default=None, help="Optional output Touchstone .s2p")
    p_sb.add_argument("--poynting-out", type=str, default=None, help="Optional poynting_audit.json")
    p_sb.add_argument(
        "--noise-out",
        type=str,
        default=None,
        help=(
            "Optional passive isothermal Bosma thermal noise correlation matrix JSON "
            "(k_B*T0*(I-S*S^H) only; rejects non-passive networks; excludes active NF)"
        ),
    )
    p_sb.add_argument(
        "--spice-out",
        type=str,
        default=None,
        help="Optional opt-in passive G-C SPICE .subckt export (never mutates .sNp)",
    )
    p_sb.add_argument("--adjoint", action="store_true")
    p_sb.add_argument("--gradients-out", type=str, default=None)
    p_sb.add_argument(
        "--sensitivity-map",
        type=str,
        default=None,
        help="Optional output JSON for zero-extra-solve reciprocal adjoint sensitivity ranking",
    )
    p_sb.add_argument(
        "--emit-layout-patch",
        type=str,
        default=None,
        help=(
            "Optional output JSON path for DRC-bounded KiCad trace-segment edge-shift patch "
            "(when --layout-file is provided)"
        ),
    )
    p_sb.add_argument(
        "--smd-bind",
        action="append",
        default=None,
        help=(
            "Bind KiCad 2-terminal SMD refdes to real vendor .s2p or tunable R/L/C via N-port "
            "Schur cascade (e.g. 'C1=cap.s2p', 'L1=2.2nH', or JSON mapping/file; repeatable)"
        ),
    )
    p_sb.add_argument(
        "--smd-tune",
        action="store_true",
        help=(
            "Run millisecond analytical-gradient Schur matching optimization on tunable "
            "SMD bindings"
        ),
    )
    p_sb.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce single-threaded sequential reductions for bit-reproducible hashes",
    )
    p_sb.add_argument(
        "--optimize",
        action="store_true",
        help="Run DRC-guarded reduced-model optimization with complex-frequency homotopy annealing",
    )
    p_sb.add_argument(
        "--homotopy-alpha",
        type=float,
        default=None,
        help="Initial complex-frequency artificial damping alpha (rad/s); anneals to 0.0",
    )
    p_sb.add_argument(
        "--etch-corners-um",
        type=float,
        default=None,
        help="Evaluate & optimize 3-corner (-Delta, 0, +Delta) etch Minimax (um)",
    )
    p_sb.add_argument(
        "--etch-out-dir",
        type=str,
        default=None,
        help="Optional output directory for 3-corner .s2p & corner_manifest.json",
    )
    p_sb.add_argument(
        "--rfjit-cache-dir",
        type=str,
        default=None,
        help="Optional content-addressed .rfjit mmap cache directory for background Schur blocks",
    )
    p_sb.add_argument("--solver-hints", type=str, default=None)
    p_sb.add_argument("--contract-mask", type=str, default=None)
    p_sb.add_argument("--close-to-contract", action="store_true")
    p_sb.add_argument("--verify-full-cold", action="store_true")
    p_sb.add_argument("--worst-case-corner", action="store_true")
    p_sb.add_argument("--corner-tol-json", type=str, default=None)
    p_sb.add_argument("--corner-sigma-frac", type=float, default=0.02)
    p_sb.add_argument(
        "--baseline", type=str, default=None, help="Baseline .sNp for regression_diff (§64)"
    )
    p_sb.add_argument("--rfpack", type=str, default=None)
    p_sb.add_argument("--threads", type=int, default=None, help="Thread budget (0=auto, >=1 cap)")
    p_sb.add_argument("--max-rss-mb", type=float, default=None, help="Pre-flight peak RSS cap MiB")
    p_sb.add_argument(
        "--dry-run", action="store_true", help="Run <20 ms preflight checks without solving"
    )
    p_sb.add_argument(
        "--detail", choices=("full", "verdict", "diagnostic"), default="full"
    )
    p_sb.add_argument("--json", action="store_true")

    p_hb = sub.add_parser(
        "solve-hb",
        help=(
            "Clean-room multi-port Piecewise Harmonic Balance (built-in Shockley diode / Angelov "
            "HEMT + OSDI v0.3/v0.4 dynamic compact models + external .sNp + Smith-chart Load-Pull)"
        ),
    )
    p_hb.add_argument(
        "--case",
        choices=(
            "diode_mixer_match",
            "hemt_pa_match",
            "doherty_pa_match",
            "balanced_pa_match",
        ),
        default="hemt_pa_match",
    )
    p_hb.add_argument(
        "--spec",
        type=str,
        default=None,
        help=(
            "Optional JSON spec with Y_EM/S_EM "
            "(run `rfauto-helm schema --target hb` or see examples/specs/hb_diode_min.json)"
        ),
    )
    p_hb.add_argument(
        "--osdi-lib",
        type=str,
        default=None,
        help="Optional OSDI v0.3/v0.4 shared library path (.osdi/.dll/.so/.dylib)",
    )
    p_hb.add_argument(
        "--osdi-model",
        type=str,
        default=None,
        help="Optional model name inside --osdi-lib (defaults to descriptor 0)",
    )
    p_hb.add_argument(
        "--osdi-params",
        type=str,
        default=None,
        help="Optional OSDI parameter overrides as JSON object or 'k=v,k2=v2'",
    )
    p_hb.add_argument(
        "--em-snp",
        type=str,
        default=None,
        help="Optional external Touchstone .sNp file for the linear EM matching network",
    )
    p_hb.add_argument(
        "--f0-ghz",
        type=float,
        default=None,
        help="Fundamental frequency in GHz (defaults to spec['f0_hz'] or 3.5 GHz)",
    )
    p_hb.add_argument(
        "--n-harmonics",
        type=int,
        default=None,
        help="Number of harmonics H >= 1 (defaults to spec['n_harmonics'] or 5)",
    )
    p_hb.add_argument("--pin-dbm", type=float, default=None)
    p_hb.add_argument(
        "--pin-sweep",
        type=str,
        default=None,
        help="Optional Pin sweep 'start:stop:step' or CSV dBm list for P1dB extraction",
    )
    p_hb.add_argument(
        "--two-tone-df-mhz",
        type=float,
        default=None,
        help="Optional two-tone spacing df (MHz) for genuine 2-tone quasi-periodic IMD3",
    )
    p_hb.add_argument(
        "--z-bb-ohm",
        type=float,
        default=None,
        help=(
            "Optional baseband envelope termination resistance Z_bb (Ohm) at df = f2 - f1 "
            "for 2-tone HB / Load-Pull"
        ),
    )
    p_hb.add_argument(
        "--load-pull",
        action="store_true",
        help=(
            "Run Smith-chart Load-Pull / Source-Pull with tangent continuation & adjoint gradients"
        ),
    )
    p_hb.add_argument(
        "--pull-mode",
        choices=("load", "source"),
        default="load",
        help="Termination pull mode when --load-pull is enabled (default: load)",
    )
    p_hb.add_argument(
        "--gamma-max",
        type=float,
        default=0.90,
        help="Maximum |Gamma| radius for --load-pull Smith grid (default: 0.90)",
    )
    p_hb.add_argument(
        "--lp-rings",
        type=int,
        default=6,
        help="Number of concentric Smith-chart rings for --load-pull (default: 6)",
    )
    p_hb.add_argument(
        "--lp-angles",
        type=int,
        default=16,
        help="Number of angular sectors per ring for --load-pull (default: 16)",
    )
    p_hb.add_argument(
        "--report",
        type=str,
        default=None,
        help="Optional zero-CDN interactive Smith-chart HTML report path (for --load-pull)",
    )
    p_hb.add_argument(
        "--rth-k-per-w",
        type=float,
        default=None,
        help="Enable electro-thermal self-heating with compact thermal resistance Rth (K/W)",
    )
    p_hb.add_argument(
        "--t-amb-c",
        type=float,
        default=None,
        help="Ambient temperature T_amb in deg C for electro-thermal HB/Load-Pull (default: 27.0)",
    )
    p_hb.add_argument(
        "--cth",
        type=float,
        default=None,
        help="Compact thermal capacitance Cth (J/K) for electro-thermal Foster/Cauer network",
    )
    p_hb.add_argument(
        "--thermal-topology",
        choices=("foster", "cauer"),
        default="foster",
        help="Compact thermal ladder topology (foster or cauer; default: foster)",
    )
    p_hb.add_argument("--adjoint", action="store_true")
    p_hb.add_argument(
        "--ndf-out",
        type=str,
        default=None,
        help="Optional output path for Platzker NDF JSON (rfauto-contract ndf-stability schema)",
    )
    p_hb.add_argument(
        "--xparam-out",
        type=str,
        default=None,
        help="Optional output path for phase-referenced PHD / X-parameters JSON",
    )
    p_hb.add_argument(
        "--autonomous",
        action="store_true",
        help=(
            "Run autonomous oscillator Kurokawa startup + augmented HB + Demir Floquet PPV "
            "phase noise (1/f^3 & 1/f^2)"
        ),
    )
    p_hb.add_argument(
        "--noise-out",
        type=str,
        default=None,
        help="Optional output path for cyclostationary PTV HB noise JSON",
    )
    p_hb.add_argument(
        "--deterministic",
        action="store_true",
        help="Enforce deterministic sequential reductions for bit-reproducible hashes",
    )
    p_hb.add_argument("--threads", type=int, default=None, help="Thread budget (0=auto, >=1 cap)")
    p_hb.add_argument("--max-rss-mb", type=float, default=None, help="Pre-flight peak RSS cap MiB")
    p_hb.add_argument("--contract-mask", type=str, default=None)
    p_hb.add_argument(
        "--dry-run", action="store_true", help="Run <20 ms preflight checks without solving"
    )
    p_hb.add_argument(
        "--detail", choices=("full", "verdict", "diagnostic"), default="full"
    )
    p_hb.add_argument("--rfpack", type=str, default=None)
    p_hb.add_argument("--json", action="store_true")

    p_eig = sub.add_parser(
        "eigen",
        help="Extract complex resonant frequencies f_n and unloaded Q_u via sparse CORK/FEAST",
    )
    p_eig.add_argument(
        "--case",
        choices=(
            "cavity_2p5d",
            "wr90_waveguide",
            "combline_cavity",
            "microstrip_filter",
            "wr90_3d_fem",
            "parallel_plate_3d",
        ),
        default=None,
        help="Built-in 2.5D/3D resonant case (defaults to cavity_2p5d when --archetype omitted)",
    )
    p_eig.add_argument(
        "--archetype",
        choices=(
            "rect_waveguide_iris",
            "multilayer_microstrip",
            "coax_ogrid",
            "patch_antenna",
            "layout_ir",
        ),
        default=None,
        help="Optional 3D RF geometry archetype instead of --case",
    )
    p_eig.add_argument("--spec", type=str, default=None, help="Optional JSON geometry spec")
    p_eig.add_argument(
        "--layout-file",
        type=str,
        default=None,
        help="Optional .gds/.oas/.kicad_pcb/.xml/.cvg layout file imported to LayoutDesignIR",
    )
    p_eig.add_argument("--f-start", type=float, default=None, help="Lower search window bound (Hz)")
    p_eig.add_argument("--f-stop", type=float, default=None, help="Upper search window bound (Hz)")
    p_eig.add_argument("--n-modes", type=int, default=4, help="Maximum resonant modes to extract")
    p_eig.add_argument(
        "--method",
        choices=("auto", "cork", "feast"),
        default="auto",
        help="Nonlinear eigenvalue algorithm (cork or contour-integral feast; default: auto)",
    )
    p_eig.add_argument("--poly-deg", type=int, default=6, help="Chebyshev CORK degree (default: 6)")
    p_eig.add_argument(
        "--n-contour-pts",
        type=int,
        default=12,
        help="Quadrature points on complex frequency ellipse for FEAST (default: 12)",
    )
    p_eig.add_argument("--subspace-dim", type=int, default=None)
    p_eig.add_argument("--residual-tol", type=float, default=1.0e-8)
    p_eig.add_argument("--copper-thickness-um", type=float, default=17.0)
    p_eig.add_argument("--seed", type=int, default=42)
    p_eig.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    p_eig.add_argument("--deterministic", action="store_true")
    p_eig.add_argument("--json", action="store_true")

    p_cam = sub.add_parser(
        "cam-equiv",
        help=(
            "Verify exact CAD-vs-CAM polygon XOR, boundary Hausdorff (um), scale/chirality, "
            "and multi-layer plated-via DC net connectivity LVS"
        ),
    )
    p_cam.add_argument("ref_layout", type=str, help="Reference CAD layout (.kicad_pcb/.xml/.json)")
    p_cam.add_argument(
        "cand_cam", type=str, help="Candidate CAM dir, .zip, .gbr/.gtl/.gbl, .dxf, or layout"
    )
    p_cam.add_argument(
        "--stackup",
        type=str,
        default=None,
        help="Optional JSON stackup / layer-map / port specification path",
    )
    p_cam.add_argument(
        "--copper-layers",
        action="append",
        default=None,
        help=(
            "Explicit copper layer filter (comma-separated or repeated) for DXF/Gerber "
            "candidates"
        ),
    )
    p_cam.add_argument(
        "--emit-cam-signoff",
        type=str,
        default=None,
        help="Optional output path for rfauto-contract cam-signoff manifest JSON",
    )
    p_cam.add_argument(
        "--tol-hausdorff-um",
        type=float,
        default=5.0,
        help="Maximum allowed boundary Hausdorff distance in micrometers (default: 5.0)",
    )
    p_cam.add_argument(
        "--tol-xor-ratio",
        type=float,
        default=1.0e-3,
        help="Maximum allowed per-layer XOR area ratio |A xor B| / |A| (default: 1e-3)",
    )
    p_cam.add_argument(
        "--align-origin",
        choices=("auto", "world", "bbox_center"),
        default="auto",
        help="Coordinate origin alignment policy (default: auto)",
    )
    p_cam.add_argument(
        "--out", type=str, default=None, help="Optional output equivalence JSON path"
    )
    p_cam.add_argument("--json", action="store_true")

    p_sch = sub.add_parser(
        "schema",
        help="Emit machine-readable JSON Schemas + minimal runnable examples for CLI --spec inputs",
    )
    p_sch.add_argument(
        "--target",
        choices=("board", "hb", "geom", "mesh", "all"),
        default="all",
        help="Spec target to emit JSON Schema + example for (default: all)",
    )
    p_sch.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path to write the JSON schema document",
    )
    p_sch.add_argument(
        "--json", action="store_true", help="Always emits JSON (accepted for parity)"
    )

    p_px = sub.add_parser(
        "solve-pixel",
        help="Run exact 3D Local Patch / Differentiable Pixel Schur reanalysis plugin",
    )
    p_px.add_argument("--spec", type=str, default=None, help="Optional JSON spec path")
    p_px.add_argument("--n-dofs", type=int, default=8, help="Demo resonator DOFs (no --spec)")
    p_px.add_argument("--n-pixels", type=int, default=3, help="Number of tunable pixel DOFs")
    p_px.add_argument("--mask", type=str, default=None, help="Binary pixel mask string (e.g. 101)")
    p_px.add_argument(
        "--compute-gradient",
        action="store_true",
        help="Use DifferentiablePixelSchur for exact zero-3D-solve sensitivities",
    )
    p_px.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    p_px.add_argument("--json", action="store_true")

    p_th = sub.add_parser(
        "solve-thermal",
        help="Run same-mesh pure-Rust P1 steady-state electro-thermal conduction plugin",
    )
    p_th.add_argument("--spec", type=str, default=None, help="Optional JSON thermal mesh spec path")
    p_th.add_argument("--nx", type=int, default=4, help="1D slab elements along x (no --spec)")
    p_th.add_argument("--length-m", type=float, default=0.01, help="Slab length in meters")
    p_th.add_argument(
        "--k-thermal", type=float, default=400.0, help="Thermal conductivity W/(m*K)"
    )
    p_th.add_argument("--q-vol", type=float, default=1.0e8, help="Volumetric heat source W/m^3")
    p_th.add_argument(
        "--t-ambient-c", type=float, default=25.0, help="Fixed boundary/ambient temp C"
    )
    p_th.add_argument("--no-rust", action="store_true", help="Force NumPy/SciPy reference path")
    p_th.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    p_th.add_argument("--json", action="store_true")

    p_ddm = sub.add_parser(
        "solve-ddm",
        help="Run 3D Domain Decomposition (SubdomainSchur3D / ORAS-GenEO) plugin",
    )
    p_ddm.add_argument("--spec", type=str, default=None, help="Optional JSON sparse matrix spec")
    p_ddm.add_argument(
        "--mode",
        choices=["dense", "implicit_krylov", "oras_robin"],
        default="dense",
        help="Domain decomposition solver mode",
    )
    p_ddm.add_argument(
        "--n-per-sub", type=int, default=8, help="DOFs per slab subdomain (no --spec)"
    )
    p_ddm.add_argument(
        "--n-subdomains", type=int, default=3, help="Number of subdomains (no --spec)"
    )
    p_ddm.add_argument("--overlap-layers", type=int, default=1, help="ORAS overlap hop count")
    p_ddm.add_argument("--tol", type=float, default=1.0e-12, help="ORAS GMRES relative tolerance")
    p_ddm.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    p_ddm.add_argument("--json", action="store_true")

    p_be = sub.add_parser(
        "batch-eval",
        help="Run 3-stage concurrent batch evaluation funnel (preflight -> FSI -> Top-K)",
    )
    p_be.add_argument("--input", type=str, required=True, help="JSONL or JSON list of candidates")
    p_be.add_argument("--workers", type=int, default=0, help="Worker processes (0=auto)")
    p_be.add_argument("--threads-per-worker", type=int, default=1)
    p_be.add_argument("--max-rss-mb", type=float, default=None)
    p_be.add_argument("--contract-mask", type=str, default=None)
    p_be.add_argument("--top-k", type=int, default=None)
    p_be.add_argument("--stream-ndjson", type=str, default=None)
    p_be.add_argument("--state-out", type=str, default=None)
    p_be.add_argument("--rfjit-cache-dir", type=str, default=None)
    p_be.add_argument("--deterministic", action="store_true")
    p_be.add_argument(
        "--detail", choices=("full", "verdict", "diagnostic"), default="verdict"
    )
    p_be.add_argument("--json", action="store_true")

    p_mcp = sub.add_parser("mcp", help="Run optional stdio MCP server (requires mcp>=1.2.0)")
    p_mcp.add_argument(
        "--profile",
        choices=("full", "compact"),
        default="full",
        help="Tool profile: 'full' (13 tools) or 'compact' (5 intent-oriented tools)",
    )
    return p


def _normalize_negative_option_values(argv: Sequence[str] | None) -> list[str] | None:
    """Allow negative numeric ranges such as `--pin-sweep -16:18:4` cleanly in argparse."""
    if argv is None:
        return None
    raw = list(argv)
    out: list[str] = []
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--pin-sweep" and i + 1 < len(raw) and raw[i + 1].startswith("-"):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import contextlib
    import io
    import os

    for _stream in (sys.stdout, sys.stderr):
        if (
            not isinstance(_stream, io.StringIO)
            and hasattr(_stream, "reconfigure")
            and isinstance(getattr(_stream, "encoding", None), str)
            and _stream.encoding.lower().replace("-", "") != "utf8"
        ):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                _stream.reconfigure(errors="replace")

    parser = build_parser()
    norm_argv = _normalize_negative_option_values(
        sys.argv[1:] if argv is None else argv
    )

    _prev_det_env: dict[str, str | None] | None = None
    if norm_argv and "--deterministic" in norm_argv:
        _det_keys = (
            "VECLIB_MAXIMUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "GOTO_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "RAYON_NUM_THREADS",
        )
        _prev_det_env = {k: os.environ.get(k) for k in (*_det_keys, "MKL_CBWR")}
        for _k in _det_keys:
            os.environ[_k] = "1"
        os.environ["MKL_CBWR"] = "COMPATIBLE"
    try:
        want_json = bool(norm_argv and "--json" in norm_argv)
        want_version = bool(
            norm_argv
            and ("--version" in norm_argv or "-V" in norm_argv)
            and set(norm_argv) <= {"--version", "-V", "--json"}
        )
        if want_version:
            if want_json:
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "name": "rfauto-helm",
                            "version": __version__,
                            "engine_version": __version__,
                            "exit_code": 0,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"rfauto-helm {__version__}")
            return 0
        if want_json:
            err_buf = io.StringIO()
            out_buf = io.StringIO()
            real_err = sys.stderr
            real_out = sys.stdout
            try:
                sys.stderr = err_buf
                sys.stdout = out_buf
                try:
                    args = parser.parse_args(norm_argv)
                    if not getattr(args, "command", None):
                        parser.error("the following arguments are required: command")
                except SystemExit as exc:
                    sys.stderr = real_err
                    sys.stdout = real_out
                    code = int(exc.code) if isinstance(exc.code, int) else 2
                    if code == 0:
                        help_txt = out_buf.getvalue().strip()
                        print(
                            json.dumps(
                                {
                                    "ok": True,
                                    "exit_code": 0,
                                    "help": help_txt,
                                    "engine_version": __version__,
                                },
                                indent=2,
                            )
                        )
                        return 0
                    msg = err_buf.getvalue().strip() or f"CLI argument error (exit {code})"
                    if msg:
                        print(msg, file=real_err)
                    from rfauto_helm.limits import format_error_envelope

                    env_err = format_error_envelope(
                        ValueError(msg),
                        exit_code=code,
                        error_code="CLI_ARG_ERROR",
                    )
                    env_err["error"] = msg
                    print(json.dumps(env_err))
                    return code
                try:
                    from rfauto_helm.backends.determinism import deterministic_execution
                    from rfauto_helm.limits import resource_guard

                    det_flag = bool(getattr(args, "deterministic", False)) or (
                        "--deterministic" in (norm_argv or ())
                    )
                    thr_arg = getattr(args, "threads", None)
                    rss_arg = getattr(args, "max_rss_mb", None)
                    with (
                        resource_guard(
                            threads=thr_arg, max_rss_mb=rss_arg, deterministic=det_flag
                        ),
                        deterministic_execution(det_flag),
                    ):
                        rc = _dispatch_command(args)
                except Exception as exc:  # noqa: BLE001
                    sys.stderr = real_err
                    sys.stdout = real_out
                    from rfauto_helm.limits import format_error_envelope

                    env_err = format_error_envelope(exc, exit_code=2)
                    print(env_err["error"], file=real_err)
                    print(json.dumps(env_err))
                    return int(env_err["exit_code"])
            finally:
                sys.stderr = real_err
                sys.stdout = real_out
            out_txt = out_buf.getvalue()
            err_txt = err_buf.getvalue()
            if err_txt:
                real_err.write(err_txt)
            if out_txt:
                real_out.write(out_txt)
            elif rc != 0:
                msg = err_txt.strip() or f"Command failed with exit code {rc}"
                from rfauto_helm.limits import format_error_envelope

                env_err = format_error_envelope(
                    ValueError(msg),
                    exit_code=int(rc),
                    error_code="COMMAND_FAILED",
                )
                env_err["error"] = msg
                print(json.dumps(env_err), file=real_out)
            return int(rc)
        args = parser.parse_args(norm_argv)
        if getattr(args, "show_version", False):
            print(f"rfauto-helm {__version__}")
            return 0
        if not getattr(args, "command", None):
            parser.error("the following arguments are required: command")
        from rfauto_helm.backends.determinism import deterministic_execution
        from rfauto_helm.limits import HelmStructuredError, resource_guard

        det_flag = bool(getattr(args, "deterministic", False)) or (
            "--deterministic" in (norm_argv or ())
        )
        thr_arg = getattr(args, "threads", None)
        rss_arg = getattr(args, "max_rss_mb", None)
        try:
            with (
                resource_guard(threads=thr_arg, max_rss_mb=rss_arg, deterministic=det_flag),
                deterministic_execution(det_flag),
            ):
                return _dispatch_command(args)
        except HelmStructuredError as exc:
            print(f"Error [{exc.error_code}]: {exc}", file=sys.stderr)
            if exc.remediation:
                print(f"Remediation: {exc.remediation}", file=sys.stderr)
            return int(exc.exit_code)
    finally:
        if _prev_det_env is not None:
            for _k, _v in _prev_det_env.items():
                if _v is None:
                    os.environ.pop(_k, None)
                else:
                    os.environ[_k] = _v


def _dispatch_command(args: argparse.Namespace) -> int:
    if args.command == "info":
        return _cmd_info(args)
    if args.command == "plugins":
        return _cmd_plugins(args)
    if args.command == "self-test":
        return _cmd_self_test(args)
    if args.command == "audit-snp":
        return _cmd_audit_snp(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "audit-mesh":
        return _cmd_audit_mesh(args)
    if args.command == "solve-mesh":
        return _cmd_solve_mesh(args)
    if args.command == "corners":
        return _cmd_corners(args)
    if args.command == "deembed":
        return _cmd_deembed(args)
    if args.command == "mesh-gen":
        return _cmd_mesh_gen(args)
    if args.command == "solve-geom":
        return _cmd_solve_geom(args)
    if args.command == "solve-board":
        return _cmd_solve_board(args)
    if args.command == "solve-hb":
        return _cmd_solve_hb(args)
    if args.command == "eigen":
        return _cmd_eigen(args)
    if args.command == "cam-equiv":
        return _cmd_cam_equiv(args)
    if args.command == "schema":
        return _cmd_schema(args)
    if args.command == "solve-pixel":
        return _cmd_solve_pixel(args)
    if args.command == "solve-thermal":
        return _cmd_solve_thermal(args)
    if args.command == "solve-ddm":
        return _cmd_solve_ddm(args)
    if args.command == "batch-eval":
        return _cmd_batch_eval(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    return 2


__all__ = [
    "_build_cli_spec_schemas",
    "_dispatch_command",
    "_execute_mesh_gen",
    "_execute_solve_geom",
    "_load_geometry_target",
    "_normalize_version_pep440",
    "_resolve_eigen_operator",
    "build_parser",
    "main",
]
