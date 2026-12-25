---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/cuDSS/ROCm). Use for fast high-Q sweeps, board-level 2.5D prism FEM + trace edge-grading + PEC/PMC symmetry folding + dirty KiCad/GDSII/OASIS i_overlay boolean cleaning + exact inhomogeneous 2D QTEM ports + real SMD .s2p & tunable R/L/C millisecond Schur cascade + differentiable KiCad edge-sensitivity patch + dual-sided GSTC + DC/Tree-Cotree/Gram/Loewner Krylov + Complex Poynting audit, multi-port 1-tone/2-tone Piecewise Harmonic Balance + clean-room OSDI v0.3/v0.4 dynamic loader + electro-thermal 5th thermal node t (Foster/Cauer Rth/Cth) + external .sNp + electro-thermal Smith-chart Load-Pull + 1-solve large-signal layout/load/thermal adjoint (dPAE/dp, dP1dB/dp, dIMD3/dp, dTj/dp, grad_GammaL), parallel 3D Delaunay/CDT-3D (>20 deg perturbed sliver elimination) + boundary-only curved P2 + cascadic p=1->p=2 reciprocal DWR + complete antenna far-field (gain, efficiency, F/B, axial ratio), FAER bounded LRU slot eviction, Touchstone .s<N>p auto-suffix export, --deterministic bit-reproducible reductions, opt-in passive SPICE .subckt ROM, APF/Schur hotbox reanalysis, 3D p=2 Nedelec / harmonic ALE-CBF morphing, GSM cascades, FE-BI radiation, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v2.1.0)

Pure-mathematics frequency-domain EM & nonlinear electro-thermal HB engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL, zero dead islands; Python `2.1.0` == Cargo `2.1.0`).

Core A-tier capabilities:
- **RFExam Physics, Memory, Sliver Elimination, Electro-Thermal OSDI, Millisecond SMD Schur & Differentiable KiCad Patch (`v2.1.0`, `C-210HELM-RFEXAM`)**:
  - **Edge-Graded Microstrip + 2-Plane Board PEC/PMC Symmetry (`IDEA-21`/`77`/`83`, `prism_board_solver.py`, `prism_2p5d.rs`)**: trace-edge singularity grading + 4-layer graded Z stackup fixes `microstrip_50ohm` vs blind `openEMS v0.37` (`E_max = -36.09 dB <= -20 dB`, `RFBench FSV GDM = 0.5856 <= 0.60`); algebraically gated PEC/PMC board mirror folding (`2` active subspaces vs `4`, `2.78×` speedup, `fold_diff = 1.64e-13`).
  - **WR-90 Memory & Wall-Clock Reclaim (`IDEA-29`, `fdfd_2p5d.py`, `sweep_engine.py`)**: 2-plane (`z` + `x`) mirror symmetry with zero-RHS subspace skip and tighter MKL pool drops `wr90_waveguide` peak RSS from `401.7 MB` to **`129.2 MB`** (`3.11×`) and wall-clock to **`0.632 s`** while keeping **`E_max = -57.07 dB <= -55 dB`**.
  - **Perturbed 3D Delaunay Sliver Elimination (`IDEA-27`, `delaunay_3d.rs`)**: constrained active-set nonsmooth max-min dihedral smoothing + coplanar 2-2/2-3/3-2/4-4/SPR flips lifts randomly perturbed 3D point clouds from `14.44°` to **`> 20°`** (`20.4°–22.0°`, `n_inverted = 0`, `n_hanging_nodes = 0`) at **`144k–186k tet/s`**.
  - **KiCad Real SMD `.s2p` Cascade, Millisecond N-Port Schur Tuning & Differentiable Layout Patch (`IDEA-23`/`78`/`22`, `smd_schur_cascade.py`, `layout_importers.py`, `prism_board_solver.py`)**: binds 2-terminal KiCad SMDs (`--smd-bind`, `--smd-tune`) to vendor `.s2p` files or tunable R/L/C via multi-port Schur complement (`0` extra EM re-solves, exact analytical `dS/d(R,L,C)` `< 1e-7` vs 5-pt FD); `--emit-layout-patch` emits DRC-bounded per-trace-segment width/length edits with safe copy applier `apply_kicad_layout_patch`.
  - **Electro-Thermal OSDI HB & Load-Pull (`IDEA-24`, `osdi_ffi.rs`, `hb_kernel.rs`, `piecewise_hb.py`)**: couples 5th thermal node `t` + compact Foster/Cauer `Rth`/`Cth` (`--rth-k-per-w`, `--t-amb-c`, `--cth`, `--thermal-topology`) to `asmhemt.osdi` (blind parity vs `ngspice-46`: DC `|ddT| = 2.71e-7 K`, RF 1 GHz `|ddT| = 1.89e-3 K`) and built-in `angelov_hemt`, computing self-heated `T_j`, derated `PAE`/`Pout`, and single-LU electro-thermal adjoints (`5-pt FD` `9.67e-14..2.63e-10 < 1e-5`).
  - **Complete Antenna Far-Field, `--deterministic` & `.s<N>p` Auto-Suffix (`IDEA-82`/`80`/`52`, `huygens_ntff_3d.py`, `neutral_contract.py`, `rfpack.py`)**: `solve-geom --farfield` exports `gain_dbi`, `realized_gain_dbi`, `rad_efficiency` (exact weak-form `P_acc`: RO4350B patch `D=7.16 dBi, G=6.88 dBi, eta_rad=0.9366`), `front_to_back_db`, and `axial_ratio_db` into JSON & `.rfpack.zip` (`manifest.schema_version = "1.0"`); `--deterministic` guarantees bit-exact SHA-256 reductions; mismatched `--out foo.s2p` auto-normalizes to `.s<N>p` on disk and in `.rfpack.zip`.
- **Clean-Room OSDI v0.3/v0.4 Dynamic Compact-Model Loader, External `.sNp`, Smith Load-Pull, Dirty KiCad `i_overlay`, Boundary-Only Curved `P2`, FAER Bounded LRU & STRUMPACK ROCm Bridge (`v2.0.0`, `33` `.rs` modules, `72` active PyO3 exports / `0` unused, `8` MCP tools, `17` `.rfpack.zip` payloads)**: Apache-2.0 `#[repr(C)]` `libloading` OSDI loader (`v0.3/240B`, `v0.4/312B`, `v0.4/328B`, `lim_rhs == 0`), outward-BFS + tangent-continuation Smith Load-Pull (`|Gamma_L| <= 0.90`, zero-CDN inline-SVG HTML), `i_overlay = "9.5"` `i64` nm exact layout boolean cleaning, boundary-only cylinder/plane curved `P2`, bounded LRU `FaerSparseSymbolicPool` (`max_live_slots = 2`), and honest dynamic `libloading` STRUMPACK/ROCm C-API bridge (`available: false, interface_only: true` when absent).
- **Pure-Rust Tree-Cotree, Board-Level 2.5D Prism FEM, Convergence Acceleration & 3D `p=2` Stack**: `compute_tree_cotree_gauge_rs` (exact `i128` $d_1 h_k = 0$), dual-sided GSTC + causal asymmetric Huray roughness, symmetric Ruiz + `c32`/`c64` GMRES-IR, Woodbury/Schur hotbox, `0 Hz..20 GHz` DC-anchored Gram/Loewner/prefix Krylov, online Complex Poynting audit, opt-in passive SPICE `.subckt` ROM, cascadic `p=1→p=2` Reciprocal DWR + Rust NVB, Kirby-Logg L1 reference-tensor `p=2` assembly (`59.2×`), 11-pt Keast curved `p=2` tets, RWG FE-BI ACA/H², 2-channel Robin ORAS-DDM + GenEO (`324.8k` DOFs in `9.15 s` / `3.56 GB`), 64-bit `pardiso_64` + OOC with pure-Rust `faer` fallback, harmonic PDE ALE-CBF shape adjoints, `P1` electro-thermal coupling, `27` plugins (`6` universal ON + `21` opt-in), `6` sweep methods, and `AccuracyCertificate` (`schema_version: "3.0"`).

## Commands

| Task | Command |
| :--- | :--- |
| Probe hardware, ISA & backends (incl. dynamic `strumpack_rocm`) | `rfauto-helm info --json` |
| List 6 universal + 21 opt-in plugins | `rfauto-helm plugins --json` |
| Emit JSON Schemas + minimal runnable `--spec` examples (`examples/specs/*.json`) | `rfauto-helm schema --target {board,hb,geom,all} [--out spec_schema.json]` |
| Run built-in math & physics self-test | `rfauto-helm self-test --json` |
| Board-level 2.5D prism FEM + edge-grading + PEC/PMC symmetry + dirty KiCad (`--layout-file`) + SMD `.s2p`/RLC Schur cascade (`--smd-bind`/`--smd-tune`) + differentiable patch (`--emit-layout-patch`) + DC/Gram Krylov + Poynting + opt-in SPICE (`examples/specs/board_microstrip_min.json`) | `rfauto-helm solve-board [--case {microstrip_50ohm,stripline_50ohm,coupled_filter,waveguide_prism}] [--layout-file board.kicad_pcb] [--ports-out layout_ports.json] [--smd-bind C1=cap.s2p --smd-bind L1=3.3nH --smd-tune] [--emit-layout-patch patch.json] [--spec spec.json] --f-start 0 --f-stop 20e9 --n-freqs 51 --out board.s2p [--use-voronoi-lfs --poynting-out poynting_audit.json --spice-out rom.subckt --adjoint --gradients-out g.json --sensitivity-map sens.json --optimize --homotopy-alpha 1.5e9 --etch-corners-um 15 --etch-out-dir etch_out --solver-hints hints.json --contract-mask mask.json --deterministic --rfpack board.rfpack.zip] --json` |
| Multi-port Piecewise Harmonic Balance (built-in diode/HEMT + clean-room OSDI v0.3/v0.4 `--osdi-lib` + electro-thermal Foster/Cauer `--rth-k-per-w` `--t-amb-c` `--cth` + external `--em-snp`) + electro-thermal Smith Load-Pull (`--load-pull --report`) + 1-solve adjoint (`examples/specs/hb_diode_min.json`) | `rfauto-helm solve-hb --case {diode_mixer_match,hemt_pa_match} [--spec spec.json] [--osdi-lib model.osdi --osdi-model name --osdi-params p.json] [--rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --thermal-topology {foster,cauer}] [--em-snp net.s2p] [--f0-ghz 3.5 --n-harmonics 5] --pin-dbm 6.0 [--pin-sweep -16:18:4 --two-tone-df-mhz 10 --load-pull --report load_pull.html --adjoint --deterministic --rfpack hb.rfpack.zip] --json` |
| Generate & audit clean-room 3D RF mesh (archetypes / Layout IR / `.gds`·`.oas`·`.kicad_pcb` / parallel 3D Delaunay `> 20°`, optional Voronoi LFS; `examples/specs/geom_waveguide_min.json`) | `rfauto-helm mesh-gen [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--spec spec.json] [--layout-file board.gds] [--use-voronoi-lfs] --out out.msh --quality-out qa.json --json` |
| End-to-end 3D RF geometry or layout sweep + cascadic `p=1→p=2` DWR + boundary-only curved `P2` + complete antenna far-field (`gain_dbi`, `rad_efficiency`, `front_to_back_db`, `axial_ratio_db`) + harmonic ALE adjoint + `.rfpack.zip` (`examples/specs/geom_waveguide_min.json`) | `rfauto-helm solve-geom [--archetype patch_antenna] [--spec spec.json] [--layout-file board.kicad_pcb] [--cascadic-dwr --use-voronoi-lfs --deterministic] --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json` |
| Run 2.5D PML / 3D sweep + `.s2p` + adjoint + `.rfpack.zip` (`--deterministic` optional) | `rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --manifest run.json --adjoint --gradients-out g.json --rfpack out.rfpack.zip [--deterministic] --json` |
| Solve external tagged Gmsh v4.1 `.msh` | `rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out out.s2p [--deterministic] --json` |
| Generate Gaussian corners + `corner_manifest.json` | `rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json` |
| Deterministic per-port phase de-embedding | `rfauto-helm deembed in.s2p --delay-ps 12.5 --out out.s2p --json` |
| Optional zero-LLM stdio MCP server (8 tools incl. `helm_solve_hb`, `helm_load_pull`) | `rfauto-helm mcp` |
| Audit Touchstone `.sNp` physics | `rfauto-helm audit-snp out.s2p --json` |
| Run WR-90 / Combline / Microstrip cases | `rfauto-helm benchmark --case {wr90_waveguide,combline_cavity,microstrip_filter} --n-freqs 51 --json` |
| 60s public arena / out-of-process harness / RX 9070 XT STRUMPACK probe | `python examples/public_arena_60s.py` / `python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101` / `python scripts/verify_rx9070xt_strumpack.py` |

## Exit Codes
- `0`: success / self-test & Poynting / HB convergence PASS
- `1`: self-test, Poynting, or HB convergence FAIL
- `2`: invalid CLI input

## Minimal Python API
```python
import numpy as np
from rfauto_helm.plugin import rfauto_helm_solver

freqs_hz = np.linspace(0.0, 20.0e9, 51)
receipt = rfauto_helm_solver.solve({"case": "prism_stripline_50ohm", "freqs_hz": freqs_hz})
print(receipt.s_params.s_matrix.shape, receipt.convergence["poynting_audit"]["passed"])
```

## Non-Negotiable Guardrails
1. Never call `.vdot` in bilinear variational gates, adjoint sensitivities, or port mode projections — always use `rfauto_helm.solver.bilin.bilin_dot`.
2. Never apply silent passivity enforcement or matrix symmetrization before exporting `.sNp` (passive SPICE `.subckt` is strictly opt-in and never alters `.sNp`).
3. Never import `rfauto`, `emerge`, `sparta_solver`, `corvid`, copy SemiMod/OpenVAF/Gmsh/HXT code, or introduce OpenMP in `crates/helm_core`.
4. Never add `-C target-cpu=native` to Cargo/pyproject manifests (use runtime ISA dispatch).
5. Always preserve `#314` `measured_mask` when exciting only a subset of ports (`excited_ports=[...]`).
6. Run `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`, `ruff check python tests examples scripts`, `mypy python`, and `pytest -v` after edits.
