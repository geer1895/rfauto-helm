---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM solver, multi-device OSDI Harmonic Balance, and CAD-vs-CAM equivalence verifier (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/cuDSS/ROCm). Use for fast high-Q sweeps, exact Woodbury Anchor-Schur FE-BI radiation coupling, 3D arbitrary N-port layouts with lumped RLC strips and via backdrilling (local PMC edge-port collars + i_overlay unioned halos), board-level 2.5D prism FEM with auto c32/c64 GMRES-IR, Debye/Djordjevic-Sarkar dispersion, Hungarian MAC mode tracking, dirty KiCad/IPC-2581/Gerber/Excellon/DXF/GDSII/OASIS boolean cleaning and cam-equiv verification, multi-device OSDI v0.3/v0.4 Harmonic Balance with 4-stage overdrive continuation and Platzker NDF export, Smith Load-Pull, sparse CORK/FEAST eigenmodes, bit-exact --deterministic reductions, honest E2E timing, and 12 read-only/compute MCP tools.
---

# `rfauto-helm` Agent Skill (v2.8.0)

Independent, license-free frequency-domain EM, nonlinear electro-thermal HB, and CAM equivalence engine in the RFAuto ecosystem (Apache-2.0, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL, Python `2.8.0` == Cargo `2.8.0`).

## Key Capabilities
- **DXF/Gerber Non-Copper Filtering, Contract Bridges, 3D `DielectricCutout`, CLI `--version` & BOM Hardening (v2.8.0)**: `_classify_dxf_layer_role` (`npth` first, `drill_via` -> `ViaCyl`, word-boundary `non_copper`), hardened `_classify_gerber_cam_file`, `--copper-layers` override, `geometric_equiv_spec` + `--emit-cam-signoff` bridge, PHD X-param `"points"` list + NDF `allow_nan=False`, 3D `DielectricCutout` cavities (`99` air / `900+k` custom dielectric) + hexagonal+ via fences (`min n_sides=6`), `-V`/`--version` (`--version --json`), `enclosure_kind` & `schema --target geom` fixes, and UTF-8/UTF-16 BOM + `gb18030`/`cp1252` fallback across Rust `mesh_io.rs`, `text_io.py`, `rfpack.py` (with `"solver_hints"`), Touchstone, caches, and CLI stdio.
- **Windows Non-ASCII / Chinese Path Hardening (`IO-01`, v2.7.0)**: Binary-stream Matrix Market & HDF5 I/O (`neutral_contract.py`), Win32 `GetShortPathNameW` + ASCII temp fallback in `mkl_bridge.rs:configure_ooc_env`, and UTF-8 BOM `\u{feff}` stripping in `mesh_io.rs`.
- **Honest Sweep Timing, Slab-Based Rank-Truncated RB & Slim MKL Pool (`EM-01`, v2.7.0)**: `SweepAccounting` tracks `t_template_setup_s`, `t_anchor_solve_s`, `t_hermite_s`, `t_rb_update_s`, `t_pole_scan_s`, and `t_postprocess_s`; 64-col Fortran slabs replace 2x doubling buffers; Gram/pivoted-QR rank truncation drops redundant columns (`sigma <= 1e-13 * sigma_max`); real-valued CSR fast path in Rust `csr_spmm_soa_complex128`; `inv_norm_est` peak detection kills 96 dense SVDs; incremental RHS cache; `live_cap=1` MKL pool eviction.
- **External `.msh` Multi-Port Usability & `0.0 Hz` DC Port Fix (`EM-01`/`EM-02`, v2.7.0)**: NaN/Inf-safe eigenvalue filtering in `waveport_2d_fem.py`; `f_lo_port = max(f_lo, 1e-3 * f_hi, 1e6)`; canonical multipole polarity even when `align_dir=None` centered on signal island; topological outer-perimeter ground-vs-signal selection + `z_consistency_rel`; `terminate_lumped_ports` Schur cascade & `audit_external_mesh_and_ports` in `solve-mesh`; `hf_extrapolated` warning, `coerce_bool`, `--help --json` (`ok: true`), arbitrary-N `layout_ir` schema, and `schema --target mesh`.
- **FE-BI Bounded LRU & Sparse-Bordered `MKLPardisoBorderedSchur` (v2.6.0)**: Bounded `max_cached_freqs=2` `OrderedDict` caches, `_R12_dense` raised to `4,000` (fixing `build_U_chunk` slicing), and sparse `W = U M_11` augmented Schur anchor extraction (**2.47×** faster on `60,422`-DOF patch, `rel_err = 5.50e-14`) with clean `chunk=256` fallback.
- **RWG CMA (`RES-03`), Analytic Curved `p=2` (`N03`/`RES-09`), TIMOR/Twiss-Bosma Noise (`N13`/`N17`), Doherty/Balanced PA Load-Pull + PTV Noise & Declarative 3D Adjoint (v2.6.0)**: Radiation-subspace-whitened `cma_rwg.py` (`--cma`), exact analytic cylindrical `--curved-p2` (`n_inverted == 0`), `dense_port_cliques <= 128` + deterministic SVD tangential compression (`RC-08`), non-isothermal Twiss-Bosma `C_s(f)` + LNA `d(NF)/dp` (`--noise-out`), `doherty_pa_match`/`balanced_pa_match` + `plugin.py` `mode="hb"` + PTV noise, and named `adjoint_modes`.
- **Multi-Step Symmetric Ruiz Equilibration & Sticky FP64 Promotion**: Vectorized CSR `symmetric_ruiz_equilibrate` (`A_eq = D A D`, zero dense conversion) with automatic pre-factorization `dyn_ratio > 1e11` sticky promotion to `complex128` (`n_fp64_promotions` telemetry, zero wasted `c64` LU or warning spam in `auto` mode).
- **Exact Woodbury Anchor-Schur FE-BI with Boundary Krylov Recycling**: Center-outward sweep order (`[mid, ..., N-1, mid-1, ..., 0]`) reusing `A_abc(f_mid)` plus rank-`r <= 8` MGS2-orthogonalized cross-frequency boundary deflation (`cond(G_w)` guarded, zero `.vdot`).
- **Conformal Hybrid `p=1 / p=2` (`--hybrid-hp`)**: Keeps `p=2` on dielectric layers, 1-ring metal/via/port/RLC neighborhoods, and near-field air while keeping far-field air at `p=1`, forwarding `rlc_groups` and reporting `hybrid_hp_stats`.
- **3D Arbitrary N-Port Layouts, Open Air Cushion, Dispersion, Huray SIBC & Far-Field**: Respects explicit probe port `width_m`/`orientation_deg`, non-destructively adds top air cushions under `abc`/`febi`, extracts closed Huygens boxes with `+y -> +z` right-handed rotation (`rotate_y_up_to_z_up`), forwards `dispersion_kind`/`huray_radius_m`, and wires real `HarmonicALEMorpher` 3D adjoint sensitivities in `plugin.py`.
- **Multi-Device OSDI HB, Strong Overdrive, Platzker NDF & PHD / X-Parameters**: `extract_phd_x_parameters` (`--xparam-out`) computes phase-referenced `X_FB`, `X_S`, and `X_T` directly from the exact FP64 HB Jacobian (`B_jac @ A_jac^{-1}`), embedding-invariant and Wirtinger-exact.
- **2.5D Board FEM, Dispersion & Memory Discipline**: Automatic `c32_gmres_ir` (`n_free >= 20,000`) with lossless `c64_direct` fallback, unified `DebyeModel`/`DjordjevicSarkarModel` layer dispersion, and Hungarian `linear_sum_assignment` MAC port mode tracking.
- **Honest E2E Timing, Bit-Exact `--deterministic`, CAM Equivalence & 12 MCP Tools**: Receipts split `t_load_s`, `t_sweep_only_s`, `t_adjoint_s`, `t_farfield_s`, and `t_total_e2e_s`. Gerber RS-274X/X2, Excellon `.drl`, ASCII DXF, IPC-2581 Rev B/C XML, GDSII, and OASIS via `i_overlay` exact XOR/Hausdorff/DC-LVS (`cam-equiv` CLI + `helm_verify_cam_equiv` MCP).

## Commands

| Task | Command |
| :--- | :--- |
| Probe hardware, ISA & backends | `rfauto-helm info --json` |
| List 6 default-ON + 21 opt-in plugins | `rfauto-helm plugins --json` |
| Export JSON Schemas + runnable `--spec` templates | `rfauto-helm schema --target {board,hb,geom,mesh,all} [--out spec_schema.json]` |
| Run built-in math & physics self-test | `rfauto-helm self-test --json` |
| 2.5D board sweep (multi-conductor QTEM, SMD Schur, CAM import, SPICE ROM) | `rfauto-helm solve-board [--case {microstrip_50ohm,stripline_50ohm,coupled_filter,waveguide_prism,cpwg_50ohm,diff_microstrip_100ohm}] [--layout-file board.kicad_pcb\|board.xml\|cam_dir\|board.dxf] [--smd-bind C1=cap.s2p --smd-tune] [--emit-layout-patch patch.json] [--spec spec.json] --f-start 0 --f-stop 20e9 --n-freqs 51 --out board.s2p [--deterministic --rfpack board.rfpack.zip] --json` |
| Exact CAD-vs-CAM XOR, Hausdorff (`µm`), chirality & DC LVS | `rfauto-helm cam-equiv <ref_layout> <cand_cam> [--stackup spec.json] [--copper-layers TOP,BOT] [--tol-hausdorff-um 5.0] [--tol-xor-ratio 1e-3] [--emit-cam-signoff manifest.json] [--out equiv.json] --json` |
| Multi-port / electro-thermal OSDI HB, Load-Pull, NDF & X-params | `rfauto-helm solve-hb --case {diode_mixer_match,hemt_pa_match} [--spec spec.json] [--osdi-lib model.osdi --osdi-model name] [--rth-k-per-w 25 --t-amb-c 27 --thermal-topology {foster,cauer}] [--em-snp net.s2p] [--pin-dbm 6.0 --two-tone-df-mhz 10 --z-bb-ohm 25 --load-pull --report lp.html --ndf-out ndf.json --xparam-out xparam.json --adjoint --deterministic --rfpack hb.rfpack.zip] --json` |
| Sparse CORK / FEAST complex eigenmodes & unloaded $Q_u$ | `rfauto-helm eigen [--case ...] [--archetype ...] [--spec spec.json] [--f-start 8.2e9 --f-stop 12.4e9] --n-modes 4 --method {auto,cork,feast} [--out eigen.json] --json` |
| Generate & audit clean-room 3D RF mesh | `rfauto-helm mesh-gen [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--spec spec.json] [--layout-file board.gds\|cam_dir\|board.dxf] --out out.msh --quality-out qa.json --json` |
| 3D geometry or N-port layout sweep (+ FE-BI, hybrid-hp, far-field, adjoint) | `rfauto-helm solve-geom [--archetype patch_antenna] [--spec spec.json] [--layout-file board.kicad_pcb\|cam_dir\|board.dxf] [--cascadic-dwr --hybrid-hp --deterministic] --n-freqs 21 --out patch.s1p [--farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip] --json` |
| 2.5D PML / 3D sweep benchmark | `rfauto-helm benchmark --case {cavity_2p5d,wr90_waveguide,combline_cavity,microstrip_filter,wr90_3d_fem,parallel_plate_3d} --n-freqs 101 --out out.s2p [--report report.html --manifest run.json --deterministic] --json` |
| Solve external Gmsh v4.1 `.msh` | `rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out out.s2p [--deterministic] --json` |
| Generate Gaussian corners / phase de-embed / audit `.sNp` | `rfauto-helm corners ...` / `rfauto-helm deembed ...` / `rfauto-helm audit-snp out.s2p --json` |
| Optional stdio MCP server (12 tools) | `rfauto-helm mcp` |

## Exit Codes
- `0`: success / self-test, Poynting, HB convergence, or `cam-equiv` PASS
- `1`: self-test, Poynting, HB convergence, or `cam-equiv` FAIL
- `2`: invalid CLI input

## Non-Negotiable Guardrails
1. Never call `.vdot` in bilinear variational gates, adjoint sensitivities, or port mode projections — always use `rfauto_helm.solver.bilin.bilin_dot`.
2. Never apply silent passivity enforcement or matrix symmetrization before exporting `.sNp`.
3. Never import `rfauto`, `emerge`, `sparta_solver`, `corvid`, copy GPL/AGPL code, or introduce OpenMP in `crates/helm_core`.
4. Never add `-C target-cpu=native` to Cargo/pyproject manifests (use runtime ISA dispatch).
5. Preserve `measured_mask` when exciting a subset of ports (`excited_ports=[...]`).
6. Run `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`, `ruff check python tests examples scripts`, `mypy python`, and `pytest -v` after edits.
