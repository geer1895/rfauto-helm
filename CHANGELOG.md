# Changelog

All notable changes to `rfauto-helm` are documented in this file.

## [1.0.0] - 2026-12-22 — Initial Public Release

First public release of **`rfauto-helm`**, a clean-room Apache-2.0 Python + Rust (`PyO3`/`rayon`/`faer`) frequency-domain Maxwell/Helmholtz electromagnetic sweep acceleration engine (100% standalone, zero LLM runtime, zero GPL/AGPL, zero OpenMP, zero `target-cpu=native`).

### Core Physics, Solvers & Benchmarks
- **Equilibrated Semi-Affine Sweep Engine**: automatic runtime hardware/backend dispatch (`cuDSS -> mkl_pardiso -> faer_sparse -> scipy`), Hermite order-1/2 derivative snapshots, QR-stabilized non-conjugate Roussopoulos Dual-Absolute gating (`bilin_dot`), recycled `Block-GCRO-DR`, and deterministic Roofline fuse.
- **3D `p=2` Nédélec FEM & 2D Modal Waveports**: pure-Rust Gmsh v4.1 tagged mesh reader (`mesh_io.rs`), zero-atomic Gather-by-DOF Rust `p=2` assembly (`assembly_p2.rs`), matching 2D `H(curl) × H^1` bordered rank-1 waveports (`waveport_2d_fem.py`), Kurokawa real/complex renormalization, causal dispersive materials (`DjordjevicSarkar`/`Debye`/`Lorentz`/`Drude`/`CausalHurayConductor`), and EIM-CFS-PML.
- **Conforming 3D AMR & Signoff**: clean-room Bey (1995) conforming Red-Green refinement (`amr_nvb.rs`), `rayon`-parallel `H(curl)` jump estimator (`error_est.rs`), HFSS-style `MaxDeltaS` loop, TRL/Open-Short/mixed-mode/Kramers-Kronig signoff (`rf_signoff.py`), and frozen `AccuracyCertificate` (`schema_version: "3.0"`).
- **Exact Non-Conjugate Adjoint Sensitivities**: `geometric_adjoint.py` with exact Laurent z-scaling `dS/d(length_m)` and analytic `dS/d(eps_r)` (`10^-8`–`10^-10` vs centered FD), 2.5D parametric adjoints, general `exact_operator_adjoint`, cooperative `cancel_token` / `progress_cb`, and honest unsupported-case metadata.
- **33-Plugin Architecture (`rfauto-helm plugins --json`)**: `6` universal default-ON optimizations (`fast_sparse_waveport`, `multimode_bordered_waveport`, `p2_mirror_symmetry_folding`, `rust_p2_topology_axpby`, `guarded_fp32_anchor_auto`, `p2_hierarchical_self_audit`) and `27` specialized opt-in plugins default-OFF (`p=3` static condensation, curved 10-node tet, subcell smoothing, ORAS/BLR DDM, FE-BI truncation, EPR loss, Nitsche coupling, CORK dispersive eigen, order-2 mixed `E-phi`, etc.).

### Interchange, CLI, Reports & Optional MCP
- **Neutral Portable Interchange (`v1.0`)**: `solve-mesh` (external Gmsh v4.1 `.msh` + `ports.json`), `corners` (`corner_manifest.json`), `deembed` (phase de-embedding `S' = D S D`, zero silent passivity enforcement), `solver/contract_mask.py` (`contract_mask.json`, shift-invariant FSI early-kill, `solver_hints.json`), and `io/rfpack.py` (`gradients.json`, ASCII VTK `.vtk`, SHA-256 & zip-slip checked `.rfpack.zip`).
- **Zero-CDN Bilingual Reports & Optional MCP**: Loop Bench v3.1 dual-theme (`Bench Dark` / `Lab Paper`) ZH/EN HTML sweep reports with inline `?` tooltips, collapsible glossary, SVG sensitivity ranking, optional 3D Canvas hotspot viewer, and lazy zero-LLM `mcp_server.py` (`5` tools + `rfauto-helm mcp`).
- **GitHub-Only Portable Packaging**: automated 4-OS GitHub Release workflow (`PyO3/maturin-action@v1` with `manylinux_2_28` on Linux x86_64/ARM64, Windows, and macOS + sdist + `SHA256SUMS.txt`, zero PyPI uploads) and CI `target-cpu=native` guard.
