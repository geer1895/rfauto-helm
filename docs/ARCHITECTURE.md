# `rfauto-helm` Architecture (v1.8.1)

`rfauto-helm` is the **Compute & Physics Plane** of the RFAuto open-source ecosystem. It is 100% standalone (Apache-2.0, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL dependencies, zero dead islands).

## Closed-Loop Acceleration Pipeline

```text
Geometry / Layout (GDSII/OASIS/KiCad/Gmsh) / Semi-Affine Components (A_q) + Hardware Auto-Router
  -> Rust helm_core (29 .rs modules, 64 PyO3 exports, portable, zero OpenMP, zero target-cpu=native):
     Hilbert ordering, Kirby-Logg L1 reference-tensor p=2 assembly (6-scalar symmetric &
     9-scalar non-reciprocal/bianisotropic) & 11-pt Keast curved p=2 assembly,
     rf_mesher (spade 2D CDT + Voronoi LFS Step-0 sizing + Ruppert + Dompierre thin-copper + O-Grid coax + patch antenna),
     prism_2p5d + gstc_thin_copper + csc_ruiz + schur_hotbox (Snap-Rounding 2D CDT, conforming
     (p_xy=2, p_z=1/2) board prisms with exact discrete de Rham, cancellation-free dual-sided
     GSTC thin copper + asymmetric Huray roughness, upper-CSC Ruiz equilibration + c32/c64
     GMRES-IR, Woodbury & faer/MKL iparm[35] Schur hotbox, zero-extra-solve reciprocal gradient),
     surface_asm (3D surface mass, 2D waveport RHS, 7-pt Dunavant Huygens, 4-pt Keast EPR),
     febi_aca (Wilton/Duffy full-vector RWG EFIE/MFIE + rayon octree ACA/H2),
     ALE-CBF Jacobian barrier guard, Bey 1995 conforming 3D Red-Green AMR,
     rayon batch PEC/PMC parity folding (`fold_symmetric_csr_batch`),
     runtime-dispatched SIMD CGS2, ORAS Robin DDM pool, E-phi C_eps + Tree-Cotree / discrete cohomology beta_1 cuts & P1 Robin thermal,
     hb_kernel (multi-port 1-tone/2-tone Piecewise Harmonic Balance, Shockley diode & Angelov HEMT, Source Stepping + Damped Newton + Guarded Anderson + transpose adjoint)
  -> Concurrent Parity Subspaces (ThreadPoolExecutor, deterministic merge)
  -> Symbolic Reuse Pool (`cuDSS 1.0` | `ROCm` | `mkl_pardiso` i64/OOC | pure-Rust `faer_sparse` | `scipy`)
     with auto-precision (`complex128` zero-IR CPU medium / `complex64` IR large 3D & GPU)
  -> Hermite order-0/1/2 Derivative Snapshots + MLA Latent Incremental-QR Basis
  -> Batched GIL-Free Rust O(r^2) QR-Stabilized Roussopoulos Dual-Absolute Gate
     (non-conjugate `bilin_dot`; optional CountSketch SRHT prescreen with exact fallback)
  -> Recycled Block-GCRO-DR (outer complex128, Shifted CholeskyQR3, col Active-Set, optional p=2 AMS-AMG)
  -> Deterministic Rust Roofline Hysteresis FSM (`update_t_fact`)
  -> Raw Physical SParamData + SolveReceipt (#314 measured_mask, v3.0 AccuracyCertificate, optional poynting_audit.json) + .sNp / .rfpack.zip / opt-in passive SPICE .subckt / HTML Report
```

## Multi-Query, Operators & Scale Layers
- **Optimization & Caching**: `APFSchurEngine` / `BroadbandAPFEngine` (`iparm[35]=1` bordered Schur + block-normalized AAA + zero-extra-solve pixel gradients), `ParametricSweepSession` (cross-round persistent pool + `RadixOperatorTree` algebraic operator cache + Resonance-Sink POD), `BroadbandOptimizerBridge` (`L-BFGS-B` with Iron Rule 9 adaptive forcing tolerance & FSI early-kill screen), and `HarmonicALEMorpher` / `ParametricMorphSession` (fixed-topology symbolic LU reuse + exact non-conjugate `p=2` shape adjoints).
- **Universal EM Operators (`rfauto_helm.fem.operators`)**: causal dispersion (`DjordjevicSarkar`, `Debye`, `Lorentz`, `Drude`), `LeontovichSIBC` (plus 64-layer Positive-Real `GradientRoughnessConductor` & `CausalHurayConductor` in `fem/materials.py`), multi-mode 2D waveport de-embedding & lumped ports/RLC loads, `FloquetPeriodicOperator`, and `NTFF` / eigenmode `Q_u` / power-loss density.
- **RF Device Testbeds (`rfauto_helm.fem.devices`)**: 5 built-in devices — `waveguide_3d` (`p=1/p=2`), `combline_cavity`, `microstrip_filter`, `package_via_diff`, and `patch_array_fss`, plus autonomous 3D archetypes (`rect_waveguide_iris`, `multilayer_microstrip`, `coax_ogrid`, `patch_antenna`, `layout_ir`).
- **Pluggable Universal vs Specialized Architecture (`plugins_registry.py`)**: `6` universal optimizations (`fast_sparse_waveport`, `multimode_bordered_waveport`, `p2_mirror_symmetry_folding`, `rust_p2_topology_axpby`, `guarded_fp32_anchor_auto`, `p2_hierarchical_self_audit`) default ON; `21` device/workflow-specific accelerators (including `prism_2p5d_board_solver`, `affine_rational_krylov_rom`, and `piecewise_harmonic_balance`) default strictly OFF and are surfaced via `recommend_plugins()`, `load_plugin()`, and `rfauto-helm plugins --json`.
- **Unified Sweep Dispatch (`solver/sweep_engine.py`)**: 6 registered methods (`direct_anchor`, `febi`, `oras_ddm`, `ams`, `ephi_low_freq`, `prism_krylov`).
- **Board-Level 2.5D Prism Engine, Convergence Acceleration (`v1.7.0`), Piecewise Harmonic Balance (`v1.8.0`), Tree-Cotree / Discrete Cohomology (`v1.8.1`), Online Complex Poynting Audit & Opt-In SPICE ROM (`fem/prism_board_solver.py`, `solver/affine_rational_krylov.py`, `solver/piecewise_hb.py`, `fem/low_freq_ephi.py`, `fem/error_estimator.py`, `signoff/poynting_audit.py`, `io/passive_spice_rom.py`)**: exposed via `rfauto-helm solve-board`, `solve-hb`, `solve-geom --cascadic-dwr`, `mesh-gen --use-voronoi-lfs`, and MCP `helm_solve_board` / `helm_solve_hb`, supporting `O(N^2)` half-gap + incident-circumradius Step-0 sizing (`ABS-012`; `ABS-013` pruned in `v1.8.1`), lazy pure-Rust PEC-anchored Tree-Cotree spanning forest + exact relative discrete cohomology $H^1(K, K_{\text{PEC}})$ `beta_1` cuts (`compute_tree_cotree_gauge_rs`, wired into `LowFreqEPhiSystem` `method="tree_cotree"` and `solve_dc_conduction_anchor` `dc_topology`), cascadic `p=1→p=2` Reciprocal DWR + Rust NVB, `0 Hz` DC Poisson + exact `r×r` Gram/QR + Loewner/passivity + pre-flight-probed fixed-topology `prefix_v_real` real-orthogonal Krylov sweeps, clean-room multi-port 1-tone/2-tone Piecewise Harmonic Balance (`Shockley diode` + `Angelov HEMT`) with single-factorization layout adjoints (`dPAE/dp`, `dP1dB/dp`, `dIMD3/dp`, `hb_receipt.json`), zero-extra-solve reciprocal adjoint region sensitivity attribution ranking, complex-frequency artificial damping homotopy (`alpha → 0.0` + real-axis Poynting signoff), 2.5D DRC + Rust ALE-CBF barrier projection, `±15 µm` 3-corner etch Minimax on 3 independently rebuilt meshes (`corner_manifest.json`), `solver_hints.json` + wide-window FSI early-kill, online Complex Poynting certification (`poynting_audit.json`), and explicitly opt-in half-size Hamiltonian certified passive `G-C` SPICE `.subckt` macromodels (never mutating `.sNp`).
- **Error Estimation, Conforming AMR & 3D Decomposition**: Rust `rayon`-parallel `H(curl)` jump estimator (`error_est.rs`, `error_estimator.py`) + Bey (1995) conforming 3D Red-Green refinement (`amr_nvb.rs`, `amr_nvb_ref.py`) + neutral `.pos` export (`amr_protocol.py`); `SubdomainSchur3D` + `EliminationTreeSchur3D` (`iSAM2` dirty-subtree reanalysis) + `ORASDDMSolver3D` (`ddm_3d.py`); `LocalPatchSchur3D` (`pixel_schur_3d.py`) and `±15 µm` etch-robust topology optimization (`diff_pixel_schur.py`).
- **Scale & Cascade**: `GSMCascadeNetwork` (Redheffer star product + disk-backed `gsm_brick_cache.py`), `PartitionedChainSolver` (sparse-interface Schur condensation with single-block updates), and `PDSessionPool` (zero-copy `multiprocessing.shared_memory` persistent `spawn` pool with zero leaked OS segments).
- **Layout Bridge & Neutral Interchange**: Pure-stdlib hierarchical GDSII, SEMI P39 OASIS subset, and KiCad `.kicad_pcb` S-expr AST (`io/layout_importers.py`, `io/layout_ir.py`) wired directly into `rfauto-helm mesh-gen --layout-file` and `solve-geom --layout-file`, exporting Touchstone `.sNp`, `gradients.json`, `poynting_audit.json`, `hb_receipt.json`, ParaView `.vtk`, opt-in passive SPICE `.subckt`, Zero-CDN HTML reports, and SHA-256 verified `.rfpack.zip` (`manifest.schema_version = "1.0"`, 16 authentic v1/v2 payloads).

## Progressive Portable Hardware Stack
- **Default CPU Core**: Python 3.11+ + Rust (`PyO3` + `rayon` + `faer`), runtime ISA dispatch (`AVX-512` / `AVX2+FMA` / `NEON` / scalar), zero external MKL or OpenMP required.
- **CPU Pro (`[cpu-mkl]`)**: Runtime `ctypes`/`libloading` probe for Intel oneMKL `pardiso_64` (`i64`, `mtype=6` complex-symmetric upper CSR + native `iparm[35]` Schur export, `mtype=13` unsymmetric with strict non-conjugate `iparm[11]=2`, Out-of-Core `iparm[59]=2`, thread-safe double-checked probe lock) with automatic pure-Rust `faer` fallback.
- **GPU Optional (`[gpu]`)**: Lazy `nvmath-python >= 1.1` / `cuDSS 1.0` (`ozaki2_fp64_emulation`, `hybrid_memory_mode`, `matching_algorithm`, `CuDSSSymbolicPool`, strict Fortran col-major RHS) and AMD ROCm cached CSR/factor reuse (`rocm_backend.py`); Rust `SparseDirectBackend` keeps `strumpack_rocm` (AMD RX 9070 XT ROCm-HIP target) and `cudss` as clean interface-only declarations with zero CPU-as-GPU fakes until benchmarked on target GPU hardware.

## Family Integration (Zero Hard Coupling)
- Exports pre-instantiated singleton `rfauto_helm.plugin:rfauto_helm_solver` under entry-point group `rfauto.solvers`.
- Returns duck-typed `SParamData` / `SolveReceipt` matching `rfauto` and `rfauto-contract` field semantics, including `#314` `measured_mask` and `v3.0` `AccuracyCertificate`.
