# `rfauto-helm` Architecture (v1.0.0)

`rfauto-helm` is the **Compute & Physics Plane** of the RFAuto open-source ecosystem. It is 100% standalone (Apache-2.0, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL dependencies).

## Closed-Loop Acceleration Pipeline

```text
Geometry / Semi-Affine Components (A_q) + Hardware Auto-Router (`resolve_runtime_plan`)
  -> Rust helm_core (portable, zero OpenMP, zero target-cpu=native):
     Hilbert ordering, Gather-by-DOF zero-atomic p=1 & p=2 Nedelec assembly,
     ALE-CBF Jacobian barrier guard, Matrix-Free 2.5D PML / 3D Helmholtz stencils,
     rayon batch PEC/PMC parity folding (`fold_symmetric_csr_batch`),
     runtime-dispatched SIMD CGS2 & SymCSR upper-only SpMM
  -> Concurrent Parity Subspaces (ThreadPoolExecutor, deterministic merge)
  -> Symbolic Reuse Pool (`cuDSS 1.0` | `mkl_pardiso` | pure-Rust `faer_sparse` | `scipy`)
     with auto-precision (`complex128` zero-IR CPU medium / `complex64` IR large 3D & GPU)
  -> Hermite order-0/1/2 Derivative Snapshots + MLA Latent Incremental-QR Basis
  -> Batched GIL-Free Rust O(r^2) QR-Stabilized Roussopoulos Dual-Absolute Gate
     (non-conjugate `bilin_dot`; optional CountSketch SRHT prescreen with exact fallback)
  -> Recycled Block-GCRO-DR (outer complex128, Shifted CholeskyQR3, col Active-Set)
  -> Deterministic Rust Roofline Hysteresis FSM (`update_t_fact`)
  -> Raw Physical SParamData + SolveReceipt (#314 measured_mask) + Touchstone .sNp / HTML Report
```

## Multi-Query, Operators & Scale Layers
- **Optimization & Caching**: `APFSchurEngine` / `BroadbandAPFEngine` (`iparm[35]=1` bordered Schur + block-normalized AAA + zero-extra-solve pixel gradients), `ParametricSweepSession` (cross-round persistent pool + `RadixOperatorTree` algebraic operator cache + Resonance-Sink POD), and `BroadbandOptimizerBridge` (`L-BFGS-B` with Iron Rule 9 adaptive forcing tolerance & FSI early-kill screen).
- **Universal EM Operators (`rfauto_helm.fem.operators`)**: causal dispersion (`DjordjevicSarkar`, `Debye`, `Lorentz`, `Drude`), `LeontovichSIBC` (Hammerstad roughness), multi-mode 2D waveport de-embedding & lumped ports/RLC loads, `FloquetPeriodicOperator` (automatic oblique non-reciprocal switch), and `NTFF` / eigenmode `Q_u` / power-loss density.
- **RF Device Testbeds (`rfauto_helm.fem.devices`)**: `waveguide_3d` (`p=1/p=2`), `combline_cavity`, `microstrip_filter`, `package_via_diff`, `ferrite_circulator`, and `patch_array_fss`.
- **Pluggable Universal vs Specialized Architecture (`plugins_registry.py`)**: `6` universal optimizations (`fast_sparse_waveport`, `multimode_bordered_waveport`, `p2_mirror_symmetry_folding`, `rust_p2_topology_axpby`, `guarded_fp32_anchor_auto`, `p2_hierarchical_self_audit`) default ON; `27` device/workflow-specific accelerators (including `v2.0–v2.3` modules plus `v3.0` opt-in `static_condensed_p3_fem`, `curved_isoparametric_tet`, `subcell_anisotropic_smoothing`, `oras_robin_ddm_3d`, `blr_interface_precond`, `febi_radiation_truncation`, `epr_loss_analysis`, `nitsche_nonconforming_stitch`, `nonlinear_dispersive_eigen`, `broadband_ephi_p2_gauge`) default strictly OFF and are surfaced via `recommend_plugins()` and `rfauto-helm plugins --json`.
- **v3.0.0 Accuracy, AMR, Signoff & Integration Modules**: `fem/materials.py` (`DjordjevicSarkarMaterial`, `MultiPoleDebyeMaterial`, `CausalHurayConductor`, `build_eim_affine_decomposition`), `crates/helm_core/src/amr_nvb.rs` + `fem/amr_nvb_ref.py` (clean-room Bey 1995 conforming 3D Red-Green refinement), `crates/helm_core/src/surface_asm.rs` (fused 7-pt Dunavant 2D port assembly), `mkl_local_threads` governance (`mkl_bridge.rs`), `signoff/rf_signoff.py` (TRL, Open-Short, mixed-mode, Kramers-Kronig Hilbert audit), and frozen `AccuracyCertificate` (`spi.py`, `schema_version: "3.0"`) plus CLI `audit-snp` and `benchmark --manifest`.
- **v2.1–v2.3 Universal & Opt-In Modules**: Rust `crates/helm_core/src/topology_p2.rs` (`extract_tet_p2_dofs_rs`, `lookup_tri_owners_rs`, `slice_csr_submatrix_rs`, `axpby_csr_complex128_soa`), `fem/symmetry_p2.py` (exact `S_3` face transforms + hard `S_m^T A_q S_m == A_q` gate + dual-vector port matching), `fem/hybrid_p_fem.py`, `fem/multiaxis_ale.py`, `fem/floquet_dispersion_3d.py`, `solver/ams_precond.py`, `solver/gsm_brick_cache.py`, `solver/tolerance_yield.py`, `io/layout_importers.py` (GDSII & KiCad `.kicad_pcb`), and Zero-CDN Canvas 3D hotspot explorer in `report_html.py`.
- **Extended Domain Modules (Opt-In)**: `fem/devices_advanced.py` (Mushroom metamaterial BPF & SIW cavity), `solver/diff_pixel_schur.py` (zero-3D-solve pixel adjoint gradients), `fem/low_freq_ephi.py` (mixed `E-phi` DC/kHz stability), `sipi/macromodel_tdr.py` (real-pair Vector Fitting + TDR/Eye), `active/circuit_cosim.py` (Schur internal ports, Bosma NF, Rollett `K/mu`, Harmonic Balance Load-Pull), `radiation/huygens_ntff_3d.py` (3D Huygens NTFF + array active scan `S`), `thermal_cpu.rs` + `multiphysics/electro_thermal.py` (same-mesh Rust `P1` thermal + `ALE-CBF`), `solver/speculative_screener.py`, and `io/layout_ir.py`.
- **Error Estimation, External AMR & 3D Decomposition**: Rust `rayon`-parallel `H(curl)` jump estimator (`error_est.rs`, `error_estimator.py`) with wavelength guardrail and monotonic neutral `.pos` export (`amr_protocol.py`); `SubdomainSchur3D` (`ddm_3d.py`) for exact algebraic domain decomposition with single-subdomain updates; `LocalPatchSchur3D` (`pixel_schur_3d.py`) for exact 3D binary pixel reconfiguration.
- **Scale & Cascade**: `GSMCascadeNetwork` (Redheffer star product + Tile Instancing), `PartitionedChainSolver` (sparse-interface Schur condensation with single-block updates), and `PDSessionPool` (zero-copy `multiprocessing.shared_memory` Eval-Node pool with Windows-safe `spawn` teardown).

## Progressive Portable Hardware Stack
- **Default CPU Core**: Python 3.11+ + Rust (`PyO3` + `rayon` + `faer`), runtime ISA dispatch (`AVX-512` / `AVX2+FMA` / `NEON` / scalar), zero external MKL or OpenMP required.
- **CPU Pro (`[cpu-mkl]`)**: Runtime `ctypes`/`libloading` probe for Intel oneMKL PARDISO (`mtype=6` complex-symmetric upper CSR, `mtype=13` unsymmetric with strict non-conjugate `iparm[11]=2`, thread-safe double-checked probe lock).
- **GPU Optional (`[gpu]`)**: Lazy NVIDIA Warp (`STRICT` mode line 1, split real/imag SoA, zero FP64 atomics), `nvmath-python >= 1.1` / `cuDSS 1.0` (strict Fortran col-major RHS, symmetric equilibration, residual spot-check), and AMD ROCm probe contract (`rocm_backend.py`).

## Family Integration (Zero Hard Coupling)
- Exports pre-instantiated singleton `rfauto_helm.plugin:rfauto_helm_solver` under entry-point group `rfauto.solvers`.
- Returns duck-typed `SParamData` / `SolveReceipt` matching `rfauto` and `rfauto-contract` field semantics, including `#314` `measured_mask`.
