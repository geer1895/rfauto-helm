# `rfauto-helm` Architecture (v2.17.0 local)

`rfauto-helm` is the **Compute & Physics Plane** of the RFAuto open-source ecosystem. It is 100% standalone (Apache-2.0, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL dependencies, zero dead islands).

## Closed-Loop Acceleration Pipeline

```text
Geometry / Layout (GDSII/OASIS/KiCad/IPC-2581/Gerber+Excellon/DXF/Gmsh) / Semi-Affine Components (A_q)
  -> Rust helm_core (77 active PyO3 exports: 70 fn + 7 class, portable, zero OpenMP, zero target-cpu=native):
     Hilbert ordering, Gather-by-DOF map (zero FP64 atomics),
     Kirby-Logg L1 reference-tensor p=2 assembly (6-scalar symmetric & 9-scalar non-reciprocal/bianisotropic),
     positive-weight 24-pt order-6 curved tet10 assembly & 12-pt Dunavant degree-6 curved surface mass,
     rf_mesher (spade 2D CDT + Voronoi LFS Step-0 sizing + Ruppert + Dompierre thin-copper + O-Grid coax + patch antenna),
     delaunay_3d (parallel 3D Delaunay/CDT-3D with active-set smoothing & O(N) voxel audit),
     prism_2p5d + gstc_thin_copper + csc_ruiz + schur_hotbox (Snap-Rounding 2D CDT, conforming
     board prisms, dual-sided GSTC thin copper + Huray roughness, upper-CSC Ruiz equilibration +
     c32/c64 GMRES-IR, slot-releasing MKL/faer pool, zero-extra-solve reciprocal gradient),
     surface_asm (3D surface mass, 2D waveport RHS, 7-pt Dunavant Huygens, 4-pt Keast EPR),
     febi_aca (Wilton/Duffy full-vector RWG EFIE/MFIE + rayon octree ACA, H2 gated to >=8000 edges),
     ALE-CBF Jacobian barrier guard, conforming 3D NVB refinement (amr_nvb),
     rayon batch PEC/PMC parity folding (`fold_symmetric_csr_batch`),
     runtime-dispatched SIMD CGS2, Tree-Cotree / discrete cohomology beta_1 cuts (compute_tree_cotree_gauge_rs),
     hb_kernel (multi-port 1-tone/2-tone Piecewise Harmonic Balance, Shockley diode & Angelov HEMT,
     OSDI v0.3/v0.4 dynamic loading, electro-thermal Foster/Cauer coupling, 4-stage overdrive continuation)
  -> Concurrent Parity Subspaces (ThreadPoolExecutor, deterministic merge; single-thread under --deterministic)
  -> Symbolic Reuse Pool (`mkl_pardiso` i64/OOC with slot release | pure-Rust `faer_sparse` | optional `cuDSS 1.0` / `ROCm` probes)
     with auto-precision (`complex128` outer residual / guarded `complex64` anchor IR)
  -> Hermite order-0/1/2 Derivative Snapshots + MLA Latent Incremental-QR Basis
  -> Batched GIL-Free Rust O(r^2) QR-Stabilized Roussopoulos Dual-Absolute Gate (strictly non-conjugate `bilin_dot`)
  -> Recycled Block-GCRO-DR (outer complex128, Shifted CholeskyQR3, col Active-Set)
  -> Deterministic Rust Roofline Hysteresis FSM (`update_t_fact`)
  -> Raw Physical SParamData + SolveReceipt (#314 measured_mask, v3.0 AccuracyCertificate, optional poynting_audit.json)
     + .sNp / .rfpack.zip / opt-in passive SPICE .subckt / HTML Report
```

## Wired Capabilities & Plugin Registry (`plugins_registry.py`)
- **Exactly `19` genuinely wired plugins (`5` universal default-ON + `14` specialized opt-in)**:
  - Universal (`5`): `fast_sparse_waveport`, `multimode_bordered_waveport`, `p2_mirror_symmetry_folding`, `rust_p2_topology_axpby`, `guarded_fp32_anchor_auto`.
  - Specialized (`11`): `goal_oriented_dwr_amr`, `huray_conductor_loss`, `radiation_ntff_3d`, `layout_neutral_bridge`, `adaptive_hp_local`, `curved_isoparametric_tet`, `febi_radiation_truncation`, `nonlinear_dispersive_eigen`, `prism_2p5d_board_solver`, `affine_rational_krylov_rom`, `piecewise_harmonic_balance`.
- **Unified Sweep Dispatch (`solver/sweep_engine.py`)**: `febi` and `prism_krylov` dispatch via `SWEEP_DISPATCH_REGISTRY` with shared accounting & certificate generation; built-in/3D sweeps use `run_frequency_sweep`.
- **Multi-Pass AMR & Cascadic DWR (`fem/error_estimator.py`)**:
  - `run_cascadic_p1_to_p2_dwr()` (`solve-geom --cascadic-dwr`): `p=1` screening -> reciprocal DWR (zero extra LU when `A^T = A`) -> Rust NVB -> `p=2` signoff.
  - `run_adaptive_max_delta_s_3d()` (`solve-geom --max-delta-s --max-amr-passes`): multi-pass `H(curl)` face-jump estimator + Rust NVB refinement converging when `max|S^(k) - S^(k-1)| <= max_delta_s`.
- **FE-BI Radiation Truncation (`crates/helm_core/src/febi_aca.rs`, `python/rfauto_helm/radiation/febi_aca.py`)**: exact right-preconditioned Woodbury Anchor-Schur coupling with true unpreconditioned residual stopping (`rtol=1e-10`), `H2` nested compression gated to `n_edges >= 8000`, anchor slot pinning against `max_cached_freqs=2` LRU eviction, and anchor `lu_L(f_a)` right-preconditioned inner GMRES reuse within ±15% band.
- **3D `layout_ir` & Curved `tet10` (`io/layout_ir.py`, `fem/curved_tet_p2.py`, `fem/mesh_solver_3d.py`)**: supports arbitrary N-port layouts with `port_kind`, `orientation` (`vertical` | `horizontal`), `ref_y_m`, PSLG-constrained horizontal lumped ports with thick-copper subtraction, loud `ValueError` on unmatched ports or `lumped_rlc` elements, vectorized 24-pt order-6 Jacobian determinant barrier (`np.linalg.det` over `(N, 24, 3, 3)`), and true curved coax modal `Z0` Kurokawa renormalization (`port_renorm_enabled=(True, True)` when `z_ref_ohm != Z0`).
- **Materials & Passivity Audit (`fem/materials.py`)**: causal `DjordjevicSarkarMaterial`, `MultiPoleDebyeMaterial`, `CausalHurayConductor`, and `GradientRoughnessConductor`; read-only `validate_material_passivity_causality()` wired into 3D & 2.5D dispersive/roughness construction (raises `ValueError` on unphysical inputs, zero silent clamping).
- **MCP Server (`mcp_server.py`)**: `13` direct-callable deterministic tools (`helm_info`, `helm_recommend_plugins`, `helm_audit_snp`, `helm_solve_case`, `helm_solve_board`, `helm_solve_hb`, `helm_load_pull`, `helm_extract_poles_q`, `helm_export_rfpack`, `helm_mesh_gen`, `helm_solve_geom`, `helm_verify_cam_equiv`, `helm_deembed`) synchronized with CLI flags including `--deterministic`.
- **Cross-Platform Determinism (`backends/determinism.py`)**: `_dispatch_command` and MCP compute tools wrap execution in `deterministic_execution()`, locking BLAS/MKL/Accelerate/Rayon threads to `1` and using `BTreeMap`/`BTreeSet` in Rust reductions.

## Progressive Portable Hardware Stack
- **Default CPU Core**: Python 3.11+ + Rust (`PyO3` + `rayon` + `faer`), runtime ISA dispatch (`AVX-512` / `AVX2+FMA` / `NEON` / scalar), zero external MKL or OpenMP required.
- **CPU Pro (`[cpu-mkl]`)**: Runtime `ctypes`/`libloading` probe for Intel oneMKL `pardiso_64` (`i64`, `mtype=6` complex-symmetric upper CSR, `release_slot()` reuse, zero-copy FP64 IR, Out-of-Core `iparm[59]=2`) with automatic pure-Rust `faer` fallback.
- **GPU Optional (`[gpu]`)**: Real `nvmath.sparse.advanced.DirectSolver` wrapper (`backends/cudss_backend.py`), dynamic `libstrumpack` FFI (`backends/strumpack_backend.py`), and honest AMD ROCm probe (`backends/rocm_backend.py`) reporting `available: false` on CPU-only hosts (zero fake GPU pools or mocks).

## Family Integration (Zero Hard Coupling)
- Exports pre-instantiated singleton `rfauto_helm.plugin:rfauto_helm_solver` under entry-point group `rfauto.solvers`.
- Returns duck-typed `SParamData` / `SolveReceipt` matching `rfauto` and `rfauto-contract` field semantics, including `#314` `measured_mask` and `v3.0` `AccuracyCertificate`.
