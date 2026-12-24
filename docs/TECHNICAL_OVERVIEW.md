# `rfauto-helm` Technical Overview

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-light.svg" />
    <img alt="rfauto-helm internal architecture" src="../assets/helm-architecture-light.svg" width="100%" />
  </picture>
</p>

This document gives engineers and reviewers a concise, high-level map of **how `rfauto-helm` (`v1.7.0`) accelerates frequency-domain electromagnetic (EM) sweeps without sacrificing physical accuracy**. For full derivations, see [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md); for cross-solver validation and honest limitations, see [`FIDELITY.md`](FIDELITY.md).

---

## 1. Why Frequency Sweeps Are Slow — and the Core Idea

Direct full-wave frequency-domain solvers normally factorize a large, complex, indefinite sparse matrix $A(f_i)$ at every single frequency $f_i$ (e.g. 101–401 points). Factorizations dominate wall-clock time.

`rfauto-helm` exploits the fact that physical Maxwell/Helmholtz operators vary smoothly as **semi-affine sums** $A(f) = \sum_q c_q(f) A_q$:

1. It factorizes **only a small subset of anchor frequencies** (~5–15% of the grid), equilibrating each matrix ($D_r A D_c$) for numerical stability.
2. At each anchor, it captures **Hermite order-1/2 derivative snapshots** (reusing the same factorization with zero extra LU cost) and appends them to an orthonormal reduced basis.
3. Most remaining frequencies are certified and evaluated in reduced space—never triggering another sparse LU factorization.

## 2. Two Mathematical Rules That Keep High-Q Accuracy Honest

- **Non-conjugate bilinear inner product ($A^T = A \neq A^H$)**: Lossy and PML-terminated reciprocal Maxwell systems are complex-symmetric rather than Hermitian. Mixing Hermitian conjugation into port reactions or adjoints silently breaks accuracy. All variational gates, port projections, and reciprocal adjoints strictly use `bilin_dot(u, v)` ($\sum_i u_i v_i$, zero conjugation), while Krylov orthogonalization keeps standard Hermitian norms. Non-reciprocal media (detected unconditionally via $\|A - A^T\|_F / \|A\|_F > 10^{-12}$) automatically switch to an explicit transposed adjoint solve $A^T Y = C$.
- **Roussopoulos dual-absolute gate (zero-division safe)**: Relative errors blow up near high-Q transmission zeros where $|S_{21}| \approx 0$. A frequency is accepted ("variational skip") **only** when both conditions hold simultaneously:
  1. Absolute variational bound: $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$ (default `1e-3`, corresponding to `-60 dB` complex error);
  2. Global residual fuse: $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$ (default `2e-2`), preventing orthogonal-cancellation blind spots.

## 3. Recycled Krylov Refinement & Deterministic Fuse

When a frequency misses the dual-absolute gate (typically near a sharp resonance), it enters recycled **`Block-GCRO-DR`** in `complex128` outer residual arithmetic (optionally reusing `complex64` anchor factors internally with automatic fallback to `complex128` if 3 IR steps miss tolerance). Basis orthogonalization follows a three-tier pipeline: **`CholeskyQR2` → `Shifted CholeskyQR3` → Householder QR**. A deterministic **Roofline fuse** tracks convergence rate $\rho_t$ and aborts slow iterations before they exceed the cost of a fresh anchor factorization.

## 4. Portable Rust Core (`helm_core`, Zero OpenMP)

All performance-critical CPU primitives live in clean-room Rust (`PyO3` + `rayon` + `faer`, 28 `.rs` modules, 60 PyO3 exports, zero unused Python exports) with **zero C/C++ OpenMP** (eliminating `libiomp5md.dll` conflicts on Windows) and **zero `-C target-cpu=native`** (portable across Intel, AMD, ARM64, and Apple Silicon):

- **Board-level 2.5D triangular prism FEM, dual-sided GSTC, Ruiz `c32`/`c64` GMRES-IR & Schur hotbox (`prism_2p5d.rs`, `gstc_thin_copper.rs`, `csc_ruiz.rs`, `schur_hotbox.rs`)**: cross-layer 2D Snap-Rounding (`2 µm` tolerance, `q=1.8` copper grading, `spade 2.15` CDT `min_angle >= 22°`) extruded into conforming `(p_xy=2, p_z=1)`/`(p_xy=2, p_z=2)` prisms with exact slit-manifold discrete de Rham (`2.19e-16`), cancellation-free `1e-3 Hz..100 GHz` odd/even GSTC thin copper + causal asymmetric Huray roughness (`1.99e-14` switch continuity), bit-exact complex-symmetric upper CSC (`||A - A^T||_inf == 0.0`), symmetric `l_inf` Ruiz equilibration + `c32`/`c64` GMRES-IR (`1` step, `3.13e-25` on `cond = 1.06e22`), Woodbury (`k <= 300`, `1.43e-14`) & `mkl_pardiso_iparm35`/`faer_sparse_schur` hotbox (`<= 3.71e-14`), and zero-extra-solve buffer-ring reciprocal gradients (`3.65e-8` vs 5-pt FD).

- **Kirby-Logg reference-tensor `p=2` contraction (`assembly_p2.rs`, `curved_p2.rs`, `surface_asm.rs`)**: L1-resident reference tensors (`T_mass` `6×210`, `T_curl` `6×105`, plus full 9-scalar non-reciprocal/bianisotropic complex $3\times 3$ tensors at `<= 5.43e-16`) contract against per-element metric scalars with inter-element runtime SIMD dispatch (AVX-512/AVX2+FMA/NEON), delivering **59.2×** speedup vs the Python 36-pt Duffy reference (`<= 1e-13` parity), paired with analytic 6-scalar 3D `p=2` shape derivatives, 11-pt Keast 10-node curved isoparametric tets (`21.3×`, `155.0×` cylindrical `TM010` error drop), and `rayon` offloading for 3D surface mass, 2D waveport modal RHS (**57.2×**), 7-pt Dunavant Huygens extraction (**168.2×**), and 4-pt Keast EPR (**3,103.5×**).
- **Autonomous clean-room RF mesher (`rf_mesher.rs`) & pure-stdlib layout importers (`io/layout_importers.py`)**: combines `spade = "2.15"` (`MIT OR Apache-2.0`) 2D CDT + Ruppert refinement with Dompierre (1999) conforming prism-to-3-tet extrusion (`17–35 µm` thin copper, 45°/mitered `TracePoly`, `CircularAntipad`, 16-sided cylindrical `ViaCyl`), parity-alternating mirror-symmetric waveguides/irises, CFD butterfly O-Grid coax/vias, and 3D rectangular microstrip patch antennas + Huygens box. Hierarchical GDSII, SEMI P39 OASIS subset, and depth-guarded KiCad `.kicad_pcb` files wire directly into `rfauto-helm mesh-gen --layout-file` and `solve-geom --layout-file`. Arbitrary complex 3D STEP/IGES CAD remains external via Gmsh v4.1 `.msh` (`rfauto-helm solve-mesh`).
- **Scalable sparse & boundary-integral kernels (`mkl_bridge.rs`, `oras_ddm.rs`, `febi_aca.rs`, `ephi_asm.rs`, `amr_nvb.rs`, `thermal_cpu.rs`)**: dynamic 64-bit `pardiso_64` (`i64`) + Out-of-Core (`iparm[59]=2`) with automatic pure-Rust `faer` fallback (`<= 5.70e-16`), GIL-free `rayon` two-channel 2nd-order Robin ORAS-DDM + GenEO (`324.8k` DOFs in `9.15 s` at `3.56 GB` peak RSS), Wilton (1984)/Duffy full-vector RWG FE-BI + octree ACA/$\mathcal{H}^2$ (`-63.4%` patch air-box tets / `-56.9%` DOFs), arbitrary `tagged_mesh` low-frequency `E-phi` + AL-Schur (`1 Hz–1 GHz`), Bey (1995) conforming 3D Red-Green AMR, and `P1` thermal conduction + Robin convection.
- **Algebraically gated PEC/PMC mirror symmetry folding (`symmetry.rs`, `symmetry_p2.py`)**: splits 1/2/3-plane symmetric geometries into decoupled even/odd sub-problems even when port excitations are asymmetric (`S_m^T A_q S_m == A_q` gated to `<= 1e-10`).
- **Runtime backend auto-router**: automatically selects `cuDSS` (optional GPU, real option passthrough for `ozaki2_fp64_emulation` / `hybrid_memory_mode` / `matching_algorithm` + `CuDSSSymbolicPool`) → `ROCm` (cached GPU CSR topology & factor reuse) → `MKL PARDISO` (optional `[cpu-mkl]`) → pure-Rust `faer_sparse` → `SciPy SuperLU`, while explicitly red-carding lossy FP8/INT8 LU, Gauss 3M in outer FP64/high-Q, and laser-omega/AlphaEvolve 48-mult in sparse FEM loops.

## 5. Exact Harmonic ALE Adjoint, Board-Level DC-Krylov, Unified Sweep Hub & 26-Plugin Split

- **Board-level DC/Gram/Loewner Krylov, convergence acceleration (`v1.7.0`), online Complex Poynting audit & opt-in passive SPICE ROM (`prism_board_solver.py`, `affine_rational_krylov.py`, `error_estimator.py`, `poynting_audit.py`, `passive_spice_rom.py`)**: exposed via `rfauto-helm solve-board`, `solve-geom --cascadic-dwr`, `mesh-gen --use-voronoi-lfs`, and MCP `helm_solve_board`. Combines pure-Rust dual-Voronoi LFS Step-0 sizing (`0.283 ms`), scalar Laplace `|grad phi|^2` prior (`3.92 ms`), cascadic `p=1→p=2` Reciprocal DWR + Rust NVB (`extra_adjoint_lu_count = 0`, `2.47×` vs uniform fine `p=2`), exact `r×r` Gram/QR full-order residual (`20.69×` vs SpMM, `2.87e-12`) + Loewner/passivity-breach anchor selection + fixed-topology `prefix_v_real` reuse, zero-extra-solve reciprocal adjoint region sensitivity attribution (`5.60e-14` sum err, `3.64e-8` vs 5-pt FD), complex-frequency artificial damping homotopy (`alpha → 0.0` + real-axis Poynting signoff), 2.5D DRC + Rust ALE-CBF barrier guard, `±15 µm` 3-corner etch Minimax on `3` independent meshes (`corner_manifest.json`), `solver_hints.json` + wide-window FSI early-kill, online Complex Poynting audit (`7.17e-15`), and strictly opt-in half-size Hamiltonian certified passive `G-C` SPICE `.subckt` export (never mutates `.sNp`).
- **Harmonic PDE ALE & exact `p=2` shape adjoint (`harmonic_ale.py`, `geometric_adjoint.py`)**: inverse-volume-stiffened discrete Laplacian `L_harm u = 0` generates smooth linear morph modes `V_k = dv/dtheta_k` guarded by Rust ALE-CBF (`min_det_ratio >= 0.25`) and Iron Rule 8 canonical pullback invariance, reusing invariant CSR/CSC symbolic LU across geometry steps (`symbolic_reuses > 0`) and evaluating `dS/dtheta = -Y^T (dA/dtheta) X` via analytic 6-scalar Rust derivatives (`1.57e-8` rel err vs centered FD on lossy iris cavities). Unsupported cases are reported honestly (never faking `dS/df` as parameter sensitivity).
- **Wired causal dispersion & conductor roughness (`fem/materials.py`, `fem/operators/dispersive.py`)**: `Djordjevic-Sarkar`, `Debye`, `Lorentz`, `Drude`, `CausalHurayConductor`, and the 64-layer Positive-Real Gold-Helmreich `GradientRoughnessConductor` wire directly into semi-affine 3D assembly with strict `validate_material_passivity_causality` auditing.
- **26-plugin architecture & 6-method `sweep_engine.py`**: **6 universal optimizations default ON** (lossless or fallback-guarded for every device), while **20 specialized domain accelerators remain strictly OFF by default** (`rfauto-helm plugins --json`, lazily loaded via `load_plugin()`), spanning the `v1.6.0` board-level 2.5D prism solver & DC-anchored affine rational Krylov ROM alongside conforming 3D Red-Green AMR, curved 10-node isoparametric `p=2` tets, conformal hybrid `p=1/p=2` slicing, sparse CORK/FEAST (`100k` DOFs in `< 0.5 s`), `p=2` hierarchical Hiptmair-Xu AMS + algebraic AMG, two-channel Robin ORAS-DDM + GenEO, `iSAM2` dirty-subtree elimination trees (`24.3×`), GSM brick cache + `RadixOperatorTree`, `±15 µm` etch-robust pixel Schur topology optimization (`9.61e-7` adjoint), low-frequency `E-phi` + AL-Schur, coupled full-vector RWG FE-BI (`bc_kind="febi"`), 3D Huygens NTFF + EPR loss breakdown, 2-way EM-Thermal-ALE, and clean-room GDSII/OASIS/KiCad layout bridging.

## 6. Boundaries & Honesty

- Outputs are **raw physical S-parameters**—never silently altered with passivity or reciprocity enforcement (passive SPICE `.subckt` export is strictly opt-in and never modifies `.sNp`).
- Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`) and respects `#314` `measured_mask` rules for partial port excitations; neutral `.rfpack.zip` bundles preserve `manifest.schema_version = "1.0"` across 15 authentic v1/v2 payloads (nominal Touchstone + 14 optional JSON keys including `poynting_audit.json`).
- Release versioning aligns Python (`1.7.0`) and Cargo (`1.7.0`) identically, verified automatically in `rfauto-helm self-test --json`.
- `rfauto-helm` stays a **pure deterministic physics solver** (not an ML surrogate, no LLM runtime dependency, no GPL/AGPL code, zero dead islands, and `strumpack_rocm`/`cudss` kept strictly interface-only until tested on real target GPU hardware).
