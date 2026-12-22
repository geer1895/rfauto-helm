# `rfauto-helm` Technical Overview

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-light.svg" />
    <img alt="rfauto-helm internal architecture" src="../assets/helm-architecture-light.svg" width="100%" />
  </picture>
</p>

This document gives engineers and reviewers a concise, high-level map of **how `rfauto-helm` accelerates frequency-domain electromagnetic (EM) sweeps without sacrificing physical accuracy**. For full derivations, see [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md); for validation methodology and honest limitations, see [`FIDELITY.md`](FIDELITY.md).

---

## 1. Why Frequency Sweeps Are Slow — and the Core Idea

Direct full-wave frequency-domain solvers normally factorize a large, complex, indefinite sparse matrix $A(f_i)$ at every single frequency $f_i$ (e.g. 101–401 points). Factorizations dominate wall-clock time.

`rfauto-helm` exploits the fact that physical Maxwell/Helmholtz operators vary smoothly as **semi-affine sums** $A(f) = \sum_q c_q(f) A_q$:

1. It factorizes **only a small subset of anchor frequencies** (~5–15% of the grid), equilibrating each matrix ($D_r A D_c$) for numerical stability.
2. At each anchor, it captures **Hermite order-1/2 derivative snapshots** (reusing the same factorization with zero extra LU cost) and appends them to an orthonormal reduced basis.
3. Most remaining frequencies are certified and evaluated in reduced space—never triggering another sparse LU factorization.

## 2. Two Mathematical Rules That Keep High-Q Accuracy Honest

- **Non-conjugate bilinear inner product ($A^T = A \neq A^H$)**: Lossy and PML-terminated reciprocal Maxwell systems are complex-symmetric rather than Hermitian. Mixing Hermitian conjugation into port reactions or adjoints silently breaks accuracy. All variational gates, port projections, and reciprocal adjoints strictly use `bilin_dot(u, v)` ($\sum_i u_i v_i$, zero conjugation), while Krylov orthogonalization keeps standard Hermitian norms. Non-reciprocal media (e.g. magnetized ferrites) automatically switch to an explicit transposed adjoint solve.
- **Roussopoulos dual-absolute gate (zero-division safe)**: Relative errors blow up near high-Q transmission zeros where $|S_{21}| \approx 0$. A frequency is accepted ("variational skip") **only** when both conditions hold simultaneously:
  1. Absolute variational bound: $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$ (default `1e-3`, corresponding to `-60 dB` complex error);
  2. Global residual fuse: $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$ (default `2e-2`), preventing orthogonal-cancellation blind spots.

## 3. Recycled Krylov Refinement & Deterministic Fuse

When a frequency misses the dual-absolute gate (typically near a sharp resonance), it enters recycled **`Block-GCRO-DR`** in `complex128` outer residual arithmetic (optionally reusing `complex64` anchor factors internally with automatic fallback to `complex128` if 3 IR steps miss tolerance). Basis orthogonalization follows a three-tier pipeline: **`CholeskyQR2` → `Shifted CholeskyQR3` → Householder QR**. A deterministic **Roofline fuse** tracks convergence rate $\rho_t$ and aborts slow iterations before they exceed the cost of a fresh anchor factorization.

## 4. Portable Rust Core (`helm_core`, Zero OpenMP)

All performance-critical CPU primitives live in clean-room Rust (`PyO3` + `rayon` + `faer`) with **zero C/C++ OpenMP** (eliminating `libiomp5md.dll` conflicts on Windows) and **zero `-C target-cpu=native`** (portable across Intel, AMD, ARM64, and Apple Silicon):

- **Kirby-Logg reference-tensor contraction & `rayon` Rust offloading (`v1.1.0–v2.0.0-rc.1`)**: L1-resident reference tensors `T_mass` (`6×210`) and `T_curl` (`6×105`, exploiting zero curl on the 6 gradient-edge basis functions) contract against 6 per-element metric scalars with inter-element SIMD packing (runtime AVX-512/AVX2+FMA/NEON dispatch), delivering **59.2×** speedup vs the Python 36-pt Duffy reference (`<= 1e-13` parity), paired with analytic 6-scalar 3D `p=2` shape derivatives, single-pass fused SymCSR dual-gate kernels (`simd_kernels.rs`), `rayon`-parallel Rust offloading for 3D surface mass, 2D waveport modal RHS (**57.2×**, `2.81e-16`), 7-pt Dunavant Huygens current extraction (**168.2×**, `1.77e-15`), 4-pt Keast electric EPR (**3,103.5×**, `3.04e-16`), **11-pt Keast curved isoparametric `p=2` volume & surface mass (`curved_p2.rs`, `21.3×`, `155.0×` cylindrical cavity `TM010` error reduction)**, **arbitrary `tagged_mesh` `E-phi` `C_eps` (`ephi_asm.rs`)**, **`P1` Robin thermal convection (`thermal_cpu.rs`)**, **GIL-free `rayon`-parallel ORAS subdomain solves (`OrasSubdomainPool`) & complex128 symmetric Gauss-Seidel smoothing (`oras_ddm.rs`)**, **full-vector Wilton (1984)/Duffy singular RWG EFIE/MFIE + `rayon` geometric octree ACA/$\mathcal{H}^2$-matrix (`febi_aca.rs`, `8.82e-16` / `3.18e-16` vs FP64 golden ref, exact complex symmetry `<= 4.53e-16`)**, and **GIL-free Rust `rayon` hierarchical `p=3` 44-DOF static condensation (`nedelec_p3.rs`, `11.6×`, `6.61e-16` parity, paired with conformal `hp` `p=1/2/3` & 2D `p=3` waveport `27.6×` accuracy gain vs `p=2`)**.
- **Autonomous clean-room RF mesher (`rf_mesher.rs`, zero GPL) & Differentiable SDF/CSG (`sdf_csg.py`)**: combines pure-Rust `spade` 2D Constrained Delaunay Triangulation + Ruppert quality refinement (`MIT OR Apache-2.0`, Shewchuk exact predicates) with Dompierre (1999) conforming prism-to-3-tet extrusion for arbitrary 45°/mitered `TracePoly`, `CircularAntipad`, true `>=12`-sided cylindrical `ViaCyl` metal walls, and `17–35 µm` thin copper, alongside parity-alternating mirror-symmetric boxes, CFD butterfly O-Grid coax/vias, 3D open-airbox/FE-BI rectangular patch antennas (`rfauto-helm mesh-gen` / `solve-geom`), and **7 differentiable implicit SDF/CSG 3D primitives + smooth Booleans/fillet/chamfer (`sdf_csg.py`, `mesh_sdf_csg_domain`, `param_deriv` `5.66e-13` vs FD, `n_inverted=0`)**. Arbitrary complex 3D STEP CAD remains external via Gmsh v4.1 `.msh`.
- **Algebraically gated PEC/PMC mirror symmetry folding**: splits 1/2/3-plane symmetric geometries into decoupled even/odd sub-problems even when port excitations are asymmetric.
- **Runtime backend, GPU production closure & Ozaki-II FP64 auto-router**: automatically selects `cuDSS` (optional GPU, real option passthrough for `ozaki2_fp64_emulation` / `hybrid_memory_mode` / `matching_algorithm` + persistent `CuDSSSymbolicPool`) → `ROCm` (cached GPU CSR topology & factor reuse) → `MKL PARDISO` (optional CPU Pro) → pure-Rust `faer_sparse` → `SciPy SuperLU`, plus Warp `p=2` Kirby-Logg `STRICT` SoA GPU assembly + CUDA Graph (`1.82e-15` CPU fallback), while explicitly red-carding lossy FP8/INT8 LU, Gauss 3M in outer FP64/high-Q, and laser-omega/AlphaEvolve 48-mult in sparse FEM loops.

## 5. Exact Harmonic ALE Adjoint, ACA FE-BI & Plugin Split

- **Harmonic PDE ALE & exact `p=2` shape adjoint (`harmonic_ale.py`, `geometric_adjoint.py`)**: inverse-volume-stiffened discrete Laplacian `L_harm u = 0` generates smooth linear morph modes `V_k = dv/dtheta_k` guarded by Rust ALE-CBF (`min_det_ratio >= 0.25`) and Iron Rule 8 canonical pullback invariance, reusing invariant CSR/CSC symbolic LU across geometry steps (`symbolic_reuses > 0`) and evaluating `dS/dtheta = -Y^T (dA/dtheta) X` via analytic 6-scalar Rust derivatives (`1.57e-8` rel err vs centered FD on lossy iris cavities). Unsupported cases are reported honestly (never faking `dS/df` as parameter sensitivity).
- **Full-vector RWG FE-BI ACA/$\mathcal{H}^2$ & `±15 µm` etch-robust topology (`febi_aca.rs`, `febi_aca.py`, `diff_pixel_schur.py`)**: coupled full-vector RWG/Nédélec EFIE/CFIE (`bc_kind="febi"`) cuts 10 GHz 3D patch antenna air-box tets by `63.4%` and total free DOFs by `56.9%` (`60,706 -> 26,174`, `2.38×` ACA compression, `f0=9.400 GHz`, `min|S11|=-22.80 dB`, `D0=6.36 dBi @ 0°`); 3-field erosion-dilation (`±15 µm`) minimax topology optimization with CBF MFS/DRC hard guards achieves `9.61e-7` exact non-conjugate adjoint accuracy and passes all 3 fabrication corners simultaneously (`DRC=True`, strict passivity).
- **33-plugin architecture & scalable sparse solvers (`v1.3.0–v2.0.0-rc.1`)**: **6 universal optimizations default ON** (lossless or fallback-guarded for every device), while **27 specialized domain accelerators remain strictly OFF by default** (`rfauto-helm plugins --json`), including Bey (1995) conforming 3D Red-Green AMR, Rust `rayon` `p=3` static condensation + conformal `hp` (`p=1/2/3`) + 2D `p=3` waveport, Rust 11-pt Keast curved 10-node tets (`curved_geometry=True`), sparse implicit Krylov-CORK & contour-integral FEAST (`100k` DOFs in `< 0.5 s`, `< 1e-6` accuracy on $f_0$ & $Q_u$), true `p=2` hierarchical Hiptmair-Xu AMS + pure-algebraic aggregation AMG wired into `block_gcro_dr_solve` (`preconditioner="ams_p2"`), genuine two-channel 2nd-order Robin ORAS-DDM + GenEO coarse space (`324.8k` DOFs in `9.15 s` at `3.56 GB` peak RSS), `iSAM2` dirty-subtree elimination-tree reanalysis (`24.3×` local update, `4.66e-15` parity), deterministic `rf_mesher.rs` GSM brick cache + disk-persistent `RadixOperatorTree`, iterative `ParametricMorphSession`, arbitrary `tagged_mesh` `E-phi` + AL-Schur, 2-way EM-Thermal-ALE (`thermal_drift.json`), persistent zero-leak `PDSessionPool` (`297.6×`), coupled full-vector RWG FE-BI (`bc_kind="febi"`), differentiable SDF/CSG meshing, `±15 µm` etch-robust topology optimization, multi-port analytic conversion-matrix Harmonic Balance (`1.13e-10` Jacobian parity, zero FD), Grivet-Talocia Hamiltonian eigenvalue-perturbation + pure 2-terminal Foster RLGC `.subckt` synthesis (strictly opt-in SPICE export, never mutating `.sNp`), and experimental FP64-caged learned preconditioner / SPD anisotropic mesh metric (`DEFAULT_LEARNED_PRECOND_ENABLED = False`, honest red-card report in [`LEARNED_PRECOND_BENCHMARK.md`](LEARNED_PRECOND_BENCHMARK.md)).

## 6. Boundaries & Honesty

- Outputs are **raw physical S-parameters**—never silently altered with passivity or reciprocity enforcement.
- Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`) and respects `#314` `measured_mask` rules for partial port excitations; neutral `.rfpack.zip v2` bundles preserve `manifest.schema_version = "1.0"`.
- Release versioning aligns Python PEP 440 (`2.0.0rc1`) with Cargo SemVer (`2.0.0-rc.1`), verified via PEP 440 normalization in `rfauto-helm self-test --json`.
- `rfauto-helm` stays a **pure deterministic physics solver** (not an ML surrogate, no LLM runtime dependency, no GPL/AGPL code).
