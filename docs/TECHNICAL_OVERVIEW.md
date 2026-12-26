# `rfauto-helm`: A Clean-Room Frequency-Domain Maxwell Sweep, Electro-Thermal Harmonic Balance, and CAM-Equivalence Engine

**Version:** `2.3.0` · **License:** Apache-2.0 · **Stack:** Python 3.11+ & Portable Rust (`PyO3` / `rayon` / `faer`, zero OpenMP) · **Companion:** [简体中文版](TECHNICAL_OVERVIEW_zh.md)

## Abstract

`rfauto-helm` addresses the computational bottleneck of high-Q broadband electromagnetic (EM) simulation, nonlinear RF circuit-EM co-simulation, and post-layout fabrication signoff without commercial license lock-in or copyleft contamination. By exploiting semi-affine Maxwell operator structure, non-conjugate bilinear duality, multi-layer convergence acceleration (Hermite anchor reuse, Roussopoulos dual-absolute gating, recycled `Block-GCRO-DR`, Ruiz-equilibrated mixed-precision GMRES-IR, discrete cohomology `beta_1` cuts, Hiptmair-Xu AMS, Robin ORAS-DDM, cascadic `p=1->p=2` reciprocal DWR, and guarded Anderson-accelerated Harmonic Balance), and a portable 33-module Rust core (`74` PyO3 exports), `rfauto-helm` reduces sparse anchor factorizations to ~5–15% of the sweep grid while maintaining machine-tight complex S-parameter fidelity (`E_sweep <= 5.33e-10` on WR-90, `18.6x` same-mesh speedup; `44.8x` vs HFSS on WR-90 iris filter). This monograph summarizes the mathematical formulation, system pipeline, verified benchmarks, empirical lessons—including falsified acceleration paths we explicitly retired—and honest scope boundaries.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-light.svg" />
    <img alt="rfauto-helm internal architecture and acceleration pipeline" src="../assets/helm-architecture-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>Fig. 1. High-level architecture of <code>rfauto-helm</code> (v2.3.0), separating portable Rust numerical kernels, multi-layer convergence control, nonlinear OSDI Harmonic Balance, and neutral <code>.rfpack.zip</code> outputs.</em></p>

---

## 1. Problem Statement & Motivation

Full-wave frequency-domain finite-element solvers assemble and factorize a large, complex, indefinite sparse matrix $A(f)$ at every frequency sample $f_i$. Across a 101–401 point sweep—or hundreds of optimization evaluations—direct factorization dominates wall-clock time and peak memory. Three RF-specific pitfalls break naive numerical shortcuts:

1. **Complex symmetry, not Hermitian symmetry**: With lossy dielectrics, conductors, or PML boundaries, reciprocal Maxwell matrices satisfy $A^T = A \neq A^H$. Applying Hermitian conjugation inside variational gates or adjoint projections silently corrupts port sensitivities.
2. **Transmission zeros near high-Q poles**: Relative metrics such as $|\Delta S_{21}| / |S_{21}|$ diverge near stopband zeros, causing false rejections or unstable error estimators.
3. **Low-frequency breakdown & dirty industrial layouts**: Standard edge elements lose conditioning as $f \to 0$ (especially on multi-connected conductors), while real PCB exports introduce tiny slivers, non-same-net vias, and CAD-to-CAM parity drift.

---

## 2. System Architecture & Core Methods

`rfauto-helm` models the frequency-domain operator in semi-affine form, $A(f) = \sum_{q=1}^{Q} c_q(f) A_q$, and routes every task through a deterministic, zero-LLM pipeline (Fig. 2) with runtime backend dispatch (`cuDSS` -> `ROCm/STRUMPACK` -> `MKL PARDISO` -> pure-Rust `faer` -> `SciPy SuperLU`).

```mermaid
flowchart LR
  IN["CAD / Mesh / Layout (GDS, OASIS, KiCad, IPC-2581, Gerber)"] --> CLEAN["i_overlay nm Boolean & 3D Delaunay CDT-3D"]
  CLEAN --> ANC["Ruiz Equilibrated Anchors (5-15%) + Hermite + 0 Hz beta_1 DC"]
  ANC --> GATE["Roussopoulos Dual-Absolute Gate (bilin_dot)"]
  GATE -->|"pass"| OUT["Raw S-Params / Poynting / .rfpack.zip"]
  GATE -->|"miss"| GCRO["Block-GCRO-DR + CholeskyQR2/3 + Roofline Fuse"]
  GCRO --> OUT
  OUT --> POST["OSDI v0.3/0.4 HB, Smith Load-Pull, SPICE ROM & cam-equiv"]
```
<p align="center"><em>Fig. 2. End-to-end execution flow from raw geometry or dirty fabrication exports through semi-affine anchor reuse, non-conjugate variational gating, recycled Krylov refinement, and downstream nonlinear/CAM verification.</em></p>

### 2.1 Frequency-Sweep Acceleration & Subspace Recycling
- **Anchor selection & Hermite snapshots**: Only ~5–15% of sweep points undergo sparse LU factorization. Each factorization produces order-1/2 frequency derivatives $X'(\omega_k)$ via cheap back-substitution, populating an orthonormal reduced basis with zero extra LU cost.
- **Roussopoulos dual-absolute gate**: A frequency is skipped only when both the non-conjugate variational bound $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$ (default `1e-3`, `-60 dB`) and the global residual fuse $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$ (default `2e-2`) hold simultaneously. Non-reciprocal media ($\|A - A^T\|_F / \|A\|_F > 10^{-12}$) automatically solve the explicit transposed adjoint $A^T Y = C$.
- **Recycled `Block-GCRO-DR` & `V_real` affine rational Krylov**: Frequencies missing the gate enter recycled `Block-GCRO-DR` with `complex128` outer residuals, hard-capped restart/recycle dimensions (`m <= 40`, `k <= 16`), three-tier orthogonalization (`CholeskyQR2` -> `Shifted CholeskyQR3` -> Householder QR), and a deterministic Roofline fuse tracking $\rho_t = \|r_t\| / \|r_{t-1}\|$. For dispersive planar boards, `affine_rational_krylov.py` splits real/imaginary snapshots into a real orthogonal basis `V_real` anchored at `0 Hz`, certified by a streaming `~0 MB` `r x r` Gram residual certifier with `Loewner`/`stabAAA` narrow-peak anchor selection and a 5-frequency pre-flight probe guarding fixed-topology cross-step prefix reuse.

### 2.2 Conditioning, Preconditioning & Domain Decomposition
- **Ruiz equilibration & mixed-precision GMRES-IR (`csc_ruiz.rs`)**: Upper-triangular complex-symmetric CSC matrices undergo symmetric $l_\infty$ Ruiz scaling $D A D$. At $\ge 40\text{k}$ DOFs (`anchor_precision="auto"`), inner `c32` LU factors drive outer `complex128` GMRES iterative refinement with automatic fallback to `complex128` if 3 steps miss tolerance.
- **Low-frequency `E-phi` & discrete cohomology $\beta_1$ cuts (`ephi_asm.rs`)**: Pure-Rust PEC-anchored Union-Find spanning forest plus exact relative $H^1(K, K_{\text{PEC}})$ 1-cocycle extraction over $\mathbb{F}_p$ eliminates DC nullspace loops on multi-connected conductors (zero Gmsh/GPL).
- **Large-scale preconditioners & symmetry folding**: Non-conjugate Hiptmair-Xu AMS with pure-algebraic aggregation AMG (`ams_precond.py`), GIL-free `rayon` two-channel 2nd-order Robin ORAS-DDM with GenEO coarse deflation (`oras_ddm.rs`), BLR interface compression, and algebraically gated 1/2/3-plane PEC/PMC odd/even folding (`S_m^T A_q S_m == A_q` to `<= 1e-10`) work even under asymmetric port excitation.

### 2.3 Discretization, Portable Rust Kernels & Exact CAM Equivalence
- **Kirby-Logg `p=2` assembly & autonomous meshing**: L1-resident reference-tensor contraction with runtime SIMD dispatch (AVX-512/AVX2+FMA/NEON; zero `-C target-cpu=native`), zero-unsafe `rayon` + `robust 1.2` parallel 3D Delaunay/CDT-3D (`delaunay_3d.rs`), `O(N^2)` Voronoi LFS Step-0 sizing, boundary-only 10-node curved isoparametric `P2` fitting (11-point Keast quadrature), and cascadic `p=1->p=2` reciprocal DWR + Rust NVB refinement.
- **Dirty-layout cleaning & `cam-equiv` (`layout_boolean.rs`)**: MIT/Apache `i_overlay` `i64` nanometer boolean engine performs Union/Difference/Xor/antipad cutout cleaning across KiCad, IPC-2581, Gerber RS-274X/X2, Excellon, DXF, GDSII, and ISO/IEC 25434 `Type 4 g-delta` OASIS, computing exact polygon XOR ratio, boundary Hausdorff distance (`um`), and multi-layer plated-via DC LVS connectivity.

### 2.4 Nonlinear OSDI Harmonic Balance, Load-Pull & Exact Adjoints
- **Multi-port Piecewise HB (`osdi_ffi.rs`, `hb_kernel.rs`)**: Clean-room Apache-2.0 `#[repr(C)]` `libloading` ABI loader supports OSDI `v0.3/240B`, `v0.4/312B`, and `v0.4/328B` compact models (including collapsible internal nodes and self-heating node `t` coupled to Foster/Cauer `Rth`/`Cth`). Convergence combines two-phase Source Stepping, Armijo damped Newton, and residual-guarded Type-II Anderson acceleration (`<= 1e-11`).
- **Smith-chart Load-Pull & 1-solve adjoints**: Outward radial-MST traversal from $\Gamma_L = 0$ with tangent continuation converges reliably up to $|\Gamma_L| = 0.90$ (`opt_pae`, `opt_pout`, `opt_imd3`, 2-tone `--z-bb-ohm`). Exact single-LU transpose adjoints propagate $\partial \text{PAE}/\partial p$, $\partial \text{IMD3}/\partial p$, and full $\nabla_{\Gamma_L}$ (including $\partial G_L / \partial \Gamma_L$). High-Q detuned optimization uses complex-frequency damping homotopy ($\alpha \to 0$) before real-axis Poynting signoff.

---

## 3. Quantitative Validation & Benchmarks

All CPU timings below were measured on a single AMD Ryzen 7 7700 (8C/16T, portable build, no discrete GPU). Layer A compares `rfauto-helm` vs direct FP64 `mkl_pardiso` on identical meshes; Layer B compares out-of-process against independent solvers.

| Case / Metric | Reference / Baseline | `rfauto-helm` Result | Key Speedup / Accuracy |
| :--- | :--- | :--- | :--- |
| Parallel-plate TEM (`1-10 GHz`, `51f`) | Direct FP64 / HFSS (`38.70 s`) | `0.109 s` (`3/51` anchors) | **`9.5x`** same-mesh; `E_sweep = 9.59e-14` |
| WR-90 alumina slab (`8.2-12.4 GHz`, `101f`) | Direct FP64 (`16.03 s`) / HFSS (`32.35 s`) | `1.101 s` (`3/101` anchors) | **`18.6x`** same-mesh; `E_sweep = 5.33e-10` |
| WR-90 iris filter (`8.2-12.4 GHz`, `101f`) | HFSS 2025 R1 (`75.09 s`) | `1.678 s` (2-plane fold) | **`44.8x`** vs HFSS; `df0 = +1.8 MHz` |
| 50 Ohm RO4350B microstrip (`1-5 GHz`, `41f`) | HFSS (`71.78 s`) / `openEMS` (`28.09 s`) | `1.743 s` / `219.12 MB` (`v2.3.0`) | **`41.2x`** vs HFSS; `E_sweep = 4.80e-13` |
| `kicad_4ch` 2.5D dirty-board solve | Prior unbounded Gram/FAER baseline | `1.69 s` / `310.02 MB` peak RSS | **`~18x`** lower RSS via bounded LRU + streaming |
| 3D `patch_antenna` (+ `37x72` farfield) | Prior un-folded patch solve | `1.70 s / 422.51 MB` (`2.71 s / 427.88 MB`) | Zero extra LU farfield & rear-cone `F/B` |
| Kirby-Logg `p=2` assembly / `EPR` | Python 36-pt Duffy golden ref | Pure-Rust `rayon` + SIMD | **`59.2x`** (`<= 1e-13`) / **`3,103.5x`** EPR |
| `asmhemt.osdi` electro-thermal HB | `ngspice-46` blind + 5-pt FD | DC `|ddT| = 2.71e-7 K` | RF 1 GHz `|ddT| = 1.89e-3 K`; FD adj `< 1e-5` |
| Passive Berkeley `R/C/G` SPICE `.subckt` | `rfauto-contract 1.4.0` / `ngspice-46` | Pure `R`/`C`/4-node `G` (`D != 0`) | **`-274.69 dB`** vs contract / **`-166.61 dB`** vs `ngspice-46` |
| ISO/IEC 25434 `Type 4 g-delta` OASIS | C++ `gdstk` bidirectional readback | `i_overlay` + exact writer | **`d_H = 1.086e-13 um`**, `xor = 0.0` |

*Additional verified checks (`v2.3.0`):* `cargo test 56/56`, `pytest 264/264`, `self-test` (`-131.00 dB`), `74/74` PyO3 exports (`0` unused), `VDOT_AST_NODES = 0`, `STRAY_PYDS = 0`, `12` MCP tools, Ruiz `c32` GMRES-IR (`1` step, `3.13e-25` on `cond = 1.06e22`), and `Tree-Cotree` `1 kHz` conditioning gain `4.12e10x`.

---

## 4. Empirical Lessons: What Worked & Negative Results

### 4.1 What Worked
1. **Strict inner-product separation**: Enforcing `bilin_dot` (`sum(u * v)`) for variational gates and adjoints while preserving Hermitian norms in Arnoldi/QR eliminated silent complex-symmetry corruption.
2. **Dual-layer memory discipline**: Bounded LRU eviction on `faer`/`MKL` numerical slots plus streaming `~0 MB` Gram residual checks cut peak RSS by `16x–18x` on real multi-channel PCBs and antennas without sacrificing accuracy.
3. **Physics-first convergence accelerators**: Exact `p=1->p=2` cascadic reciprocal DWR (`2.47–2.72x` speedup, `3.89–5.08x` error reduction vs coarse `p=2`), discrete cohomology `beta_1` cuts, and guarded Type-II Anderson HB delivered large, reproducible gains across geometries.
4. **Pure-Rust `rayon` + integer `i_overlay`**: Eliminated Windows OpenMP DLL conflicts (`libiomp5md.dll`) and turned brittle floating-point polygon offsets into exact nanometer boolean operations.

### 4.2 Negative Results & Falsified Paths

Rather than hiding dead ends, `rfauto-helm` enforces CI red cards against paths empirically falsified during development:

| Falsified / Pruned Idea | Observed Failure Mode | Adopted Replacement |
| :--- | :--- | :--- |
| `Muon` / Newton-Schulz complex Krylov ortho | Broke Arnoldi upper-Hessenberg structure (`62.1%` leakage), causing divergence on ill-conditioned sweeps | Three-tier `CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR` |
| `MoD` spatial residual freezing & lossy `FP8`/`INT8` LU | Artificial PEC reflection wall stalled residual at `6.25e-3`; 2–3 bit mantissas inflated iterations `25x–167x` | Column-wise port/freq Active-Set freezing + exact `c32`/`c64` Ruiz GMRES-IR |
| Fractional Schwinger gate / relative `|dS21|/|S21|` | Division blowup near high-Q transmission zeros | Additive Roussopoulos dual-absolute gate (`tau_abs` AND `tau_res`) |
| 1D axis snap-rounding & interior curved-`P2` projection | Corrupted mitered arcs and inverted interior tetrahedra | `i_overlay` `i64` nm booleans + boundary-only cylinder/plane `P2` projection |
| Unprobed `V_real` prefix reuse, `ABS-013` Laplace LU & lazy 4D Gram | High-Dk sweeps regressed `2.03x–5.45x`; `ABS-013` added an unconsumed LU with wrong area scaling; lazy Gram spiked `5.58 GB` | 5-freq pre-flight residual probe (`< 0.25` discards stale prefix), `ABS-013` pruned, streaming `~0 MB` Gram |
| Missing QTEM Kurokawa `Z0` renorm & PSpice `VALUE={...}` ROM | Skewed mismatch reflection on non-50-ohm lines; broke plain `ngspice-46` simulation | Per-port Kurokawa power-wave scaling + pure Berkeley `R`/`C`/4-node `G` `.subckt` |

---

## 5. Scope, Honest Boundaries & Deep-Spec Pointers

- **Raw physics only**: Exports untouched physical S-parameters; passivity enforcement is never applied silently to `.sNp` files. SPICE `.subckt` macromodel export is strictly opt-in.
- **No fake GPU paths**: `strumpack_rocm` (`gfx1201` RX 9070 XT BLR roadmap) and `cudss` report `available: false, interface_only: true` honestly when GPU libraries are absent.
- **License isolation**: Zero GPL/AGPL linkage or source copying; zero runtime LLM dependency; zero reverse `import rfauto`. Arbitrary 3D STEP/IGES CAD enters via external Gmsh v4.1 `.msh` (`solve-mesh`).
- **Deep references**: [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`FIDELITY.md`](FIDELITY.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`BENCHMARKS_HARNESS_SPEC.md`](BENCHMARKS_HARNESS_SPEC.md) · [`ROCM_RX9070XT_GUIDE.md`](ROCM_RX9070XT_GUIDE.md).
