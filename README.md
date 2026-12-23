[English](README.md) | [简体中文](README_zh.md)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/rfauto-ecosystem-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/rfauto-ecosystem-light.svg" />
    <img alt="RFAuto Ecosystem Architecture" src="assets/rfauto-ecosystem-light.svg" width="100%" />
  </picture>
</p>

<h1 align="center">rfauto-helm</h1>

<p align="center">
  <img alt="Version: 3.0.0a1" src="https://img.shields.io/badge/Version-3.0.0a1-EA580C?style=flat-square" />
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-EA580C?style=flat-square" />
  <img alt="Python + Rust" src="https://img.shields.io/badge/Python%20%2B%20Rust-PyO3%20%2F%20rayon%20%2F%20faer-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Compute%20Plane-EA580C?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-EA580C?style=flat-square" />
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-helm`** as **a fast, license-free frequency-domain EM sweep engine**: Apache-2.0 clean-room Maxwell/Helmholtz solver built in Python + Rust (`PyO3`/`rayon`/`faer`) with portable runtime hardware dispatch across Intel, AMD, Apple Silicon, ARM64, NVIDIA CUDA, and AMD ROCm hosts.

- Give it a semi-affine operator (or one of the built-in RF devices) and a frequency grid.
- It auto-routes to the best installed backend (`cuDSS -> mkl_pardiso -> faer_sparse -> scipy`), solves a tiny fraction of equilibrated anchors with Hermite derivative snapshots, certifies every remaining frequency via exact $O(r^2)$ QR-stabilized non-conjugate Roussopoulos Dual-Absolute gating, and iterates only where needed with recycled `Block-GCRO-DR`.
- It outputs raw physical `SParamData` / `SolveReceipt` (with `#314` `measured_mask` and `v3.0` `AccuracyCertificate`), Touchstone `.sNp`, and a Zero-CDN Loop Bench v3.1 HTML report.

> **No suite lock-in.** Part of the **RFAuto** open-source ecosystem — **100% standalone** pure-math engine with zero dependency on `rfauto`, zero LLM dependency, and zero GPL/AGPL copyleft terms.

### Where `rfauto-helm` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| `rfauto-contract` (`rf-contract`) | Verification | Checks physics limits, `.sNp` health, and spec rules | Yes (zero solver, zero LLM) |
| **`rfauto-helm`** | **Compute** | **This Repo** — Fast open-source frequency-domain EM sweep engine | **Yes (zero LLM, zero GPL)** |

> **Using an AI coding agent?** Point it to [AGENTS.md](AGENTS.md), [skills/rfauto-helm/SKILL.md](skills/rfauto-helm/SKILL.md), and [llms.txt](llms.txt) for commands, exit codes, and guardrails.

---

## How It Works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/helm-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/helm-architecture-light.svg" />
    <img alt="rfauto-helm internal architecture" src="assets/helm-architecture-light.svg" width="100%" />
  </picture>
</p>

- **Semi-affine anchor reuse**: equilibrates and factorizes only ~5–15% anchor frequencies, extracting Hermite order-1/2 derivative snapshots at zero extra LU cost.
- **High-Q honest gating**: strictly separates non-conjugate bilinear inner products (`bilin_dot`, $A^T = A$) from Hermitian Krylov norms, accepting skips only under Roussopoulos dual-absolute bounds.
- **Portable Rust core (zero OpenMP)**: Hilbert ordering, zero-atomic Gather-by-DOF 3D `p=2` assembly, exact PEC/PMC mirror folding, and runtime dispatch (`cuDSS` → `MKL PARDISO` → pure-Rust `faer` → `SciPy`).
- **Deep dive**: read the illustrated [Technical Overview](docs/TECHNICAL_OVERVIEW.md) (or [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md) and [FIDELITY.md](docs/FIDELITY.md)).

---

## Cross-Solver 3D Accuracy & Speed Benchmarks (Dual-Ledger, AMD Ryzen 7 7700, 8C/16T CPU)

To verify that acceleration never compromises physical accuracy, every 3D case is reported on two separate ledgers:
- **Layer A (Same-Mesh Algorithmic Speedup)**: `rfauto-helm` vs direct FP64 `mkl_pardiso` on the identical mesh, reporting worst-case sweep error $E_{\text{sweep}} = \max |S_{\text{fast}} - S_{\text{direct FP64}}|$.
- **Layer B (Out-of-Process Cross-Solver Comparison)**: `rfauto-helm` vs live **Ansys HFSS 2025 R1**, **COMSOL 6.3**, **openEMS 0.37.0 (FDTD)**, **NGSolve 6.2.2607**, and analytical references, reporting worst-case complex error $\max |\Delta S|$, magnitude/phase drift, and total wall-clock (assembly + sweep).

| 3D Case (Freq Grid) | Reference / Solver | Wall Time (Asm + Swp) | Layer-A Same-Mesh | Accuracy vs Ref (`max\|dS\|` / key metric) | `E_sweep` (FP64) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Parallel-plate TEM (`1–10 GHz`, `51f`) | HFSS 2025 R1 / COMSOL 6.3 / NGSolve 6.2 | `38.70 s` / `17.18 s` / `93.58 s` | — | `2.66e-3` / `2.22e-7` / `1.56e-6` vs ABCD | — |
| | **`rfauto-helm` `high_accuracy` (`2,896` DOFs)** | **`0.109 s`** (`0.035+0.074 s`, `3/51` anc) | **`9.5×`** (`dir=0.70 s`) | **`2.35e-4`** (`d\|S21\|=0.000 dB`, `dPh=0.01°`) | **`9.59e-14`** |
| WR-90 + alumina slab (`8.2–12.4 GHz`, `101f`) | HFSS 2025 R1 / COMSOL 6.3 (`42,925` tets) | `32.35 s` / `185.38 s` | — | `5.37e-3` / `2.56e-4` vs ABCD | — |
| | **`rfauto-helm` `high_accuracy` (`25,336` DOFs)** | **`1.101 s`** (`0.240+0.860 s`, `3/101` anc) | **`18.6×`** (`dir=16.03 s`) | **`1.10e-3`** (`d\|S21\|=0.002 dB`, `dPh=0.04°`) | **`5.33e-10`** |
| WR-90 iris cavity filter (`8.2–12.4 GHz`, `101f`) | HFSS 2025 R1 / COMSOL 6.3 (`36,656` tets) | `75.09 s` / `136.70 s` | — | `f0=10.0058` / `10.0129 GHz` (`d\|S21\|=0.276 dB`) | — |
| | **`rfauto-helm` `x-fine` (`42,722` DOFs, v2.3 2-plane fold)** | **`1.678 s`** (`0.352+0.258+1.068 s`, `4` subs) | — | **`f0=10.0076 GHz`** (`+1.8 MHz`, `d\|S21\|=0.074 dB`, `dPh=0.81°`, **`44.8×` vs HFSS**) | `2.65e-13` *(fine)* |
| 50 Ω RO4350B `mline` (`1–5 GHz`, `41f`) | HFSS 2025 R1 / openEMS 0.37 (`L_eff=86.67 mm`) | `71.78 s` / `28.09 s` | — | `eps_eff=2.9163` / `2.9343` (HJ `2.8526`) | — |
| | **`rfauto-helm` v2.3.0 (`20,984` DOFs, unfold / 2-pl fold)** | **`1.743 s` / `3.587 s`** (`v2.0: 1.396 s`, **`41.2×` vs HFSS**) | **`6.6×`** | **`eps_eff=2.8786`** (`+0.91%` vs HJ, `-1.29%` vs HFSS) | **`4.80e-13`** (`fold=7.58e-13`) |
| 35 µm SISL suspended line (`10–40 GHz`, `41f`) | HFSS 2025 R1 (`MaxDeltaS=0.005`) | `45.95 s` | — | `eps_eff=1.6013`, `IL=0.0176..0.0815 dB` | — |
| | **`rfauto-helm` v2.3.0 (`25,522` DOFs, unfold / 2-pl fold)** | **`2.128 s` / `4.993 s`** (`v2.0: 1.986 s`, **`21.6×` vs HFSS**) | **`5.2×`** | **`eps_eff=1.5842`** (`-1.06%`), **`dIL=0.0022 dB`** | **`6.23e-14`** (`fold=6.23e-14`) |
| SISL line MKL-guarded fold (`10–40 GHz`, `61f`) | **`rfauto-helm` v3.0.0 (`16,886` DOFs, unfold / 2-pl fold)** | **`0.817 s` → `0.521 s`** (`3` / `6` anc, **`1.57×` fold speedup**) | — | `max\|dS\|` unfold vs fold: **`3.36e-10`** | *(parity)* |
| 24×16 35 µm solid-Cu SISL BPF (`10–30 GHz`, `41f`) | **`rfauto-helm` v3.0.0 (`67,662` DOFs, `5/41` anc)** | **`1.41 + 5.28 s`** (`846` Cu tets hollowed) | — | vs HFSS 8-pass PB `mean\|dS21\|=0.849 dB` (`max=1.702 dB`) | `passive=True`, `KK=0.999` |
| | **`rfauto-helm` v3.0.0 (`105,762` DOFs, `5/41` anc)** | **`16.11 + 9.91 s`** (`846` Cu tets hollowed) | — | vs HFSS 8-pass PB `mean\|dS21\|=0.815 dB` (`max=1.665 dB`) | `recip=5.66e-13`, `KK=0.999` |

*Highlights from additional v3.0.0a1 benchmarks*:
- **50-pattern 3D pixelated SISL sweep (`LocalPatchSchur3D`, `2,384` DOFs, 16 pixels, `21f`)**: `693.4 ms` precompute + **`882.8 ms` for all 50 full-wave sweeps (`17.66 ms/design`)**, exact parity **`2.563e-15`** vs monolithic 3D FEM.
- **Closed-loop external Gmsh AMR on WR-90 iris**: strictly monotonic growth `1,814 → 2,020 → 2,802 → 4,052` tets (`rel_eta: 0.216 → 0.169`, `max|dS vs HFSS|: 0.273 → 0.237`, `3` anchors per pass).
- **3D `SubdomainSchur3D` (`9,932` DOFs, `gamma=1,693`)**: exact parity `2.941e-14` init / `5.363e-15` single-subdomain update.
- *Full raw methodology, COMSOL single-frequency `bma` anomalies, and polarity notes are published openly in [docs/FIDELITY.md](docs/FIDELITY.md).*

## Measured Algorithmic CPU Benchmarks (Single AMD Ryzen 7 7700, 8C/16T, AVX-512, No GPU)

All binaries are built portably without `target-cpu=native`; SIMD kernels (`AVX-512` / `AVX2+FMA` / `NEON` / scalar) and sparse backends are selected automatically at runtime.

| Benchmark | DOFs | Work | SuperLU FP64 | `rfauto-helm` v1.0.0 | Speedup (vs SuperLU) | Worst Error $E_{\max}^{\text{dB}}$ / Rel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single sweep (`mkl_pardiso`, H=1, 6/402 anc) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **193.65 ms** | **586.4×** | **-93.77 dB** *(5-pt)* |
| Single sweep (`mkl_pardiso`, H=2, 6/402 anc) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **273.89 ms** | **414.6×** | **-221.90 dB** *(5-pt)* |
| Single sweep (`faer_sparse` pure-Rust, H=1) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **295.90 ms** | **383.8×** | **-93.77 dB** *(5-pt)* |
| `ParametricSweepSession` (12 anc, 19/25 zero) | 28,800 | 25 × 201f | 2,839.0 s *(est.)* | **0.674 s** *(v1.1)* | **4,210×** | **-130.35 dB** *(3-pt)* |
| `BroadbandAPFEngine` (`exact` / `adaptive_aaa`) | 12,800 | 50 × 201f | 1,200.2 s *(est.)* | **1.68 s / 1.22 s** | **715× / 981×** | **exact / AAA** |
| 15-iter `L-BFGS-B` (`BroadbandOptimizerBridge`) | 8 opt DOFs | 9 iters | — | **3.16 ms** | zero extra solve | loss `0.6604 -> 0.5519` |
| 4-cavity sparse Schur chain (`2/4` tile facs) | 4 × 1,200 | 1 mut | 7.92 ms *(mono)* | **6.04 ms / 2.66 ms** | **2.98×** *(mut)* | `9.87e-16` |
| 3D `p=2` Nédélec assembly (162 tets) | 1,314 | 1 asm | 102.84 ms *(py)* | **1.37 ms** *(Rust)* | **75.3×** | `1.08e-15` |
| Matrix-Free 3D Helmholtz / 2.5D PML | 32,768 / 28,800 | 1 matvec | — | **0.088 / 0.064 ms** | zero CSR | `<= 1e-12` vs CSR |

*Note*: On the 28.8k-DOF × 201f benchmark, a steady-state tuned MKL PARDISO `phase=22` reuse baseline takes ~`2.39 s`. **Real 3D `p=2` out-of-process shootout vs live `NGSolve 6.2.2607` (51 freqs, `rfauto-contract` arbitrated `PASS`)**: WR-90 `50 Ω` (`6,260` free DOFs): `rfauto-helm` **`0.183 s`** (3/51 anchors, `max|dS|=1.02e-3`) vs `NGSolve` `214.78 s` (`max|dS|=5.71e-4`, **1,171×**); Parallel-Plate TEM `Z0≈30.1 vs 50 Ω`: `rfauto-helm` **`0.056 s`** (`1,786` DOFs, `5.68e-4`, **1,682×**) / **`0.123 s`** (`4,588` DOFs, `3.19e-5`, **761×**) vs `NGSolve` `93.58 s` (`1.56e-6`). Note `NGSolve` uses its default per-frequency `umfpack` adapter on a finer mesh, while `rfauto-helm` uses semi-affine `p=2` + Hermite + MKL symbolic pool.

## Universal Default-ON vs Opt-In Specialized Plugins (v1.0.0 — 33 Total)

Universal optimizations run by default for every device (mathematically lossless or guarded with automatic exact fallback); `27` specialized domain accelerators remain strictly **OFF by default** and are surfaced via the read-only detector `recommend_plugins(ProblemDescriptor)` or `rfauto-helm plugins --json`.

| Category | Plugin | Default | Purpose |
| :--- | :--- | :---: | :--- |
| Universal | `fast_sparse_waveport` | **ON** | Residual-gated sparse shift-invert 2D `p=2` waveports + cross-section dedup (`14×` faster setup) |
| Universal | `multimode_bordered_waveport` | **ON** | Sparse bordered rank-1 multi-mode waveport coupling (zero dense fill) |
| Universal | `p2_mirror_symmetry_folding` | **ON** | Algebraically gated 1/2/3-plane PEC/PMC folding for 3D `p=2` FEM (`<= 1e-10`; auto-skips ferrites/asymmetric meshes) |
| Universal | `rust_p2_topology_axpby` | **ON** | Portable Rust `rayon` `p=2` DOF extraction, CSR slicing & split-SoA `axpby` (`<= 1e-13` vs golden) |
| Universal | `guarded_fp32_anchor_auto` | **ON** | Auto `complex64` anchor at `>= 40k` DOFs with automatic `complex128` fallback if 3 IR steps miss `outer_tol` |
| Universal | `p2_hierarchical_self_audit` | **ON** | Zero-extra-solve order-2 hierarchical electric-energy ratio self-audit |
| Specialized | `goal_oriented_dwr_amr` | OFF | Primal + adjoint Dual-Weighted Residual error weighting for external `.pos` AMR |
| Specialized | `implicit_krylov_schur_ddm` | OFF | Matrix-free Krylov-Schur subdomain DDM avoiding dense `Gamma x Gamma` blocks |
| Specialized | `differentiable_pixel_topology` | OFF | SIMP + Heaviside continuation & density filter (`loss_disc: 7.45 -> 0.29`) |
| Specialized | `low_freq_stabilization` | OFF | Mixed `E-phi` divergence-constrained FEM stable down to `1 kHz` |
| Specialized | `passive_macromodel_tdr` | OFF | Scalar/matrix Vector Fitting, Hamiltonian passivity check, SPICE `.subckt` & TDR/Eye |
| Specialized | `huray_conductor_loss` | OFF | Huray snowball surface roughness + finite-thickness `coth` conductor impedance |
| Specialized | `active_circuit_cosim` | OFF | Schur internal ports, Bosma noise, single-tone HB Load-Pull & two-tone HB IM3/OIP3 (`8.5 ms`) |
| Specialized | `radiation_ntff_3d` | OFF | 3D Huygens-box NTFF far-field, directivity, axial ratio & array active scan `S` |
| Specialized | `electro_thermal_ale_coupling` | OFF | Same-mesh Rust `P1` thermal solve + `ALE-CBF` expansion (`5.0 ms` / `4,320` tets) |
| Specialized | `speculative_multifidelity` | OFF | Draft-and-verify batch candidate screening with zero unverified accepts |
| Specialized | `layout_neutral_bridge` | OFF | Neutral JSON Layout IR + pure-stdlib GDSII / KiCad `.kicad_pcb` importers |
| Specialized | `adaptive_hp_local` | OFF | Conformal hybrid `p=1/p=2` slicing (`25,522 -> 9,453` DOFs, `-63.0%` in `18.4 ms`) |
| Specialized | `multiaxis_tensor_ale` | OFF | Multi-zone 3-axis coordinate-stretch ALE with exact analytic `dA/ds` (`<= 1e-7` vs FD) |
| Specialized | `scalable_ams_preconditioner` | OFF | Symmetric multiplicative Hiptmair-Xu AMS-lite preconditioner for `H(curl)` GMRES |
| Specialized | `floquet_dispersion_3d` | OFF | 3D Bloch-periodic `Gamma->X->M->Gamma` dispersion & EBG scanner (`8.7 ms` / 10 k-pts) |
| Specialized | `tolerance_yield` | OFF | Adjoint 1,000-sample Monte Carlo yield (`2.1 ms`) with exact worst-corner check |
| Specialized | `gsm_brick_cache` | OFF | Disk-backed multi-mode GSM brick cache (`.npz`/`.json`) + Redheffer star cascade |
| Specialized | `static_condensed_p3_fem` | OFF | Hierarchical `p=3` Nédélec tet with element-level interior-bubble static condensation |
| Specialized | `curved_isoparametric_tet` | OFF | 10-node quadratic isoparametric tetrahedral element for curved geometries |
| Specialized | `subcell_anisotropic_smoothing` | OFF | Anisotropic arithmetic/harmonic tensor averaging across sub-cell interfaces |
| Specialized | `oras_robin_ddm_3d` | OFF | Overlapping restricted additive Schwarz (ORAS) Robin DDM solver |
| Specialized | `blr_interface_precond` | OFF | Block low-rank (BLR) SVD compression preconditioner for DDM interfaces |
| Specialized | `febi_radiation_truncation` | OFF | Free-space EFIE Green's boundary integral radiation truncation operator |
| Specialized | `epr_loss_analysis` | OFF | Energy participation ratio (EPR) and dielectric/surface `Q_d` breakdown |
| Specialized | `nitsche_nonconforming_stitch` | OFF | Symmetric Nitsche weak tangential continuity across non-conforming grids |
| Specialized | `nonlinear_dispersive_eigen` | OFF | Chebyshev-linearized CORK-style nonlinear dispersive/lossy eigensolver |
| Specialized | `broadband_ephi_p2_gauge` | OFF | Order-2 mixed `E-phi` divergence-stabilized FEM eliminating low-freq breakdown |

*Additional v2.3.0 plugin timings*: **Heaviside pixel continuation (`16 px`, `4/11` anc)**: `loss_cont=0.1318`, `loss_disc=0.2921` (vs `7.4458` without continuation); **Two-Tone HB (`max_order=3`)**: `8.47 ms` (`res=5.72e-14`, `IM3=-25.85 dBc`, `OIP3=23.17 dBm`); **1,000-sample adjoint MC yield**: `2.10 ms`; **Floquet 3D (10 k-pts)**: `8.7 ms`; **Hybrid `p=1/p=2` (`63.0%` DOF cut)**: `18.4 ms`; **MultiAxisALE `dA/dsz`**: `113.5 ms`.

## Key Capabilities in v3.0.0a1
- **Wired `MaterialSpec` Dispersion Library, Gold-Helmreich Gradient Roughness SIBC & Complete 6-Link Full-Chain Non-Conjugate Adjoints (`v3.0.0a1` / Cargo `3.0.0-alpha.1`)**: added 64-layer Darlington/Brune Positive-Real **`GradientRoughnessConductor`** (`fem/materials.py`: smooth Leontovich limit `4.80e-9` at `0` / `7.16e-8` at `1e-14 m`, 10 GHz copper $R_s$ `0.02609 -> 0.04166 -> 0.08306 Ω/sq`, strictly passive $\operatorname{Re}(Z_s)>0, \operatorname{Im}(Z_s)>0$), strict **`validate_material_passivity_causality`** auditor (zero clamping, rejecting active/negative-loss models honestly), and wired all 4 causal dispersion models (`Djordjevic-Sarkar`, `Debye`, `Lorentz`, `Drude`) + `Gradient`/`Huray`/`Leontovich` SIBC directly into semi-affine `MaterialSpec`/`BoundarySpec` 3D assembly (`build_general_3d_fem_from_tagged_mesh`: all 4 dispersive 3D `p=2` waveguide sweeps strictly passive `sigma_max <= 0.980034 <= 1.0`, monotonic 3D conductor insertion loss `0.00174 -> 0.00278 -> 0.00553 dB` across `0 / 0.5 / 1.5 µm`); and added **`solver/full_chain_adjoint.py`** completing all 6 non-conjugate transposed adjoint chains (strictly $A^T$ never $A^H$, zero `.vdot(`, zero FD Jacobians), each verified `1.98e-11`–`9.14e-8` (`<< 1e-5`) vs centered FD: (1) port `dB`/`dC`/`dD` (`9.44e-10` vs omitted-term error `5.53e-2`), (2) curved 10-node `P2` ferrite (`6.87e-9`) & `p=3` unsymmetric Schur static condensation (reciprocal `8.82e-10`, Polder ferrite `6.46e-9` vs wrong reciprocal `3.91e-1`), (3) forward-mode Gradient/Huray SIBC (`1.16e-8`–`9.14e-8`), (4) exact linear 7-pt Dunavant Huygens far-field directivity (`L_op` `7.31e-15`, `dU/dD/dD_dBi` `2.04e-9`–`3.94e-9`), (5) steady-state coupled electro-thermal hotspot (`1.32e-10`–`4.12e-8`), and (6) analytic conversion-matrix single/multi-port Harmonic Balance (`dP_out = 2.54e-10`, `dHD3 = 1.98e-11`).
- **3D `p=2` Driven `floquet_port`, Master-Slave Bloch BCs, Scan Blindness, TFSF RCS & 3D RWG Characteristic Mode Analysis (`v2.9.0`)**: added **`fem/floquet_port_3d.py`** and upgraded **`fem/floquet_dispersion_3d.py`** (keeping legacy `scan_floquet_dispersion_3d` 100% backward compatible) with exact non-conjugate `p=2` Master-Slave Bloch projectors (`A_red(k_t)^T = A_red(-k_t)` for oblique `k_t != 0`), 7-pt Dunavant `TE_{mn}/TM_{mn}` driven Floquet ports matching closed-form Fresnel on `10 GHz` lossy dielectric slabs to **`1.06e-4`–`6.22e-4`** (normal `0°`, oblique `30°`, freestanding two-port `25°`, strictly passive `<= 1.0`, zero clamping), lossy `p=2` Bloch complex dispersion (`median Q = 50.005` for `tan_delta=0.02`), grounded `eps_r=10.2` periodic array `TM_0` scan blindness captured at **`33.162°`** matching the analytical Floquet surface-wave root **`33.162°`** (`beta_sw/k0=1.4516`, `|S00|_blind=0.9601 <= 1.0` vs `0.5151` off-blindness, `74.7°` reflection phase swing), and exact discrete TFSF plane-wave RCS (`2.29e-13` empty SF leakage, 7-pt Dunavant Huygens PEC plate `-28.37 dBsm` with `0.08%` fwd/back symmetry & `-290.5 dBsm` grazing null, PEC cube `-36.33 dBsm`); added pure-Rust `rayon` **`crates/helm_core/src/rwg_cma.rs`** + **`radiation/rwg_cma.py`** assembling complex-symmetric RWG EFIE `Z = R + j X` (`2.50e-16` vs pure-NumPy FP64 gold, `sym_err=0.0`, zero `.vdot(`), solving `X J_n = lambda_n R J_n` via the well-conditioned admittance operator `Z^{-1} R` (no rank-deficient `R`-truncation, two-pass MGS2 `R`-orthonormality `2.70e-14`), and tracking modes with Hungarian bipartite matching (`30×4 mm` half-wave PEC strip `f0=4.4504 GHz`, **`MS_1(f0)=0.999984 >= 0.98`**, zero-branch-switch `min_corr=0.999928`; `30×26 mm` nearly-square plate `min_corr=0.999967`, `R`-orth `6.36e-15`).
- **Full 9-Scalar Non-Reciprocal & Bianisotropic Rust Assemblers, Unconditional Transposed Adjoint Guard & True 3D Magnetized Polder Ferrite Y-Junction Circulator (`v2.8.0`)**: extended all three Rust `rayon` assemblers — **`assembly_p2.rs`** (`T_mass[9][400]`, `T_curl[9][196]`, `T_cross_ce[9][280]`), **`curved_p2.rs`** (11-pt Keast), and **`nedelec_p3.rs`** (unsymmetric `6×6` interior-bubble static condensation $A_{cc} = A_{ee} - A_{ei} A_{ii}^{-1} A_{ie}$ with $A_{ei} \ne A_{ie}^T$ & adjoint bubble recovery) — to full asymmetric complex $3\times 3$ $\bar{\bar{\varepsilon}}$, Polder ferrite $\bar{\bar{\mu}}^{-1}$, and chiral Pasteur / Tellegen $\bar{\bar{\xi}}, \bar{\bar{\zeta}}$ in strictly non-conjugate bilinear weak form $A(\omega) = K + j k_0 C - k_0^2 M$, matching pure-NumPy FP64 golden refs to **`3.83e-16`–`5.43e-16`** (`<= 1e-13`) while keeping 6-scalar symmetric fast paths bit-compatible; hardened `solver/adjoint.py` (`compute_s_sensitivities` / `compute_s_sensitivities_audited`) to unconditionally audit $\|A - A^T\|_F / \|A\|_F > 10^{-12}$ (cannot be overridden by `is_complex_symmetric=True`), disabling reciprocal shortcuts and solving explicit non-conjugate transposed $A^T Y = C$ (zero `.vdot(`, zero $A^H$); and added a true 3D `p=2` full-wave magnetized Polder ferrite Y-junction circulator benchmark (`fem/devices/ferrite_circulator.py`, keeping legacy `build_ferrite_circulator_3port` backward compatible): 10 GHz commercial X-band Al-YIG (`G-1210`, `270` tets / `1,334` free DOFs, `rel_asym = 0.1091`) achieves **`S21 = S32 = S13 = -0.07 dB`**, reverse isolation **`S12 = S23 = S31 = -26.01 dB`**, `S11 = -25.99 dB`, strict passivity **`sigma_max = 0.997065 <= 1.0`** (zero clamping), exact `C_3` symmetry **`6.09e-15`**, exact `-H0` bias reversal **`9.95e-15`**, and non-reciprocal transposed adjoint accuracy vs centered FD of **`8.17e-10` (`H0`) / `1.29e-9` (`kappa`) / `5.72e-10` (`eps_r`)** contrasted against wrong reciprocal shortcut errors of `1.15` / `1.55` / `0.95`.
- **Clean-Room Riemannian Anisotropic 3D Remesher, Barrier/Winslow Curved P2 Snapping & Conformal Mixed $H(\text{curl})$ Element Family (`v2.6.0`)**: added 100% original Apache-2.0 Rust `rayon` **`aniso_remesh_3d.rs`** (3×3 SPD validation, Log-Euclidean SPD interpolation, cancellation-free `L_M(e)` at **`2.84e-16`** vs FP64 gold, conforming long-edge split / link-checked collapse / 2-3 swap / metric-weighted relocation converging 20:1 boundary layers `L_M_max: 7.76 -> 3.63`, `L_M_mean: 2.77 -> 1.03` with `n_inverted=0, n_hanging_nodes=0`, zero LGPL `MMG3D` / GPL `Gmsh`/`CGAL`); added **`curved_snap.rs`** (analytic cylinder/sphere/torus endpoint-matched P2 mid-edge projection + Winslow harmonic diffusion + smooth Garanzha-Kaporin Log-Barrier untangling + safe backoff guaranteeing `det(J_K(xi_q)) > 0` at all 11 Keast points at **`3.08e-15`** vs FP64 gold, untangling forced tangled P2 meshes `3 -> 0` invalid and feeding curved O-Grid coax directly into `curved_p2.rs` at `10 GHz`: **`sigma_max=0.999698`**, `|S11|=-62.7 dB`, `recip=8.08e-16`); and added **`mixed_hcurl.rs`** (conformal 1st-order `H(curl)` Tet + Hex + Prism + Pyramid local `(K_e, M_e)` matching pure-NumPy FP64 Gauss-quadrature gold to **`4.65e-16`–`2.38e-15`**, bit-exact complex-symmetric CSR `sym_err=0.0`, zero `.vdot(`, cutting `17 µm` thin-copper microstrip free DOFs by **`-46.4%`** (`120` vs `224`), max edge aspect ratio **`145.32 -> 117.65`**, and matrix condition number **`2.72×`** (`3.41e4` vs `9.25e4`) vs identical-grid pure Tet at `n_inverted=0, n_hanging_nodes=0`, `sigma_max=0.999639`, `recip=4.16e-17`).
- **Clean-Room 3D `tet_wild_3d.rs` (GWN + Envelope Mesher) & Hierarchical GDSII / OASIS / Full KiCad S-Expr AST (`v2.4.0`)**: added 100% original Apache-2.0 Rust `rayon` `tet_wild_3d.rs` combining exact Van Oosterom-Strackee Generalized Winding Numbers (`<= 5.33e-15` vs FP64 gold), AABB BVH closest-point queries, Bey Red-Green AMR, multi-material GWN booleans (`union_priority`/`difference`/`intersection`), and envelope vertex snapping with hard `det(J) > 0`, dihedral, and boundary self-contact guards — passing watertight (`192` tets, `sigma_max=1.000000`), non-watertight missing-face + self-intersecting (`1,534` tets, `sigma_max=1.000000`), and multi-material box + embedded dielectric cylinder (`1,920` tets, `sigma_max=0.997701`, `recip=2.07e-14`) benchmarks at `n_inverted=0, n_hanging_nodes=0`; upgraded pure-stdlib `io/layout_importers.py` with hierarchical GDSII (`SREF`/`AREF`/`PATH` + cycle & bomb guards), SEMI P39 OASIS binary subset, and depth-guarded KiCad `.kicad_pcb` S-expr AST (`segment`, 3-pt `arc`/`gr_arc`, `zone` `filled_polygon`, SMD/THT `pad`, through/blind/buried `via`), all routed directly to both `spade` CDT and `tet_wild_3d` (`build_layout_3d_system(..., mesher=...)`).
- **Clean-Room Sparse Tensor IR, Mosaic Cost-Model Binder, Unified 6-Method Sweep Hub, `pardiso_64` + OOC & `.rfpack.zip v3` (`v2.2.0`)**: added TACO-inspired pure-Rust `rayon` format-agnostic `sparse_tensor_ir.rs` supporting lossless `CSR`/`BCSR`/`SELL-C-σ` with deterministic auto-selection (`6.98%` SELL padding on irregular `p=2` FEM, `<= 5.62e-16` vs SciPy FP64 gold across SpMV/SpMM/strict non-conjugate `u^T A v`); added declarative roofline `hardware/mosaic_binder.py` (`OperatorSpec`/`BackendCapability`/`KernelCandidate` registry, enforcing all 21 red-card bans, `> 2.14e9 nnz` `i64` & OOC escalation); unified `sweep_engine.py` (`SWEEP_DISPATCH_REGISTRY` routing `direct_anchor`, `febi`, `oras_ddm`, `ams`, `p3_static_cond`, and `ephi_low_freq` with `mesh_solver_3d.sweep_febi` delegated cleanly); added 64-bit `mkl_bridge.rs` `pardiso_64` (`i64`) + Out-of-Core (`iparm[59]=0/1/2`, isolated scratch dir, `<= 5.70e-16` IC/OOC & non-conjugate `A^T` `iparm[11]=2`, zero-panic fallback to pure-Rust `faer` at `<= 4.09e-16`); and registered all 10 §15.1 `.rfpack.zip v3` optional payload keys + unknown-key passthrough (`manifest.schema_version: "1.0"`).
- **`v2.0` Release Candidate Convergence (`v2.0.0-rc.1` / Python `2.0.0rc1`)**: unifies all W1–W5 solver, multiphysics, FE-BI, high-order `p=3`/`hp`, HB, and SI/PI macromodel milestones under a PEP 440 (`2.0.0rc1`) ↔ Cargo SemVer (`2.0.0-rc.1`) version lock with normalized `self-test --json` verification, refreshed 8 zero-external-link dual-theme bilingual SVGs (ecosystem SVGs byte-identical across public family repos, all 8 bundled in sdist), preserved `AccuracyCertificate` (`schema_version: "3.0"`) and `.rfpack.zip v2` (`schema_version: "1.0"`), and synchronized Agent toolkit (`AGENTS.md`, byte-identical `SKILL.md` mirrors, `llms.txt`).
- **Rust `p=3` Static Condensation, Conformal `hp`, 2D `p=3` Waveport, Analytic Conversion-Matrix HB, Hamiltonian Foster RLGC & Honest FP64-Caged Learned Preconditioner (`v1.8.0`)**: offloaded 44-DOF hierarchical `p=3` tetrahedron assembly + `6×6` interior-bubble static condensation to GIL-free Rust `rayon` (`nedelec_p3.rs`, **`11.6×`** speedup, **`6.61e-16`** parity vs FP64 gold, `sym=1.53e-18`), added conformal `hp` (`p=1/2/3`, `0` hanging nodes, `-60.6%` DOFs) & 2D `p=3` vector waveport (`27.6×` more accurate than `p=2` on 4-tri WR-90 `TE10`); upgraded `circuit_cosim.py` with `MultiPortHarmonicBalanceSolver` analytic block Toeplitz conversion-matrix Jacobians coupled to 3D EM internal ports (`1.13e-10` vs central FD, quadratic Newton convergence to `2.82e-16` in `7` iters, zero FD Jacobian); upgraded `macromodel_tdr.py` with Gramian-weighted Grivet-Talocia Hamiltonian eigenvalue-perturbation passivity (`n_imag_eigs: 1 -> 0`, `9.67×` less in-band distortion than global scaling, exact reciprocity) + pure 2-terminal Foster RLGC SPICE `.subckt` synthesis (`1.61e-10` MNA parity, strictly opt-in `.subckt` ONLY — never mutates `.sNp`); and added experimental pure-NumPy FP64-caged learned warm-start/preconditioner & SPD anisotropic mesh metric (`learned_caged_precond.py`, `DEFAULT_LEARNED_PRECOND_ENABLED=False`, unconditional `<= 1e-11` FP64 residual, Blacklist #7 guard, honest red-card benchmark in [docs/LEARNED_PRECOND_BENCHMARK.md](docs/LEARNED_PRECOND_BENCHMARK.md)).
- **Full-Vector RWG FE-BI ACA/$\mathcal{H}^2$, GPU Production Closure, Differentiable SDF/CSG & `±15 µm` Etch-Robust Topology (`v1.5.0`)**: upgraded `febi_aca.py` + new Rust `febi_aca.rs` to full-vector tangential RWG/Nédélec EFIE/CFIE with Wilton (1984)/Duffy singular quadrature and `rayon` octree ACA/$\mathcal{H}^2$-matrix compression (`8.82e-16` / `3.18e-16` vs FP64 golden ref, `sym <= 4.53e-16`), coupled into 3D `p=2` FEM via `bc_kind="febi"` to cut 10 GHz RO4350B patch antenna air-box tets by **`63.4%`** and total free DOFs by **`56.9%`** (`60,706 -> 26,174`, `2.38×` ACA compression, `f0=9.400 GHz`, `min|S11|=-22.80 dB`, `max|S11|=0.8827 <= 1.0`, 7-pt Dunavant `D0=6.36 dBi @ 0°`); closed GPU production paths with real `cuDSS 1.0` option passthrough (`ozaki2_fp64_emulation`, `hybrid_memory_mode`, `matching_algorithm`, Blacklist #3 guard) + `CuDSSSymbolicPool`, `ROCm` cached GPU CSR topology/factor reuse, and NVIDIA Warp `p=2` Kirby-Logg `STRICT` SoA GPU kernel + CUDA Graph (`1.82e-15` Rust/NumPy CPU fallback); added `fem/sdf_csg.py` (7 differentiable implicit 3D RF primitives + smooth CSG/fillet/chamfer, analytical `param_deriv` `5.66e-13` vs FD, `mesh_sdf_csg_domain` `3,965` tets with `n_inverted=0`); and added `±15 µm` 3-field erosion-dilation minimax topology optimization + CBF MFS/DRC hard guards in `diff_pixel_schur.py` (`9.61e-7` non-conjugate adjoint vs FD, all 3 corners `-15 / 0 / +15 µm` simultaneously passive `max_sv=0.9956`, `min|S21|=-0.07 dB`, `max|S11|=-28.21 dB`, `DRC=True`).
- **Sparse CORK/FEAST (100k+ DOF), `p=2` Hierarchical AMS/AMG, 2nd-Order Robin ORAS+GenEO (324k DOF) & `iSAM2` Reanalysis (`v1.4.0`)**: replaced dense `nonlinear_eigen.py` with zero-dense compact Krylov-CORK & contour-integral FEAST (`100,000`-DOF dispersive cavity solved in `0.497 s` / `0.452 s`, `f0`/`Q_u` error `< 1e-6`); upgraded `ams_precond.py` to true `p=2` hierarchical Hiptmair-Xu AMS + pure-algebraic aggregation AMG + Rust symmetric GS smoother wired into `block_gcro_dr_solve` (`preconditioner="ams_p2"`, `24` iters / `res=8.55e-10` vs Jacobi `96` iters `conv=False`, FP64 outer residuals & `m<=40, k<=16`); upgraded `ddm_3d.py` + `oras_ddm.rs` to genuine overlapping two-channel 2nd-order Robin ORAS + GenEO coarse deflation in GIL-free Rust `rayon` (16-sub GenEO cuts iters `17 -> 10`; honest 31 GB RAM tiered 3D Helmholtz reaches **`324,800` DOFs in `9.15 s` at `3.56 GB` peak RSS**, `res=5.10e-8`); and added deterministic `rf_mesher.rs` GSM brick caching (Blacklist #16 safe), `iSAM2` dirty-subtree elimination trees (`EliminationTreeSchur3D` **`24.3×`** local update at `4.66e-15` parity; `LocalPatchSchur3D.eval_mask_incremental` `<= 1e-12`), disk-persistent `RadixOperatorTree`, cached `faer`/`MKL` `HarmonicALEMorpher`, and iterative `ParametricMorphSession` (`3` vs `9` LU factorizations).
- **Rust Curved `p=2` Tets, Arbitrary `tagged_mesh` `E-phi` + AL-Schur, 2-Way EM-Thermal-ALE & Persistent `PDSessionPool` (`v1.3.0`)**: offloaded 11-pt Keast 10-node curved `p=2` volume & 7-pt curved surface mass to `rayon`-parallel Rust (`curved_p2.rs`, **21.3×** speedup, `4.70e-16` parity, wired as opt-in `curved_geometry=True` in `mesh_solver_3d.py`, cutting coarse 8-gon circular cylindrical cavity `TM010` error **155.0×** from `6.236%` to `0.0402%`); offloaded `p=1`/`p=2` `E-phi` `C_eps` (`ephi_asm.rs`, `<= 1e-12`) and generalized `build_low_freq_ephi_from_tagged_mesh` with a Benzi-Olshanskii Augmented-Lagrangian Block-Schur preconditioner converging in **4–10 GMRES iters** across `1 Hz`–`1 GHz` (`rel_res <= 2.9e-13`, bilinear port reaction agreement `<= 6.84e-15`); added Rust Robin convection (`thermal_cpu.rs`) + bidirectional 3D EM-Thermal-ALE fixed-point resonance drift & cold pre-distortion (`electro_thermal.py`, `100 W` WR-90 cavity converged in `2` iters, `dT=+8.94 °C`, `df0=+0.394 MHz`, `thermal_drift.json` in `.rfpack.zip`); and upgraded `PDSessionPool` to persistent zero-leak `spawn` workers (**297.6×** warm reuse speedup, `280.8 ms -> 0.94 ms`).
- **Pure-Rust `spade` 2D CDT + Ruppert + Dompierre, Polygon/Cylindrical Via Layout IR, Rust Offloading & `.rfpack.zip v2` (`v1.2.0`)**: integrated zero-GPL `spade = "2.15"` (`MIT OR Apache-2.0`, Shewchuk exact predicates) 2D CDT + Ruppert refinement fused with Dompierre 3D extrusion (`triangulate_pslg_2d_rs`, `extrude_pslg_dompierre_3d_rs`) supporting arbitrary 45°/mitered `TracePoly`, `CircularAntipad`, and true `>=12`-sided cylindrical `ViaCyl` (`n_inverted=0`, `n_hanging=0`, `min_2d_angle=20.31°`, zero Gmsh, GDSII/KiCad angled trace import); added `rayon`-parallel Rust offloading in `surface_asm.rs` for 2D waveport modal RHS (**57.2×**, `2.81e-16`), 7-pt Dunavant Huygens extraction (**168.2×**, `1.77e-15`), and 4-pt Keast EPR (**3,103.5×**, `3.04e-16`); and extended `.rfpack.zip` with optional `v2` payloads (`farfield`, `budget_context`, `thermal_drift`, `calibration_profile`, `causal_receipt`, preserving `schema_version: "1.0"`).
- **Kirby-Logg Reference-Tensor `p=2` Contraction & Fused Rust Kernels (`assembly_p2.rs`, `surface_asm.rs`, `simd_kernels.rs`)**: L1-resident reference tensors (`T_mass` `6×210`, `T_curl` `6×105`), stack arrays, and runtime AVX-512/AVX2+FMA/NEON inter-element SIMD packing deliver **59.2×** speedup vs the Python 36-pt Duffy reference (`18.29 ms` MT vs `1082.19 ms` on `1,728` tets / `12,304` DOFs, `<= 1e-13`), paired with analytic 6-scalar 3D `p=2` shape derivatives, Rust 3D surface mass, and single-pass fused SymCSR dual-gate evaluation.
- **Autonomous Clean-Room RF Mesher (`rf_mesher.rs`) & 3D Patch Antenna Validation**: zero-GPL Rust meshing for waveguides/irises (mirror-symmetric), `17–35 µm` thin-copper multilayer microstrip/SISL + real `ViaCyl` metal walls (Dompierre prism-to-3-tet, tag `15`), CFD butterfly O-Grid coax/vias (`max|S11|=-65.56 dB`, `min|S21|=1.000000`), and 3D rectangular microstrip patch antennas (`min|S11|=-28.14 dB`, `f0` within `4–5%` of Balanis with monotone refinement convergence, `max|S11|<=0.917`, 7-pt Dunavant Huygens `D0=7.16–7.90 dBi @ 0°` + 4×4 beam steering). Arbitrary complex 3D STEP CAD remains external via Gmsh v4.1 `.msh`.
- **Harmonic PDE ALE Morphing, ACA FE-BI, Ozaki-II FP64 Routing & New CLIs**: inverse-volume-stiffened `L_harm u = 0` morphing with Rust ALE-CBF (`min_det >= 0.25`), invariant-pattern symbolic LU reuse (`symbolic_reuses > 0`), and exact non-conjugate bilinear `p=2` shape adjoint (`1.57e-8` rel err vs centered FD); spatial octree + ACA block low-rank FE-BI (`2.33×–2.57×` memory compression at `~2.5e-7` rel err); `ozaki2_fp64_emulation` CRT FP64 routing for RTX/Blackwell GPUs + explicit red-card guards; CLI `mesh-gen` & `solve-geom` and `.rfpack.zip` `C-110-1` (`mesh_quality.json` & `geometry_spec.json`, `schema_version: "1.0"`).
- **Neutral Family Interchange (`v1.0`), Mesh/Corner/De-embed CLIs & Optional MCP**: added `solve-mesh` (external tagged Gmsh v4.1 `.msh` + `ports.json`), `corners` (`corner_manifest.json`), `deembed` (phase de-embedding `S' = D S D`, zero silent passivity enforcement), `solver/contract_mask.py` (`contract_mask.json`, shift-invariant FSI early-kill, advisory `solver_hints.json`), `io/rfpack.py` (`gradients.json`, ParaView `.vtk`, SHA-256 verified `.rfpack.zip`), zero-CDN SVG Parameter Sensitivity Ranking in `report_html.py`, lazy zero-LLM `mcp_server.py` (`5` tools + `rfauto-helm mcp`), `examples/public_arena_60s.py`, and 4-OS GitHub Release workflow with `manylinux_2_28` (no PyPI).
- **v3.0.1 Family SPI, Cooperative Cancel/Progress & Real 3D Geometric Adjoint**: wired `cancel_token` (`SweepCancelledError`) and `progress_cb` across `run_frequency_sweep`; added `geometric_adjoint.py` (strict non-conjugate bilinear, zero `.vdot(`) with exact `wr90_3d_fem`/`parallel_plate_3d` Laurent z-scaling `dS/d(length_m)` & analytic `dS/d(eps_r)` (`10^-8`–`10^-10` vs centered FD), `cavity_2p5d` `dS/d(iris_eps)` & `dS/d(a_m)`, and general `exact_operator_adjoint`; honest unsupported-case metadata (never faking `dS/df` as parameter adjoint); tiny `n < k` `PradoveraMRI` reduced-QR guard; full 201-line Apache-2.0 `LICENSE` & PEP 639 metadata.
- **v3.0.0 Accuracy, Conforming AMR, Signoff & Integration**: 17 accuracy fixes (Petrov-Galerkin dual-residual bound, 3D resolvent pole scan, Kurokawa real/complex renormalization, constant-RHS complex-symmetric Affine-POD waveports, EIM-CFS-PML, `DjordjevicSarkarMaterial`/`MultiPoleDebyeMaterial`/`CausalHurayConductor`, degenerate `TE10/TE01` tracking, guarded `complex64` IR auto-promotion), clean-room Bey (1995) conforming 3D Red-Green AMR (`amr_nvb.rs`) + HFSS-style `MaxDeltaS` loop, fused 7-pt Rust 2D port assembly (`surface_asm.rs`), `mkl_local_threads` governance, TRL/Open-Short/mixed-mode/Kramers-Kronig signoff (`rf_signoff.py`), and frozen `AccuracyCertificate` (`schema_version: "3.0"`) with CLI `audit-snp` and `benchmark --manifest`.
- **Universal Tagged-Mesh 3D FEM & 2D Waveports** (`mesh_solver_3d.py`, `waveport_2d_fem.py`): pure-Rust Gmsh v4.1 reader (`$PhysicalNames`, `$Entities`, auto positive Jacobian), complex diagonal anisotropic / UPML Rust `p=2` assembly (`assembly_p2.rs`), Silver-Müller `abc`, passive Leontovich `sibc`, lumped ports, and exact matching `p=2` 2D `H(curl) × H^1` waveports with sparse bordered rank-1 modal coupling (zero dense fill, unitary `1.000000` on lossless SISL) and exact homogeneous/3-point quasi-TEM dispersion.
- **Solver-Side Error Estimator, External AMR & 3D Decomposition**: Rust `rayon`-parallel `H(curl)` jump estimator (`error_est.rs`) with wavelength guardrail and neutral `.pos` export (`amr_protocol.py`), `SubdomainSchur3D` (`ddm_3d.py`) for exact algebraic domain decomposition, and `LocalPatchSchur3D` (`pixel_schur_3d.py`) for sub-20 ms 3D binary pixel reconfiguration.
- **Portable Hardware Auto-Router**: `rfauto-helm info --json` detects CPU vendor/cores/ISA (`AVX-512`/`AVX2+FMA`/`NEON`/scalar), NVIDIA CUDA, AMD ROCm, Intel MKL, and pure-Rust MIT `faer` sparse LU with zero `target-cpu=native` lock-in.
- **5 Universal EM Operators** (`rfauto_helm.fem.operators`): causal `DjordjevicSarkar`/`Debye`/`Lorentz`/`Drude` dispersion (exact analytic 1st/2nd derivatives), `LeontovichSIBC` with Hammerstad roughness, multi-mode 2D waveport de-embedding + lumped RLC ports/loads, `FloquetPeriodicOperator` (automatic oblique non-reciprocal switch), and `NTFF` far-field / complex eigenmode `Q_u` / power-loss density.
- **6 Built-in RF Device Testbeds** (`rfauto_helm.fem.devices`): 3D WR-90 cavity (`p=1/p=2`), combline cavity filter (SIBC), microstrip filter (Djordjevic-Sarkar), 4-port differential package via (mixed-mode `Sdd`/`Scd`), 3-port magnetized ferrite circulator (passive non-reciprocal), and periodic FSS patch array.
- **3D Higher-Order & Geometric Reuse**: 20-DOF hierarchical `p=2` Nédélec (exact 36-point Duffy-Gauss-Legendre `4×3×3` quadrature, zero-atomic Rust Gather-by-DOF), `ALE-CBF` Jacobian-barrier mesh morphing with Iron Rule 8 canonical pullback invariance and piecewise-affine geometric sessions, and matrix-free 2.5D PML / 3D Helmholtz stencils.
- **Metal, LLM-Inspired & Scale Infra**: runtime SIMD fused CGS2, SymCSR upper-only SpMM, GIL-free Rust `batch_roussopoulos_r2_qr_complex128`, dynamic `libloading` `RustMklSymbolicPool`, Hermite order-1/2 snapshots, MLA latent basis, `RadixOperatorTree`, Resonance-Sink POD, zero-solve broadband gradients + adaptive-forcing `L-BFGS-B` bridge, `GSMCascadeNetwork` (Redheffer star + Tile Instancing), `PartitionedChainSolver` (sparse Schur), and `PDSessionPool` (zero-copy `SharedMemory`).

## Quickstart

```bash
# 0. Install from GitHub Release wheel or source (not published to PyPI)
# pip install https://github.com/geer1895/rfauto-helm/releases/download/v3.0.0a1/rfauto_helm-3.0.0a1-cp311-abi3-win_amd64.whl
# Or build the Rust core extension locally (portable CPU stack, zero OpenMP)
maturin develop --release

# 1. Check detected hardware/backends and run built-in self-test
rfauto-helm info --json
rfauto-helm self-test --json

# 2. Generate clean-room 3D RF mesh or solve a 10 GHz 3D patch antenna end-to-end
rfauto-helm mesh-gen --archetype coax_ogrid --out coax.msh --quality-out qa.json --json
rfauto-helm solve-geom --archetype patch_antenna --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json

# 3. Run a 101-frequency high-Q sweep with .s2p, adjoint gradients, rfpack & HTML report
rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --adjoint --gradients-out gradients.json --rfpack bundle.rfpack.zip --json

# 4. Solve an external Gmsh v4.1 mesh, generate corners, or phase de-embed
rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out mesh.s2p --json
rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json
rfauto-helm deembed out.s2p --delay-ps 12.5 --out out_deembed.s2p --json

# 5. Run 60s public arena benchmark or out-of-process benchmark harness
python examples/public_arena_60s.py
python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101

# Optional: install physics referee rfauto-contract from GitHub (not published to PyPI)
# pip install "rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v2.0.0"
```

## Documentation
- [Technical Overview](docs/TECHNICAL_OVERVIEW.md) ([简体中文](docs/TECHNICAL_OVERVIEW_zh.md))
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Mathematical Specification](docs/MATHEMATICAL_SPEC.md)
- [Fidelity & Honest Limitations](docs/FIDELITY.md) · [Learned Preconditioner Benchmark](docs/LEARNED_PRECOND_BENCHMARK.md)
- [Out-of-Process Benchmark Harness Spec](docs/BENCHMARKS_HARNESS_SPEC.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

## Release Notes

Release Notes: `rfauto-helm v3.0.0a1` (Cargo `3.0.0-alpha.1`) wires the full causal dielectric dispersion library (`Djordjevic-Sarkar`, `Debye`, `Lorentz`, `Drude`) and the 64-layer Positive-Real Gold-Helmreich `GradientRoughnessConductor` + `CausalHurayConductor` SIBC directly into `MaterialSpec`/`BoundarySpec` semi-affine 3D assembly (`fem/materials.py`, `fem/operators/dispersive.py`, `fem/mesh_solver_3d.py`) with strict `validate_material_passivity_causality` auditing (zero clamping; 3D dispersive sweeps `sigma_max <= 0.980034`, smooth Leontovich limit `4.80e-9`, monotonic 3D conductor IL `0.00174 -> 0.00278 -> 0.00553 dB` across `0 / 0.5 / 1.5 µm`), and delivers the complete 6-link full-chain non-conjugate adjoint suite (`solver/full_chain_adjoint.py`, zero `.vdot(`, strictly $A^T$ never $A^H$, zero FD Jacobians) verified `1.98e-11`–`9.14e-8` vs centered FD across port `dB`/`dC`/`dD` (`9.44e-10`), curved 10-node `P2` ferrite (`6.87e-9`) & `p=3` unsymmetric static condensation (`8.82e-10` / `6.46e-9`), Gradient/Huray SIBC (`1.16e-8`–`9.14e-8`), 7-pt Dunavant Huygens far-field directivity (`2.04e-9`–`3.94e-9`), steady-state coupled electro-thermal hotspot (`1.32e-10`–`4.12e-8`), and single/multi-port analytic conversion-matrix Harmonic Balance (`1.98e-11`–`2.54e-10`). Current version: `v3.0.0a1`.
