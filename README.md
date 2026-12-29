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
  <img alt="Version: 2.17.0" src="https://img.shields.io/badge/Version-2.17.0-EA580C?style=flat-square" />
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-EA580C?style=flat-square" />
  <img alt="Python + Rust" src="https://img.shields.io/badge/Python%20%2B%20Rust-PyO3%20%2F%20rayon%20%2F%20faer-334155?style=flat-square" />
  <img alt="RFAuto Ecosystem" src="https://img.shields.io/badge/RFAuto-Compute%20Plane-EA580C?style=flat-square" />
  <img alt="100% Standalone" src="https://img.shields.io/badge/100%25-Standalone-EA580C?style=flat-square" />
</p>

<p align="center">
  <strong>Technical Paper:</strong> <a href="docs/TECHNICAL_OVERVIEW.md">Paper-Style Illustrated Monograph (EN)</a> · <a href="docs/TECHNICAL_OVERVIEW_zh.md">论文式图文技术白皮书 (中文)</a> · <a href="AGENTS.md">AGENTS.md</a>
</p>

## What Is This in 30 Seconds?

Think of **`rfauto-helm`** as **a fast, license-free frequency-domain EM solver, nonlinear circuit-EM Harmonic Balance engine, and CAM geometry checker** built in Python + portable Rust (`PyO3`/`rayon`/`faer`, Apache-2.0, zero OpenMP). It focuses on two things that cannot be compromised: **trustworthy physical accuracy** (checked out-of-process against `openEMS`, `ngspice-46`, HFSS, COMSOL, and NGSolve) and **honest end-to-end wall timing** (`t_total_e2e_s` from input loading to final output).

- Handles broadband high-Q sweeps, radiating 3D patches via **exact Woodbury Anchor-Schur FE-BI** (`4.09 s/freq` at `60,422` DOFs, `max_rel_res = 2.08e-13`), **3D arbitrary N-port layouts** (`wilkinson`, `branchline`, `patch`, lumped `R`/`L`/`C`, backdrilled vias), **2.5D board-level FEM** with automatic `c32`→`c64` GMRES-IR, and **multi-device OSDI v0.3/v0.4 Harmonic Balance** with Platzker NDF stability export.
- Exports raw, unaltered `.s<N>p` files (never silently clamped), `.rfpack.zip` bundles, `37 × 72` sphere far-field JSONs, and bit-exact `--deterministic` results.

> **No suite lock-in.** Part of the **RFAuto** open-source ecosystem — **100% standalone** pure-math engine with zero dependency on `rfauto`, zero LLM dependency, and zero GPL/AGPL copyleft terms.

### Where `rfauto-helm` Fits in the RFAuto Family

| Repository | Layer | What It Does | Standalone? |
| :--- | :--- | :--- | :--- |
| `rfauto` | Orchestration | Runs AI agents, optimization loops, and solver schedules | Optional host |
| `rfauto-kb` (`design-kb`) | Memory | Stores reusable past RF designs and priors offline | Yes (`MCP / JSON`) |
| `rfauto-contract` (`rf-contract`) | Verification | Checks physics limits, `.sNp` health, and spec rules | Yes (zero solver, zero LLM) |
| **`rfauto-helm`** | **Compute** | **This Repo** — Fast open-source frequency-domain EM sweep engine | **Yes (zero LLM, zero GPL)** |

> **Using an AI coding agent?** Point it to [AGENTS.md](AGENTS.md), [skills/rfauto-helm/SKILL.md](skills/rfauto-helm/SKILL.md), [llms.txt](llms.txt), `rfauto-helm schema --target all`, and the runnable templates under `examples/specs/` for exact `--spec` schemas, exit codes, and guardrails.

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
- **Portable Rust core (33 `.rs` files, 77 active PyO3 exports: 70 fn + 7 class, zero OpenMP)**:
  - **3D FEM & curved geometry**: Hilbert ordering, Kirby-Logg L1 reference-tensor 3D `p=2` assembly (6-scalar symmetric & 9-scalar non-reciprocal/bianisotropic), positive-weight 24-pt order-6 curved `p=2` tets, and 12-pt Dunavant degree-6 curved surface mass.
  - **Meshing & CAD/CAM cleaning**: autonomous `spade` + `i_overlay` integer layout boolean cleaning, exact CAD-vs-CAM polygon XOR / boundary Hausdorff / plated-via DC LVS (`layout_boolean.rs`), parallel 3D Delaunay/CDT-3D (`delaunay_3d.rs`), Voronoi LFS, and Dompierre RF mesher.
  - **Board 2.5D & FE-BI**: conforming prism FEM (exact inhomogeneous 2D QTEM ports with Kurokawa `Z0` renorm, full-width P2 vertical current sheets, thick-air `p_z=2`, `max_tris` cap), dual-sided GSTC thin copper, Ruiz `c32`/`c64` GMRES-IR, Woodbury/Schur hotbox, and full-vector RWG FE-BI ACA/H² with fused `(L, K)` assembly and cross-frequency Wilton/Gram/octree caching (`febi_aca.rs`).
  - **Nonlinear HB & solvers**: multi-port 1-tone/2-tone Piecewise HB with clean-room OSDI v0.3/v0.4 dynamic loading (`osdi_ffi.rs`) and Smith-chart Load-Pull (`hb_kernel.rs`), bounded-LRU `faer` symbolic pool (`sparse_lu_faer.rs`), Tree-Cotree / discrete cohomology `beta_1` cuts (`ephi_asm.rs`), exact PEC/PMC mirror folding, MKL `pardiso_64` slot-releasing pool (`mkl_bridge.rs`), and runtime dispatch (`cuDSS` → `MKL PARDISO` `i64`/OOC/`iparm[35]` → pure-Rust `faer` → `SciPy`).
- **Deep dive**: read the illustrated [Technical Overview](docs/TECHNICAL_OVERVIEW.md) (or [MATHEMATICAL_SPEC.md](docs/MATHEMATICAL_SPEC.md) and [FIDELITY.md](docs/FIDELITY.md)).

---

## Independent v2.4.0 Blind Benchmarks (Zero Fitting, Out-of-Process)

| Blind Case | `rfauto-helm` (2.4.0) | Independent Reference | Agreement / Status |
| :--- | :--- | :--- | :--- |
| 10 GHz 3D Patch (`FE-BI`, `60,422` DOFs, `2,886` RWG) | `f0 = 9.2728 GHz`, `D = 7.023 dBi`, `F/B = 14.93 dB`, `4.09 s/freq`, `res = 2.08e-13` | `openEMS v0.37` + `nf2ff.exe`: `f0 = 9.3631 GHz`, `D = 6.868 dBi`, `F/B = 14.68 dB` | **`\|df0\|/f0 = 0.96%`**, **`\|dD\| = 0.155 dB`**, **`\|dF/B\| = 0.25 dB`**, `contract PASS` |
| 3D `wilkinson` (`layout_ir`, 3-port + `100 Ω` R) | `S11 = -44.71`, `S21 = S31 = -3.64`, `S32 = -19.79..-25.36 dB` | `openEMS v0.37` fine: `S11 = -35.63`, `S21 = S31 = -3.36`, `S32 = -25.76 dB` | `0.00–0.01 dB` balance, `max_sv = 0.957`, `contract exit=0` |
| 3D `branchline` (`layout_ir`, 4-port quadrature) | `f0 = 2.150 GHz`, `S21 = -3.51`, `S31 = -3.15`, `S41 = -29.57 dB`, `dph = 90.2°` | `openEMS v0.37` fine: `f0 = 2.1677 GHz`, `S21 = -3.50`, `S31 = -3.04`, `S41 = -30.78 dB`, `dph = 90.1°` | **`0.8%` `f0`**, **`0.01 dB` `S21`**, **`0.1°` phase**, `contract PASS` |
| 3D `patch` (`layout_ir`, 1-port probe + ABC) | `f0 = 2.200 GHz`, `S11 = -10.60 dB`, `max_sv = 0.993` | `openEMS v0.37` fine: `f0 = 2.2024 GHz`, `S11 = -17.21 dB` | **`\|df0\|/f0 = 0.11%`**, `contract exit=0` |
| 3D Via Backdrill (`3.50 mm` stub vs `0.10 mm`) | Stub `f_notch = 10.500 GHz` (`-8.57 dB`); backdrilled `-0.65 dB` | `openEMS v0.37` fine: `10.4523 GHz`; backdrilled `-0.46 dB` | **`\|df_notch\|/f0 = 0.46%`**, `contract PASS` |
| 3D Lumped RLC (`100 Ω` / `2 nH` / `0.5 pF`) | Raw complex $\Gamma(f)$ | Exact analytical formula | **`-148.2` to `-151.2 dB`** error |
| Dual-`asmhemt.osdi` Push-Pull PA (1-tone `+10 dBm`) | `Pout = 25.569 dBm`, `PAE = 32.536%` | `ngspice-46`: `Pout = 25.574 dBm`, `PAE = 32.564%` | **`0.004 dB` `Pout`**, **`0.028%` `PAE`** |
| Dual-`asmhemt.osdi` Push-Pull PA (2-tone `+6 dBm/tone`, order 9) | `IM3 = -12.569 / -12.581 dBc`, `Pf1 = 22.222 dBm` | `ngspice-46` tran: `IM3 = -12.628 / -12.704 dBc`, `Pf1 = 22.285 dBm` | **`0.059 / 0.123 dB` `IM3`**, **`0.063 dB` `Pf1`** |
| Pumped Diode Mixer CG & Platzker NDF | `CG = -11.209 dB`, `NDF PASS` (`min_dist = 0.991`) | `ngspice-46`: `CG = -11.215 dB` | **`0.0055 dB` `CG`**, `ndf-stability exit=0` |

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
| | **`rfauto-helm` `x-fine` (`42,722` DOFs, 2-plane fold)** | **`1.678 s`** (`0.352+0.258+1.068 s`, `4` subs) | — | **`f0=10.0076 GHz`** (`+1.8 MHz`, `d\|S21\|=0.074 dB`, `dPh=0.81°`, **`44.8×` vs HFSS**) | `2.65e-13` *(fine)* |
| 50 Ω RO4350B `mline` (`1–5 GHz`, `41f`) | HFSS 2025 R1 / openEMS 0.37 (`L_eff=86.67 mm`) | `71.78 s` / `28.09 s` | — | `eps_eff=2.9163` / `2.9343` (HJ `2.8526`) | — |
| | **`rfauto-helm` (`20,984` DOFs, unfold / 2-pl fold)** | **`1.743 s` / `3.587 s`** (**`41.2×` vs HFSS**) | **`6.6×`** | **`eps_eff=2.8786`** (`+0.91%` vs HJ, `-1.29%` vs HFSS) | **`4.80e-13`** (`fold=7.58e-13`) |
| 35 µm SISL suspended line (`10–40 GHz`, `41f`) | HFSS 2025 R1 (`MaxDeltaS=0.005`) | `45.95 s` | — | `eps_eff=1.6013`, `IL=0.0176..0.0815 dB` | — |
| | **`rfauto-helm` (`25,522` DOFs, unfold / 2-pl fold)** | **`2.128 s` / `4.993 s`** (**`21.6×` vs HFSS**) | **`5.2×`** | **`eps_eff=1.5842`** (`-1.06%`), **`dIL=0.0022 dB`** | **`6.23e-14`** (`fold=6.23e-14`) |
| SISL line MKL-guarded fold (`10–40 GHz`, `61f`) | **`rfauto-helm` (`16,886` DOFs, unfold / 2-pl fold)** | **`0.817 s` → `0.521 s`** (`3` / `6` anc, **`1.57×` fold speedup**) | — | `max\|dS\|` unfold vs fold: **`3.36e-10`** | *(parity)* |
| 24×16 35 µm solid-Cu SISL BPF (`10–30 GHz`, `41f`) | **`rfauto-helm` (`67,662` / `105,762` DOFs, `5/41` anc)** | **`1.41+5.28 s`** / **`16.11+9.91 s`** (`846` Cu tets hollowed) | — | vs HFSS 8-pass PB `mean\|dS21\|=0.849 / 0.815 dB` | `passive=True`, `KK=0.999` |

*Highlights from additional 3D benchmarks*:
- **50-pattern 3D pixelated SISL sweep (`LocalPatchSchur3D`, `2,384` DOFs, 16 pixels, `21f`)**: `693.4 ms` precompute + **`882.8 ms` for all 50 full-wave sweeps (`17.66 ms/design`)**, exact parity **`2.563e-15`** vs monolithic 3D FEM.
- **Closed-loop external Gmsh AMR on WR-90 iris**: strictly monotonic growth `1,814 → 2,020 → 2,802 → 4,052` tets (`rel_eta: 0.216 → 0.169`, `max|dS vs HFSS|: 0.273 → 0.237`, `3` anchors per pass).
- **3D `SubdomainSchur3D` (`9,932` DOFs, `gamma=1,693`)**: exact parity `2.941e-14` init / `5.363e-15` single-subdomain update.
- *Full raw methodology, COMSOL single-frequency `bma` anomalies, and polarity notes are published openly in [docs/FIDELITY.md](docs/FIDELITY.md).*

## Measured Algorithmic CPU Benchmarks (Single AMD Ryzen 7 7700, 8C/16T, AVX-512, No GPU)

All binaries are built portably without `target-cpu=native`; SIMD kernels (`AVX-512` / `AVX2+FMA` / `NEON` / scalar) and sparse backends are selected automatically at runtime.

| Benchmark | DOFs | Work | SuperLU FP64 | `rfauto-helm` | Speedup (vs SuperLU) | Worst Error $E_{\max}^{\text{dB}}$ / Rel |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single sweep (`mkl_pardiso`, H=1, 6/402 anc) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **193.65 ms** | **586.4×** | **-93.77 dB** *(5-pt)* |
| Single sweep (`mkl_pardiso`, H=2, 6/402 anc) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **273.89 ms** | **414.6×** | **-221.90 dB** *(5-pt)* |
| Single sweep (`faer_sparse` pure-Rust, H=1) | 28,800 | 201 freqs | 113.56 s *(5-pt)* | **295.90 ms** | **383.8×** | **-93.77 dB** *(5-pt)* |
| Kirby-Logg Rust `p=2` assembly (`1,728` tets) | 12,304 | 1 asm | 1,082.19 ms *(py)* | **18.29 ms** *(Rust)* | **59.2×** | `<= 1e-13` |

*Note*: On the 28.8k-DOF × 201f benchmark, a steady-state tuned MKL PARDISO `phase=22` reuse baseline takes ~`2.39 s`. **Real 3D `p=2` out-of-process shootout vs live `NGSolve 6.2.2607` (51 freqs, `rfauto-contract` arbitrated `PASS`)**: WR-90 `50 Ω` (`6,260` free DOFs): `rfauto-helm` **`0.183 s`** (3/51 anchors, `max|dS|=1.02e-3`) vs `NGSolve` `214.78 s` (`max|dS|=5.71e-4`, **1,171×**); Parallel-Plate TEM `Z0≈30.1 vs 50 Ω`: `rfauto-helm` **`0.056 s`** (`1,786` DOFs, `5.68e-4`, **1,682×**) / **`0.123 s`** (`4,588` DOFs, `3.19e-5`, **761×**) vs `NGSolve` `93.58 s` (`1.56e-6`).

## Universal Default-ON vs Opt-In Specialized Plugins (v2.17.0 — 19 Total)

Universal optimizations run by default for every device (mathematically lossless or guarded with automatic exact fallback); `14` specialized domain accelerators remain strictly **OFF by default** and are surfaced via the read-only detector `recommend_plugins(ProblemDescriptor)` or listed via `rfauto-helm plugins --json`.

| Category | Plugin | Default | Purpose |
| :--- | :--- | :---: | :--- |
| Universal | `fast_sparse_waveport` | **ON** | Sparse shift-invert 2D `p=2` waveport eigensolver with cross-section dedup |
| Universal | `multimode_bordered_waveport` | **ON** | Sparse bordered rank-1 multi-mode waveport coupling (zero dense fill) |
| Universal | `p2_mirror_symmetry_folding` | **ON** | Algebraically gated 1/2/3-plane PEC/PMC parity folding for 3D `p=2` Nedelec FEM |
| Universal | `rust_p2_topology_axpby` | **ON** | Portable Rust `rayon` `p=2` topology extraction, CSR slicing & split-SoA `axpby` |
| Universal | `guarded_fp32_anchor_auto` | **ON** | Auto `complex64` anchor factorization + FP64 IR with automatic `complex128` fallback |
| Specialized | `goal_oriented_dwr_amr` | OFF | Conforming 3D NVB refinement guided by cascadic `p=1->p=2` reciprocal DWR & multi-pass `MaxDeltaS` AMR |
| Specialized | `huray_conductor_loss` | OFF | Huray snowball surface roughness and finite-thickness `coth` conductor impedance |
| Specialized | `radiation_ntff_3d` | OFF | 3D Huygens-box NTFF far-field, directivity, realized gain, and axial ratio |
| Specialized | `layout_neutral_bridge` | OFF | Clean-room GDSII/OASIS/KiCad/IPC-2581/Gerber/DXF -> `LayoutDesignIR` -> `spade` 2D CDT + Dompierre 3D |
| Specialized | `adaptive_hp_local` | OFF | Conformal hybrid `p=1/p=2` `H(curl)` subsystem slicing around hot tetrahedra |
| Specialized | `curved_isoparametric_tet` | OFF | 10-node isoparametric curved quadratic tetrahedra with positive-weight 24-pt order-6 quadrature & 12-pt surface mass |
| Specialized | `febi_radiation_truncation` | OFF | Full-vector tangential RWG FE-BI & `rayon` octree ACA (`H2` gated to `>= 8000` edges) radiation truncation |
| Specialized | `nonlinear_dispersive_eigen` | OFF | Sparse Krylov-CORK & contour FEAST nonlinear dispersive/lossy eigensolver |
| Specialized | `prism_2p5d_board_solver` | OFF | Board-level 2.5D conforming prism FEM (Snap-Rounding, Voronoi LFS, GSTC copper, Ruiz `c32/c64` GMRES-IR, `.rfjit`) |
| Specialized | `affine_rational_krylov_rom` | OFF | DC-anchored real-orthogonal affine rational Krylov sweep + Complex Poynting audit + passive SPICE `.subckt` |
| Specialized | `piecewise_harmonic_balance` | OFF | Multi-port 1-tone/2-tone Piecewise Harmonic Balance (OSDI v0.3/v0.4, Doherty/balanced PA, autonomous OSC) + Load-Pull & adjoint |
| Specialized | `pixel_schur_3d` | OFF | Exact 3D Local Patch & Differentiable Pixel Schur reanalysis engine (`solve-pixel`, non-reciprocal adjoint exact) |
| Specialized | `electro_thermal` | OFF | Same-mesh pure-Rust `P1` steady/transient/radiation thermal conduction + Robin convection (`solve-thermal`) |
| Specialized | `ddm_3d` | OFF | 3D Domain Decomposition (`SubdomainSchur3D`, balanced `ORASDDMSolver3D`, `EliminationTreeSchur3D`, `solve-ddm`) |

## Key Capabilities in v2.17.0

| Pillar (`v2.17.0`) | Key Upgrade |
| :--- | :--- |
| **Agent-Native, v3.4 Credibility & RX 9070 XT Audit (`v2.17.0`)** | Added Rust thread-budget hard limits, `limits.py` error/payload envelopes, PID+UUID atomic LRU `.rfjit.op`, `--dry-run`, `batch-eval --stream-ndjson`, MCP `--profile compact` (5 tools, `92.4%` reduction), `--contract-mask` closure, `loss_waterfall`, `model_validity` radar, `--worst-case-corner`, and `--baseline` `regression_diff`; fixed v3.4 H1–H5/X1/X2/Gold-7, clean wheel packaging, bundled specs, FE-BI/board `--backend`, TE `--renorm-ohm`, on-demand `--order 1|mixed|2`, Windows cores, Linux `libmkl_rt.so.3`, and STRUMPACK `disable_gpu` / default `none`+`complex128` / post-update IR residual / `libstrumpack.so.8.1` / MKL priority (`cargo test 62/62`, `pytest 351/351`). |
| **CI Hardening, Boundary Slit Fix & Lock-Free `.rfjit.op` (`v2.16.1`)** | Aligned `clean_layout_polygons_rs` `grid_m` (`1e-6 -> 1e-9`) and snapped sub-micron PSLG boundary vertices flush onto domain walls (preserving `>= 10 µm` clearances), shrinking no-MKL `kicad_blind_via` (`spade`) from `6,477` tris / `116,626` tets / OOM to **`262` tris / `4,638` tets / `1,636.6 MB` RSS / `5.14 s`** (`max_sv=0.997836`). Added deterministic `spla.eigs(..., rng=...)`, 2-pass MGS projector in `symmetry_p2.py`, `not cfg.deterministic` guard in `sweep_engine.py`, unified 8-key thread lock + `openblas_*64_`, runnable `python -m rfauto_helm.cli`, lock-free `.rfjit.op` hotbox sidecar (`1,932.05 ms -> 43.29 ms` no-MKL warm hit, `rel_s=rel_x=0.0`), and `macos-15` CI/Release migration. |
| **FE-BI 60k Acceleration & Conformal Floquet Grid (`v2.16.0`)** | Eliminated MKL-vs-`rayon` matvec contention (`HMatrixStorage::matvec` sequential + zero-alloc scratch for `n_edges <= 8192`, `kr.sin_cos()`) and added Greedy RB + second-order Galerkin-Roussopoulos dual-gate skipping (`bw_frac <= 0.26` guard, tail-certified real-axis Chebyshev `Delta_Y11` with `5/5` seed op cache hits, worst-skip exact-operator audit), cutting unloaded 60,422-DOF 21f FE-BI `8.5–10.5 GHz` **`48.00 s -> 21.41 s`** (`2.24×` vs brute / `2.36×` vs `50.56 s`, `exact=6, skip=15`, `E_max_dB=-123.05 dB`, `var_s=5.25e-4`, `peak_rss=2670.3 MB`) and `9.0–10.0 GHz` **`45.28 s -> 18.12 s`** (`2.50×`, `E_max_dB=-147.46 dB`). Added `conformal_patch_grid=True` in `floquet.py` (`ms_ring_patch`, `ring_w=0.4910 mm`, `inv=0, unmatch=0, max_sv <= 1 + 1e-12`) and fixed `combline_cavity`/`fdfd_2p5d` Z-mirror symmetry (`FSV_GDM: 0.548 -> 0.017`, `E_max_dB: -1.31 -> -24.45 dB`). |
| **Plugin Architecture & Heavyweight Physics (`v2.15.0`–`v2.15.1`)** | 4 lazy `entry_points`-backed registries (`backends`, `importers`, `hb_devices`, `solvers`) with zero eager GPU/MKL imports, diagnostic warnings on broken EPs, aligned CAM importer extensions, factory-EP `is_available()` probing, modular `rfauto_helm.cli/` package, and opt-in `solve-pixel`/`solve-thermal`/`solve-ddm` + honest `strumpack_rocm` (`available=False`, `interface_only=True`). |
| **Rust Safety, Non-Reciprocal Adjoint & DDM/Thermal Hardening (`v2.15.1`)** | Bounds-checked CSR/CSC validation (`PyValueError` instead of panic) in `oras_ddm.rs` and `strumpack_bridge.rs`; exact non-reciprocal `G_bp` forward + adjoint solve in `diff_pixel_schur.py`; `use_rust` passthrough, zero-volume tet skip, and pure-Neumann singularity rejection in `electro_thermal.py`; unified 1D/2D balanced `ORASDDMSolver3D.apply_precond`, preserved `M_mass`/`alpha_2` on rebuild, and label-safe `EliminationTreeSchur3D.mark_dirty`; strict CLI validation and `allow_nan=False` JSON (`schema_version: "3.0"`). |
| **2.5D Port/FE-BI/Coax Hardening (`v2.14.0`)** | Full-width P2 distributed vertical current sheets, flush 2D QTEM edge-port reuse, thick-air `p_z=2` with copper transition splits, `max_tris` cap; 4-stage lossless FE-BI acceleration (P0–P3); coax `curved_p2=True` parity skip threshold `1e-11` and Floquet `patch_rects_xz` multi-rect/ring patches. |

### Previous Highlights (`v2.12.0`–`v2.13.0`)
| **Multi-Pass `MaxDeltaS` 3D AMR & `layout_ir` Fixes (`v2.12.0`)** | Added `run_adaptive_max_delta_s_3d()` (`solve-geom --max-delta-s --max-amr-passes`) reusing Rust `H(curl)` + NVB; forwarded `port_kind`, `orientation`, `ref_y_m` through `from_json` & `plugin.py`, expanded `schema --target geom`, constrained horizontal lumped port rectangles in 2D PSLG with thick-copper subtraction, and raised loud `ValueError` on unmatched `lumped_rlc`. |
| **Curved `tet10` `Z0` Renorm & Vectorized Jacobian (`v2.12.0`)** | Fixed `CoaxOGridSpec(z_ref_ohm=..., curved_p2=True)` to compute true curved coax modal `Z0` and enable `port_renorm_enabled=(True, True)` for genuine Kurokawa mismatch reflection; vectorized 24-pt order-6 Jacobian determinant barrier across `(N, 24, 3, 3)` (`< 1e-14` parity). |
| **FE-BI Speedup, Materials Audit & 13-Tool MCP Parity (`v2.12.0`–`v2.13.0`)** | Gated `build_h2_nested_representation` to `n_edges >= 8000`; pinned FE-BI anchor cache against LRU eviction; wired `validate_material_passivity_causality` into 3D/2.5D dispersive/roughness setup (zero silent clamping); added `benchmark --f-start --f-stop`; renamed `recognized_plugins`; pruned ~1,180L dead code (`UNUSED_PYO3=0`); synced CLI flags across all `13` MCP tools. |

### Previous Highlights (`v2.7.0`–`v2.9.0`)
| **Windows Non-ASCII / Chinese Path Hardening (`IO-01`)** | Binary-stream `write_matrix_market`/`read_matrix_market` & `write_sparse_hdf5`/`read_sparse_hdf5`, Win32 `GetShortPathNameW` + ASCII temp fallback in `mkl_bridge.rs:configure_ooc_env`, and UTF-8 BOM `\u{feff}` stripping in `mesh_io.rs`. |
| **Honest Timing Breakdown & Slab-Based Rank-Truncated RB (`EM-01`)** | Added `t_template_setup_s`, `t_anchor_solve_s`, `t_hermite_s`, `t_rb_update_s`, `t_pole_scan_s`, `t_postprocess_s` to `SweepAccounting`; 64-col Fortran slabs replace 2x doubling buffers; Gram/pivoted-QR rank truncation drops redundant columns (`sigma <= 1e-13 * sigma_max`); real-valued CSR fast path in Rust `csr_spmm_soa_complex128`; `inv_norm_est` peak detection kills 96 dense SVDs; incremental RHS cache; slim `live_cap=1` MKL pool eviction. |
| **External `.msh` Multi-Port Usability & `0.0 Hz` DC Port Fix (`EM-01`/`EM-02`)** | NaN/Inf-safe eigenvalue filtering in `waveport_2d_fem.py`; `f_lo_port = max(f_lo, 1e-3 * f_hi, 1e6)` prevents DC corruption; canonical multipole polarity even when `align_dir=None` centered on signal island; topological outer-perimeter ground-vs-signal selection + `z_consistency_rel`; `terminate_lumped_ports` Schur cascade & `audit_external_mesh_and_ports` in `solve-mesh`. |
| **Strict Config Coercion, Extrapolation Flags & CLI `--json` Hygiene** | Added `coerce_bool` & `SolverConfig` validations, `hf_extrapolated` warning + monotonic frequency checks in `piecewise_hb.py` & `smd_schur_cascade.py`, `--help --json` returning `ok: true`, exception envelope in `_dispatch_command`, `pid_raw >= 1`, arbitrary-N `layout_ir` schema, and `schema --target mesh`. |

### Previous Highlights (`v2.4.0`–`v2.6.0`)
- **FE-BI bounded LRU & sparse-bordered `MKLPardisoBorderedSchur`, RWG CMA, analytic curved `p=2`, 128-port TIMOR, Twiss-Bosma noise, Doherty/Balanced PA Load-Pull + PTV noise & declarative 3D adjoint (`v2.6.0`)**: `60,422`-DOF patch anchor **2.47x** faster (`rel_err = 5.50e-14`), `cma_rwg.py` (`--cma`), `--curved-p2` (`n_inverted == 0`), `solve-board --noise-out`, `solve-hb --noise-out`, `plugin.py` `mode="hb"`, and `spec["adjoint_modes"]`.

### Previous Highlights (`v2.4.0`–`v2.5.0`)
- **Multi-step symmetric Ruiz equilibration & sticky `complex128` (`v2.5.0`)**: pre-factorization `dyn_ratio > 1e11` promotion (`n_fp64_promotions`, zero `c64` warnings), recycled FE-BI Krylov (`1.69×` MKL / `2.17×` `faer`), conformal `--hybrid-hp` (`-25.14%` DOFs), 5-wall Huygens `+y -> +z` far-field, and phase-referenced PHD / X-parameters (`--xparam-out`).
- **Exact Woodbury Anchor-Schur FE-BI, 3D N-port `layout_ir`, RLC/Backdrill & Bit-Exact `--deterministic` (`v2.4.0`)**: `60,422`-DOF FE-BI patch (`0.96%` `f0`, `0.155 dB` `D`, `0.25 dB` `F/B` vs `openEMS v0.37`), local PMC edge-port collars, `i_overlay` unioned halos (`102k–134k -> 12.9k–14.1k` tets), auto `c32_gmres_ir` (`-27.4%` heap), dual-`asmhemt.osdi` push-pull PA (`0.059 / 0.123 dB` IM3 vs `ngspice-46`), and Platzker NDF (`--ndf-out`).

### Previous Highlights (`v2.3.0` and earlier)
- **Clean-Room CAM Polygon Reconstruction (Gerber RS-274X/X2, Excellon `.drl`, ASCII DXF), Exact `i_overlay` CAD-vs-CAM Equivalence (`cam-equiv`), Kurokawa `Z0` Renorm, Pure Standard SPICE ROM, 2D Sphere Far-Field & 12-Tool MCP Parity (`v2.3.0`, `C-230HELM-CAM-EQUIV`)**:
  - **Raster-Free CAM Reconstruction & `cam-equiv` Geometric + DC-LVS Referee (`layout_boolean.rs`, `layout_importers.py`, `cli.py`, `mcp_server.py`)**: adds Rust PyO3 kernels `polygon_xor_and_hausdorff_rs` and `extract_dc_net_connectivity_rs` (`74` active PyO3 exports / `0` unused); reconstructs exact copper polygons + holes from **Gerber RS-274X/X2** (`%ADD` `C/R/O/P`, `ast`-safe `%AM` macros, sequential `%LPD*%`/`%LPC*%` antipad subtraction, `G74` 4-candidate & `G75` arcs, `G36/G37` regions, `.gbrjob`), **Excellon `.drl`** (PTH/NPTH + `G85` slots), and **ASCII DXF** closed loops (`$INSUNITS`, bulge `LWPOLYLINE`, chained `LINE`+`ARC` + holes) across `solve-board`, `mesh-gen`, `solve-geom`, and `eigen --layout-file`; exposes CLI `rfauto-helm cam-equiv` and MCP `helm_verify_cam_equiv` catching `25.4x`/`1000x` unit errors, mirror chirality flips (`det = -1`), missing layers, `> tol` Hausdorff offsets, and plated-via DC LVS shorts/opens/port-swaps.
  - **Precision, Interop, Honest Naming & 12-Tool MCP Parity (`H-1`..`H-5`, `H-F1`/`H-F2`)**: applies exact Kurokawa power-wave reference-impedance scaling (`port_modal_z0_ohms -> port_z0_ohms` / `port_z0_ohm`) in `PrismBoardModel` (`95 Ω` line reports true `|S11| ~ -9.8 dB` with `0 Hz` DC continuity & exact Poynting balance); models finite-width `stripline_50ohm` with lateral fringing & `b_ground_spacing_m` alias; exports pure standard Berkeley SPICE (`R`, `C`, 4-node linear `G` VCCS, zero `VALUE={...}`, `< -100 dB` MNA parity with `D != 0`) and renames `check_hamiltonian_passivity` (`2n x 2n` `h_full`); evaluates `max_directivity_dbi` over a `37 × 72` 2D `(theta, phi)` sphere grid with `>= 120°` rear-cone `front_to_back_db`; prunes legacy pre-`i_overlay` fallbacks & `5.58 GB` lazy Gram properties; and expands MCP to **12 tools** (`helm_mesh_gen`, `helm_solve_geom`, `helm_verify_cam_equiv`, plus `helm_solve_board` `spec`/`etch_corners_um`).
- **Q1 Order-of-Magnitude Memory/Speed Reclaim & Q2 Multi-Conductor QTEM, General N-Port `.sNp` Kurokawa Schur, 2-Tone `--z-bb-ohm`/`opt_imd3`, `D != 0` Passive SPICE ROM, `eigen` CORK/FEAST & Clean-Room IPC-2581 Rev B/C XML (`v2.2.0`, `C-220HELM-12M`)**:
  - **Streaming `~0 MB` Board Krylov (`Q <= 11`), Unfilled KiCad `(zone ...)` `i_overlay` Fill, RF-Net/ROI Cropping & Woodbury Sparse Ports (`affine_rational_krylov.py`, `prism_board_solver.py`, `layout_importers.py`, `prism_2p5d.rs`)**: sums untuned 2-terminal SMD `R`/`L`/`C` into `<= 3` affine blocks + merges equal-`alpha` ports (`Q <= 11` vs `185+`), streams residual certification in `~0 MB` (eliminating `5.58 GB` 4D `gram_blocks` + `2.24 GB` `w_blocks`), bypasses `dx_a` & ROM projection when `n_freqs <= 5`, fills unfilled KiCad `(zone ...)` pours via `i_overlay` + RF-Net/ROI auto-cropping, omits 24 non-PML layer vectors, solves 2D QTEM port Laplacians sparsely, and solves dense-port anchors via exact rank-$P$ Woodbury — cutting `kicad_four_channel_rf_frontend` from `5,582.9 MB / 35.47 s` to **`< 350 MB` RSS / `< 3.0 s`** and `microstrip_50ohm` in-proc from `627.9 MB / 2.48 s` to **`~215 MB` RSS (`< 220 MB`) / `~0.62 s` (`< 0.70 s`)**.
  - **Mirrored-Kuhn 3D Patch H-Plane Symmetry, Bounded MKL LRU & Zero-Extra-LU `--farfield` (`rf_mesher.py`, `symmetry_p2.py`, `mkl_pardiso_backend.py`, `sweep_engine.py`, `cli.py`)**: mirrors Kuhn hex-to-6-tet diagonals across `y = 0` so H-plane symmetry folds 3D patch sweeps (`2` subspaces), vectorizes boundary face extraction (`1.48 s -> ms`), drops 4 duplicate `(Q, nnz)` template arrays (`-304 MB`), adds bounded LRU eviction to `MKLPardisoSymbolicPool`, and reuses the solved sweep field in `solve-geom --farfield` (`0` extra `FaerSparseBackend` LU) — cutting `patch_antenna` (+ `--farfield`) from `1,398.8–7,112.0 MB / 9.42–19.63 s` to **`~426 MB` RSS (`< 450 MB`) / `~1.7 s` (`< 2.0 s`)**.
  - **Multi-Conductor QTEM (`cpwg_50ohm`, `diff_microstrip_100ohm`), General N-Port `.sNp` Kurokawa Schur Cascade & Clean-Room IPC-2581 Rev B/C XML (`prism_board_solver.py`, `smd_schur_cascade.py`, `layout_importers.py`)**: adds coplanar-ground `cpwg_50ohm` and 4-port `diff_microstrip_100ohm` QTEM modes; generalizes `--smd-bind` to N-port `.sNp` with per-port Kurokawa `Z0` renormalization + `"smd_pad"` lumped admittance scaling; and integrates clean-room XXE-guarded **IPC-2581 Rev B/C XML** (`solve-board`, `mesh-gen`, `solve-geom`, `eigen --layout-file`).
  - **2-Tone `--z-bb-ohm` / `opt_imd3` / `raw2`, `D != 0` Passive SPICE ROM, `eigen` CLI & 9th MCP Tool `helm_extract_poles_q` (`piecewise_hb.py`, `passive_spice_rom.py`, `nonlinear_eigen.py`, `cli.py`, `mcp_server.py`)**: adds 2-tone baseband termination `--z-bb-ohm`, `imd3_asymmetry_db`, Load-Pull `opt_imd3` & `two_tone_summary` (`raw2`), and custom `y_em` `solve-hb --rfpack`; supports proper `D != 0` direct-feedthrough passive SPICE `.subckt` ROMs; wires sparse CORK/FEAST into `rfauto-helm eigen` and 9th MCP tool `helm_extract_poles_q`; exposes `layout_ports`/`gradients_path` in `helm_solve_board`.
- **RFExam Physics, Memory, Perturbed 3D Slivers, Millisecond SMD Schur, Electro-Thermal OSDI & Differentiable KiCad Patch (`v2.1.0`, `C-210HELM-RFEXAM`)**:
  - **Edge-Graded Microstrip vs `openEMS v0.37` & 2-Plane Board PEC/PMC Symmetry (`IDEA-21`/`77`/`83`, `prism_board_solver.py`, `prism_2p5d.rs`)**: trace-edge singularity grading + 4-layer graded Z stackup fixes `microstrip_50ohm` against blind `openEMS v0.37` (**`E_max = -36.09 dB <= -20 dB`**, **`RFBench FSV GDM = 0.5856 <= 0.60`**, `ADM = 0.0021`); algebraically gated PEC/PMC board mirror folding cuts active subspaces from `4` to `2` (**`2.78×`** speedup, `fold_diff = 1.64e-13`).
  - **WR-90 Memory & Wall-Clock Reclaim (`IDEA-29`, `fdfd_2p5d.py`, `sweep_engine.py`)**: 2-plane (`z` + `x`) mirror symmetry with zero-RHS subspace skip and tightened MKL pool cuts `wr90_waveguide` peak RSS from `401.7 MB` to **`129.2 MB`** (**`3.11×`**) and wall-clock to **`0.632 s`** while maintaining **`E_max = -57.07 dB <= -55 dB`**.
  - **Perturbed 3D Delaunay Sliver Elimination (`IDEA-27`, `delaunay_3d.rs`)**: active-set nonsmooth max-min dihedral smoothing + coplanar 2-2/2-3/3-2/4-4/SPR flips lifts perturbed 3D point clouds from `14.44°` to **`> 20°`** (`20.4°–22.0°`, `n_inverted = 0`, `n_hanging_nodes = 0`) at **`144k–186k tet/s`**.
  - **KiCad SMD Real `.s2p` Cascade, Millisecond N-Port Schur Tuning & Differentiable Layout Patch (`IDEA-23`/`78`/`22`, `smd_schur_cascade.py`, `layout_importers.py`, `prism_board_solver.py`)**: `solve-board --layout-file --smd-bind --smd-tune` binds 2-terminal SMDs to real vendor `.s2p` files or tunable R/L/C via multi-port Schur complement (`0` extra EM re-solves, exact analytical `dS/d(R,L,C)` `< 1e-7` vs 5-pt FD); `--emit-layout-patch` exports DRC-bounded per-segment edge-shift edits with non-mutating copy applier `apply_kicad_layout_patch`.
  - **Electro-Thermal OSDI HB & Load-Pull (`IDEA-24`, `osdi_ffi.rs`, `hb_kernel.rs`, `piecewise_hb.py`)**: `solve-hb --rth-k-per-w --t-amb-c --cth --thermal-topology {foster,cauer}` couples the 5th thermal node `t` to compact Foster/Cauer thermal networks on `asmhemt.osdi` (blind parity vs `ngspice-46`: DC `|ddT| = 2.71e-7 K`, RF 1 GHz `|ddT| = 1.89e-3 K`) and built-in `angelov_hemt`, computing self-heated `T_j`, derated `PAE`/`Pout`, and single-LU electro-thermal adjoints (`5-pt FD` `9.67e-14..2.63e-10 < 1e-5`).
  - **Complete Antenna Far-Field, `--deterministic` & `.s<N>p` Auto-Suffix (`IDEA-82`/`80`/`52`, `huygens_ntff_3d.py`, `neutral_contract.py`, `rfpack.py`)**: `solve-geom --farfield` exports `gain_dbi`, `realized_gain_dbi`, `rad_efficiency` (`0.9366` on 10 GHz RO4350B patch, `D=7.16 dBi`, `G=6.88 dBi`, `F/B=14.43 dB`, `AR=60.11 dB`), `front_to_back_db`, and `axial_ratio_db` into JSON & `.rfpack.zip` (`manifest.schema_version = "1.0"`); `--deterministic` enforces bit-reproducible SHA-256 hashes; mismatched `--out foo.s2p` auto-normalizes to `.s<N>p` on disk and in `.rfpack.zip`.
- **Clean-Room OSDI v0.3/v0.4 Dynamic Loader, External `.sNp`, Smith-Chart Load-Pull & FAER Bounded LRU (`v2.0.0` Wave B, `osdi_ffi.rs`, `hb_kernel.rs`, `sparse_lu_faer.rs`, `piecewise_hb.py`, `report_html.py`)**: Apache-2.0 clean-room `#[repr(C)]` `libloading` loader (`inspect_osdi_library_rs`, `72` active PyO3 exports / `0` unused, zero copied SemiMod/OpenVAF code) supporting `v0.3/240B`, `v0.4/312B`, and `v0.4/328B` descriptors, `OSDI_LOG` sink binding, collapsible internal nodes, optional thermal terminals, and `lim_rhs == 0` exact-Jacobian enforcement via generalized `HbDeviceEvaluator` (`--osdi-lib`, `--osdi-model`, `--osdi-params`, `--em-snp`). Outward-BFS + tangent-continuation Smith-chart Load-Pull (`solve_hb_load_pull_rs`) converges smoothly to `|Gamma_L| = 0.90`, computes exact single-LU `grad_{Gamma_L}` including `dG_L/d(Re/Im Gamma_L)` (`< 1e-5` vs 5-pt FD), exposes the 8th MCP tool `helm_load_pull`, exports `.rfpack.zip` `load_pull_receipt.json`, and renders zero-CDN Loop Bench inline-SVG Smith-chart HTML reports (`--load-pull --report`). `FaerSparseSymbolicPool` replaces unbounded slot storage with bounded LRU eviction (`max_live_slots = 2`, `>= 4×` multi-anchor RSS drop) alongside single-symbolic/single-LU reuse in `prism_board_solver.py`.
- **Dirty KiCad/GDSII/OASIS `i_overlay` Exact Boolean Cleaning, SMD `R`/`L`/`C`, Auto-Ports, Parallel 3D Delaunay/CDT-3D, Boundary-Only Curved `P2` & QTEM/WR-90 Physics Fixes (`v2.0.0` Wave C, `layout_boolean.rs`, `delaunay_3d.rs`, `curved_tet_p2.py`, `layout_importers.py`, `prism_board_solver.py`, `fdfd_2p5d.py`)**: pure-Rust `i_overlay = "9.5"` (`i64` nm grid) cleans raw KiCad v5–v10 boards (per-`(layer, net)` `Union`, nested keyhole holes, round-cap traces/arcs, keepout & non-same-net via antipad `Difference`, 2-terminal SMD `R`/`L`/`C`, net-aware auto-ports -> `solve-board --layout-file --ports-out` & `.rfpack.zip` `layout_ports.json`, `17` registered payloads, `manifest.schema_version = "1.0"`). Zero-unsafe `rayon` + `robust 1.2` parallel 3D Delaunay/CDT-3D (`tetrahedralize_3d_delaunay_rs`, 3D Hilbert SFC bucketing, CDT boundary recovery, 2-3/3-2/SPR flips + normal-push smoothing, `min_dihedral > 15°`, `n_inverted = 0`, `n_hanging_nodes = 0` via `O(N)` voxel audit, WR-90 `E_max < -50 dB`) pairs with strictly boundary-only cylinder/plane `P2` projection (`>= 10×` cylindrical cavity error drop, `0` interior direct projections, positive-weight 24-pt order-6 `det(J) > 0` guard). Exact inhomogeneous 2D QTEM port matching fixes `microstrip_50ohm` low-frequency reflection (`1..10 GHz` `max|S11| < -22 dB`, `min|S21| > -0.10 dB`) and refined `wr90_waveguide` achieves `E_max = -57.24 dB < -50 dB`.
- **Pure-Rust Tree-Cotree Spanning Forest & Discrete Cohomology `beta_1` Cuts (`v1.8.1`, Wave 3 / `ABS-001b`, `ephi_asm.rs`, `solver/tree_cotree.py`, `affine_rational_krylov.py`)**: clean-room `compute_tree_cotree_gauge_rs` (zero Gmsh/GPL/OpenMP) constructs a deterministic PEC-anchored spanning forest $T$ via Union-Find and extracts an exact signed integer 1-cocycle basis of relative discrete cohomology $H^1(K, K_{\text{PEC}})$ via sparse Markowitz elimination over $\mathbb{F}_p$ ($p = 10^9 + 7$, rational-reconstruction fallback + exact `i128` $d_1 h_k = 0$ verification + negative-index guards). Emits `dc_topology` in CLI `rfauto-helm solve-board --json` and MCP `helm_solve_board` (`stripline_50ohm`: `0.046 ms`).
- **Clean-Room Multi-Port Piecewise Harmonic Balance & 1-Solve Layout Adjoint (`v1.8.0`, Wave 2 / `C-180-HB`, `hb_kernel.rs`, `piecewise_hb.py`)**: couples DC-anchored `Y_EM(k*omega_0)` (`k = 0..H` single-tone & genuine 2-tone quasi-periodic `k1*f1 + k2*f2`, strictly enforcing `k = 0`) from live `PrismBoardModel` matching networks (`dc_s_matrix()` direct DC) or `--spec <json>` to built-in analytical Shockley Schottky diode (SPICE-identical depletion `C_j`, `R_s`) and 2-port Angelov tanh RF HEMT (exact-charge nonlinear `C_gs`/`C_gd`, gate clamp, `R_s`) and clean-room OSDI v0.3/v0.4 dynamic compact models (`--osdi-lib`, added in `v2.0.0`) via joint Source Stepping + Damped Newton + Residual-Guarded Anderson acceleration (`<= 1e-11`, analytical Jacobian `3.15e-11` vs 5-pt FD; `hemt_pa_match` `0.62 ms`, `diode_mixer_match` `0.14 ms`; X-band PA `Gain = 15.16 dB`, `PAE = 27.62%`, `P1dB = 17.48 dBm`), backpropagating exact 1-solve transpose layout adjoints (`dPout/dp = 1.97e-8`, `dPAE/dp = 1.93e-8`, `dP1dB/dp = 2.08e-8`, `dIMD3/dp = 2.33e-8` vs 5-pt FD, guarded against non-finite singular LU) through CLI `rfauto-helm solve-hb`, 7th MCP tool `helm_solve_hb`, and `.rfpack.zip` `hb_receipt.json` (`manifest.schema_version = "1.0"`).
- **Pure-Math & Geometry Convergence Acceleration (`v1.7.0`, Wave 1; audited in `v1.8.1`)**: `O(N^2)` half-gap + incident-circumradius Step-0 sizing (`compute_voronoi_lfs_sizing_rs`, `0.283 ms`, `44.3×` slit/far contrast, far/slit area `117.95× → 143.80×` with `min_ang = 22.12°`, NOT Amenta-Bern medial axis; `ABS-013` electrostatic prior pruned in `v1.8.1` due to zero solver consumer), cascadic `p=1→p=2` Reciprocal DWR + Rust NVB (`extra_adjoint_lu_count = 0` via $A^T=A$, strict `bilin_dot`, skips coarse `p=2` LU while assembling coarse `p=2` for lifted residual, **`2.47–2.72×`** speedup vs uniform fine `p=2` with **`-73.4%`** DOFs and `max|dS| = 0.0211` vs coarse `0.0821` = `3.89×` error drop), exact `r×r` Gram/QR full-order residual (**`20.69×`** vs SpMM, `2.87e-12 < 1e-11`) + Loewner/passivity-breach anchor selection + pre-flight-probed fixed-topology `prefix_v_real` reuse (**`2.54×`** stripline; `70%` hit / `1 vs 4` facs on `[V(p0),V(p1)]` archive; stale high-Dk Si prefix discarded cleanly at `1.13×` vs cold instead of `5.45×`), zero-extra-solve reciprocal adjoint region sensitivity attribution ranking (`89.06 ms` across 12 regions, sum err `5.60e-14`, 5-pt FD `3.64e-8`), complex-frequency artificial damping homotopy (`alpha → 0.0` with consistent damped gradient + mandatory real-axis Poynting signoff `7.63e-13`, `|S11|^2: 0.7308 → 0.2417`), 2.5D DRC + Rust ALE-CBF barrier guard (`det_ratio >= 0.25`), `±15 µm` 3-corner etch Minimax verified on `3` independently rebuilt meshes (`0.9702 → 0.9683`, `corner_manifest.json`), and `solver_hints.json` + wide-window FSI early-kill wired into `solve-board`, `solve-geom`, `mesh-gen`, MCP `helm_solve_board`, and `sweep_engine.py`.
- **Board-Level 2.5D Triangular Prism FEM, Dual-Sided GSTC, Ruiz `c32`/`c64` GMRES-IR & Schur Hotbox (`prism_2p5d.rs`, `gstc_thin_copper.rs`, `csc_ruiz.rs`, `schur_hotbox.rs`, `prism_board_solver.py`, `T01`–`T10`)**: cross-layer 2D Snap-Rounding (`2 µm` snapping `0.8 µm` misalignment -> `min_angle = 22.74° >= 22°`, `q = 1.8` grading) extruded into conforming `(p_xy=2, p_z=1)`/`(p_xy=2, p_z=2)` prisms with exact slit-manifold de Rham (`2.19e-16`), cancellation-free `1e-3 Hz..100 GHz` odd/even GSTC thin copper + asymmetric causal Huray roughness (`1.99e-14`), exact upper-CSC complex symmetry (`||A - A^T||_inf == 0.0`), symmetric Ruiz equilibration + `c32`/`c64` GMRES-IR (`1` step, `3.13e-25` on `cond = 1.06e22`), analytic phase accuracy (`0.157%` stripline / `0.255%` WR-90 `< 0.3%`), zero-extra-solve buffer-ring reciprocal gradients (`3.65e-8` vs 5-pt FD), Woodbury (`1.43e-14`) & `mkl_pardiso_iparm35`/`faer_sparse_schur` hotbox (`<= 3.71e-14`), `0 Hz..20 GHz` Djordjevic-Sarkar (`f_a = 1 kHz`) DC-anchored Krylov (`6` factorizations, `31.8 ms` online, `2.98e-14` midpoint error), online Complex Poynting audit (`7.17e-15`, `poynting_audit.json`, catching thin-PML leakage `0.185`), and strictly opt-in half-size Hamiltonian certified passive `G-C` SPICE `.subckt` (`fit = 1.01%`, `0` crossings, `max_sv = 0.9963`, diode transient stable; never mutates `.sNp`). Wired into `rfauto-helm solve-board`, MCP `helm_solve_board`, and `sweep_engine.py` (`prism_krylov`).
- **Kirby-Logg Reference-Tensor `p=2` Contraction & 9-Scalar Non-Reciprocal Rust Assemblers (`assembly_p2.rs`, `curved_p2.rs`, `surface_asm.rs`)**: L1-resident reference tensors (`T_mass` `6×210`, `T_curl` `6×105`, plus full 9-scalar asymmetric complex $3\times 3$ tensors at `<= 5.43e-16`) with stack arrays and runtime AVX-512/AVX2+FMA/NEON dispatch deliver **59.2×** speedup vs the Python 36-pt Duffy reference (`18.29 ms` MT vs `1082.19 ms`, `<= 1e-13`), paired with analytic 6-scalar 3D `p=2` shape derivatives, 24-pt order-6 positive-weight curved isoparametric tets (`21.3×`, `155.0×` cylindrical cavity `TM010` error reduction), and `rayon` offloading for 3D surface mass, 2D waveport modal RHS (**57.2×**), 7-pt Dunavant Huygens extraction (**168.2×**), and 4-pt Keast EPR (**3,103.5×**).
- **Autonomous Clean-Room RF Mesher (`rf_mesher.rs`) & Pure-Stdlib GDSII/OASIS/KiCad CLI Wiring (`io/layout_importers.py`)**: zero-GPL Rust meshing combining `spade = "2.15"` (`MIT OR Apache-2.0`) 2D CDT + Ruppert refinement with Dompierre prism-to-3-tet extrusion for waveguides/irises (mirror-symmetric), `17–35 µm` thin-copper multilayer microstrip/SISL + 45° mitered `TracePoly` + `CircularAntipad` + 16-sided cylindrical `ViaCyl`, CFD butterfly O-Grid coax (`max|S11|=-65.56 dB`, `min|S21|=1.000000`), and 10 GHz 3D rectangular microstrip patch antennas (`min|S11|=-28.14 dB`, `f0` within `4–5%` of Balanis with monotone convergence, `D0=7.16–7.90 dBi @ 0°` + 4×4 beam steering). Hierarchical GDSII, SEMI P39 OASIS subset, and KiCad `.kicad_pcb` files wire directly into `rfauto-helm mesh-gen --layout-file` and `solve-geom --layout-file`. Arbitrary complex 3D STEP/IGES CAD remains external via Gmsh v4.1 `.msh` (`rfauto-helm solve-mesh`).
- **Full-Vector RWG FE-BI ACA/$\mathcal{H}^2$, Scalable Sparse Solvers & `pardiso_64` + OOC**: Rust `rayon` Wilton/Duffy RWG FE-BI (`febi_aca.rs`, `bc_kind="febi"`) cuts 10 GHz patch antenna air-box tets by **`63.4%`** and total free DOFs by **`56.9%`** (`60,706 -> 26,174`, `D0=6.36 dBi @ 0°`); two-channel 2nd-order Robin ORAS-DDM + GenEO (`oras_ddm.rs`) solves **`324,800` DOFs in `9.15 s` at `3.56 GB` peak RSS**; sparse CORK/FEAST solves `100,000`-DOF dispersive cavities in `< 0.5 s`; `iSAM2` dirty-subtree elimination trees deliver **`24.3×`** local updates (`4.66e-15` parity); dynamic `pardiso_64` (`i64`) + Out-of-Core (`iparm[59]=2`, `<= 5.70e-16`) falls back automatically to pure-Rust `faer` (`<= 4.09e-16`).
- **Harmonic PDE ALE Adjoint, Causal Dispersion/Roughness SIBC, 2-Way EM-Thermal-ALE & Etch-Robust Topology**: `harmonic_ale.py` reuses invariant CSR/CSC symbolic LU (`symbolic_reuses > 0`) under Rust ALE-CBF (`min_det >= 0.25`) and Iron Rule 8 pullback invariance with exact non-conjugate bilinear `p=2` shape adjoints (`1.57e-8` vs FD; unconditional non-reciprocal $A^T Y = C$ guard); `fem/materials.py` wires all 4 causal dispersion models (`Djordjevic-Sarkar`, `Debye`, `Lorentz`, `Drude`) + 64-layer Positive-Real `GradientRoughnessConductor` & `CausalHurayConductor` SIBC directly into 3D sweeps (`sigma_max <= 0.980034`); `electro_thermal.py` runs 2-way 3D EM-Thermal-ALE + Robin/transient/radiation/CHT (`100 W` WR-90 `dT=+8.94 °C`, `df0=+0.394 MHz`); `diff_pixel_schur.py` runs `±15 µm` 3-field etch-robust topology optimization (`9.61e-7` adjoint, `DRC=True`).
- **Built-In RF Archetypes, Unified `sweep_engine.py`, Atomic `.rfjit.op` Cache & Neutral Interchange**: built-in 3D/2.5D archetypes (`rect_waveguide_iris`, `multilayer_microstrip`, `coax_ogrid`, `patch_antenna`, `layout_ir`, `floquet_unit_cell`), 2 unified sweep dispatch plugins (`febi`, `prism_krylov`) alongside core `run_frequency_sweep`, multi-process atomic LRU `.rfjit.op` companion caching (`rfjit_cache.py`, `43.29 ms` warm hit), optional zero-LLM stdio MCP server (`rfauto-helm mcp --profile {full,compact}`, 13 full / 5 compact tools including `helm_solve_hb`, `helm_load_pull`, `helm_extract_poles_q`, `helm_mesh_gen`, `helm_solve_geom`, `helm_verify_cam_equiv`, `helm_deembed`), and SHA-256 verified `.rfpack.zip` (`manifest.schema_version = "1.0"`, 17 registered payloads including `poynting_audit.json`, `hb_receipt.json`, `load_pull_receipt.json`, and `layout_ports.json`) + `AccuracyCertificate` (`schema_version = "3.0"`).

## Quickstart

```bash
# 0. Install from GitHub Release wheel or source (not published to PyPI)
# pip install https://github.com/geer1895/rfauto-helm/releases/download/v2.17.0/rfauto_helm-2.17.0-cp311-abi3-win_amd64.whl
# Strongly recommended on x86_64 CPUs: add Intel oneMKL for 2x-6x faster 3D p=2 sweeps (up to 9.4x
# on 60k+ DOF) and 3x-6x lower RAM vs default pure-Rust faer_sparse (tiny <5k DOF runs see ~1.9 s MKL load).
# Auto-detected on both Windows (mkl_rt.3.dll) and Linux (libmkl_rt.so.3):
# pip install "rfauto-helm[cpu-mkl] @ https://github.com/geer1895/rfauto-helm/releases/download/v2.17.0/rfauto_helm-2.17.0-cp311-abi3-win_amd64.whl"
# pip install "rfauto-helm[cpu-mkl] @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"
# Optional NVIDIA CUDA GPU (nvmath-python cuDSS direct LU; verify active backend via `rfauto-helm info --json`):
# pip install "rfauto-helm[gpu] @ git+https://github.com/geer1895/rfauto-helm.git@v2.17.0"
# Or build the Rust core extension locally (portable CPU stack, zero OpenMP)
maturin develop --release

# 3D basis order & HFSS-aligned accuracy tip:
#   --order 1      fast coarse preview (order-1 Whitney edges only; large error on resonant patches)
#   --order mixed  true on-demand conformal hybrid p=1/p=2 (alias: --hybrid-hp; p=2 on dielectric/ports, p=1 in far-field air)
#   --order 2      full 2nd-order signoff (default); pair with --max-delta-s 0.02 --renorm-ohm 50 for HFSS parity
#   Note: patch_antenna defaults to enclosure_kind='abc' (f0 ~2% above 'febi'); heavy --adjoint / AMR cost extra time & RAM
#   (e.g. 4-pass patch AMR: ~46 s / 4.1 GB with [cpu-mkl], >50 GB without MKL).

# 1. Check detected hardware/backends, plugins, CLI --spec JSON schemas, and built-in self-test
rfauto-helm info --json
rfauto-helm plugins --json
rfauto-helm schema --target all
rfauto-helm self-test --json

# 2. Board-level 2.5D prism sweep (bundled spec fallback works even from a wheel-only empty directory)
rfauto-helm solve-board --case stripline_50ohm --f-start 0 --f-stop 20e9 --n-freqs 51 --out board.s2p --poynting-out poynting_audit.json --spice-out board.subckt --adjoint --deterministic --rfpack board.rfpack.zip --json
rfauto-helm solve-board --spec examples/specs/board_microstrip_min.json --f-start 0 --f-stop 10e9 --n-freqs 11 --json
# With your own KiCad PCB + SMD .s2p files:
# rfauto-helm solve-board --layout-file board.kicad_pcb --smd-bind C1=cap.s2p --smd-bind L1=3.3nH --smd-tune --adjoint --sensitivity-map sens.json --emit-layout-patch patch.json --f-start 0 --f-stop 6e9 --n-freqs 11 --ports-out layout_ports.json --rfpack board.rfpack.zip --json

# 3. Clean-room multi-port Piecewise HB (--pin-sweep and --load-pull are separate modes)
# Power sweep + 2-tone + adjoint:
rfauto-helm solve-hb --case hemt_pa_match --f0-ghz 3.5 --n-harmonics 5 --pin-dbm 6.0 --rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --pin-sweep -16:18:4 --two-tone-df-mhz 10 --adjoint --rfpack hb.rfpack.zip --json
# Smith-chart Load-Pull + HTML report (tangent adjoint sensitivities computed automatically):
rfauto-helm solve-hb --case hemt_pa_match --f0-ghz 3.5 --n-harmonics 5 --pin-dbm 6.0 --rth-k-per-w 25 --t-amb-c 27 --cth 1e-7 --two-tone-df-mhz 10 --load-pull --report load_pull.html --rfpack hb_lp.rfpack.zip --json
# Or run from the bundled minimal custom Y_EM spec:
rfauto-helm solve-hb --spec examples/specs/hb_diode_min.json --json

# 4. Generate clean-room 3D RF mesh or solve a 3D geometry / 10 GHz patch antenna
rfauto-helm mesh-gen --archetype coax_ogrid --out coax.msh --quality-out qa.json --json
rfauto-helm solve-geom --spec examples/specs/geom_waveguide_min.json --n-freqs 9 --json
rfauto-helm solve-geom --archetype patch_antenna --n-freqs 21 --out patch.s1p --farfield ff.json --rfpack patch.rfpack.zip --json
# Add --adjoint --gradients-out g.json when you need exact ALE sensitivities (adds extra solve time & RAM; fastest with [cpu-mkl]).
# With your own layout/CAM files:
# rfauto-helm mesh-gen --layout-file board.kicad_pcb --out board.msh --quality-out board_qa.json --json
# rfauto-helm cam-equiv board.kicad_pcb cam_gerber_dir/ --tol-hausdorff-um 5.0 --out equiv.json --json

# 5. Run a 101-frequency high-Q sweep or extract complex eigenmodes & unloaded Q_u via sparse CORK/FEAST
rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --adjoint --gradients-out gradients.json --rfpack bundle.rfpack.zip --json
rfauto-helm eigen --case cavity_2p5d --f-start 8.2e9 --f-stop 12.4e9 --n-modes 4 --method cork --out eigen.json --json

# 6. Solve an external Gmsh v4.1 mesh, generate corners, or phase de-embed
rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out mesh.s2p --json
rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json
rfauto-helm deembed out.s2p --delay-ps 12.5 --out out_deembed.s2p --json

# 7. Run 60s public arena benchmark, out-of-process harness, or hardware/plugin probes
python examples/public_arena_60s.py
python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101
rfauto-helm info --json
rfauto-helm plugins --json

# Optional: install physics referee rfauto-contract from GitHub (not published to PyPI)
# pip install "rfauto-contract @ git+https://github.com/geer1895/rfauto-contract.git@v1.9.1"
```

## Documentation
- [Technical Overview](docs/TECHNICAL_OVERVIEW.md) ([简体中文](docs/TECHNICAL_OVERVIEW_zh.md))
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Mathematical Specification](docs/MATHEMATICAL_SPEC.md)
- [Fidelity & Honest Limitations](docs/FIDELITY.md)
- [Out-of-Process Benchmark Harness Spec](docs/BENCHMARKS_HARNESS_SPEC.md)
- [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Third-Party Licenses](THIRD_PARTY_LICENSES.md)

## Release Notes

Release Notes: `rfauto-helm v2.17.0` (Cargo `2.17.0`) delivers Agent-Native hardening (Rust thread budget, `limits.py`, atomic LRU `.rfjit.op`, `--dry-run`, `batch-eval --stream-ndjson`, compact 5-tool MCP, `--close-to-contract`, `loss_waterfall`, `model_validity`, `--worst-case-corner`, `--baseline`), v3.4 physical credibility fixes (`H1–H5`, `X1/X2`, `Gold-7`), and RX 9070 XT Round 2/3 & Route B STRUMPACK fixes (clean wheel packaging, bundled specs fallback, FE-BI/board `--backend`, TE `--renorm-ohm`, on-demand `--order 1|mixed|2`, Windows core detection, Linux `libmkl_rt.so.3`, `STRUMPACK_disable_gpu`, default `none`/`complex128`, post-update IR residual with 1-based `ir_iters`, `libstrumpack.so.8.1`, and `mkl_pardiso` priority ahead of `strumpack_rocm`). Current version: `v2.17.0` (`77` PyO3 exports: `70` fn + `7` class; `19` plugins `5+14`; `13` full / `5` compact MCP tools; `cargo test 62/62`, `pytest 351/351`).
