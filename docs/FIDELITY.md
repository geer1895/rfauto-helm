# Fidelity, Applicability & Honest Limitations

`rfauto-helm` reports raw solved electromagnetic quantities and exposes residuals directly. It **never** applies silent passivity enforcement or matrix symmetrization before exporting `.sNp`.

## Verified Physical Domains (v2.3.0)
- **Complex-symmetric reciprocal systems ($A^T = A \neq A^H$)**: PML-terminated waveguides, lossy dielectrics, high-$Q$ dual-iris cavities, combline SIBC filters, Djordjevic-Sarkar microstrip filters, 4-port differential vias (mixed-mode `Sdd`/`Scd` verified), and canonical 3D `p=1` / `p=2` hierarchical Nédélec tetrahedral meshes (uniform, interface-graded dielectric slab, and corner-graded inductive-iris cavity filter).
- **Non-reciprocal systems ($A^T \neq A$)**: Automatically detected via $\|A - A^T\|_F / \|A\|_F > 10^{-12}$; disables reciprocal adjoint shortcuts and explicitly solves $A^T y = c$ across `mkl_pardiso` (`mtype=13`, `iparm[11]=2`), pure-Rust `faer_sparse` (`Conj::No`), and `scipy`. Verified on 3-port magnetized ferrite circulator and oblique-scan `FloquetPeriodicOperator`.
- **Partial port excitation (`#314`)**: Skips unexcited RHS columns and marks them `False` in `SolveReceipt.measured_mask` so verifiers like `rfauto-contract` mark reciprocity `OUT_OF_SCOPE` honestly.
- **Geometric morphing (`ALE-CBF`)**: Enforces strict positive Jacobian ratios $\det(J_K) \ge \epsilon \det(J_{K,0})$ on fixed-topology tetrahedra, preserves canonical Whitney 1-form DOFs (Iron Rule 8), and supports exact piecewise-affine cavity-length sweeps and adjoint shape gradients.
- **Signoff accuracy preset (`SolverConfig.high_accuracy()`)**: Uses `hermite_order=2`, `outer_tol=1e-11`, and `GateConfig(tau_abs=1e-5, tau_res=5e-3)`. Across 3D full-wave validation cases, measured sweep-acceleration error $E_{\text{sweep}} = \max |S_{\text{fast}} - S_{\text{direct FP64}}|$ stayed between `9.59e-14` and `5.33e-10` on the same mesh (`T-32`).

## Out-of-Process 3D Reference Benchmarks (AMD Ryzen 7 7700, 8C/16T CPU)
All external solvers were executed strictly out-of-process and exchanged only neutral `.s2p` / JSON data. `max|dS|` denotes the worst-case complex absolute error across all frequencies and matrix entries (not passband averages). Note that COMSOL `Rectangular` Port 2 applies a `180 deg` polarization sign convention on `S21`/`S12` relative to the `+y` integration line used by HFSS, analytical TE10 formulas, and `rfauto-helm`; values below note polarity alignment explicitly.

| Case (Grid / Freqs) | Engine & Mesh Config | Solve / Total Time | Anchors | `max\|dS\|` vs Ref | `d\|S21\|` / `dPh` | `E_sweep` vs Direct FP64 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Parallel-plate TEM (`1–10 GHz`, `51f`, `Z0≈30.1 vs 50Ω`) | Analytical ABCD | — | — | ref | — | — |
| | Ansys HFSS 2025 R1 (`MaxDeltaS=0.005`) | `38.70 s` / `39.58 s` | adaptive | `2.658e-3` (`-51.5 dB`) | `0.004 dB` / `0.15°` | — |
| | COMSOL 6.3 (`8,066` tets) | `17.18 s` / `47.93 s` | — | `2.218e-7` (`-133.1 dB`) | `0.000 dB` / `0.00°` | — |
| | NGSolve 6.2 (`p=2`) | `93.58 s` | — | `1.555e-6` (`-116.2 dB`) | `0.000 dB` / `0.00°` | — |
| | `rfauto-helm` `high_accuracy` (`2,896` DOFs) | `0.074 s` / `0.109 s` | `3/51` | `2.354e-4` (`-72.6 dB`) | `0.000 dB` / `0.01°` | `9.59e-14` |
| WR-90 + alumina slab (`eps_r=9.8`, `8.2–12.4 GHz`, `101f`) | Analytical TE10 ABCD | — | — | ref | — | — |
| | Ansys HFSS 2025 R1 (`MaxDeltaS=0.005`) | `32.35 s` / `32.93 s` | adaptive | `5.371e-3` (`-45.4 dB`) | `0.011 dB` / `0.31°` | — |
| | COMSOL 6.3 (`42,925` tets, `S21` flipped `180°`) | `185.38 s` / `188.70 s` | — | `2.556e-4` (`-71.8 dB`) | `0.001 dB` / `0.01°` | — |
| | `rfauto-helm` `high_accuracy` (`25,336` DOFs) | `0.860 s` / `1.101 s` | `3/101` | `1.095e-3` (`-59.2 dB`) | `0.002 dB` / `0.04°` | `5.33e-10` |
| WR-90 inductive-iris cavity filter (`8.2–12.4 GHz`, `101f`) | Ansys HFSS 2025 R1 (`MaxDeltaS=0.003`) | `75.09 s` / `75.93 s` | adaptive | ref (`f0=10.0058 GHz`) | — | — |
| | COMSOL 6.3 (`36,656` tets, `S21` flipped `180°`) | `136.70 s` / `139.72 s` | — | `5.003e-2` (`f0=10.0129 GHz`, `Δf0=+7.1 MHz`) | `0.276 dB` / `2.87°` | — |
| | `rfauto-helm` `fine` (`21,404` DOFs) | `0.521 s` / `0.715 s` | `3/101` | `3.325e-2` (`f0=10.0105 GHz`, `Δf0=+4.7 MHz`) | `0.189 dB` / `1.91°` | `2.65e-13` |
| | `rfauto-helm` `x-fine` (`42,722` DOFs) | `1.514 s` / `1.943 s` | `3/101` | `1.396e-2` (`f0=10.0076 GHz`, `Δf0=+1.8 MHz`) | `0.074 dB` / `0.81°` | — |
| 50 Ω RO4350B microstrip `mline` (`1–5 GHz`, `41f`, `L=20 mm`) | Hammerstad-Jensen | — | — | ref (`eps_eff=2.8526`) | — | — |
| | Ansys HFSS 2025 R1 (`MaxDeltaS=0.005`) | `71.78 s` | adaptive | `eps_eff=2.9163` (`+2.23%` vs HJ, `max\|S11\|=-26.7 dB`) | `IL=0.0226..0.1374 dB` | — |
| | COMSOL 6.3 (`1.8–5.0 GHz` clean band*) | `143.71 s` | — | `eps_eff=2.9254` (`max\|S11\|=-32.0 dB`*) | `IL=0.0790..0.1114 dB`* | — |
| | openEMS 0.37.0 (FDTD, `L_eff=86.67 mm`) | `28.09 s` | — | `eps_eff=2.9343` (`+2.86%` vs HJ, `max\|S11\|=-23.5 dB`) | `IL_eq20mm=0.0131..0.0760 dB` | — |
| | `rfauto-helm` `p=2` (`20,984` DOFs, edge-graded) | `0.703 s` / `8.455 s`† | `3/41` | `eps_eff=2.8786` (`+0.91%` vs HJ, `-1.29%` vs HFSS, `max\|S11\|=-48.2 dB`) | `IL=0.0101..0.0514 dB` (`dPh=1.71°` vs HFSS) | `4.63e-13` |
| 35 µm SISL suspended line (`10–40 GHz`, `41f`, `L=10 mm`) | Ansys HFSS 2025 R1 (`MaxDeltaS=0.005`) | `45.95 s` | adaptive | ref (`eps_eff=1.6013`, `max\|S11\|=-38.7 dB`) | `IL=0.0176..0.0815 dB` | — |
| | COMSOL 6.3 (single-point `28 GHz` `bma`‡) | `27.97 s` | — | `eps_eff=1.8098` (non-passive off-anchor‡) | `IL=-0.38..1.37 dB`‡ | — |
| | `rfauto-helm` `p=2` (`25,522` DOFs, bordered port) | `0.855 s` / `13.617 s`† | `3/41` | `eps_eff=1.5842` (`-1.06%` vs HFSS, `max\|S11\|=-47.5 dB`) | `IL=0.0173..0.0804 dB` (`dIL=0.0022 dB`, `dPh=3.10°`) | `4.74e-14` |

*\*COMSOL 6.3 `mline` exhibited a non-passive low-frequency boundary-mode artifact below `1.8 GHz` (`max |S11|^2+|S21|^2=2.2955` at `1.0 GHz`); values shown with `*` report the physically clean `1.8–5.0 GHz` sub-band.*
*†For `mline` and `sisl_line`, total time includes 3-frequency 2D `p=2` waveport eigensolver setup + Python surface mass assembly (`7.752 s` / `12.762 s`) in addition to the `0.703 s` / `0.855 s` 3D frequency sweep (`6.8×` / `7.0×` faster than direct FP64 `mkl_pardiso` on the identical mesh).*
*‡COMSOL 6.3 `sisl_line` ran a single `28 GHz` `BoundaryModeAnalysis` without per-frequency mode tracking, causing off-anchor non-passivity (`max |S11|^2+|S21|^2=1.4306`). It is listed transparently for completeness and excluded from headline accuracy claims.*

### Universal 3D Decomposition, Pixel Schur & External Gmsh AMR Results

| Capability | Problem Size | Measured Result | Exactness / Convergence |
| :--- | :--- | :--- | :--- |
| External Gmsh AMR (`wr90_iris`, `.pos` loop) | `1,814 → 2,020 → 2,802 → 4,052` tets (`9,450 → 20,594` DOFs) | `3` anchors every pass (`0.65 s → 5.43 s` / pass) | `rel_eta: 0.216 → 0.204 → 0.175 → 0.169`, `max\|dS vs HFSS\|: 0.273 → 0.237` |
| `LocalPatchSchur3D` (50-pattern 3D SISL pixels) | `2,384` DOFs, `16` pixels, `144` patch DOFs, `21f` | `693.4 ms` precompute + `882.8 ms` (`17.66 ms/design`) | **`2.563e-15`** vs monolithic 3D FEM re-solve |
| `SubdomainSchur3D` (`wr90_iris`, 3 BFS slabs) | `9,932` DOFs, `gamma=1,693` | `410.6 ms` init / `566.0 ms` 1-subdomain update | **`2.941e-14`** init / **`5.363e-15`** update |

On `parallel_plate` and `wr90_slab` (vs COMSOL), `rfauto-contract` `arbitrate_solvers(..., max_mag_diff_db=0.5, max_complex_rel_err=0.05)` returned `PASS`; on `wr90_slab` (vs HFSS `MaxDeltaS=0.005`), `wr90_iris`, `mline`, and `sisl_line`, small phase shifts (`0.81°–3.10°`) or deep-null differences tripped the strict complex tolerance even when insertion-loss error was `0.0022 dB` (`sisl_line`) to `0.074 dB` (`wr90_iris x-fine`). All `rfauto-helm` runs passed `diagnose_network(..., origin="em_simulation")` with `forensics_clean=True`.

## Known Scope Boundaries
- **CAD & mesh generation remain intentionally external**: `rfauto-helm` keeps an Apache-2.0 clean-room core with zero embedded CAD kernel or GPL mesher. Solver-side `H(curl)` jump error indicators, wavelength-resolution guardrails, and neutral Gmsh `.pos` background size fields (`amr_protocol.py`) drive external meshers cleanly.
- **2D `p=2` waveport setup optimization**: `v2.0.0` replaced dense per-frequency port eigensolves with residual-gated sparse shift-invert `spla.eigs` and canonical cross-section deduplication, cutting `sisl_line` setup from `12.762 s` to `0.908 s` (`14.0×`) and `mline` setup from `7.752 s` to `0.731 s` (`10.6×`), reaching `23.1×` and `51.4×` total wall-clock speedups vs HFSS 2025 R1 (`E_sweep = 7.00e-14` / `5.01e-13`).
- **Continuous-to-discrete projection gap in `DifferentiablePixelSchur`**: Naive `0.5` thresholding without continuation yielded `loss_cont=0.0083` vs `loss_disc=7.4458`; enabling `v2.3.0` Heaviside `beta`-continuation with `binary_penalty` (`optimize_pixel_topology_continuation`) cuts the discrete loss to `0.2921`. Always verify final masks via `eval_mask`.
- **Two-tone Harmonic Balance scope**: `TwoToneHarmonicBalanceSolver` covers 2D diamond-truncated (`|k1|+|k2|<=max_order`) two-tone IM3/OIP3 (`8.47 ms`, `res=5.72e-14`); full multi-device SPICE netlists remain out of scope (export `.subckt` via `export_spice_subckt` for out-of-process Ngspice/Xyce).
- **3D `p=2` symmetry folding crossover & thread contention**: Verified algebraically exact on all tested 1/2/3-plane systems (`fold_err`: `6.23e-14` on `sisl_line`, `7.58e-13` on `mline`, `8.37e-14` on `wr90_iris fine`, `1.61e-13` on `parallel_plate`, `1.10e-10` on `wr90_slab`). On `wr90_iris x-fine` (`42,722` DOFs), folding lowers total time from `1.943 s` to **`1.678 s`** (`44.8×` vs HFSS, `81.5×` vs COMSOL). On smaller `<= 26k`-DOF bordered meshes (`sisl_line`: `4.993 s` folded vs `2.128 s` unfolded; `mline`: `3.587 s` vs `1.743 s`), Python orbit projection plus concurrent MKL `ThreadPoolExecutor` oversubscription outweighs the factorization savings, so unfolded single-space sweeps remain faster below that crossover.
- **3D DDM crossover size**: At ~10k DOFs (`gamma=1,693`), dense interface Schur factorization in `SubdomainSchur3D` (`410.6 ms`) is slower than monolithic MKL PARDISO (`29.7 ms`); it targets distributed or repeated single-subdomain edit workflows on larger 3D meshes.
- **Commercial mesh-setup parity**: The `wr90_iris` benchmark compares fixed corner-graded `p=2` structured hexahedron-split tetrahedral meshes in `rfauto-helm` against HFSS adaptive refinement and COMSOL unstructured `FreeTet` meshing. Discretization error dominates over sweep-acceleration error (`E_sweep <= 5.33e-10`).
- **GPU execution**: Verified on **Warp CPU device (`STRICT` mode, `T-09`)** and via **contract/unit tests for `cuDSS 1.0` (`T-10`) and AMD ROCm (`T-20`)** on an AMD CPU host (no discrete GPU present). Real CUDA/ROCm workstation benchmarks should be run before publishing GPU speedup numbers.
- **Windows `spawn` process overhead in `PDSessionPool`**: Zero-copy `SharedMemory` works accurately (`rel_err = 0.0`) with clean unlink teardown (`T-29`), though creating new Windows `spawn` workers takes ~`1 s` on small `27 ms` batches; multi-process P-D execution pays off primarily on persistent worker pools or very large frequency sweeps.
- **Finite PML discretization**: Lightweight 2.5D FDFD grids exhibit small residual PML reflections if `pml_cells` is too shallow; default `pml_cells >= 32` keeps passive cavities below `sigma_max <= 1.0005` under `rfauto-contract` without post-hoc clamping.
