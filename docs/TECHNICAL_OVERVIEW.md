# `rfauto-helm`: A Clean-Room Frequency-Domain EM Solver, Multi-Device Harmonic Balance, and CAM Verification Engine

**Version:** `2.17.0` · **License:** Apache-2.0 · **Stack:** Python 3.11+ & Portable Rust (`PyO3` / `rayon` / `faer`, zero OpenMP) · **Companion:** [简体中文版](TECHNICAL_OVERVIEW_zh.md)

## Abstract

`rfauto-helm` is an independent, license-free frequency-domain electromagnetic (EM) solver, nonlinear circuit-EM co-simulator, and CAD-to-CAM geometry checker. Written cleanly in Python and portable Rust (zero GPL/AGPL dependencies, zero runtime LLM dependency), it focuses on two practical guarantees: **trustworthy physical accuracy** verified out-of-process against independent solvers (`openEMS`, `ngspice-46`, HFSS, COMSOL, NGSolve) and **honest end-to-end wall-clock timing** (`t_total_e2e_s`) covering meshing, assembly, solving, post-processing, and far-field extraction. Key capabilities include semi-affine anchor reuse with non-conjugate bilinear gating, exact Woodbury Anchor-Schur FE-BI radiation coupling (`4.09 s/freq` at `max_rel_res < 4e-11`), 3D arbitrary N-port layouts with lumped RLC strips and via backdrilling, automatic mixed-precision `c32` GMRES-IR with lossless `c64` fallback, bit-exact `--deterministic` reductions, and multi-device OSDI v0.3/v0.4 Harmonic Balance with Platzker NDF stability export.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/helm-architecture-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/helm-architecture-light.svg" />
    <img alt="rfauto-helm internal architecture" src="../assets/helm-architecture-light.svg" width="100%" />
  </picture>
</p>
<p align="center"><em>Fig. 1. High-level architecture of <code>rfauto-helm</code>: layout import and conforming meshing, EM physics kernels, linear solver routing, nonlinear OSDI Harmonic Balance, and neutral raw outputs.</em></p>

---

## 1. Why This Engine Exists

Engineers running broadband high-Q sweeps, antenna radiation checks, or multi-transistor PA optimization usually face three headaches:

1. **Speed vs. accuracy trade-offs**: Naive fast-sweep approximations break down near sharp transmission zeros, hide residual errors, or silently apply passivity clamping that masks a broken mesh or port setup.
2. **Complex symmetry is not Hermitian symmetry**: Reciprocal Maxwell matrices with lossy materials or open boundaries satisfy $A^T = A \neq A^H$. Mixing complex conjugation into variational gates or adjoint sensitivities corrupts gradients and error estimates.
3. **Timing honesty and real-world layouts**: Many solvers quote only the inner iteration time while omitting mesh generation, port eigensolves, and far-field integration—and choke on dirty PCB exports with slivers, overlapping traces, or edge-mounted lumped ports.

`rfauto-helm` solves these problems directly: every run records full end-to-end wall timing, keeps outer residuals in FP64 `complex128`, exports untouched raw `.s<N>p` data, and verifies every major solver path against completely independent reference tools.

---

## 2. Architecture & Execution Flow

Every linear operator is written in semi-affine form, $A(f) = \sum_{q=1}^{Q} c_q(f) A_q$, allowing the solver to reuse symbolic and numeric factorizations across frequency sweeps while routing automatically across installed backends (`cuDSS` -> `ROCm/STRUMPACK` -> `MKL PARDISO` -> pure-Rust `faer` -> `SciPy SuperLU`).

```mermaid
flowchart LR
  IN["Layout / CAD / Mesh (KiCad, IPC-2581, Gerber, DXF, GDS, OASIS)"] --> MESH["i_overlay Union + CDT-3D / Prism Extrusion"]
  MESH --> PORT["Kurokawa 2D QTEM / Lumped N-Port + Local PMC Collar"]
  PORT --> SOLVE["Anchor LU + Woodbury FE-BI / Auto c32->c64 IR"]
  SOLVE --> GATE["Non-Conjugate Roussopoulos Gate + Block-GCRO-DR"]
  GATE --> OUT["Unaltered .sNp + 37x72 Far-Field + E2E Timers"]
  OUT --> NL["Multi-Device OSDI HB, Load-Pull & Platzker NDF"]
```
<p align="center"><em>Fig. 2. End-to-end execution flow from raw PCB/3D geometry through conforming meshing, port and radiation coupling, accuracy-gated frequency sweeps, and nonlinear Harmonic Balance.</em></p>

### 2.1 Frequency-Sweep Acceleration & Honest Timing
- **Anchor reuse with Hermite snapshots**: Only ~5–15% of sweep frequencies are factorized directly. Order-1/2 frequency derivatives reuse those same factors to populate a reduced basis.
- **Dual-absolute non-conjugate gating**: A point is skipped only when both the bilinear variational error $|\tilde{y}^T r_i| \le \tau_{\text{abs}}$ (default `1e-3`, `-60 dB`) and the global field residual $\|r_i\|_2 / \|b_i\|_2 \le \tau_{\text{res}}$ (default `2e-2`) pass. Non-reciprocal media automatically solve the explicit transposed system $A^T Y = C$.
- **Exact end-to-end wall timing**: Receipts report `t_load_s`, `t_sweep_only_s`, `t_adjoint_s`, `t_farfield_s`, and `t_total_e2e_s`, measured from input loading through post-processing.
- **Bit-exact `--deterministic` mode**: Locks `faer::Par::Seq`, MKL/OpenBLAS/Accelerate thread counts (`1`), deterministic ARPACK starting vectors, and ordered Rust H-matrix reductions so repeated runs produce byte-identical `.s<N>p` hashes.

### 2.2 Exact Woodbury Anchor-Schur FE-BI Radiation Coupling
For open 3D radiating structures (`enclosure_kind="febi"`), coupling the interior 3D `p=2` finite-element mesh with the surface boundary-integral (RWG) operator creates a dense sub-block on the boundary DOFs. Instead of using a fragile local sparse approximation, `rfauto-helm` applies the exact rank-$n_1$ Woodbury identity:

$$(I + G(f)\,\Delta Y_{11}(f))\,u = u_0$$

where $G(f)$ uses the fast sparse ABC interior solve and $\Delta Y_{11}(f)$ is the exact difference between the boundary integral admittance and the ABC equivalent mass. A single midband `complex128` anchor matrix $K_a = I + G(f_a)\,\Delta Y_{11}(f_a)$ preconditions outer FP64 GMRES, followed by an independent full-space residual check (`max_rel_res < 1e-10`).

### 2.3 3D Arbitrary N-Port Layouts, RLC Strips, Backdrilled Vias & Board-Level 2.5D
- **Arbitrary 1/2/3/4/N-port 3D `layout_ir`**: Supports interior vertical lumped probes (patch antennas), multiple flush edge lumped ports (power dividers, couplers), horizontal lumped `R`/`L`/`C` boundary strips (matching exact analytical $\Gamma(f)$ to `< -148 dB`), and cylindrical vias with optional backdrill air cavities (material tag `99`).
- **Multi-trace unioned halos & local PMC collars**: Rust `i_overlay` merges overlapping planar copper rectangles and clips lumped-element strips cleanly, then emits a single `0.85 * h_sub` unioned edge-singularity halo. Under open (`abc`/`febi`) boundaries, flush edge lumped ports use a local PMC collar (within `3–6 mm` of the port) while keeping ABC on the rest of the side wall and top boundary.
- **Board-level 2.5D memory & dispersion**: Eliminated duplicate matrix storage inside `RuizFaerSymbolicPool`, enabled automatic `c32_gmres_ir` at `n_free >= 20,000` with lossless fallback to `c64_direct`, generalized `PrismLayerSpec.dispersive` to accept both `DebyeModel` and `DjordjevicSarkarModel`, and upgraded 2D port mode tracking to optimal Hungarian assignment (`linear_sum_assignment`).

### 2.4 Multi-Device OSDI Harmonic Balance, Overdrive & Platzker NDF
- **Heterogeneous multi-device circuits**: `solve_multi_device_hb` couples arbitrary combinations of built-in Shockley/Angelov models and dynamically loaded OSDI v0.3/v0.4 compact models (e.g., dual-`asmhemt.osdi` push-pull/balanced PAs) on both single-tone and two-tone quasi-periodic grids.
- **4-stage strong-overdrive continuation**: Ramps `Gmin` down strictly to `0.0` at convergence so even heavily compressed `+14..+20 dBm` drives converge cleanly in ~8 Newton steps with zero residual limiting bias (`lim_rhs = 0`).
- **Conversion matrix & stability export**: `compute_hb_conversion_matrix` builds the exact complex two-sided Toeplitz conversion matrix and Platzker 1993 normalized determinant function (`NDF`), exported in exact `rfauto-contract ndf-stability` JSON format.

---

## 3. Independent Blind Benchmarks & Verified Results

All numbers below were measured on a single AMD Ryzen 7 7700 (8C/16T CPU, portable build, no GPU). External tools (`openEMS v0.37` + `nf2ff.exe`, `ngspice-46` + `asmhemt.osdi`, HFSS, COMSOL, NGSolve) ran strictly out-of-process with zero GPL imports inside `rfauto-helm`.

### 3.1 Independent v2.4.0–v2.6.0 Blind Benchmarks (Zero Fitting, Raw Outputs)

| Blind Case | `rfauto-helm` Result | Independent Reference | Key Agreement / Passivity |
| :--- | :--- | :--- | :--- |
| 10 GHz 3D Patch (`FE-BI`, `60,422` DOFs, `2,886` RWG) | `f0 = 9.2728 GHz`, `S11 = -8.40 dB`, `D = 7.023 dBi`, `F/B = 14.93 dB`, `4.09 s/freq`, `res = 2.08e-13` | `openEMS v0.37` + `nf2ff.exe`: `f0 = 9.3631 GHz`, `D = 6.868 dBi`, `F/B = 14.68 dB` | **`\|df0\|/f0 = 0.96%`**, **`\|dD\| = 0.155 dB`**, **`\|dF/B\| = 0.25 dB`**, `contract exit=0 (PASS)` |
| 3D `wilkinson` (`layout_ir`, 3-port + `100 Ω` R) | `S11 = -44.71 dB`, `S21 = S31 = -3.64 dB`, `S32 = -19.79..-25.36 dB` (`2.2–2.5 GHz`) | `openEMS v0.37` fine: `S11 = -35.63 dB`, `S21 = S31 = -3.36 dB`, `S32 = -25.76 dB` | `0.00–0.01 dB` balance, `max_sv = 0.957`, `contract exit=0` |
| 3D `branchline` (`layout_ir`, 4-port quadrature) | `f0 = 2.150 GHz`, `S11 = -32.67`, `S21 = -3.51`, `S31 = -3.15`, `S41 = -29.57 dB`, `dph = 90.2°` | `openEMS v0.37` fine: `f0 = 2.1677 GHz`, `S21 = -3.50`, `S31 = -3.04`, `S41 = -30.78 dB`, `dph = 90.1°` | **`0.8%` `f0`**, **`0.01 dB` `S21`**, **`0.1°` phase**, `contract exit=0 (PASS)` |
| 3D `patch` (`layout_ir`, 1-port interior probe + ABC) | `f0 = 2.200 GHz`, `S11 = -10.60 dB`, `max_sv = 0.993` | `openEMS v0.37` fine: `f0 = 2.2024 GHz`, `S11 = -17.21 dB` | **`\|df0\|/f0 = 0.11%`**, `contract exit=0` |
| 3D Via Backdrill (`3.50 mm` stub vs `0.10 mm` backdrilled) | Stub `f_notch = 10.500 GHz` (`-8.57 dB`); backdrilled `-0.65 dB` | `openEMS v0.37` fine: `f_notch = 10.4523 GHz`; backdrilled `-0.46 dB` | **`\|df_notch\|/f0 = 0.46%`**, `contract exit=0 (PASS)` |
| 3D Lumped RLC on 50 Ω TEM (`R=100 Ω`, `L=2 nH`, `C=0.5 pF`) | Exact complex $\Gamma(f)$, passive | Analytical reflection formula | **`-148.2` to `-151.2 dB`** complex error |
| Dual-`asmhemt.osdi` Push-Pull PA (`+10 dBm`, 1-tone) | `Pout = 25.569 dBm`, `PAE = 32.536%`, `rel = 3.53e-16` | `ngspice-46`: `Pout = 25.574 dBm`, `PAE = 32.564%` | **`0.004 dB` `Pout`**, **`0.028%` `PAE`** |
| Dual-`asmhemt.osdi` Push-Pull PA (`+6 dBm/tone`, 2-tone, order 9) | `IM3_lo = -12.569`, `IM3_hi = -12.581 dBc`, `Pf1 = 22.222 dBm`, `rel = 9.6e-14` | `ngspice-46` tran: `IM3_lo = -12.628`, `IM3_hi = -12.704 dBc`, `Pf1 = 22.285 dBm` | **`0.059 / 0.123 dB` `IM3`**, **`0.063 dB` `Pf1`** |
| Pumped Diode Mixer Conversion Gain & Platzker NDF | `CG = -11.209 dB`, `NDF PASS` (`min_dist = 0.991`) | `ngspice-46`: `CG = -11.215 dB` | **`0.0055 dB` `CG`**, `rfauto-contract ndf-stability exit=0` |

### 3.2 Core Solver, Memory & Cross-Solver Speed Summary

| Case / Metric | Baseline / Reference | `rfauto-helm` Result | Speedup / Precision |
| :--- | :--- | :--- | :--- |
| WR-90 alumina slab (`8.2–12.4 GHz`, `101f`) | Direct FP64 (`16.03 s`) / HFSS (`32.35 s`) | `1.101 s` (`3/101` anchors) | **`18.6×`** same-mesh; `E_sweep = 5.33e-10` |
| WR-90 iris cavity filter (`8.2–12.4 GHz`, `101f`) | HFSS 2025 R1 (`75.09 s`) | `1.678 s` (2-plane fold) | **`44.8×`** vs HFSS; `df0 = +1.8 MHz` |
| `cpwg_50ohm` (`n_free = 21,731`, auto `c32` IR) | `c64_direct` (`405.2 MB` RSS) | `348.4 MB` peak RSS | **`-130.50 dB`** parity vs `c64_direct` |
| `diff_microstrip_100ohm` (`n_free = 23,107`, auto `c32` IR) | `c64_direct` (`594.8 MB` RSS) | `465.8 MB` peak RSS (`-27.4%` heap) | **`-119.00 dB`** parity vs `c64_direct` |
| `kicad_4ch` 2.5D dirty board | Prior unbounded Gram/FAER baseline | `1.69 s` / `310 MB` peak RSS | **`~18×`** lower peak RSS |
| Kirby-Logg `p=2` assembly / `EPR` | Python 36-pt Duffy golden ref | Pure-Rust `rayon` + SIMD | **`59.2×`** / **`3,103.5×`** EPR |
| Passive Berkeley `R/C/G` SPICE `.subckt` | `ngspice-46` | Pure `R`/`C`/4-node `G` (`D != 0`) | **`-166.61 dB`** parity |
| 60,422-DOF FE-BI Anchor (`MKLPardisoBorderedSchur`) | `chunk=256` solve (`6.36 s`) | Sparse `W = U M_11` Schur (`2.58 s`) | **`2.47×`** faster; **`5.50e-14`** rel err |

---

## 4. Negative Results, Root-Cause Fixes & Falsified Paths

Honest engineering means documenting what failed and why, instead of hiding dead ends.

### 4.1 Real Bugs & Failed Approaches Caught in v2.4.0–v2.6.0
0. **Transposed `_R12_dense` slice in `FEBIBoundaryCoupler.build_U_chunk` (FIXED in v2.6.0)**: Raising `_R12_dense` precompute threshold from `1,500` to `4,000` exposed `self._R12_dense[:, s0:s1].T` on a `(n1, n_ho)` matrix; corrected to `self._R12_dense[s0:s1, :].T`.
1. **1-ring sparse truncated `L_loc` preconditioner on FE-BI (RETIRED)**: Attempting to sparsify the dense RWG surface operator down to 1-ring neighbors degraded convergence by **18×–370×** compared to bare ABC because long-range electrostatic and radiating coupling cannot be truncated locally. **Fix:** Exact rank-$n_1$ Woodbury Anchor-Schur reduction with a `complex128` midband anchor $K_a$ (`> 30 s/freq` non-convergent `2.2e-6` -> **`4.09 s/freq`, `res = 2.08e-13`**).
2. **`complex64` Woodbury anchor $K_a$ (RETIRED)**: Quantizing $K_a$ to single precision damaged $O(1/h)$ static charge modes (`~1e6`), doubling GMRES iterations (`279` vs `146`) and running 3.4 s slower. **Fix:** Always assemble and factor $K_a$ in FP64 `complex128`.
3. **Single-threaded `zsysv` (`linalg.solve(..., assume_a="sym")`) on `2,886 × 2,886` (RETIRED)**: Took `11.28 s` per matrix solve vs **`1.16 s`** with `lu_factor` + `lu_solve` (**10× faster**).
4. **Flush ABC on outer edge lumped ports (FIXED)**: Placing free-space ABC (`377 Ω`) directly adjacent to and above a microstrip edge lumped port absorbed **57.5% of launched power** (`S21 = -3.83 dB` on a lossless line). **Fix:** Local PMC collar (`3–6 mm`) around flush edge ports restored `S21 = -0.04 dB` (`|S11|^2 + |S21|^2 = 0.9928`).
5. **Full-wall PMC on multi-port boards (REPLACED)**: Extending PMC across the entire board edge trapped spurious board-cavity modes and shifted `branchline`/`wilkinson` resonances. **Fix:** Local PMC port collars + ABC on the remainder of the side wall + Rust `i_overlay` unioned `0.85 * h_sub` multi-trace halo.
6. **Duplicate `trace_polys` + colliding halos inside `spade` CDT (FIXED)**: Inserting identical `TraceRect` and `TracePoly` loops plus overlapping outward halos exploded `wilkinson`/`branchline` meshes to `102k–134k` tets (`17–21 s` meshing). **Fix:** Quantized deduplication + `i_overlay` unioned halos cut meshing to `~12.9k–14.1k` tets (`~2.0 s` total, `0.005 s` CDT).
7. **Unseeded ARPACK `v0` & unscoped `--deterministic` in `solve-geom` (FIXED)**: `waveport_2d_fem.py` called `spla.eigs` with a random starting vector and `_cmd_solve_geom` ran mesh/port setup outside `deterministic_execution()`, causing `~1e-14` drift. **Fix:** Explicit `v0 = ones` + full-command thread locking.

### 4.2 Permanently Banned Numerical Shortcuts (Enforced by CI)

| Falsified Idea | Observed Failure Mode | Replacement |
| :--- | :--- | :--- |
| `Muon` / Newton-Schulz complex Krylov ortho | Broke Arnoldi upper-Hessenberg structure (`62.1%` leakage) | `CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR` |
| `MoD` spatial freezing / `FP8` & `INT8` sparse LU | Artificial PEC reflection wall (`6.25e-3`); `25×–167×` more iterations | Column-wise Active-Set freezing + exact `c32`/`c64` Ruiz GMRES-IR |
| Fractional Schwinger gate / relative `\|dS21\|/\|S21\|` | Division blowup at high-Q transmission zeros | Additive Roussopoulos dual-absolute gate |
| 1D axis snap-rounding / interior curved `P2` projection | Corrupted mitered arcs & inverted interior tetrahedra | `i_overlay` `i64` nm booleans + boundary-only curved `P2` |

---

## 5. Honest Scope & Boundaries

- **Raw physics only**: `.s<N>p` outputs are never silently clamped or symmetrized. Opt-in passive SPICE `.subckt` ROMs never modify Touchstone outputs.
- **No fake GPU paths**: `cudss_backend.py` wraps `nvmath.sparse.advanced.DirectSolver` honestly (reports `available: false` when `nvmath-python` or a CUDA GPU is absent); `strumpack_backend.py` loads `libstrumpack` dynamically via Rust FFI; `rocm_backend.py` is a hardware capability probe (zero fake GPU pools or mocks).
- **License & CAD boundaries**: Zero GPL/AGPL linkage or source copying; zero runtime LLM calls. Complex arbitrary 3D STEP/IGES mechanical CAD enters via external Gmsh v4.1 `.msh` (`solve-mesh`).
- **Deep references**: [`MATHEMATICAL_SPEC.md`](MATHEMATICAL_SPEC.md) · [`FIDELITY.md`](FIDELITY.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md).
