# Out-of-Process Clean-Room Benchmark Harness Specification

To strictly preserve `rfauto-helm`'s Apache-2.0 clean-room boundary against GPL-2.0 (`EMerge`) and AGPL v3+ (`SPARTA`), all third-party solver comparisons live in a **separate repository** (`rfauto-helm-benchmarks`) and communicate exclusively through neutral files on disk.

## Neutral Exchange Artifacts
- Geometry / Mesh: Reproducible Gmsh `.msh` (v4.1, `General.NumThreads = 1` for 2D).
- Sparse Matrices (when benchmarking linear runtime isolation): HDF5 `.h5` (CSR `indptr`, `indices`, split `val_re`, `val_im`, port RHS matrix in Fortran column-major order) or Matrix Market `.mtx`.
- Output S-parameters: Touchstone `.sNp` (RI format, FP64).
- Accounting Log: JSON containing end-to-end wall time $T_{\text{e2e}}$ (from mesh/matrix load to `.sNp` write), itemized breakdown, peak VRAM (`cudaMemGetInfo`), peak RSS, and worst-case complex absolute error $E_{\max}^{\text{dB}} = \max_{\omega, i, j} 20\log_{10}|S_{ij} - S_{ij}^{\text{FP64-ref}}|$.

## Standard Suites (Bench-1 to Bench-4)
1. **Bench-1 (High-Q Closed Cavity)**: 6-pole X-band WR-90 cross-coupled iris filter ($Q_L > 1000$, 2 transmission zeros at $-60\text{ dB}$, 201 frequencies).
2. **Bench-2 (High-Contrast Thin-Foil PCB / SISL)**: 1.0M–1.5M DOF 6-section coupled-line / 4-layer SISL filter (aspect ratio $> 1:300$, matrix span $10^5\text{–}10^6$, dispersive loss).
3. **Bench-3 (Open PML + Metal Corners Multi-Port Array)**: 4x4 28 GHz dual-pol patch array (16–32 ports, $A^T = A \neq A^H$).
4. **Bench-4 (Non-Affine Packaging + Non-Reciprocal Stress)**: (4A) 16-port BGA/via interconnect (0.5–40 GHz, Djordjevic-Sarkar + $\sqrt{\omega}$ skin impedance); (4B) microstrip Y-junction ferrite circulator ($A^T \neq A$).

## Acceptance Floor
- Engineering pass threshold: $E_{\max}^{\text{dB}} \le -50\text{ dB}$ (high-precision mode $\le -60\text{ dB}$).
- Always run baselines on identical hardware (e.g., `EMerge` with `EMERGE_DISABLE_SPARTA=1` vs. SPARTA Vulkan/CPU, `CORVID`, and `AWS Palace 0.20+` PROM).
