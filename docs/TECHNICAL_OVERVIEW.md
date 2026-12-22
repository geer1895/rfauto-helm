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

- **Hilbert ordering & zero-atomic Gather-by-DOF assembly** for 3D `p=1` and hierarchical 20-DOF `p=2` Nédélec tetrahedral elements (plus matching 2D `H(curl) × H^1` bordered rank-1 waveports).
- **Algebraically gated PEC/PMC mirror symmetry folding**: splits 1/2/3-plane symmetric geometries into decoupled even/odd sub-problems even when port excitations are asymmetric.
- **Runtime backend auto-router**: automatically selects `cuDSS` (optional GPU) → `MKL PARDISO` (optional CPU Pro) → pure-Rust `faer_sparse` → `SciPy SuperLU`.

## 5. Exact Adjoint Sensitivities & Plugin Split

- **Adjoint gradients (`geometric_adjoint.py`)**: computes exact first-order parameter derivatives (`dS/d(length_m)`, `dS/d(eps_r)`, 2.5D iris/width, and general operator adjoints) via non-conjugate bilinear solves—verified to $10^{-8}$–$10^{-10}$ against centered finite differences. Unsupported cases are reported honestly (never faking `dS/df` as parameter sensitivity).
- **33-plugin architecture**: **6 universal optimizations default ON** (lossless or fallback-guarded for every device), while **27 specialized domain accelerators remain strictly OFF by default** (`rfauto-helm plugins --json`), including Bey (1995) conforming 3D Red-Green AMR, `p=3` static condensation, curved 10-node tets, ORAS/BLR DDM, FE-BI truncation, and mixed `E-phi` low-frequency stabilization.

## 6. Boundaries & Honesty

- Outputs are **raw physical S-parameters**—never silently altered with passivity or reciprocity enforcement.
- Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`) and respects `#314` `measured_mask` rules for partial port excitations.
- `rfauto-helm` stays a **pure deterministic physics solver** (not an ML surrogate, no LLM runtime dependency, no GPL/AGPL code).
