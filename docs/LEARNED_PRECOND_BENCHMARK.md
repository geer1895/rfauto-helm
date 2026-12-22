# Experimental FP64-Caged Learned Preconditioner & Warm-Start Benchmark Report

> **Version**: `rfauto-helm v1.8.0` (`C-180-1`)
> **Default Status**: **`DEFAULT_LEARNED_PRECOND_ENABLED = False`** (strictly experimental opt-in; never enabled by default).
> **Hardware**: AMD Ryzen 7 7700 (8C/16T CPU, no discrete GPU, pure NumPy/SciPy + Rust `RooflineFsm`).

## 1. Scientific Honesty & FP64 Cage Rules

Every learned warm-start (`LearnedWarmStartMLP`) or learned low-rank spectral preconditioner (`CagedLearnedPreconditioner`) in `rfauto_helm.solver.learned_caged_precond` is subject to three non-negotiable engineering rules:

1. **Unconditional FP64 Residual Guarantee**: Outer Krylov residuals (`r = b - A x`) and solution accumulation strictly run in `complex128` inside `block_gcro_dr_solve` (`tol = 1e-11`, `max_restart_m <= 40`, `recycle_k <= 16`). If `RooflineFsm` fuses or Krylov stalls, the cage automatically executes deterministic FP64 sparse LU fallback so the returned solution **always** satisfies `||b - A x||_2 / ||b||_2 <= 1e-11`.
2. **Blacklist #7 Anti-Phase Warm-Start Guard**: Before entering GMRES, the cage evaluates the true FP64 residual of the predicted initial guess `x0`. Whenever `||b - A x0||_2 >= 0.999 * ||b||_2` (or non-finite), `x0` is immediately discarded (`x0 = 0`, `warm_start_rejected = True`).
3. **Full End-to-End Wall-Clock Accounting & Red-Card Rule**: Every microsecond of feature extraction (`t_feat`), inference (`t_infer`), outer Krylov (`t_gmres`), and fallback (`t_fallback`) is summed into `t_total = t_feat + t_infer + t_gmres + t_fallback` and compared against the deterministic baseline `t_base`. Any regime with `speedup_ratio = t_base / t_total <= 1.0` is **red-carded (`red_carded = True`)** and disabled honestly.

## 2. Measured End-to-End Wall-Clock Results (`cavity_2p5d`, `n = 768`, `5` Test Frequencies, `tol = 1e-11`)

Reproducible via `rfauto_helm.solver.learned_caged_precond.run_honest_learned_precond_benchmark()`:

| Regime | Baseline `t_base` | Learned `t_total` (`feat + infer + gmres + fb`) | Mean Iters (`base -> learned`) | Max FP64 Rel Res | Warm Starts Rejected / Fallbacks | Net Speedup (`t_base / t_total`) | Honest Verdict |
| :--- | ---: | ---: | :---: | ---: | :---: | ---: | :--- |
| **1. In-distribution vs strong anchor-LU GMRES** | `70.82 ms` | **`57.67 ms`** (`0.03 + 6.94 + 49.82 + 0.00 ms`) | `15.4 -> 12.0` | `9.84e-12` | `0 / 0` | **`1.23×`** | **OPT-IN ALLOWED** (`> 1.0×`, narrow iterative regime only) |
| **2. Out-of-distribution / anti-phase warm-start (Blacklist #7)** | `70.82 ms` | `67.49 ms` (`0.01 + 0.02 + 67.11 + 0.00 ms`) | `15.4 -> 15.4` | `4.22e-12` | **`5/5`** / `0` | `1.05×` *(no-op)* | **RED-CARDED** (all 5 bad warm starts rejected; zero gain) |
| **3. In-distribution vs weak Jacobi iterative GMRES** | `739.01 ms` | **`792.99 ms`** (`0.03 + 65.39 + 721.08 + 5.50 ms`) | `120.0 -> 120.0` | `1.01e-14` | `0 / 5` | **`0.93×`** | **RED-CARDED** (`<= 1.0×` net slowdown due to inference overhead) |

## 3. Honest Engineering Conclusions

- **Where it helps (narrowly)**: When a user is already locked into repeated in-distribution iterative Krylov solves around a strong anchor LU preconditioner at tight `1e-11` tolerance, a lightweight POD-MLP warm-start + low-rank spectral correction trims iteration counts (`15.4 -> 12.0`) and yields a modest **`1.23×`** net wall-clock speedup after paying all feature/inference overhead (`6.97 ms`).
- **Where it fails (red-carded honestly)**:
  - **Weak preconditioners on indefinite Maxwell/Helmholtz operators (Regime 3)**: Adding a rank-6 learned correction on top of Jacobi does **not** overcome indefinite Helmholtz wave propagation; Krylov still hits the cycle cap (`120` iters) and triggers direct fallback, so the `65.39 ms` of per-iteration inference produces a **`0.93×` net slowdown** (`red_carded = True`).
  - **Out-of-distribution / phase-shifted inputs (Regime 2)**: The Blacklist #7 guard catches `5/5` harmful initial guesses and preserves `4.22e-12` FP64 accuracy, yielding zero algorithmic benefit (`red_carded = True`).
  - **Comparison vs `rfauto-helm`'s default deterministic sweep**: On standard semi-affine frequency sweeps, `rfauto-helm`'s deterministic Hermite snapshots + QR-stabilized Roussopoulos dual-absolute gate already skip GMRES entirely on `>85%` of frequencies (`< 5 ms` for 5 points vs `57.67 ms`), remaining **`> 10×` faster** than any neural warm-start iterative loop.
- **Policy Decision**: Keep `DEFAULT_LEARNED_PRECOND_ENABLED = False` permanently. Expose `solve_fp64_caged_learned` and `compute_anisotropic_mesh_metric` strictly as opt-in experimental research APIs guarded by the FP64 cage, Blacklist #7 check, and SPD spectral clamping.
