---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v2.8.0)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL). Features full 9-scalar non-reciprocal & bianisotropic complex $3\times 3$ tensor support ($\bar{\bar{\varepsilon}}$, Polder ferrite $\bar{\bar{\mu}}^{-1}$, chiral Pasteur/Tellegen $\bar{\bar{\xi}}, \bar{\bar{\zeta}}$) across all three Rust `rayon` assemblers (`assembly_p2.rs`, `curved_p2.rs`, and `nedelec_p3.rs` with unsymmetric 6×6 interior-bubble static condensation $A_{ee} - A_{ei} A_{ii}^{-1} A_{ie}$, matching pure-NumPy FP64 golden refs to `<= 5.43e-16`), mandatory non-reciprocal detection (`||A - A^T||_F / ||A||_F > 1e-12`) auto-disabling reciprocal shortcuts and enforcing explicit non-conjugate transposed adjoint $A^T Y = C$ (`solver/adjoint.py`, zero `.vdot(`, zero $A^H$), and a true 3D `p=2` magnetized Polder ferrite Y-junction circulator benchmark (`fem/devices/ferrite_circulator.py`: 10 GHz Al-YIG G-1210, `270` tets / `1,334` free DOFs, `S21 = S32 = S13 = -0.07 dB`, isolation `S12 = S23 = S31 = -26.01 dB`, `S11 = -25.99 dB`, strict passivity `sigma_max = 0.997065 <= 1.0`, exact `-H0` transpose `9.95e-15`, transposed adjoint vs FD `<= 1.29e-9` vs wrong reciprocal shortcut `> 0.95`), alongside clean-room Apache-2.0 Riemannian anisotropic 3D remeshing (`aniso_remesh_3d.rs`, `L_M(e)` `2.84e-16`), Barrier/Winslow high-order curved P2 snapping & untangling (`curved_snap.rs`, 11 Keast `det(J) > 0` at `3.08e-15`, curved coax `sigma_max=0.999698`), conformal mixed `H(curl)` element family (`mixed_hcurl.rs`: Tet+Hex+Prism+Pyramid `<= 2.38e-15`, `17 µm` microstrip `-46.4%` DOFs & `2.72×` lower cond), clean-room 3D `tet_wild_3d.rs` (GWN `<= 5.33e-15` + envelope snapping), hierarchical GDSII / OASIS / full KiCad S-expr AST importers, Sparse Tensor IR (`sparse_tensor_ir.rs`: `CSR`/`BCSR`/`SELL-C-sigma`), Mosaic roofline binder (`hardware/mosaic_binder.py`, 21 red-card bans), unified 6-method `sweep_engine.py`, 64-bit `pardiso_64` + OOC (`mkl_bridge.rs`, pure-Rust `faer` fallback), `.rfpack.zip v3` (`manifest.schema_version: "1.0"`), Kirby-Logg `p=2`, Rust `p=3` (`11.6×`) + `hp` + 2D `p=3` waveport (`27.6×`), analytic conversion-matrix HB, Hamiltonian Foster RLGC `.subckt` (opt-in `.subckt` ONLY — never mutates `.sNp`), full-vector RWG FE-BI ACA/H² (`-63.4%` air tets / `-56.9%` DOFs), GPU closure (`cuDSS`/`ROCm`/`Warp p=2`), differentiable SDF/CSG, `±15 µm` etch-robust topology, sparse CORK/FEAST, `p=2` AMS-AMG, ORAS-DDM+GenEO (`324.8k` DOFs in `9.15 s`), `iSAM2` (`24.3×`), `spade` 2D CDT + Dompierre (`rf_mesher.rs`), `E-phi` + AL-Schur, 2-way EM-Thermal-ALE, persistent `PDSessionPool` (`297.6×`), harmonic PDE ALE adjoint, and honest FP64-caged learned precond (`DEFAULT_LEARNED_PRECOND_ENABLED=False`). `6` universal optimizations default ON; `27` specialized plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

## Commands

| Task | Command |
| :--- | :--- |
| Probe hardware, ISA & backends | `rfauto-helm info --json` |
| Run built-in math & physics self-test | `rfauto-helm self-test --json` |
| Generate & audit clean-room 3D RF mesh (4 archetypes / Layout IR) | `rfauto-helm mesh-gen --archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir} --out out.msh --quality-out qa.json --json` |
| End-to-end 3D RF geometry sweep + far-field + harmonic ALE adjoint + `.rfpack.zip` | `rfauto-helm solve-geom --archetype patch_antenna --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json` |
| Run 2.5D PML / 3D sweep + `.s2p` + adjoint + `.rfpack.zip` | `rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --manifest run.json --adjoint --gradients-out g.json --rfpack out.rfpack.zip --json` |
| Solve external tagged Gmsh v4.1 `.msh` | `rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out out.s2p --json` |
| Generate Gaussian corners + `corner_manifest.json` | `rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json` |
| Deterministic per-port phase de-embedding | `rfauto-helm deembed in.s2p --delay-ps 12.5 --out out.s2p --json` |
| Optional zero-LLM stdio MCP server | `rfauto-helm mcp` |
| Audit Touchstone `.sNp` physics | `rfauto-helm audit-snp out.s2p --json` |
| Run WR-90 / Combline / Microstrip cases | `rfauto-helm benchmark --case {wr90_waveguide,combline_cavity,microstrip_filter} --n-freqs 51 --json` |
| 60s public arena / out-of-process harness | `python examples/public_arena_60s.py` / `python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101` |

## Exit Codes
- `0`: success / self-test PASS
- `1`: self-test numerical or integrity FAIL
- `2`: invalid CLI input

## Minimal Python API
```python
import numpy as np
from rfauto_helm.plugin import rfauto_helm_solver

freqs_hz = np.linspace(8.2e9, 12.4e9, 101)
receipt = rfauto_helm_solver.solve({"case": "cavity_2p5d", "freqs_hz": freqs_hz})
print(receipt.s_params.s_matrix.shape, receipt.convergence["anchor_ratio"])
```

## Non-Negotiable Guardrails
1. Never call `.vdot` in bilinear variational gates, adjoint sensitivities, or port mode projections — always use `rfauto_helm.solver.bilin.bilin_dot`.
2. Never apply silent passivity enforcement or matrix symmetrization before exporting `.sNp`.
3. Never import `rfauto`, `emerge`, `sparta_solver`, `corvid`, or introduce OpenMP in `crates/helm_core`.
4. Never add `-C target-cpu=native` to Cargo/pyproject manifests (use runtime ISA dispatch).
5. Always preserve `#314` `measured_mask` when exciting only a subset of ports (`excited_ports=[...]`).
6. Run `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`, `ruff check python tests examples`, `mypy python`, and `pytest -v` after edits.
