---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v3.0.0a1)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL; Python PEP 440 `3.0.0a1` ↔ Cargo `3.0.0-alpha.1`). Features wired `MaterialSpec` causal dispersion (`Djordjevic-Sarkar`, `Debye`, `Lorentz`, `Drude`) + Gold-Helmreich `GradientRoughnessConductor` & `CausalHurayConductor` SIBC with strict passivity/causality auditor (`validate_material_passivity_causality`, zero clamping; 3D waveguide sweeps `sigma_max <= 0.980034 <= 1.0`, monotonic IL `0.00174 -> 0.00278 -> 0.00553 dB` across `0/0.5/1.5 um`), complete 6-link full-chain non-conjugate adjoints (`solver/full_chain_adjoint.py`, zero `.vdot(`, strictly `A^T` never `A^H`, all `1.98e-11`–`9.14e-8` vs centered FD: port `dB`/`dC`/`dD`, curved 10-node `P2`, unsymmetric `p=3` static condensation incl. Polder ferrite, Gradient/Huray SIBC, 7-pt Dunavant Huygens far-field directivity, steady-state coupled electro-thermal, and zero-FD analytic conversion-matrix single/multi-port Harmonic Balance), 3D `p=2` driven `floquet_port` + Master-Slave Bloch periodic BCs + TFSF plane-wave RCS scattering (`fem/floquet_port_3d.py`, upgraded `fem/floquet_dispersion_3d.py`: Fresnel `1.06e-4`–`6.22e-4`, `TM_0` scan blindness `33.162 deg`, lossy `p=2` `Q=50.005`, TFSF leakage `2.29e-13`), clean-room 3D RWG Characteristic Mode Analysis (`crates/helm_core/src/rwg_cma.rs` + `radiation/rwg_cma.py`: `2.50e-16` vs FP64 gold, `sym_err=0.0`, `Z^{-1} R` eigensolver, `MS_1=0.999984`, Hungarian `min_corr >= 0.999928`), full 9-scalar non-reciprocal & bianisotropic complex $3\times 3$ tensors across `assembly_p2.rs`/`curved_p2.rs`/`nedelec_p3.rs` (`<= 5.43e-16` vs FP64 gold) + unconditional $A^T Y = C$ transposed adjoint guard + true 3D `p=2` G-1210 YIG ferrite circulator (`S21=-0.07 dB`, isolation `-26.01 dB`, `sigma_max=0.997065`, `-H0` flip `9.95e-15`), Riemannian anisotropic 3D remeshing (`aniso_remesh_3d.rs`), Barrier/Winslow curved P2 snapping (`curved_snap.rs`), conformal mixed `H(curl)` (`mixed_hcurl.rs`), `tet_wild_3d.rs`, hierarchical GDSII/OASIS/KiCad AST, Sparse Tensor IR (`sparse_tensor_ir.rs`), Mosaic roofline binder (`hardware/mosaic_binder.py`, 21 red-card bans), unified 6-method `sweep_engine.py`, 64-bit `pardiso_64` + OOC (`mkl_bridge.rs`, `faer` fallback), `.rfpack.zip v3` (`manifest.schema_version: "1.0"`), Kirby-Logg `p=2`, Rust `p=3` + `hp` + 2D `p=3` waveport, analytic conversion-matrix HB, Hamiltonian Foster RLGC `.subckt` (opt-in `.subckt` ONLY — never mutates `.sNp`), full-vector RWG FE-BI ACA/H², GPU closure (`cuDSS`/`ROCm`/`Warp p=2`), differentiable SDF/CSG, `±15 µm` etch-robust topology, sparse CORK/FEAST, `p=2` AMS-AMG, ORAS-DDM+GenEO, `iSAM2`, `spade` 2D CDT + Dompierre (`rf_mesher.rs`), `E-phi` + AL-Schur, 2-way EM-Thermal-ALE, persistent `PDSessionPool`, harmonic PDE ALE adjoint, and honest FP64-caged learned precond (`DEFAULT_LEARNED_PRECOND_ENABLED=False`). `6` universal optimizations default ON; `27` specialized plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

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
