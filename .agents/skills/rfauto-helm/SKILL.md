---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v2.0.0-rc.1 / Python 2.0.0rc1)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL). Features Kirby-Logg reference-tensor `p=2` Rust contraction (`assembly_p2.rs`), GIL-free Rust `rayon` `p=3` 44-DOF static condensation (`nedelec_p3.rs`, `11.6×`, `6.61e-16` parity) + conformal `hp` (`p=1/2/3`, `0` hanging nodes) + 2D `p=3` vector waveport (`27.6×` accuracy gain vs `p=2`), multi-port analytic conversion-matrix Harmonic Balance coupled to 3D EM internal ports (`MultiPortHarmonicBalanceSolver`, `1.13e-10` Jacobian parity, zero FD), Grivet-Talocia Hamiltonian eigenvalue-perturbation passivity + pure 2-terminal Foster RLGC SPICE `.subckt` synthesis (`macromodel_tdr.py`, `9.67×` less distortion vs global scaling, `1.61e-10` MNA parity, strictly opt-in `.subckt` ONLY — never mutates `.sNp`), experimental FP64-caged learned warm-start/preconditioner & SPD anisotropic mesh metric (`learned_caged_precond.py`, `DEFAULT_LEARNED_PRECOND_ENABLED=False`, honest red-card report in `docs/LEARNED_PRECOND_BENCHMARK.md`), full-vector tangential RWG/Nédélec FE-BI with Wilton (1984)/Duffy singular quadrature + Rust `rayon` octree ACA/H² (`febi_aca.rs`, `febi_aca.py`, `bc_kind="febi"` cutting 10 GHz patch antenna air-box tets `63.4%` & total free DOFs `56.9%`), GPU production closure (`cuDSS` real option passthrough + `CuDSSSymbolicPool`, `ROCm` cached CSR topology & factor reuse + outer FP64 IR, NVIDIA Warp `p=2` Kirby-Logg `STRICT` SoA + CUDA Graph with `1.82e-15` Rust/NumPy CPU fallback), differentiable implicit SDF/CSG 3D geometry primitives (`sdf_csg.py`, `mesh_sdf_csg_domain`, `n_inverted=0`), `±15 µm` 3-field etch-robust topology optimization + CBF MFS/DRC guard (`diff_pixel_schur.py`), Rust 11-pt Keast curved isoparametric `p=2` (`curved_p2.rs`), sparse CORK & FEAST (`100k` DOFs in `< 0.5 s`), `p=2` hierarchical AMS + algebraic AMG, two-channel 2nd-order Robin ORAS-DDM + GenEO (`324.8k` DOFs in `9.15 s`), `iSAM2` dirty-subtree reanalysis (`24.3×`), autonomous clean-room RF mesher (`rf_mesher.rs`: `spade` 2D CDT + Ruppert + Dompierre), Rust `E-phi` + AL-Schur, 2-way EM-Thermal-ALE, persistent `PDSessionPool` (`297.6×`), harmonic PDE ALE adjoint, and `.rfpack.zip v2` (`schema_version: "1.0"`). `6` universal optimizations default ON; `27` specialized domain plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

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
