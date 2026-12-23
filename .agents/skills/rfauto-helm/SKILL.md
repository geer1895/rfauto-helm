---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v2.4.0)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL). Features clean-room Apache-2.0 robust 3D tetrahedralization (`crates/helm_core/src/tet_wild_3d.rs` / `fem/tet_wild_3d.py`: Van Oosterom-Strackee `rayon` GWN `<= 5.33e-15` vs FP64 gold, floating-point envelope vertex snapping with hard `det(J) > 0` + dihedral + boundary self-contact guards, watertight / non-watertight gap + self-intersection / multi-material box + cylinder boolean domains at `n_inverted=0, n_hanging_nodes=0`, passive 3D `p=2` solves), upgraded pure-stdlib `io/layout_importers.py` (hierarchical GDSII `SREF`/`AREF`/`PATH` with cycle & bomb guards, SEMI P39 OASIS binary subset, full depth-guarded KiCad `.kicad_pcb` S-expr AST extracting `segment`, 3-pt `arc`/`gr_arc`, `zone` `filled_polygon`, SMD/THT `pad`, through/blind/buried `via`, routed to both `spade` CDT and `tet_wild_3d`), clean-room format-agnostic Rust Sparse Tensor IR (`sparse_tensor_ir.rs`: `CSR`/`BCSR`/`SELL-C-sigma` auto-selection, `rayon` split-SoA SpMV/SpMM/non-conjugate `u^T A v`, `<= 5.62e-16` vs FP64 gold, `6.98%` SELL padding on irregular `p=2` FEM), Mosaic deterministic roofline operator-to-kernel binder (`hardware/mosaic_binder.py`, 21 red-card bans, `> 2.14e9 nnz` `i64` & OOC escalation), unified `sweep_engine.py` 6-method dispatch registry (`direct_anchor`, `febi`, `oras_ddm`, `ams`, `p3_static_cond`, `ephi_low_freq`), 64-bit Intel oneMKL `pardiso_64` (`i64`) + Out-of-Core (`iparm[59]=0/1/2`) dynamic bridge (`mkl_bridge.rs`, `<= 5.70e-16` IC/OOC & strict non-conjugate `A^T` `iparm[11]=2`, graceful pure-Rust `faer` fallback), `.rfpack.zip v3` all 10 §15.1 optional payload keys + unknown-key passthrough (`manifest.schema_version: "1.0"`), Kirby-Logg reference-tensor `p=2` Rust contraction (`assembly_p2.rs`), Rust `rayon` `p=3` 44-DOF static condensation (`nedelec_p3.rs`, `11.6×`) + conformal `hp` + 2D `p=3` waveport (`27.6×`), multi-port analytic conversion-matrix Harmonic Balance, Grivet-Talocia Hamiltonian eigenvalue-perturbation + pure 2-terminal Foster RLGC SPICE `.subckt` synthesis (strictly opt-in `.subckt` ONLY — never mutates `.sNp`), full-vector RWG/Nédélec FE-BI with Wilton/Duffy + Rust octree ACA/H² (`-63.4%` air tets / `-56.9%` DOFs), GPU production closure (`cuDSS`/`ROCm`/`Warp p=2`), differentiable SDF/CSG, `±15 µm` etch-robust topology + CBF DRC, Rust curved `p=2` (`155.0×`), sparse CORK/FEAST (`100k` DOFs `< 0.5 s`), `p=2` AMS-AMG, ORAS-DDM+GenEO (`324.8k` DOFs in `9.15 s`), `iSAM2` (`24.3×`), autonomous `spade` 2D CDT + Dompierre mesher (`rf_mesher.rs`), Rust `E-phi` + AL-Schur, 2-way EM-Thermal-ALE, persistent `PDSessionPool` (`297.6×`), harmonic PDE ALE adjoint, and honest FP64-caged learned precond report (`DEFAULT_LEARNED_PRECOND_ENABLED=False`). `6` universal optimizations default ON; `27` specialized plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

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
