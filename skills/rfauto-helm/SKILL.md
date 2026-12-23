---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / harmonic ALE-CBF morphing, GSM cascades, FE-BI radiation, GDSII/OASIS/KiCad layout meshing, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v1.5.0)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL, zero dead islands; Python `1.5.0` == Cargo `1.5.0`).

Core A-tier capabilities:
- **Fast semi-affine sweeps**: anchor equilibration + Hermite order-1/2 snapshots + non-conjugate Roussopoulos dual-absolute gate (`bilin_dot`, zero `.vdot`) + recycled `Block-GCRO-DR` (`CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR`) + deterministic Roofline fuse.
- **Portable Rust `helm_core` (24 `.rs` modules, zero OpenMP, zero `-C target-cpu=native`, zero unused Python exports)**: Kirby-Logg L1 reference-tensor `p=2` assembly (`59.2×`, 6-scalar symmetric & 9-scalar non-reciprocal/bianisotropic `<= 5.43e-16`), 11-pt Keast curved isoparametric `p=2` tets (`curved_p2.rs`, `21.3×`), autonomous `rf_mesher.rs` (`spade` 2D CDT + Ruppert + Dompierre thin-copper + O-Grid coax + 3D patch antenna + Huygens box), `surface_asm.rs` (3D surface mass, 2D waveport RHS `57.2×`, 7-pt Dunavant Huygens `168.2×`, 4-pt Keast EPR `3,103.5×`), Wilton/Duffy full-vector RWG FE-BI + `rayon` octree ACA/H² (`febi_aca.rs`, `-63.4%` air tets / `-56.9%` DOFs), 64-bit `pardiso_64` + OOC (`mkl_bridge.rs`) with pure-Rust `faer` fallback, 2-channel Robin ORAS-DDM + GenEO (`oras_ddm.rs`, `324.8k` DOFs in `9.15 s` / `3.56 GB` RSS), arbitrary `tagged_mesh` `E-phi` + AL-Schur (`ephi_asm.rs`, `1 Hz–1 GHz`), Bey (1995) conforming 3D Red-Green AMR (`amr_nvb.rs`), and `P1` thermal conduction + Robin convection (`thermal_cpu.rs`).
- **Differentiable physics & optimization**: harmonic PDE ALE-CBF morphing (`harmonic_ale.py`, fixed-topology symbolic LU reuse, exact `p=2` shape adjoint `1.57e-8` vs FD), unconditional non-reciprocal $A^T Y = C$ guard (`solver/adjoint.py`), wired causal dispersion (`Djordjevic-Sarkar`/`Debye`/`Lorentz`/`Drude`) + 64-layer Positive-Real `GradientRoughnessConductor` SIBC (`fem/materials.py`), sparse CORK/FEAST (`100k` DOFs in `< 0.5 s`), `p=2` Hiptmair-Xu AMS + algebraic AMG, `iSAM2` elimination trees (`24.3×`), `±15 µm` etch-robust pixel topology (`diff_pixel_schur.py`), persistent zero-leak `PDSessionPool` (`297.6×`), and pure-stdlib GDSII/OASIS/KiCad importers wired into `mesh-gen --layout-file` / `solve-geom --layout-file`.
- **Modular plugins & interchange**: `6` universal optimizations default ON; `18` specialized plugins default OFF (`rfauto-helm plugins --json`, lazily loaded via `load_plugin()`). Unified `sweep_engine.py` dispatches 5 methods (`direct_anchor`, `febi`, `oras_ddm`, `ams`, `ephi_low_freq`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`) and neutral `.rfpack.zip` preserves `manifest.schema_version: "1.0"` (14 authentic v1/v2 payloads).

## Commands

| Task | Command |
| :--- | :--- |
| Probe hardware, ISA & backends | `rfauto-helm info --json` |
| List 6 universal + 18 opt-in plugins | `rfauto-helm plugins --json` |
| Run built-in math & physics self-test | `rfauto-helm self-test --json` |
| Generate & audit clean-room 3D RF mesh (archetypes / Layout IR / `.gds`·`.oas`·`.kicad_pcb`) | `rfauto-helm mesh-gen [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--layout-file board.gds] --out out.msh --quality-out qa.json --json` |
| End-to-end 3D RF geometry or layout sweep + far-field + harmonic ALE adjoint + `.rfpack.zip` | `rfauto-helm solve-geom [--archetype patch_antenna] [--layout-file board.kicad_pcb] --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json` |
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
