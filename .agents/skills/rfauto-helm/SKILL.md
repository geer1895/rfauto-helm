---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v1.5.0)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL). Features Kirby-Logg reference-tensor `p=2` Rust contraction (`assembly_p2.rs`), full-vector tangential RWG/Nédélec FE-BI with Wilton (1984)/Duffy singular quadrature + Rust `rayon` octree ACA/H² (`febi_aca.rs`, `febi_aca.py`, `bc_kind="febi"` cutting 10 GHz patch antenna air-box tets `63.4%` & total free DOFs `56.9%` with `f0=9.400 GHz`, `min|S11|=-22.80 dB`, `D0=6.36 dBi @ 0°`), GPU production closure (`cuDSS` real option passthrough + `CuDSSSymbolicPool`, `ROCm` cached CSR topology & factor reuse, NVIDIA Warp `p=2` Kirby-Logg `STRICT` SoA + CUDA Graph with `1.82e-15` Rust/NumPy CPU fallback), differentiable implicit SDF/CSG 3D geometry primitives (`sdf_csg.py`, `mesh_sdf_csg_domain`, `param_deriv` `5.66e-13`, `n_inverted=0`), `±15 µm` 3-field etch-robust topology optimization + CBF MFS/DRC guard (`diff_pixel_schur.py`, `9.61e-7` non-conjugate adjoint, all 3 corners passive & `DRC=True`), Rust 11-pt Keast curved isoparametric `p=2` volume & surface mass (`curved_p2.rs`, `curved_geometry=True`, `155.0×` cylindrical cavity `TM010` error reduction), sparse implicit Krylov-CORK & contour-integral FEAST nonlinear eigensolvers (`nonlinear_eigen.py`, `100k` DOFs in `< 0.5 s`, `< 1e-6` accuracy on `f0` & `Q_u`), true `p=2` hierarchical Hiptmair-Xu AMS + pure-algebraic aggregation AMG wired into `block_gcro_dr_solve` (`preconditioner="ams_p2"`), genuine two-channel 2nd-order Robin ORAS-DDM + GenEO coarse space in GIL-free Rust `rayon` (`oras_ddm.rs`, `ddm_3d.py`, `324.8k` DOFs in `9.15 s` at `3.56 GB` peak RSS), deterministic `rf_mesher.rs` GSM brick cache (Blacklist #16 safe), `iSAM2` dirty-subtree elimination-tree reanalysis (`24.3×` local update, `4.66e-15` parity), cross-session disk-persistent `RadixOperatorTree`, iterative `ParametricMorphSession`, autonomous clean-room RF mesher (`rf_mesher.rs`: pure-Rust `spade` 2D CDT + Ruppert + Dompierre extrusion for arbitrary 45°/mitered `TracePoly`, `CircularAntipad`, and true `>=12`-sided cylindrical `ViaCyl`), `rayon`-parallel Rust waveport RHS / 7-pt Dunavant Huygens / 4-pt Keast EPR offloading (`surface_asm.rs`, `<= 1e-15`), Rust arbitrary `tagged_mesh` low-frequency `E-phi` + AL-Schur (`ephi_asm.rs`, `1 Hz`–`1 GHz`), bidirectional 3D EM-Thermal-ALE + Rust Robin convection (`thermal_cpu.rs`, `.rfpack.zip` `thermal_drift.json`), persistent zero-leak `PDSessionPool` (`297.6×`), harmonic PDE ALE + exact bilinear `p=2` shape adjoint (`harmonic_ale.py`), `ozaki2_fp64_emulation` GPU CRT routing, and `.rfpack.zip v2` optional payload keys (`schema_version: "1.0"`). `6` universal optimizations default ON; `27` specialized domain plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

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
