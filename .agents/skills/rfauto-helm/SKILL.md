---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/Warp/cuDSS/ROCm). Use for fast high-Q sweeps, Touchstone .sNp export, APF local tuning reanalysis, 3D p=2 Nedelec / ALE-CBF morphing, GSM cascades, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v3.6.0)

Pure-mathematics frequency-domain & time-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL; Python `3.6.0` ↔ Cargo `3.6.0`). Features optional `[diff]` implicit AD bridge (`fem/diff_bridge.py`: `jax.custom_vjp` & `torch.autograd.Function` + continuous ODE adjoint hook wrapping strictly non-conjugate bilinear adjoints at `2.55e-10` symmetric / `2.19e-10` non-reciprocal / `5.74e-9` ODE vs centered FD, hard Red-Card #19 veto on unrolled Krylov/LU & `wp.Tape`), envelope transient & oscillator ISF phase noise (`active/envelope_phase_noise.py`: Crank-Nicolson RLC step `5.79e-6` vs exact closed-form, nonlinear ACPR `-85.45 -> -21.60 dBc`, Hajimiri-Lee ISF `gamma_rms_sq=0.500030`, `corr=0.999963`, Leeson slope `-20.0000 dB/dec`), 3D multi-material volume topology + curvilinear ILT + overhang DRC (`>= 45 deg`) + clean-room ISO-10303-21 STEP AP214 exporter (`fem/volume_topology_ilt.py`: non-conjugate adjoint `2.99e-9`, zero OpenCASCADE, `255` entities `chi=2`), optional `[data]` Zarr v3 / Parquet `rfauto.physics_factory.v1` data factory + VTU / zero-external-link glTF 2.0 / 1g·10g SAR exporters (`io/physics_data_factory.py`), zero-PCIe-ping-pong GPU-resident sweep pipeline (`backends/gpu_resident_backend.py`: `h2d_pre_sweep_count >= 1`, `host_device_transfers_in_sweep == 0`, `d2h_post_sweep_count == 1`, `rel_y = 5.16e-14`, `rel_s = 2.45e-17`, `max_sv = 0.999723 <= 1.0`, deterministic `cpu_resident_mirror` fallback, zero `.vdot`), optional `[gpu-wgpu]` cross-platform WebGPU/Metal/Vulkan/DX12 prototype (`backends/wgpu_metal_backend.py`: clean-room WGSL split-SoA SpMV & non-conjugate bilinear-dot shaders, `spmv = 0.00`, `dot = 2.61e-16` vs wrong `.vdot` `2.076`), optional `[mpi]` distributed DDM (`backends/distributed_ddm.py`: permissive BSD/MIT/Apache-2.0 whitelist `local_rayon_ddm`/`petsc`/`slepc`/`hypre`/`trilinos`/`scalapack` + hard GPL veto, `LocalMPICommunicator` + Rust `rayon` ORAS `n_ranks=2/4` at `1.32e-14` / `1.08e-14` vs direct FP64), high-order `p=2..6` 3D $H(\text{curl})$ hexahedral sum-factorization + Low-Order Refined (LOR) `p=1` preconditioning (`crates/helm_core/src/matrix_free.rs` + `fem/matrix_free_hcurl.py`: `<= 7.86e-16` vs explicit FP64 CSR gold across `p=2..6`, LOR cuts GMRES iterations `874 -> 30` at `p=4`, `389.6×` / `625.2×` CSR-to-MF memory savings at `p=5/6`), optional `[gpu-triton]` fused complex split-SoA SpMV/SpMM/non-conjugate bilinear-dot kernels (`backends/triton_kernels.py`: zero `.vdot`, transparent Rust/NumPy CPU fallback `<= 3.21e-17`), SuiteSparse strict license-split adapter (`backends/suitesparse_adapter.py`: ONLY Apache-2.0 `graphblas` & BSD-3 `amd`/`colamd` permitted; runtime + full-repo AST CI veto on GPL `umfpack`/`spqr`/`cholmod`, `135` files / `0` violations), 3D nodal DGTD + conservative 2-tier multi-rate LTS + matched UPML (`dgtd_lts.rs` + `timedomain/dgtd_lts.py`, `<= 2.11e-16`, WR-90 pulse `max|dS|=0.00356`, `max_sv=1.000338`), electrically-large SBR-PO + Kouyoumjian–Pathak UTD (`radiation/sbr_po_utd.py`, `0.0000 dB` on $6\lambda$ plate & 90° dihedral, UTD `F(X)` `7.53e-15`), goal-oriented non-conjugate bilinear `hp`-DWR AMR (`dwr_hp_amr.rs` + `fem/dwr_hp_amr.py`, `2.08e-16`), cryogenic superconducting & quantum circuit physics (`quantum/superconducting_epr.py`, §15.1 `quantum_epr.json`), pure-Rust `rayon` 3D quasi-static Q3D panel BEM RLCG + 2D planar DC IR-Drop & broadband PDN (`q3d_pdn.rs` + `sipi/q3d_pdn.py`, §15.1 `pdn_signoff.json`), Rust `rayon` 10-node `P2` 3D linear thermo-elastic FEA (`thermo_elastic_p2.rs`, §15.1 `multiphysics_stress.json`), extended `electro_thermal.py` (transient/radiation/CHT), Vacuum Multipactor & Paschen Gas Corona (`multiphysics/multipactor.py`, §15.1 `multipactor_margin.json`), wired `MaterialSpec` causal dispersion + Gold-Helmreich `GradientRoughnessConductor` & `CausalHurayConductor` SIBC, complete 6-link full-chain non-conjugate adjoints (`solver/full_chain_adjoint.py`), 3D `p=2` driven `floquet_port` + Bloch BCs + TFSF RCS (`fem/floquet_port_3d.py`), clean-room 3D RWG CMA (`rwg_cma.rs`), full 9-scalar non-reciprocal & bianisotropic $3\times 3$ tensors (`assembly_p2.rs`/`curved_p2.rs`/`nedelec_p3.rs`) + unconditional $A^T Y = C$ guard + 3D Polder ferrite circulator, Riemannian anisotropic 3D remeshing (`aniso_remesh_3d.rs`), Barrier/Winslow curved P2 snapping (`curved_snap.rs`), conformal mixed `H(curl)` (`mixed_hcurl.rs`), `tet_wild_3d.rs`, hierarchical GDSII/OASIS/KiCad AST, Sparse Tensor IR (`sparse_tensor_ir.rs`), Mosaic roofline binder (`hardware/mosaic_binder.py`, 21 red-card bans), unified 6-method `sweep_engine.py`, 64-bit `pardiso_64` + OOC (`mkl_bridge.rs`, `faer` fallback), `.rfpack.zip v3` (`manifest.schema_version: "1.0"`), Kirby-Logg `p=2`, Rust `p=3` + `hp` + 2D `p=3` waveport, analytic conversion-matrix HB, Hamiltonian Foster RLGC `.subckt` (opt-in `.subckt` ONLY — never mutates `.sNp`), full-vector RWG FE-BI ACA/H², GPU closure (`cuDSS`/`ROCm`/`Warp p=2`), differentiable SDF/CSG, `±15 µm` etch-robust topology, sparse CORK/FEAST, `p=2` AMS-AMG, ORAS-DDM+GenEO, `iSAM2`, `spade` 2D CDT + Dompierre (`rf_mesher.rs`), `E-phi` + AL-Schur, 2-way EM-Thermal-ALE, persistent `PDSessionPool`, harmonic PDE ALE adjoint, and honest FP64-caged learned precond (`DEFAULT_LEARNED_PRECOND_ENABLED=False`). `6` universal optimizations default ON; `27` specialized plugins default OFF (`rfauto-helm plugins --json`). Every `SolveReceipt` embeds an `AccuracyCertificate` (`schema_version: "3.0"`).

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
