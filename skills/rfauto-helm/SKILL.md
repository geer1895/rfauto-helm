---
name: rfauto-helm
description: Clean-room Apache-2.0 frequency-domain Maxwell/Helmholtz EM sweep acceleration engine (Python + Rust CPU default, portable Intel/AMD/ARM/Apple Silicon dispatch, optional MKL/cuDSS/ROCm). Use for fast high-Q sweeps, board-level 2.5D prism FEM + Voronoi LFS + dual-sided GSTC + DC/Tree-Cotree/Gram/Loewner Krylov + Complex Poynting audit, multi-port 1-tone/2-tone Piecewise Harmonic Balance + 1-solve large-signal layout adjoint (dPAE/dp, dP1dB/dp, dIMD3/dp), cascadic p=1->p=2 reciprocal DWR, Touchstone .sNp export, opt-in passive SPICE .subckt ROM, APF/Schur hotbox reanalysis, 3D p=2 Nedelec / harmonic ALE-CBF morphing, GSM cascades, FE-BI radiation, GDSII/OASIS/KiCad layout meshing, and reciprocal/non-reciprocal adjoint sensitivities.
---

# `rfauto-helm` Agent Skill (v1.8.1)

Pure-mathematics frequency-domain EM engine in the RFAuto family (100% standalone, zero `import rfauto`, zero LLM runtime, zero GPL/AGPL, zero dead islands; Python `1.8.1` == Cargo `1.8.1`).

Core A-tier capabilities:
- **Pure-Rust Tree-Cotree spanning forest & discrete cohomology `beta_1` cuts (`v1.8.1`, `ABS-001b`)**: clean-room `compute_tree_cotree_gauge_rs` (`ephi_asm.rs`, `64th` active PyO3 export, zero Gmsh/GPL/OpenMP) computes deterministic PEC-anchored Union-Find spanning forests $T$ and exact signed integer 1-cocycles $h_k \in H^1(K, K_{\text{PEC}})$ via sparse Markowitz elimination over $\mathbb{F}_p$ (rational-reconstruction fallback + exact `i128` $d_1 h_k = 0$ check + negative-index guards). Wired lazily into `LowFreqEPhiSystem` (`method="tree_cotree"`, `compute_diagnostics=False` default so production solves run zero dense SVDs; `1 kHz` box `beta_1=0`, `0.102 ms`, `A_ee` `4.12e10×` drop, `A_saddle` `3.19×` drop; coaxial O-grid `beta_1=1`, `0.232 ms`, `||K_f @ h||/(||K_f|| ||h||)=7.49e-18`, `A_ee` `4.00e6×` drop, `k_cc_null=1`; 2-hole slab `beta_1=2`), `solve_dc_conduction_anchor`, `PrismBoardModel`, CLI `rfauto-helm solve-board --json`, and MCP `helm_solve_board` (`dc_topology`).
- **Clean-room multi-port Piecewise Harmonic Balance & 1-solve layout adjoint (`v1.8.0`, `C-180-HB`)**: pure-Rust `hb_kernel.rs` + `piecewise_hb.py` coupling DC-anchored `Y_EM(k*omega_0)` (`k = 0..H` single-tone & genuine 2-tone quasi-periodic `k1*f1 + k2*f2`, strictly enforcing `k = 0`, direct `dc_s_matrix()` DC) to Shockley Schottky diode (`I_d`, SPICE-identical depletion `C_j`, `R_s`) and 2-port Angelov tanh RF HEMT (`I_ds`, gate clamp, exact-charge `C_gs`/`C_gd`, `C_ds0`, port `R_s`) models via joint Source Stepping + Damped Newton + Residual-Guarded Anderson (`<= 1e-11`, analytical Jacobian `3.15e-11` vs 5-pt FD; HEMT `0.62 ms`, Diode `0.14 ms`), with single-factorization real-transpose layout adjoint backpropagation (`dPout/dp = 1.97e-8`, `dPAE/dp = 1.93e-8`, `dP1dB/dp = 2.08e-8`, `dIMD3/dp = 2.33e-8` vs 5-pt FD on live `PrismBoardModel`, non-finite LU guard), CLI `rfauto-helm solve-hb`, 7th MCP tool `helm_solve_hb`, and `.rfpack.zip` `hb_receipt.json` (`manifest.schema_version = "1.0"`, `files_sha256` verified).
- **Pure-math & geometry convergence acceleration (`v1.7.0`, audited `v1.8.1`)**: `O(N^2)` half-gap + incident-circumradius Step-0 sizing (`compute_voronoi_lfs_sizing_rs`, `0.283 ms`, `44.3×` slit/far contrast, `min_angle >= 22°`; `ABS-013` pruned in `v1.8.1`), cascadic `p=1→p=2` Reciprocal DWR + Rust NVB (`extra_adjoint_lu_count = 0`, strict `bilin_dot`, `2.47–2.72×` vs uniform fine `p=2`, `-73.4%` DOFs, `max|dS| = 0.0211` vs coarse `0.0821`), exact `r×r` Gram/QR full-order residual (`20.69×` vs SpMM, `2.87e-12`) + Loewner/passivity-breach anchor selection + pre-flight-probed fixed-topology `prefix_v_real` reuse (`2.54×` stripline; stale high-Dk Si prefix discarded at `1.13×`), zero-extra-solve reciprocal adjoint region sensitivity attribution ranking (`5.60e-14` sum err, `3.64e-8` vs 5-pt FD), complex-frequency artificial damping homotopy (`alpha → 0.0` with consistent damped gradient + real-axis Poynting signoff), 2.5D DRC + Rust ALE-CBF barrier guard (`det_ratio >= 0.25`), `±15 µm` 3-corner etch Minimax verified on `3` independently rebuilt meshes (`corner_manifest.json`), and `solver_hints.json` + wide-window FSI early-kill.
- **Board-level 2.5D triangular prism FEM, dual-sided GSTC & DC-anchored Krylov (`v1.6.0`, `T01`–`T10`)**: cross-layer 2D Snap-Rounding (`2 µm`, `q=1.8` grading, `spade 2.15` CDT `min_angle >= 22°`), conforming `(p_xy=2, p_z=1)`/`(2,2)` prism extrusion with exact slit-manifold de Rham (`2.19e-16`), cancellation-free `1e-3 Hz..100 GHz` odd/even GSTC thin copper + asymmetric causal Huray roughness (`1.99e-14`), exact upper-CSC complex symmetry (`||A - A^T||_inf == 0.0`), symmetric Ruiz equilibration + `c32`/`c64` GMRES-IR (`3.13e-25` in `1` step on `cond = 1.06e22`), Woodbury (`k <= 300`, `1.43e-14`) & `mkl_pardiso_iparm35`/`faer_sparse_schur` hotbox (`<= 3.71e-14`), zero-extra-solve buffer-ring reciprocal gradient (`3.65e-8` vs 5-pt FD), `0 Hz..20 GHz` Djordjevic-Sarkar DC-anchored Krylov (`6` factorizations, `2.98e-14` midpoint error), online Complex Poynting audit (`7.17e-15`, `poynting_audit.json`, catching thin-PML leakage), and strictly opt-in passive `G-C` SPICE `.subckt` (half-size Hamiltonian `0` crossings, `max_sv = 0.9963 <= 1.0`, never mutates `.sNp`).
- **Fast semi-affine sweeps**: anchor equilibration + Hermite order-1/2 snapshots + non-conjugate Roussopoulos dual-absolute gate (`bilin_dot`, zero `.vdot`) + recycled `Block-GCRO-DR` (`CholeskyQR2 -> Shifted CholeskyQR3 -> Householder QR`) + deterministic Roofline fuse.
- **Portable Rust `helm_core` (29 `.rs` modules, 64 PyO3 exports, zero OpenMP, zero `-C target-cpu=native`, zero unused Python exports)**: Kirby-Logg L1 reference-tensor `p=2` assembly (`59.2×`, 6-scalar symmetric & 9-scalar non-reciprocal/bianisotropic `<= 5.43e-16`), 11-pt Keast curved isoparametric `p=2` tets (`curved_p2.rs`, `21.3×`), autonomous `rf_mesher.rs` (`spade` 2D CDT + Voronoi LFS + Ruppert + Dompierre thin-copper + O-Grid coax + 3D patch antenna + Huygens box), `prism_2p5d.rs` / `gstc_thin_copper.rs` / `csc_ruiz.rs` / `schur_hotbox.rs` / `hb_kernel.rs`, `surface_asm.rs` (3D surface mass, 2D waveport RHS `57.2×`, 7-pt Dunavant Huygens `168.2×`, 4-pt Keast EPR `3,103.5×`), Wilton/Duffy full-vector RWG FE-BI + `rayon` octree ACA/H² (`febi_aca.rs`, `-63.4%` air tets / `-56.9%` DOFs), 64-bit `pardiso_64` + OOC + `iparm[35]` Schur (`mkl_bridge.rs`) with pure-Rust `faer` fallback, 2-channel Robin ORAS-DDM + GenEO (`oras_ddm.rs`, `324.8k` DOFs in `9.15 s` / `3.56 GB` RSS), arbitrary `tagged_mesh` `E-phi` + AL-Schur + Tree-Cotree / discrete cohomology `beta_1` cuts (`ephi_asm.rs`, `1 Hz–1 GHz`), Bey (1995) conforming 3D Red-Green AMR (`amr_nvb.rs`), and `P1` thermal conduction + Robin convection (`thermal_cpu.rs`).
- **Differentiable physics, plugins & interchange**: harmonic PDE ALE-CBF morphing (`harmonic_ale.py`, exact `p=2` shape adjoint `1.57e-8` vs FD), unconditional non-reciprocal $A^T Y = C$ guard, wired causal dispersion + 64-layer Positive-Real `GradientRoughnessConductor`, sparse CORK/FEAST, `p=2` Hiptmair-Xu AMS + AMG, `iSAM2` elimination trees (`24.3×`), `±15 µm` etch-robust pixel topology, zero-leak `PDSessionPool` (`297.6×`), GDSII/OASIS/KiCad layout bridging, `27` plugins (`6` universal default ON + `21` opt-in via `load_plugin()`), `6` unified sweep methods (`prism_krylov` + 5 others), `7` MCP tools (`helm_solve_hb`, `helm_solve_board` + 5 others), `AccuracyCertificate` (`schema_version: "3.0"`), and `.rfpack.zip` (`manifest.schema_version: "1.0"`, 16 authentic v1/v2 payloads including `hb_receipt.json`).

## Commands

| Task | Command |
| :--- | :--- |
| Probe hardware, ISA & backends | `rfauto-helm info --json` |
| List 6 universal + 21 opt-in plugins | `rfauto-helm plugins --json` |
| Run built-in math & physics self-test | `rfauto-helm self-test --json` |
| Board-level 2.5D prism FEM + Voronoi LFS + DC/Gram Krylov + attribution/homotopy/etch + Poynting + opt-in SPICE | `rfauto-helm solve-board --case {microstrip_50ohm,stripline_50ohm,coupled_filter,waveguide_prism} [--spec spec.json] --f-start 0 --f-stop 20e9 --n-freqs 51 --out board.s2p [--use-voronoi-lfs --poynting-out poynting_audit.json --spice-out rom.subckt --adjoint --gradients-out g.json --sensitivity-map sens.json --optimize --homotopy-alpha 1.5e9 --etch-corners-um 15 --etch-out-dir etch_out --solver-hints hints.json --contract-mask mask.json --rfpack board.rfpack.zip] --json` |
| Multi-port Piecewise Harmonic Balance (1-tone/2-tone) + 1-solve layout adjoint + `hb_receipt.json` | `rfauto-helm solve-hb --case {diode_mixer_match,hemt_pa_match} [--spec spec.json] --f0-ghz 3.5 --n-harmonics 5 --pin-dbm 6.0 [--pin-sweep -16:18:4 --two-tone-df-mhz 10 --adjoint --rfpack hb.rfpack.zip] --json` |
| Generate & audit clean-room 3D RF mesh (archetypes / Layout IR / `.gds`·`.oas`·`.kicad_pcb`, optional Voronoi LFS) | `rfauto-helm mesh-gen [--archetype {rect_waveguide_iris,multilayer_microstrip,coax_ogrid,patch_antenna,layout_ir}] [--layout-file board.gds] [--use-voronoi-lfs] --out out.msh --quality-out qa.json --json` |
| End-to-end 3D RF geometry or layout sweep + cascadic `p=1→p=2` DWR + far-field + harmonic ALE adjoint + `.rfpack.zip` | `rfauto-helm solve-geom [--archetype patch_antenna] [--layout-file board.kicad_pcb] [--cascadic-dwr --use-voronoi-lfs] --n-freqs 21 --out patch.s1p --farfield ff.json --adjoint --gradients-out g.json --rfpack patch.rfpack.zip --json` |
| Run 2.5D PML / 3D sweep + `.s2p` + adjoint + `.rfpack.zip` | `rfauto-helm benchmark --case cavity_2p5d --n-freqs 101 --out out.s2p --report report.html --manifest run.json --adjoint --gradients-out g.json --rfpack out.rfpack.zip --json` |
| Solve external tagged Gmsh v4.1 `.msh` | `rfauto-helm solve-mesh model.msh --ports ports.json --f-start 8.2e9 --f-stop 12.4e9 --n-freqs 21 --out out.s2p --json` |
| Generate Gaussian corners + `corner_manifest.json` | `rfauto-helm corners --case wr90_3d_fem --n-corners 5 --sigma-frac 0.02 --out-dir corners_out --json` |
| Deterministic per-port phase de-embedding | `rfauto-helm deembed in.s2p --delay-ps 12.5 --out out.s2p --json` |
| Optional zero-LLM stdio MCP server (7 tools) | `rfauto-helm mcp` |
| Audit Touchstone `.sNp` physics | `rfauto-helm audit-snp out.s2p --json` |
| Run WR-90 / Combline / Microstrip cases | `rfauto-helm benchmark --case {wr90_waveguide,combline_cavity,microstrip_filter} --n-freqs 51 --json` |
| 60s public arena / out-of-process harness | `python examples/public_arena_60s.py` / `python examples/oop_benchmark_runner.py --case cavity_2p5d --n-freqs 101` |

## Exit Codes
- `0`: success / self-test & Poynting / HB convergence PASS
- `1`: self-test, Poynting, or HB convergence FAIL
- `2`: invalid CLI input

## Minimal Python API
```python
import numpy as np
from rfauto_helm.plugin import rfauto_helm_solver

freqs_hz = np.linspace(0.0, 20.0e9, 51)
receipt = rfauto_helm_solver.solve({"case": "prism_stripline_50ohm", "freqs_hz": freqs_hz})
print(receipt.s_params.s_matrix.shape, receipt.convergence["poynting_audit"]["passed"])
```

## Non-Negotiable Guardrails
1. Never call `.vdot` in bilinear variational gates, adjoint sensitivities, or port mode projections — always use `rfauto_helm.solver.bilin.bilin_dot`.
2. Never apply silent passivity enforcement or matrix symmetrization before exporting `.sNp` (passive SPICE `.subckt` is strictly opt-in and never alters `.sNp`).
3. Never import `rfauto`, `emerge`, `sparta_solver`, `corvid`, or introduce OpenMP in `crates/helm_core`.
4. Never add `-C target-cpu=native` to Cargo/pyproject manifests (use runtime ISA dispatch).
5. Always preserve `#314` `measured_mask` when exciting only a subset of ports (`excited_ports=[...]`).
6. Run `cargo clippy --all-targets -- -D warnings`, `cargo test --workspace`, `ruff check python tests examples`, `mypy python`, and `pytest -v` after edits.
