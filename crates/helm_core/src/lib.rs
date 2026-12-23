//! Clean-room Rust core for `rfauto-helm`.
//!
//! Strictly avoids C/C++ OpenMP runtimes (uses `rayon`) to eliminate Windows
//! `libiomp5md.dll` conflicts and maintains 100% Apache-2.0 licensing.

pub mod ale_cbf;
pub mod amr_nvb;
pub mod aniso_remesh_3d;
pub mod assembly_cpu;
pub mod assembly_p2;
pub mod batch_r2;
pub mod coloring;
pub mod curved_p2;
pub mod curved_snap;
pub mod dgtd_lts;
pub mod dwr_hp_amr;
pub mod ephi_asm;
pub mod error_est;
pub mod febi_aca;
pub mod hilbert;
pub mod matrix_free;
pub mod mesh_io;
pub mod mixed_hcurl;
pub mod mkl_bridge;
pub mod nedelec_p3;
pub mod oras_ddm;
pub mod q3d_pdn;
pub mod rf_mesher;
pub mod roofline_fsm;
pub mod rwg_cma;
pub mod simd_kernels;
pub mod small_dense;
pub mod sparse_lu_faer;
pub mod sparse_tensor_ir;
pub mod surface_asm;
pub mod symmetry;
pub mod tet_wild_3d;
pub mod thermal_cpu;
pub mod thermo_elastic_p2;
pub mod topology_p2;

use pyo3::prelude::*;

#[pyfunction]
fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pymodule]
fn _helm_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_class::<roofline_fsm::RooflineFsm>()?;

    // Hilbert ordering
    m.add_function(wrap_pyfunction!(hilbert::hilbert_order_points, m)?)?;

    // Conflict-free coloring & deterministic Gather-by-DOF
    m.add_function(wrap_pyfunction!(coloring::build_gather_by_dof_map, m)?)?;
    m.add_function(wrap_pyfunction!(coloring::color_elements, m)?)?;

    // Columnar rayon assembly & split-SoA SpMV/SpMM
    m.add_function(wrap_pyfunction!(assembly_cpu::assemble_nedelec_tet_csr, m)?)?;
    m.add_function(wrap_pyfunction!(assembly_cpu::csr_spmv_soa_complex128, m)?)?;
    m.add_function(wrap_pyfunction!(assembly_cpu::csr_spmm_soa_complex128, m)?)?;

    // Deterministic 1/2/3-plane PEC/PMC parity folding
    m.add_function(wrap_pyfunction!(symmetry::detect_mirror_symmetry_edges, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::fold_symmetric_csr, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::fold_symmetric_csr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::fold_rhs, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::unfold_solution, m)?)?;

    // Small dense faer helpers (async harmonic Ritz + LS)
    m.add_function(wrap_pyfunction!(small_dense::solve_small_ls_complex128, m)?)?;
    m.add_function(wrap_pyfunction!(
        small_dense::harmonic_ritz_vectors_complex128,
        m
    )?)?;

    // Runtime-dispatched SIMD fusion & SymCSR upper-only SpMM / fused Dual-Gate
    m.add_function(wrap_pyfunction!(simd_kernels::fused_cgs2_project_subtract_soa, m)?)?;
    m.add_function(wrap_pyfunction!(simd_kernels::sym_csr_upper_spmm_soa_complex128, m)?)?;
    m.add_function(wrap_pyfunction!(
        simd_kernels::fused_sym_csr_spmm_residual_dualgate_soa,
        m
    )?)?;

    // GIL-free batched O(r^2) QR-stabilized Roussopoulos evaluator
    m.add_function(wrap_pyfunction!(batch_r2::batch_roussopoulos_r2_qr_complex128, m)?)?;

    // Zero-FFI dynamic Rust bridge to Intel oneMKL PARDISO (libloading, zero static OpenMP)
    m.add_class::<mkl_bridge::RustMklSymbolicPool>()?;
    m.add_class::<mkl_bridge::RustMklSymbolicPool64>()?;
    m.add_function(wrap_pyfunction!(mkl_bridge::has_pardiso_64, m)?)?;
    m.add_function(wrap_pyfunction!(mkl_bridge::set_mkl_threads_local, m)?)?;

    // v2.2 W7: clean-room format-agnostic Sparse Tensor IR (CSR / BCSR / SELL-C-sigma)
    m.add_class::<sparse_tensor_ir::SparseTensorIrRs>()?;
    m.add_function(wrap_pyfunction!(
        sparse_tensor_ir::choose_optimal_sparse_format_rs,
        m
    )?)?;

    // v3.0 fused Rust 2D p=2 waveport, v1.1 3D p=2 surface mass, v1.2 RHS/Huygens/EPR offloading
    m.add_function(wrap_pyfunction!(surface_asm::assemble_port_2d_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::assemble_surface_mass_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::assemble_waveport_rhs_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::extract_huygens_currents_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::compute_epr_p2_rs, m)?)?;

    // Pure-Rust MIT faer sparse LU symbolic pool & runtime CPU ISA probe
    m.add_function(wrap_pyfunction!(sparse_lu_faer::cpu_isa_info, m)?)?;
    m.add_class::<sparse_lu_faer::FaerSparseSymbolicPool>()?;

    // Phase 3, v1.1 & v2.8 W10: 3D p=2 Nedelec Kirby-Logg assembly (6-scalar sym & 9-scalar full)
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_tet_csr, m)?)?;
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_tet_aniso_csr, m)?)?;
    m.add_function(wrap_pyfunction!(
        assembly_p2::assemble_nedelec_p2_tet_full_tensor_csr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_shape_deriv_csr, m)?)?;
    m.add_function(wrap_pyfunction!(error_est::compute_hcurl_error_indicators_p2, m)?)?;
    m.add_function(wrap_pyfunction!(ale_cbf::ale_cbf_morph_and_check, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_free::apply_fdfd_2p5d_stencil_soa, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_free::apply_helmholtz_3d_mf_soa, m)?)?;
    m.add_function(wrap_pyfunction!(
        matrix_free::apply_hcurl_hex_sumfact_soa_rs,
        m
    )?)?;

    // Phase 4 & W2: same-mesh pure-Rust P1 steady-state thermal conduction + Robin convection
    m.add_function(wrap_pyfunction!(thermal_cpu::assemble_thermal_tet_p1_csr, m)?)?;
    m.add_function(wrap_pyfunction!(thermal_cpu::assemble_thermal_robin_bc_p1_rs, m)?)?;

    // v1.3 W2 & v2.8 W10: curved 10-node isoparametric p=2 (6-scalar & 9-scalar full) + E-phi
    m.add_function(wrap_pyfunction!(curved_p2::assemble_curved_nedelec_p2_csr, m)?)?;
    m.add_function(wrap_pyfunction!(
        curved_p2::assemble_curved_nedelec_p2_full_tensor_csr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(curved_p2::assemble_curved_surface_mass_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ephi_asm::assemble_ephi_c_p1_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ephi_asm::assemble_ephi_c_p2_rs, m)?)?;

    // v1.4 W3: rayon-parallel ORAS subdomain pool & complex128 symmetric Gauss-Seidel smoother
    m.add_class::<oras_ddm::OrasSubdomainPool>()?;
    m.add_function(wrap_pyfunction!(oras_ddm::symmetric_gs_sweep_csr_soa, m)?)?;

    // v1.5 W4: full-vector tangential RWG EFIE/MFIE Wilton+Duffy & rayon octree ACA/H2 operator
    m.add_function(wrap_pyfunction!(febi_aca::assemble_rwg_efie_mfie_block_rs, m)?)?;
    m.add_class::<febi_aca::RwgFebiAcaOperatorRs>()?;

    // v1.8 W5 & v2.8 W10: rayon-parallel hierarchical p=3 Nedelec static condensation (sym & full 9-scalar)
    m.add_function(wrap_pyfunction!(nedelec_p3::assemble_nedelec_p3_condensed_rs, m)?)?;
    m.add_function(wrap_pyfunction!(
        nedelec_p3::assemble_nedelec_p3_condensed_full_tensor_rs,
        m
    )?)?;

    // Gmsh .msh v4.1 ASCII mesh reader (legacy + tagged physical groups)
    m.add_function(wrap_pyfunction!(mesh_io::read_gmsh_v41_tet_mesh, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_io::read_gmsh_v41_tagged_mesh, m)?)?;

    // v2.1 universal fast topology extraction, tri->tet lookup, CSR slice & SoA axpby
    m.add_function(wrap_pyfunction!(topology_p2::extract_tet_p2_dofs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::lookup_tri_owners_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::slice_csr_submatrix_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::axpby_csr_complex128_soa, m)?)?;

    // v3.0 conforming 3D Red-Green tetrahedral mesh refinement (AMR)
    m.add_function(wrap_pyfunction!(amr_nvb::refine_tet_mesh_nvb_rs, m)?)?;

    // v1.1-v1.2 autonomous clean-room RF mesher (spade 2D CDT + Dompierre + O-Grid) & quality audit
    m.add_function(wrap_pyfunction!(rf_mesher::triangulate_pslg_2d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::extrude_pslg_dompierre_3d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::generate_graded_box_tet_mesh_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::extrude_tri_mesh_dompierre_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::generate_coax_ogrid_tet_mesh_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::audit_tet_mesh_quality_rs, m)?)?;

    // v2.4 W8: clean-room GWN + floating-point envelope-constrained 3D tetrahedralizer
    m.add_function(wrap_pyfunction!(tet_wild_3d::compute_gwn_rs, m)?)?;
    m.add_function(wrap_pyfunction!(
        tet_wild_3d::tetrahedralize_surface_wild_rs,
        m
    )?)?;

    // v2.6 W9 (Q1 Milestone): Riemannian anisotropic 3D remesher, Barrier/Winslow curved P2
    // snapping & untangling, and conformal mixed H(curl) element family (Tet/Hex/Prism/Pyramid)
    m.add_function(wrap_pyfunction!(
        aniso_remesh_3d::compute_metric_edge_lengths_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        aniso_remesh_3d::anisotropic_remesh_3d_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        curved_snap::eval_curved_p2_jacobians_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        curved_snap::snap_and_untangle_curved_p2_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        mixed_hcurl::assemble_mixed_hcurl_local_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        mixed_hcurl::assemble_mixed_hcurl_csr_rs,
        m
    )?)?;

    // v2.9 W11: clean-room 3D RWG EFIE impedance assembler for Characteristic Mode Analysis (CMA)
    m.add_function(wrap_pyfunction!(
        rwg_cma::assemble_rwg_efie_impedance_rs,
        m
    )?)?;

    // v3.1 W13: clean-room 3D 10-node P2 linear thermo-elastic structural FEA & stress evaluation
    m.add_function(wrap_pyfunction!(
        thermo_elastic_p2::assemble_thermo_elastic_p2_csr_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        thermo_elastic_p2::eval_thermo_elastic_p2_stress_rs,
        m
    )?)?;

    // v3.2 W14: clean-room 3D quasi-static Q3D panel BEM RLCG & planar DC IR-Drop CSR assembler
    m.add_function(wrap_pyfunction!(
        q3d_pdn::assemble_q3d_potential_matrix_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        q3d_pdn::extract_q3d_capacitance_matrix_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        q3d_pdn::assemble_planar_ir_drop_csr_rs,
        m
    )?)?;

    // v3.3 W15: clean-room 3D DGTD+LTS+CFS-UPML time-domain & goal-oriented hp-DWR AMR kernels
    m.add_function(wrap_pyfunction!(dgtd_lts::dgtd_eval_rhs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(dgtd_lts::dgtd_run_lts_rs, m)?)?;
    m.add_function(wrap_pyfunction!(
        dwr_hp_amr::compute_dwr_hp_indicators_rs,
        m
    )?)?;
    Ok(())
}
