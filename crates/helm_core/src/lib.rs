//! Clean-room Rust core for `rfauto-helm`.
//!
//! Strictly avoids C/C++ OpenMP runtimes (uses `rayon`) to eliminate Windows
//! `libiomp5md.dll` conflicts and maintains 100% Apache-2.0 licensing.

pub mod ale_cbf;
pub mod amr_nvb;
pub mod assembly_cpu;
pub mod assembly_p2;
pub mod batch_r2;
pub mod coloring;
pub mod csc_ruiz;
pub mod curved_p2;
pub mod delaunay_3d;
pub mod ephi_asm;
pub mod error_est;
pub mod febi_aca;
pub mod gstc_thin_copper;
pub mod hb_kernel;
pub mod hilbert;
pub mod layout_boolean;
pub mod mesh_io;
pub mod mkl_bridge;
pub mod oras_ddm;
pub mod osdi_ffi;
pub mod prism_2p5d;
pub mod rf_mesher;
pub mod roofline_fsm;
pub mod schur_hotbox;
pub mod simd_kernels;
pub mod small_dense;
pub mod sparse_lu_faer;
pub mod strumpack_bridge;
pub mod surface_asm;
pub mod symmetry;
pub mod thermal_cpu;
pub mod topology_p2;

use pyo3::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type BudgetPool = Option<(usize, Arc<rayon::ThreadPool>)>;

static DETERMINISTIC_MODE: AtomicBool = AtomicBool::new(false);
static THREAD_BUDGET: AtomicUsize = AtomicUsize::new(0);
static LOCAL_POOL: OnceLock<Mutex<BudgetPool>> = OnceLock::new();

/// Query whether strict bit-exact sequential reduction mode is active.
#[inline]
pub fn is_deterministic_mode() -> bool {
    DETERMINISTIC_MODE.load(Ordering::Relaxed)
}

fn apply_faer_parallelism(deterministic: bool, n_threads: usize) {
    if deterministic || n_threads == 1 {
        faer::set_global_parallelism(faer::Par::Seq);
    } else {
        faer::set_global_parallelism(faer::Par::rayon(n_threads));
    }
}

/// Set process-wide Rust thread budget (`0` = unrestricted/auto, `1` = sequential, `>= 2` = capped pool).
/// Deterministic mode always takes precedence (`1` thread / `faer::Par::Seq`).
/// Returns the previous configured thread budget.
#[pyfunction]
fn set_num_threads_rs(n_threads: usize) -> usize {
    let prev = THREAD_BUDGET.swap(n_threads, Ordering::SeqCst);
    apply_faer_parallelism(is_deterministic_mode(), n_threads);
    let slot = LOCAL_POOL.get_or_init(|| Mutex::new(None));
    if let Ok(mut guard) = slot.lock() {
        if n_threads == 0 {
            *guard = None;
        } else {
            let needs_rebuild = match guard.as_ref() {
                Some((sz, _)) => *sz != n_threads,
                None => true,
            };
            if needs_rebuild {
                match rayon::ThreadPoolBuilder::new().num_threads(n_threads).build() {
                    Ok(pool) => *guard = Some((n_threads, Arc::new(pool))),
                    Err(_) => *guard = None,
                }
            }
        }
    }
    prev
}

/// Query configured Rust thread budget (`0` = unrestricted/auto, `>= 1` = explicit cap).
#[pyfunction]
fn get_num_threads_rs() -> usize {
    THREAD_BUDGET.load(Ordering::Relaxed)
}

/// Execute `f` inside the active thread budget (`deterministic` always forces 1-thread pool).
pub fn with_thread_budget<R: Send, F: FnOnce() -> R + Send>(f: F) -> R {
    let n = if is_deterministic_mode() {
        1
    } else {
        THREAD_BUDGET.load(Ordering::Relaxed)
    };
    if n == 0 {
        return f();
    }
    let slot = LOCAL_POOL.get_or_init(|| Mutex::new(None));
    let pool_opt: Option<Arc<rayon::ThreadPool>> = slot.lock().ok().and_then(|mut guard| {
        match guard.as_ref() {
            Some((sz, p)) if *sz == n => Some(Arc::clone(p)),
            _ => {
                let built = rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()?;
                let arc = Arc::new(built);
                *guard = Some((n, Arc::clone(&arc)));
                Some(arc)
            }
        }
    });
    if let Some(pool) = pool_opt {
        pool.install(f)
    } else {
        f()
    }
}

#[pyfunction]
fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Enable or disable global deterministic sequential execution (`faer::Par::Seq` + ordered sums).
/// Returns the previous boolean state.
#[pyfunction]
fn set_deterministic_mode_rs(enabled: bool) -> bool {
    let prev = DETERMINISTIC_MODE.swap(enabled, Ordering::SeqCst);
    apply_faer_parallelism(enabled, THREAD_BUDGET.load(Ordering::Relaxed));
    prev
}

#[pymodule]
fn _helm_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(set_deterministic_mode_rs, m)?)?;
    m.add_function(wrap_pyfunction!(set_num_threads_rs, m)?)?;
    m.add_function(wrap_pyfunction!(get_num_threads_rs, m)?)?;
    m.add_class::<roofline_fsm::RooflineFsm>()?;

    // Hilbert ordering
    m.add_function(wrap_pyfunction!(hilbert::hilbert_order_points, m)?)?;

    // Columnar rayon assembly & split-SoA SpMM
    m.add_function(wrap_pyfunction!(assembly_cpu::assemble_nedelec_tet_csr, m)?)?;
    m.add_function(wrap_pyfunction!(assembly_cpu::csr_spmm_soa_complex128, m)?)?;

    // Deterministic 1/2/3-plane PEC/PMC parity folding
    m.add_function(wrap_pyfunction!(symmetry::fold_symmetric_csr, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::fold_symmetric_csr_batch, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry::fold_rhs, m)?)?;

    // Small dense faer helpers (async harmonic Ritz + LS)
    m.add_function(wrap_pyfunction!(small_dense::solve_small_ls_complex128, m)?)?;
    m.add_function(wrap_pyfunction!(
        small_dense::harmonic_ritz_vectors_complex128,
        m
    )?)?;

    // Runtime-dispatched SIMD fusion (AVX-512 / AVX2+FMA / NEON / scalar)
    m.add_function(wrap_pyfunction!(simd_kernels::fused_cgs2_project_subtract_soa, m)?)?;

    // GIL-free batched O(r^2) QR-stabilized Roussopoulos evaluator
    m.add_function(wrap_pyfunction!(batch_r2::batch_roussopoulos_r2_qr_complex128, m)?)?;

    // Zero-FFI dynamic Rust bridge to 64-bit Intel oneMKL PARDISO (libloading, zero static OpenMP)
    m.add_class::<mkl_bridge::RustMklSymbolicPool64>()?;
    m.add_function(wrap_pyfunction!(mkl_bridge::has_pardiso_64, m)?)?;

    // Fused Rust 2D p=2 waveport (flat + curved 6-node), 3D p=2 surface mass, waveport RHS & Huygens NTFF
    m.add_function(wrap_pyfunction!(surface_asm::assemble_port_2d_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::assemble_port_2d_p2_curved_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::assemble_surface_mass_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::assemble_waveport_rhs_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(surface_asm::extract_huygens_currents_p2_rs, m)?)?;

    // Pure-Rust MIT faer sparse LU symbolic pool & runtime CPU ISA probe
    m.add_function(wrap_pyfunction!(sparse_lu_faer::cpu_isa_info, m)?)?;
    m.add_class::<sparse_lu_faer::FaerSparseSymbolicPool>()?;

    // 3D p=2 Nedelec Kirby-Logg assembly (6-scalar sym, 9-scalar full, shape deriv) + error est + ALE-CBF
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_tet_csr, m)?)?;
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_tet_aniso_csr, m)?)?;
    m.add_function(wrap_pyfunction!(
        assembly_p2::assemble_nedelec_hybrid_p1_p2_tet_aniso_csr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        assembly_p2::assemble_nedelec_p2_tet_full_tensor_csr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(assembly_p2::assemble_nedelec_p2_shape_deriv_csr, m)?)?;
    m.add_function(wrap_pyfunction!(error_est::compute_hcurl_error_indicators_p2, m)?)?;
    m.add_function(wrap_pyfunction!(ale_cbf::ale_cbf_morph_and_check, m)?)?;

    // Curved 10-node isoparametric p=2 (6-scalar & 9-scalar full) + Tree-Cotree cohomology
    m.add_function(wrap_pyfunction!(curved_p2::assemble_curved_nedelec_p2_csr, m)?)?;
    m.add_function(wrap_pyfunction!(
        curved_p2::assemble_curved_nedelec_p2_full_tensor_csr,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(curved_p2::assemble_curved_surface_mass_p2_rs, m)?)?;
    m.add_function(wrap_pyfunction!(ephi_asm::compute_tree_cotree_gauge_rs, m)?)?;

    // Same-mesh pure-Rust P1 steady-state thermal conduction + Robin convection
    m.add_function(wrap_pyfunction!(thermal_cpu::assemble_thermal_tet_p1_csr, m)?)?;
    m.add_function(wrap_pyfunction!(thermal_cpu::assemble_thermal_robin_bc_p1_rs, m)?)?;

    // rayon-parallel ORAS subdomain pool & complex128 symmetric Gauss-Seidel smoother
    m.add_class::<oras_ddm::OrasSubdomainPool>()?;
    m.add_function(wrap_pyfunction!(oras_ddm::symmetric_gs_sweep_csr_soa, m)?)?;

    // Full-vector tangential RWG EFIE/MFIE Wilton+Duffy & rayon octree ACA/H2 operator
    m.add_class::<febi_aca::RwgFebiAcaOperatorRs>()?;

    // Gmsh .msh v4.1 ASCII tagged physical-group mesh reader
    m.add_function(wrap_pyfunction!(mesh_io::read_gmsh_v41_tagged_mesh, m)?)?;

    // Universal fast topology extraction, tri->tet lookup, CSR slice & SoA axpby
    m.add_function(wrap_pyfunction!(topology_p2::extract_tet_p2_dofs_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::lookup_tri_owners_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::slice_csr_submatrix_rs, m)?)?;
    m.add_function(wrap_pyfunction!(topology_p2::axpby_csr_complex128_soa, m)?)?;

    // Conforming 3D Red-Green/NVB tetrahedral mesh refinement (AMR)
    m.add_function(wrap_pyfunction!(amr_nvb::refine_tet_mesh_nvb_rs, m)?)?;

    // Autonomous clean-room RF mesher (spade 2D CDT + Voronoi LFS + Dompierre + O-Grid) & quality audit
    m.add_function(wrap_pyfunction!(rf_mesher::compute_voronoi_lfs_sizing_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::triangulate_pslg_2d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::generate_graded_box_tet_mesh_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::extrude_tri_mesh_dompierre_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::generate_coax_ogrid_tet_mesh_rs, m)?)?;
    m.add_function(wrap_pyfunction!(rf_mesher::audit_tet_mesh_quality_rs, m)?)?;

    // v1.6.0 Board-level 2.5D Prism FEM, Snap-Rounding, GSTC Thin Copper, Ruiz GMRES-IR & Schur Hotbox
    m.add_function(wrap_pyfunction!(
        gstc_thin_copper::eval_dual_sided_gstc_weights_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        csc_ruiz::ruiz_equilibrate_and_solve_sym_csc_rs,
        m
    )?)?;
    m.add_class::<csc_ruiz::RuizFaerSymbolicPool>()?;
    m.add_function(wrap_pyfunction!(csc_ruiz::list_sparse_direct_backends_rs, m)?)?;
    m.add_function(wrap_pyfunction!(
        prism_2p5d::snap_round_and_triangulate_2d_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(prism_2p5d::assemble_prism_2p5d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(
        prism_2p5d::assemble_prism_buffer_ring_delta_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        schur_hotbox::compute_reciprocal_port_s_gradient_rs,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(schur_hotbox::woodbury_update_sym_rs, m)?)?;
    m.add_function(wrap_pyfunction!(schur_hotbox::extract_dense_schur_sym_rs, m)?)?;
    m.add_function(wrap_pyfunction!(schur_hotbox::solve_schur_hotbox_rs, m)?)?;

    // v1.8.0 / v2.0 Clean-room multi-port Piecewise HB, OSDI dynamic loader, Load-Pull & adjoint
    m.add_function(wrap_pyfunction!(osdi_ffi::inspect_osdi_library_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hb_kernel::solve_piecewise_hb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hb_kernel::eval_hb_residual_and_jacobian_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hb_kernel::solve_hb_adjoint_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hb_kernel::solve_hb_load_pull_rs, m)?)?;

    // v2.0 Wave C + v2.3 CAM equivalence: i_overlay integer layout boolean, XOR/Hausdorff, LVS, 3D CDT, ROCm
    m.add_function(wrap_pyfunction!(layout_boolean::clean_layout_polygons_rs, m)?)?;
    m.add_function(wrap_pyfunction!(layout_boolean::expand_round_cap_path_rs, m)?)?;
    m.add_function(wrap_pyfunction!(layout_boolean::polygon_xor_and_hausdorff_rs, m)?)?;
    m.add_function(wrap_pyfunction!(layout_boolean::extract_dc_net_connectivity_rs, m)?)?;
    m.add_function(wrap_pyfunction!(delaunay_3d::tetrahedralize_3d_delaunay_rs, m)?)?;
    m.add_function(wrap_pyfunction!(strumpack_bridge::probe_strumpack_rocm_rs, m)?)?;
    m.add_class::<strumpack_bridge::StrumpackRocmFactorHandle>()?;
    m.add_function(wrap_pyfunction!(hb_kernel::solve_multi_device_hb_rs, m)?)?;
    m.add_function(wrap_pyfunction!(hb_kernel::solve_hb_conversion_matrix_rs, m)?)?;
    Ok(())
}
