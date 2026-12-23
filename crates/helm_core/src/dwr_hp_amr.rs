//! Clean-room Goal-Oriented `hp`-DWR (Dual-Weighted Residual) Error Localization &
//! Hierarchical Smoothness Classification Kernel (`W15 / C-330-1`).
//!
//! Strictly enforces Iron Rule 1:
//! - Element DWR pairing `rho_K = sum_{a in K} w_{K,a} * delta_z_{K,a} * r_{K,a}` is
//!   **strictly non-conjugate bilinear** (`(a + jb)*(c + jd) = (ac - bd) + j(ad + bc)`),
//!   NEVER conjugate `.vdot` (`conj(dz) * r`).
//! - Zero C/C++ OpenMP (pure Rust `rayon`), zero GPL/LGPL code.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

type DwrHpCoreOut = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Compute per-element non-conjugate bilinear DWR error indicators and high-order
/// hierarchical smoothness ratios in parallel with `rayon`.
///
/// For each tetrahedron `K`:
/// - `rho_K = sum_{a=0..20} (1 / mult[dof]) * dz[dof] * r[dof]` (exact partition of unity
///   so `sum_K rho_K == dz^T r` to machine precision!).
/// - `eta_dwr[K] = |rho_K|`
/// - `smoothness_sigma[K] = E_hi(K) / (E_tot(K) + 1e-30)` where `E_hi` sums `|u|^2 + |z|^2`
///   over order-2 DOFs (`a = 6..20`) and `E_tot` sums over all 20 DOFs (`a = 0..20`).
#[allow(clippy::too_many_arguments)]
pub fn compute_dwr_hp_indicators_core(
    elem_dofs: &[i64],
    n_tets: usize,
    n_dofs: usize,
    dz_re: &[f64],
    dz_im: &[f64],
    r_re: &[f64],
    r_im: &[f64],
    u_re: &[f64],
    u_im: &[f64],
    z_re: &[f64],
    z_im: &[f64],
) -> Result<DwrHpCoreOut, String> {
    if elem_dofs.len() != n_tets * 20 {
        return Err(format!(
            "elem_dofs length {} does not match n_tets * 20 ({})",
            elem_dofs.len(),
            n_tets * 20
        ));
    }
    for (name, len) in [
        ("dz_re", dz_re.len()),
        ("dz_im", dz_im.len()),
        ("r_re", r_re.len()),
        ("r_im", r_im.len()),
        ("u_re", u_re.len()),
        ("u_im", u_im.len()),
        ("z_re", z_re.len()),
        ("z_im", z_im.len()),
    ] {
        if len != n_dofs {
            return Err(format!("{name} length {len} != n_dofs ({n_dofs})"));
        }
    }

    // Count global DOF multiplicity across tetrahedra for exact partition-of-unity DWR sum
    let mut mult = vec![0u32; n_dofs];
    for &gid in elem_dofs {
        if gid >= 0 && (gid as usize) < n_dofs {
            mult[gid as usize] += 1;
        }
    }

    let per_tet: Vec<(f64, f64, f64, f64, f64)> = (0..n_tets)
        .into_par_iter()
        .map(|k| {
            let base = k * 20;
            let mut rho_re = 0.0f64;
            let mut rho_im = 0.0f64;
            let mut e_lo = 0.0f64;
            let mut e_hi = 0.0f64;

            for a in 0..20 {
                let gid = elem_dofs[base + a];
                if gid < 0 || (gid as usize) >= n_dofs {
                    continue;
                }
                let g = gid as usize;
                let w = 1.0 / (mult[g].max(1) as f64);

                // Strictly NON-CONJUGATE bilinear product: dz * r = (dz_r*r_r - dz_i*r_i) + j(dz_r*r_i + dz_i*r_r)
                let dzr = dz_re[g];
                let dzi = dz_im[g];
                let rr = r_re[g];
                let ri = r_im[g];
                rho_re += w * (dzr * rr - dzi * ri);
                rho_im += w * (dzr * ri + dzi * rr);

                let e_dof = u_re[g] * u_re[g]
                    + u_im[g] * u_im[g]
                    + z_re[g] * z_re[g]
                    + z_im[g] * z_im[g];
                if a < 6 {
                    e_lo += e_dof;
                } else {
                    e_hi += e_dof;
                }
            }

            let eta = (rho_re * rho_re + rho_im * rho_im).sqrt();
            let e_tot = e_lo + e_hi;
            let sigma = if e_tot > 1.0e-30 { e_hi / e_tot } else { 0.0 };
            (eta, rho_re, rho_im, sigma, e_hi)
        })
        .collect();

    let mut eta_dwr = Vec::with_capacity(n_tets);
    let mut rho_re_out = Vec::with_capacity(n_tets);
    let mut rho_im_out = Vec::with_capacity(n_tets);
    let mut sigma_out = Vec::with_capacity(n_tets);
    let mut e_hi_out = Vec::with_capacity(n_tets);
    for (e, rr, ri, sg, eh) in per_tet {
        eta_dwr.push(e);
        rho_re_out.push(rr);
        rho_im_out.push(ri);
        sigma_out.push(sg);
        e_hi_out.push(eh);
    }
    Ok((eta_dwr, rho_re_out, rho_im_out, sigma_out, e_hi_out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn compute_dwr_hp_indicators_rs<'py>(
    py: Python<'py>,
    elem_dofs: PyReadonlyArray2<'py, i64>,
    dz_re: PyReadonlyArray1<'py, f64>,
    dz_im: PyReadonlyArray1<'py, f64>,
    r_re: PyReadonlyArray1<'py, f64>,
    r_im: PyReadonlyArray1<'py, f64>,
    u_re: PyReadonlyArray1<'py, f64>,
    u_im: PyReadonlyArray1<'py, f64>,
    z_re: PyReadonlyArray1<'py, f64>,
    z_im: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let shape = elem_dofs.shape();
    if shape.len() != 2 || shape[1] != 20 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "elem_dofs must have shape (n_tets, 20)",
        ));
    }
    let n_tets = shape[0];
    let n_dofs = dz_re.shape()[0];
    let ed_s = elem_dofs.as_slice()?;
    let dzr_s = dz_re.as_slice()?;
    let dzi_s = dz_im.as_slice()?;
    let rr_s = r_re.as_slice()?;
    let ri_s = r_im.as_slice()?;
    let ur_s = u_re.as_slice()?;
    let ui_s = u_im.as_slice()?;
    let zr_s = z_re.as_slice()?;
    let zi_s = z_im.as_slice()?;

    let (eta, rho_r, rho_i, sigma, e_hi) = py
        .allow_threads(|| {
            compute_dwr_hp_indicators_core(
                ed_s, n_tets, n_dofs, dzr_s, dzi_s, rr_s, ri_s, ur_s, ui_s, zr_s, zi_s,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;

    let d = PyDict::new(py);
    d.set_item("eta_dwr", PyArray1::from_vec(py, eta))?;
    d.set_item("rho_re", PyArray1::from_vec(py, rho_r))?;
    d.set_item("rho_im", PyArray1::from_vec(py, rho_i))?;
    d.set_item("smoothness_sigma", PyArray1::from_vec(py, sigma))?;
    d.set_item("hi_order_energy", PyArray1::from_vec(py, e_hi))?;
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dwr_exact_nonconjugate_partition_of_unity() {
        // Two tetrahedra sharing DOFs 0..6, disjoint DOFs 6..20 and 20..34
        let mut elem_dofs = Vec::with_capacity(40);
        for a in 0..20i64 {
            elem_dofs.push(a);
        }
        for a in 0..6i64 {
            elem_dofs.push(a);
        }
        for a in 20..34i64 {
            elem_dofs.push(a);
        }
        let n_dofs = 34usize;
        let dz_re: Vec<f64> = (0..n_dofs).map(|i| (i as f64 * 0.31).sin()).collect();
        let dz_im: Vec<f64> = (0..n_dofs).map(|i| (i as f64 * 0.47).cos()).collect();
        let r_re: Vec<f64> = (0..n_dofs).map(|i| (i as f64 * 0.73).cos()).collect();
        let r_im: Vec<f64> = (0..n_dofs).map(|i| (i as f64 * 0.19).sin()).collect();

        let (eta, rho_r, rho_i, sigma, _) = compute_dwr_hp_indicators_core(
            &elem_dofs, 2, n_dofs, &dz_re, &dz_im, &r_re, &r_im, &dz_re, &dz_im, &r_re, &r_im,
        )
        .unwrap();

        // Exact global non-conjugate bilinear sum: sum_K rho_K == sum_g dz[g] * r[g]
        let mut g_re = 0.0;
        let mut g_im = 0.0;
        let mut conj_re = 0.0;
        let mut conj_im = 0.0;
        for g in 0..n_dofs {
            g_re += dz_re[g] * r_re[g] - dz_im[g] * r_im[g];
            g_im += dz_re[g] * r_im[g] + dz_im[g] * r_re[g];
            conj_re += dz_re[g] * r_re[g] + dz_im[g] * r_im[g];
            conj_im += dz_re[g] * r_im[g] - dz_im[g] * r_re[g];
        }
        let sum_re: f64 = rho_r.iter().sum();
        let sum_im: f64 = rho_i.iter().sum();
        assert!((sum_re - g_re).abs() < 1.0e-13);
        assert!((sum_im - g_im).abs() < 1.0e-13);
        // Distinct from erroneous conjugate .vdot sum
        assert!(((sum_re - conj_re).hypot(sum_im - conj_im)) > 1.0);
        assert!(eta[0] > 0.0 && eta[1] > 0.0);
        assert!(sigma[0] > 0.0 && sigma[0] < 1.0);
    }
}
