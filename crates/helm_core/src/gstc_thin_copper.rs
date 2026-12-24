//! Cancellation-free odd/even decoupled dual-sided GSTC thin-copper kernel (`0 Hz` to `100+ GHz`)
//! with optional causal asymmetric Huray snowball surface roughness and exact analytic `d/d(omega)`.
//!
//! Apache-2.0 clean-room implementation. Strictly `f64` / `Complex64`, zero `HyperDual`,
//! zero OpenMP, zero `1 / omega` division as `omega -> 0`.

use num_complex::Complex64;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::f64::consts::PI;

pub const MU_0: f64 = 4.0e-7 * PI;

/// Causal Huray snowball surface roughness parameters for one side of a copper foil.
#[derive(Debug, Clone, Copy)]
pub struct CausalHurayParams {
    pub sphere_radius_m: f64,
    pub area_ratio: f64,
}

impl CausalHurayParams {
    pub const SMOOTH: Self = Self {
        sphere_radius_m: 0.5e-6,
        area_ratio: 0.0,
    };

    /// Cancellation-free excess Huray roughness `delta(omega) = K(omega) - 1` and `d(delta)/d(omega)`:
    /// `delta(omega) = area_ratio * gamma_a^2 / (gamma_a^2 + 1.5 * gamma_a + 1.5)`.
    /// Keeping `delta` separate from `1.0` avoids catastrophic cancellation in `1/K_top - 1/K_bot`
    /// at low frequencies where `|delta| << 1`.
    #[inline]
    pub fn excess_and_deriv(&self, omega_rad_s: f64, sigma_s_m: f64) -> (Complex64, Complex64) {
        if self.area_ratio <= 0.0 || omega_rad_s <= 0.0 || self.sphere_radius_m <= 0.0 {
            return (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
        }
        let c_a = MU_0 * sigma_s_m * self.sphere_radius_m * self.sphere_radius_m;
        let ga2 = Complex64::new(0.0, omega_rad_s * c_a);
        let dga2_dw = Complex64::new(0.0, c_a);
        let ga = ga2.sqrt();
        let dga_dw = dga2_dw / (2.0 * ga);

        let num = self.area_ratio * ga2;
        let dnum_dw = self.area_ratio * dga2_dw;
        let den = ga2 + Complex64::new(1.5, 0.0) * ga + Complex64::new(1.5, 0.0);
        let dden_dw = dga2_dw + Complex64::new(1.5, 0.0) * dga_dw;

        let delta = num / den;
        let ddelta_dw = (dnum_dw * den - num * dden_dw) / (den * den);
        (delta, ddelta_dw)
    }

    #[inline]
    pub fn impedance_multiplier(&self, omega_rad_s: f64, sigma_s_m: f64) -> Complex64 {
        Complex64::new(1.0, 0.0) + self.excess_and_deriv(omega_rad_s, sigma_s_m).0
    }
}

/// Non-dimensional odd/even/cross dual-sided GSTC weak-form weights and exact `d/d(omega)`.
#[derive(Debug, Clone, Copy)]
pub struct DualSidedGstcWeights {
    pub w_even: Complex64,
    pub w_odd: Complex64,
    pub w_cross: Complex64,
    pub dw_even_domega: Complex64,
    pub dw_odd_domega: Complex64,
    pub dw_cross_domega: Complex64,
}

/// Exact cancellation-free non-dimensional weak-form weights and analytic frequency derivatives
/// `d/d(omega)` valid continuously from strict DC (`omega = 0.0`) through `100+ GHz`.
///
/// Uses a 7-term Bernoulli/Euler Taylor expansion for `|z| < 0.15` so both function values
/// AND frequency derivatives match the closed-form hyperbolic branch to `< 1e-14` at `|z| = 0.15`.
pub fn compute_dual_sided_gstc_weights(
    omega_rad_s: f64,
    thickness_m: f64,
    sigma_s_m: f64,
    length_scale_l0_m: f64,
    rough_top: CausalHurayParams,
    rough_bot: CausalHurayParams,
) -> DualSidedGstcWeights {
    let c_z = MU_0 * sigma_s_m * thickness_m * thickness_m;
    let z_sq = Complex64::new(0.0, omega_rad_s * c_z);
    let dzsq_dw = Complex64::new(0.0, c_z);
    let z_abs = z_sq.norm().sqrt();
    let scale_geom = length_scale_l0_m / thickness_m;

    let (we_s, dwe_du, wo_s, dwo_du) = if z_abs < 0.15 {
        // f_even(u) = u * (1 - u/12 + u^2/120 - 17*u^3/20160
        //                  + 31*u^4/362880 - 691*u^5/79833600 + 5461*u^6/6227020800)
        const CE: [f64; 7] = [
            1.0,
            -1.0 / 12.0,
            1.0 / 120.0,
            -17.0 / 20_160.0,
            31.0 / 362_880.0,
            -691.0 / 79_833_600.0,
            5461.0 / 6_227_020_800.0,
        ];
        // f_odd(u) = 4 + u/3 - u^2/180 + u^3/7560
        //              - u^4/302400 + u^5/11975040 - 691*u^6/326918592000
        const CO: [f64; 7] = [
            4.0,
            1.0 / 3.0,
            -1.0 / 180.0,
            1.0 / 7_560.0,
            -1.0 / 302_400.0,
            1.0 / 11_975_040.0,
            -691.0 / 326_918_592_000.0,
        ];

        // Horner evaluation of f_even(u) = sum_{k=0..6} CE[k] u^{k+1} and its exact derivative
        let mut pe = Complex64::new(CE[6], 0.0);
        let mut dpe = Complex64::new(7.0 * CE[6], 0.0);
        for k in (0..6).rev() {
            pe = pe * z_sq + Complex64::new(CE[k], 0.0);
            dpe = dpe * z_sq + Complex64::new(((k + 1) as f64) * CE[k], 0.0);
        }
        let fe = z_sq * pe;

        // Horner evaluation of f_odd(u) = sum_{k=0..6} CO[k] u^k and its exact derivative
        let mut fo = Complex64::new(CO[6], 0.0);
        let mut dfo = Complex64::new(6.0 * CO[6], 0.0);
        for k in (1..6).rev() {
            fo = fo * z_sq + Complex64::new(CO[k], 0.0);
            dfo = dfo * z_sq + Complex64::new((k as f64) * CO[k], 0.0);
        }
        fo = fo * z_sq + Complex64::new(CO[0], 0.0);

        (
            scale_geom * fe,
            scale_geom * dpe,
            scale_geom * fo,
            scale_geom * dfo,
        )
    } else {
        let z = z_sq.sqrt();
        let half_z = 0.5 * z;
        let tanh_hz = half_z.tanh();
        let coth_hz = Complex64::new(1.0, 0.0) / tanh_hz;
        let cosh_hz = half_z.cosh();
        let sinh_hz = half_z.sinh();
        let sech2 = Complex64::new(1.0, 0.0) / (cosh_hz * cosh_hz);
        let csch2 = Complex64::new(1.0, 0.0) / (sinh_hz * sinh_hz);

        // d/du (2 z tanh(z/2)) = tanh(z/2)/z + 0.5 * sech^2(z/2)
        // d/du (2 z coth(z/2)) = coth(z/2)/z - 0.5 * csch^2(z/2)
        let fe = 2.0 * z * tanh_hz;
        let dfe_du = tanh_hz / z + 0.5 * sech2;
        let fo = 2.0 * z * coth_hz;
        let dfo_du = coth_hz / z - 0.5 * csch2;
        (
            scale_geom * fe,
            scale_geom * dfe_du,
            scale_geom * fo,
            scale_geom * dfo_du,
        )
    };

    let dwe_dw = dwe_du * dzsq_dw;
    let dwo_dw = dwo_du * dzsq_dw;

    let (dt, ddt_dw) = rough_top.excess_and_deriv(omega_rad_s, sigma_s_m);
    let (db, ddb_dw) = rough_bot.excess_and_deriv(omega_rad_s, sigma_s_m);
    let kt = Complex64::new(1.0, 0.0) + dt;
    let kb = Complex64::new(1.0, 0.0) + db;
    let inv_kt = Complex64::new(1.0, 0.0) / kt;
    let inv_kb = Complex64::new(1.0, 0.0) / kb;
    let dinv_kt_dw = -ddt_dw / (kt * kt);
    let dinv_kb_dw = -ddb_dw / (kb * kb);

    let k_sym = 0.5 * (inv_kt + inv_kb);
    let dk_sym_dw = 0.5 * (dinv_kt_dw + dinv_kb_dw);
    // Cancellation-free 0.5 * (1/kt - 1/kb) = 0.5 * (db - dt) / (kt * kb)
    let k_asym = 0.5 * (db - dt) / (kt * kb);
    let dk_asym_dw = 0.5 * (dinv_kt_dw - dinv_kb_dw);

    let avg_s = 0.5 * (we_s + wo_s);
    let davg_s_dw = 0.5 * (dwe_dw + dwo_dw);

    DualSidedGstcWeights {
        w_even: we_s * k_sym,
        w_odd: wo_s * k_sym,
        w_cross: avg_s * k_asym,
        dw_even_domega: dwe_dw * k_sym + we_s * dk_sym_dw,
        dw_odd_domega: dwo_dw * k_sym + wo_s * dk_sym_dw,
        dw_cross_domega: davg_s_dw * k_asym + avg_s * dk_asym_dw,
    }
}

/// Evaluate dual-sided GSTC weights and exact `d/d(omega)` derivatives across `freqs_hz` (`0 Hz..100+ GHz`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    freqs_hz,
    thickness_m = 18.0e-6,
    sigma_s_m = 5.8e7,
    length_scale_l0_m = 1.0e-3,
    rough_top_radius_m = 0.5e-6,
    rough_top_area_ratio = 0.0,
    rough_bot_radius_m = 0.5e-6,
    rough_bot_area_ratio = 0.0,
))]
pub fn eval_dual_sided_gstc_weights_rs<'py>(
    py: Python<'py>,
    freqs_hz: PyReadonlyArray1<'py, f64>,
    thickness_m: f64,
    sigma_s_m: f64,
    length_scale_l0_m: f64,
    rough_top_radius_m: f64,
    rough_top_area_ratio: f64,
    rough_bot_radius_m: f64,
    rough_bot_area_ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if thickness_m <= 0.0 || sigma_s_m <= 0.0 || length_scale_l0_m <= 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "thickness_m, sigma_s_m, and length_scale_l0_m must be strictly positive",
        ));
    }
    let freqs = freqs_hz.as_slice()?;
    let n = freqs.len();
    let r_top = CausalHurayParams {
        sphere_radius_m: rough_top_radius_m,
        area_ratio: rough_top_area_ratio,
    };
    let r_bot = CausalHurayParams {
        sphere_radius_m: rough_bot_radius_m,
        area_ratio: rough_bot_area_ratio,
    };

    let mut we_re = Vec::with_capacity(n);
    let mut we_im = Vec::with_capacity(n);
    let mut wo_re = Vec::with_capacity(n);
    let mut wo_im = Vec::with_capacity(n);
    let mut wc_re = Vec::with_capacity(n);
    let mut wc_im = Vec::with_capacity(n);
    let mut dwe_re = Vec::with_capacity(n);
    let mut dwe_im = Vec::with_capacity(n);
    let mut dwo_re = Vec::with_capacity(n);
    let mut dwo_im = Vec::with_capacity(n);
    let mut dwc_re = Vec::with_capacity(n);
    let mut dwc_im = Vec::with_capacity(n);

    for &f in freqs {
        if !f.is_finite() || f < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Frequency must be finite and >= 0, got {f}"
            )));
        }
        let w = compute_dual_sided_gstc_weights(
            2.0 * PI * f,
            thickness_m,
            sigma_s_m,
            length_scale_l0_m,
            r_top,
            r_bot,
        );
        we_re.push(w.w_even.re);
        we_im.push(w.w_even.im);
        wo_re.push(w.w_odd.re);
        wo_im.push(w.w_odd.im);
        wc_re.push(w.w_cross.re);
        wc_im.push(w.w_cross.im);
        dwe_re.push(w.dw_even_domega.re);
        dwe_im.push(w.dw_even_domega.im);
        dwo_re.push(w.dw_odd_domega.re);
        dwo_im.push(w.dw_odd_domega.im);
        dwc_re.push(w.dw_cross_domega.re);
        dwc_im.push(w.dw_cross_domega.im);
    }

    let out = PyDict::new(py);
    out.set_item("w_even_re", PyArray1::from_vec(py, we_re))?;
    out.set_item("w_even_im", PyArray1::from_vec(py, we_im))?;
    out.set_item("w_odd_re", PyArray1::from_vec(py, wo_re))?;
    out.set_item("w_odd_im", PyArray1::from_vec(py, wo_im))?;
    out.set_item("w_cross_re", PyArray1::from_vec(py, wc_re))?;
    out.set_item("w_cross_im", PyArray1::from_vec(py, wc_im))?;
    out.set_item("dw_even_domega_re", PyArray1::from_vec(py, dwe_re))?;
    out.set_item("dw_even_domega_im", PyArray1::from_vec(py, dwe_im))?;
    out.set_item("dw_odd_domega_re", PyArray1::from_vec(py, dwo_re))?;
    out.set_item("dw_odd_domega_im", PyArray1::from_vec(py, dwo_im))?;
    out.set_item("dw_cross_domega_re", PyArray1::from_vec(py, dwc_re))?;
    out.set_item("dw_cross_domega_im", PyArray1::from_vec(py, dwc_im))?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_t01_gstc_continuity_value_and_derivative_across_switch() {
        let d = 18.0e-6;
        let sigma = 5.8e7;
        let l0 = 1.0e-3;
        let r_top = CausalHurayParams {
            sphere_radius_m: 0.4e-6,
            area_ratio: 0.35,
        };
        let r_bot = CausalHurayParams {
            sphere_radius_m: 0.8e-6,
            area_ratio: 1.4,
        };

        // Strict DC limit: finite, zero NaN, w_even == 0, w_odd == 4 * L0 / d
        let w0 = compute_dual_sided_gstc_weights(0.0, d, sigma, l0, r_top, r_bot);
        assert!(w0.w_even.is_finite() && w0.w_odd.is_finite() && w0.w_cross.is_finite());
        assert_eq!(w0.w_even.norm(), 0.0);
        assert!((w0.w_odd.re - 4.0 * l0 / d).abs() < 1e-12);
        assert_eq!(w0.w_odd.im, 0.0);
        assert_eq!(w0.w_cross.norm(), 0.0);

        // Exact switch frequency |z| = 0.15 => omega_sw = 0.15^2 / (mu_0 * sigma * d^2)
        let omega_sw = (0.15 * 0.15) / (MU_0 * sigma * d * d);
        let eps_rel = 1.0e-12;
        let w_lo =
            compute_dual_sided_gstc_weights(omega_sw * (1.0 - eps_rel), d, sigma, l0, r_top, r_bot);
        let w_hi =
            compute_dual_sided_gstc_weights(omega_sw * (1.0 + eps_rel), d, sigma, l0, r_top, r_bot);

        // Linearly project both sides to the exact switch point omega_sw:
        let d_om = omega_sw * eps_rel;
        let we_l = w_lo.w_even + w_lo.dw_even_domega * d_om;
        let we_r = w_hi.w_even - w_hi.dw_even_domega * d_om;
        let wo_l = w_lo.w_odd + w_lo.dw_odd_domega * d_om;
        let wo_r = w_hi.w_odd - w_hi.dw_odd_domega * d_om;
        let wc_l = w_lo.w_cross + w_lo.dw_cross_domega * d_om;
        let wc_r = w_hi.w_cross - w_hi.dw_cross_domega * d_om;

        assert!((we_l - we_r).norm() / we_r.norm() < 1e-14);
        assert!((wo_l - wo_r).norm() / wo_r.norm() < 1e-14);
        assert!((wc_l - wc_r).norm() / wc_r.norm() < 1e-14);
        assert!(
            (w_lo.dw_even_domega - w_hi.dw_even_domega).norm() / w_hi.dw_even_domega.norm() < 1e-13
        );
        assert!(
            (w_lo.dw_odd_domega - w_hi.dw_odd_domega).norm() / w_hi.dw_odd_domega.norm() < 1e-13
        );
        assert!(
            (w_lo.dw_cross_domega - w_hi.dw_cross_domega).norm() / w_hi.dw_cross_domega.norm()
                < 1e-13
        );

        // High frequency 100 GHz finite and strictly passive (Im(w_even) > 0, Im(w_odd) > 0)
        let w_100g =
            compute_dual_sided_gstc_weights(2.0 * PI * 100.0e9, d, sigma, l0, r_top, r_bot);
        assert!(w_100g.w_even.is_finite() && w_100g.w_odd.is_finite());
        assert!(w_100g.w_even.im > 0.0 && w_100g.w_odd.im > 0.0);
    }
}
