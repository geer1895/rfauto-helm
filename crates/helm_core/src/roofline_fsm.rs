//! Zero-exploration deterministic Roofline Cost-Aware Hysteresis FSM (Iron Rule 6).
//!
//! Replaces online Contextual Bandit routing (eliminates cold-start exploration tax
//! and responds deterministically to sharp high-Q resonance transitions).

use pyo3::prelude::*;

/// Action decided by the Roofline Hysteresis FSM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsmAction {
    ContinueIter,
    ReanchorNow,
    DirectPassthrough,
}

impl FsmAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            FsmAction::ContinueIter => "continue_iter",
            FsmAction::ReanchorNow => "reanchor_now",
            FsmAction::DirectPassthrough => "direct_passthrough",
        }
    }
}

#[pyclass]
#[derive(Debug, Clone)]
pub struct RooflineFsm {
    /// Calibrated factorization wall-time (seconds) from first anchor.
    #[pyo3(get)]
    pub t_fact: f64,
    /// Calibrated single Block-FGMRES iteration time (seconds).
    #[pyo3(get)]
    pub t_iter: f64,
    /// Calibrated single SpMV variational verification time (seconds).
    #[pyo3(get)]
    pub t_verify: f64,
    /// Cost threshold factor gamma (default 0.65).
    #[pyo3(get)]
    pub gamma: f64,
    /// Stagnation contraction threshold (default 0.92).
    #[pyo3(get)]
    pub stall_rho: f64,
    /// Consecutive stalled steps required to trip fuse (default 3).
    #[pyo3(get)]
    pub stall_patience: usize,
    /// Consecutive fused frequencies required to enter hysteresis passthrough (default 2).
    #[pyo3(get)]
    pub hysteresis_trips: usize,
    /// Number of frequencies to remain in direct passthrough window before probing again.
    #[pyo3(get)]
    pub passthrough_window: usize,

    consecutive_stalls: usize,
    consecutive_fuses: usize,
    passthrough_remaining: usize,
    prev_residual: Option<f64>,
    elapsed_iter_time: f64,
}

#[pymethods]
impl RooflineFsm {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        t_fact,
        t_iter,
        t_verify,
        gamma = 0.65,
        stall_rho = 0.92,
        stall_patience = 3,
        hysteresis_trips = 2,
        passthrough_window = 3
    ))]
    pub fn new(
        t_fact: f64,
        t_iter: f64,
        t_verify: f64,
        gamma: f64,
        stall_rho: f64,
        stall_patience: usize,
        hysteresis_trips: usize,
        passthrough_window: usize,
    ) -> PyResult<Self> {
        if !t_fact.is_finite()
            || !t_iter.is_finite()
            || !t_verify.is_finite()
            || t_fact <= 0.0
            || t_iter <= 0.0
            || t_verify < 0.0
        {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Timing parameters must be finite and strictly positive (t_verify >= 0)",
            ));
        }
        if !gamma.is_finite() || gamma <= 0.0 || gamma > 1.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "gamma must lie in (0, 1], got {gamma}"
            )));
        }
        if !stall_rho.is_finite() || stall_rho <= 0.0 || stall_rho > 1.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "stall_rho must lie in (0, 1], got {stall_rho}"
            )));
        }
        if stall_patience == 0 || hysteresis_trips == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "stall_patience and hysteresis_trips must be >= 1",
            ));
        }
        Ok(Self {
            t_fact,
            t_iter,
            t_verify,
            gamma,
            stall_rho,
            stall_patience,
            hysteresis_trips,
            passthrough_window,
            consecutive_stalls: 0,
            consecutive_fuses: 0,
            passthrough_remaining: 0,
            prev_residual: None,
            elapsed_iter_time: 0.0,
        })
    }

    /// Call at the start of each frequency point.
    /// Returns "direct_passthrough" if hysteresis window is active, else "continue_iter".
    pub fn begin_frequency(&mut self) -> &'static str {
        self.consecutive_stalls = 0;
        self.prev_residual = None;
        self.elapsed_iter_time = 0.0;
        if self.passthrough_remaining > 0 {
            self.passthrough_remaining -= 1;
            FsmAction::DirectPassthrough.as_str()
        } else {
            FsmAction::ContinueIter.as_str()
        }
    }

    /// Record a converged iterative frequency point (resets consecutive fuse counter).
    pub fn mark_iter_converged(&mut self) {
        self.consecutive_fuses = 0;
        self.consecutive_stalls = 0;
    }

    /// Update the calibrated anchor factorization cost (e.g., after first phase=22 reuse).
    pub fn update_t_fact(&mut self, t_fact: f64) -> PyResult<()> {
        if t_fact <= 0.0 || !t_fact.is_finite() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "t_fact must be finite and strictly positive",
            ));
        }
        self.t_fact = t_fact;
        Ok(())
    }

    /// Observe one outer FGMRES residual norm and step duration; decide whether to fuse.
    pub fn observe_step(
        &mut self,
        residual_norm: f64,
        target_tol: f64,
        step_elapsed_s: f64,
    ) -> &'static str {
        // Blind-spot guard: fail closed immediately on non-finite residual/tol/timing!
        if !residual_norm.is_finite() || !target_tol.is_finite() || !step_elapsed_s.is_finite() {
            self.consecutive_fuses += 1;
            if self.consecutive_fuses >= self.hysteresis_trips {
                self.passthrough_remaining = self.passthrough_window;
                self.consecutive_fuses = 0;
            }
            return FsmAction::ReanchorNow.as_str();
        }
        self.elapsed_iter_time += step_elapsed_s.max(0.0);

        if residual_norm <= target_tol {
            self.mark_iter_converged();
            return FsmAction::ContinueIter.as_str();
        }

        let mut tripped = false;
        if let Some(prev) = self.prev_residual {
            let rho = if prev > 0.0 { residual_norm / prev } else { 1.0 };
            if rho > self.stall_rho {
                self.consecutive_stalls += 1;
            } else {
                self.consecutive_stalls = 0;
            }

            if self.consecutive_stalls >= self.stall_patience {
                tripped = true;
            } else if rho < 1.0 && rho > 0.0 {
                // Estimate remaining steps: ceil(log(tol / r) / log(rho))
                let est_rem_steps = ((target_tol / residual_norm).ln() / rho.ln()).max(0.0);
                let est_total_time = self.elapsed_iter_time + est_rem_steps * self.t_iter;
                if est_total_time > self.gamma * self.t_fact {
                    tripped = true;
                }
            } else {
                // Non-decreasing residual beyond budget check
                if self.elapsed_iter_time > self.gamma * self.t_fact {
                    tripped = true;
                }
            }
        } else if self.elapsed_iter_time > self.gamma * self.t_fact {
            tripped = true;
        }
        self.prev_residual = Some(residual_norm);

        if tripped {
            self.consecutive_fuses += 1;
            if self.consecutive_fuses >= self.hysteresis_trips {
                self.passthrough_remaining = self.passthrough_window;
            }
            FsmAction::ReanchorNow.as_str()
        } else {
            FsmAction::ContinueIter.as_str()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stall_fuse_and_double_hysteresis() {
        // Large t_fact isolates the 3-step stall fuse trigger (rho > 0.92).
        let mut fsm = RooflineFsm::new(1000.0, 0.05, 0.005, 0.65, 0.92, 3, 2, 2).unwrap();

        // Frequency 1: 3 consecutive stalled steps -> ReanchorNow
        assert_eq!(fsm.begin_frequency(), "continue_iter");
        assert_eq!(fsm.observe_step(1.0, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.95, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.91, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.88, 1e-8, 0.05), "reanchor_now");

        // Frequency 2: trips again -> activates hysteresis passthrough
        assert_eq!(fsm.begin_frequency(), "continue_iter");
        assert_eq!(fsm.observe_step(1.0, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.96, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.93, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.90, 1e-8, 0.05), "reanchor_now");

        // Frequency 3 & 4: direct passthrough window
        assert_eq!(fsm.begin_frequency(), "direct_passthrough");
        assert_eq!(fsm.begin_frequency(), "direct_passthrough");
        // Frequency 5: returns to iterative probing
        assert_eq!(fsm.begin_frequency(), "continue_iter");
    }

    #[test]
    fn test_cost_budget_fuse() {
        // Cost trigger: elapsed + est_rem_steps * t_iter > 0.65 * t_fact trips before stall_patience.
        let mut fsm = RooflineFsm::new(1.0, 0.05, 0.005, 0.65, 0.92, 3, 2, 2).unwrap();
        assert_eq!(fsm.begin_frequency(), "continue_iter");
        assert_eq!(fsm.observe_step(1.0, 1e-8, 0.05), "continue_iter");
        assert_eq!(fsm.observe_step(0.95, 1e-8, 0.05), "reanchor_now");
    }
}
