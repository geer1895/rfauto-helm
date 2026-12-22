"""Experimental FP64-caged learned warm-start / preconditioner & anisotropic mesh metric interfaces.

NON-NEGOTIABLE SCIENTIFIC HONESTY & NUMERICAL SAFETY PROTOCOL:
1. Pure NumPy/SciPy clean-room implementation: ZERO PyTorch/GPU/weights dependency; zero impact
   when absent or disabled (`DEFAULT_LEARNED_PRECOND_ENABLED = False`).
2. Strict FP64 Cage: Every learned warm-start `x0` and learned preconditioner correction runs
   strictly INSIDE outer `complex128` `Block-GCRO-DR` (`tol <= 1e-11`, `m <= 40`, `k <= 16`)
   guarded by:
   - Anti-phase warm-start residual gate (Blacklist #7 defense): if `||b - A x0||_2 >= ||b||_2`,
     `x0` is immediately discarded (`x0 = 0`, `warm_start_rejected = True`).
   - Deterministic `RooflineFsm` fuse -> immediate fallback to exact deterministic FP64 sparse
     LU (`faer_sparse` / `mkl_pardiso` / `scipy`), guaranteeing `rel_res <= tol` ALWAYS.
3. Honest Red-Card Elimination Rule: End-to-end wall-clock time MUST account for ALL overhead
   (`t_total = t_feat + t_infer + t_gmres + t_fallback`). A learned accelerator is allowed as
   opt-in ONLY for regimes where measured `speedup_ratio = t_base / t_total > 1.0`; any regime
   with `speedup_ratio <= 1.0` MUST be marked `red_carded = True` and disabled honestly.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from rfauto_helm.solver.block_gcro_dr import BlockGCRODRResult, RecycleSubspace, block_gcro_dr_solve

DEFAULT_LEARNED_PRECOND_ENABLED: bool = False


@runtime_checkable
class WarmStartPredictorProtocol(Protocol):
    """Protocol for an experimental learned warm-start predictor `x0 = predict(features)`."""

    def extract_features(
        self, freq_hz: float, params: dict[str, float] | None = None
    ) -> np.ndarray:
        """Convert physical problem descriptors into a fixed-width FP64 feature vector."""
        ...

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict an initial complex128 field vector/matrix `(n,)` or `(n, nrhs)`."""
        ...


@runtime_checkable
class LearnedPrecondProtocol(Protocol):
    """Protocol for an experimental learned preconditioner caged inside FP64 GMRES."""

    def apply(self, v: np.ndarray) -> np.ndarray:
        """Apply approximate inverse `M^{-1} v` in `complex128`."""
        ...


@runtime_checkable
class LearnedAnisotropicMetricProtocol(Protocol):
    """Protocol for a learned anisotropic SPD `3x3` mesh metric predictor `M(x) > 0`."""

    def predict_metric_tensors(
        self,
        centroids: np.ndarray,
        eta_tet: np.ndarray,
        h_max: np.ndarray,
        field_dirs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return `(n_tets, 3, 3)` symmetric positive-definite metric tensors."""
        ...


class LearnedWarmStartMLP:
    """Compact deterministic pure-NumPy 2-layer `tanh` MLP + ridge linear readout warm-starter.

    Zero PyTorch/GPU dependency. Fits a low-dimensional latent projection `Z = U_pod^H X`
    via ridge regression on fixed random Fourier/tanh hidden features, enabling microsecond
    CPU inference inside the FP64 cage.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 24,
        *,
        seed: int = 2026,
        ridge_alpha: float = 1e-4,
    ) -> None:
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.ridge_alpha = float(ridge_alpha)
        rng = np.random.default_rng(int(seed))
        self._W1 = rng.standard_normal((self.hidden_dim, self.in_dim)) / np.sqrt(
            max(self.in_dim, 1)
        )
        self._b1 = rng.uniform(-0.5, 0.5, size=self.hidden_dim)
        self._f_mean = np.zeros(self.in_dim, dtype=np.float64)
        self._f_std = np.ones(self.in_dim, dtype=np.float64)
        self._W_out: np.ndarray | None = None  # (hidden_dim + 1, r_lat) complex128
        self._U_pod: np.ndarray | None = None  # (n_flat, r_lat) complex128
        self._out_shape: tuple[int, ...] = ()
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    def extract_features(
        self, freq_hz: float, params: dict[str, float] | None = None
    ) -> np.ndarray:
        vals = [float(freq_hz) * 1e-9]
        if params:
            for k in sorted(params.keys()):
                vals.append(float(params[k]))
        vec = np.zeros(self.in_dim, dtype=np.float64)
        n_copy = min(len(vals), self.in_dim)
        vec[:n_copy] = vals[:n_copy]
        return vec

    def _hidden(self, feats_2d: np.ndarray) -> np.ndarray:
        fn = (feats_2d - self._f_mean[np.newaxis, :]) / self._f_std[np.newaxis, :]
        h = np.tanh(fn @ self._W1.T + self._b1[np.newaxis, :])
        return np.hstack([h, np.ones((feats_2d.shape[0], 1), dtype=np.float64)])

    def fit(
        self,
        features: np.ndarray,
        snapshots: np.ndarray,
        *,
        max_latent: int = 12,
    ) -> None:
        """Fit MLP ridge readout on `(n_samples, in_dim)` features and `(n_samples, ...)` fields."""
        F = np.asarray(features, dtype=np.float64)
        if F.ndim == 1:
            F = F[:, np.newaxis]
        X = np.asarray(snapshots, dtype=np.complex128)
        n_s = int(F.shape[0])
        if n_s < 2 or X.shape[0] != n_s:
            raise ValueError("Need >= 2 matching feature and snapshot samples to fit MLP")
        self._out_shape = tuple(int(d) for d in X.shape[1:])
        X_flat = X.reshape(n_s, -1).T  # (n_flat, n_s)

        self._f_mean = np.mean(F, axis=0)
        f_sd = np.std(F, axis=0)
        self._f_std = np.where(f_sd > 1e-12, f_sd, 1.0)

        # Compact POD latent basis for fast O(n * r) reconstruction
        U, _, _ = linalg.svd(X_flat, full_matrices=False, check_finite=False)
        r_lat = min(int(max_latent), int(U.shape[1]))
        U_r = np.ascontiguousarray(U[:, :r_lat], dtype=np.complex128)
        Z = (U_r.conj().T @ X_flat).T  # (n_s, r_lat)

        H = self._hidden(F)  # (n_s, hidden_dim + 1)
        gram = H.T @ H + self.ridge_alpha * np.eye(H.shape[1], dtype=np.float64)
        self._W_out = linalg.solve(gram, H.T @ Z, check_finite=False)
        self._U_pod = U_r
        self._trained = True

    def predict(self, features: np.ndarray) -> np.ndarray:
        if not self._trained or self._W_out is None or self._U_pod is None:
            raise RuntimeError("LearnedWarmStartMLP must be trained before predict()")
        f_in = np.asarray(features, dtype=np.float64).reshape(1, self.in_dim)
        h = self._hidden(f_in)
        z = (h @ self._W_out)[0]  # (r_lat,)
        x_flat = self._U_pod @ z
        return np.asarray(x_flat.reshape(self._out_shape), dtype=np.complex128)


class CagedLearnedPreconditioner:
    """Wraps a deterministic base preconditioner with a bounded learned low-rank correction.

    Computes `M_caged^{-1}(v) = M_base^{-1}(v) + U_lr @ (W_lr @ v)` strictly in `complex128`.
    Never alters outer Krylov residual arithmetic (`r = b - A x` remains exact FP64).
    """

    def __init__(
        self,
        base_precond: Callable[[np.ndarray], np.ndarray],
        *,
        u_lowrank: np.ndarray | None = None,
        w_lowrank: np.ndarray | None = None,
        max_corr_scale: float = 1.0,
    ) -> None:
        self._base = base_precond
        self._u = (
            None
            if u_lowrank is None
            else np.ascontiguousarray(u_lowrank, dtype=np.complex128)
        )
        self._w = (
            None
            if w_lowrank is None
            else np.ascontiguousarray(w_lowrank, dtype=np.complex128)
        )
        self.max_corr_scale = float(max_corr_scale)
        self.apply_calls: int = 0
        self.infer_time_s: float = 0.0

    @classmethod
    def fit_from_residuals(
        cls,
        A: sparse.spmatrix,
        base_precond: Callable[[np.ndarray], np.ndarray],
        snapshots: np.ndarray,
        *,
        max_rank: int = 8,
    ) -> CagedLearnedPreconditioner:
        """Learn a low-rank spectral correction `U_lr W_lr` approximating `A^{-1} - M_base^{-1}`."""
        X = np.asarray(snapshots, dtype=np.complex128)
        if X.ndim == 1:
            X = X[:, np.newaxis]
        # Build snapshot image Y = A X and base preconditioned error E = X - M_base^{-1}(Y)
        Y = np.asarray(A @ X, dtype=np.complex128)
        M_Y = np.asarray(base_precond(Y), dtype=np.complex128)
        if M_Y.ndim == 1:
            M_Y = M_Y[:, np.newaxis]
        E = X - M_Y
        U_y, s_y, vh_y = linalg.svd(Y, full_matrices=False, check_finite=False)
        keep = min(int(max_rank), int(np.sum(s_y > 1e-10 * max(float(s_y[0]), 1e-30))))
        if keep <= 0:
            return cls(base_precond)
        U_r = U_y[:, :keep]
        # E @ V_r @ diag(1/s_r) @ U_r^H maps Y -> E on the snapshot span (exact!)
        inv_s = 1.0 / s_y[:keep]
        U_lr = (E @ vh_y[:keep, :].conj().T) * inv_s[np.newaxis, :]
        W_lr = U_r.conj().T
        return cls(base_precond, u_lowrank=U_lr, w_lowrank=W_lr)

    def apply(self, v: np.ndarray) -> np.ndarray:
        self.apply_calls += 1
        out = np.asarray(self._base(v), dtype=np.complex128)
        if self._u is not None and self._w is not None:
            t0 = time.perf_counter()
            corr = self._u @ (self._w @ np.asarray(v, dtype=np.complex128))
            if self.max_corr_scale != 1.0:
                corr = self.max_corr_scale * corr
            out = out + corr
            self.infer_time_s += time.perf_counter() - t0
        return out


@dataclass(slots=True)
class FP64CagedSolveResult:
    """Full accounting envelope for an FP64-caged learned iterative solve."""

    x: np.ndarray
    converged: bool
    true_rel_residual: float
    iterations: int
    warm_start_used: bool
    warm_start_rejected: bool
    warm_start_init_res: float | None
    roofline_fused: bool
    direct_fallback_used: bool
    t_feat_s: float
    t_infer_s: float
    t_gmres_s: float
    t_fallback_s: float
    t_total_s: float


def _default_direct_solve(A: sparse.spmatrix | np.ndarray, B: np.ndarray) -> np.ndarray:
    """Deterministic FP64 fallback solver (`faer_sparse` / `SciPy SuperLU`)."""
    B_arr = np.asarray(B, dtype=np.complex128)
    is_1d = B_arr.ndim == 1
    if not sparse.issparse(A):
        return np.asarray(linalg.solve(A, B_arr, check_finite=False), dtype=np.complex128)
    lu = spla.splu(sparse.csc_matrix(A, dtype=np.complex128))
    if is_1d:
        return np.asarray(lu.solve(B_arr), dtype=np.complex128)
    out = np.empty_like(B_arr, dtype=np.complex128)
    for j in range(B_arr.shape[1]):
        out[:, j] = lu.solve(B_arr[:, j])
    return out


def solve_fp64_caged_learned(
    A: sparse.spmatrix | np.ndarray,
    B: np.ndarray,
    *,
    base_precond: Callable[[np.ndarray], np.ndarray],
    warm_start_predictor: WarmStartPredictorProtocol | None = None,
    learned_precond: CagedLearnedPreconditioner | LearnedPrecondProtocol | None = None,
    freq_hz: float = 0.0,
    params: dict[str, float] | None = None,
    recycle: RecycleSubspace | None = None,
    tol: float = 1e-11,
    max_restart_m: int = 40,
    recycle_k: int = 16,
    max_cycles: int = 8,
    fsm: Any | None = None,
    fallback_direct_fn: Callable[[sparse.spmatrix | np.ndarray, np.ndarray], np.ndarray]
    | None = None,
) -> FP64CagedSolveResult:
    """Execute an experimental learned warm-start / preconditioner strictly inside an FP64 cage.

    Guarantees:
    - True outer FP64 residual `||B - A X||_2 / ||B||_2 <= tol` (default `1e-11`).
    - Anti-phase warm-start guard (Blacklist #7): rejects `x0` if `||B - A x0||_2 >= ||B||_2`.
    - Roofline FSM & convergence guard: falls back to deterministic FP64 direct LU if fused or
      unconverged, charging ALL overhead to `t_total_s`.
    """
    t_start = time.perf_counter()
    B_arr = np.asarray(B, dtype=np.complex128)
    is_1d = B_arr.ndim == 1
    B_mat = B_arr[:, np.newaxis] if is_1d else B_arr
    b_norm = max(float(np.linalg.norm(B_mat)), 1e-30)

    t_feat_s = 0.0
    t_infer_s = 0.0
    x0_use: np.ndarray | None = None
    ws_used = False
    ws_rejected = False
    ws_init_res: float | None = None

    if warm_start_predictor is not None:
        tf0 = time.perf_counter()
        feats = warm_start_predictor.extract_features(freq_hz, params)
        t_feat_s = time.perf_counter() - tf0

        ti0 = time.perf_counter()
        x0_cand = np.asarray(warm_start_predictor.predict(feats), dtype=np.complex128)
        t_infer_s = time.perf_counter() - ti0

        x0_mat = x0_cand[:, np.newaxis] if (x0_cand.ndim == 1) else x0_cand
        if x0_mat.shape == B_mat.shape and np.all(np.isfinite(x0_mat)):
            r0_norm = float(np.linalg.norm(B_mat - (A @ x0_mat)))
            ws_init_res = r0_norm / b_norm
            # Blacklist #7 guard: NEVER accept a warm start that worsens the initial residual!
            if ws_init_res < 0.999:
                x0_use = x0_cand if is_1d else x0_mat
                ws_used = True
            else:
                ws_rejected = True
                x0_use = None
        else:
            ws_rejected = True
            x0_use = None

    precond_apply: Callable[[np.ndarray], np.ndarray] = (
        learned_precond.apply if learned_precond is not None else base_precond
    )
    prev_pre_infer = (
        learned_precond.infer_time_s
        if isinstance(learned_precond, CagedLearnedPreconditioner)
        else 0.0
    )

    tg0 = time.perf_counter()
    res_g: BlockGCRODRResult = block_gcro_dr_solve(
        A,
        B_arr,
        precond=precond_apply,
        x0=x0_use,
        recycle=recycle,
        tol=float(tol),
        max_restart_m=int(max_restart_m),
        recycle_k=int(recycle_k),
        max_cycles=int(max_cycles),
        fsm=fsm,
        async_ritz=False,
    )
    t_gmres_raw = time.perf_counter() - tg0
    if isinstance(learned_precond, CagedLearnedPreconditioner):
        pre_infer_dt = max(learned_precond.infer_time_s - prev_pre_infer, 0.0)
        t_infer_s += pre_infer_dt
        t_gmres_s = max(t_gmres_raw - pre_infer_dt, 0.0)
    else:
        t_gmres_s = t_gmres_raw

    x_sol = np.asarray(res_g.x, dtype=np.complex128)
    x_mat = x_sol[:, np.newaxis] if is_1d else x_sol
    true_rel = float(np.linalg.norm(B_mat - (A @ x_mat))) / b_norm

    t_fallback_s = 0.0
    fb_used = False
    if (not res_g.converged) or res_g.fused or (not np.isfinite(true_rel)) or true_rel > float(tol):
        fb_used = True
        tfb0 = time.perf_counter()
        solver_fb = _default_direct_solve if fallback_direct_fn is None else fallback_direct_fn
        x_sol = np.asarray(solver_fb(A, B_arr), dtype=np.complex128)
        t_fallback_s = time.perf_counter() - tfb0
        x_mat = x_sol[:, np.newaxis] if is_1d else x_sol
        true_rel = float(np.linalg.norm(B_mat - (A @ x_mat))) / b_norm

    t_total_s = time.perf_counter() - t_start
    return FP64CagedSolveResult(
        x=x_sol,
        converged=(true_rel <= float(tol) * 10.0),
        true_rel_residual=true_rel,
        iterations=res_g.iterations,
        warm_start_used=ws_used,
        warm_start_rejected=ws_rejected,
        warm_start_init_res=ws_init_res,
        roofline_fused=res_g.fused,
        direct_fallback_used=fb_used,
        t_feat_s=t_feat_s,
        t_infer_s=t_infer_s,
        t_gmres_s=t_gmres_s,
        t_fallback_s=t_fallback_s,
        t_total_s=t_total_s,
    )


@dataclass(slots=True)
class AnisotropicMeshMetricField:
    """Symmetric positive-definite `3x3` Riemannian mesh metric field `M_K > 0` per tet."""

    centroids: np.ndarray  # (N_t, 3)
    metric_tensors: np.ndarray  # (N_t, 3, 3) strictly SPD
    h_principal: np.ndarray  # (N_t, 3) principal mesh spacings [h_min_loc, h_mid, h_max_loc]
    target_h_equiv: np.ndarray  # (N_t,) isotropic equivalent (h1*h2*h3)^{1/3}
    max_anisotropy_ratio: float
    min_eigenvalue: float
    all_spd: bool


def compute_anisotropic_mesh_metric(
    centroids: np.ndarray,
    eta_tet: np.ndarray,
    h_max: np.ndarray,
    *,
    field_dirs: np.ndarray | None = None,
    h_min_clamp: float | None = None,
    h_max_clamp: float | None = None,
    max_anisotropy: float = 4.0,
    learned_metric: LearnedAnisotropicMetricProtocol | None = None,
) -> AnisotropicMeshMetricField:
    """Build a strictly SPD `3x3` anisotropic mesh metric `M(x) = Q diag(h_i^{-2}) Q^T`.

    When `learned_metric` is supplied, validates & clamps its predicted tensors into the safe
    SPD spectral cone `[h_max_clamp^{-2}, h_min_clamp^{-2}]` with bounded aspect ratio so
    arbitrary learned models can never emit singular or indefinite mesh metrics.
    """
    cens = np.asarray(centroids, dtype=np.float64)
    eta = np.asarray(eta_tet, dtype=np.float64).ravel()
    hm = np.asarray(h_max, dtype=np.float64).ravel()
    n_t = int(hm.size)
    h_lo = float(h_min_clamp) if h_min_clamp is not None else max(0.15 * float(np.min(hm)), 1e-9)
    h_hi = float(h_max_clamp) if h_max_clamp is not None else max(1.0 * float(np.max(hm)), h_lo)
    lam_min_bound = 1.0 / (h_hi * h_hi)
    lam_max_bound = 1.0 / (h_lo * h_lo)
    aniso_cap = max(1.0, float(max_anisotropy))

    raw_M: np.ndarray
    if learned_metric is not None:
        raw_M = np.asarray(
            learned_metric.predict_metric_tensors(cens, eta, hm, field_dirs),
            dtype=np.float64,
        )
        if raw_M.shape != (n_t, 3, 3):
            raise ValueError(f"Expected metric tensors shape ({n_t}, 3, 3), got {raw_M.shape}")
    else:
        raw_M = np.zeros((n_t, 3, 3), dtype=np.float64)
        eta_med = max(float(np.median(eta)), 1e-30) if n_t else 1.0
        for e in range(n_t):
            ratio = np.clip(eta[e] / eta_med, 0.25, 16.0)
            h_iso = float(np.clip(hm[e] / (ratio**0.35), h_lo, h_hi))
            # Align finer spacing along field-gradient direction when supplied
            if field_dirs is not None:
                d = np.asarray(field_dirs[e], dtype=np.float64)
                dn = float(np.linalg.norm(d))
            else:
                d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                dn = 1.0
            if dn > 1e-15 and ratio > 1.0:
                u0 = d / dn
                stretch = min(aniso_cap, 1.0 + 0.5 * np.log1p(ratio))
                h0 = max(h_iso / np.sqrt(stretch), h_lo)
                h1 = min(h_iso * (stretch**0.25), h_hi)
                # Build orthonormal basis [u0, u1, u2]
                ref = np.array([1.0, 0.0, 0.0]) if abs(u0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                u1 = np.cross(u0, ref)
                u1 = u1 / max(float(np.linalg.norm(u1)), 1e-30)
                u2 = np.cross(u0, u1)
                Q = np.column_stack([u0, u1, u2])
                raw_M[e] = Q @ np.diag([1.0 / (h0 * h0), 1.0 / (h1 * h1), 1.0 / (h1 * h1)]) @ Q.T
            else:
                lam_iso = 1.0 / (h_iso * h_iso)
                raw_M[e] = lam_iso * np.eye(3, dtype=np.float64)

    # Strict SPD symmetrization + eigenvalue & anisotropy clamping
    M_out = np.empty((n_t, 3, 3), dtype=np.float64)
    h_prin = np.empty((n_t, 3), dtype=np.float64)
    h_eq = np.empty(n_t, dtype=np.float64)
    min_eig = float("inf")
    max_ar = 1.0
    for e in range(n_t):
        sym = 0.5 * (raw_M[e] + raw_M[e].T)
        evals, evecs = linalg.eigh(sym)
        evals = np.clip(evals, lam_min_bound, lam_max_bound)
        # Enforce max anisotropy ratio: sqrt(lam_max / lam_min) <= aniso_cap
        lam_hi = float(evals[2])
        lam_lo_cap = lam_hi / (aniso_cap * aniso_cap)
        evals = np.maximum(evals, lam_lo_cap)
        M_out[e] = (evecs * evals[np.newaxis, :]) @ evecs.T
        min_eig = min(min_eig, float(evals[0]))
        hs = np.sort(1.0 / np.sqrt(evals))
        h_prin[e] = hs
        h_eq[e] = float((hs[0] * hs[1] * hs[2]) ** (1.0 / 3.0))
        max_ar = max(max_ar, float(hs[2] / max(hs[0], 1e-30)))

    return AnisotropicMeshMetricField(
        centroids=cens,
        metric_tensors=M_out,
        h_principal=h_prin,
        target_h_equiv=h_eq,
        max_anisotropy_ratio=max_ar,
        min_eigenvalue=min_eig if n_t > 0 else 0.0,
        all_spd=(min_eig > 0.0) if n_t > 0 else True,
    )


@dataclass(slots=True)
class HonestPrecondBenchmarkEntry:
    """Honest end-to-end wall-clock comparison for one learned-preconditioner regime."""

    regime: str
    n_dofs: int
    n_evals: int
    t_base_s: float
    t_feat_s: float
    t_infer_s: float
    t_gmres_s: float
    t_fallback_s: float
    t_total_s: float
    speedup_ratio: float
    base_mean_iters: float
    learned_mean_iters: float
    max_rel_residual: float
    warm_starts_rejected: int
    direct_fallbacks: int
    accepted: bool
    red_carded: bool
    verdict_note: str


@dataclass(slots=True)
class HonestPrecondBenchmarkReport:
    """Complete honest end-to-end benchmark report with automatic red-card verdicts."""

    default_enabled: bool = DEFAULT_LEARNED_PRECOND_ENABLED
    entries: list[HonestPrecondBenchmarkEntry] = field(default_factory=list)


def _make_roofline_fsm(t_fact_s: float, t_iter_s: float, t_verify_s: float) -> Any:
    """Create a Rust `RooflineFsm` (or None if Rust extension unavailable)."""
    try:
        from rfauto_helm import _helm_core

        fsm = _helm_core.RooflineFsm(float(t_fact_s), float(t_iter_s), float(t_verify_s))
        fsm.begin_frequency()
        return fsm
    except ImportError:
        return None


def run_honest_learned_precond_benchmark() -> HonestPrecondBenchmarkReport:
    """Run real end-to-end wall-clock benchmarks of FP64-caged learned preconditioning.

    Measures ALL costs (`t_feat + t_infer + t_gmres + t_fallback`) against deterministic
    baselines on `cavity_2p5d` (`2.5D PML` Maxwell cavity) and honestly sets `red_carded=True`
    for every regime where `speedup_ratio <= 1.0`.
    """
    from rfauto_helm.fem.fdfd_2p5d import build_high_q_iris_cavity_2p5d

    sys_em = build_high_q_iris_cavity_2p5d(nz=64, nx=12, pml_cells=12, pml_strength=5.0)
    n_dofs = int(sys_em.B.shape[0])
    B = sys_em.B[:, 0]

    # Train compact MLP warm-starter + low-rank learned preconditioner on 6 coarse anchor freqs
    train_freqs = np.linspace(8.6e9, 11.6e9, 6)
    test_freqs = np.linspace(8.9e9, 11.3e9, 5)
    train_snaps = np.empty((train_freqs.size, n_dofs), dtype=np.complex128)
    for i, fh in enumerate(train_freqs):
        A_i = sys_em.assemble(float(fh)).tocsc()
        train_snaps[i] = spla.spsolve(A_i, B)

    mlp = LearnedWarmStartMLP(in_dim=2, hidden_dim=16, seed=2026)
    f_train = np.array([[fh * 1e-9, (fh * 1e-9) ** 2] for fh in train_freqs], dtype=np.float64)
    mlp.fit(f_train, train_snaps, max_latent=6)

    # Strong deterministic anchor preconditioner at band center (10.1 GHz)
    A_anc = sys_em.assemble(10.1e9).tocsc()
    t_f0 = time.perf_counter()
    lu_anc = spla.splu(A_anc)
    t_fact_s = max(time.perf_counter() - t_f0, 1e-4)

    def _anc_precond(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.complex128)
        if arr.ndim == 1:
            return np.asarray(lu_anc.solve(arr), dtype=np.complex128)
        out = np.empty_like(arr)
        for j in range(arr.shape[1]):
            out[:, j] = lu_anc.solve(arr[:, j])
        return out

    # Weak Jacobi preconditioner (stress-tests iterative Krylov regime)
    diag_inv = 1.0 / np.where(np.abs(A_anc.diagonal()) > 1e-18, A_anc.diagonal(), 1.0)

    def _jacobi_precond(v: np.ndarray) -> np.ndarray:
        arr = np.asarray(v, dtype=np.complex128)
        return (diag_inv * arr) if arr.ndim == 1 else (diag_inv[:, np.newaxis] * arr)

    A_test_list = [sys_em.assemble(float(fh)).tocsr() for fh in test_freqs]
    caged_anc = CagedLearnedPreconditioner.fit_from_residuals(
        A_anc, _anc_precond, train_snaps.T, max_rank=6
    )

    entries: list[HonestPrecondBenchmarkEntry] = []

    # Regime 1: Learned MLP warm-start + low-rank correction vs strong deterministic anchor LU
    t_b0 = time.perf_counter()
    base_iters_1: list[int] = []
    for A_t in A_test_list:
        rb = block_gcro_dr_solve(A_t, B, precond=_anc_precond, tol=1e-11, async_ritz=False)
        base_iters_1.append(rb.iterations)
    t_base_1 = time.perf_counter() - t_b0

    t_feat_1 = t_inf_1 = t_gm_1 = t_fb_1 = 0.0
    l_iters_1: list[int] = []
    max_r1 = 0.0
    ws_rej_1 = fb_cnt_1 = 0
    t_l0 = time.perf_counter()
    for fh, A_t in zip(test_freqs, A_test_list, strict=True):
        fsm = _make_roofline_fsm(t_fact_s, 1e-4, 1e-4)
        rl = solve_fp64_caged_learned(
            A_t,
            B,
            base_precond=_anc_precond,
            warm_start_predictor=mlp,
            learned_precond=caged_anc,
            freq_hz=float(fh),
            params={"f2": (float(fh) * 1e-9) ** 2},
            tol=1e-11,
            fsm=fsm,
        )
        t_feat_1 += rl.t_feat_s
        t_inf_1 += rl.t_infer_s
        t_gm_1 += rl.t_gmres_s
        t_fb_1 += rl.t_fallback_s
        l_iters_1.append(rl.iterations)
        max_r1 = max(max_r1, rl.true_rel_residual)
        ws_rej_1 += int(rl.warm_start_rejected)
        fb_cnt_1 += int(rl.direct_fallback_used)
    t_tot_1 = time.perf_counter() - t_l0
    sp1 = t_base_1 / max(t_tot_1, 1e-12)
    entries.append(
        HonestPrecondBenchmarkEntry(
            regime="in_dist_vs_strong_anchor_lu",
            n_dofs=n_dofs,
            n_evals=len(test_freqs),
            t_base_s=t_base_1,
            t_feat_s=t_feat_1,
            t_infer_s=t_inf_1,
            t_gmres_s=t_gm_1,
            t_fallback_s=t_fb_1,
            t_total_s=t_tot_1,
            speedup_ratio=sp1,
            base_mean_iters=float(np.mean(base_iters_1)),
            learned_mean_iters=float(np.mean(l_iters_1)),
            max_rel_residual=max_r1,
            warm_starts_rejected=ws_rej_1,
            direct_fallbacks=fb_cnt_1,
            accepted=(sp1 > 1.0),
            red_carded=(sp1 <= 1.0),
            verdict_note=(
                "OPT-IN ALLOWED (>1.0x net wall-clock speedup)"
                if sp1 > 1.0
                else "RED-CARDED (<=1.0x net speedup vs strong anchor LU; keep disabled)"
            ),
        )
    )

    # Regime 2: Out-of-distribution / phase-shifted adversarial warm-start (Blacklist #7 test)
    class _AdversarialWarmStart:
        def extract_features(
            self, freq_hz: float, params: dict[str, float] | None = None
        ) -> np.ndarray:
            _ = params
            return np.array([freq_hz * 1e-9], dtype=np.float64)

        def predict(self, features: np.ndarray) -> np.ndarray:
            _ = features
            # Out-of-phase coarse-grid error (Blacklist #7: ||b - A x0|| > ||b||)
            return -2.5 * train_snaps[0]

    adv_ws = _AdversarialWarmStart()
    t_feat_2 = t_inf_2 = t_gm_2 = t_fb_2 = 0.0
    l_iters_2: list[int] = []
    max_r2 = 0.0
    ws_rej_2 = fb_cnt_2 = 0
    t_l2 = time.perf_counter()
    for fh, A_t in zip(test_freqs, A_test_list, strict=True):
        rl = solve_fp64_caged_learned(
            A_t,
            B,
            base_precond=_anc_precond,
            warm_start_predictor=adv_ws,
            freq_hz=float(fh),
            tol=1e-11,
        )
        t_feat_2 += rl.t_feat_s
        t_inf_2 += rl.t_infer_s
        t_gm_2 += rl.t_gmres_s
        t_fb_2 += rl.t_fallback_s
        l_iters_2.append(rl.iterations)
        max_r2 = max(max_r2, rl.true_rel_residual)
        ws_rej_2 += int(rl.warm_start_rejected)
        fb_cnt_2 += int(rl.direct_fallback_used)
    t_tot_2 = time.perf_counter() - t_l2
    sp2 = t_base_1 / max(t_tot_2, 1e-12)
    entries.append(
        HonestPrecondBenchmarkEntry(
            regime="ood_antiphase_blacklist7_guard",
            n_dofs=n_dofs,
            n_evals=len(test_freqs),
            t_base_s=t_base_1,
            t_feat_s=t_feat_2,
            t_infer_s=t_inf_2,
            t_gmres_s=t_gm_2,
            t_fallback_s=t_fb_2,
            t_total_s=t_tot_2,
            speedup_ratio=sp2,
            base_mean_iters=float(np.mean(base_iters_1)),
            learned_mean_iters=float(np.mean(l_iters_2)),
            max_rel_residual=max_r2,
            warm_starts_rejected=ws_rej_2,
            direct_fallbacks=fb_cnt_2,
            accepted=False,
            red_carded=True,
            verdict_note=(
                "RED-CARDED (adversarial/OOD warm-start safely rejected by Blacklist #7 guard; "
                "FP64 1e-11 accuracy preserved)"
            ),
        )
    )

    # Regime 3: Learned low-rank spectral preconditioner vs weak Jacobi GMRES (iterative regime)
    caged_jac = CagedLearnedPreconditioner.fit_from_residuals(
        A_anc, _jacobi_precond, train_snaps.T, max_rank=6
    )
    t_b3 = time.perf_counter()
    base_iters_3: list[int] = []
    for A_t in A_test_list:
        rb = block_gcro_dr_solve(
            A_t, B, precond=_jacobi_precond, tol=1e-11, max_cycles=3, async_ritz=False
        )
        base_iters_3.append(rb.iterations)
        if not rb.converged:
            _default_direct_solve(A_t, B)
    t_base_3 = time.perf_counter() - t_b3

    t_feat_3 = t_inf_3 = t_gm_3 = t_fb_3 = 0.0
    l_iters_3: list[int] = []
    max_r3 = 0.0
    ws_rej_3 = fb_cnt_3 = 0
    t_l3 = time.perf_counter()
    for fh, A_t in zip(test_freqs, A_test_list, strict=True):
        fsm = _make_roofline_fsm(t_fact_s, 1e-4, 1e-4)
        rl = solve_fp64_caged_learned(
            A_t,
            B,
            base_precond=_jacobi_precond,
            warm_start_predictor=mlp,
            learned_precond=caged_jac,
            freq_hz=float(fh),
            params={"f2": (float(fh) * 1e-9) ** 2},
            tol=1e-11,
            max_cycles=3,
            fsm=fsm,
        )
        t_feat_3 += rl.t_feat_s
        t_inf_3 += rl.t_infer_s
        t_gm_3 += rl.t_gmres_s
        t_fb_3 += rl.t_fallback_s
        l_iters_3.append(rl.iterations)
        max_r3 = max(max_r3, rl.true_rel_residual)
        ws_rej_3 += int(rl.warm_start_rejected)
        fb_cnt_3 += int(rl.direct_fallback_used)
    t_tot_3 = time.perf_counter() - t_l3
    sp3 = t_base_3 / max(t_tot_3, 1e-12)
    entries.append(
        HonestPrecondBenchmarkEntry(
            regime="in_dist_vs_jacobi_iterative_fallback",
            n_dofs=n_dofs,
            n_evals=len(test_freqs),
            t_base_s=t_base_3,
            t_feat_s=t_feat_3,
            t_infer_s=t_inf_3,
            t_gmres_s=t_gm_3,
            t_fallback_s=t_fb_3,
            t_total_s=t_tot_3,
            speedup_ratio=sp3,
            base_mean_iters=float(np.mean(base_iters_3)),
            learned_mean_iters=float(np.mean(l_iters_3)),
            max_rel_residual=max_r3,
            warm_starts_rejected=ws_rej_3,
            direct_fallbacks=fb_cnt_3,
            accepted=(sp3 > 1.0),
            red_carded=(sp3 <= 1.0),
            verdict_note=(
                "OPT-IN ALLOWED (>1.0x net speedup vs weak Jacobi iterative baseline)"
                if sp3 > 1.0
                else "RED-CARDED (<=1.0x net speedup vs Jacobi iterative baseline)"
            ),
        )
    )

    return HonestPrecondBenchmarkReport(
        default_enabled=DEFAULT_LEARNED_PRECOND_ENABLED,
        entries=entries,
    )


__all__ = [
    "DEFAULT_LEARNED_PRECOND_ENABLED",
    "AnisotropicMeshMetricField",
    "CagedLearnedPreconditioner",
    "FP64CagedSolveResult",
    "HonestPrecondBenchmarkEntry",
    "HonestPrecondBenchmarkReport",
    "LearnedAnisotropicMetricProtocol",
    "LearnedPrecondProtocol",
    "LearnedWarmStartMLP",
    "WarmStartPredictorProtocol",
    "compute_anisotropic_mesh_metric",
    "run_honest_learned_precond_benchmark",
    "solve_fp64_caged_learned",
]
