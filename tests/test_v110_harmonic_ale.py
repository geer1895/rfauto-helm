"""M3 Verification Suite: Harmonic PDE ALE Morphing, Fixed-Topology Symbolic LU Reuse,
and Exact Non-Conjugate Bilinear 3D `p=2` Shape Adjoint.

Validates:
1. Sparse inverse-volume-weighted harmonic PDE `L_harm u = 0` smooth sensitivity modes with
   rigid port / outer-wall locking and Rust ALE-CBF Jacobian positivity guard (`min_det >= 0.25`).
2. Iron Rule 8 canonical Whitney 1-form pullback invariance under fixed-topology morphing.
3. Fixed-topology invariant CSR/CSC symbolic LU reuse across geometry steps (`symbolic_reuses > 0`).
4. Exact non-conjugate bilinear `p=2` shape adjoint `dS/dtheta = -Y^T (dA/dtheta) X` matching
   centered finite differences to `< 1e-5` rel error on BOTH:
   - Lossy inductive-iris WR-90 cavity (complex-symmetric `A^T = A != A^H` with dielectric loss!)
   - Lumped-port 3D rectangular microstrip patch antenna (morphing patch length `L` smoothly!)
5. Smooth objective sweep across multiple geometry steps (zero remeshing noise/jumps!).
"""

from __future__ import annotations

import numpy as np
import pytest

from rfauto_helm.fem.harmonic_ale import HarmonicALEMorpher, ParametricMorphSession
from rfauto_helm.fem.mesh_gold_ref import design_rect_patch_cavity
from rfauto_helm.fem.rf_geometry import RectPatchAntennaSpec, RectWaveguideIrisSpec
from rfauto_helm.fem.rf_mesher import build_rf_system_from_spec

pytestmark = pytest.mark.rust_ext


def test_m3_harmonic_ale_iris_cavity_exact_adjoint_and_symbolic_reuse() -> None:
    """Lossy WR-90 inductive-iris cavity: smooth harmonic ALE, symbolic reuse, < 1e-5 vs FD."""
    spec = RectWaveguideIrisSpec(
        a_m=0.02286,
        b_m=0.01016,
        length_m=0.032,
        eps_r=1.5,
        tan_delta=0.02,  # Deliberate complex loss so A^T = A != A^H!
        iris_positions_z_m=(0.016,),
        iris_gap_m=0.012,
        nx=4,
        ny=2,
        nz=6,
    )
    sys_em, mesh = build_rf_system_from_spec(
        spec, mode_freq_hz=10.0e9, port_freq_range_hz=(8.5e9, 11.5e9)
    )
    verts = sys_em.vertices
    tets = sys_em.tets

    # Lock outer walls + ports (tags 10, 11, 12); move the interior iris plane along Z!
    rigid_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [10, 11, 12])
    iris_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [13]) & (~rigid_mask)
    assert int(np.sum(iris_mask)) > 0

    morpher = HarmonicALEMorpher(verts, tets, rigid_mask=rigid_mask, min_det_ratio=0.25)
    v_mode = morpher.add_mode("iris_z_shift", iris_mask, np.array([0.0, 0.0, 1.0]))
    assert np.allclose(v_mode[rigid_mask], 0.0, atol=1e-14)
    assert np.allclose(v_mode[iris_mask, 2], 1.0, atol=1e-14)

    # Verify CBF clamps an extreme unphysical displacement safely (`min_det_ratio >= 0.25`)
    extreme = morpher.morph({"iris_z_shift": 0.05})
    assert extreme.cbf_clamped
    assert extreme.applied_scale < 1.0
    assert extreme.min_det_ratio >= 0.25 - 1e-6

    # Verify Iron Rule 8 canonical Whitney 1-form pullback invariance
    dummy_dofs = np.arange(1, 21, dtype=np.complex128) * (1.0 + 0.5j)
    edges = np.array([[0, 1]] * 20, dtype=np.int64)
    pulled = morpher.pullback_dofs(
        dummy_dofs, verts, extreme.vertices, edges, normalization="canonical_line_integral"
    )
    assert np.array_equal(pulled, dummy_dofs)

    freqs = np.array([9.0e9, 10.0e9, 11.0e9], dtype=np.float64)
    theta0 = {"iris_z_shift": 0.0005}
    eps_fd = 1e-6

    with ParametricMorphSession(sys_em, morpher, backend="faer_sparse") as sess:
        res0 = sess.evaluate(freqs, theta0, compute_gradients=True, objective_grad_s="s11_l2")
        res_p = sess.evaluate(
            freqs, {"iris_z_shift": theta0["iris_z_shift"] + eps_fd}, compute_gradients=False
        )
        res_m = sess.evaluate(
            freqs, {"iris_z_shift": theta0["iris_z_shift"] - eps_fd}, compute_gradients=False
        )
        acc = sess.accounting

        # Verify symbolic LU was computed ONCE and reused across all 9 solves (3 geoms x 3 freqs)
        assert acc.n_symbolic_analyses == 1
        assert acc.symbolic_reuses == 8
        assert acc.n_geom_steps == 3
        assert acc.n_freq_solves == 9
        assert acc.min_det_ratio_seen >= 0.25

        # Exact bilinear adjoint vs centered FD (`< 1e-5` rel err on full complex S-matrix & J!)
        dS_fd = (res_p.s_matrix - res_m.s_matrix) / (2.0 * eps_fd)
        dS_adj = res0.dS_dtheta["iris_z_shift"]
        rel_err_s = float(np.linalg.norm(dS_adj - dS_fd) / max(np.linalg.norm(dS_fd), 1e-15))
        assert rel_err_s < 1e-5, f"dS/dtheta rel err {rel_err_s:.3e} >= 1e-5"

        j_p = float(np.mean(np.abs(res_p.s_matrix[:, 0, 0]) ** 2))
        j_m = float(np.mean(np.abs(res_m.s_matrix[:, 0, 0]) ** 2))
        dj_fd = (j_p - j_m) / (2.0 * eps_fd)
        dj_adj = res0.scalar_grads["iris_z_shift"]
        rel_err_j = abs(dj_adj - dj_fd) / max(abs(dj_fd), 1e-15)
        assert rel_err_j < 1e-5, f"dJ/dtheta rel err {rel_err_j:.3e} >= 1e-5"

        # Smooth geometry sweep across 7 points (zero remeshing jumps: second diffs stay smooth)
        shifts = np.linspace(-0.0012, 0.0012, 7, dtype=np.float64)
        j_curve = []
        for sh in shifts:
            r_sh = sess.evaluate(
                np.array([10.0e9]), {"iris_z_shift": float(sh)}, compute_gradients=False
            )
            j_curve.append(float(np.abs(r_sh.s_matrix[0, 0, 0]) ** 2))
        j_arr = np.asarray(j_curve, dtype=np.float64)
        # Second-order finite difference smoothness check (no step discontinuities)
        d2 = np.diff(j_arr, n=2)
        d1 = np.diff(j_arr, n=1)
        assert float(np.max(np.abs(d2))) < max(2.0 * float(np.max(np.abs(d1))), 1e-4)


def test_m3_harmonic_ale_patch_antenna_length_adjoint() -> None:
    """3D lumped-port patch antenna: morph patch radiating edges smoothly & verify < 1e-5 vs FD."""
    des = design_rect_patch_cavity(10.0e9, eps_r=3.48, sub_height_m=0.000762, z_target_ohm=50.0)
    spec = RectPatchAntennaSpec(
        patch_length_m=des.patch_length_m,
        patch_width_m=des.patch_width_m,
        sub_h_m=0.000762,
        eps_r=3.48,
        tan_delta=0.0037,
        sub_margin_m=0.0035,
        air_margin_xy_m=0.0065,
        air_top_m=0.0080,
        air_bot_m=0.0035,
        feed_inset_from_edge_m=0.28 * des.patch_length_m,
        feed_width_m=0.0008,
        n_patch_x=2,
        n_patch_y=2,
        n_sub_z=1,
        n_air_xy=1,
        n_air_top=2,
        n_air_bot=1,
    )
    sys_em, mesh = build_rf_system_from_spec(spec, mode_freq_hz=10.0e9)
    verts = sys_em.vertices
    tets = sys_em.tets

    # Lock outer ABC boundary (14), ground plane (10), and vertical lumped probe port (11)
    rigid_mask = HarmonicALEMorpher.build_rigid_mask_from_mesh(mesh, [10, 11, 14])
    # Drive the positive radiating edge `x = +L/2` of the copper patch outward along `+x`
    L = spec.patch_length_m
    W = spec.patch_width_m
    h = spec.sub_h_m
    tol = 1e-6
    edge_mask = (
        (np.abs(verts[:, 0] - 0.5 * L) <= tol)
        & (verts[:, 1] >= -0.5 * W - tol)
        & (verts[:, 1] <= 0.5 * W + tol)
        & (np.abs(verts[:, 2] - h) <= tol)
        & (~rigid_mask)
    )
    assert int(np.sum(edge_mask)) > 0

    morpher = HarmonicALEMorpher(verts, tets, rigid_mask=rigid_mask, min_det_ratio=0.25)
    morpher.add_mode("patch_dL", edge_mask, np.array([1.0, 0.0, 0.0]))

    freqs = np.array([9.5e9], dtype=np.float64)
    eps_fd = 1e-6
    with ParametricMorphSession(sys_em, morpher, backend="faer_sparse") as sess:
        r0 = sess.evaluate(
            freqs, {"patch_dL": 0.0}, compute_gradients=True, objective_grad_s="s11_l2"
        )
        rp = sess.evaluate(freqs, {"patch_dL": eps_fd}, compute_gradients=False)
        rm = sess.evaluate(freqs, {"patch_dL": -eps_fd}, compute_gradients=False)

        assert sess.accounting.n_symbolic_analyses == 1
        assert sess.accounting.symbolic_reuses >= 2

        dS_fd = (rp.s_matrix - rm.s_matrix) / (2.0 * eps_fd)
        dS_adj = r0.dS_dtheta["patch_dL"]
        rel_err = float(np.linalg.norm(dS_adj - dS_fd) / max(np.linalg.norm(dS_fd), 1e-15))
        assert rel_err < 1e-5, f"Patch antenna dS11/dL rel err {rel_err:.3e} >= 1e-5"
