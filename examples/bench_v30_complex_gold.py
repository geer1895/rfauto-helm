"""Read-only v3.0.0 complex real-world RF device gold benchmark vs reference Touchstone .s2p.

External reference paths are passed explicitly via CLI arguments so this script stays 100%
portable and clean-room. Never writes to external directories.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rfauto_helm.config import GateConfig, SolverConfig
from rfauto_helm.fem.mesh_solver_3d import (
    BoundarySpec,
    MaterialSpec,
    build_general_3d_fem_from_tagged_mesh,
    build_sisl_line_3d_fem,
)
from rfauto_helm.fem.nedelec_p2_ref import LOCAL_FACES
from rfauto_helm.fem.nedelec_ref import build_graded_tet_box
from rfauto_helm.io.neutral_contract import read_touchstone
from rfauto_helm.signoff.rf_signoff import audit_sparam_physics
from rfauto_helm.solver.sweep_engine import run_frequency_sweep


def _parse_binary_mask_txt(mask_txt: Path) -> np.ndarray:
    """Parse contiguous 0/1 mask rows, skipping any text header or blank lines."""
    rows: list[list[int]] = []
    for raw in mask_txt.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and re.fullmatch(r"[01]+", line):
            rows.append([1 if ch == "1" else 0 for ch in line])
    if not rows:
        raise ValueError(f"No binary mask rows found in {mask_txt}")
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"Ragged mask rows in {mask_txt}: widths={sorted(widths)}")
    return np.asarray(rows, dtype=np.int64)


def _merge_sorted_coords(*arrays: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Merge 1D coordinate arrays into sorted unique positions within tolerance."""
    vals = np.sort(np.concatenate(arrays))
    out: list[float] = [float(vals[0])]
    for v in vals[1:]:
        fv = float(v)
        if fv - out[-1] > tol:
            out.append(fv)
    return np.asarray(out, dtype=np.float64)


def _bench_sisl_symmetry_crossover() -> None:
    print("=== [1] Classic 25k-DOF SISL Symmetry Folding Crossover (with MKL thread guard) ===")
    sys_sisl, _ = build_sisl_line_3d_fem(
        nx_side=2,
        nx_trace=4,
        ny_air_bot=2,
        ny_sub=2,
        ny_air_top=2,
        nz=10,
        mode_freq_hz=28.0e9,
        port_freq_range_hz=(10.0e9, 40.0e9),
    )
    freqs = np.linspace(10.0e9, 40.0e9, 61, dtype=np.float64)
    invs = sys_sisl.detect_symmetry_involutions()
    cfg_nofold = SolverConfig(
        enable_symmetry_folding=False, gate=GateConfig(tau_abs=1e-3, tau_res=2e-2)
    )
    cfg_fold = SolverConfig(
        enable_symmetry_folding=True,
        enable_parallel_subspaces=True,
        gate=GateConfig(tau_abs=1e-3, tau_res=2e-2),
    )

    rec_u, acc_u = run_frequency_sweep(
        freqs,
        sys_sisl.assemble,
        sys_sisl.B,
        semi_affine_components=sys_sisl.semi_affine_components,
        coeff_fn=sys_sisl.coeff_fn,
        s_postprocess_fn=sys_sisl.s_postprocess,
        s_error_scale_fn=sys_sisl.s_error_scale,
        config=cfg_nofold,
    )
    rec_f, acc_f = run_frequency_sweep(
        freqs,
        sys_sisl.assemble,
        sys_sisl.B,
        semi_affine_components=sys_sisl.semi_affine_components,
        coeff_fn=sys_sisl.coeff_fn,
        general_symmetry_involutions=invs,
        s_postprocess_fn=sys_sisl.s_postprocess,
        s_error_scale_fn=sys_sisl.s_error_scale,
        config=cfg_fold,
    )
    max_diff = float(np.max(np.abs(rec_u.s_params.s_matrix - rec_f.s_params.s_matrix)))
    ratio = acc_u.t_total_e2e_s / max(acc_f.t_total_e2e_s, 1e-9)
    print(
        f"  DOFs={sys_sisl.n_free_dofs} | unfolded={acc_u.t_total_e2e_s:.3f}s "
        f"(anc={acc_u.n_anchors}) | folded({len(invs)} planes)={acc_f.t_total_e2e_s:.3f}s "
        f"(anc={acc_f.n_anchors}) | max|dS|={max_diff:.3e} | ratio={ratio:.2f}x"
    )


def _bench_pixel_sisl_vs_ref(ref_s2p: Path, mask_txt: Path, *, compact_y: bool = False) -> None:
    print(f"=== [2] 24x16 Pixelated 35um Solid-Copper SISL BPF vs {ref_s2p.name} ===")
    ref = read_touchstone(ref_s2p)
    mask_2d = _parse_binary_mask_txt(mask_txt)
    n_rows, n_cols = mask_2d.shape
    freqs = ref.freqs_hz
    f_lo, f_hi = float(freqs[0]), float(freqs[-1])
    f_mid = 0.5 * (f_lo + f_hi)

    # Exact internal cavity geometry matching 5-board 35 um solid-copper SISL stackup:
    # Wair = 2.2 mm (via_gap = 0), lower air = 0.359 mm, core RO4350 = 0.254 mm,
    # signal copper = 0.035 mm, upper air = 0.324 mm (total cavity height = 0.972 mm).
    w_cav = 0.0022
    y_sub_b = 0.000359
    y_sub_t = 0.000613
    y_cu_t = 0.000648
    h_cav = 0.000972
    l_pix = 0.0132
    l_tot = 0.0200
    l_feed = 0.5 * (l_tot - l_pix)
    w_feed = 0.00090
    x_fl = 0.5 * (w_cav - w_feed)
    x_fr = x_fl + w_feed

    xs = _merge_sorted_coords(
        np.linspace(0.0, w_cav, n_rows + 1, dtype=np.float64),
        np.array([x_fl, x_fr], dtype=np.float64),
    )
    if compact_y:
        ys = np.array([0.0, y_sub_b, y_sub_t, y_cu_t, h_cav], dtype=np.float64)
    else:
        ys = np.array(
            [0.0, 0.5 * y_sub_b, y_sub_b, y_sub_t, y_cu_t, 0.5 * (y_cu_t + h_cav), h_cav],
            dtype=np.float64,
        )
    zs = np.concatenate(
        [
            np.linspace(0.0, l_feed, 3)[:-1],
            np.linspace(l_feed, l_feed + l_pix, n_cols + 1)[:-1],
            np.linspace(l_feed + l_pix, l_tot, 3),
        ]
    )

    t0 = time.perf_counter()
    verts, all_tets = build_graded_tet_box(xs, ys, zs, mirror_symmetric=True)
    centroids = verts[all_tets].mean(axis=1)
    dx_p = w_cav / float(n_rows)
    dz_p = l_pix / float(n_cols)
    tol = 1e-9

    def _is_metal_xz(cx: float, cz: float) -> bool:
        if cz < l_feed - tol or cz > l_feed + l_pix + tol:
            return x_fl - tol <= cx <= x_fr + tol
        ir = int(np.clip(np.floor(cx / dx_p), 0, n_rows - 1))
        ic = int(np.clip(np.floor((cz - l_feed) / dz_p), 0, n_cols - 1))
        return bool(mask_2d[ir, ic] == 1)

    n_all = int(all_tets.shape[0])
    is_cu = np.zeros(n_all, dtype=bool)
    for e in range(n_all):
        cx, cy, cz = float(centroids[e, 0]), float(centroids[e, 1]), float(centroids[e, 2])
        if y_sub_t < cy < y_cu_t and _is_metal_xz(cx, cz):
            is_cu[e] = True

    # Build face-adjacency table across ALL original tets so hollowed copper (solve_inside=False)
    # exposes exact SIBC walls only where a kept air/dielectric tet meets a removed copper tet.
    face_adj: dict[tuple[int, int, int], list[tuple[int, list[int]]]] = defaultdict(list)
    for e in range(n_all):
        nd = all_tets[e]
        for ia, ib, ic in LOCAL_FACES:
            tri = [int(nd[ia]), int(nd[ib]), int(nd[ic])]
            key = tuple(sorted(tri))
            face_adj[(key[0], key[1], key[2])].append((e, tri))

    kept_idx = np.flatnonzero(~is_cu)
    tets = all_tets[kept_idx]
    yc = centroids[kept_idx, 1]
    tet_tags = np.where((yc > y_sub_b) & (yc < y_sub_t), 2, 1).astype(np.int64)

    tris_l: list[list[int]] = []
    tags_l: list[int] = []
    for entries in face_adj.values():
        if len(entries) == 2:
            (e0, t0_v), (e1, _t1_v) = entries
            if bool(is_cu[e0]) != bool(is_cu[e1]):
                tris_l.append(t0_v)
                tags_l.append(13)
        elif len(entries) == 1:
            e0, t0_v = entries[0]
            if is_cu[e0]:
                # Drop outer boundary faces belonging to hollowed-out copper (including port face).
                continue
            pt = verts[t0_v]
            if np.all(np.abs(pt[:, 2]) <= tol):
                tris_l.append(t0_v)
                tags_l.append(11)
            elif np.all(np.abs(pt[:, 2] - l_tot) <= tol):
                tris_l.append(t0_v)
                tags_l.append(12)
            elif (
                np.all(np.abs(pt[:, 0]) <= tol)
                or np.all(np.abs(pt[:, 0] - w_cav) <= tol)
                or np.all(np.abs(pt[:, 1]) <= tol)
                or np.all(np.abs(pt[:, 1] - h_cav) <= tol)
            ):
                tris_l.append(t0_v)
                tags_l.append(10)

    n_cu_removed = int(np.sum(is_cu))
    mesh = {
        "vertices": verts,
        "tets": tets,
        "tet_tags": tet_tags,
        "tris": np.asarray(tris_l, dtype=np.int64),
        "tri_tags": np.asarray(tags_l, dtype=np.int64),
    }
    sys_px = build_general_3d_fem_from_tagged_mesh(
        mesh,
        {1: MaterialSpec(eps_r=1.0), 2: MaterialSpec(eps_r=3.66, tan_delta=0.0037)},
        {
            10: BoundarySpec(kind="pec"),
            13: BoundarySpec(kind="sibc", sigma_s_per_m=5.8e7),
            11: BoundarySpec(
                kind="waveport", port_index=0, z_ref_ohm=50.0, port_axis_dir=(0.0, 1.0, 0.0)
            ),
            12: BoundarySpec(
                kind="waveport", port_index=1, z_ref_ohm=50.0, port_axis_dir=(0.0, 1.0, 0.0)
            ),
        },
        name="pixel_sisl_35um_gold",
        mode_freq_hz=f_mid,
        port_freq_range_hz=(f_lo, f_hi),
    )
    t_build = time.perf_counter() - t0
    rec, acc = run_frequency_sweep(
        freqs,
        sys_px.assemble,
        sys_px.B,
        semi_affine_components=sys_px.semi_affine_components,
        coeff_fn=sys_px.coeff_fn,
        s_postprocess_fn=sys_px.s_postprocess,
        s_error_scale_fn=sys_px.s_error_scale,
        config=SolverConfig(gate=GateConfig(tau_abs=1e-3, tau_res=2e-2)),
    )
    s_sim = rec.s_params.s_matrix
    s_ref = ref.s_matrix
    s21_sim_db = 20.0 * np.log10(np.maximum(np.abs(s_sim[:, 1, 0]), 1e-12))
    s21_ref_db = 20.0 * np.log10(np.maximum(np.abs(s_ref[:, 1, 0]), 1e-12))
    pb = s21_ref_db > -6.0
    aud = audit_sparam_physics(freqs, s_sim)
    print(
        f"  mask={mask_2d.shape} | cu_tets_removed={n_cu_removed}/{n_all} "
        f"| kept_tets={tets.shape[0]} | DOFs={sys_px.n_free_dofs}"
    )
    print(
        f"  build={t_build:.2f}s | sweep={acc.t_total_e2e_s:.2f}s "
        f"| anchors={acc.n_anchors}/{freqs.size} | backend={acc.backend_name}"
    )
    if np.any(pb):
        pb_diff = np.abs(s21_sim_db[pb] - s21_ref_db[pb])
        print(
            f"  Passband(|S21|>-6dB, n={int(np.sum(pb))}): "
            f"mean|dS21|={float(np.mean(pb_diff)):.3f} dB "
            f"| max|dS21|={float(np.max(pb_diff)):.3f} dB"
        )
    all_diff = np.abs(s21_sim_db - s21_ref_db)
    print(
        f"  Fullband(n={freqs.size}): mean|dS21|={float(np.mean(all_diff)):.3f} dB "
        f"| max|dS21|={float(np.max(all_diff)):.3f} dB"
    )
    print(
        f"  Signoff: passive={aud.is_passive} (max_sv={aud.max_singular_value:.4f}) "
        f"| recip={aud.is_reciprocal} (err={aud.max_reciprocity_err:.2e}) "
        f"| KK={aud.kramers_kronig_score:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sisl-ref-s2p", type=str, default=None)
    ap.add_argument("--sisl-mask-txt", type=str, default=None)
    ap.add_argument("--compact-y", action="store_true")
    args = ap.parse_args()
    _bench_sisl_symmetry_crossover()
    if args.sisl_ref_s2p and args.sisl_mask_txt:
        _bench_pixel_sisl_vs_ref(
            Path(args.sisl_ref_s2p), Path(args.sisl_mask_txt), compact_y=args.compact_y
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
