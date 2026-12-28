"""CLI handlers for heavyweight plugins (`solve-pixel`, `solve-thermal`, `solve-ddm`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from rfauto_helm.io.text_io import read_text_bom_safe
from rfauto_helm.solver.plugin_dispatch import solver_module_registry


def _build_demo_pixel_system(
    n_interior: int = 8,
    n_pixels: int = 3,
) -> tuple[Any, np.ndarray, list[np.ndarray], np.ndarray]:
    """Build a compact complex-symmetric 1D coupled resonator chain for `solve-pixel`."""
    n = int(n_interior)
    p = int(n_pixels)
    if n < 3:
        raise ValueError(f"n_interior / --n-dofs must be >= 3, got {n}")
    if p < 1 or p > n - 2:
        raise ValueError(f"n_pixels ({p}) must satisfy 1 <= n_pixels <= n_dofs - 2 ({n - 2})")
    main_base = np.full(n, 2.0 + 0.05j, dtype=np.complex128)
    off = np.full(n - 1, -1.0, dtype=np.complex128)
    k_mat = sparse.diags([off, main_base, off], offsets=[-1, 0, 1], format="csc")
    m_diag = sparse.eye(n, format="csc", dtype=np.complex128)
    freqs_hz = np.array([9.5e9, 10.0e9, 10.5e9], dtype=np.float64)

    def _assemble_bg(freq_hz: float) -> sparse.spmatrix:
        k0_sq = ((float(freq_hz) / 10.0e9) ** 2) * 0.65
        return (k_mat - k0_sq * m_diag).tocsc()

    b_ports = np.zeros((n, 2), dtype=np.complex128)
    b_ports[0, 0] = 1.0
    b_ports[-1, 1] = 1.0
    start = max(1, (n - p) // 2)
    pixel_groups = [np.array([start + i], dtype=np.int64) for i in range(p)]
    return _assemble_bg, b_ports, pixel_groups, freqs_hz


def _cmd_solve_pixel(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    try:
        if args.spec is not None:
            spec = json.loads(read_text_bom_safe(args.spec))
            n = int(spec.get("n_interior", 8))
            n_pix = int(spec.get("n_pixels", 3))
            freqs_hz = np.asarray(spec.get("freqs_hz", [9.5e9, 10.0e9, 10.5e9]), dtype=np.float64)
            if (
                freqs_hz.size == 0
                or not bool(np.all(np.isfinite(freqs_hz)))
                or bool(np.any(freqs_hz <= 0.0))
            ):
                raise ValueError("spec 'freqs_hz' must be non-empty positive finite frequencies")
            mask_raw = spec.get("binary_mask")
            assemble_bg, b_ports, pixel_groups, _ = _build_demo_pixel_system(n, n_pix)
        else:
            assemble_bg, b_ports, pixel_groups, freqs_hz = _build_demo_pixel_system(
                n_interior=int(args.n_dofs), n_pixels=int(args.n_pixels)
            )
            mask_raw = None

        if args.mask is not None:
            raw_mask = str(args.mask).strip()
            bad_chars = sorted(set(raw_mask) - {"0", "1"})
            if not raw_mask or bad_chars:
                raise ValueError(
                    f"--mask must contain only '0'/'1' characters, got {args.mask!r}"
                )
            mask = np.array([ch == "1" for ch in raw_mask], dtype=bool)
            if mask.size != len(pixel_groups):
                raise ValueError(
                    f"--mask length {mask.size} does not match n_pixels={len(pixel_groups)}"
                )
        elif mask_raw is not None:
            mask = np.asarray(mask_raw, dtype=bool)
            if mask.size != len(pixel_groups):
                raise ValueError(
                    f"binary_mask length {mask.size} does not match n_pixels={len(pixel_groups)}"
                )
        else:
            mask = np.array([i % 2 == 0 for i in range(len(pixel_groups))], dtype=bool)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    res = solver_module_registry.dispatch(
        "pixel_schur_3d",
        assemble_bg=assemble_bg,
        B_ports=b_ports,
        pixel_dof_groups=pixel_groups,
        freqs_hz=freqs_hz,
        binary_mask=mask,
        compute_gradient=bool(args.compute_gradient),
    )
    elapsed_s = time.perf_counter() - t0
    s_mat = np.asarray(res["s_matrix"], dtype=np.complex128)
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "plugin": res["plugin"],
        "mode": res["mode"],
        "n_pixels": int(res["n_pixels"]),
        "freqs_hz": freqs_hz.tolist(),
        "binary_mask": [bool(v) for v in mask],
        "s_shape": list(s_mat.shape),
        "s_max_abs": float(np.max(np.abs(s_mat))),
        "elapsed_s": float(elapsed_s),
    }
    if "grad" in res:
        g = np.asarray(res["grad"], dtype=np.float64)
        payload["loss"] = float(res["loss"])
        payload["grad"] = g.tolist()
        payload["grad_norm"] = float(np.linalg.norm(g))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"solve-pixel ({res['mode']}): n_pixels={res['n_pixels']}, "
            f"|S|_max={payload['s_max_abs']:.6f}, elapsed={elapsed_s:.4f}s"
        )
    return 0


def _build_1d_slab_tet_mesh(
    nx: int = 4,
    length_m: float = 0.01,
    width_m: float = 0.002,
    height_m: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a conforming 6-tet-per-hex Kuhn slab mesh for exact 1D conduction."""
    xs = np.linspace(0.0, float(length_m), int(nx) + 1)
    ys = np.array([0.0, float(width_m)])
    zs = np.array([0.0, float(height_m)])
    verts = []
    idx_map = np.zeros((nx + 1, 2, 2), dtype=np.int64)
    vid = 0
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            for iz, z in enumerate(zs):
                verts.append((x, y, z))
                idx_map[ix, iy, iz] = vid
                vid += 1
    tets = []
    for ix in range(int(nx)):
        v000 = idx_map[ix, 0, 0]
        v100 = idx_map[ix + 1, 0, 0]
        v010 = idx_map[ix, 1, 0]
        v110 = idx_map[ix + 1, 1, 0]
        v001 = idx_map[ix, 0, 1]
        v101 = idx_map[ix + 1, 0, 1]
        v011 = idx_map[ix, 1, 1]
        v111 = idx_map[ix + 1, 1, 1]
        # Consistent 6-tet Kuhn decomposition along (000 -> 111)
        tets.extend(
            [
                (v000, v100, v110, v111),
                (v000, v100, v101, v111),
                (v000, v010, v110, v111),
                (v000, v010, v011, v111),
                (v000, v001, v101, v111),
                (v000, v001, v011, v111),
            ]
        )
    return np.asarray(verts, dtype=np.float64), np.asarray(tets, dtype=np.int64)


def _cmd_solve_thermal(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    conv_tris: np.ndarray | None = None
    h_conv: float | np.ndarray = 0.0
    q_surface_rhs: np.ndarray | None = None
    try:
        if args.spec is not None:
            spec = json.loads(read_text_bom_safe(args.spec))
            verts = np.asarray(spec["vertices"], dtype=np.float64)
            tets = np.asarray(spec["tets"], dtype=np.int64)
            k_val = spec["k_thermal"]
            k_th = (
                np.full(tets.shape[0], float(k_val), dtype=np.float64)
                if np.ndim(k_val) == 0
                else np.asarray(k_val, dtype=np.float64)
            )
            q_val = spec["q_vol"]
            q_vol = (
                np.full(tets.shape[0], float(q_val), dtype=np.float64)
                if np.ndim(q_val) == 0
                else np.asarray(q_val, dtype=np.float64)
            )
            d_nodes = np.asarray(spec.get("dirichlet_nodes", []), dtype=np.int64)
            t_amb = float(spec.get("t_ambient_c", args.t_ambient_c))
            if not math.isfinite(t_amb):
                raise ValueError("t_ambient_c must be finite")
            if spec.get("conv_tris") is not None:
                conv_tris = np.asarray(spec["conv_tris"], dtype=np.int64)
            if spec.get("h_conv") is not None:
                h_raw = spec["h_conv"]
                h_conv = (
                    float(h_raw)
                    if np.ndim(h_raw) == 0
                    else np.asarray(h_raw, dtype=np.float64)
                )
            if spec.get("q_surface_rhs") is not None:
                q_surface_rhs = np.asarray(spec["q_surface_rhs"], dtype=np.float64)
            analytic_err = None
        else:
            nx = int(args.nx)
            length_m = float(args.length_m)
            k_scalar = float(args.k_thermal)
            q_scalar = float(args.q_vol)
            t_amb = float(args.t_ambient_c)
            if nx < 1:
                raise ValueError(f"--nx must be >= 1, got {nx}")
            if not math.isfinite(length_m) or length_m <= 0.0:
                raise ValueError(f"--length-m must be finite and > 0, got {length_m}")
            if not math.isfinite(k_scalar) or k_scalar <= 0.0:
                raise ValueError(f"--k-thermal must be finite and > 0, got {k_scalar}")
            if not math.isfinite(q_scalar):
                raise ValueError(f"--q-vol must be finite, got {q_scalar}")
            if not math.isfinite(t_amb):
                raise ValueError(f"--t-ambient-c must be finite, got {t_amb}")
            verts, tets = _build_1d_slab_tet_mesh(nx=nx, length_m=length_m)
            k_th = np.full(tets.shape[0], k_scalar, dtype=np.float64)
            q_vol = np.full(tets.shape[0], q_scalar, dtype=np.float64)
            # Fixed T = T_amb at both x=0 and x=L -> exact 1D parabolic conduction profile:
            # T(x) = T_amb + (q_vol / (2 * k)) * x * (L - x)
            d_nodes = np.flatnonzero(
                (np.abs(verts[:, 0]) <= 1e-12) | (np.abs(verts[:, 0] - length_m) <= 1e-12)
            )
            analytic_err = 0.0

        res = solver_module_registry.dispatch(
            "electro_thermal",
            vertices=verts,
            tets=tets,
            k_thermal=k_th,
            q_vol=q_vol,
            dirichlet_nodes=d_nodes,
            t_ambient_c=t_amb,
            conv_tris=conv_tris,
            h_conv=h_conv,
            q_surface_rhs=q_surface_rhs,
            use_rust=not bool(args.no_rust),
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    elapsed_s = time.perf_counter() - t0
    t_node = np.asarray(res["t_node_c"], dtype=np.float64)
    if analytic_err is not None:
        xs = verts[:, 0]
        t_exact = t_amb + (float(args.q_vol) / (2.0 * float(args.k_thermal))) * xs * (
            float(args.length_m) - xs
        )
        analytic_err = float(np.max(np.abs(t_node - t_exact)))

    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "plugin": res["plugin"],
        "n_nodes": int(res["n_nodes"]),
        "n_tets": int(tets.shape[0]),
        "t_min_c": float(res["t_min_c"]),
        "t_max_c": float(res["t_max_c"]),
        "elapsed_s": float(elapsed_s),
    }
    if analytic_err is not None:
        payload["max_abs_err_vs_analytic_c"] = float(analytic_err)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(
            f"solve-thermal: n_nodes={payload['n_nodes']}, "
            f"T=[{payload['t_min_c']:.4f}, {payload['t_max_c']:.4f}] C, "
            f"elapsed={elapsed_s:.4f}s"
        )
    return 0


def _build_demo_ddm_system(
    n_per_sub: int = 8, n_sub: int = 3
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Build a complex-symmetric tridiagonal Helmholtz system partitioned into `n_sub` slabs."""
    n = max(6, int(n_per_sub) * max(2, int(n_sub)))
    diag = np.full(n, 2.2 - 0.15j, dtype=np.complex128)
    off = np.full(n - 1, -1.0 + 0.02j, dtype=np.complex128)
    a_csr = sparse.diags([off, diag, off], offsets=[-1, 0, 1], format="csr")
    b = np.zeros((n, 2), dtype=np.complex128)
    b[0, 0] = 1.0
    b[-1, 1] = 1.0
    part = np.minimum(np.arange(n, dtype=np.int64) // max(1, int(n_per_sub)), int(n_sub) - 1)
    return a_csr, b, part


def _cmd_solve_ddm(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    try:
        if int(args.overlap_layers) < 1:
            raise ValueError(f"--overlap-layers must be >= 1, got {args.overlap_layers}")
        tol_val = float(args.tol)
        if not math.isfinite(tol_val) or tol_val <= 0.0:
            raise ValueError(f"--tol must be finite and > 0, got {args.tol}")
        if args.spec is not None:
            spec = json.loads(read_text_bom_safe(args.spec))
            n = int(spec["dim"])
            a_csr = sparse.csr_matrix(
                (
                    np.asarray(spec["val_re"], dtype=np.float64)
                    + 1j * np.asarray(spec["val_im"], dtype=np.float64),
                    np.asarray(spec["indices"], dtype=np.int64),
                    np.asarray(spec["indptr"], dtype=np.int64),
                ),
                shape=(n, n),
            )
            b = np.asarray(spec["rhs_re"], dtype=np.float64) + 1j * np.asarray(
                spec["rhs_im"], dtype=np.float64
            )
            if b.ndim == 1:
                b = b[:, np.newaxis]
            part = np.asarray(spec["dof_partition"], dtype=np.int64)
        else:
            if int(args.n_per_sub) < 2 or int(args.n_subdomains) < 2:
                raise ValueError("--n-per-sub and --n-subdomains must both be >= 2")
            a_csr, b, part = _build_demo_ddm_system(
                n_per_sub=int(args.n_per_sub), n_sub=int(args.n_subdomains)
            )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    res = solver_module_registry.dispatch(
        "ddm_3d",
        A=a_csr,
        B=b,
        dof_partition=part,
        mode=str(args.mode),
        overlap_layers=int(args.overlap_layers),
        tol=float(args.tol),
    )
    elapsed_s = time.perf_counter() - t0
    s_raw = np.asarray(res["s_raw"], dtype=np.complex128)
    n_dofs = int(a_csr.shape[0])
    rel_err: float | None = None
    if args.spec is None or n_dofs <= 256:
        s_ref = b.T @ spla.spsolve(a_csr.tocsc(), b)
        rel_err = float(np.linalg.norm(s_raw - s_ref) / max(float(np.linalg.norm(s_ref)), 1e-30))
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "ok": True,
        "plugin": res["plugin"],
        "mode": res["mode"],
        "n_dofs": n_dofs,
        "n_subdomains": int(res["n_subdomains"]),
        "rel_err_vs_direct": rel_err,
        "elapsed_s": float(elapsed_s),
    }
    if "krylov_iters" in res:
        payload["krylov_iters"] = int(res["krylov_iters"])
        payload["rel_residual"] = float(res["rel_residual"])
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        err_s = f"{rel_err:.3e}" if rel_err is not None else "skipped(n>256)"
        print(
            f"solve-ddm ({res['mode']}): n_dofs={payload['n_dofs']}, "
            f"n_sub={payload['n_subdomains']}, rel_err={err_s}, elapsed={elapsed_s:.4f}s"
        )
    return 0


__all__ = ["_cmd_solve_ddm", "_cmd_solve_pixel", "_cmd_solve_thermal"]
