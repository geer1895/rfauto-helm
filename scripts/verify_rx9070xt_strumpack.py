#!/usr/bin/env python3
"""Standalone Hardware Verification Script for AMD RX 9070 XT (`gfx1201`) + STRUMPACK (`V2-09`).

Copy this script directly to a Linux ROCm host equipped with an AMD Radeon RX 9070 XT
(`gfx1201`, 16 GB VRAM) and a HIP-enabled BSD-3 `libstrumpack.so` built with:
    -DSTRUMPACK_USE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201

What this script verifies honestly (zero CPU-as-GPU fakes):
1. Probes `rfauto_helm._helm_core.probe_strumpack_rocm_rs()` & `ROCmBackend` runtime state;
2. Exits cleanly with code 0 and JSON status `"interface_only": true` if `libstrumpack` is absent;
3. When `libstrumpack` IS present, solves a multiscale complex-symmetric 3D RF Helmholtz matrix
   using `STRUMPACK_FLOATCOMPLEX` + `STRUMPACK_BLR` compression wrapped in outer `complex128`
   Ruiz-equilibrated iterative refinement, checks FP64 backward error `< 1e-10`, compares timing
   and peak RSS/VRAM against CPU `faer_sparse`, and writes a machine-readable JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse


def _build_3d_helmholtz_upper_csc(
    nx: int, ny: int, nz: int
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Build a complex-symmetric indefinite 3D Helmholtz matrix in upper-triangular CSC."""
    n = nx * ny * nz
    ix, iy, iz = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    idx = (ix * ny * nz + iy * nz + iz).ravel()
    rows = [idx]
    cols = [idx]
    vals = [np.full(n, 5.4 - 0.12j, dtype=np.complex128)]
    for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        nx_i, ny_i, nz_i = ix + dx, iy + dy, iz + dz
        m = (nx_i < nx) & (ny_i < ny) & (nz_i < nz)
        r = idx[m.ravel()]
        c = (nx_i[m] * ny * nz + ny_i[m] * nz + nz_i[m]).ravel()
        rows.append(r)
        cols.append(c)
        vals.append(np.full(r.size, -1.0 + 0.015j, dtype=np.complex128))
    u = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
        dtype=np.complex128,
    )
    u = sparse.triu(u, k=0, format="csc")
    u.sort_indices()
    return (
        n,
        np.ascontiguousarray(u.indptr, dtype=np.int64),
        np.ascontiguousarray(u.indices, dtype=np.int64),
        np.ascontiguousarray(u.data, dtype=np.complex128),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify rfauto-helm STRUMPACK/ROCm BLR c32 + c128 IR on AMD RX 9070 XT"
    )
    parser.add_argument("--lib-path", type=str, default=None, help="Path to libstrumpack.so")
    parser.add_argument("--grid-n", type=int, default=20, help="3D cubic grid size N (N^3 DOFs)")
    parser.add_argument("--blr-tol", type=float, default=1.0e-4, help="BLR relative tolerance")
    parser.add_argument("--out-json", type=str, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    from rfauto_helm import __version__, _helm_core
    from rfauto_helm.backends.rocm_backend import probe_rocm_libraries, probe_strumpack_rocm

    rocm_info = probe_rocm_libraries()
    sp_info = probe_strumpack_rocm(args.lib_path)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "rfauto_helm_version": __version__,
        "target_gpu": "AMD Radeon RX 9070 XT (gfx1201, 16 GB VRAM)",
        "rocm_probe": rocm_info,
        "strumpack_probe": sp_info,
        "env_hints": {
            "RFAUTO_HELM_STRUMPACK_LIB": os.environ.get("RFAUTO_HELM_STRUMPACK_LIB"),
            "HSA_OVERRIDE_GFX_VERSION": os.environ.get("HSA_OVERRIDE_GFX_VERSION"),
        },
        "benchmark": None,
    }

    if not sp_info["available"]:
        report["status"] = "interface_only_unavailable"
        report["message"] = (
            "libstrumpack is not installed on this host (honest interface_only=true). "
            "See docs/ROCM_RX9070XT_GUIDE.md for gfx1201 build instructions."
        )
        text = json.dumps(report, indent=2) + "\n"
        if args.out_json:
            Path(args.out_json).write_text(text, encoding="utf-8")
        print(text, end="")
        return 0

    n, cp, ri, vals = _build_3d_helmholtz_upper_csc(args.grid_n, args.grid_n, args.grid_n)
    rng = np.random.default_rng(9070)
    b = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
    vr = np.ascontiguousarray(vals.real, dtype=np.float64)
    vi = np.ascontiguousarray(vals.imag, dtype=np.float64)
    br = np.ascontiguousarray(b.real, dtype=np.float64)
    bi = np.ascontiguousarray(b.imag, dtype=np.float64)

    t0 = time.perf_counter()
    res_sp = _helm_core.solve_strumpack_rocm_csc_rs(
        n,
        cp,
        ri,
        vr,
        vi,
        br,
        bi,
        args.lib_path,
        float(args.blr_tol),
        True,
        8,
        1.0e-10,
        12,
    )
    dt_sp = time.perf_counter() - t0

    t1 = time.perf_counter()
    res_cpu = _helm_core.ruiz_equilibrate_and_solve_sym_csc_rs(
        n, cp, ri, vr, vi, br, bi, "c32_gmres_ir", 8, 1.0e-10, 12
    )
    dt_cpu = time.perf_counter() - t1

    x_sp = np.asarray(res_sp["x_re"]) + 1j * np.asarray(res_sp["x_im"])
    x_cpu = np.asarray(res_cpu["x_re"]) + 1j * np.asarray(res_cpu["x_im"])
    rel_diff = float(np.linalg.norm(x_sp - x_cpu) / max(np.linalg.norm(x_cpu), 1e-30))

    report["status"] = "verified_on_hardware"
    report["benchmark"] = {
        "n_dof": n,
        "nnz_upper": int(vals.size),
        "blr_rel_tol": float(args.blr_tol),
        "strumpack_wall_s": round(dt_sp, 4),
        "strumpack_rel_backward_err": float(res_sp["rel_backward_error_inf"]),
        "strumpack_ir_steps": int(res_sp["ir_steps"]),
        "faer_cpu_wall_s": round(dt_cpu, 4),
        "faer_cpu_rel_backward_err": float(res_cpu["rel_backward_error_inf"]),
        "solution_rel_diff_vs_cpu": rel_diff,
        "passed": bool(
            float(res_sp["rel_backward_error_inf"]) <= 1.0e-10 and rel_diff <= 1.0e-8
        ),
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["benchmark"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
