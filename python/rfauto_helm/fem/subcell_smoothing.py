"""Opt-in Tidy3D/Meep-style conformal subcell anisotropic permittivity tensor smoothing.

For tetrahedra straddling a material interface defined by a signed distance function `sdf(xyz)`,
computes the effective permittivity tensor using continuous tangential arithmetic averaging
and continuous normal harmonic averaging:
    `eps_eff = (I - n n^T) * eps_arith + (n n^T) * eps_harm`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def compute_subcell_eps_diag(
    vertices: np.ndarray,
    tets: np.ndarray,
    sdf_fn: Callable[[np.ndarray], np.ndarray],
    eps_inside: complex,
    eps_outside: complex,
    *,
    n_subsamples: int = 3,
) -> np.ndarray:
    """Compute diagonal effective permittivity `(n_tets, 3)` via conformal subcell averaging."""
    verts = np.asarray(vertices, dtype=np.float64)
    tets_a = np.asarray(tets, dtype=np.int64)
    n_t = int(tets_a.shape[0])
    e_in = complex(eps_inside)
    e_out = complex(eps_outside)

    # Generate uniform barycentric lattice inside reference tet
    pts_b: list[list[float]] = []
    ns = max(2, int(n_subsamples))
    for i in range(ns + 1):
        for j in range(ns + 1 - i):
            for k in range(ns + 1 - i - j):
                m = ns - i - j - k
                pts_b.append(
                    [
                        (i + 0.25) / (ns + 1.0),
                        (j + 0.25) / (ns + 1.0),
                        (k + 0.25) / (ns + 1.0),
                        (m + 0.25) / (ns + 1.0),
                    ]
                )
    bary = np.asarray(pts_b, dtype=np.float64)
    bary = bary / np.sum(bary, axis=1, keepdims=True)

    eps_diag = np.empty((n_t, 3), dtype=np.complex128)
    for e in range(n_t):
        vs = verts[tets_a[e]]  # (4, 3)
        samples = bary @ vs  # (S, 3)
        phi = np.asarray(sdf_fn(samples), dtype=np.float64).ravel()
        frac_in = float(np.mean(phi <= 0.0))
        if frac_in <= 0.0:
            eps_diag[e] = e_out
            continue
        if frac_in >= 1.0:
            eps_diag[e] = e_in
            continue
        # Interface element: estimate local unit normal via least-squares gradient of SDF
        cen = samples.mean(axis=0)
        d_mat = samples - cen
        grad_phi, *_ = np.linalg.lstsq(d_mat, phi - float(np.mean(phi)), rcond=None)
        gn = float(np.linalg.norm(grad_phi))
        if gn <= 1e-18:
            eps_diag[e] = frac_in * e_in + (1.0 - frac_in) * e_out
            continue
        n_hat = grad_phi / gn
        eps_arith = frac_in * e_in + (1.0 - frac_in) * e_out
        eps_harm = 1.0 / (frac_in / e_in + (1.0 - frac_in) / e_out)
        n2 = n_hat * n_hat
        eps_diag[e] = (1.0 - n2) * eps_arith + n2 * eps_harm
    return eps_diag


__all__ = ["compute_subcell_eps_diag"]
