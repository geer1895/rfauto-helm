"""Opt-in Bempp-style 3D FE-BI exterior radiation boundary integral operator.

Provides a clean-room free-space EFIE Green's function matrix `Z_bi(k0)` on a closed
triangular radiation box (`G(R) = exp(-j k0 R) / (4 pi R)` under `e^{+j omega t}` convention),
allowing exact open-boundary truncation without thick air boxes or PML layers.
"""

from __future__ import annotations

import numpy as np

from rfauto_helm.fem.waveguide_3d_ports import ETA0_OHM


def assemble_febi_radiation_operator(
    vertices: np.ndarray,
    tris: np.ndarray,
    k0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble complex-symmetric free-space boundary integral radiation operator `Z_bi(k0)`.

    Returns `(Z_bi, centers, areas)` where `Z_bi` has shape `(n_tris, n_tris)` representing
    the discrete single-layer EFIE scalar kernel weighted by `j * k0 * eta0 * A_i * A_j` with
    analytic equal-area disk regularization on the diagonal self-term.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris_a = np.asarray(tris, dtype=np.int64)
    centers = verts[tris_a].mean(axis=1)  # (n_t, 3)
    e1 = verts[tris_a[:, 1]] - verts[tris_a[:, 0]]
    e2 = verts[tris_a[:, 2]] - verts[tris_a[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)

    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    # Guard coincident off-diagonal triangle centroids against divide-by-zero NaN/Inf
    if dist.shape[0] > 1:
        off_mask = ~np.eye(dist.shape[0], dtype=bool)
        if bool(np.any(dist[off_mask] <= 1e-18)):
            raise ValueError("Coincident triangle centroids detected in FE-BI surface mesh")

    # Off-diagonal free-space Green's function exp(-j k0 R) / (4 pi R)
    k = float(k0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_mat = np.exp(-1j * k * dist) / (4.0 * np.pi * dist)

    # Diagonal self-term: analytic integral over equivalent-area disk of radius a_i = sqrt(A_i/pi):
    #   int_disk exp(-j k R)/(4 pi R) dS = (1 - exp(-j k a)) / (2 j k)
    # Check elementwise |k * a_eq| (not |k|) to avoid small-argument cancellation on tiny triangles!
    safe_areas = np.maximum(areas, 1e-30)
    a_eq = np.sqrt(safe_areas / np.pi)
    ka = np.abs(k * a_eq)
    g_taylor = (0.5 * a_eq / safe_areas) * (1.0 - 0.5j * (k * a_eq) - ((k * a_eq) ** 2) / 6.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_exact = (1.0 - np.exp(-1j * k * a_eq)) / (2j * k * safe_areas)
    g_self = np.where(ka > 1e-6, g_exact, g_taylor).astype(np.complex128)
    np.fill_diagonal(g_mat, g_self)

    scale = 1j * k * ETA0_OHM
    Z_bi: np.ndarray = scale * (areas[:, None] * g_mat * areas[None, :])
    # Guarantee exact complex symmetry Z_bi^T == Z_bi (Iron Rule 1)
    Z_bi = 0.5 * (Z_bi + Z_bi.T)
    return Z_bi.astype(np.complex128, copy=False), centers, areas


__all__ = ["assemble_febi_radiation_operator"]
