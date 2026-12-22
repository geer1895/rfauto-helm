"""Reserved v0.2 Protocol: ALE Cage-Morphing, Nedelec pullback invariance, and CBF-QP safety guard.

Iron Rule 8:
- Canonical Whitney 1-form DOFs (line integrals c_e = int_e E . dl) are ALREADY pullback-invariant
  under smooth topology-preserving vertex morphing: keeping c_new = c_old EXACTLY applies the
  covariant Piola transform E_new(psi(x)) = J^{-T} E_old(x). NEVER multiply canonical DOFs
  by J^{-T}.
- Edge-length normalized DOFs (c_tilde_e = c_e / |e|) require diagonal scalar scaling
  c_tilde_new = c_tilde_old * (|e_old| / |e_new|).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np

NormalizationKind = Literal["canonical", "edge_length"]


@dataclass(slots=True)
class JacobianScanReport:
    min_det_ratio: float
    num_inverted: int
    safe: bool
    worst_element_indices: np.ndarray


def pullback_nedelec_dofs(
    dofs_old: np.ndarray,
    *,
    normalization: NormalizationKind,
    edge_lengths_old: np.ndarray | None = None,
    edge_lengths_new: np.ndarray | None = None,
) -> np.ndarray:
    """Transform Nedelec edge DOFs across a topology-preserving ALE mesh morph."""
    dofs = np.asarray(dofs_old, dtype=np.complex128)
    if normalization == "canonical":
        # Exact covariant Piola pullback requires unchanged line-integral DOF coefficients.
        return dofs.copy()
    if normalization == "edge_length":
        if edge_lengths_old is None or edge_lengths_new is None:
            raise ValueError("edge_length normalization requires old and new edge lengths.")
        scale = np.asarray(edge_lengths_old, dtype=np.float64) / np.asarray(
            edge_lengths_new, dtype=np.float64
        )
        return dofs * scale
    raise ValueError(f"Unknown normalization kind: {normalization!r}")


def scan_simplex_jacobians(
    vertices_old: np.ndarray,
    vertices_new: np.ndarray,
    elements: np.ndarray,
    min_det_ratio_tol: float = 0.15,
    top_k: int = 50,
) -> JacobianScanReport:
    """Check all 2D triangles or 3D tetrahedra for inversion / excessive distortion."""
    elems = np.asarray(elements, dtype=np.int64)
    v_old = np.asarray(vertices_old, dtype=np.float64)
    v_new = np.asarray(vertices_new, dtype=np.float64)
    # Build edge matrices [v1-v0, v2-v0, ...] for each simplex
    e_old = v_old[elems[:, 1:]] - v_old[elems[:, :1]]
    e_new = v_new[elems[:, 1:]] - v_new[elems[:, :1]]
    det_old = np.linalg.det(e_old)
    det_new = np.linalg.det(e_new)
    ratios = det_new / det_old
    num_inv = int(np.sum(ratios <= 0.0))
    min_ratio = float(np.min(ratios)) if ratios.size else 1.0
    worst_idx = np.argsort(ratios)[: min(top_k, ratios.size)]
    return JacobianScanReport(
        min_det_ratio=min_ratio,
        num_inverted=num_inv,
        safe=(num_inv == 0 and min_ratio >= min_det_ratio_tol),
        worst_element_indices=worst_idx,
    )


@runtime_checkable
class CBFGuardProtocol(Protocol):
    """Control Barrier Function QP safety filter on Top-K active thin-layer elements & DRC."""

    def filter_step(
        self,
        theta: np.ndarray,
        u_nominal: np.ndarray,
        active_h: np.ndarray,
        active_grad_h: np.ndarray,
        alpha: float = 1.0,
    ) -> np.ndarray: ...
