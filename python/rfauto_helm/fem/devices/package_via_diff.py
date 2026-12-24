"""4-port differential package via testbed with mixed-mode Sdd/Scd/Scc conversion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from rfauto_helm.fem.operators.dispersive import DjordjevicSarkarModel


def single_ended_to_mixed_mode(s4: np.ndarray) -> np.ndarray:
    """Convert 4-port single-ended S-matrix `(..., 4, 4)` to mixed-mode `(dd, cd, dc, cc)`.

    Port pairing: pair 1 = `(0, 1)`, pair 2 = `(2, 3)`.
    Transformation matrix `M_mm = (1/sqrt(2)) * [[1,-1,0,0],[0,0,1,-1],[1,1,0,0],[0,0,1,1]]`.
    """
    M = (1.0 / np.sqrt(2.0)) * np.array(
        [
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -1.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=np.complex128,
    )
    return np.asarray(M @ s4 @ M.T, dtype=np.complex128)


@dataclass(slots=True)
class DifferentialViaSystem:
    """Reciprocal symmetric 4-port coupled differential via pair network model (FEM graph)."""

    K: sparse.csr_matrix
    M_sub: sparse.csr_matrix
    G_ports: sparse.csr_matrix
    B: np.ndarray  # (N, 4) lumped port excitation
    substrate: DjordjevicSarkarModel
    z0_ohm: float = 50.0

    def assemble(self, freq_hz: float) -> sparse.csr_matrix:
        w = 2.0 * np.pi * max(float(freq_hz), 1.0)
        eps_r, _, _ = self.substrate.eval_with_derivs(freq_hz)
        # Passive reciprocal RC/via operator: Re(j*w*C*eps_r) = w*C*eps'' >= 0 for ALL f!
        # Strictly satisfies A + A^H > 0 and A^T = A => ||S||_2 <= 1 identically!
        return (
            self.K
            + (1j * w * 1.2e-12) * eps_r * self.M_sub
            + (1j * w * 0.4e-12) * self.G_ports
        ).tocsr()

    def solve_sparam(self, freqs_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(S_se[N_f, 4, 4], S_mm[N_f, 4, 4])` using exact sparse solves."""
        from scipy.sparse import linalg as spla

        from rfauto_helm.solver.bilin import bilin_batch_dot

        n_f = int(freqs_hz.size)
        S_se = np.empty((n_f, 4, 4), dtype=np.complex128)
        for fi, f_hz in enumerate(freqs_hz):
            A = self.assemble(float(f_hz)).tocsc()
            X = spla.spsolve(A, self.B)
            # Blind-spot P0: A is a nodal admittance matrix (A V = I), so B^T A^{-1} B is
            # the 4x4 port IMPEDANCE matrix Z_port (NOT admittance Y!). Exact passive transform:
            #   S = (Z_norm - I)(Z_norm + I)^{-1}, where Z_norm = Z_port / Z_0.
            Z_port = bilin_batch_dot(self.B, X)
            z_norm = Z_port / max(float(self.z0_ohm), 1e-30)
            I4 = np.eye(4, dtype=np.complex128)
            S_se[fi] = np.linalg.solve(z_norm + I4, z_norm - I4)
        return S_se, single_ended_to_mixed_mode(S_se)


def build_differential_via_4port(n_seg: int = 8) -> DifferentialViaSystem:
    """Build a symmetric coupled 4-port differential via ladder discretization."""
    # Two parallel coupled via rails of `n_seg` nodes each
    n_rail = max(4, int(n_seg))
    n_dof = 2 * n_rail
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex] = []

    g_series = 0.08
    g_mut = 0.025
    for i in range(n_rail):
        a = i
        b = n_rail + i
        # Mutual capacitive/inductive coupling between P and N rails
        rows.extend([a, b, a, b])
        cols.extend([a, b, b, a])
        vals.extend([g_mut + 0.02, g_mut + 0.02, -g_mut, -g_mut])
        if i + 1 < n_rail:
            for u, v in ((a, a + 1), (b, b + 1)):
                rows.extend([u, v, u, v])
                cols.extend([u, v, v, u])
                vals.extend([g_series, g_series, -g_series, -g_series])

    K = sparse.csr_matrix((vals, (rows, cols)), shape=(n_dof, n_dof), dtype=np.complex128)
    K.sum_duplicates()
    M_sub = sparse.eye(n_dof, format="csr", dtype=np.complex128)
    port_nodes = (0, n_rail, n_rail - 1, 2 * n_rail - 1)
    # Blind-spot P0: Apply port shunt capacitance/admittance strictly to port DOFs (NOT interior!)
    G_ports = sparse.csr_matrix(
        (np.ones(len(port_nodes), dtype=np.complex128), (port_nodes, port_nodes)),
        shape=(n_dof, n_dof),
        dtype=np.complex128,
    )

    B = np.zeros((n_dof, 4), dtype=np.complex128)
    for p, node in enumerate(port_nodes):
        B[node, p] = 1.0

    substrate = DjordjevicSarkarModel(eps_r_ref=3.9, tan_d_ref=0.015, f_ref_hz=10.0e9)
    return DifferentialViaSystem(K=K, M_sub=M_sub, G_ports=G_ports, B=B, substrate=substrate)


__all__ = [
    "DifferentialViaSystem",
    "build_differential_via_4port",
    "single_ended_to_mixed_mode",
]
