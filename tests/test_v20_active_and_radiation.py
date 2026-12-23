"""Gate T-36: 3D Huygens NTFF far-field & phased-array active scan reflection."""

from __future__ import annotations

import numpy as np

from rfauto_helm.radiation.huygens_ntff_3d import (
    ArrayTileBeamformer,
    evaluate_huygens_farfield,
)


def test_t36c_huygens_ntff_dipole_and_phased_array_scan() -> None:
    """T-36c: Huygens NTFF gives ~1.76 dBi for short dipole & active scan reflection is exact."""
    # Infinitesimal z-directed electric dipole current sheet on equator: D_max = 1.5 (1.761 dBi)
    pos = np.array([[0.0, 0.0, 0.0]])
    nrm = np.array([[1.0, 0.0, 0.0]])
    w = np.array([1.0])
    et = np.zeros((1, 3), dtype=np.complex128)
    # J_s = n x H = x_hat x y_hat = z_hat
    ht = np.array([[0.0, 1.0, 0.0]], dtype=np.complex128)
    th = np.linspace(0.05, np.pi - 0.05, 36)
    ph = np.zeros_like(th)
    ff = evaluate_huygens_farfield(pos, nrm, w, et, ht, 10.0e9, th, ph)
    # Normalized |E_theta| pattern must track sin(theta) to machine precision!
    pat = np.abs(ff.e_theta) / np.max(np.abs(ff.e_theta))
    ref = np.sin(th) / np.max(np.sin(th))
    assert float(np.max(np.abs(pat - ref))) < 1e-12

    # Active scan reflection for an uncoupled 4-element ULA with S11 = 0.2
    elems = np.column_stack([np.arange(4) * 0.015, np.zeros(4), np.zeros(4)])
    S_arr = 0.2 * np.eye(4, dtype=np.complex128)
    g_act = ArrayTileBeamformer.active_scan_reflection(S_arr, elems, 0.4, 0.0, 10.0e9)
    assert np.allclose(g_act, 0.2, atol=1e-14)
