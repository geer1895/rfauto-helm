"""Wave W2 (v1.3.0) verification suite:
1. Rust 11-pt Keast curved isoparametric `p=2` tet & curved surface Jacobian (`<= 1e-12` parity)
   + >= 1 order-of-magnitude geometric error drop on a circular cylindrical cavity & coax sweep.
2. Rust arbitrary `tagged_mesh` multi-port stabilized `E-phi` (`p=1`/`p=2`) + block-Schur
   preconditioner stable from DC/1 Hz -> kHz -> MHz -> GHz (`<= 1e-12` assembly parity).
3. Rust Robin convection (`<= 1e-12` parity) + bidirectional 3D EM-Thermal-ALE fixed-point loop
   on a high-power WR-90 cavity + cold pre-distortion + `.rfpack.zip` `thermal_drift.json`.
4. Persistent `PDSessionPool` warm reuse speedup (`>= 5x`) & zero leaked `SharedMemory`.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse


def _rel_sparse_err(a: sparse.spmatrix, b: sparse.spmatrix) -> float:
    diff = (a - b).tocsr()
    num = float(np.linalg.norm(diff.data)) if diff.nnz > 0 else 0.0
    den = max(float(np.linalg.norm(b.tocsr().data)), 1e-30)
    return num / den




