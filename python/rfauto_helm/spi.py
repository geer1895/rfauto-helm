"""Zero-dependency RFAuto family SPI duck-typed data contracts (no `import rfauto`).

Provides frozen dataclass carriers that match the exact field names and semantics of
`rfauto.spi.models` (`EngineIdentity`, `SParamData`, `SolveReceipt`) and `rfauto-contract`
(`freqs_hz`, `s_matrix`, `port_z`, `measured_mask`) without any hard cross-package import.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _validate_n_ports(n_ports: int) -> int:
    if isinstance(n_ports, bool) or not isinstance(n_ports, (int, np.integer)) or int(n_ports) <= 0:
        raise ValueError(f"n_ports must be a positive integer, got {n_ports!r}")
    return int(n_ports)


def _is_pair_list(raw_mask: Sequence[Any]) -> bool:
    if len(raw_mask) == 0:
        return True
    return all(
        isinstance(item, tuple)
        and len(item) == 2
        and all(
            isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))
            for v in item
        )
        for item in raw_mask
    )


def normalize_measured_mask(raw_mask: Any, n_ports: int) -> np.ndarray | None:
    """Normalize a #314 measured mask to `(n_ports, n_ports) bool` or `None`.

    Semantics:
    - `None`: full matrix solved/measured.
    - `(P, P)` bool or 0/1 integer array: `True` means independently solved/measured.
    - `list[tuple[int, int]]`: 1-based `(port_out, port_in)` coordinates.
    """
    p = _validate_n_ports(n_ports)
    if raw_mask is None:
        return None

    if isinstance(raw_mask, (list, tuple)) and _is_pair_list(raw_mask):
        mask = np.zeros((p, p), dtype=bool)
        for o_raw, e_raw in raw_mask:
            o_idx = int(o_raw)
            e_idx = int(e_raw)
            if not (1 <= o_idx <= p and 1 <= e_idx <= p):
                raise ValueError(
                    f"1-based measured_mask coordinate ({o_idx}, {e_idx}) out of range 1..{p}"
                )
            mask[o_idx - 1, e_idx - 1] = True
        return mask

    arr = np.asarray(raw_mask)
    if arr.ndim != 2 or arr.shape != (p, p):
        raise ValueError(f"measured_mask must have shape ({p}, {p}), got {arr.shape}")
    if arr.dtype == np.bool_:
        return arr.copy()
    if np.issubdtype(arr.dtype, np.integer):
        if not bool(np.isin(arr, (0, 1)).all()):
            raise ValueError("integer measured_mask may contain only 0 and 1 values")
        return arr.astype(bool, copy=True)
    raise ValueError(
        f"Unsupported measured_mask dtype {arr.dtype!r}; expected bool, 0/1 int, or 1-based pairs"
    )


def build_partial_measured_mask(excited_ports: Iterable[int], n_ports: int) -> np.ndarray:
    """Build a `(n_ports, n_ports) bool` mask for partial 0-based port excitation.

    Columns corresponding to excited ports are marked `True`; unexcited columns are `False`
    so downstream verifiers (`rfauto-contract`) mark reciprocity OUT_OF_SCOPE rather than
    fabricating missing entries or misreporting non-reciprocity (#314 discipline).
    """
    p = _validate_n_ports(n_ports)
    mask = np.zeros((p, p), dtype=bool)
    for port_idx in excited_ports:
        if isinstance(port_idx, bool) or not isinstance(port_idx, (int, np.integer)):
            raise ValueError(f"Port index must be an int, got {port_idx!r}")
        idx = int(port_idx)
        if not (0 <= idx < p):
            raise ValueError(f"0-based excited port index {idx} out of range 0..{p - 1}")
        mask[:, idx] = True
    return mask


@dataclass(frozen=True, slots=True)
class EngineIdentity:
    """Duck-type compatible engine identity quadruple."""

    name: str
    version: str
    engine: str
    backends: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SParamData:
    """Duck-type compatible S-parameter frequency sweep payload.

    Invariants enforced at construction:
    - `freqs_hz`: 1D finite strictly ascending float64 array in Hz.
    - `s_matrix`: 3D finite complex128 array of shape `(F, P, P)`.
    - `port_z`: 1D `(P,)` finite real/complex reference impedance array in Ohm.
    """

    freqs_hz: np.ndarray
    s_matrix: np.ndarray
    port_z: np.ndarray
    source: str

    def __post_init__(self) -> None:
        freqs = np.ascontiguousarray(np.asarray(self.freqs_hz, dtype=np.float64).ravel())
        if freqs.size == 0:
            raise ValueError("freqs_hz must be non-empty")
        if not bool(np.all(np.isfinite(freqs))):
            raise ValueError("freqs_hz contains NaN or Inf")
        if freqs.size > 1 and not bool(np.all(np.diff(freqs) > 0.0)):
            raise ValueError("freqs_hz must be strictly ascending")

        s_mat = np.ascontiguousarray(np.asarray(self.s_matrix, dtype=np.complex128))
        if s_mat.ndim != 3:
            raise ValueError(f"s_matrix must have shape (F, P, P), got {s_mat.shape}")
        n_freq, p_out, p_in = s_mat.shape
        if n_freq != freqs.size or p_out != p_in or p_out <= 0:
            raise ValueError(
                f"s_matrix shape {s_mat.shape} incompatible with freqs_hz length {freqs.size}"
            )
        if not bool(np.all(np.isfinite(s_mat))):
            raise ValueError("s_matrix contains NaN or Inf")

        z_raw = np.asarray(self.port_z)
        if z_raw.ndim == 0:
            z_val = complex(z_raw.item())
            if abs(z_val.imag) <= 1e-12:
                z_arr = np.full(p_out, float(z_val.real), dtype=np.float64)
            else:
                z_arr = np.full(p_out, z_val, dtype=np.complex128)
        else:
            z_flat = z_raw.ravel()
            if z_flat.shape != (p_out,):
                raise ValueError(f"port_z must be scalar or shape ({p_out},), got {z_raw.shape}")
            if np.iscomplexobj(z_flat) and not np.allclose(z_flat.imag, 0.0, atol=1e-12):
                z_arr = np.ascontiguousarray(z_flat, dtype=np.complex128)
            else:
                z_arr = np.ascontiguousarray(z_flat.real, dtype=np.float64)
        if not bool(np.all(np.isfinite(z_arr))):
            raise ValueError("port_z contains NaN or Inf")

        object.__setattr__(self, "freqs_hz", freqs)
        object.__setattr__(self, "s_matrix", s_mat)
        object.__setattr__(self, "port_z", z_arr)


@dataclass(frozen=True, slots=True)
class SolveReceipt:
    """Duck-type compatible solve receipt including #314 `measured_mask` discipline."""

    engine_identity: EngineIdentity
    ir_hash: str
    s_params: SParamData
    measured_mask: np.ndarray | None = None
    convergence: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        n_ports = int(self.s_params.s_matrix.shape[1])
        norm_mask = normalize_measured_mask(self.measured_mask, n_ports)
        object.__setattr__(self, "measured_mask", norm_mask)


@dataclass(frozen=True, slots=True)
class AccuracyCertificate:
    """Machine-readable v3.0 accuracy & physics self-certificate embedded in SolveReceipt."""

    schema_version: str = "3.0"
    max_var_bound_db: float | None = None
    max_rel_residual: float = 0.0
    amr_passes: int = 0
    last_max_delta_s: float | None = None
    passivity_max_sv: float | None = None
    reciprocity_max_err: float | None = None
    causality_rms: float | None = None
    port_z0_ohm: tuple[float, ...] = ()
    active_plugins: tuple[str, ...] = ()
    backend: str = ""
    hardware_tier: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "max_var_bound_db": self.max_var_bound_db,
            "max_rel_residual": float(self.max_rel_residual),
            "amr_passes": int(self.amr_passes),
            "last_max_delta_s": self.last_max_delta_s,
            "passivity_max_sv": self.passivity_max_sv,
            "reciprocity_max_err": self.reciprocity_max_err,
            "causality_rms": self.causality_rms,
            "port_z0_ohm": list(self.port_z0_ohm),
            "active_plugins": list(self.active_plugins),
            "backend": self.backend,
            "hardware_tier": self.hardware_tier,
        }


__all__ = [
    "AccuracyCertificate",
    "EngineIdentity",
    "SParamData",
    "SolveReceipt",
    "build_partial_measured_mask",
    "normalize_measured_mask",
]
