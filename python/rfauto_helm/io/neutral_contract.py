"""Neutral file contracts: Touchstone `.sNp`, HDF5 split-SoA sparse CSR, and Matrix Market.

Strictly preserves solved values without silent passivity enforcement or symmetrization.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import io as sio
from scipy import sparse

from rfauto_helm.io.text_io import read_text_bom_safe
from rfauto_helm.spi import SParamData

_SNP_SUFFIX_RE = re.compile(r"^\.s\d+p$", re.IGNORECASE)


def resolve_touchstone_path(path: str | Path, n_ports: int) -> Path:
    """Normalize mismatched `.s<M>p` suffix to `.s<n_ports>p` (`IDEA-52`), preserving non-sNp."""
    p = Path(path)
    n_p = int(n_ports)
    if n_p >= 1 and _SNP_SUFFIX_RE.match(p.suffix):
        expected = f".s{n_p}p"
        if p.suffix.lower() != expected:
            return p.with_suffix(expected)
    return p

_FREQ_SCALE: dict[str, float] = {
    "HZ": 1.0,
    "KHZ": 1e3,
    "MHZ": 1e6,
    "GHZ": 1e9,
}


def write_touchstone(
    path: str | Path,
    s_params: SParamData,
    *,
    fmt: str = "RI",
    freq_unit: str = "GHz",
    port_names: Sequence[str] | None = None,
    z0_notes: Sequence[str] | str | None = None,
) -> Path:
    """Write standard Touchstone v1.1 (or v2.0 for non-uniform Z0) `.sNp` in FP64.

    Supports ``fmt`` in ``("RI", "MA", "DB")``. Follows Touchstone v1.1 matrix line-wrapping:
    - ``N=1``: 1 pair on the frequency line.
    - ``N=2``: canonical order ``S11 S21 S12 S22`` on the frequency line.
    - ``N=3``: 3 lines x 3 complex pairs per frequency.
    - ``N=4``: 4 lines x 4 complex pairs per frequency.
    - ``N>=5``: at most 4 complex pairs per line for each matrix row.
    """
    fmt_u = fmt.upper()
    if fmt_u not in ("RI", "MA", "DB"):
        raise ValueError(f"Unsupported Touchstone format {fmt!r}; use 'RI', 'MA', or 'DB'")
    unit_u = freq_unit.upper()
    if unit_u not in _FREQ_SCALE:
        raise ValueError(f"Unsupported frequency unit {freq_unit!r}")

    n_freq, n_ports, _ = s_params.s_matrix.shape
    target = resolve_touchstone_path(path, n_ports)
    target.parent.mkdir(parents=True, exist_ok=True)
    r_ref = float(np.real(s_params.port_z[0]))
    scale = _FREQ_SCALE[unit_u]

    pz_vals = (
        [float(np.real(s_params.port_z[i])) for i in range(n_ports)]
        if s_params.port_z.size >= n_ports
        else [r_ref] * n_ports
    )
    non_uniform_z0 = n_ports > 1 and not np.allclose(pz_vals, r_ref, rtol=1.0e-9, atol=1.0e-9)

    def _fmt_pair(v: complex) -> str:
        if fmt_u == "RI":
            return f"{v.real:.16e} {v.imag:.16e}"
        if fmt_u == "MA":
            return f"{abs(v):.16e} {np.degrees(np.angle(v)):.16e}"
        # DB format: 20*log10(max(|S|, 1e-300)) angle_deg
        mag = max(abs(v), 1.0e-300)
        return f"{20.0 * np.log10(mag):.16e} {np.degrees(np.angle(v)):.16e}"

    lines: list[str] = [
        f"! Exported by rfauto-helm (source={s_params.source})",
        f"! Zero silent passivity enforcement; {n_freq} frequencies, {n_ports} ports",
    ]
    if port_names is not None:
        for k_p, pname in enumerate(port_names, start=1):
            clean_name = str(pname).replace("\r", " ").replace("\n", " ").strip()
            lines.append(f"! Port[{k_p}] = {clean_name}")
    if z0_notes is not None:
        if isinstance(z0_notes, str):
            for zline in z0_notes.splitlines():
                lines.append(f"! Z0 note: {zline.strip()}")
        else:
            for zline in z0_notes:
                lines.append(f"! Z0 note: {str(zline).strip()}")
    if non_uniform_z0:
        # Upgrade to Touchstone v2.0 so per-port reference impedances round-trip losslessly.
        lines.append("[Version] 2.0")
        lines.append(f"# {freq_unit} S {fmt_u} R {r_ref:.12g}")
        lines.append(f"[Number of Ports] {n_ports}")
        if n_ports == 2:
            lines.append("[Two-Port Data Order] 21_12")
        lines.append(f"[Number of Frequencies] {n_freq}")
        lines.append("[Reference] " + " ".join(f"{v:.12g}" for v in pz_vals))
        lines.append("[Network Data]")
    else:
        lines.append(f"# {freq_unit} S {fmt_u} R {r_ref:.12g}")

    for fi in range(n_freq):
        f_val = float(s_params.freqs_hz[fi]) / scale
        s_mat = s_params.s_matrix[fi]
        if n_ports == 1:
            lines.append(f"{f_val:.16e} {_fmt_pair(complex(s_mat[0, 0]))}")
        elif n_ports == 2:
            # Touchstone 2-port canonical ordering: S11 S21 S12 S22
            order = [(0, 0), (1, 0), (0, 1), (1, 1)]
            pairs = [_fmt_pair(complex(s_mat[r_i, c_i])) for r_i, c_i in order]
            lines.append(f"{f_val:.16e} " + " ".join(pairs))
        else:
            # Touchstone v1.1: N=3 (3x3 lines), N=4 (4x4 lines), N>=5 (wrap at max 4 pairs/line)
            for r_i in range(n_ports):
                row_pairs = [_fmt_pair(complex(s_mat[r_i, c_i])) for c_i in range(n_ports)]
                if n_ports <= 4:
                    row_str = " ".join(row_pairs)
                    if r_i == 0:
                        lines.append(f"{f_val:.16e} {row_str}")
                    else:
                        lines.append(f"  {row_str}")
                else:
                    for start in range(0, n_ports, 4):
                        chunk = " ".join(row_pairs[start : start + 4])
                        if r_i == 0 and start == 0:
                            lines.append(f"{f_val:.16e} {chunk}")
                        else:
                            lines.append(f"  {chunk}")
    if non_uniform_z0:
        lines.append("[End]")

    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


export_touchstone = write_touchstone


def read_touchstone(path: str | Path) -> SParamData:
    """Read a standard Touchstone v1.1 / v2.0 `.sNp` (or `.ts`) file into `SParamData`."""
    p = Path(path)
    suffix = p.suffix.lower()
    raw_lines = read_text_bom_safe(p, errors="replace").splitlines()
    n_ports: int | None = None
    if len(suffix) >= 4 and suffix.startswith(".s") and suffix.endswith("p"):
        n_ports = int(suffix[2:-1])

    unit_scale = 1e9
    fmt_u = "RI"
    r_ref = 50.0
    port_z_list: list[float] | None = None
    two_port_order = "21_12"
    param_type = "S"
    tokens: list[float] = []
    prev_freq: float | None = None
    in_network_data = True
    reading_ref = False
    is_v2 = False

    for raw in raw_lines:
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith("["):
            reading_ref = False
            if low.startswith("[version]"):
                is_v2 = True
                in_network_data = False
            elif low.startswith("[number of ports]"):
                is_v2 = True
                n_ports = int(line.split("]", 1)[1].strip())
            elif low.startswith("[two-port data order]"):
                two_port_order = line.split("]", 1)[1].strip().upper()
            elif low.startswith("[reference]"):
                is_v2 = True
                in_network_data = False
                reading_ref = True
                rest = line.split("]", 1)[1].strip()
                port_z_list = [float(x) for x in rest.split()] if rest else []
            elif low.startswith("[network data]"):
                in_network_data = True
            elif low.startswith(("[noise data]", "[end]")):
                break
            else:
                in_network_data = False
            continue
        if line.startswith("#"):
            parts = line[1:].upper().split()
            for idx, tok in enumerate(parts):
                if tok in _FREQ_SCALE:
                    unit_scale = _FREQ_SCALE[tok]
                elif tok in ("S", "Y", "Z", "G", "H"):
                    param_type = tok
                elif tok in ("RI", "MA", "DB"):
                    fmt_u = tok
                elif tok == "R" and idx + 1 < len(parts):
                    r_ref = float(parts[idx + 1])
            if param_type != "S":
                raise ValueError(
                    f"Unsupported Touchstone parameter type {param_type!r} in {p.name}; "
                    "only S-parameters ('S') are supported"
                )
            continue
        if reading_ref:
            assert port_z_list is not None
            port_z_list.extend(float(x) for x in line.split())
            continue
        if is_v2 and not in_network_data:
            continue
        if n_ports is None:
            raise ValueError(f"Cannot infer port count from Touchstone file {p.name!r}")
        stride = 1 + 2 * n_ports * n_ports
        line_vals = [float(x) for x in line.split()]
        if not line_vals:
            continue
        # Touchstone v1.1 noise block follows 2-port S-parameters with a non-increasing frequency
        if (
            not is_v2
            and n_ports == 2
            and len(tokens) > 0
            and len(tokens) % stride == 0
            and prev_freq is not None
            and line_vals[0] <= prev_freq
        ):
            break
        if len(tokens) % stride == 0:
            prev_freq = line_vals[0]
        tokens.extend(line_vals)

    if n_ports is None:
        raise ValueError(f"Cannot infer port count from Touchstone extension {suffix!r}")
    stride = 1 + 2 * n_ports * n_ports
    if len(tokens) == 0 or len(tokens) % stride != 0:
        raise ValueError(f"Touchstone data token count {len(tokens)} not divisible by {stride}")
    n_freq = len(tokens) // stride
    freqs = np.empty(n_freq, dtype=np.float64)
    s_mat = np.empty((n_freq, n_ports, n_ports), dtype=np.complex128)

    for fi in range(n_freq):
        chunk = tokens[fi * stride : (fi + 1) * stride]
        freqs[fi] = chunk[0] * unit_scale
        vals = chunk[1:]
        if n_ports == 2:
            order = (
                [(0, 0), (0, 1), (1, 0), (1, 1)]
                if two_port_order == "12_21"
                else [(0, 0), (1, 0), (0, 1), (1, 1)]
            )
        else:
            order = [(r_i, c_i) for r_i in range(n_ports) for c_i in range(n_ports)]
        for k_idx, (r_i, c_i) in enumerate(order):
            a = vals[2 * k_idx]
            b = vals[2 * k_idx + 1]
            if fmt_u == "RI":
                s_mat[fi, r_i, c_i] = complex(a, b)
            elif fmt_u == "MA":
                s_mat[fi, r_i, c_i] = a * np.exp(1j * np.radians(b))
            else:
                s_mat[fi, r_i, c_i] = (10.0 ** (a / 20.0)) * np.exp(1j * np.radians(b))

    if port_z_list is not None and len(port_z_list) == n_ports:
        port_z_arr = np.asarray(port_z_list, dtype=np.float64)
    else:
        port_z_arr = np.full(n_ports, r_ref, dtype=np.float64)
    return SParamData(
        freqs_hz=freqs,
        s_matrix=s_mat,
        port_z=port_z_arr,
        source=f"touchstone:{p.name}",
    )


def write_sparse_hdf5(
    path: str | Path,
    A: sparse.spmatrix,
    rhs: np.ndarray,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write split-SoA CSR matrix & Fortran column-major RHS to neutral HDF5."""
    import h5py

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    A_csr = A.tocsr()
    B_f = np.asfortranarray(rhs, dtype=np.complex128)

    with target.open("w+b") as fh, h5py.File(fh, "w") as hf:
        grp = hf.create_group("matrix")
        grp.attrs["shape"] = A_csr.shape
        grp.create_dataset("indptr", data=A_csr.indptr.astype(np.int64))
        grp.create_dataset("indices", data=A_csr.indices.astype(np.int64))
        grp.create_dataset("val_re", data=np.ascontiguousarray(A_csr.data.real, dtype=np.float64))
        grp.create_dataset("val_im", data=np.ascontiguousarray(A_csr.data.imag, dtype=np.float64))
        rgrp = hf.create_group("rhs")
        rgrp.create_dataset("re", data=np.asfortranarray(B_f.real, dtype=np.float64))
        rgrp.create_dataset("im", data=np.asfortranarray(B_f.imag, dtype=np.float64))
        if metadata:
            mgrp = hf.create_group("metadata")
            for k, v in metadata.items():
                mgrp.attrs[str(k)] = v
    return target


def read_sparse_hdf5(path: str | Path) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Read split-SoA CSR matrix & Fortran column-major RHS from neutral HDF5."""
    import h5py

    with Path(path).open("rb") as fh, h5py.File(fh, "r") as hf:
        grp = hf["matrix"]
        shape = tuple(int(x) for x in grp.attrs["shape"])
        indptr = np.asarray(grp["indptr"], dtype=np.int64)
        indices = np.asarray(grp["indices"], dtype=np.int64)
        data = np.asarray(grp["val_re"], dtype=np.float64) + 1j * np.asarray(
            grp["val_im"], dtype=np.float64
        )
        A = sparse.csr_matrix((data, indices, indptr), shape=shape)
        rgrp = hf["rhs"]
        rhs = np.asfortranarray(
            np.asarray(rgrp["re"], dtype=np.float64)
            + 1j * np.asarray(rgrp["im"], dtype=np.float64)
        )
    return A, rhs


def write_matrix_market(path: str | Path, A: sparse.spmatrix) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as fh:
        sio.mmwrite(fh, A.tocoo())
    return target


def read_matrix_market(path: str | Path) -> sparse.csr_matrix:
    with Path(path).open("rb") as fh:
        return sio.mmread(fh, spmatrix=True).tocsr()


__all__ = [
    "export_touchstone",
    "read_matrix_market",
    "read_sparse_hdf5",
    "read_touchstone",
    "resolve_touchstone_path",
    "write_matrix_market",
    "write_sparse_hdf5",
    "write_touchstone",
]
