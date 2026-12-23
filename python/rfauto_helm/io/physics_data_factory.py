"""Zarr/Parquet physics data factory & VTU/glTF/SAR scientific exporters (Wave W18 / C-360-1).

Provides clean-room Apache-2.0 data-interchange & field visualization exporters with
ZERO new mandatory core dependencies (optional ``[data]`` extra ``zarr>=2.18``,
``pyarrow>=16.0`` gracefully falls back to spec-compliant Zarr v3 ``zarr.json`` +
little-endian binary chunks and pure-stdlib ``records_index.jsonl``):
  1. ``PhysicsDataFactory`` / ``write_physics_dataset`` / ``read_physics_dataset_manifest``:
     writes neutral self-describing ``rfauto.physics_factory.v1`` datasets ready for
     direct meta-indexing by ``rfauto-kb 2.6.0``.
  2. ``export_vtu_unstructured``: well-formed VTK XML UnstructuredGrid (``.vtu``)
     verified with ``xml.etree.ElementTree.fromstring``.
  3. ``export_gltf_mesh``: self-contained zero-external-link glTF 2.0 (``.gltf``)
     with embedded base64 vertex/normal/color/index buffers.
  4. ``compute_and_export_sar_field``: local & 1g/10g mass-averaged SAR
     ``sigma * |E|^2 / (2 * rho)`` (peak-field convention explicitly documented,
     honest threshold comparison with zero clamping).
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import importlib.util
import json
import math
import struct
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

import rfauto_helm

PHYSICS_FACTORY_FORMAT_ID: str = "rfauto.physics_factory.v1"
PHYSICS_FACTORY_SCHEMA_VERSION: str = "1.0"


def is_zarr_available() -> bool:
    """Return True if optional ``zarr`` is installed."""
    return importlib.util.find_spec("zarr") is not None


def is_pyarrow_available() -> bool:
    """Return True if optional ``pyarrow`` is installed."""
    return importlib.util.find_spec("pyarrow") is not None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _numpy_dtype_to_zarr_v3(dtype: np.dtype[Any]) -> str:
    mapping = {
        np.dtype("float64"): "float64",
        np.dtype("float32"): "float32",
        np.dtype("int64"): "int64",
        np.dtype("int32"): "int32",
        np.dtype("uint32"): "uint32",
        np.dtype("uint8"): "uint8",
        np.dtype("bool"): "bool",
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported Zarr v3 array dtype: {dtype!r}")
    return mapping[dtype]


def _write_zarr_v3_array(
    arr_dir: Path,
    arr: np.ndarray,
    *,
    attributes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a deterministic Zarr v3 compatible single-chunk little-endian array."""
    arr_dir.mkdir(parents=True, exist_ok=True)
    # Complex arrays are stored in split real/imag last axis for strict JSON/Zarr v3 portability
    if np.iscomplexobj(arr):
        packed = np.ascontiguousarray(np.stack([arr.real, arr.imag], axis=-1), dtype="<f8")
        is_complex_split = True
    else:
        dt = arr.dtype
        if dt.kind == "f":
            packed = np.ascontiguousarray(arr, dtype="<f8" if dt.itemsize >= 8 else "<f4")
        elif dt.kind == "i":
            packed = np.ascontiguousarray(arr, dtype="<i8" if dt.itemsize >= 8 else "<i4")
        elif dt.kind == "u":
            packed = np.ascontiguousarray(arr, dtype="<u4" if dt.itemsize >= 4 else "<u1")
        elif dt.kind == "b":
            packed = np.ascontiguousarray(arr, dtype="|b1")
        else:
            raise ValueError(f"Unsupported array dtype for Zarr v3: {dt}")
        is_complex_split = False

    if packed.dtype.kind == "f" and not np.all(np.isfinite(packed)):
        raise ValueError(f"Non-finite values encountered in array {arr_dir.name!r}")

    shape = [int(d) for d in packed.shape]
    chunk_shape = [max(1, d) for d in shape] if shape else [1]
    zarr_dtype = _numpy_dtype_to_zarr_v3(np.dtype(packed.dtype.name))

    meta: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": shape,
        "data_type": zarr_dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0
        if zarr_dtype.startswith(("int", "uint"))
        else (False if zarr_dtype == "bool" else 0.0),
        "attributes": {
            **(attributes or {}),
            "complex_split_re_im": is_complex_split,
        },
    }
    meta_path = arr_dir / "zarr.json"
    meta_path.write_bytes((json.dumps(meta, indent=2, allow_nan=False) + "\n").encode("utf-8"))

    # Zarr v3 default chunk path: c/0/0/... (rank-dimensional zero index)
    chunk_parts = ["c"] + ["0"] * max(1, len(shape))
    chunk_path = arr_dir.joinpath(*chunk_parts)
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_path.write_bytes(packed.tobytes(order="C"))

    return {
        "shape": shape,
        "data_type": zarr_dtype,
        "complex_split_re_im": is_complex_split,
        "meta_rel": f"arrays/{arr_dir.name}/zarr.json",
        "chunk_rel": f"arrays/{arr_dir.name}/" + "/".join(chunk_parts),
        "n_bytes": int(packed.nbytes),
    }


def _read_zarr_v3_array(arr_dir: Path) -> np.ndarray:
    """Read back a Zarr v3 array written by ``_write_zarr_v3_array`` using pure NumPy."""
    meta = json.loads((arr_dir / "zarr.json").read_text(encoding="utf-8"))
    shape = [int(d) for d in meta["shape"]]
    dt_name = str(meta["data_type"])
    dt_map = {
        "float64": "<f8",
        "float32": "<f4",
        "int64": "<i8",
        "int32": "<i4",
        "uint32": "<u4",
        "uint8": "<u1",
        "bool": "|b1",
    }
    chunk_parts = ["c"] + ["0"] * max(1, len(shape))
    raw = arr_dir.joinpath(*chunk_parts).read_bytes()
    arr = np.frombuffer(raw, dtype=dt_map[dt_name]).reshape(shape).copy()
    if meta.get("attributes", {}).get("complex_split_re_im"):
        return arr[..., 0] + 1.0j * arr[..., 1]
    return arr


def write_physics_dataset(
    dataset_dir: str | Path,
    records: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, np.ndarray],
    *,
    dataset_name: str = "rfauto_helm_physics_dataset",
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a neutral ``rfauto.physics_factory.v1`` dataset (Zarr v3 + JSONL / Parquet).

    Produces:
      - ``zarr.json`` (Zarr v3 root group metadata)
      - ``arrays/<name>/zarr.json`` + deterministic binary chunks
      - ``records_index.jsonl`` (always written for zero-dependency stdlib indexing)
      - ``records_index.parquet`` (written additionally when optional ``pyarrow`` is installed)
      - ``dataset_manifest.json`` (``schema_version="1.0"``, ``sha256_tree``, ``allow_nan=False``)
    """
    root = Path(dataset_dir)
    root.mkdir(parents=True, exist_ok=True)
    arrays_root = root / "arrays"
    arrays_root.mkdir(parents=True, exist_ok=True)

    # 1. Zarr v3 root group metadata
    zarr_native = is_zarr_available()
    parquet_native = False
    zarr_root_meta = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "format_id": PHYSICS_FACTORY_FORMAT_ID,
            "schema_version": PHYSICS_FACTORY_SCHEMA_VERSION,
            "dataset_name": str(dataset_name),
            "records_count": len(records),
            "producer": "rfauto-helm",
            "producer_version": rfauto_helm.__version__,
        },
    }
    (root / "zarr.json").write_bytes(
        (json.dumps(zarr_root_meta, indent=2, allow_nan=False) + "\n").encode("utf-8")
    )

    # 2. Write each named array in deterministic Zarr v3 format
    arrays_meta: dict[str, Any] = {}
    for arr_name, arr_val in sorted(arrays.items()):
        safe_key = str(arr_name).strip()
        if not safe_key or "/" in safe_key or "\\" in safe_key or ".." in safe_key:
            raise ValueError(f"Invalid array name: {arr_name!r}")
        arrays_meta[safe_key] = _write_zarr_v3_array(arrays_root / safe_key, np.asarray(arr_val))

    # 3. Write pure-stdlib JSONL companion index (always present for rfauto-kb 2.6.0)
    norm_records: list[dict[str, Any]] = []
    field_names: set[str] = set()
    for idx, rec in enumerate(records):
        rec_dict = dict(rec)
        rec_dict.setdefault("record_id", f"rec_{idx:06d}")
        rec_dict.setdefault("array_row_index", idx)
        field_names.update(rec_dict.keys())
        norm_records.append(rec_dict)

    jsonl_path = root / "records_index.jsonl"
    jsonl_lines = [json.dumps(rec, sort_keys=True, allow_nan=False) for rec in norm_records]
    jsonl_path.write_bytes(("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8"))

    # 4. Optionally write native Parquet when pyarrow is available
    parquet_rel: str | None = None
    if is_pyarrow_available() and norm_records:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # Serialize nested dicts/lists as JSON strings for strict Arrow table compatibility
            flat_rows: list[dict[str, Any]] = []
            for rec in norm_records:
                flat: dict[str, Any] = {}
                for k, v in rec.items():
                    if isinstance(v, (dict, list)):
                        flat[k] = json.dumps(v, sort_keys=True, allow_nan=False)
                    else:
                        flat[k] = v
                flat_rows.append(flat)
            table = pa.Table.from_pylist(flat_rows)
            pq.write_table(table, root / "records_index.parquet")
            parquet_native = True
            parquet_rel = "records_index.parquet"
        except Exception:
            parquet_native = False
            parquet_rel = None

    # 5. Compute deterministic SHA-256 tree of all dataset files before writing manifest
    sha256_tree: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "dataset_manifest.json":
            rel = p.relative_to(root).as_posix()
            sha256_tree[rel] = _sha256_file(p)

    storage_format = "zarr_v3_parquet" if parquet_native else "zarr_v3_jsonl_fallback"
    manifest: dict[str, Any] = {
        "schema_version": PHYSICS_FACTORY_SCHEMA_VERSION,
        "format_id": PHYSICS_FACTORY_FORMAT_ID,
        "dataset_name": str(dataset_name),
        "storage_format": storage_format,
        "producer": "rfauto-helm",
        "producer_version": rfauto_helm.__version__,
        "created_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "derived": False,
        "records_count": len(norm_records),
        "fields": sorted(field_names),
        "index_file": "records_index.jsonl",
        "parquet_file": parquet_rel,
        "parquet_native": parquet_native,
        "zarr_native": zarr_native,
        "zarr_root": "zarr.json",
        "arrays": arrays_meta,
        "sha256_tree": sha256_tree,
        "extra_metadata": dict(extra_metadata or {}),
    }
    manifest_path = root / "dataset_manifest.json"
    manifest_path.write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    )
    return manifest


def read_physics_dataset_manifest(
    dataset_dir: str | Path,
    *,
    verify_sha256: bool = True,
    load_arrays: bool = True,
) -> dict[str, Any]:
    """Read & SHA-256-verify a ``rfauto.physics_factory.v1`` dataset directory."""
    root = Path(dataset_dir)
    manifest_path = root / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing dataset_manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_id") != PHYSICS_FACTORY_FORMAT_ID:
        raise ValueError(f"Unsupported dataset format_id: {manifest.get('format_id')!r}")

    sha_tree: dict[str, str] = manifest.get("sha256_tree", {})
    if verify_sha256:
        for rel, expected in sha_tree.items():
            fpath = (root / rel).resolve()
            if not str(fpath).startswith(str(root.resolve())):
                raise ValueError(f"Path traversal blocked in dataset manifest: {rel!r}")
            if not fpath.is_file():
                raise ValueError(f"Missing dataset member referenced in manifest: {rel!r}")
            actual = _sha256_file(fpath)
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {rel!r}: "
                    f"expected {expected[:12]}..., got {actual[:12]}..."
                )

    index_file = root / str(manifest.get("index_file", "records_index.jsonl"))
    records: list[dict[str, Any]] = []
    if index_file.is_file():
        for line in index_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                records.append(json.loads(s))

    loaded_arrays: dict[str, np.ndarray] = {}
    if load_arrays:
        for arr_name in manifest.get("arrays", {}):
            loaded_arrays[arr_name] = _read_zarr_v3_array(root / "arrays" / arr_name)

    return {
        "manifest": manifest,
        "records": records,
        "arrays": loaded_arrays,
        "sha256_verified": bool(verify_sha256),
    }


class PhysicsDataFactory:
    """Stateful helper accumulating solver sweeps into a ``rfauto.physics_factory.v1`` store."""

    def __init__(self, dataset_name: str = "rfauto_helm_physics_dataset") -> None:
        self.dataset_name = str(dataset_name)
        self._records: list[dict[str, Any]] = []
        self._s_rows: list[np.ndarray] = []
        self._freq_grid: np.ndarray | None = None

    def add_sweep_record(
        self,
        *,
        record_id: str,
        template: str,
        freqs_hz: np.ndarray,
        s_matrix: np.ndarray,
        params: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
        summary: str = "",
    ) -> dict[str, Any]:
        """Append one verified S-parameter sweep record to the dataset buffer."""
        freqs = np.asarray(freqs_hz, dtype=np.float64).ravel()
        s_arr = np.asarray(s_matrix, dtype=np.complex128)
        if not np.all(np.isfinite(freqs)) or not np.all(np.isfinite(s_arr)):
            raise ValueError("Non-finite frequency or S-parameter values rejected")
        if s_arr.ndim != 3 or s_arr.shape[0] != len(freqs) or s_arr.shape[1] != s_arr.shape[2]:
            raise ValueError(
                f"Expected s_matrix shape (n_freqs, n_ports, n_ports), got {s_arr.shape}"
            )

        if self._freq_grid is None:
            self._freq_grid = freqs.copy()
        elif self._freq_grid.shape != freqs.shape:
            raise ValueError("All records in one factory batch must share frequency grid length")

        max_sv = float(
            max(float(np.linalg.svd(s_arr[fi], compute_uv=False)[0]) for fi in range(len(freqs)))
        )
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s_arr[:, 0, 0]), 1.0e-15))
        s21_max_db = (
            float(np.max(20.0 * np.log10(np.maximum(np.abs(s_arr[:, 1, 0]), 1.0e-15))))
            if s_arr.shape[1] >= 2
            else float("nan")
        )
        rec: dict[str, Any] = {
            "record_id": str(record_id),
            "template": str(template),
            "n_ports": int(s_arr.shape[1]),
            "n_freqs": int(len(freqs)),
            "freq_ghz_min": float(freqs[0] * 1.0e-9),
            "freq_ghz_max": float(freqs[-1] * 1.0e-9),
            "freq_ghz": float(0.5 * (freqs[0] + freqs[-1]) * 1.0e-9),
            "s11_min_db": float(np.min(s11_db)),
            "s21_max_db": None if math.isnan(s21_max_db) else s21_max_db,
            "max_singular_value": max_sv,
            "passive": bool(max_sv <= 1.0 + 1.0e-4),
            "params": dict(params or {}),
            "tags": list(tags),
            "summary": str(summary),
            "array_row_index": len(self._records),
        }
        self._records.append(rec)
        self._s_rows.append(s_arr)
        return rec

    def write(self, dataset_dir: str | Path) -> dict[str, Any]:
        """Flush accumulated records and Zarr v3 arrays to ``dataset_dir``."""
        if not self._records or self._freq_grid is None:
            raise ValueError("Cannot write an empty PhysicsDataFactory")
        s_stack = np.stack(self._s_rows, axis=0)
        return write_physics_dataset(
            dataset_dir,
            self._records,
            {"freqs_hz": self._freq_grid, "s_matrix": s_stack},
            dataset_name=self.dataset_name,
        )


def export_vtu_unstructured(
    out_path: str | Path,
    vertices: np.ndarray,
    cells: np.ndarray,
    *,
    cell_type: int = 10,
    point_data: Mapping[str, np.ndarray] | None = None,
    cell_data: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Export a well-formed VTK XML UnstructuredGrid (``.vtu``) file.

    Common VTK ``cell_type`` codes: ``5`` (triangle), ``10`` (tetrahedron),
    ``12`` (hexahedron), ``13`` (wedge/prism), ``14`` (pyramid).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    cell_arr = np.asarray(cells, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError("vertices must have shape (n_points, 3)")
    if cell_arr.ndim != 2 or cell_arr.shape[0] < 1:
        raise ValueError("cells must have shape (n_cells, nodes_per_cell)")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices contains non-finite values")

    n_pts = int(verts.shape[0])
    n_cells, k_nodes = int(cell_arr.shape[0]), int(cell_arr.shape[1])

    root_el = ET.Element(
        "VTKFile",
        {"type": "UnstructuredGrid", "version": "0.1", "byte_order": "LittleEndian"},
    )
    ug_el = ET.SubElement(root_el, "UnstructuredGrid")
    piece_el = ET.SubElement(
        ug_el, "Piece", {"NumberOfPoints": str(n_pts), "NumberOfCells": str(n_cells)}
    )

    if point_data:
        pd_el = ET.SubElement(piece_el, "PointData")
        for name, arr_raw in point_data.items():
            arr = np.asarray(arr_raw, dtype=np.float64)
            if arr.shape[0] != n_pts or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid point_data array {name!r}")
            n_comp = 1 if arr.ndim == 1 else int(arr.shape[1])
            da = ET.SubElement(
                pd_el,
                "DataArray",
                {
                    "type": "Float64",
                    "Name": str(name),
                    "NumberOfComponents": str(n_comp),
                    "format": "ascii",
                },
            )
            da.text = " ".join(f"{float(v):.10g}" for v in arr.ravel())

    if cell_data:
        cd_el = ET.SubElement(piece_el, "CellData")
        for name, arr_raw in cell_data.items():
            arr = np.asarray(arr_raw, dtype=np.float64)
            if arr.shape[0] != n_cells or not np.all(np.isfinite(arr)):
                raise ValueError(f"Invalid cell_data array {name!r}")
            n_comp = 1 if arr.ndim == 1 else int(arr.shape[1])
            da = ET.SubElement(
                cd_el,
                "DataArray",
                {
                    "type": "Float64",
                    "Name": str(name),
                    "NumberOfComponents": str(n_comp),
                    "format": "ascii",
                },
            )
            da.text = " ".join(f"{float(v):.10g}" for v in arr.ravel())

    pts_el = ET.SubElement(piece_el, "Points")
    pts_da = ET.SubElement(
        pts_el,
        "DataArray",
        {"type": "Float64", "NumberOfComponents": "3", "format": "ascii"},
    )
    pts_da.text = " ".join(f"{float(v):.10g}" for v in verts.ravel())

    cells_el = ET.SubElement(piece_el, "Cells")
    conn_da = ET.SubElement(
        cells_el, "DataArray", {"type": "Int64", "Name": "connectivity", "format": "ascii"}
    )
    conn_da.text = " ".join(str(int(v)) for v in cell_arr.ravel())

    off_da = ET.SubElement(
        cells_el, "DataArray", {"type": "Int64", "Name": "offsets", "format": "ascii"}
    )
    off_da.text = " ".join(str((i + 1) * k_nodes) for i in range(n_cells))

    type_da = ET.SubElement(
        cells_el, "DataArray", {"type": "UInt8", "Name": "types", "format": "ascii"}
    )
    type_da.text = " ".join(str(int(cell_type)) for _ in range(n_cells))

    xml_bytes = (
        b'<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root_el, encoding="utf-8") + b"\n"
    )
    # Self-verify XML well-formedness
    parsed = ET.fromstring(xml_bytes.decode("utf-8"))
    if parsed.tag != "VTKFile":
        raise RuntimeError("Generated VTU root tag invalid")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(xml_bytes)
    return {
        "path": str(out),
        "n_points": n_pts,
        "n_cells": n_cells,
        "cell_type": int(cell_type),
        "bytes": len(xml_bytes),
        "xml_valid": True,
    }


def _scalar_to_rgb_colormap(vals: np.ndarray) -> np.ndarray:
    """Map normalized scalar array in [0, 1] to clean perceptual RGB float32 colors."""
    v = np.asarray(vals, dtype=np.float64).ravel()
    vmin = float(np.min(v))
    vmax = float(np.max(v))
    t = np.zeros_like(v) if vmax <= vmin + 1.0e-30 else (v - vmin) / (vmax - vmin)
    t = np.clip(t, 0.0, 1.0)
    # Piecewise blue -> teal -> amber -> orange-red perceptual ramp
    r = np.clip(1.6 * t - 0.25, 0.05, 0.96)
    g = np.clip(1.0 - 1.4 * np.abs(t - 0.52), 0.12, 0.90)
    b = np.clip(0.95 - 1.5 * t, 0.08, 0.95)
    return np.stack([r, g, b], axis=-1).astype("<f4")


def export_gltf_mesh(
    out_path: str | Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    *,
    vertex_scalars: np.ndarray | None = None,
    mesh_name: str = "rfauto_helm_mesh",
) -> dict[str, Any]:
    """Export a self-contained, zero-external-link glTF 2.0 (``.gltf``) file."""
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("vertices must be (V, 3) and triangles must be (T, 3)")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices contains non-finite values")

    n_verts = int(verts.shape[0])
    # Compute smooth area-weighted per-vertex normals
    normals = np.zeros_like(verts)
    for tri in tris:
        p0, p1, p2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        fn = np.cross(p1 - p0, p2 - p0)
        normals[tri[0]] += fn
        normals[tri[1]] += fn
        normals[tri[2]] += fn
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(
        norms > 1.0e-18, normals / np.maximum(norms, 1.0e-18), np.array([0.0, 0.0, 1.0])
    )

    pos_f32 = np.ascontiguousarray(verts, dtype="<f4")
    norm_f32 = np.ascontiguousarray(normals, dtype="<f4")
    idx_u32 = np.ascontiguousarray(tris.ravel(), dtype="<u4")

    def _pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b if rem == 0 else b + b"\x00" * (4 - rem)

    chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _append_view(raw: bytes, target: int) -> int:
        offset = sum(len(c) for c in chunks)
        padded = _pad4(raw)
        chunks.append(padded)
        bv_idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target}
        )
        return bv_idx

    # 0: INDICES (ELEMENT_ARRAY_BUFFER = 34963)
    bv_idx = _append_view(idx_u32.tobytes(), 34963)
    acc_idx = len(accessors)
    accessors.append(
        {
            "bufferView": bv_idx,
            "componentType": 5125,  # UNSIGNED_INT
            "count": int(idx_u32.size),
            "type": "SCALAR",
            "min": [int(np.min(idx_u32))],
            "max": [int(np.max(idx_u32))],
        }
    )

    # 1: POSITION (ARRAY_BUFFER = 34962)
    bv_pos = _append_view(pos_f32.tobytes(), 34962)
    acc_pos = len(accessors)
    accessors.append(
        {
            "bufferView": bv_pos,
            "componentType": 5126,  # FLOAT
            "count": n_verts,
            "type": "VEC3",
            "min": [float(v) for v in np.min(pos_f32, axis=0)],
            "max": [float(v) for v in np.max(pos_f32, axis=0)],
        }
    )

    # 2: NORMAL
    bv_norm = _append_view(norm_f32.tobytes(), 34962)
    acc_norm = len(accessors)
    accessors.append(
        {
            "bufferView": bv_norm,
            "componentType": 5126,
            "count": n_verts,
            "type": "VEC3",
        }
    )

    attributes: dict[str, int] = {"POSITION": acc_pos, "NORMAL": acc_norm}
    if vertex_scalars is not None:
        sc = np.asarray(vertex_scalars, dtype=np.float64).ravel()
        if sc.shape[0] != n_verts or not np.all(np.isfinite(sc)):
            raise ValueError("vertex_scalars must be finite length-V array")
        col_f32 = _scalar_to_rgb_colormap(sc)
        bv_col = _append_view(col_f32.tobytes(), 34962)
        acc_col = len(accessors)
        accessors.append(
            {
                "bufferView": bv_col,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
            }
        )
        attributes["COLOR_0"] = acc_col

    bin_blob = b"".join(chunks)
    b64_uri = "data:application/octet-stream;base64," + base64.b64encode(bin_blob).decode("ascii")
    gltf_doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": f"rfauto-helm {rfauto_helm.__version__}"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": str(mesh_name)}],
        "meshes": [
            {
                "name": str(mesh_name),
                "primitives": [{"attributes": attributes, "indices": acc_idx, "mode": 4}],
            }
        ],
        "buffers": [{"uri": b64_uri, "byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    text = json.dumps(gltf_doc, indent=2, allow_nan=False) + "\n"
    if "http://" in text or "https://" in text:
        raise RuntimeError("glTF output must be strictly zero-external-link")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    # Sanity check binary length consistency
    assert struct.calcsize("<f") == 4
    return {
        "path": str(out),
        "gltf_version": "2.0",
        "n_vertices": n_verts,
        "n_triangles": int(tris.shape[0]),
        "has_vertex_colors": vertex_scalars is not None,
        "zero_external_links": True,
        "bytes": len(text.encode("utf-8")),
    }


def compute_and_export_sar_field(
    e_field_v_per_m: np.ndarray,
    *,
    sigma_s_per_m: float | np.ndarray = 1.40,
    rho_kg_per_m3: float | np.ndarray = 1040.0,
    voxel_size_m: tuple[float, float, float] = (5.0e-3, 5.0e-3, 5.0e-3),
    field_convention: str = "peak",
    limit_1g_w_per_kg: float = 1.6,
    limit_10g_w_per_kg: float = 2.0,
    vtu_out_path: str | Path | None = None,
    json_out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute local and 1g / 10g mass-averaged SAR fields with optional VTU/JSON export.

    Formula:
      - ``field_convention == "peak"`` (default): ``SAR = sigma * |E|^2 / (2 * rho)``
      - ``field_convention == "rms"``: ``SAR = sigma * |E_rms|^2 / rho``

    Accepts 3D scalar ``|E|`` array ``(nx, ny, nz)`` or 3D complex/real vector field
    ``(nx, ny, nz, 3)``. Honest threshold evaluation (zero clamping).
    """
    e_arr = np.asarray(e_field_v_per_m)
    if e_arr.ndim == 4 and e_arr.shape[-1] == 3:
        e_mag_sq = np.sum(np.abs(e_arr) ** 2, axis=-1).astype(np.float64)
    elif e_arr.ndim == 3:
        e_mag_sq = (np.abs(e_arr) ** 2).astype(np.float64)
    else:
        raise ValueError("e_field_v_per_m must have shape (nx, ny, nz) or (nx, ny, nz, 3)")
    if not np.all(np.isfinite(e_mag_sq)):
        raise ValueError("e_field_v_per_m contains non-finite values")

    if field_convention == "peak":
        conv_factor = 0.5
    elif field_convention == "rms":
        conv_factor = 1.0
    else:
        raise ValueError(f"Unsupported field_convention {field_convention!r}; use 'peak' or 'rms'")

    sigma = np.broadcast_to(np.asarray(sigma_s_per_m, dtype=np.float64), e_mag_sq.shape)
    rho = np.broadcast_to(np.asarray(rho_kg_per_m3, dtype=np.float64), e_mag_sq.shape)
    if np.any(sigma < 0.0) or np.any(rho <= 0.0):
        raise ValueError("Require sigma >= 0 and rho > 0")

    sar_local = (conv_factor * sigma * e_mag_sq) / rho
    hx, hy, hz = (float(voxel_size_m[0]), float(voxel_size_m[1]), float(voxel_size_m[2]))
    if min(hx, hy, hz) <= 0.0:
        raise ValueError("voxel_size_m entries must be positive")
    voxel_vol = hx * hy * hz
    rho_mean = float(np.mean(rho))

    def _cube_mass_avg_sar(target_mass_kg: float) -> tuple[np.ndarray, tuple[int, int, int]]:
        cube_vol = target_mass_kg / max(rho_mean, 1.0e-12)
        side_m = cube_vol ** (1.0 / 3.0)
        wx = max(1, min(e_mag_sq.shape[0], int(round(side_m / hx))))
        wy = max(1, min(e_mag_sq.shape[1], int(round(side_m / hy))))
        wz = max(1, min(e_mag_sq.shape[2], int(round(side_m / hz))))
        # Mass-weighted average: sum(sigma*|E|^2 * factor * dV) / sum(rho * dV)
        power_density = conv_factor * sigma * e_mag_sq * voxel_vol
        mass_voxel = rho * voxel_vol
        num = ndimage.uniform_filter(power_density, size=(wx, wy, wz), mode="nearest")
        den = ndimage.uniform_filter(mass_voxel, size=(wx, wy, wz), mode="nearest")
        return num / np.maximum(den, 1.0e-30), (wx, wy, wz)

    sar_1g, win_1g = _cube_mass_avg_sar(1.0e-3)
    sar_10g, win_10g = _cube_mass_avg_sar(1.0e-2)

    peak_local = float(np.max(sar_local))
    peak_1g = float(np.max(sar_1g))
    peak_10g = float(np.max(sar_10g))
    passed_1g = bool(peak_1g <= float(limit_1g_w_per_kg))
    passed_10g = bool(peak_10g <= float(limit_10g_w_per_kg))

    vtu_info: dict[str, Any] | None = None
    if vtu_out_path is not None:
        nx, ny, nz = e_mag_sq.shape
        xs = (np.arange(nx + 1, dtype=np.float64)) * hx
        ys = (np.arange(ny + 1, dtype=np.float64)) * hy
        zs = (np.arange(nz + 1, dtype=np.float64)) * hz
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        ny1, nz1 = ny + 1, nz + 1

        def _vid(i: int, j: int, k: int) -> int:
            return (i * ny1 + j) * nz1 + k

        hex_cells = []
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    hex_cells.append(
                        [
                            _vid(i, j, k),
                            _vid(i + 1, j, k),
                            _vid(i + 1, j + 1, k),
                            _vid(i, j + 1, k),
                            _vid(i, j, k + 1),
                            _vid(i + 1, j, k + 1),
                            _vid(i + 1, j + 1, k + 1),
                            _vid(i, j + 1, k + 1),
                        ]
                    )
        vtu_info = export_vtu_unstructured(
            vtu_out_path,
            pts,
            np.asarray(hex_cells, dtype=np.int64),
            cell_type=12,
            cell_data={
                "sar_local_w_per_kg": sar_local.ravel(),
                "sar_1g_w_per_kg": sar_1g.ravel(),
                "sar_10g_w_per_kg": sar_10g.ravel(),
            },
        )

    summary_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "field_convention": field_convention,
        "formula": "sigma * |E|^2 / (2 * rho)"
        if field_convention == "peak"
        else "sigma * |E_rms|^2 / rho",
        "grid_shape": [int(d) for d in e_mag_sq.shape],
        "voxel_size_m": [hx, hy, hz],
        "peak_local_sar_w_per_kg": peak_local,
        "peak_1g_sar_w_per_kg": peak_1g,
        "peak_10g_sar_w_per_kg": peak_10g,
        "window_1g_voxels": list(win_1g),
        "window_10g_voxels": list(win_10g),
        "limit_1g_w_per_kg": float(limit_1g_w_per_kg),
        "limit_10g_w_per_kg": float(limit_10g_w_per_kg),
        "passed_1g": passed_1g,
        "passed_10g": passed_10g,
        "passed": bool(passed_1g and passed_10g),
    }

    if json_out_path is not None:
        jp = Path(json_out_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_bytes(
            (json.dumps(summary_payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
                "utf-8"
            )
        )

    return {
        **summary_payload,
        "sar_local": sar_local,
        "sar_1g": sar_1g,
        "sar_10g": sar_10g,
        "vtu_export": vtu_info,
    }
