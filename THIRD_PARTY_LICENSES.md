# Third-Party Licenses

`rfauto-helm` itself is licensed under **Apache-2.0**.

## Core Runtime Dependencies
- **NumPy** (`numpy`): BSD-3-Clause
- **SciPy** (`scipy`): BSD-3-Clause
- **Python Standard Library** (`xml.etree.ElementTree`, `zipfile`, etc., powering clean-room GDSII/OASIS/KiCad/IPC-2581 Rev B/C importers and `.rfpack.zip`): PSF-2.0

## Rust Crate Dependencies (`crates/helm_core`)
- **pyo3** / **rust-numpy**: MIT / Apache-2.0
- **rayon**: MIT / Apache-2.0
- **num-complex**: MIT / Apache-2.0
- **faer**: MIT
- **libloading**: ISC
- **spade** (`2.15`, 2D Constrained Delaunay Triangulation + Ruppert refinement): MIT OR Apache-2.0
- **robust** (`1.2`, Shewchuk adaptive exact 2D/3D geometric predicates for `spade` & parallel 3D Delaunay/CDT-3D): MIT OR Apache-2.0
- **i_overlay** (`9.5`, pure-Rust exact `i64` polygon boolean union/difference/hole-decomposition engine and its pure-Rust `i_float`/`i_shape`/`i_tree`/`i_key_sort` support crates): MIT OR Apache-2.0

## Optional Extras & Dynamic Runtime Bridges (Installed / Loaded Only on Request)
- **Intel oneMKL** (`mkl`, `[cpu-mkl]`): Intel Simplified Software License (loaded dynamically at runtime via `libloading`/`ctypes`, never statically linked).
- **STRUMPACK** (optional AMD ROCm/HIP sparse direct solver bridge in `crates/helm_core/src/strumpack_bridge.rs`): BSD-3-Clause (loaded dynamically at runtime via `libloading` only when user-installed; zero bundled binaries).
- **OSDI v0.3 / v0.4 compact-model shared libraries** (`crates/helm_core/src/osdi_ffi.rs`): Clean-room Apache-2.0 `#[repr(C)]` dynamic ABI loader (`libloading`) with zero copied SemiMod/OpenVAF source code and zero bundled third-party `.osdi` binaries.
- **nvmath-python** (`[gpu]`): Apache-2.0 (interfaces with NVIDIA cuDSS binary runtime under NVIDIA terms).
- **rfauto-contract** (`[contract]` / `[dev]`): Apache-2.0.

Zero GPL/AGPL libraries are imported or linked in `rfauto-helm`.
