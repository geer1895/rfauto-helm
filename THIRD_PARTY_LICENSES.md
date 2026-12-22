# Third-Party Licenses

`rfauto-helm` itself is licensed under **Apache-2.0**.

## Core Runtime Dependencies
- **NumPy** (`numpy`): BSD-3-Clause
- **SciPy** (`scipy`): BSD-3-Clause

## Rust Crate Dependencies (`crates/helm_core`)
- **pyo3** / **rust-numpy**: MIT / Apache-2.0
- **rayon**: MIT / Apache-2.0
- **num-complex**: MIT / Apache-2.0
- **faer**: MIT
- **libloading**: ISC
- **spade** (`2.15`, 2D Constrained Delaunay Triangulation + Ruppert refinement): MIT OR Apache-2.0
- **robust** (Shewchuk adaptive exact geometric predicates, transitive dep of `spade`): MIT OR Apache-2.0

## Optional Extras (Installed Only on Request)
- **Intel oneMKL** (`mkl`, `[cpu-mkl]`): Intel Simplified Software License (loaded dynamically at runtime via `ctypes`, never statically linked).
- **NVIDIA Warp** (`warp-lang`, `[gpu]`): Apache-2.0.
- **nvmath-python** (`[gpu]`): Apache-2.0 (interfaces with NVIDIA cuDSS binary runtime under NVIDIA terms).
- **h5py** (`[io]`): BSD-3-Clause.
- **rfauto-contract** (`[contract]` / `[dev]`): Apache-2.0.

Zero GPL/AGPL libraries are imported or linked in `rfauto-helm`.
