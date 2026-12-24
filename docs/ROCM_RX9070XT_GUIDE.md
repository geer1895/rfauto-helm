# AMD Radeon RX 9070 XT (`gfx1201`) + STRUMPACK / ROCm Guide

`rfauto-helm v2.0.0` includes a clean-room Apache-2.0 dynamic `libloading` C-API bridge
(`crates/helm_core/src/strumpack_bridge.rs`) targeting BSD-3 **STRUMPACK** with ROCm-HIP
acceleration on **AMD Radeon RX 9070 XT (`RDNA 4 / gfx1201`, 16 GB VRAM)**.

> **Honest Status Notice**: This bridge has zero compile-time ROCm/HIP/MPI dependency and
> performs **zero CPU-as-GPU faking**. On hosts without `libstrumpack`, `probe_strumpack_rocm()`
> and `list_sparse_direct_backends_rs()` strictly report `available: false, interface_only: true`
> and `solve_strumpack_rocm_csc_rs` raises `RuntimeError`.

---

## 1. Why `complex64` BLR + Outer `complex128` GMRES-IR for RX 9070 XT

AMD RDNA 4 (`gfx1201`) provides high `FP32` matrix/vector throughput alongside a `16 GB`
VRAM envelope, whereas native `FP64` throughput is substantially lower than `FP32`.
To preserve full `FP64` electromagnetic accuracy (`rel_backward_error_inf < 1e-10`) inside
`16 GB` VRAM:

1. **Symmetric `l_inf` Ruiz equilibration** (`D A D`) is applied in `complex128` on the CPU;
2. **STRUMPACK** is initialized via the non-MPI C API with
   `STRUMPACK_FLOATCOMPLEX` (`c32`) and `STRUMPACK_BLR` (Block Low-Rank compression,
   default `rel_tol = 1e-4`), cutting frontal-matrix VRAM by **3x-6x** relative to dense
   `complex128` multifrontal LU;
3. **Outer `complex128` Iterative Refinement** executes residual evaluation `r = b - A x`
   strictly in FP64 (Iron Rule 5) until `||r||_inf / ||b||_inf <= 1e-10`.

---

## 2. Linux Kernel & ROCm Stability Note (`gfx1201`)

On Linux kernels with early RDNA 4 (`gfx1201`) ROCm compute support, if long-running sparse
BLR factorizations encounter GPU page-fault / compute wave save-restore hangs, add the kernel
boot parameter:

```text
amdgpu.cwsr_enable=0
```

in `/etc/default/grub` (`GRUB_CMDLINE_LINUX_DEFAULT`) and regenerate GRUB (`update-grub` /
`grub2-mkconfig`) before running large 3D sweeps. Verify ROCm 6.4+ sees `gfx1201` via:

```bash
rocminfo | grep -E "Name:|gfx1201"
```

---

## 3. Building BSD-3 `libstrumpack.so` for `gfx1201` (Non-MPI, Shared Library)

```bash
git clone https://github.com/pghysels/STRUMPACK.git
cd STRUMPACK && mkdir build_gfx1201 && cd build_gfx1201

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DSTRUMPACK_USE_MPI=OFF \
  -DSTRUMPACK_USE_OPENMP=ON \
  -DSTRUMPACK_USE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_CXX_COMPILER=hipcc \
  -DTPL_ENABLE_METIS=ON \
  -DCMAKE_INSTALL_PREFIX="$HOME/opt/strumpack-gfx1201"

cmake --build . -j"$(nproc)"
cmake --install .
```

Export the shared library path (no recompilation of `rfauto-helm` is required):

```bash
export RFAUTO_HELM_STRUMPACK_LIB="$HOME/opt/strumpack-gfx1201/lib/libstrumpack.so"
```

---

## 4. One-Command Hardware Verification

Copy `scripts/verify_rx9070xt_strumpack.py` to your RX 9070 XT host (or run from a source
checkout of `rfauto-helm`):

```bash
python scripts/verify_rx9070xt_strumpack.py --grid-n 24 --blr-tol 1e-4 --out-json rx9070xt_report.json
```

Expected passing JSON criteria on hardware:
- `strumpack_probe.available == true` and `strumpack_probe.interface_only == false`
- `benchmark.strumpack_rel_backward_err <= 1e-10`
- `benchmark.solution_rel_diff_vs_cpu <= 1e-8`
- `benchmark.passed == true`
