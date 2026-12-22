"""Out-of-process reproducible Gmsh `.msh` v4.1 generator (deterministic 2D `NumThreads=1`)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def run_gmsh_out_of_process(
    geo_path: str | Path,
    msh_path: str | Path,
    *,
    dim: int = 3,
    gmsh_bin: str = "gmsh",
    timeout_s: float = 120.0,
) -> Path:
    """Invoke Gmsh out-of-process to produce an ASCII v4.1 `.msh` file."""
    if dim not in (2, 3):
        raise ValueError(f"Expected dim in (2, 3), got {dim}")
    exe = shutil.which(gmsh_bin)
    if exe is None:
        raise FileNotFoundError(
            f"Gmsh executable {gmsh_bin!r} not found on PATH. Install Gmsh CLI to generate meshes."
        )
    geo = Path(geo_path)
    msh = Path(msh_path)
    msh.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        exe,
        str(geo),
        f"-{dim}",
        "-format",
        "msh41",
        "-setnumber",
        "Mesh.Binary",
        "0",
        "-setnumber",
        "General.NumThreads",
        "1" if dim == 2 else "0",
        "-o",
        str(msh),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
    return msh


__all__ = ["run_gmsh_out_of_process"]
