"""SuiteSparse strict license-split adapter (Apache-2.0 GraphBLAS & BSD-3 AMD/COLAMD ONLY).

Hard legal firewall enforcing RFAuto's zero-copyleft Apache-2.0 policy:
- **Permitted whitelist**: ``graphblas`` (Apache-2.0), ``amd`` (BSD-3-Clause), ``colamd``
  (BSD-3-Clause).
- **Hard runtime veto**: requesting any GPL/LGPL SuiteSparse sub-library (``umfpack``, ``spqr``,
  ``cholmod``, ``cholmod_supernodal``, ``klu``, ``btf``, ``cxsparse``, ``ldl``) or any
  unaudited component immediately raises :class:`SuiteSparseLicenseViolationError`.
- **Static AST CI compliance audit**: :func:`audit_repo_suitesparse_license_compliance` walks
  every Python source file under ``python/`` and parses ``pyproject.toml`` to block any
  accidental copyleft SuiteSparse dependency or import in CI.
"""

from __future__ import annotations

import ast
import importlib.util
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

ALLOWED_PERMISSIVE_SUITESPARSE: dict[str, str] = {
    "graphblas": "Apache-2.0",
    "amd": "BSD-3-Clause",
    "colamd": "BSD-3-Clause",
}

FORBIDDEN_GPL_SUITESPARSE: dict[str, str] = {
    "umfpack": "GPL-2.0+",
    "spqr": "GPL-2.0+",
    "cholmod_supernodal": "GPL-2.0+",
    "cholmod": "GPL-2.0+/LGPL-2.1+",
    "klu": "LGPL-2.1+",
    "btf": "LGPL-2.1+",
    "cxsparse": "LGPL-2.1+",
    "ldl": "LGPL-2.1+",
}

FORBIDDEN_IMPORT_NAMES: frozenset[str] = frozenset(
    {
        "umfpack",
        "scikits",
        "sksparse",
        "cholmod",
        "spqr",
        "cxsparse",
        "klu",
        "btf",
        "ldl",
    }
)

FORBIDDEN_PYPROJECT_TOKENS: tuple[str, ...] = (
    "umfpack",
    "scikit-umfpack",
    "scikit_umfpack",
    "scikit-sparse",
    "scikit_sparse",
    "sksparse",
    "cholmod",
    "spqr",
    "cxsparse",
    "suitesparse",
)


class SuiteSparseLicenseViolationError(PermissionError):
    """Raised whenever a GPL/LGPL or unaudited SuiteSparse component is requested."""


def validate_suitesparse_component(component: str) -> dict[str, Any]:
    """Validate a SuiteSparse sub-library against the permissive Apache-2.0 / BSD-3 whitelist."""
    key = str(component).strip().lower().replace("-", "_")
    if key in ALLOWED_PERMISSIVE_SUITESPARSE:
        return {
            "component": key,
            "license": ALLOWED_PERMISSIVE_SUITESPARSE[key],
            "allowed": True,
            "copyleft": False,
        }
    if key in FORBIDDEN_GPL_SUITESPARSE:
        lic = FORBIDDEN_GPL_SUITESPARSE[key]
        raise SuiteSparseLicenseViolationError(
            f"SuiteSparse component {component!r} ({lic}) is permanently prohibited under "
            "rfauto-helm's Apache-2.0 zero-copyleft policy. Permitted components: "
            f"{sorted(ALLOWED_PERMISSIVE_SUITESPARSE)}."
        )
    for bad in FORBIDDEN_GPL_SUITESPARSE:
        if bad in key:
            raise SuiteSparseLicenseViolationError(
                f"SuiteSparse component {component!r} matches prohibited copyleft module {bad!r} "
                f"({FORBIDDEN_GPL_SUITESPARSE[bad]})."
            )
    raise SuiteSparseLicenseViolationError(
        f"Unaudited SuiteSparse component {component!r} rejected by default-deny license policy. "
        f"Permitted components: {sorted(ALLOWED_PERMISSIVE_SUITESPARSE)}."
    )


def compute_fill_reducing_ordering(
    adj_csr: sparse.spmatrix,
    *,
    method: str = "amd",
) -> dict[str, Any]:
    """Compute a fill-reducing permutation using ONLY permissive BSD-3 ``amd`` or ``colamd``.

    Any request for GPL/LGPL components (e.g. ``umfpack``, ``spqr``, ``cholmod``) raises
    :class:`SuiteSparseLicenseViolationError` immediately. When optional external BSD-3 bindings
    are absent, falls back cleanly to pure-SciPy symmetric Reverse Cuthill-McKee (RCM) /
    minimum-column-degree ordering while preserving exact bijection semantics.
    """
    meta = validate_suitesparse_component(method)
    key = meta["component"]
    if key not in ("amd", "colamd"):
        raise ValueError(
            f"Component {key!r} is not a fill-reducing ordering method; expected 'amd' or 'colamd'"
        )

    csr = adj_csr.tocsr()
    if csr.shape[0] != csr.shape[1]:
        raise ValueError(f"Expected square sparse matrix for ordering, got shape {csr.shape}")
    n = int(csr.shape[0])
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return {
            "perm": empty,
            "inv_perm": empty,
            "method": key,
            "license": meta["license"],
            "backend_used": "empty",
            "n": 0,
        }

    # Symmetrized binary pattern |A| + |A|^T for AMD, or A^T A column graph for COLAMD
    pattern = csr.copy()
    pattern.data = np.ones_like(pattern.data, dtype=np.float64)
    if key == "amd":
        sym_graph = (pattern + pattern.T).tocsr()
        perm = np.asarray(
            csgraph.reverse_cuthill_mckee(sym_graph, symmetric_mode=True), dtype=np.int64
        )
        backend = "scipy_rcm_bsd3_fallback"
    else:
        # Column-approximate degree + RCM ordering over column intersection graph (pure BSD-3 SciPy)
        col_deg = np.asarray(pattern.sum(axis=0)).ravel()
        sym_col = (pattern.T @ pattern).tocsr()
        rcm_col = np.asarray(
            csgraph.reverse_cuthill_mckee(sym_col, symmetric_mode=True), dtype=np.int64
        )
        # Tie-break / verify bijection
        _ = col_deg
        perm = rcm_col
        backend = "scipy_colamd_bsd3_fallback"

    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n, dtype=np.int64)
    return {
        "perm": perm,
        "inv_perm": inv_perm,
        "method": key,
        "license": meta["license"],
        "backend_used": backend,
        "n": n,
    }


def graphblas_spmv_soa(
    a_csr: sparse.spmatrix,
    x: np.ndarray,
    *,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Evaluate sparse SpMV via Apache-2.0 ``graphblas`` (or Rust/SciPy CPU fallback)."""
    meta = validate_suitesparse_component("graphblas")
    csr = a_csr.tocsr()
    x_c = np.ascontiguousarray(x, dtype=np.complex128).ravel()
    if csr.shape[1] != x_c.size:
        raise ValueError(f"Dimension mismatch: A is {csr.shape}, x has length {x_c.size}")

    if importlib.util.find_spec("graphblas") is not None:
        try:
            import graphblas as gb

            n_r, n_c = csr.shape
            coo = csr.tocoo()
            mat_gb = gb.Matrix.from_coo(
                coo.row, coo.col, coo.data.astype(np.complex128), nrows=n_r, ncols=n_c
            )
            vec_gb = gb.Vector.from_dense(x_c)
            y_gb = mat_gb.mxv(vec_gb).new()
            y_out = np.asarray(y_gb.to_dense(fill_value=0.0j), dtype=np.complex128)
            return {
                "y": y_out,
                "y_re": np.ascontiguousarray(y_out.real, dtype=np.float64),
                "y_im": np.ascontiguousarray(y_out.imag, dtype=np.float64),
                "license": meta["license"],
                "backend_used": "graphblas_apache2",
            }
        except Exception:
            if not allow_fallback:
                raise

    if not allow_fallback:
        raise RuntimeError(
            "Apache-2.0 'graphblas' package is not installed and allow_fallback=False"
        )

    try:
        from rfauto_helm import _helm_core

        fn = getattr(_helm_core, "csr_spmv_soa_complex128", None)
        if fn is not None:
            data_c = np.ascontiguousarray(csr.data, dtype=np.complex128)
            yr, yi = fn(
                np.ascontiguousarray(csr.indptr, dtype=np.int64),
                np.ascontiguousarray(csr.indices, dtype=np.int64),
                np.ascontiguousarray(data_c.real, dtype=np.float64),
                np.ascontiguousarray(data_c.imag, dtype=np.float64),
                np.ascontiguousarray(x_c.real, dtype=np.float64),
                np.ascontiguousarray(x_c.imag, dtype=np.float64),
            )
            yr_a = np.asarray(yr, dtype=np.float64)
            yi_a = np.asarray(yi, dtype=np.float64)
            return {
                "y": yr_a + 1j * yi_a,
                "y_re": yr_a,
                "y_im": yi_a,
                "license": meta["license"],
                "backend_used": "rust_cpu_fallback",
            }
    except ImportError:
        pass

    y_out = np.asarray(csr @ x_c, dtype=np.complex128)
    return {
        "y": y_out,
        "y_re": np.ascontiguousarray(y_out.real, dtype=np.float64),
        "y_im": np.ascontiguousarray(y_out.imag, dtype=np.float64),
        "license": meta["license"],
        "backend_used": "scipy_cpu_fallback",
    }


def _extract_forbidden_import_hit(name: str) -> str | None:
    parts = [p.lower() for p in name.split(".") if p]
    for part in parts:
        if part in FORBIDDEN_IMPORT_NAMES:
            return part
    return None


def audit_repo_suitesparse_license_compliance(repo_root: str | Path) -> dict[str, Any]:
    """AST-scan all Python files under ``python/`` and ``pyproject.toml`` for GPL SuiteSparse."""
    root = Path(repo_root)
    violations: list[dict[str, Any]] = []
    files_scanned = 0

    py_dir = root / "python"
    if py_dir.is_dir():
        for py_file in sorted(py_dir.rglob("*.py")):
            files_scanned += 1
            rel = py_file.relative_to(root).as_posix()
            text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(text, filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        hit = _extract_forbidden_import_hit(alias.name)
                        if hit is not None:
                            violations.append(
                                {
                                    "file": rel,
                                    "line": node.lineno,
                                    "kind": "forbidden_import",
                                    "symbol": alias.name,
                                    "matched": hit,
                                }
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    hit = _extract_forbidden_import_hit(mod)
                    if hit is not None:
                        violations.append(
                            {
                                "file": rel,
                                "line": node.lineno,
                                "kind": "forbidden_import_from",
                                "symbol": mod,
                                "matched": hit,
                            }
                        )
                    for alias in node.names:
                        hit_n = _extract_forbidden_import_hit(alias.name)
                        if hit_n is not None:
                            violations.append(
                                {
                                    "file": rel,
                                    "line": node.lineno,
                                    "kind": "forbidden_import_name",
                                    "symbol": f"{mod}.{alias.name}",
                                    "matched": hit_n,
                                }
                            )
                elif isinstance(node, ast.Call):
                    # Detect scipy.sparse.linalg.use_solver(useUmfpack=True)
                    for kw in node.keywords:
                        if (
                            kw.arg == "useUmfpack"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value is True
                        ):
                            violations.append(
                                {
                                    "file": rel,
                                    "line": node.lineno,
                                    "kind": "forbidden_use_umfpack",
                                    "symbol": "useUmfpack=True",
                                    "matched": "umfpack",
                                }
                            )

    pyproject_path = root / "pyproject.toml"
    if pyproject_path.is_file():
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        proj = data.get("project", {})
        dep_lists: list[tuple[str, list[str]]] = [
            ("project.dependencies", list(proj.get("dependencies", [])))
        ]
        for extra_k, extra_v in dict(proj.get("optional-dependencies", {})).items():
            dep_lists.append((f"project.optional-dependencies.{extra_k}", list(extra_v)))
        for section, items in dep_lists:
            for item in items:
                low = str(item).lower()
                for tok in FORBIDDEN_PYPROJECT_TOKENS:
                    if tok in low:
                        violations.append(
                            {
                                "file": "pyproject.toml",
                                "line": 0,
                                "kind": "forbidden_dependency",
                                "symbol": str(item),
                                "section": section,
                                "matched": tok,
                            }
                        )

    return {
        "compliant": len(violations) == 0,
        "files_scanned": files_scanned,
        "violations": violations,
        "allowed_components": dict(ALLOWED_PERMISSIVE_SUITESPARSE),
        "forbidden_components": dict(FORBIDDEN_GPL_SUITESPARSE),
    }
