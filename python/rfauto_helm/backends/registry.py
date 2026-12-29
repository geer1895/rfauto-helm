"""Lazy `entry_points`-backed sparse linear solver backend registry (`rfauto_helm.backends`).

Zero eager imports of GPU/MKL/optional heavy modules on import.
Supports runtime extension via `[project.entry-points."rfauto_helm.backends"]`.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rfauto_helm.backends.base import LinearBackend

BACKEND_ENTRY_POINT_GROUP = "rfauto_helm.backends"


@dataclass(slots=True, frozen=True)
class BackendSpec:
    """Metadata and lazy loader specification for a linear solver backend."""

    name: str
    factory: Callable[[], LinearBackend]
    is_available: Callable[[], bool]
    priority: int = 100
    description: str = ""
    honest_probe_only: bool = False
    source: str = "builtin"


def _make_lazy_class_loader(module_path: str, class_name: str) -> Callable[[], type[Any]]:
    def _load() -> type[Any]:
        mod = importlib.import_module(module_path)
        return getattr(mod, class_name)

    return _load


def _lazy_factory(module_path: str, class_name: str, **kwargs: Any) -> Callable[[], LinearBackend]:
    loader = _make_lazy_class_loader(module_path, class_name)

    def _build() -> LinearBackend:
        cls = loader()
        return cls(**kwargs)

    return _build


def _lazy_probe(module_path: str, class_name: str) -> Callable[[], bool]:
    loader = _make_lazy_class_loader(module_path, class_name)

    def _check() -> bool:
        try:
            cls = loader()
            fn = getattr(cls, "is_available", None)
            return bool(fn()) if callable(fn) else True
        except Exception:  # noqa: BLE001
            return False

    return _check


# Top-level lazy entry-point factories (zero eager heavy imports at module import time)
def create_cudss_backend() -> LinearBackend:
    """Lazy factory for optional NVIDIA cuDSS backend."""
    return _lazy_factory("rfauto_helm.backends.cudss_backend", "CuDSSBackend")()


def create_rocm_backend() -> LinearBackend:
    """Lazy factory for honest AMD ROCm hardware probe backend."""
    return _lazy_factory("rfauto_helm.backends.rocm_backend", "ROCmBackend")()


def create_strumpack_rocm_backend() -> LinearBackend:
    """Lazy factory for honest dynamic-FFI BSD-3 STRUMPACK ROCm/HIP backend."""
    return _lazy_factory("rfauto_helm.backends.strumpack_backend", "StrumpackROCmBackend")()


def create_mkl_pardiso_backend() -> LinearBackend:
    """Lazy factory for Intel oneMKL PARDISO backend."""
    return _lazy_factory("rfauto_helm.backends.mkl_pardiso_backend", "MKLPardisoBackend")()


def create_mkl_pardiso_64_backend() -> LinearBackend:
    """Lazy factory for 64-bit Intel oneMKL PARDISO backend (Rust dynamic bridge)."""
    return _lazy_factory("rfauto_helm.backends.mkl_pardiso_backend", "MKLPardiso64Backend")()


def create_mkl_pardiso_64_ooc_backend() -> LinearBackend:
    """Lazy factory for out-of-core 64-bit Intel oneMKL PARDISO backend."""
    return _lazy_factory(
        "rfauto_helm.backends.mkl_pardiso_backend", "MKLPardiso64Backend", ooc_mode=2
    )()


def create_faer_sparse_backend() -> LinearBackend:
    """Lazy factory for pure-Rust MIT `faer` sparse LU backend."""
    return _lazy_factory("rfauto_helm.backends.faer_sparse_backend", "FaerSparseBackend")()


def create_scipy_backend() -> LinearBackend:
    """Lazy factory for portable SciPy SuperLU fallback backend."""
    return _lazy_factory("rfauto_helm.backends.scipy_fallback", "SciPyFallbackBackend")()


class BackendRegistry:
    """Lazy, priority-ordered sparse backend registry with `entry_points` discovery."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._specs: dict[str, BackendSpec] = {}
        self._ep_discovered: bool = False
        self._ep_errors: list[dict[str, str]] = []
        if load_builtins:
            self._register_builtins()

    @property
    def discovery_errors(self) -> list[dict[str, str]]:
        """Return diagnostics for any `rfauto_helm.backends` entry points that failed to probe."""
        return list(self._ep_errors)

    def _register_builtins(self) -> None:
        builtins = (
            BackendSpec(
                name="cudss",
                factory=create_cudss_backend,
                is_available=_lazy_probe("rfauto_helm.backends.cudss_backend", "CuDSSBackend"),
                priority=10,
                description="Optional NVIDIA cuDSS direct sparse solver (requires CUDA + nvmath).",
            ),
            BackendSpec(
                name="rocm",
                factory=create_rocm_backend,
                is_available=_lazy_probe("rfauto_helm.backends.rocm_backend", "ROCmBackend"),
                priority=20,
                description="Honest AMD ROCm runtime probe (cupy-rocm + rocSOLVER).",
                honest_probe_only=True,
            ),
            BackendSpec(
                name="strumpack_rocm",
                factory=create_strumpack_rocm_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.strumpack_backend", "StrumpackROCmBackend"
                ),
                priority=38,
                description=(
                    "Dynamic libloading bridge for BSD-3 STRUMPACK "
                    "(ROCm-HIP/CPU, default NONE/c128; opt-in BLR/HSS/c64 IR)."
                ),
                honest_probe_only=False,
            ),
            BackendSpec(
                name="mkl_pardiso",
                factory=create_mkl_pardiso_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.mkl_pardiso_backend", "MKLPardisoBackend"
                ),
                priority=30,
                description="Intel oneMKL PARDISO complex-symmetric sparse direct solver.",
            ),
            BackendSpec(
                name="mkl_pardiso_64",
                factory=create_mkl_pardiso_64_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.mkl_pardiso_backend", "MKLPardiso64Backend"
                ),
                priority=35,
                description="64-bit Intel oneMKL PARDISO via dynamic Rust bridge (zero OpenMP).",
            ),
            BackendSpec(
                name="mkl_pardiso_64_ooc",
                factory=create_mkl_pardiso_64_ooc_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.mkl_pardiso_backend", "MKLPardiso64Backend"
                ),
                priority=36,
                description="Out-of-core 64-bit Intel oneMKL PARDISO (ooc_mode=2).",
            ),
            BackendSpec(
                name="faer_sparse",
                factory=create_faer_sparse_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.faer_sparse_backend", "FaerSparseBackend"
                ),
                priority=40,
                description="Pure-Rust MIT faer sparse LU symbolic pool (portable CPU).",
            ),
            BackendSpec(
                name="scipy",
                factory=create_scipy_backend,
                is_available=_lazy_probe(
                    "rfauto_helm.backends.scipy_fallback", "SciPyFallbackBackend"
                ),
                priority=100,
                description="Portable SciPy SuperLU reference fallback backend.",
            ),
        )
        for spec in builtins:
            self._specs[spec.name] = spec

    def register(self, spec: BackendSpec, *, replace: bool = True) -> None:
        if not replace and spec.name in self._specs:
            return
        self._specs[spec.name] = spec

    def discover_entry_points(
        self,
        group: str = BACKEND_ENTRY_POINT_GROUP,
        *,
        force: bool = False,
    ) -> list[str]:
        """Discover and register backends from `importlib.metadata.entry_points`."""
        if self._ep_discovered and not force:
            return []
        self._ep_discovered = True
        if force:
            self._ep_errors.clear()
        discovered: list[str] = []
        eps = importlib.metadata.entry_points(group=group)
        for ep in eps:
            ep_name = str(ep.name)
            if ep_name in self._specs and self._specs[ep_name].source == "builtin":
                discovered.append(ep_name)
                continue

            def _make_ep_factory(entry_point: Any) -> Callable[[], LinearBackend]:
                def _build() -> LinearBackend:
                    loaded = entry_point.load()
                    return loaded() if callable(loaded) else loaded

                return _build

            def _make_ep_probe(
                entry_point: Any,
                *,
                _name: str = ep_name,
                _group: str = group,
            ) -> Callable[[], bool]:
                def _check() -> bool:
                    try:
                        loaded = entry_point.load()
                        probe_fn = getattr(loaded, "is_available", None)
                        if callable(probe_fn):
                            return bool(probe_fn())
                        if isinstance(loaded, type):
                            return True
                        if callable(loaded):
                            # Factory function (mirrors `pyproject.toml` `create_*` pattern):
                            # instantiate safely to inspect `instance.is_available()` if present.
                            inst = loaded()
                            try:
                                inst_probe = getattr(inst, "is_available", None)
                                return bool(inst_probe()) if callable(inst_probe) else True
                            finally:
                                close_fn = getattr(inst, "close", None)
                                if callable(close_fn):
                                    close_fn()
                        return True
                    except Exception as exc:  # noqa: BLE001
                        err_msg = f"{type(exc).__name__}: {exc}"
                        self._ep_errors.append({"name": _name, "group": _group, "error": err_msg})
                        warnings.warn(
                            f"Failed to probe entry point {_group}:{_name!r}: {err_msg}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        return False

                return _check

            self._specs[ep_name] = BackendSpec(
                name=ep_name,
                factory=_make_ep_factory(ep),
                is_available=_make_ep_probe(ep),
                priority=50,
                description=f"Entry-point backend discovered from {group}:{ep_name}.",
                source=f"entry_point:{group}",
            )
            discovered.append(ep_name)
        return sorted(discovered)

    def get(self, name: str) -> BackendSpec:
        self.discover_entry_points()
        if name not in self._specs:
            raise ValueError(f"Unknown backend name: {name!r}")
        return self._specs[name]

    def list_backends(self) -> list[str]:
        self.discover_entry_points()
        return [
            spec.name
            for spec in sorted(self._specs.values(), key=lambda s: (s.priority, s.name))
        ]

    def probe_all(self) -> list[dict[str, Any]]:
        self.discover_entry_points()
        rows: list[dict[str, Any]] = []
        for spec in sorted(self._specs.values(), key=lambda s: (s.priority, s.name)):
            avail = bool(spec.is_available())
            rows.append(
                {
                    "name": spec.name,
                    "available": avail,
                    "priority": spec.priority,
                    "honest_probe_only": spec.honest_probe_only,
                    "description": spec.description,
                    "source": spec.source,
                }
            )
        return rows

    def select(self, name: str = "auto") -> LinearBackend:
        """Select a backend by name or best available automatic priority order."""
        self.discover_entry_points()
        if name == "auto":
            # Auto-select priority: cudss -> strumpack_rocm -> mkl_pardiso -> faer_sparse -> scipy
            for cand in ("cudss", "strumpack_rocm", "mkl_pardiso", "faer_sparse", "scipy"):
                spec = self._specs.get(cand)
                if spec is not None and not spec.honest_probe_only and spec.is_available():
                    return spec.factory()
            for spec in sorted(self._specs.values(), key=lambda s: (s.priority, s.name)):
                if not spec.honest_probe_only and spec.is_available():
                    return spec.factory()
            return create_scipy_backend()

        if name not in self._specs:
            raise ValueError(f"Unknown backend name: {name!r}")
        spec = self._specs[name]
        # Preserve backward-compatible behavior where mkl_pardiso_64(_ooc) constructs directly
        # and raises inside factorize/init if missing, while others check is_available().
        if (
            name not in {"mkl_pardiso_64", "mkl_pardiso_64_ooc", "scipy"}
            and not spec.is_available()
        ):
            raise RuntimeError(
                f"Requested backend {name!r} is not available in this environment."
            )
        return spec.factory()


backend_registry = BackendRegistry()

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRegistry",
    "BackendSpec",
    "backend_registry",
    "create_cudss_backend",
    "create_faer_sparse_backend",
    "create_mkl_pardiso_64_backend",
    "create_mkl_pardiso_64_ooc_backend",
    "create_mkl_pardiso_backend",
    "create_rocm_backend",
    "create_scipy_backend",
    "create_strumpack_rocm_backend",
]
