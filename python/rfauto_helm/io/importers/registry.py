"""Lazy `entry_points`-backed CAD/CAM/Mesh layout importer registry (`rfauto_helm.importers`)."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMPORTER_ENTRY_POINT_GROUP = "rfauto_helm.importers"


@dataclass(slots=True, frozen=True)
class ImporterSpec:
    """Metadata and lazy loader specification for a layout/mesh importer plugin."""

    name: str
    extensions: tuple[str, ...]
    loader: Callable[..., Any]
    description: str = ""
    is_dir_capable: bool = False
    source: str = "builtin"


def _lazy_loader(module_path: str, func_name: str) -> Callable[..., Any]:
    def _invoke(*args: Any, **kwargs: Any) -> Any:
        mod = importlib.import_module(module_path)
        fn = getattr(mod, func_name)
        return fn(*args, **kwargs)

    return _invoke


class LayoutImporterRegistry:
    """Lazy registry for CAD/CAM/mesh importers with `entry_points` discovery."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._specs: dict[str, ImporterSpec] = {}
        self._ep_discovered: bool = False
        if load_builtins:
            self._register_builtins()

    def _register_builtins(self) -> None:
        builtins = (
            ImporterSpec(
                name="kicad",
                extensions=(".kicad_pcb",),
                loader=_lazy_loader(
                    "rfauto_helm.io.importers.kicad", "import_kicad_pcb_to_layout_ir"
                ),
                description="Clean-room KiCad S-expression PCB importer (.kicad_pcb).",
            ),
            ImporterSpec(
                name="ipc2581",
                extensions=(".xml", ".cvg"),
                loader=_lazy_loader(
                    "rfauto_helm.io.importers.ipc2581", "import_ipc2581_to_layout_ir"
                ),
                description="Clean-room IPC-2581 Rev B/C XML importer (.xml/.cvg).",
            ),
            ImporterSpec(
                name="gerber",
                extensions=(".gbr", ".gtl", ".gbl", ".g1", ".g2", ".drl", ".xln"),
                loader=_lazy_loader(
                    "rfauto_helm.io.importers.gerber", "import_gerber_cam_job_to_layout_ir"
                ),
                description="Clean-room Gerber RS-274X/X2 + Excellon CAM directory importer.",
                is_dir_capable=True,
            ),
            ImporterSpec(
                name="dxf",
                extensions=(".dxf",),
                loader=_lazy_loader("rfauto_helm.io.importers.dxf", "import_dxf_to_layout_ir"),
                description="Clean-room AutoCAD DXF planar RF layer importer (.dxf).",
            ),
            ImporterSpec(
                name="gdsii",
                extensions=(".gds", ".gds2"),
                loader=_lazy_loader(
                    "rfauto_helm.io.importers.gds_oasis", "import_gdsii_to_layout_ir"
                ),
                description="Clean-room binary GDSII stream importer (.gds/.gds2).",
            ),
            ImporterSpec(
                name="oasis",
                extensions=(".oas", ".oasis"),
                loader=_lazy_loader(
                    "rfauto_helm.io.importers.gds_oasis", "import_oasis_to_layout_ir"
                ),
                description="Clean-room ISO/IEC 25434 OASIS importer (.oas/.oasis).",
            ),
            ImporterSpec(
                name="gmsh",
                extensions=(".msh",),
                loader=_lazy_loader("rfauto_helm.fem.mesh_solver_3d", "read_tagged_gmsh_msh"),
                description="External tagged Gmsh v4.1 ASCII tetrahedral mesh reader (.msh).",
            ),
        )
        for spec in builtins:
            self._specs[spec.name] = spec

    def register(self, spec: ImporterSpec, *, replace: bool = True) -> None:
        if not replace and spec.name in self._specs:
            return
        self._specs[spec.name] = spec

    def discover_entry_points(
        self,
        group: str = IMPORTER_ENTRY_POINT_GROUP,
        *,
        force: bool = False,
    ) -> list[str]:
        """Discover and register layout/mesh importers from `importlib.metadata.entry_points`."""
        if self._ep_discovered and not force:
            return []
        self._ep_discovered = True
        discovered: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_name = str(ep.name)
            if ep_name in self._specs and self._specs[ep_name].source == "builtin":
                discovered.append(ep_name)
                continue

            def _make_loader(entry_point: Any) -> Callable[..., Any]:
                def _call(*args: Any, **kwargs: Any) -> Any:
                    fn = entry_point.load()
                    return fn(*args, **kwargs)

                return _call

            self._specs[ep_name] = ImporterSpec(
                name=ep_name,
                extensions=(),
                loader=_make_loader(ep),
                description=f"Entry-point importer discovered from {group}:{ep_name}.",
                source=f"entry_point:{group}",
            )
            discovered.append(ep_name)
        return sorted(discovered)

    def get(self, name: str) -> ImporterSpec:
        self.discover_entry_points()
        if name not in self._specs:
            raise KeyError(f"Unknown importer: {name!r}")
        return self._specs[name]

    def list_importers(self) -> list[str]:
        self.discover_entry_points()
        return sorted(self._specs)

    def describe_all(self) -> list[dict[str, Any]]:
        self.discover_entry_points()
        return [
            {
                "name": s.name,
                "extensions": list(s.extensions),
                "is_dir_capable": s.is_dir_capable,
                "description": s.description,
                "source": s.source,
            }
            for s in (self._specs[k] for k in sorted(self._specs))
        ]

    def resolve_for_path(self, path: str | Path) -> ImporterSpec:
        """Resolve an importer matching `path` (file extension or CAM directory)."""
        self.discover_entry_points()
        p = Path(path)
        if p.is_dir() and "gerber" in self._specs:
            return self._specs["gerber"]
        ext = p.suffix.lower()
        for spec in self._specs.values():
            if ext in spec.extensions:
                return spec
        raise ValueError(f"No registered layout/mesh importer matches path: {path!r}")


importer_registry = LayoutImporterRegistry()

__all__ = [
    "IMPORTER_ENTRY_POINT_GROUP",
    "ImporterSpec",
    "LayoutImporterRegistry",
    "importer_registry",
]
