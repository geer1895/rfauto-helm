"""Modular pure-stdlib CAD/CAM layout importers package."""

from __future__ import annotations

from rfauto_helm.io.importers.cam_equiv import (
    load_any_layout_or_cam_to_ir,
    verify_cam_layout_equivalence,
)
from rfauto_helm.io.importers.dxf import (
    import_dxf_to_layout_ir,
)
from rfauto_helm.io.importers.gds_oasis import (
    import_gdsii_to_layout_ir,
    import_oasis_to_layout_ir,
)
from rfauto_helm.io.importers.gerber import (
    import_gerber_cam_job_to_layout_ir,
    parse_excellon_drill_file,
    parse_gerber_rs274x_layer,
)
from rfauto_helm.io.importers.ipc2581 import (
    import_ipc2581_to_layout_ir,
)
from rfauto_helm.io.importers.kicad import (
    apply_kicad_layout_patch,
    import_kicad_pcb_to_layout_ir,
    parse_kicad_sexpr,
)
from rfauto_helm.io.importers.registry import (
    IMPORTER_ENTRY_POINT_GROUP,
    ImporterSpec,
    LayoutImporterRegistry,
    importer_registry,
)

__all__ = [
    "IMPORTER_ENTRY_POINT_GROUP",
    "ImporterSpec",
    "LayoutImporterRegistry",
    "apply_kicad_layout_patch",
    "import_dxf_to_layout_ir",
    "import_gdsii_to_layout_ir",
    "import_gerber_cam_job_to_layout_ir",
    "import_ipc2581_to_layout_ir",
    "import_kicad_pcb_to_layout_ir",
    "import_oasis_to_layout_ir",
    "importer_registry",
    "load_any_layout_or_cam_to_ir",
    "parse_excellon_drill_file",
    "parse_gerber_rs274x_layer",
    "parse_kicad_sexpr",
    "verify_cam_layout_equivalence",
]
