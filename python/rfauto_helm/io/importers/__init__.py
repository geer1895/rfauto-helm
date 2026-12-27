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
    write_gdsii_hierarchical,
    write_gdsii_polygons,
    write_gdsii_rectangles,
    write_oasis_subset,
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

__all__ = [
    "apply_kicad_layout_patch",
    "import_dxf_to_layout_ir",
    "import_gdsii_to_layout_ir",
    "import_gerber_cam_job_to_layout_ir",
    "import_ipc2581_to_layout_ir",
    "import_kicad_pcb_to_layout_ir",
    "import_oasis_to_layout_ir",
    "load_any_layout_or_cam_to_ir",
    "parse_excellon_drill_file",
    "parse_gerber_rs274x_layer",
    "parse_kicad_sexpr",
    "verify_cam_layout_equivalence",
    "write_gdsii_hierarchical",
    "write_gdsii_polygons",
    "write_gdsii_rectangles",
    "write_oasis_subset",
]
