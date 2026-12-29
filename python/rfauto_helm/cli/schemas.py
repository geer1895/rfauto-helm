"""Machine-readable JSON Schema exporters for CLI `--spec` files (`schema`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from rfauto_helm import __version__


def _build_cli_spec_schemas() -> dict[str, dict[str, Any]]:
    """Build exact Draft 2020-12 JSON Schemas and minimal runnable examples for CLI `--spec`."""
    schema_uri = "https://json-schema.org/draft/2020-12/schema"
    board_example: dict[str, Any] = {
        "case": "microstrip_50ohm",
        "board_width_m": 0.006,
        "trace_width_m": 0.0011,
        "sub_height_m": 0.000508,
        "air_height_m": 0.0025,
        "length_m": 0.008,
        "eps_r": 3.48,
        "tan_delta": 0.0037,
        "copper_thickness_m": 1.8e-05,
        "sigma_s_per_m": 58000000.0,
    }
    board_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-board --spec",
        "description": (
            "JSON specification overrides consumed by `rfauto-helm solve-board --spec` "
            "and `rfauto_helm.fem.prism_board_solver.run_board_case`."
        ),
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "case": {
                "type": "string",
                "enum": [
                    "microstrip_50ohm",
                    "stripline_50ohm",
                    "coupled_filter",
                    "waveguide_prism",
                    "cpwg_50ohm",
                    "diff_microstrip_100ohm",
                ],
                "default": "microstrip_50ohm",
            },
            "board_width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "trace_width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "signal_ground_gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "coupling_gap_m": {"type": "number", "exclusiveMinimum": 0.0},
            "sub_height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "air_height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "width_m": {"type": "number", "exclusiveMinimum": 0.0},
            "height_m": {"type": "number", "exclusiveMinimum": 0.0},
            "b_ground_spacing_m": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": (
                    "Ground-to-ground spacing b (m) for stripline_50ohm (alias of height_m)."
                ),
            },
            "z0_ohms": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 50.0,
                "description": (
                    "Default S-parameter reference impedance Z0 (Ohm) via Kurokawa renorm."
                ),
            },
            "port_z0_ohm": {
                "oneOf": [
                    {"type": "number", "exclusiveMinimum": 0.0},
                    {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                    },
                ],
                "description": "Scalar or per-port target reference impedance(s) Z0 (Ohm).",
            },
            "a_m": {"type": "number", "exclusiveMinimum": 0.0},
            "b_m": {"type": "number", "exclusiveMinimum": 0.0},
            "length_m": {"type": "number", "exclusiveMinimum": 0.0},
            "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
            "tan_delta": {"type": "number", "minimum": 0.0},
            "copper_thickness_m": {"type": "number", "minimum": 0.0},
            "sigma_s_per_m": {"type": "number", "exclusiveMinimum": 0.0},
            "use_gstc_copper": {"type": "boolean"},
            "rough_top_area_ratio": {"type": "number", "minimum": 0.0},
            "rough_bot_area_ratio": {"type": "number", "minimum": 0.0},
            "pml_sigma_z": {"type": "number", "minimum": 0.0},
            "pml_thickness_m": {"type": "number", "minimum": 0.0},
            "eps_snap_m": {"type": "number", "minimum": 0.0},
            "use_snap_cdt": {"type": "boolean"},
            "use_voronoi_lfs": {"type": "boolean"},
            "lfs_scale": {"type": "number", "exclusiveMinimum": 0.0},
            "nx": {"type": "integer", "minimum": 2},
            "ny": {"type": "integer", "minimum": 2},
            "p_z": {"type": "integer", "enum": [1, 2]},
            "layout_file": {
                "type": "string",
                "description": (
                    "Optional .kicad_pcb / .xml (IPC-2581) / Gerber CAM dir|.zip|.gbr / "
                    ".dxf / .gds / .oas board layout cleaned via i_overlay."
                ),
            },
            "max_2d_tris": {"type": "integer", "minimum": 64, "default": 2400},
            "clean_boolean": {"type": "boolean", "default": True},
            "simplify_tol_m": {"type": "number", "minimum": 0.0, "default": 0.0},
            "use_edge_grading": {"type": "boolean", "default": True},
            "edge_h_m": {"type": "number", "exclusiveMinimum": 0.0},
            "ny_edge_graded": {"type": "integer", "minimum": 2},
            "stackup": {"type": "object"},
            "dispersive": {
                "type": "object",
                "description": (
                    "Optional causal dispersive dielectric model (Debye or Djordjevic-Sarkar) "
                    "for microstrip_50ohm, stripline_50ohm, or waveguide_prism."
                ),
            },
            "layer_y_map": {
                "type": "object",
                "description": (
                    "Optional map from copper layer name or GDS/OAS layer number to "
                    "elevation y (m) when using --layout-file."
                ),
            },
            "layers": {
                "type": "array",
                "description": (
                    "Optional explicit stackup layer specifications for --layout-file."
                ),
            },
            "margin_x_m": {"type": "number", "minimum": 0.0},
            "smd_bindings": {
                "type": "object",
                "description": (
                    "Optional map of SMD refdes -> vendor .s2p path or tunable R/L/C spec "
                    "for millisecond N-port Schur complement cascading."
                ),
            },
        },
        "x-allowed-keys-by-case": {
            "microstrip_50ohm": [
                "board_width_m",
                "trace_width_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "rough_top_area_ratio",
                "rough_bot_area_ratio",
                "pml_sigma_z",
                "pml_thickness_m",
                "eps_snap_m",
                "use_snap_cdt",
                "use_voronoi_lfs",
                "lfs_scale",
                "use_edge_grading",
                "edge_h_m",
                "ny_edge_graded",
                "dispersive",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "stripline_50ohm": [
                "width_m",
                "board_width_m",
                "trace_width_m",
                "height_m",
                "b_ground_spacing_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "dispersive",
                "nx",
                "ny",
                "copper_thickness_m",
                "sigma_s_per_m",
                "use_gstc_copper",
                "rough_top_area_ratio",
                "rough_bot_area_ratio",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "coupled_filter": [
                "board_width_m",
                "trace_width_m",
                "coupling_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "waveguide_prism": [
                "a_m",
                "b_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "dispersive",
                "nx",
                "ny",
                "p_z",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "cpwg_50ohm": [
                "board_width_m",
                "trace_width_m",
                "gap_m",
                "signal_ground_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "z0_ohms",
                "port_z0_ohm",
            ],
            "diff_microstrip_100ohm": [
                "board_width_m",
                "trace_width_m",
                "gap_m",
                "coupling_gap_m",
                "sub_height_m",
                "air_height_m",
                "length_m",
                "eps_r",
                "tan_delta",
                "copper_thickness_m",
                "sigma_s_per_m",
                "z0_ohms",
                "port_z0_ohm",
            ],
        },
    }

    hb_example: dict[str, Any] = {
        "name": "diode_2p4ghz_min",
        "device_kind": "shockley_diode",
        "f0_hz": 2400000000.0,
        "n_harmonics": 3,
        "pin_dbm": 0.0,
        "z0_ohm": 50.0,
        "v_bias_dc": 0.35,
        "r_series": [4.0],
        "y_em_re": [[[0.02]], [[0.02]], [[0.02]], [[0.02]]],
        "y_em_im": [[[0.0]], [[0.0]], [[0.0]], [[0.0]]],
    }
    mat_3d_schema: dict[str, Any] = {
        "type": "array",
        "description": "3D array of shape [K, P, P] with K = n_harmonics + 1 (k=0 DC mandatory).",
        "items": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
    }
    hb_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-hb --spec",
        "description": (
            "JSON specification consumed by `rfauto-helm solve-hb --spec` and "
            "`rfauto_helm.solver.piecewise_hb.run_hb_case`. Supports built-in EM-coupled cases "
            "or direct custom `y_em_re`/`s_em_re` harmonic network matrices."
        ),
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "case": {
                "type": "string",
                "enum": [
                    "diode_mixer_match",
                    "hemt_pa_match",
                    "doherty_pa_match",
                    "balanced_pa_match",
                ],
                "description": "Built-in PrismBoardModel case when y_em_re/s_em_re are omitted.",
            },
            "devices": {
                "type": "array",
                "description": "Optional multi-device list for multi-device HB specifications.",
            },
            "autonomous": {
                "type": "boolean",
                "default": False,
                "description": (
                    "CLI flag alias (--autonomous): autonomous oscillator HB + stability audit."
                ),
            },
            "xparam_out": {
                "type": "string",
                "description": "CLI flag alias (--xparam-out): PHD / X-parameter export path.",
            },
            "ndf_out": {
                "type": "string",
                "description": (
                    "CLI flag alias (--ndf-out): Platzker NDF loop-stability export path."
                ),
            },
            "hb_noise_out": {
                "type": "string",
                "description": "CLI flag alias (--hb-noise-out): conversion-matrix noise export.",
            },
            "r_s": {
                "type": "number",
                "minimum": 0.0,
                "description": "Optional series resistance (Ohm).",
            },
            "r_dc_feed": {
                "type": "number",
                "minimum": 0.0,
                "description": "Optional DC feed resistance (Ohm).",
            },
            "device_kind": {
                "type": "string",
                "enum": ["shockley_diode", "angelov_hemt", "osdi"],
                "default": "angelov_hemt",
                "description": (
                    "Built-in analytical model (1-port diode or 2-port HEMT) or dynamic "
                    "OSDI v0.3/v0.4 compact model (`osdi` with `osdi_lib`)."
                ),
            },
            "osdi_lib": {
                "type": "string",
                "description": (
                    "Path to compiled OSDI v0.3/v0.4 shared library (.osdi/.dll/.so/.dylib)."
                ),
            },
            "osdi_model": {
                "type": "string",
                "description": "Optional model name inside multi-descriptor OSDI library.",
            },
            "osdi_port_terminals": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "description": "Mapping from HB external port index to OSDI terminal index.",
            },
            "osdi_grounded_terminals": {
                "type": "array",
                "items": {"type": "integer", "minimum": 0},
                "description": (
                    "OSDI terminal indices tied to ground (omit thermal node for self-heating)."
                ),
            },
            "osdi_temp_k": {"type": "number", "exclusiveMinimum": 0.0, "default": 300.15},
            "osdi_self_heating": {"type": "boolean", "default": False},
            "rth_k_per_w": {
                "type": "number",
                "minimum": 0.0,
                "description": (
                    "Compact electro-thermal resistance Rth (K/W) coupled to thermal node t."
                ),
            },
            "t_amb_c": {
                "type": "number",
                "default": 27.0,
                "description": "Ambient heatsink temperature T_amb (deg C).",
            },
            "cth_j_per_k": {
                "type": "number",
                "minimum": 0.0,
                "default": 1.0e-7,
                "description": "Compact thermal capacitance Cth (J/K).",
            },
            "thermal_topology": {
                "type": "string",
                "enum": ["foster", "cauer"],
                "default": "foster",
            },
            "foster_stages": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                },
                "description": "Optional multi-stage [(Rth_i, Cth_i), ...] thermal network stages.",
            },
            "em_snp": {
                "type": "string",
                "description": "Optional external Touchstone .sNp linear EM network path.",
            },
            "f0_hz": {"type": "number", "exclusiveMinimum": 0.0},
            "f0_ghz": {"type": "number", "exclusiveMinimum": 0.0},
            "n_harmonics": {"type": "integer", "minimum": 1, "default": 5},
            "pin_dbm": {"type": "number"},
            "z0_ohm": {"type": "number", "exclusiveMinimum": 0.0, "default": 50.0},
            "z_bb_ohm": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": (
                    "Optional baseband envelope termination resistance Z_bb (Ohm) at df = f2 - f1."
                ),
            },
            "r_series": {
                "type": "array",
                "items": {"type": "number", "minimum": 0.0},
                "description": "Per-port series resistance in Ohms (length P).",
            },
            "v_bias_dc": {"type": "number", "description": "DC bias for shockley_diode (V)."},
            "v_gg_dc": {"type": "number", "description": "Gate DC bias for angelov_hemt (V)."},
            "v_dd_dc": {"type": "number", "description": "Drain DC bias for angelov_hemt (V)."},
            "device_params": {"type": "object", "additionalProperties": {"type": "number"}},
            "y_em_re": mat_3d_schema,
            "y_em_im": mat_3d_schema,
            "s_em_re": mat_3d_schema,
            "s_em_im": mat_3d_schema,
            "i_src_re": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Optional [K, P] real Norton source current vector.",
            },
            "i_src_im": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
                "description": "Optional [K, P] imag Norton source current vector.",
            },
            "h_load_re": {"type": "array", "items": {"type": "number"}},
            "h_load_im": {"type": "array", "items": {"type": "number"}},
            "g_load_s": {"type": "array", "items": {"type": "number"}},
            "load_port": {"type": "integer", "minimum": 0},
            "d_y_em_dp": {"type": "object"},
            "d_i_src_dp": {"type": "object"},
            "d_h_load_dp": {"type": "object"},
        },
    }

    geom_example: dict[str, Any] = {
        "archetype": "rect_waveguide_iris",
        "name": "wr90_waveguide_min",
        "a_m": 0.02286,
        "b_m": 0.01016,
        "length_m": 0.03,
        "eps_r": 1.0,
        "tan_delta": 0.0,
        "iris_positions_z_m": [],
        "nx": 4,
        "ny": 2,
        "nz": 6,
    }
    geom_schema: dict[str, Any] = {
        "$schema": schema_uri,
        "title": "rfauto-helm solve-geom / mesh-gen --spec",
        "description": (
            "Parametric 3D RF archetype or neutral LayoutDesignIR JSON consumed by "
            "`rfauto-helm mesh-gen --spec` and `rfauto-helm solve-geom --spec`."
        ),
        "oneOf": [
            {"$ref": "#/$defs/rect_waveguide_iris"},
            {"$ref": "#/$defs/multilayer_microstrip"},
            {"$ref": "#/$defs/coax_ogrid"},
            {"$ref": "#/$defs/patch_antenna"},
            {"$ref": "#/$defs/floquet_unit_cell"},
            {"$ref": "#/$defs/layout_ir"},
        ],
        "$defs": {
            "rect_waveguide_iris": {
                "type": "object",
                "description": (
                    "Rectangular waveguide or inductive-iris cavity filter. "
                    "Defaults to an empty straight WR-90 waveguide (iris_positions_z_m=[])."
                ),
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "rect_waveguide_iris"},
                    "name": {"type": "string"},
                    "a_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.02286,
                        "description": "Broad-wall waveguide width along X (m).",
                    },
                    "b_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.01016,
                        "description": "Narrow-wall waveguide height along Y (m).",
                    },
                    "length_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.04,
                        "description": "Waveguide propagation length along Z (m).",
                    },
                    "eps_r": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                        "description": "Relative permittivity of the waveguide fill.",
                    },
                    "tan_delta": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.0,
                        "description": "Dielectric loss tangent.",
                    },
                    "iris_positions_z_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": (
                            "Z locations (m) of inductive iris baffles; empty list [] yields "
                            "an empty straight waveguide."
                        ),
                    },
                    "iris_gap_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.01,
                        "description": "Inductive iris aperture opening width (m).",
                    },
                    "nx": {
                        "type": "integer",
                        "minimum": 2,
                        "default": 4,
                        "description": "Structured grid divisions along X.",
                    },
                    "ny": {
                        "type": "integer",
                        "minimum": 2,
                        "default": 2,
                        "description": "Structured grid divisions along Y.",
                    },
                    "nz": {
                        "type": "integer",
                        "minimum": 2,
                        "default": 8,
                        "description": "Structured grid divisions along Z.",
                    },
                    "sibc_sigma": {
                        "type": ["number", "null"],
                        "description": (
                            "Optional finite wall conductivity (S/m) for Leontovich SIBC."
                        ),
                    },
                    "z_ref_ohm": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": (
                            "Target Kurokawa renormalization impedance (Ohm); null (default) "
                            "keeps modal TE10 impedance (CLI: --renorm-ohm 50|modal)."
                        ),
                    },
                },
            },
            "multilayer_microstrip": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "multilayer_microstrip"},
                    "name": {"type": "string"},
                    "w_trace_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "sub_h_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "length_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "copper_thickness_m": {"type": "number", "minimum": 0.0},
                    "eps_r_sub": {"type": "number", "exclusiveMinimum": 0.0},
                    "tan_delta_sub": {"type": "number", "minimum": 0.0},
                    "x_half_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_h_top_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "air_h_bot_m": {"type": "number", "minimum": 0.0},
                    "nx_side": {"type": "integer", "minimum": 1},
                    "nx_trace": {"type": "integer", "minimum": 1},
                    "ny_sub": {"type": "integer", "minimum": 1},
                    "ny_air_top": {"type": "integer", "minimum": 1},
                    "ny_air_bot": {"type": "integer", "minimum": 1},
                    "nz": {"type": "integer", "minimum": 2},
                    "side_top_bc": {"type": "string", "enum": ["pec", "abc"]},
                    "sibc_sigma": {"type": ["number", "null"]},
                    "z_ref_ohm": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": (
                            "Target Kurokawa renormalization impedance (Ohm); null (default) "
                            "keeps modal waveport normalization (CLI: --renorm-ohm 50|modal)."
                        ),
                    },
                    "extra_sub_layers": {
                        "type": "array",
                        "description": "Additional dielectric layers (DielectricLayerSpec).",
                        "items": {
                            "type": "object",
                            "required": ["name", "thickness_m"],
                            "additionalProperties": False,
                            "properties": {
                                "name": {"type": "string"},
                                "thickness_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                                "n_sublayers": {"type": "integer", "minimum": 1, "default": 2},
                                "tag": {"type": "integer", "default": 2},
                            },
                        },
                    },
                },
            },
            "coax_ogrid": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "archetype": {"const": "coax_ogrid"},
                    "name": {"type": "string"},
                    "r_inner_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "r_outer_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "length_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
                    "tan_delta": {"type": "number", "minimum": 0.0},
                    "n_radial": {"type": "integer", "minimum": 1},
                    "n_theta_per_quad": {"type": "integer", "minimum": 2},
                    "n_z": {"type": "integer", "minimum": 2},
                    "radial_grading": {"type": "number", "minimum": 1.0},
                    "include_center_post": {"type": "boolean"},
                    "r_core_frac": {"type": "number", "exclusiveMinimum": 0.0},
                    "sibc_sigma": {"type": ["number", "null"]},
                    "z_ref_ohm": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0.0,
                        "default": None,
                        "description": (
                            "Target Kurokawa renormalization impedance (Ohm); null (default) "
                            "keeps modal waveport normalization (CLI: --renorm-ohm 50|modal)."
                        ),
                    },
                },
            },
            "patch_antenna": {
                "type": "object",
                "description": (
                    "3D rectangular microstrip patch antenna. Defaults to enclosure_kind='abc' "
                    "(fast preview; f0 can sit ~2% above enclosure_kind='febi' radiation boundary)."
                ),
                "additionalProperties": False,
                "properties": {
                    "archetype": {"enum": ["patch_antenna", "rect_patch_antenna"]},
                    "name": {"type": "string"},
                    "feed_x_m": {
                        "type": "number",
                        "description": "Alias for coaxial probe feed X offset (m).",
                    },
                    "z0_ohm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Alias for z_ref_ohm (Ohm).",
                    },
                    "patch_length_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Resonant patch length along X (m).",
                    },
                    "patch_width_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Patch radiating width along Y (m).",
                    },
                    "sub_h_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Substrate thickness along Z (m).",
                    },
                    "eps_r": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Substrate relative permittivity.",
                    },
                    "tan_delta": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Substrate dielectric loss tangent.",
                    },
                    "sub_margin_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Lateral substrate margin beyond patch edges (m).",
                    },
                    "air_margin_xy_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Lateral air box padding around substrate (m).",
                    },
                    "air_top_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Air box height above patch plane (m).",
                    },
                    "air_bot_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Air box clearance below ground plane (m).",
                    },
                    "feed_inset_from_edge_m": {
                        "type": ["number", "null"],
                        "description": "Coax/lumped probe inset from patch radiating edge (m).",
                    },
                    "feed_width_m": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Lumped feed strip width (m).",
                    },
                    "z_ref_ohm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Lumped feed port reference impedance (Ohm).",
                    },
                    "copper_thickness_m": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Optional trace copper thickness (m); 0 uses thin sheet.",
                    },
                    "sibc_sigma": {
                        "type": ["number", "null"],
                        "description": "Optional conductor conductivity (S/m) for SIBC loss.",
                    },
                    "enclosure_kind": {
                        "type": "string",
                        "enum": ["abc", "upml", "cavity", "febi"],
                        "default": "abc",
                        "description": (
                            "Radiation truncation: 'abc' (fast), 'upml', 'cavity', "
                            "or 'febi' (exact RWG BI)."
                        ),
                    },
                    "n_patch_x": {
                        "type": "integer",
                        "minimum": 2,
                        "description": (
                            "Cells across resonant patch length X "
                            "(default 4; use >=6 for <1% f0)."
                        ),
                    },
                    "n_patch_y": {
                        "type": "integer",
                        "minimum": 2,
                        "description": "Cells across patch width Y.",
                    },
                    "n_sub_z": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Cells through substrate thickness Z.",
                    },
                    "n_air_xy": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Air-padding cells in XY.",
                    },
                    "n_air_top": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Air-padding cells above patch.",
                    },
                    "n_air_bot": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Air-padding cells below ground.",
                    },
                    "extra_meta": {"type": "object"},
                },
            },
            "layout_ir": {
                "type": "object",
                "description": (
                    "Neutral multi-layer LayoutDesignIR JSON supporting arbitrary N ports, "
                    "lumped RLC strips, and via backdrilling for both 2.5D "
                    "`solve-board --layout-file` and 3D `solve-geom --layout-file`."
                ),
                "required": ["name", "x_span_m", "z_span_m", "layers"],
                "properties": {
                    "archetype": {"const": "layout_ir"},
                    "name": {"type": "string"},
                    "x_span_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "z_span_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "layers": {
                        "type": "array",
                        "description": "StackupLayer items spanning [y_bot_m, y_top_m].",
                        "items": {
                            "type": "object",
                            "required": ["name", "y_bot_m", "y_top_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                                "tag": {"type": "integer", "default": 1},
                            },
                        },
                    },
                    "traces": {
                        "type": "array",
                        "description": "TraceRect items on horizontal plane y = y_m.",
                        "items": {
                            "type": "object",
                            "required": ["name", "x_min_m", "x_max_m", "z_min_m", "z_max_m", "y_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_min_m": {"type": "number"},
                                "x_max_m": {"type": "number"},
                                "z_min_m": {"type": "number"},
                                "z_max_m": {"type": "number"},
                                "y_m": {"type": "number"},
                                "net": {"type": "string"},
                                "layer_name": {"type": "string"},
                            },
                        },
                    },
                    "vias": {
                        "type": "array",
                        "description": (
                            "ViaCyl items spanning [y_bot_m, y_top_m], with optional "
                            "backdrill_y_bot_m / backdrill_y_top_m / backdrill_radius_m fields."
                        ),
                        "items": {
                            "type": "object",
                            "required": ["name", "x_m", "z_m", "y_bot_m", "y_top_m", "radius_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_m": {"type": "number"},
                                "z_m": {"type": "number"},
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "radius_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "n_sides": {"type": "integer", "minimum": 6, "default": 16},
                                "net": {"type": "string"},
                                "backdrill_y_bot_m": {"type": ["number", "null"]},
                                "backdrill_y_top_m": {"type": ["number", "null"]},
                                "backdrill_radius_m": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                },
                            },
                        },
                    },
                    "trace_polys": {
                        "type": "array",
                        "description": "TracePoly items (2D polygons with optional cutouts).",
                        "items": {
                            "type": "object",
                            "required": ["name", "vertices_xz_m", "y_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "vertices_xz_m": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "y_m": {"type": "number"},
                                "cutouts_xz_m": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "array",
                                            "items": {"type": "number"},
                                            "minItems": 2,
                                            "maxItems": 2,
                                        },
                                    },
                                },
                                "net": {"type": "string"},
                                "layer_name": {"type": "string"},
                            },
                        },
                    },
                    "antipads": {
                        "type": "array",
                        "description": "CircularAntipad clearance cutouts.",
                        "items": {
                            "type": "object",
                            "required": ["name", "x_m", "z_m", "y_m", "radius_m"],
                            "properties": {
                                "name": {"type": "string"},
                                "x_m": {"type": "number"},
                                "z_m": {"type": "number"},
                                "y_m": {"type": "number"},
                                "radius_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "n_sides": {"type": "integer", "minimum": 6, "default": 16},
                            },
                        },
                    },
                    "dielectric_cutouts": {
                        "type": "array",
                        "description": (
                            "3D polygonal DielectricCutout cavities spanning [y_bot_m, y_top_m] "
                            "(air tag 99 for eps_r=1, tan_delta=0; custom tag 900+k otherwise)."
                        ),
                        "items": {
                            "type": "object",
                            "required": [
                                "name",
                                "vertices_xz_m",
                                "y_bot_m",
                                "y_top_m",
                            ],
                            "properties": {
                                "name": {"type": "string"},
                                "vertices_xz_m": {
                                    "type": "array",
                                    "minItems": 3,
                                    "items": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 2,
                                        "maxItems": 2,
                                    },
                                },
                                "y_bot_m": {"type": "number"},
                                "y_top_m": {"type": "number"},
                                "eps_r": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 1.0,
                                },
                                "tan_delta": {"type": "number", "minimum": 0.0, "default": 0.0},
                            },
                        },
                    },
                    "lumped_elements": {
                        "type": "array",
                        "description": "Internal lumped R/L/C strip elements.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "kind": {"type": "string", "enum": ["R", "L", "C"]},
                                "value_si": {"type": "number", "exclusiveMinimum": 0.0},
                                "pad1_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "pad2_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "y_m": {"type": "number"},
                                "width_m": {"type": "number", "exclusiveMinimum": 0.0},
                            },
                        },
                    },
                    "keepouts": {"type": "array", "items": {"type": "object"}},
                    "trace_segments": {"type": "array", "items": {"type": "object"}},
                    "component_pads": {"type": "array", "items": {"type": "object"}},
                    "source_meta": {"type": "object"},
                    "ports": {
                        "type": "array",
                        "description": (
                            "AutoPortSpec list supporting arbitrary N ports for both "
                            "2.5D `solve-board` and 3D `solve-geom`."
                        ),
                        "items": {
                            "type": "object",
                            "required": [
                                "port_id",
                                "name",
                                "signal_net",
                                "ref_gnd_net",
                                "signal_xz_m",
                                "ref_gnd_xz_m",
                                "y_m",
                            ],
                            "properties": {
                                "port_id": {"type": "integer", "minimum": 1},
                                "name": {"type": "string"},
                                "signal_net": {"type": "string"},
                                "ref_gnd_net": {"type": "string"},
                                "signal_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "ref_gnd_xz_m": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "y_m": {"type": "number"},
                                "z0_ohm": {
                                    "type": "number",
                                    "exclusiveMinimum": 0.0,
                                    "default": 50.0,
                                },
                                "source": {"type": "string", "default": "auto_connector"},
                                "layer_name": {"type": "string"},
                                "width_m": {
                                    "type": ["number", "null"],
                                    "exclusiveMinimum": 0.0,
                                },
                                "orientation_deg": {"type": ["number", "null"]},
                                "port_kind": {
                                    "type": "string",
                                    "enum": ["auto", "waveport", "lumped"],
                                    "default": "auto",
                                },
                                "orientation": {
                                    "type": "string",
                                    "enum": ["vertical", "horizontal"],
                                    "default": "vertical",
                                },
                                "ref_y_m": {"type": ["number", "null"]},
                            },
                        },
                    },
                    "enclosure_kind": {
                        "type": "string",
                        "enum": ["pec", "cavity", "abc", "febi"],
                        "default": "pec",
                    },
                    "adjoint_modes": {
                        "type": "array",
                        "description": (
                            "Optional 3D harmonic-ALE adjoint shape-mode specifications."
                        ),
                        "items": {"type": "object"},
                    },
                    "floquet_unit_cell": {
                        "type": "object",
                        "description": (
                            "Periodic Floquet unit-cell specification (kx/ky phase shift "
                            "or incidence angle theta/phi)."
                        ),
                    },
                },
            },
            "floquet_unit_cell": {
                "type": "object",
                "description": (
                    "Periodic Bloch-Floquet phased-array / metasurface unit cell "
                    "(plane_wave or lumped_probe excitation)."
                ),
                "properties": {
                    "archetype": {"const": "floquet_unit_cell"},
                    "name": {"type": "string"},
                    "dx_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "dz_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "length_y_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "nx": {"type": "integer", "minimum": 1},
                    "ny": {"type": "integer", "minimum": 2},
                    "nz": {"type": "integer", "minimum": 1},
                    "theta_deg": {"type": "number"},
                    "phi_deg": {"type": "number"},
                    "feed_mode": {"type": "string", "enum": ["plane_wave", "lumped_probe"]},
                    "conformal_patch_grid": {"type": "boolean"},
                    "probe_xz_m": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "probe_height_m": {"type": "number", "exclusiveMinimum": 0.0},
                    "probe_z0_ohm": {"type": "number", "exclusiveMinimum": 0.0},
                    "detect_scan_blindness": {"type": "boolean"},
                },
            },
        },
    }

    return {
        "board": {
            "cli_command": (
                "rfauto-helm solve-board --spec examples/specs/board_microstrip_min.json "
                "--f-start 0 --f-stop 10e9 --n-freqs 11 --json"
            ),
            "example_file": "examples/specs/board_microstrip_min.json",
            "json_schema": board_schema,
            "example": board_example,
            "notes": [
                "All length units are SI meters (m); conductivity is S/m.",
                "Optional 'case' inside --spec overrides the --case CLI default.",
            ],
        },
        "hb": {
            "cli_command": (
                "rfauto-helm solve-hb --spec examples/specs/hb_diode_min.json --json"
            ),
            "example_file": "examples/specs/hb_diode_min.json",
            "json_schema": hb_schema,
            "example": hb_example,
            "notes": [
                "Supports built-in analytical models (Shockley diode, 2-port Angelov HEMT) AND "
                "clean-room Apache-2.0 OSDI v0.3/v0.4 compact models compiled from Verilog-A "
                "via --osdi-lib / --osdi-model / --osdi-params.",
                "External linear Touchstone networks are supported via --em-snp <network.sNp>; "
                "Smith-chart Load-Pull / Source-Pull via --load-pull --report <out.html>.",
                "Omitting --f0-ghz and --n-harmonics preserves f0_hz / n_harmonics from --spec.",
                "Custom y_em_re / s_em_re arrays MUST include the k=0 DC harmonic at index 0.",
            ],
        },
        "geom": {
            "cli_command": (
                "rfauto-helm solve-geom --spec examples/specs/geom_waveguide_min.json "
                "--n-freqs 9 --json"
            ),
            "example_file": "examples/specs/geom_waveguide_min.json",
            "json_schema": geom_schema,
            "example": geom_example,
            "notes": [
                "Works identically with both `rfauto-helm mesh-gen --spec` and "
                "`rfauto-helm solve-geom --spec`.",
                "All length units are SI meters (m); for external STEP/IGES CAD use Gmsh .msh "
                "with `rfauto-helm solve-mesh`.",
            ],
        },
        "mesh": {
            "cli_command": (
                "rfauto-helm solve-mesh model.msh --ports ports.json "
                "--f-start 1e9 --f-stop 10e9 --n-freqs 11 --out out.s2p --json"
            ),
            "example_file": None,
            "json_schema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "title": "rfauto-helm external .msh ports.json specification",
                "type": "object",
                "required": ["materials", "ports"],
                "properties": {
                    "materials": {
                        "type": "object",
                        "description": "Map of physical volume tag (string int) -> MaterialSpec.",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "eps_r": {"type": "number", "exclusiveMinimum": 0.0},
                                "tan_delta": {"type": "number", "minimum": 0.0},
                                "mu_r": {"type": "number", "exclusiveMinimum": 0.0},
                            },
                        },
                    },
                    "pec_tags": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Physical surface tags assigned PEC boundary.",
                    },
                    "pmc_tags": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Physical surface tags assigned PMC boundary.",
                    },
                    "abc_tags": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Physical surface tags assigned first-order ABC.",
                    },
                    "sibc_tags": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Physical surface tags assigned SIBC conductor loss.",
                    },
                    "febi_tags": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Physical surface tags assigned FE-BI radiation boundary.",
                    },
                    "lumped_rlc_tags": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional lumped RLC surface tag specs.",
                    },
                    "ports": {
                        "type": "array",
                        "description": "1-based port surface definitions.",
                        "items": {
                            "type": "object",
                            "required": ["surface_tag"],
                            "properties": {
                                "id": {"type": "integer", "minimum": 1},
                                "surface_tag": {"type": "integer"},
                                "mode": {
                                    "type": "string",
                                    "enum": ["tem_or_waveport", "waveport", "lumped_port"],
                                },
                                "z0_ohm": {"type": "number", "exclusiveMinimum": 0.0},
                                "z0_mode": {"type": "string"},
                                "integration_line": {"type": "array"},
                                "polarity_hint": {"type": "array"},
                                "port_axis_dir": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 3,
                                    "maxItems": 3,
                                },
                                "lumped_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "lumped_height_m": {"type": "number", "exclusiveMinimum": 0.0},
                                "lumped_rlc": {"type": ["object", "string", "number"]},
                            },
                        },
                    },
                    "lumped_rlc": {
                        "type": "object",
                        "description": "Optional map of 1-based port id -> Schur termination spec.",
                    },
                },
            },
            "example": {
                "materials": {"1": {"eps_r": 1.0, "tan_delta": 0.0, "mu_r": 1.0}},
                "pec_tags": [10],
                "ports": [
                    {"id": 1, "surface_tag": 11, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                    {"id": 2, "surface_tag": 12, "mode": "tem_or_waveport", "z0_ohm": 50.0},
                ],
            },
            "notes": [
                "All mesh coordinates must be in SI meters (m); port IDs are strictly 1-based "
                "(>= 1).",
                "Optional `lumped_rlc` entries terminate ports via exact Schur cascade "
                "(0 extra EM solves).",
            ],
        },
    }


def _cmd_schema(args: argparse.Namespace) -> int:
    schemas = _build_cli_spec_schemas()
    target = str(args.target)
    if target == "all":
        payload: dict[str, Any] = {
            "schema_version": "3.0",
            "engine_version": __version__,
            "target": "all",
            "targets": schemas,
        }
    elif target in schemas:
        entry = schemas[target]
        payload = {
            "schema_version": "3.0",
            "engine_version": __version__,
            "target": target,
            "cli_command": entry["cli_command"],
            "example_file": entry["example_file"],
            "json_schema": entry["json_schema"],
            "example": entry["example"],
            "notes": entry["notes"],
        }
    else:
        print(
            f"Unknown schema target {target!r}; expected one of board, hb, geom, mesh, all",
            file=sys.stderr,
        )
        return 2

    rendered = json.dumps(payload, allow_nan=False, indent=2) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


