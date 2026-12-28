"""Clean-room CAD-vs-CAM equivalence CLI handler (`cam-equiv`)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path


def _parse_copper_layers_arg(raw_items: Sequence[str] | None) -> list[str] | None:
    if not raw_items:
        return None
    out: list[str] = []
    for item in raw_items:
        for tok in str(item).split(","):
            t = tok.strip()
            if t:
                out.append(t)
    return out or None


def _cmd_cam_equiv(args: argparse.Namespace) -> int:
    from rfauto_helm.io.layout_importers import verify_cam_layout_equivalence

    tol_h = float(args.tol_hausdorff_um)
    tol_x = float(args.tol_xor_ratio)
    if not math.isfinite(tol_h) or tol_h < 0.0 or not math.isfinite(tol_x) or tol_x < 0.0:
        print("Error: require finite non-negative tolerances for cam-equiv", file=sys.stderr)
        return 2
    cu_layers = _parse_copper_layers_arg(getattr(args, "copper_layers", None))
    try:
        res = verify_cam_layout_equivalence(
            args.ref_layout,
            args.cand_cam,
            stackup_spec=args.stackup,
            copper_layers=cu_layers,
            tol_hausdorff_um=tol_h,
            tol_xor_ratio=tol_x,
            align_origin=str(args.align_origin),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Error running cam-equiv: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "emit_cam_signoff", None):
        mp = Path(args.emit_cam_signoff)
        mp.parent.mkdir(parents=True, exist_ok=True)
        design_nm = Path(str(args.cand_cam)).stem or Path(str(args.ref_layout)).stem
        manifest_payload = {
            "schema_version": "1.0",
            "design_name": design_nm,
            "geometric_equiv": res["geometric_equiv_spec"],
        }
        mp.write_text(
            json.dumps(manifest_payload, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        res["cam_signoff_manifest_out"] = str(mp)

    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        res["out"] = str(op)

    if args.json:
        print(json.dumps(res, allow_nan=False, indent=2))
    else:
        print(
            f"CAM equivalence {res['status']}: layers={res['ref_copper_layers']} vs "
            f"{res['cand_copper_layers']}, max_dH={res['max_hausdorff_um']:.3f} um, "
            f"max_xor={res['max_xor_ratio']:.3e}, dc_lvs={res['dc_lvs']['passed']}"
        )
        if res["failure_reasons"]:
            print(f"  failure_reasons: {', '.join(res['failure_reasons'])}")
    return 0 if bool(res["passed"]) else 1


