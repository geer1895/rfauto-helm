"""Plugin catalog & live `entry_points`-backed registry inspector (`plugins`)."""

from __future__ import annotations

import argparse
import json
from typing import Any


def _cmd_plugins(args: argparse.Namespace) -> int:
    from rfauto_helm.backends.registry import backend_registry
    from rfauto_helm.io.importers.registry import importer_registry
    from rfauto_helm.plugins_registry import PLUGIN_REGISTRY
    from rfauto_helm.solver.hb_device_registry import hb_device_registry
    from rfauto_helm.solver.plugin_dispatch import solver_module_registry

    universal = [
        {
            "name": d.name,
            "default_enabled": d.default_enabled,
            "summary": d.summary,
            "when_to_enable": d.when_to_enable,
            "potential_overhead": d.potential_overhead,
        }
        for d in PLUGIN_REGISTRY.values()
        if d.category == "universal"
    ]
    specialized = [
        {
            "name": d.name,
            "default_enabled": d.default_enabled,
            "summary": d.summary,
            "when_to_enable": d.when_to_enable,
            "potential_overhead": d.potential_overhead,
        }
        for d in PLUGIN_REGISTRY.values()
        if d.category == "specialized"
    ]
    registries: dict[str, Any] = {
        "rfauto_helm.backends": backend_registry.probe_all(),
        "rfauto_helm.importers": importer_registry.describe_all(),
        "rfauto_helm.hb_devices": hb_device_registry.describe_all(),
        "rfauto_helm.solvers": solver_module_registry.describe_all(),
    }
    payload = {
        "schema_version": "3.0",
        "ok": True,
        "universal_default_on": universal,
        "specialized_opt_in": specialized,
        "n_universal": len(universal),
        "n_specialized": len(specialized),
        "registries": registries,
    }
    if args.json:
        print(json.dumps(payload, allow_nan=False, indent=2))
    else:
        print(f"Universal default-ON plugins ({len(universal)}):")
        for item in universal:
            print(f"  [ON ] {item['name']}: {item['summary']}")
        print(f"Specialized opt-in plugins ({len(specialized)}):")
        for item in specialized:
            print(f"  [OPT] {item['name']}: {item['summary']}")
        print("Entry-point registries:")
        for group, items in registries.items():
            print(f"  {group}: {len(items)} registered")
    return 0


__all__ = ["_cmd_plugins"]
