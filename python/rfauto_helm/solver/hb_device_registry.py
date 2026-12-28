"""Lazy `entry_points`-backed nonlinear HB device registry (`rfauto_helm.hb_devices`)."""

from __future__ import annotations

import importlib
import importlib.metadata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

HB_DEVICE_ENTRY_POINT_GROUP = "rfauto_helm.hb_devices"


@dataclass(slots=True, frozen=True)
class HBDeviceSpec:
    """Metadata and lazy parameter factory for a Harmonic Balance nonlinear device."""

    name: str
    n_ports: int
    description: str
    default_params_fn: Callable[[], dict[str, float]]
    requires_osdi: bool = False
    source: str = "builtin"


def _lazy_dict_copy(module_path: str, attr_name: str) -> Callable[[], dict[str, float]]:
    def _get() -> dict[str, float]:
        mod = importlib.import_module(module_path)
        return dict(getattr(mod, attr_name))

    return _get


# Top-level entry-point descriptors (zero eager heavy imports at import time)
def shockley_diode_spec() -> HBDeviceSpec:
    """Built-in 1-port Shockley Schottky diode with SPICE-identical depletion capacitance."""
    return HBDeviceSpec(
        name="shockley_diode",
        n_ports=1,
        description="1-port Shockley Schottky diode with depletion C_j(V_j) and series R_s.",
        default_params_fn=_lazy_dict_copy(
            "rfauto_helm.solver.piecewise_hb", "DEFAULT_SHOCKLEY_DIODE_PARAMS"
        ),
    )


def angelov_hemt_spec() -> HBDeviceSpec:
    """Built-in 2-port Angelov-style tanh RF HEMT with exact-charge nonlinear capacitances."""
    return HBDeviceSpec(
        name="angelov_hemt",
        n_ports=2,
        description="2-port Angelov-style tanh RF HEMT with C_gs/C_gd/C_ds and gate clamp.",
        default_params_fn=_lazy_dict_copy(
            "rfauto_helm.solver.piecewise_hb", "DEFAULT_ANGELOV_HEMT_PARAMS"
        ),
    )


def osdi_dynamic_spec() -> HBDeviceSpec:
    """Dynamic OSDI v0.3/v0.4 shared-library Verilog-A device plugin."""
    return HBDeviceSpec(
        name="osdi_dynamic",
        n_ports=0,
        description="Clean-room dynamic OSDI v0.3/v0.4 shared library loader (--osdi-lib).",
        default_params_fn=dict,
        requires_osdi=True,
    )


class HBDeviceRegistry:
    """Registry of nonlinear devices available to Piecewise Harmonic Balance."""

    def __init__(self, *, load_builtins: bool = True) -> None:
        self._specs: dict[str, HBDeviceSpec] = {}
        self._ep_discovered: bool = False
        if load_builtins:
            for spec in (shockley_diode_spec(), angelov_hemt_spec(), osdi_dynamic_spec()):
                self._specs[spec.name] = spec

    def register(self, spec: HBDeviceSpec, *, replace: bool = True) -> None:
        if not replace and spec.name in self._specs:
            return
        self._specs[spec.name] = spec

    def discover_entry_points(
        self,
        group: str = HB_DEVICE_ENTRY_POINT_GROUP,
        *,
        force: bool = False,
    ) -> list[str]:
        """Discover and register HB devices from `importlib.metadata.entry_points`."""
        if self._ep_discovered and not force:
            return []
        self._ep_discovered = True
        discovered: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_name = str(ep.name)
            if ep_name in self._specs and self._specs[ep_name].source == "builtin":
                discovered.append(ep_name)
                continue
            try:
                loaded = ep.load()
                spec = loaded() if callable(loaded) else loaded
                if isinstance(spec, HBDeviceSpec):
                    self._specs[ep_name] = HBDeviceSpec(
                        name=spec.name,
                        n_ports=spec.n_ports,
                        description=spec.description,
                        default_params_fn=spec.default_params_fn,
                        requires_osdi=spec.requires_osdi,
                        source=f"entry_point:{group}",
                    )
                else:
                    self._specs[ep_name] = HBDeviceSpec(
                        name=ep_name,
                        n_ports=0,
                        description=f"Entry-point HB device discovered from {group}:{ep_name}.",
                        default_params_fn=dict,
                        source=f"entry_point:{group}",
                    )
                discovered.append(ep_name)
            except Exception:  # noqa: BLE001
                continue
        return sorted(discovered)

    def get(self, name: str) -> HBDeviceSpec:
        self.discover_entry_points()
        if name not in self._specs:
            raise KeyError(f"Unknown HB device model: {name!r}")
        return self._specs[name]

    def list_devices(self) -> list[str]:
        self.discover_entry_points()
        return sorted(self._specs)

    def default_params(self, name: str) -> dict[str, float]:
        return self.get(name).default_params_fn()

    def describe_all(self) -> list[dict[str, Any]]:
        self.discover_entry_points()
        return [
            {
                "name": s.name,
                "n_ports": s.n_ports,
                "requires_osdi": s.requires_osdi,
                "description": s.description,
                "source": s.source,
            }
            for s in (self._specs[k] for k in sorted(self._specs))
        ]


hb_device_registry = HBDeviceRegistry()

__all__ = [
    "HB_DEVICE_ENTRY_POINT_GROUP",
    "HBDeviceRegistry",
    "HBDeviceSpec",
    "angelov_hemt_spec",
    "hb_device_registry",
    "osdi_dynamic_spec",
    "shockley_diode_spec",
]
