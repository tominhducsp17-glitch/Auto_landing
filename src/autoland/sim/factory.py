"""Tạo arbiter / phi công theo tên trong config."""
from __future__ import annotations

from ..arbiter.base import AutopilotOnly, PilotOnly

ARBITERS = {"pilot_only": PilotOnly, "autopilot_only": AutopilotOnly}


def make_arbiter(name: str, cfg: dict):
    if name not in ARBITERS:
        raise KeyError(f"arbiter chưa có: {name}")
    return ARBITERS[name](cfg) if name not in ("pilot_only", "autopilot_only") else ARBITERS[name]()


def make_pilot(name: str | None, cfg: dict):
    if name is None or name == "none":
        return None
    try:
        from ..pilots.models import SimPilot
    except ImportError:
        return None
    return SimPilot(name, cfg)
