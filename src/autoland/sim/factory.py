"""Tạo arbiter / phi công theo tên trong config."""
from __future__ import annotations

from ..arbiter.base import AutopilotOnly, PilotOnly
from ..arbiter.rules import CbfArbiter, RecoverableArbiter, ThresholdArbiter, ThresholdPlusArbiter

ARBITERS = {"pilot_only": PilotOnly, "autopilot_only": AutopilotOnly, "threshold": ThresholdArbiter, "threshold_plus": ThresholdPlusArbiter,
            "cbf": CbfArbiter, "recoverable": RecoverableArbiter}


def make_arbiter(name: str, cfg: dict):
    if name not in ARBITERS:
        raise KeyError(f"arbiter chưa có: {name}")
    return ARBITERS[name](cfg) if name not in ("pilot_only", "autopilot_only") else ARBITERS[name]()


def make_pilot(name: str | None, cfg: dict):
    if name is None or name == "none":
        return None
    from ..pilots.models import SimPilot
    return SimPilot(name, cfg)
