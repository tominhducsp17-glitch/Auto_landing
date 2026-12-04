"""Giao diện bộ phân xử — dùng chung cho 1D và 3D."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..deck.predictor import Forecast


@dataclass
class Obs:
    t: float
    z: float
    vz: float
    u_act: float
    z_pad: float      # đo hiện tại (không dự báo)
    zd_pad: float
    zdd_pad: float
    quiet_now: bool
    cue: bool | None = None   # tín hiệu 'GO' từ bộ giám sát (None = không có hiển thị)

    @property
    def h(self) -> float:
        return self.z - self.z_pad

    @property
    def v_rel(self) -> float:
        return self.vz - self.zd_pad


@dataclass
class ArbiterOut:
    u: float
    alpha: float
    mode: str = "PILOT"          # PILOT | BLEND | AUTO
    margin: float = float("nan")
    info: dict = field(default_factory=dict)


class Arbiter:
    name = "base"
    # autopilot nên ở mode nào khi arbiter giữ quyền: 'land' hoặc 'hold'
    auto_mode = "land"

    def reset(self) -> None:
        pass

    def step(self, obs: Obs, fc: Forecast, u_pilot: float, u_auto: float, dt: float) -> ArbiterOut:
        raise NotImplementedError


class PilotOnly(Arbiter):
    name = "pilot_only"

    def step(self, obs, fc, u_pilot, u_auto, dt):
        return ArbiterOut(u_pilot, 0.0, "PILOT")


class AutopilotOnly(Arbiter):
    name = "autopilot_only"

    def step(self, obs, fc, u_pilot, u_auto, dt):
        return ArbiterOut(u_auto, 1.0, "AUTO")
