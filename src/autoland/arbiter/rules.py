"""Các bộ phân xử (b), (b′), (c). Dùng chung cho 1D và 3D (chỉ thấy Obs + Forecast + 2 lệnh)."""
from __future__ import annotations

import math

from ..safety.recoverable import SafetyParams, cbf_lower_bound, rollout_margin
from .base import Arbiter, ArbiterOut


def _ramp(alpha: float, target: float, rate: float, dt: float) -> float:
    if target > alpha:
        return min(target, alpha + rate * dt)
    return max(target, alpha - rate * dt)


def _mode(alpha: float) -> str:
    return "PILOT" if alpha <= 0.0 else ("AUTO" if alpha >= 1.0 else "BLEND")


class ThresholdArbiter(Arbiter):
    """(b) Chuyển cứng theo ngưỡng trên trạng thái hiện tại (tốc độ khép, độ cao, sàn yên hiện tại)."""
    name = "threshold"

    def __init__(self, cfg: dict):
        self.c = cfg["arbiters"]["threshold"]
        self.k_land = cfg["arbiters"]["recoverable"]["k_takeover_land"]
        self.t_stuck = cfg["arbiters"]["recoverable"]["t_stuck"]

    def reset(self):
        self.auto, self.takeovers, self.auto_mode, self.t_auto = False, 0, "hold", 0.0

    def step(self, obs, fc, u_pilot, u_auto, dt):
        c, closing, h = self.c, -obs.v_rel, obs.h
        self.t_auto = self.t_auto + dt if self.auto else 0.0
        if self.takeovers >= self.k_land or self.t_auto > self.t_stuck:
            self.takeovers = max(self.takeovers, self.k_land)
            self.auto, self.auto_mode = True, "land"
        elif not self.auto:
            if (closing > c["v_th"] and h < c["h_th"]) or (h < c["h_quiet"] and not obs.quiet_now):
                self.auto = True
                self.takeovers += 1
                if self.takeovers >= self.k_land:
                    self.auto_mode = "land"
        elif closing < c["v_release"] and h > c["h_release"]:
            self.auto = False
        a = 1.0 if self.auto else 0.0
        return ArbiterOut(u_auto if self.auto else u_pilot, a, _mode(a))


class CbfArbiter(Arbiter):
    """(b′) Lọc CBF stopping-margin, không dự báo: u = max(u_pilot, u_cbf)."""
    name = "cbf"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.gamma = cfg["arbiters"]["cbf"]["gamma"]
        self.p = None

    def reset(self):
        self.p = None

    def bind_deck(self, deck):
        self.deck_acc_bound = deck.acc_bound()

    def step(self, obs, fc, u_pilot, u_auto, dt):
        if self.p is None:
            self.p = True
            v = self.cfg["vehicle"]
            g = v["g"]
            u_max = v["u_max_g"] * g
            self.g, self.u_max = g, u_max
            self.a_brk = self.cfg["safety"]["brake_frac"] * (u_max - g)
            self.v_land = self.cfg["safety"]["v_land"]
            A = self.cfg["arbiters"]["cbf"]["deck_acc_bound"]
            self.A = A if isinstance(A, (int, float)) else getattr(self, "deck_acc_bound", 0.6)
        lb = cbf_lower_bound(obs.h, obs.v_rel, obs.zdd_pad, self.g, self.v_land, self.a_brk - self.A, self.gamma)
        lb = min(lb, self.u_max)
        if lb > u_pilot:
            return ArbiterOut(lb, 1.0, "AUTO", info={"lb": lb})
        return ArbiterOut(u_pilot, 0.0, "PILOT")


class RecoverableArbiter(Arbiter):
    """(c) Đề xuất: giành quyền khi kịch bản 'phi công giữ lệnh τ_look rồi mới cứu' rời tập phục hồi được
    (rollout trên dải dự báo); α pha trộn có giới hạn tốc độ; hysteresis + dwell khi trả quyền;
    sau K lần giành quyền thì autopilot hạ luôn."""
    name = "recoverable"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        c = cfg["arbiters"]["recoverable"]
        self.tau_look, self.rate = c["tau_look"], c["alpha_rate"]
        self.m_take, self.m_rel, self.n_rel, self.k_land = c["m_take"], c["m_release"], c["n_release"], c["k_takeover_land"]
        self.t_stuck = c["t_stuck"]
        self.p: SafetyParams | None = None

    def reset(self):
        self.alpha, self.taking, self.n_ok, self.takeovers = 0.0, False, 0, 0
        self.forced, self.auto_mode, self.t_taking = False, "hold", 0.0

    def bind_deck(self, deck):
        self.p = SafetyParams.from_config(self.cfg, deck.roll_max, deck.pitch_max)

    def step(self, obs, fc, u_pilot, u_auto, dt):
        p = self.p
        t_off = obs.t - fc.t0
        # biên nếu để phi công (α=0) giữ lệnh τ_look rồi mới cứu
        m, info = rollout_margin(obs.z, obs.vz, obs.u_act, 0.0, u_pilot, fc, p, t_off, self.tau_look, self.rate)
        self.t_taking = self.t_taking + dt if self.taking else 0.0
        if self.t_taking > self.t_stuck and not self.forced:
            self.forced, self.auto_mode = True, "land"
        if self.forced:
            target = 1.0
        elif not self.taking:
            if m < self.m_take:
                self.taking, self.n_ok = True, 0
                self.takeovers += 1
                if self.takeovers >= self.k_land:
                    self.forced, self.auto_mode = True, "land"
            target = 1.0 if self.taking else 0.0
        else:
            self.n_ok = self.n_ok + 1 if m > self.m_rel else 0
            if self.n_ok >= self.n_rel:
                self.taking = False
            target = 1.0 if self.taking else 0.0
        self.alpha = _ramp(self.alpha, target, self.rate, dt)
        u = self.alpha * u_auto + (1.0 - self.alpha) * u_pilot
        return ArbiterOut(u, self.alpha, _mode(self.alpha), margin=m, info=info)
