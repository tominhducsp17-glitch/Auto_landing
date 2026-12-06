"""Các bộ phân xử (b), (b′), (c). Dùng chung cho 1D và 3D (chỉ thấy Obs + Forecast + 2 lệnh)."""
from __future__ import annotations

import math

import numpy as np

from ..deck.predictor import Forecast
from ..safety.recoverable import SafetyParams, cbf_lower_bound, pilot_intent_rollout, rollout_margin
from .base import Arbiter, ArbiterOut


def _ramp(alpha: float, target: float, rate: float, dt: float) -> float:
    if target > alpha:
        return min(target, alpha + rate * dt)
    return max(target, alpha - rate * dt)


def _mode(alpha: float) -> str:
    return "PILOT" if alpha <= 0.0 else ("AUTO" if alpha >= 1.0 else "BLEND")


def _go_cue(obs, fc, p, t_off, cu: dict) -> bool:
    """Tín hiệu GO (kiểu LPD): giữ trạng thái hiện tại trong thời gian phản ứng, rồi hạ với v_descent -> chạm mềm vào sàn yên."""
    go, _ = pilot_intent_rollout(obs.z, obs.vz, obs.u_act, obs.u_act, fc, p, t_off, cu.get("delay", 0.7),
                                 v_rel_cmd=-cu.get("v_descent", 0.35), quiet_slack=cu.get("quiet_slack", 0.8),
                                 horizon=cu.get("horizon"))
    return bool(go)


def _persistence(fc: Forecast, t_off: float) -> Forecast:
    """Ablation 'không dự báo': giữ nguyên trạng thái sàn hiện tại (ước lượng) trên cả horizon, không dải bất định."""
    i = min(int(t_off / float(fc.tau[1] - fc.tau[0]) + 0.5), len(fc.tau) - 1)
    c = lambda a: np.full_like(fc.tau, float(a[i]))
    z0 = np.zeros_like(fc.tau)
    return Forecast(t0=fc.t0, tau=fc.tau, z=c(fc.z), zd=c(fc.zd), zdd=z0.copy(), ez=z0.copy(), ezd=z0 + 1e-3,
                    roll=c(fc.roll), pitch=c(fc.pitch), eang=z0.copy())


class ThresholdArbiter(Arbiter):
    """(b) Chuyển cứng theo ngưỡng trên trạng thái hiện tại (tốc độ khép, độ cao, sàn yên hiện tại)."""
    name = "threshold"

    def __init__(self, cfg: dict):
        self.c = cfg["arbiters"]["threshold"]
        self.k_land = cfg["arbiters"]["recoverable"]["k_takeover_land"]
        self.t_stuck = cfg["arbiters"]["recoverable"]["t_stuck"]
        self.cfg = cfg
        self.settle = cfg["arbiters"]["recoverable"].get("settle_time", 0.0)
        self.plus = False          # (b+): thêm GO + t_patience giống (c) để so sánh công bằng

    def reset(self):
        self.auto, self.takeovers, self.auto_mode, self.t_auto = False, 0, "hold", 0.0
        self.patience_hit = False
        self.t_settle = 0.0

    def bind_deck(self, deck):
        self.p = SafetyParams.from_config(self.cfg, deck.roll_max, deck.pitch_max)

    def step(self, obs, fc, u_pilot, u_auto, dt):
        out = self._step(obs, fc, u_pilot, u_auto, dt)
        if self.plus:
            rc = self.cfg["arbiters"]["recoverable"]
            if rc.get("cue", {}).get("enabled"):
                out.info["cue"] = _go_cue(obs, fc, self.p, obs.t - fc.t0, rc["cue"])
        return out

    def _step(self, obs, fc, u_pilot, u_auto, dt):
        c, closing, h = self.c, -obs.v_rel, obs.h
        self.t_auto = self.t_auto + dt if self.auto else 0.0
        if self.plus and obs.t > self.cfg["arbiters"]["recoverable"].get("t_patience", math.inf):
            self.patience_hit = True
        if self.takeovers >= self.k_land or self.t_auto > self.t_stuck or self.patience_hit:
            self.takeovers = max(self.takeovers, self.k_land)
            self.auto = True
            # bị ép hạ: cứu xong (treo ổn định settle_time) rồi mới giao autopilot hạ — giống (c)
            if self.auto_mode != "land":
                self.t_settle = self.t_settle + dt if abs(obs.v_rel) < 0.3 else 0.0
                if self.t_settle >= self.settle:
                    self.auto_mode = "land"
        elif not self.auto:
            if (closing > c["v_th"] and h < c["h_th"]) or (h < c["h_quiet"] and not obs.quiet_now):
                self.auto = True
                self.takeovers += 1
        elif closing < c["v_release"] and h > c["h_release"]:
            self.auto = False
        a = 1.0 if self.auto else 0.0
        return ArbiterOut(u_auto if self.auto else u_pilot, a, _mode(a))


class ThresholdPlusArbiter(ThresholdArbiter):
    """(b+) = (b) + tín hiệu GO và giới hạn t_patience giống hệt (c). Chỉ để tách phần lợi thế do 'phụ kiện'."""
    name = "threshold_plus"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.plus = True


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
    (rollout trên dải dự báo); α pha trộn có giới hạn tốc độ; hysteresis + dwell khi trả quyền.

    Phân loại lý do giành quyền:
      - 'quiet'   : nguy cơ chạm khi sàn sắp không yên -> autopilot chỉ CHẶN ĐÀ HẠ (treo thấp, mode 'arrest');
                    trả quyền ngay khi ý định phi công (dự đoán) sẽ chạm mềm vào cửa sổ sàn yên được dự báo.
      - 'velocity': nguy cơ chạm quá nhanh -> cứu (mode 'hold'); trả quyền theo hysteresis + dwell.
    Chỉ lần giành quyền loại 'velocity' tính vào K; giữ quyền quá lâu -> autopilot hạ luôn.
    """
    name = "recoverable"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        c = cfg["arbiters"]["recoverable"]
        self.tau_look, self.rate = c["tau_look"], c["alpha_rate"]
        self.m_take, self.m_rel, self.n_rel, self.k_land = c["m_take"], c["m_release"], c["n_release"], c["k_takeover_land"]
        self.t_stuck = c["t_stuck"]
        self.t_stuck_quiet = c.get("t_stuck_quiet", 15.0)
        self.t_patience = c.get("t_patience", float("inf"))
        self.use_reason = c.get("reason_aware", True)
        self.settle = c.get("settle_time", 0.0)
        cu = c.get("cue", {}) or {}
        self.cue_on, self.cue_v, self.cue_delay = cu.get("enabled", False), cu.get("v_descent", 0.35), cu.get("delay", 0.7)
        self.cue_slack = cu.get("quiet_slack", 0.8)
        self.cue_T = cu.get("horizon", None)
        self.cue_cfg = cu
        self.fc_mode = c.get("forecast", "predictor")     # 'predictor' | 'persistence' (ablation)
        self.p: SafetyParams | None = None

    def reset(self):
        self.alpha, self.taking, self.n_ok, self.takeovers = 0.0, False, 0, 0
        self.forced, self.auto_mode, self.t_taking, self.reason = False, "hold", 0.0, None
        self.n_takeovers_all = 0
        self.t_settle = 0.0

    def bind_deck(self, deck):
        self.p = SafetyParams.from_config(self.cfg, deck.roll_max, deck.pitch_max)

    def step(self, obs, fc, u_pilot, u_auto, dt):
        p = self.p
        t_off = obs.t - fc.t0
        if self.fc_mode == "persistence":
            fc, t_off = _persistence(fc, t_off), 0.0
        # biên nếu để phi công (α=0) giữ lệnh τ_look rồi mới cứu
        m, info = rollout_margin(obs.z, obs.vz, obs.u_act, 0.0, u_pilot, fc, p, t_off, self.tau_look, self.rate)
        self.t_taking = self.t_taking + dt if self.taking else 0.0
        limit = self.t_stuck_quiet if self.reason == "quiet" else self.t_stuck
        if self.t_taking > limit and not self.forced:
            self.forced = True
            self.auto_mode = "land" if self.reason == "quiet" else "hold"
        if obs.t > self.t_patience and not self.forced:     # quá lâu chưa hạ (giới hạn pin) -> autopilot hạ
            self.forced, self.auto_mode = True, "hold"
        if self.forced:
            # bị ép hạ: cứu xong (α = 1, treo ổn định settle_time) rồi mới giao autopilot hạ
            if self.auto_mode != "land":
                ok = self.alpha >= 1.0 and abs(obs.v_rel) < 0.3
                self.t_settle = self.t_settle + dt if ok else 0.0
                if self.t_settle >= self.settle:
                    self.auto_mode = "land"
            target = 1.0
        elif not self.taking:
            if m < self.m_take:
                self.taking, self.n_ok = True, 0
                self.n_takeovers_all += 1
                quiet_reason = self.use_reason and info.get("contact") and not info.get("quiet")
                self.reason = "quiet" if quiet_reason else "velocity"
                self.auto_mode = "arrest" if quiet_reason else "hold"
                if not quiet_reason:
                    self.takeovers += 1
                    if self.takeovers >= self.k_land:
                        self.forced = True            # vẫn 'hold' tới khi cứu xong
            target = 1.0 if self.taking else 0.0
        else:
            release = False
            if self.reason == "quiet":
                lands_ok, li = pilot_intent_rollout(obs.z, obs.vz, obs.u_act, u_pilot, fc, p, t_off, self.tau_look)
                if lands_ok and m >= self.m_take:
                    release = True                       # phi công muốn hạ vào cửa sổ yên -> trả ngay
                elif not li.get("contact"):
                    self.n_ok = self.n_ok + 1 if m > self.m_rel else 0
                    release = self.n_ok >= self.n_rel     # phi công không định hạ lúc này
                else:
                    self.n_ok = 0
            else:
                self.n_ok = self.n_ok + 1 if m > self.m_rel else 0
                release = self.n_ok >= self.n_rel
            if release:
                self.taking, self.reason = False, None
            target = 1.0 if self.taking else 0.0
        self.alpha = _ramp(self.alpha, target, self.rate, dt)
        u = self.alpha * u_auto + (1.0 - self.alpha) * u_pilot
        out_info = dict(info)
        if self.cue_on:
            # GO nếu: giữ trạng thái hiện tại trong thời gian phản ứng, rồi hạ với v_descent -> chạm mềm vào sàn yên
            out_info["cue"] = _go_cue(obs, fc, p, t_off, self.cue_cfg)
        return ArbiterOut(u, self.alpha, _mode(self.alpha), margin=m, info=out_info)
