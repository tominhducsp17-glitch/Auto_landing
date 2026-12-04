"""Autopilot kênh đứng.

- mode 'land'  : chọn thời điểm chạm theo dự báo (sàn yên + gần đỉnh sóng), sinh quỹ đạo bậc 5
                 từ trạng thái hiện tại tới điểm đáp, bám bằng feedforward + PD.
- mode 'hold'  : giữ độ cao h_hold trên đỉnh dải dự báo trên (dùng khi chờ cửa sổ hoặc khi cứu).
"""
from __future__ import annotations

import numpy as np

from ..deck.predictor import Forecast


def quintic(p0, v0, a0, pf, vf, af, T):
    """Hệ số đa thức bậc 5 x(s)=Σ c_i s^i, s∈[0,T]."""
    c0, c1, c2 = p0, v0, a0 / 2
    M = np.array([[T**3, T**4, T**5], [3 * T**2, 4 * T**3, 5 * T**4], [6 * T, 12 * T**2, 20 * T**3]])
    rhs = np.array([pf - (c0 + c1 * T + c2 * T**2), vf - (c1 + 2 * c2 * T), af - 2 * c2])
    c3, c4, c5 = np.linalg.solve(M, rhs)
    return np.array([c0, c1, c2, c3, c4, c5])


def eval_quintic(c, s):
    p = c[0] + s * (c[1] + s * (c[2] + s * (c[3] + s * (c[4] + s * c[5]))))
    v = c[1] + s * (2 * c[2] + s * (3 * c[3] + s * (4 * c[4] + s * 5 * c[5])))
    a = 2 * c[2] + s * (6 * c[3] + s * (12 * c[4] + s * 20 * c[5]))
    return p, v, a


class VerticalAutopilot:
    def __init__(self, cfg: dict, deck_roll_max: float, deck_pitch_max: float):
        a = cfg["autopilot"]
        self.g = cfg["vehicle"]["g"]
        self.u_max = cfg["vehicle"]["u_max_g"] * self.g
        self.h_hold, self.v_td, self.v_desc = a["h_hold"], a["v_td"], a["descent_v"]
        self.h_arrest = a.get("h_arrest", 0.5)
        self.kp, self.kd = a["kp"], a["kd"]
        self.replan_dt, self.quiet_hold = a["replan_dt"], a["quiet_hold"]
        self.q_margin = np.deg2rad(cfg["safety"]["quiet_margin_deg"])
        self.rmax, self.pmax = deck_roll_max, deck_pitch_max
        self.mode = "land"
        self.plan = None          # (t_start, coeffs, T)
        self.t_last_plan = -1e9

    # --- chọn thời điểm chạm ---
    def quiet_mask(self, fc: Forecast) -> np.ndarray:
        return ((np.abs(fc.roll) + fc.eang < self.rmax - self.q_margin)
                & (np.abs(fc.pitch) + fc.eang < self.pmax - self.q_margin))

    def _window_ok(self, fc: Forecast) -> np.ndarray:
        dt = fc.tau[1] - fc.tau[0]
        w = max(1, int(round(self.quiet_hold / 2 / dt)))
        q = self.quiet_mask(fc).astype(float)
        # yên trong cả cửa sổ ±w
        qwin = np.array([q[max(0, k - w):k + w + 1].min() for k in range(len(q))]) > 0.5
        return qwin & (fc.tau <= fc.tau[-1] - 0.5) & (fc.zd > -0.3) & (fc.zd < 0.1)

    def pick_touchdown(self, fc: Forecast, h: float, t_keep: float | None = None):
        """Chọn chỉ số τ chạm. Nếu đang có kế hoạch (t_keep = thời gian còn lại), giữ cam kết khi còn hợp lệ."""
        ok = self._window_ok(fc)
        dt = fc.tau[1] - fc.tau[0]
        if t_keep is not None and t_keep > 0.3:
            k = int(round(t_keep / dt))
            lo, hi = max(0, k - 4), min(len(ok), k + 5)
            near = np.flatnonzero(ok[lo:hi])
            if near.size:
                return lo + int(near[np.argmin(np.abs(lo + near - k))])
        t_min = max(2.0, h / self.v_desc)
        idx = np.flatnonzero(ok & (fc.tau >= t_min))
        return None if idx.size == 0 else int(idx[0])

    # --- lệnh ---
    def hold_command(self, z, vz, fc: Forecast, h_above: float | None = None) -> float:
        k3 = int(min(len(fc.tau), round(3.0 / (fc.tau[1] - fc.tau[0])) + 1))
        z_t = float(np.max(fc.z[:k3] + fc.ez[:k3])) + (self.h_hold if h_above is None else h_above)
        v_ref = float(np.clip(1.5 * (z_t - z), -0.8, 1.0))
        return self.g + self.kd * (v_ref - vz)

    def command(self, t: float, z: float, vz: float, u_act: float, fc: Forecast) -> float:
        h = z - fc.z[0]
        if self.mode == "hold":
            self.plan = None
            return self.hold_command(z, vz, fc)
        if self.mode == "arrest":       # chặn đà hạ: treo thấp chờ cửa sổ yên
            self.plan = None
            return self.hold_command(z, vz, fc, self.h_arrest)
        # mode land: lập lại kế hoạch định kỳ khi còn cao
        if (self.plan is None or t - self.t_last_plan >= self.replan_dt) and h > 0.5:
            t_keep = None if self.plan is None else self.plan[0] + self.plan[2] - t
            k = self.pick_touchdown(fc, h, t_keep)
            if k is None:
                self.plan = None
            else:
                T = float(fc.tau[k])
                c = quintic(z, vz, u_act - self.g, fc.z[k] - 0.05, fc.zd[k] - self.v_td, fc.zdd[k], T)
                self.plan = (t, c, T)
            self.t_last_plan = t
        if self.plan is None:
            return self.hold_command(z, vz, fc)
        t0, c, T = self.plan
        s = min(t - t0, T)
        if t - t0 > T + 1.0:     # quá hạn mà chưa chạm -> bỏ kế hoạch
            self.plan = None
            return self.hold_command(z, vz, fc)
        p, v, a = eval_quintic(c, s)
        if t - t0 > T:           # tiếp tục hạ chậm cho tới khi chạm
            p, v, a = z, fc.zd[0] - self.v_td, 0.0
        return self.g + a + self.kp * (p - z) + self.kd * (v - vz)
