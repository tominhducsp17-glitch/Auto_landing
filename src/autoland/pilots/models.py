"""Phi công giả lập = nguồn lệnh có lỗi (không phải mô hình người thật).

Phi công thấy độ cao & vận tốc tương đối HIỆN TẠI (qua trễ + nhiễu), không có dự báo sàn.
Luật: bám vận tốc hạ mong muốn theo độ cao, u = g + k_v (v_des − v_rel_trễ) + nhiễu OU.
Kiểu: normal, hasty (hạ nhanh, flare muộn, không chờ sàn yên), hesitant (hay dừng/leo lại),
dropout (mất lệnh 1 s: giữ nguyên lệnh cuối khi đang ở pha cuối).
"""
from __future__ import annotations

from collections import deque

import numpy as np


class SimPilot:
    def __init__(self, kind: str, cfg: dict):
        self.kind = kind
        self.p = dict(cfg["pilots"][kind])
        self.p.setdefault("cue_pilot", cfg.get("cue_pilot", {}))
        self.g = cfg["vehicle"]["g"]

    def reset(self, rng: np.random.Generator) -> None:
        p, self.rng = self.p, rng
        self.delay = rng.uniform(*p["delay"])
        self.v_final = rng.uniform(*p["v_final"])
        self.v_app = rng.uniform(*p["v_approach"])
        # hệ số tự thích nghi theo trễ (crossover): k_v·τ = kt
        self.k_v, self.sig = p["kt"] / self.delay, p["noise"]
        self.flare_h = p["flare_h"]
        self.buf: deque = deque()
        self.noise, self.t_last = 0.0, None
        self.u_last = self.g
        self.quiet_since = None
        self.committed = False
        # hesitant: lịch dừng/leo
        self.hes_until = -1.0
        self.hes_next = rng.uniform(2.0, 6.0)
        # dropout: độ cao kích hoạt
        self.drop_h = rng.uniform(0.5, 2.5) if p.get("dropout") else -1.0
        self.drop_len = p.get("dropout_len", 1.0)
        self.drop_t0 = None

    def _delayed(self, obs):
        self.buf.append((obs.t, obs.h, obs.v_rel, obs.quiet_now, obs.cue))
        while len(self.buf) > 1 and self.buf[1][0] <= obs.t - self.delay:
            self.buf.popleft()
        return self.buf[0]

    def v_des(self, h: float, quiet: bool, t: float) -> float:
        if h > self.flare_h:
            v = -self.v_app
        else:
            v = -(self.v_final + (self.v_app - self.v_final) * max(h, 0.0) / self.flare_h)
        cue = getattr(self, "cue_now", None)
        if cue is not None and self.p.get("follows_cue"):
            # có hiển thị GO: chờ ở ~0.6 m, chỉ hạ pha cuối khi thấy GO (đã trễ); dưới 0.3 m thì cứ tiếp tục
            cp = self.p.get("cue_pilot", {})
            if h < cp.get("h_wait_max", 1.3):
                if cue:
                    self.committed = True                    # đã thấy GO -> cam kết hạ
                if self.committed or h <= 0.3:
                    v = -cp.get("v_descent", 0.45)          # hạ theo tốc độ hiển thị
                else:
                    v = float(np.clip(1.0 * (cp.get("h_wait", 0.9) - h), -0.3, 0.3))
        elif self.p.get("waits_quiet") and h < 1.0:
            # chỉ vào pha cuối khi thấy sàn yên liên tục ≥ 0.5 s (theo quan sát trễ); nếu không thì treo
            self.quiet_since = (self.quiet_since if self.quiet_since is not None else t) if quiet else None
            if self.quiet_since is None or t - self.quiet_since < 0.5:
                v = float(np.clip(1.0 * (0.8 - h), -0.3, 0.3))
        if self.p.get("hesitant"):
            if t >= self.hes_next and self.hes_until < t:
                self.hes_until = t + self.rng.uniform(0.8, 2.0)
                self.hes_next = self.hes_until + self.rng.uniform(2.0, 6.0)
            if t < self.hes_until:
                v = 0.3
        return v

    def command(self, obs) -> float:
        dt = 0.0 if self.t_last is None else obs.t - self.t_last
        self.t_last = obs.t
        # nhiễu OU (thời gian tương quan 0.3 s)
        if dt > 0:
            a = np.exp(-dt / 0.3)
            self.noise = a * self.noise + self.sig * np.sqrt(1 - a * a) * self.rng.standard_normal()
        _, h, v_rel, quiet, cue = self._delayed(obs)
        self.cue_now = cue
        # mất lệnh
        if self.drop_h > 0 and self.drop_t0 is None and h < self.drop_h:
            self.drop_t0 = obs.t
        if self.drop_t0 is not None and obs.t - self.drop_t0 < self.drop_len:
            return self.u_last
        u = self.g + self.k_v * (self.v_des(h, quiet, obs.t) - v_rel) + self.noise
        self.u_last = u
        return u
