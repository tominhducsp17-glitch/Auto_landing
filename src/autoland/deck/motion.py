"""Chuyển động sàn heave/roll/pitch = tổng sin, đạo hàm giải tích, cờ "sàn yên"."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spectrum import Components, discretize


def _eval(c: Components, t):
    """Trả về (x, ẋ, ẍ) của tổng sin tại t (vô hướng hoặc mảng)."""
    t = np.asarray(t, dtype=float)
    arg = np.multiply.outer(t, c.omega) + c.phase
    s, co = np.sin(arg), np.cos(arg)
    x = s @ c.amp
    xd = co @ (c.amp * c.omega)
    xdd = -(s @ (c.amp * c.omega**2))
    return x, xd, xdd


@dataclass
class DeckState:
    z: np.ndarray
    zd: np.ndarray
    zdd: np.ndarray
    roll: np.ndarray   # rad
    pitch: np.ndarray  # rad


class DeckMotion:
    def __init__(self, heave: Components, roll: Components, pitch: Components,
                 roll_max_deg: float = 2.5, pitch_max_deg: float = 1.5):
        self.heave, self.roll, self.pitch = heave, roll, pitch
        self.roll_max = np.deg2rad(roll_max_deg)
        self.pitch_max = np.deg2rad(pitch_max_deg)

    @classmethod
    def from_config(cls, cfg: dict, rng: np.random.Generator) -> "DeckMotion":
        sea, td = cfg["sea"], cfg["touchdown"]
        n, gam = sea["n_components"], sea.get("gamma_jonswap", 3.3)
        heave = discretize(sea["heave"]["tp"], n, sea["heave"]["hs"] / 4, rng, gam)
        roll = discretize(sea["roll"]["tp"], n, np.deg2rad(sea["roll"]["amp_sig_deg"]) / 2, rng, gam)
        pitch = discretize(sea["pitch"]["tp"], n, np.deg2rad(sea["pitch"]["amp_sig_deg"]) / 2, rng, gam)
        return cls(heave, roll, pitch, td["roll_max_deg"], td["pitch_max_deg"])

    def state(self, t) -> DeckState:
        z, zd, zdd = _eval(self.heave, t)
        r = _eval(self.roll, t)[0]
        p = _eval(self.pitch, t)[0]
        return DeckState(z, zd, zdd, r, p)

    def angles(self, t):
        """(roll, roll_rate, pitch, pitch_rate) — dùng để lái sàn trong MuJoCo."""
        r, rd, _ = _eval(self.roll, t)
        p, pd, _ = _eval(self.pitch, t)
        return float(r), float(rd), float(p), float(pd)

    def is_quiet(self, t, margin_rad: float = 0.0):
        r = _eval(self.roll, t)[0]
        p = _eval(self.pitch, t)[0]
        return (np.abs(r) < self.roll_max - margin_rad) & (np.abs(p) < self.pitch_max - margin_rad)

    def acc_bound(self) -> float:
        """Cận trên |z̈| (tổng biên độ gia tốc) — dùng cho baseline bảo thủ (b′)."""
        return float(np.sum(self.heave.amp * self.heave.omega**2))

    def vel_bound(self) -> float:
        return float(np.sum(self.heave.amp * self.heave.omega))
