"""Bộ dự báo sàn: oracle + lỗi có kiểm soát, xuất dải bất định.

Lỗi mỗi kênh: e(t, τ) = σ(τ)·η(t), η là quá trình OU chuẩn (thời gian tương quan corr_time),
σ(τ) = sigma_rel·std_kênh·(τ/τ_ref)^growth + sàn nhỏ. Dải: |lỗi| ≤ k_bound·σ(τ) (≈95% với k=2).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import DeckMotion


@dataclass
class Forecast:
    t0: float
    tau: np.ndarray     # (K,)
    z: np.ndarray       # dự báo độ cao điểm đáp
    zd: np.ndarray
    zdd: np.ndarray
    ez: np.ndarray      # nửa bề rộng dải trên z
    ezd: np.ndarray     # nửa bề rộng dải trên ż
    roll: np.ndarray
    pitch: np.ndarray
    eang: np.ndarray    # nửa bề rộng dải trên roll/pitch (rad)


class OraclePredictor:
    def __init__(self, deck: DeckMotion, cfg: dict, rng: np.random.Generator):
        p = cfg["predictor"]
        self.deck = deck
        self.tau = np.arange(0.0, p["horizon"] + 1e-9, p["dt"])
        self.k = p["k_bound"]
        self.corr = p["corr_time"]
        g = (self.tau / p["tau_ref"]) ** p["growth"]
        dg = p["growth"] * np.where(self.tau > 0, self.tau ** (p["growth"] - 1), 0.0) / p["tau_ref"] ** p["growth"]
        floor = 0.01
        sr = p["sigma_rel"]
        self.sz = sr * deck.heave.std * g + floor * deck.heave.std * (self.tau > 0)
        self.szd = sr * deck.heave.std * dg
        self.sang = sr * max(deck.roll.std, deck.pitch.std) * g
        self.rng = rng
        self.eta = rng.standard_normal(3)
        self.t_last = 0.0

    def _advance(self, t: float):
        dt = t - self.t_last
        if dt > 0:
            a = np.exp(-dt / self.corr)
            self.eta = a * self.eta + np.sqrt(1 - a * a) * self.rng.standard_normal(3)
            self.t_last = t

    def forecast(self, t: float) -> Forecast:
        self._advance(t)
        st = self.deck.state(t + self.tau)
        e = self.eta
        return Forecast(
            t0=t, tau=self.tau,
            z=st.z + e[0] * self.sz, zd=st.zd + e[0] * self.szd, zdd=st.zdd,
            ez=self.k * self.sz, ezd=self.k * self.szd + 1e-3,
            roll=st.roll + e[1] * self.sang, pitch=st.pitch + e[2] * self.sang,
            eang=self.k * self.sang,
        )
