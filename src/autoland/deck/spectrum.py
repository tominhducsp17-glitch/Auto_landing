"""Phổ sóng JONSWAP / Pierson–Moskowitz và rời rạc hoá thành tổng sin."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


def jonswap(omega: np.ndarray, hs: float, tp: float, gamma: float = 3.3) -> np.ndarray:
    """Mật độ phổ JONSWAP S(ω) [m²·s/rad] (dạng DNV-RP-C205). gamma=1 -> Pierson–Moskowitz."""
    omega = np.asarray(omega, dtype=float)
    wp = 2 * np.pi / tp
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        s_pm = (5 / 16) * hs**2 * wp**4 * omega**-5 * np.exp(-1.25 * (wp / omega) ** 4)
        sigma = np.where(omega <= wp, 0.07, 0.09)
        peak = gamma ** np.exp(-0.5 * ((omega - wp) / (sigma * wp)) ** 2)
        a_gamma = 1 - 0.287 * np.log(gamma)
        s = a_gamma * s_pm * peak
    return np.nan_to_num(s, nan=0.0, posinf=0.0)


def spectral_hs(hs: float, tp: float, gamma: float = 3.3) -> float:
    """Hs = 4 sqrt(m0) tính bằng tích phân số (để kiểm tra chuẩn hoá phổ)."""
    w = np.linspace(0.05, 6 * 2 * np.pi / tp, 20000)
    m0 = np.trapezoid(jonswap(w, hs, tp, gamma), w)
    return 4 * np.sqrt(m0)


@dataclass
class Components:
    amp: np.ndarray    # biên độ
    omega: np.ndarray  # rad/s
    phase: np.ndarray  # rad

    @property
    def std(self) -> float:
        return float(np.sqrt(np.sum(self.amp**2) / 2))


def discretize(tp: float, n: int, target_std: float, rng: np.random.Generator, gamma: float = 3.3) -> Components:
    """Chia phổ thành n dải năng lượng bằng nhau; mỗi dải 1 thành phần tại tần số ngẫu nhiên trong dải.

    Biên độ chuẩn hoá để std của tổng sin = target_std chính xác.
    """
    w = np.linspace(0.3 * 2 * np.pi / tp, 4 * 2 * np.pi / tp, 4000)
    s = jonswap(w, 1.0, tp, gamma)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(w))])
    cdf /= cdf[-1]
    # bỏ 2% hai đuôi để tránh tần số quá cao/thấp
    edges = np.interp(np.linspace(0.02, 0.98, n + 1), cdf, w)
    omega = edges[:-1] + rng.uniform(0.2, 0.8, n) * np.diff(edges)
    energy = np.interp(edges[1:], w, cdf) - np.interp(edges[:-1], w, cdf)
    amp = np.sqrt(energy)
    amp *= target_std / np.sqrt(np.sum(amp**2) / 2)
    phase = rng.uniform(0, 2 * np.pi, n)
    return Components(amp=amp, omega=omega, phase=phase)
