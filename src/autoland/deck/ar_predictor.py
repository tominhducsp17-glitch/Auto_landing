"""M17 — Bộ dự báo không oracle: AR tuyến tính trên số đo sàn có nhiễu + dải bất định conformal.

Chỉ dùng số đo (heave z, roll, pitch) lấy mẫu dt_s, có nhiễu trắng; không dùng tham số sóng.
- Khớp AR(p) bằng bình phương tối thiểu trên `fit_window` giây lịch sử đo gần nhất (tàu đã đo trước khi drone tới,
  nên lịch sử trước t=0 có sẵn); khớp lại mỗi `refit_every` giây.
- Dự báo nhiều bước là tuyến tính theo p mẫu cuối: x̂(t_k + jΔ) = F_j · [x_k … x_{k−p+1}] → một phép nhân ma trận.
- Vận tốc / gia tốc heave: đạo hàm số của quỹ đạo dự báo (ghép mẫu đo đã lọc ở hiện tại).
- Dải bất định: lượng tử conformal (1−ε) của |sai số| theo từng tầm τ, hiệu chỉnh trên các lần chạy tách biệt
  (scripts/calibrate_predictor.py). Chưa hiệu chỉnh -> dùng dải 0 (chỉ để chạy hiệu chỉnh).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .motion import DeckMotion
from .predictor import Forecast

ROOT = Path(__file__).resolve().parents[3]


def fit_ar(x: np.ndarray, p: int, ridge: float = 1e-6) -> np.ndarray:
    """Hệ số AR a (p,) sao cho x_k ≈ Σ a_i x_{k−i}, i=1..p (đã trừ trung bình ngoài hàm)."""
    n = len(x)
    X = np.lib.stride_tricks.sliding_window_view(x[:-1], p)[:, ::-1]     # hàng k: x_{k-1} … x_{k-p}
    y = x[p:]
    A = X.T @ X + ridge * np.trace(X.T @ X) / p * np.eye(p)
    return np.linalg.solve(A, X.T @ y)


def companion(a: np.ndarray) -> np.ndarray:
    p = len(a)
    C = np.zeros((p, p))
    C[0] = a
    C[1:, :-1] = np.eye(p - 1)
    return C


def ar_horizon_matrix(a: np.ndarray, H: int) -> np.ndarray:
    """F (H+1, p): hàng j cho x̂_{k+j} từ vector [x_k, x_{k−1}, …, x_{k−p+1}] (hàng 0 = x_k)."""
    p = len(a)
    C = companion(a)
    F = np.zeros((H + 1, p))
    M = np.eye(p)
    F[0] = M[0]
    for j in range(1, H + 1):
        M = C @ M
        F[j] = M[0]
    return F


class ARPredictor:
    CH = ("z", "roll", "pitch")

    def __init__(self, deck: DeckMotion, cfg: dict, rng: np.random.Generator, cal: dict | None = None):
        p = cfg["predictor"]
        a = p.get("ar", {})
        self.deck = deck
        self.tau = np.arange(0.0, p["horizon"] + 1e-9, p["dt"])
        self.ds = a.get("dt_s", 0.1)
        self.order = a.get("order", 60)
        self.win = a.get("fit_window", 180.0)
        self.refit = a.get("refit_every", 30.0)
        self.noise = np.array([a.get("noise_z", 0.01), np.deg2rad(a.get("noise_ang_deg", 0.05)),
                               np.deg2rad(a.get("noise_ang_deg", 0.05))])
        self.H = int(np.ceil((p["horizon"] + self.ds) / self.ds)) + 1
        self.rng = rng
        self.cal = cal if cal is not None else load_calibration(cfg)
        self._meas = {}                 # chỉ số mẫu k -> số đo (3,)
        self._F = None
        self._t_fit = -np.inf
        self._cache_k = None
        self.use_kf = a.get("kalman", True)
        self._kf = None                 # mỗi kênh: [C, Q, R, x̂, P, k_cuối]

    # --- số đo ---
    def _m(self, k: int) -> np.ndarray:
        v = self._meas.get(k)
        if v is None:
            st = self.deck.state(k * self.ds)
            v = np.array([float(st.z), float(st.roll), float(st.pitch)]) + self.noise * self.rng.standard_normal(3)
            self._meas[k] = v
        return v

    def _hist(self, k: int, n: int) -> np.ndarray:
        return np.array([self._m(i) for i in range(k - n + 1, k + 1)])       # (n, 3), cũ -> mới

    def _fit(self, k: int):
        n = int(self.win / self.ds)
        Hh = self._hist(k, n)
        self._mu = Hh.mean(0)
        A = [fit_ar(Hh[:, c] - self._mu[c], self.order) for c in range(3)]
        self._F = [ar_horizon_matrix(a, self.H) for a in A]
        self._t_fit = k * self.ds
        if self.use_kf:
            # Kalman trên mô hình AR (trạng thái = p mẫu "thật" gần nhất); nhiễu quá trình từ phần dư, trừ phần do nhiễu đo
            kf = []
            for c, a in enumerate(A):
                x = Hh[:, c] - self._mu[c]
                X = np.lib.stride_tricks.sliding_window_view(x[:-1], self.order)[:, ::-1]
                res = x[self.order:] - X @ a
                r2 = self.noise[c] ** 2
                q = max(res.var() - r2 * (1 + a @ a), 0.05 * res.var())
                st = x[-self.order:][::-1].copy()
                P = np.eye(self.order) * r2
                kf.append([companion(a), q, r2, st, P, k])
            self._kf = kf

    def _filtered(self, k: int) -> np.ndarray:
        """Trạng thái lọc (p, 3), mới -> cũ, đã trừ trung bình."""
        out = []
        for c, f in enumerate(self._kf):
            C, q, r2, x, P, kl = f
            for i in range(kl + 1, k + 1):
                x = C @ x
                P = C @ P @ C.T
                P[0, 0] += q
                y = self._m(i)[c] - self._mu[c]
                S = P[0, 0] + r2
                K = P[:, 0] / S
                x = x + K * (y - x[0])
                P = P - np.outer(K, P[0])
            f[3], f[4], f[5] = x, P, k
            out.append(x)
        return np.stack(out, axis=1)

    def _traj(self, k: int) -> np.ndarray:
        """Quỹ đạo dự báo trên lưới mẫu đo tại t_k + jΔ, j=0..H, (H+1, 3)."""
        if self._cache_k == k:
            return self._cache
        if self._F is None or k * self.ds - self._t_fit >= self.refit:
            self._fit(k)
        h = self._filtered(k) if self.use_kf else self._hist(k, self.order)[::-1] - self._mu   # mới -> cũ
        tr = np.stack([self._F[c] @ h[:, c] for c in range(3)], axis=1) + self._mu
        self._cache_k, self._cache = k, tr
        return tr

    def forecast(self, t: float) -> Forecast:
        k = int(np.floor(t / self.ds + 1e-9))
        tr = self._traj(k)
        tg = (np.arange(tr.shape[0]) * self.ds) - (t - k * self.ds)          # thời gian lưới so với t
        z = np.interp(self.tau, tg, tr[:, 0])
        zd_g = np.gradient(tr[:, 0], self.ds)
        zdd_g = np.gradient(zd_g, self.ds)
        zd = np.interp(self.tau, tg, zd_g)
        zdd = np.interp(self.tau, tg, zdd_g)
        roll = np.interp(self.tau, tg, tr[:, 1])
        pitch = np.interp(self.tau, tg, tr[:, 2])
        c = self.cal
        if c is None:
            ez = ezd = eang = np.zeros_like(self.tau)
        else:
            ez, ezd = np.interp(self.tau, c["tau"], c["z"]), np.interp(self.tau, c["tau"], c["zd"])
            eang = np.interp(self.tau, c["tau"], np.maximum(c["roll"], c["pitch"]))
        return Forecast(t0=t, tau=self.tau, z=z, zd=zd, zdd=zdd, ez=ez, ezd=ezd + 1e-3,
                        roll=roll, pitch=pitch, eang=eang)


def cal_path(cfg: dict) -> Path:
    a = cfg["predictor"].get("ar", {})
    n = cfg["sea"]["n_components"]
    typ = cfg["predictor"].get("type", "ar")
    pre = "" if typ == "ar" else f"{typ}-{cfg['predictor'].get('nn', {}).get('arch', 'mlp')}_"
    return ROOT / "data" / "predictor" / f"conformal_{pre}{cfg['sea']['name']}_n{n}_eps{a.get('eps', 0.05)}.json"


def make_predictor(cfg: dict, deck, rng, cal=None, use_cal: bool = True):
    """Tạo bộ dự báo theo predictor.type: 'oracle' | 'ar' | 'nn'. use_cal=False: dải 0 (để hiệu chỉnh conformal)."""
    typ = cfg["predictor"].get("type", "oracle")
    if typ == "oracle":
        from .predictor import OraclePredictor
        return OraclePredictor(deck, cfg, rng)
    kw = dict(cal=cal) if use_cal else dict(cal={})
    if typ == "ar":
        pr = ARPredictor(deck, cfg, rng, **kw)
    elif typ == "nn":
        from .nn_predictor import NNPredictor
        pr = NNPredictor(deck, cfg, rng, **kw)
    else:
        raise ValueError(typ)
    if not use_cal:
        pr.cal = None
    return pr


_CAL = {}


def load_calibration(cfg: dict) -> dict | None:
    pth = cal_path(cfg)
    if pth not in _CAL:
        _CAL[pth] = ({k: np.asarray(v) for k, v in json.loads(pth.read_text()).items() if k != "meta"}
                     if pth.exists() else None)
    return _CAL[pth]
