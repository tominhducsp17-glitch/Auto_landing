"""M18 — Dữ liệu cho bộ dự báo mạng nơ-ron (dùng chung cho notebook Colab và đánh giá trên máy).

Mỗi mẫu: đầu vào = L số đo có nhiễu gần nhất (heave, roll, pitch) lấy mẫu dt_s; đích = chuyển động THẬT tại
t_k + j·dt_s, j = 0..H (j = 0 là trạng thái hiện tại đã khử nhiễu). Chuẩn hoá theo trung bình / độ lệch chuẩn của
`fit_window` giây số đo trước đó (giống ARPredictor), để một mô hình dùng chung cho mọi cấp sóng.
"""
from __future__ import annotations

import numpy as np

from ..config import load_config
from .motion import DeckMotion
from ..sim.episode import episode_rngs


def nn_dims(cfg: dict) -> tuple[int, int, float]:
    """(L đầu vào, H tầm ra theo số bước, dt_s) — khớp với ARPredictor."""
    a = cfg["predictor"].get("ar", {})
    ds = a.get("dt_s", 0.25)
    L = cfg["predictor"].get("nn", {}).get("input_len", 48)
    H = int(np.ceil((cfg["predictor"]["horizon"] + ds) / ds)) + 1
    return L, H, ds


def series(cfg: dict, seed: int, T: float, rng_noise: np.random.Generator):
    """Chuỗi số đo có nhiễu và chuỗi thật (n, 3) trên t ∈ [−fit_window, T), bước dt_s, cho sàn của seed."""
    a = cfg["predictor"].get("ar", {})
    ds, win = a.get("dt_s", 0.25), a.get("fit_window", 180.0)
    rd, _, _, _ = episode_rngs(seed)
    deck = DeckMotion.from_config(cfg, rd)
    t = np.arange(-win, T, ds)
    st = deck.state(t)
    true = np.stack([st.z, st.roll, st.pitch], axis=1)
    sig = np.array([a.get("noise_z", 0.005), np.deg2rad(a.get("noise_ang_deg", 0.02)),
                    np.deg2rad(a.get("noise_ang_deg", 0.02))])
    meas = true + sig * rng_noise.standard_normal(true.shape)
    return meas, true


def windows(cfg: dict, seed: int, T: float = 600.0, stride: int = 4, rng_noise=None):
    """Các mẫu (X (n, L, 3), Y (n, H+1, 3)) đã chuẩn hoá theo cửa sổ fit_window phía trước."""
    L, H, ds = nn_dims(cfg)
    win = int(cfg["predictor"].get("ar", {}).get("fit_window", 180.0) / ds)
    rng_noise = rng_noise or np.random.default_rng(seed + 7_777_777)
    meas, true = series(cfg, seed, T, rng_noise)
    X, Y = [], []
    for k in range(win, len(meas) - H - 1, stride):
        hist = meas[k - win + 1:k + 1]
        mu, sd = hist.mean(0), hist.std(0) + 1e-9
        X.append((meas[k - L + 1:k + 1] - mu) / sd)
        Y.append((true[k:k + H + 1] - mu) / sd)
    return np.asarray(X, np.float32), np.asarray(Y, np.float32)


def dataset(seeds, seas=("ss3", "ss4", "ss5"), n_comps=(50,), T: float = 600.0, stride: int = 4):
    """Gộp nhiều sàn (seed × cấp sóng × số thành phần)."""
    Xs, Ys = [], []
    for sea in seas:
        for nc in n_comps:
            cfg = load_config(overrides={"sea_state": sea, "sea_override": {"n_components": nc}})
            for s in seeds:
                X, Y = windows(cfg, s, T, stride)
                Xs.append(X)
                Ys.append(Y)
    return np.concatenate(Xs), np.concatenate(Ys)
