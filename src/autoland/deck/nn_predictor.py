"""M18 — Bộ dự báo mạng nơ-ron (huấn luyện trên Colab bằng torch, suy luận ở đây bằng numpy, không cần torch).

Cùng giao diện / số đo / dải conformal như ARPredictor; chỉ thay cách tạo quỹ đạo dự báo:
đầu vào L số đo gần nhất (chuẩn hoá theo 180 s trước), đầu ra quỹ đạo thật j = 0..H (đã khử nhiễu).
Kiến trúc hỗ trợ: 'mlp' (Linear-ReLU…-Linear) và 'gru' (GRU 1 lớp → Linear), trọng số trong data/predictor/nn_<arch>.npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .ar_predictor import ROOT, ARPredictor


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyNet:
    def __init__(self, path: Path):
        w = np.load(path)
        self.arch = str(w["arch"])
        self.w = {k: w[k].astype(np.float64) for k in w.files if k != "arch"}

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x (L, 3) đã chuẩn hoá -> (H+1, 3)."""
        w = self.w
        if self.arch == "mlp":
            h = x.reshape(-1)
            i = 0
            while f"W{i}" in w:
                h = w[f"W{i}"] @ h + w[f"b{i}"]
                if f"W{i + 1}" in w:
                    h = np.maximum(h, 0.0)
                i += 1
            return h.reshape(-1, 3)
        if self.arch == "gru":                     # công thức torch.nn.GRU (thứ tự cổng r, z, n)
            Wih, Whh, bih, bhh = w["Wih"], w["Whh"], w["bih"], w["bhh"]
            n = Whh.shape[1]
            h = np.zeros(n)
            for xt in x:
                gi, gh = Wih @ xt + bih, Whh @ h + bhh
                r = _sig(gi[:n] + gh[:n])
                z = _sig(gi[n:2 * n] + gh[n:2 * n])
                c = np.tanh(gi[2 * n:] + r * gh[2 * n:])
                h = (1 - z) * c + z * h
            return (w["Wo"] @ np.concatenate([h, x[-1]]) + w["bo"]).reshape(-1, 3)
        raise ValueError(self.arch)


_NETS = {}


class NNPredictor(ARPredictor):
    def __init__(self, deck, cfg, rng, cal=None):
        nn = cfg["predictor"].get("nn", {})
        self.L = nn.get("input_len", 48)
        self.arch = nn.get("arch", "mlp")
        pth = ROOT / "data" / "predictor" / f"nn_{self.arch}.npz"
        if pth not in _NETS:
            _NETS[pth] = NumpyNet(pth)
        self.net = _NETS[pth]
        super().__init__(deck, cfg, rng, cal)

    def _traj(self, k: int) -> np.ndarray:
        if self._cache_k == k:
            return self._cache
        hist = self._hist(k, int(self.win / self.ds))
        mu, sd = hist.mean(0), hist.std(0) + 1e-9
        y = self.net((hist[-self.L:] - mu) / sd)
        tr = y[:self.H + 1] * sd + mu
        self._cache_k, self._cache = k, tr
        return tr
