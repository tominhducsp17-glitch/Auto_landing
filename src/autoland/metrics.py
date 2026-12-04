"""Tổng hợp chỉ số + khoảng tin cậy 95% (Wilson cho tỉ lệ, bootstrap cho đại lượng liên tục)."""
from __future__ import annotations

import math

import numpy as np

RATE_KEYS = ["hard", "hard_v", "hard_q", "success", "landed", "pilot_landed"]
CONT_KEYS = ["v_close", "t_td", "switches", "int_alpha", "int_dev", "max_du"]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def boot_mean(x, n_boot: int = 2000, seed: int = 0):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if x.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n_boot, x.size)).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(results: list[dict]) -> dict:
    n = len(results)
    out = {"n": n}
    for k in RATE_KEYS:
        out[k] = wilson(int(sum(bool(r[k]) for r in results)), n)
    for k in CONT_KEYS:
        vals = [r[k] for r in results if (k not in ("v_close", "t_td") or r["landed"])]
        out[k] = boot_mean(vals)
    return out
