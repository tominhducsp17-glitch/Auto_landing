"""M17 — Hiệu chỉnh conformal cho bộ dự báo AR: lượng tử (1−ε) của |sai số| theo từng tầm τ (split conformal,
trên các seed hiệu chỉnh tách biệt với seed thí nghiệm), rồi kiểm độ phủ trên seed giữ lại.
Dùng: python scripts/calibrate_predictor.py [--type ar|nn --arch mlp|gru] --n-comp 50 [--eps 0.05 0.2] [--n-cal 40] [--n-test 20]
Lưu: data/predictor/conformal_<sea>_n<N>_eps<ε>.json
"""
import argparse
import json

import numpy as np

from autoland.config import load_config
from autoland.deck.ar_predictor import cal_path, make_predictor
from autoland.deck.motion import DeckMotion
from autoland.sim.episode import episode_rngs

KEYS = ("z", "zd", "roll", "pitch")


def residuals(cfg, seeds, t_end=90.0, every=0.5):
    E = []
    for s in seeds:
        rd, rp, _, _ = episode_rngs(s)
        deck = DeckMotion.from_config(cfg, rd)
        pr = make_predictor(cfg, deck, rp, use_cal=False)
        for t in np.arange(0.0, t_end, every):
            fc = pr.forecast(t)
            st = deck.state(t + fc.tau)
            E.append(np.abs(np.stack([fc.z - st.z, fc.zd - st.zd, fc.roll - st.roll, fc.pitch - st.pitch])))
    return np.array(E), fc.tau          # (N, 4, K)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-comp", type=int, default=50)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05])
    ap.add_argument("--n-cal", type=int, default=40)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--seas", default="ss3,ss4,ss5")
    ap.add_argument("--type", default="ar", choices=["ar", "nn"])
    ap.add_argument("--arch", default="mlp")
    a = ap.parse_args()
    for sea in a.seas.split(","):
        cfg = load_config(overrides={"sea_state": sea, "sea_override": {"n_components": a.n_comp},
                                     "predictor": {"type": a.type, "nn": {"arch": a.arch}}})
        Ec, tau = residuals(cfg, range(100_000, 100_000 + a.n_cal))
        Et, _ = residuals(cfg, range(200_000, 200_000 + a.n_test))
        n = Ec.shape[0]
        for eps in a.eps:
            lvl = min(1.0, np.ceil((n + 1) * (1 - eps)) / n)
            q = np.quantile(Ec, lvl, axis=0)                    # (4, K)
            cov = (Et <= q[None]).mean(0)                       # độ phủ trên seed giữ lại, (4, K)
            cfg["predictor"]["ar"]["eps"] = eps
            out = {"tau": tau.tolist(), **{k: q[i].tolist() for i, k in enumerate(KEYS)},
                   "meta": {"sea": sea, "n_comp": a.n_comp, "eps": eps, "n_cal_samples": int(n),
                            "coverage_test_min": {k: float(cov[i, 1:].min()) for i, k in enumerate(KEYS)},
                            "coverage_test_mean": {k: float(cov[i, 1:].mean()) for i, k in enumerate(KEYS)}}}
            pth = cal_path(cfg)
            pth.parent.mkdir(parents=True, exist_ok=True)
            pth.write_text(json.dumps(out))
            i1, i3 = int(round(1 / (tau[1] - tau[0]))), int(round(3 / (tau[1] - tau[0])))
            print(f"{sea} eps={eps}: dải z @1s/3s = {q[0, i1]:.3f}/{q[0, i3]:.3f} m, pitch @1s/3s = "
                  f"{np.rad2deg(q[3, i1]):.2f}/{np.rad2deg(q[3, i3]):.2f}°; độ phủ test (TB) "
                  + ", ".join(f"{k} {out['meta']['coverage_test_mean'][k]:.3f}" for k in KEYS) + f" -> {pth.name}")
