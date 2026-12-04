"""M10 — Cùng seed, cùng phi công: so kết cục 3D (MuJoCo) với 1D.
Kết cục = (hạ được, chạm cứng, phi công tự hạ). Dùng: python scripts/check_3d_vs_1d.py --n 50 --sea ss4
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np

from autoland.config import load_config, make_result_dir
from autoland.sim.episode import run_episode
from autoland.sim.factory import make_arbiter, make_pilot

KEYS = ("landed", "hard", "pilot_landed")


def one(args):
    arb, pil, sea, seed, backend = args
    cfg = load_config(overrides={"sea_state": sea})
    r = run_episode(cfg, seed, make_arbiter(arb, cfg), make_pilot(pil, cfg), backend=backend)
    return {k: (bool(r[k]) if k in KEYS else float(r[k])) for k in KEYS + ("t_td", "v_close", "switches")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--sea", default="ss4")
    ap.add_argument("--arbiters", default="recoverable,threshold,cbf,autopilot_only")
    ap.add_argument("--pilots", default="normal,hasty")
    a = ap.parse_args()
    cfg = load_config(overrides={"sea_state": a.sea})
    d = make_result_dir(f"M10_3d_vs_1d_{a.sea}", {**cfg, "check": vars(a)})
    combos = [(arb, pil) for arb in a.arbiters.split(",") for pil in a.pilots.split(",")]
    jobs = [(arb, pil, a.sea, s, b) for arb, pil in combos for s in range(a.n) for b in ("1d", "3d")]
    t0 = time.time()
    with Pool(14) as pool:
        R = pool.map(one, jobs, chunksize=4)
    res = {}
    lines = ["| arbiter | phi công | khớp kết cục | chạm cứng 1D | chạm cứng 3D | phi công tự hạ 1D | 3D | t hạ 1D (TB) | 3D | v khép 1D | 3D |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    i = 0
    for arb, pil in combos:
        r1, r3 = [], []
        for s in range(a.n):
            r1.append(R[i]); r3.append(R[i + 1]); i += 2
        match = np.mean([all(x[k] == y[k] for k in KEYS) for x, y in zip(r1, r3)])
        f = lambda rs, k: np.mean([x[k] for x in rs])
        fn = lambda rs, k: np.nanmean([x[k] for x in rs if x["landed"]]) if any(x["landed"] for x in rs) else float("nan")
        res[f"{arb}/{pil}"] = dict(match=match)
        lines.append(f"| {arb} | {pil} | {100 * match:.0f}% | {100 * f(r1, 'hard'):.0f}% | {100 * f(r3, 'hard'):.0f}% | "
                     f"{100 * f(r1, 'pilot_landed'):.0f}% | {100 * f(r3, 'pilot_landed'):.0f}% | {fn(r1, 't_td'):.1f} | {fn(r3, 't_td'):.1f} | "
                     f"{fn(r1, 'v_close'):.2f} | {fn(r3, 'v_close'):.2f} |")
    tot = np.mean([v["match"] for v in res.values()])
    txt = f"# M10 — 3D vs 1D, {a.sea}, {a.n} seed/cấu hình ({time.time() - t0:.0f} s)\n\nKhớp kết cục trung bình: **{100 * tot:.0f}%**\n\n" + "\n".join(lines) + "\n"
    (d / "summary.md").write_text(txt)
    (d / "summary.json").write_text(json.dumps(res, indent=1))
    print(txt)
    print(d)
