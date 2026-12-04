"""Thống kê nhanh: python scripts/quick_stats.py --arbiter pilot_only --pilots normal,hasty --sea ss4 --n 100"""
import argparse
import time
from multiprocessing import Pool

import numpy as np

from autoland.config import load_config
from autoland.sim.episode import run_episode
from autoland.sim.factory import make_arbiter, make_pilot


def one(args):
    arb, pil, sea, seed, ov = args
    cfg = load_config(overrides={"sea_state": sea, **ov})
    r = run_episode(cfg, seed, make_arbiter(arb, cfg), make_pilot(pil, cfg))
    return r


def summarize(R):
    L = [r for r in R if r["landed"]]
    f = lambda k: np.mean([r[k] for r in R])
    vc = [r["v_close"] for r in L] or [np.nan]
    return (f"landed={f('landed'):.2f} pilotLanded={f('pilot_landed'):.2f} hard={f('hard'):.3f} (v={f('hard_v'):.3f}, q={f('hard_q'):.3f}) "
            f"vclose med={np.median(vc):.2f} p95={np.percentile(vc,95):.2f} t_td={np.nanmedian([r['t_td'] for r in R]):.1f} "
            f"sw={f('switches'):.2f} ∫α={f('int_alpha'):.1f} ∫|Δu|={f('int_dev'):.1f} maxΔu={f('max_du'):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arbiter", default="pilot_only")
    ap.add_argument("--pilots", default="normal,hasty,hesitant,dropout")
    ap.add_argument("--sea", default="ss4")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--workers", type=int, default=14)
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        for arb in a.arbiter.split(","):
            for pil in a.pilots.split(","):
                t0 = time.time()
                R = pool.map(one, [(arb, pil, a.sea, s, {}) for s in range(a.n)])
                print(f"{arb:15s} {pil:9s} {a.sea} n={a.n}: {summarize(R)}  [{time.time()-t0:.0f}s]", flush=True)
