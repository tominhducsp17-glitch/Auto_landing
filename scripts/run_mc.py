"""M7 — Monte Carlo 1D: arbiter × phi công × sea state × n lần. Cùng seed giữa các arbiter (so sánh cặp).
Dùng: python scripts/run_mc.py --name mc_base [--n 500] [--set key=val ...]
Kết quả: results/<ngày>_<name>/ {config_used.yaml, raw.json, summary.json, summary.md}
--merge-from <dir>: lấy raw.json cũ, thay phần của các arbiter vừa chạy lại (giữ phần còn lại).
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from multiprocessing import Pool

import yaml

from autoland.config import load_config, make_result_dir
from autoland.metrics import summarize
from autoland.sim.episode import run_episode
from autoland.sim.factory import make_arbiter, make_pilot


def parse_set(items):
    ov = {}
    for it in items or []:
        k, v = it.split("=", 1)
        d = ov
        ks = k.split(".")
        for kk in ks[:-1]:
            d = d.setdefault(kk, {})
        d[ks[-1]] = yaml.safe_load(v)
    return ov


_MJ = {}


def one(args):
    arb, pil, sea, seed, ov, *rest = args
    backend = rest[0] if rest else "1d"
    cfg = load_config(overrides={**ov, "sea_state": sea})
    model = None
    if backend == "3d":                     # dựng model MuJoCo 1 lần mỗi tiến trình (sàn lái động học nên dùng chung được)
        if "m" not in _MJ:
            import mujoco
            from autoland.mj.scene import build_xml
            _MJ["m"] = mujoco.MjModel.from_xml_string(build_xml(cfg))
        model = _MJ["m"]
    r = run_episode(cfg, seed, make_arbiter(arb, cfg), make_pilot(pil, cfg), backend=backend, mj_model=model)
    r.update(arbiter=arb, pilot=pil, sea=sea)
    return {k: (bool(v) if hasattr(v, "dtype") and v.dtype == bool else v) for k, v in r.items()}


FMT_RATE = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
FMT_CONT = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mc_base")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--arbiters", default=None)
    ap.add_argument("--pilots", default=None)
    ap.add_argument("--seas", default=None)
    ap.add_argument("--set", nargs="*")
    ap.add_argument("--merge-from", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--backend", default="1d", choices=["1d", "3d"])
    a = ap.parse_args()
    ov = parse_set(a.set)
    cfg = load_config(overrides=ov)
    mc = cfg["mc"]
    n = a.n or mc["n_runs"]
    arbs = a.arbiters.split(",") if a.arbiters else mc["arbiters"]
    pils = a.pilots.split(",") if a.pilots else mc["pilots"]
    seas = a.seas.split(",") if a.seas else mc["sea_states"]
    d = make_result_dir(a.name, {**cfg, "mc_run": {"n": n, "arbiters": arbs, "pilots": pils, "seas": seas, "overrides": ov, "backend": a.backend}})
    jobs = [(arb, pil, sea, s, ov, a.backend) for sea, pil, arb in itertools.product(seas, pils, arbs) for s in range(n)]
    t0 = time.time()
    R, step = [], max(1, len(jobs) // 40)
    with Pool(a.workers or mc["workers"]) as pool:
        for r in pool.imap_unordered(one, jobs, chunksize=10 if a.backend == "1d" else 1):
            R.append(r)
            k = len(R)
            if k % step == 0 or k == len(jobs):
                el = time.time() - t0
                eta = el / k * (len(jobs) - k)
                bar = "#" * int(30 * k / len(jobs))
                print(f"\r[{bar:<30}] {k}/{len(jobs)}  {el:.0f}s  ETA {eta:.0f}s", end="", file=sys.stderr, flush=True)
    print(f"\n{len(R)} episodes in {time.time()-t0:.0f}s", flush=True)
    if a.merge_from:
        old = json.loads((Path(a.merge_from) / "raw.json").read_text())
        R = [r for r in old if r["arbiter"] not in arbs] + R
        arbs = list(dict.fromkeys(r["arbiter"] for r in old)) + [x for x in arbs if x not in {r["arbiter"] for r in old}]
        pils = list(dict.fromkeys(r["pilot"] for r in old)); seas = list(dict.fromkeys(r["sea"] for r in old))
        print(f"merged with {a.merge_from}: {len(R)} episodes")
    (d / "raw.json").write_text(json.dumps(R))
    summ = {}
    lines = ["| SS | phi công | arbiter | chạm cứng % | loại v % | loại yên % | hạ được % | phi công tự hạ % | v_khép | t hạ (s) | số lần giành | ∫α (s) | ∫\\|u−u_p\\| | max Δu |",
             "|" + "---|" * 14]
    for sea, pil, arb in itertools.product(seas, pils, arbs):
        S = summarize([r for r in R if r["arbiter"] == arb and r["pilot"] == pil and r["sea"] == sea])
        summ[f"{sea}/{pil}/{arb}"] = S
        lines.append(f"| {sea} | {pil} | {arb} | {FMT_RATE(S['hard'])} | {100*S['hard_v'][0]:.1f} | {100*S['hard_q'][0]:.1f} | "
                     f"{100*S['landed'][0]:.1f} | {100*S['pilot_landed'][0]:.1f} | {S['v_close'][0]:.2f} | {FMT_CONT(S['t_td'])} | "
                     f"{S['switches'][0]:.2f} | {FMT_CONT(S['int_alpha'])} | {S['int_dev'][0]:.1f} | {S['max_du'][0]:.2f} |")
    (d / "summary.json").write_text(json.dumps(summ, indent=1))
    (d / "summary.md").write_text(f"# {a.name} — n={n}/cấu hình, CI 95%\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(d)
