"""Vẽ 1 episode: độ cao drone/sàn, lệnh, α, biên. Dùng: python scripts/plot_episode.py --arbiter autopilot_only --seed 0 --sea ss4"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from autoland.config import load_config, make_result_dir
from autoland.sim.factory import make_arbiter, make_pilot
from autoland.sim.episode import run_episode

ap = argparse.ArgumentParser()
ap.add_argument("--arbiter", default="autopilot_only")
ap.add_argument("--pilot", default="normal")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--sea", default="ss4")
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = load_config(overrides={"sea_state": a.sea})
r = run_episode(cfg, a.seed, make_arbiter(a.arbiter, cfg), make_pilot(a.pilot, cfg), log=True)
L = r["log"]
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
ax[0].plot(L["t"], L["z"], label="drone z")
ax[0].plot(L["t"], L["z_pad"], label="điểm đáp z")
ax[0].set_ylabel("m"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[1].plot(L["t"], L["u_pilot"], lw=.8, label="u phi công")
ax[1].plot(L["t"], L["u_auto"], lw=.8, label="u autopilot")
ax[1].plot(L["t"], L["u"], "k", lw=1, label="u áp dụng")
ax[1].set_ylabel("m/s²"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[2].plot(L["t"], L["alpha"], label="α")
ax[2].plot(L["t"], L["margin"], label="biên")
ax[2].fill_between(L["t"], -0.5, -0.5 + 0.4 * L["quiet"], color="#00b894", alpha=.4, label="sàn yên (thật)")
ax[2].fill_between(L["t"], -1.0, -1.0 + 0.4 * L["cue"], color="#257de0", alpha=.5, label="GO")
ax[2].set_xlabel("t [s]"); ax[2].legend(); ax[2].grid(alpha=.3)
fig.suptitle(f"{a.arbiter} / {a.pilot} / {a.sea} / seed {a.seed}: landed={r['landed']} "
             f"v_close={r['v_close']:.2f} quiet={r['quiet_td']} hard={r['hard']}")
fig.tight_layout()
out = Path(a.out) if a.out else make_result_dir(f"episode_{a.arbiter}_{a.pilot}_{a.sea}_s{a.seed}", cfg) / "episode.png"
fig.savefig(out, dpi=120)
print(out)
