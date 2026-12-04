"""Vẽ kết quả Monte Carlo từ summary.json: lưới nhỏ (hàng = chỉ số, cột = sea state), cột nhóm theo phi công.
Dùng: python scripts/plot_mc.py results/<ngày>_mc_base
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# palette tham chiếu (dataviz skill), thứ tự cố định theo arbiter
COLORS = {"pilot_only": "#257de0", "threshold": "#f47230", "cbf": "#00b894",
          "recoverable": "#f2a600", "autopilot_only": "#ee7fac"}
LABELS = {"pilot_only": "(a) phi công thuần", "threshold": "(b) chuyển cứng", "cbf": "(b′) CBF không dự báo",
          "recoverable": "(c) đề xuất", "autopilot_only": "(d) autopilot thuần"}
METRICS = [("hard", "Chạm cứng (%)", 100), ("int_alpha", "∫α dt (s) — mức can thiệp", 1),
           ("max_du", "Bước nhảy lệnh lớn nhất (m/s²)", 1), ("t_td", "Thời gian hạ (s)", 1)]

d = Path(sys.argv[1])
S = json.loads((d / "summary.json").read_text())
keys = [k.split("/") for k in S]
seas = sorted({k[0] for k in keys}); pilots = list(dict.fromkeys(k[1] for k in keys))
arbs = [a for a in COLORS if any(k[2] == a for k in keys)]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666", "ytick.color": "#666"})
fig, axes = plt.subplots(len(METRICS), len(seas), figsize=(4.2 * len(seas), 2.6 * len(METRICS)), squeeze=False)
w = 0.8 / len(arbs)
x = np.arange(len(pilots))
for i, (m, title, sc) in enumerate(METRICS):
    for j, sea in enumerate(seas):
        ax = axes[i, j]
        for k, a in enumerate(arbs):
            vals = [S[f"{sea}/{p}/{a}"][m] for p in pilots]
            mid = np.array([v[0] for v in vals]) * sc
            lo = mid - np.array([v[1] for v in vals]) * sc
            hi = np.array([v[2] for v in vals]) * sc - mid
            ax.bar(x + (k - (len(arbs) - 1) / 2) * w, mid, w, color=COLORS[a], edgecolor="white", linewidth=1.5,
                   label=LABELS[a], yerr=[lo, hi], error_kw=dict(ecolor="#666", lw=0.8, capsize=0))
        ax.set_xticks(x, pilots)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if j == 0:
            ax.set_ylabel(title, fontsize=8.5)
        if i == 0:
            ax.set_title(sea.upper(), color="#191919")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=len(arbs), frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96))
out = d / "mc_overview.png"
fig.savefig(out, dpi=140)
print(out)
