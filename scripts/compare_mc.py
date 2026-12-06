"""Bảng so sánh gọn nhiều lần chạy MC (dùng cho M12 công bằng, M13 ablation).
Mỗi dòng = (nhãn, thư mục kết quả, tên arbiter); chỉ số trung bình theo 4 kiểu phi công, tách theo SS.
Dùng: python scripts/compare_mc.py --out results/<dir>/compare.md  "nhãn=dir:arbiter" ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

P = ["normal", "hasty", "hesitant", "dropout"]
SEAS = ["ss3", "ss4", "ss5"]
METRICS = [("hard", "chạm cứng %", 100, ".1f"), ("pilot_landed", "phi công tự hạ %", 100, ".0f"),
           ("landed", "hạ được %", 100, ".0f"), ("t_td", "t hạ (s)", 1, ".0f"),
           ("switches", "số lần giành", 1, ".1f"), ("max_du", "max Δu (m/s²)", 1, ".2f")]


def load(spec):
    lab, rest = spec.split("=", 1)
    d, arb = rest.rsplit(":", 1)
    return lab, json.loads((Path(d) / "summary.json").read_text()), arb


def cell(S, arb, sea, key, scale, fmt, pilots=P):
    vals = [S[f"{sea}/{p}/{arb}"][key][0] for p in pilots if f"{sea}/{p}/{arb}" in S]
    if key == "max_du":
        return format(max(vals), fmt)       # bước nhảy lớn nhất: lấy max qua phi công (trung bình mỗi cấu hình)
    return format(scale * float(np.nanmean(vals)), fmt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot", default=None, help="chỉ một kiểu phi công")
    a = ap.parse_args()
    pilots = [a.pilot] if a.pilot else P
    rows = [load(s) for s in a.specs]
    md = [f"Trung bình theo phi công: {', '.join(pilots)} (max Δu: lớn nhất qua phi công). Ô = SS3 / SS4 / SS5.\n",
          "| biến thể | " + " | ".join(m[1] for m in METRICS) + " |", "|---" * (len(METRICS) + 1) + "|"]
    for lab, S, arb in rows:
        md.append(f"| {lab} | " + " | ".join(
            " / ".join(cell(S, arb, s, k, sc, f, pilots) for s in SEAS) for k, _, sc, f in METRICS) + " |")
    txt = "\n".join(md) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(txt)
    print(txt)
