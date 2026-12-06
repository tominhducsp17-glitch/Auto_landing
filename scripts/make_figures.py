"""Bộ hình cho báo cáo / bài báo (Pha 4). Vẽ từ các kết quả đã có trong results/ + vài episode chạy lại có log.
Dùng: python scripts/make_figures.py --out results/<ngày>_figures
Quy ước màu: (c) = xanh (nhấn), (b) = xám đậm, các phương pháp khác = xám nhạt; cam nhạt = autopilot giữ quyền.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autoland.config import load_config
from autoland.deck.ar_predictor import make_predictor
from autoland.deck.motion import DeckMotion
from autoland.safety.recoverable import SafetyParams, rollout_margin
from autoland.sim.episode import episode_rngs, run_episode
from autoland.sim.factory import make_arbiter, make_pilot

C_C, C_B, C_GREY, C_AUTO, C_BAD = "#1f6fd1", "#3a3a3a", "#9a9a9a", "#f2a65a", "#c0392b"
MAIN = {"sea_override": {"n_components": 50}, "predictor": {"type": "ar", "ar": {"eps": 0.2}}, "safety": {"band_scale": 1.0}}
R = Path("results")
V5 = R / "2026-12-06_mc_v5_ar_eps0.2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11})
P4 = ["normal", "hasty", "hesitant", "dropout"]
SEAS = ["ss3", "ss4", "ss5"]
SEA_LAB = {"ss3": "SS3", "ss4": "SS4", "ss5": "SS5"}


def cfg_for(sea, **extra):
    ov = json.loads(json.dumps(MAIN))
    ov["sea_state"] = sea
    for k, v in extra.items():
        ov.setdefault(k, {}).update(v)
    return load_config(overrides=ov)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


# ---------------------------------------------------------------- F1: giải phẫu một lần hạ
def fig_episode(out, pilot, sea, seed, name, title):
    cfg = cfg_for(sea)
    L = {}
    for arb in ("threshold", "recoverable"):
        r = run_episode(cfg, seed, make_arbiter(arb, cfg), make_pilot(pilot, cfg), log=True)
        L[arb] = r
    fig, ax = plt.subplots(4, 2, figsize=(11, 7.4), sharex="col",
                           gridspec_kw={"height_ratios": [2.2, 0.8, 1.2, 1.2]})
    for j, (arb, lab, col) in enumerate([("threshold", "(b) chuyển cứng theo ngưỡng", C_B), ("recoverable", "(c) đề xuất", C_C)]):
        r = L[arb]
        g = r["log"]
        t, a = g["t"], g["alpha"]
        h = g["z"] - g["z_pad"]
        ax0 = ax[0, j]
        auto = a > 0.5
        for k in range(4):
            ax[k, j].fill_between(t, 0, 1, where=auto, transform=ax[k, j].get_xaxis_transform(), color=C_AUTO, alpha=0.25, lw=0)
        ax0.plot(t, g["z_pad"], color=C_GREY, lw=1.2, label="mặt sàn (heave)")
        ax0.plot(t, g["z"], color=col, lw=1.8, label="drone (chân càng)")
        nq = g["quiet"] < 0.5
        ax0.fill_between(t, g["z_pad"].min() - 0.3, g["z_pad"], where=nq, color=C_BAD, alpha=0.12, lw=0, label="sàn đang lắc")
        hard = r["hard"]
        ax0.plot([r["t_td"]], [np.interp(r["t_td"], t, g["z_pad"])], marker="X" if hard else "o", ms=11,
                 color=C_BAD if hard else "#2e8b57", zorder=5)
        ax0.set_title(f"{lab}\nchạm {r['v_close']:.2f} m/s — {'CHẠM CỨNG' if hard else 'chạm mềm'}"
                      f" · {r['switches']} lần giành quyền · {'phi công tự hạ' if r['pilot_landed'] else 'autopilot hạ'}",
                      color=C_BAD if hard else "black", fontsize=10)
        ax0.set_ylim(g["z_pad"].min() - 0.3, min(g["z"].max(), 3.5) + 0.2)
        if j == 0:
            ax0.set_ylabel("độ cao (m)")
            ax0.legend(loc="upper right", fontsize=8, frameon=False)
        ax[1, j].plot(t, a, color=col, lw=1.5)
        ax[1, j].set_ylim(-0.05, 1.05)
        ax[1, j].set_yticks([0, 1], ["phi công", "autopilot"])
        ax[2, j].plot(t, -(g["vz"] - np.gradient(g["z_pad"], t)), color=col, lw=1.3)
        ax[2, j].axhline(1.0, color=C_BAD, ls="--", lw=1)
        ax[2, j].set_ylim(-0.8, 2.2)
        if j == 0:
            ax[2, j].set_ylabel("tốc độ khép (m/s)")
        ax[3, j].plot(t, g["u_pilot"], color=C_GREY, lw=1, label="lệnh phi công")
        ax[3, j].plot(t, g["u"], color=col, lw=1.4, label="lệnh thực thi")
        if j == 0:
            ax[3, j].set_ylabel("gia tốc lực đẩy (m/s²)")
            ax[3, j].legend(loc="upper right", fontsize=8, frameon=False)
        if arb == "recoverable":
            cue = g["cue"] > 0.5
            ax[1, j].fill_between(t, 0, 1, where=cue, transform=ax[1, j].get_xaxis_transform(), color="#2e8b57", alpha=0.25, lw=0)
            ax[1, j].text(0.99, 0.5, "xanh lá = tín hiệu GO", transform=ax[1, j].transAxes, ha="right", fontsize=8, color="#2e8b57")
        ax[3, j].set_xlabel("thời gian (s)")
        ax[3, j].set_xlim(0, r["t_td"] + 1)
    fig.suptitle(title + "  (nền cam = autopilot giữ quyền)", fontweight="bold")
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- F2: lát cắt tập phục hồi được
def fig_recoverable_slice(out, sea="ss4", seed=7):
    cfg = cfg_for(sea)
    rd, rp, _, _ = episode_rngs(seed)
    deck = DeckMotion.from_config(cfg, rd)
    pred = make_predictor(cfg, deck, rp)
    p = SafetyParams.from_config(cfg, deck.roll_max, deck.pitch_max)
    rc = cfg["arbiters"]["recoverable"]
    # chọn 2 thời điểm: (A) sàn yên kéo dài ~2 s tới, (B) sàn sắp lắc trong ~1 s
    ts = np.arange(20, 120, 0.1)
    q = np.array([bool(deck.is_quiet(t)) for t in ts])
    def quiet_for(i, n):
        return q[i:i + n].all()
    tA = next(ts[i] for i in range(len(ts) - 40) if quiet_for(i, 30))
    tB = next(ts[i] for i in range(len(ts) - 40) if q[i] and q[i:i + 8].all() and not q[i + 10:i + 25].any())
    H = np.linspace(0.02, 3.0, 90)
    Vr = np.linspace(-3.0, 0.6, 90)
    g, vL = p.g, p.v_land
    a_eff = cfg["safety"]["brake_frac"] * (cfg["vehicle"]["u_max_g"] * g - g) - deck.acc_bound()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, t0, lab in [(axs[0], tA, "sàn được dự báo YÊN trong 3 s tới"), (axs[1], tB, "sàn được dự báo SẮP LẮC sau ~1 s")]:
        fc = pred.forecast(float(t0))
        st = deck.state(float(t0))
        M = np.zeros((len(H), len(Vr)))
        for i, h in enumerate(H):
            for k, vr in enumerate(Vr):
                z = float(st.z) + h
                vz = vr + float(st.zd)
                M[i, k], _ = rollout_margin(z, vz, g, 0.0, g, fc, p, 0.0, rc["tau_look"], rc["alpha_rate"])
        # biên theo từng cột vận tốc: độ cao thấp nhất mà từ đó trở lên đều phục hồi được (bỏ đảo lẻ do lưới rời rạc)
        ok = M >= 0
        bad = ~ok
        last = np.array([np.nonzero(bad[:, k])[0].max() if bad[:, k].any() else -1 for k in range(len(Vr))])
        hb = np.where(last < 0, 0.0, H[np.minimum(last + 1, len(H) - 1)])
        ax.fill_between(Vr, 0, hb, color="#f4d6d2", lw=0)
        ax.fill_between(Vr, hb, H[-1], color="#d6e6f7", lw=0)
        ax.plot(Vr, hb, color=C_C, lw=2)
        # biên dừng không dự báo (b′): h = (v² − v_L²)/(2 a_eff)
        vv = np.linspace(-3.0, -vL, 100)
        ax.plot(vv, (vv ** 2 - vL ** 2) / (2 * a_eff), color=C_B, ls="--", lw=1.6)
        ax.set_title(f"t = {t0:.1f} s: {lab}")
        ax.set_xlabel("vận tốc tương đối với sàn (m/s, âm = đang hạ)")
        ax.text(-2.9, 2.8, "phục hồi được", color=C_C, fontsize=9, va="top")
        ax.text(-2.9, 0.12, "không phục hồi được\n→ (c) giành quyền", color=C_BAD, fontsize=9)
    axs[0].set_ylabel("độ cao trên sàn (m)")
    axs[0].plot([], [], color=C_C, lw=2, label="biên tập phục hồi được của (c) (theo dự báo)")
    axs[0].plot([], [], color=C_B, ls="--", lw=1.6, label="biên dừng không dự báo (b′), cố định")
    axs[0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("Biên phục hồi được của (c) tính cả chuyển động sàn dự báo nên can thiệp sớm hơn biên dừng cố định (b′), và thay đổi theo từng thời điểm",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, out, "F2_recoverable_slice")


# ---------------------------------------------------------------- F3: dự báo + dải conformal
def fig_forecast(out, sea="ss4", seed=11, t0=60.0):
    cfg = cfg_for(sea)
    rd, rp, _, _ = episode_rngs(seed)
    deck = DeckMotion.from_config(cfg, rd)
    pred = make_predictor(cfg, deck, rp)
    fc = pred.forecast(t0)
    tt = t0 + fc.tau
    st = deck.state(tt)
    past = np.arange(t0 - 8, t0 + 1e-9, 0.05)
    sp = deck.state(past)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    ax[0].plot(past - t0, sp.z, color=C_GREY, lw=1.2, label="đã đo")
    ax[0].fill_between(fc.tau, fc.z - fc.ez, fc.z + fc.ez, color=C_C, alpha=0.18, lw=0, label="dải conformal (ε = 0,2)")
    ax[0].plot(fc.tau, fc.z, color=C_C, lw=1.8, label="dự báo AR")
    ax[0].plot(fc.tau, st.z, color="black", lw=1, ls=":", label="thực tế (chưa biết lúc dự báo)")
    ax[0].set_ylabel("heave (m)")
    ax[0].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
    lim = np.rad2deg(deck.pitch_max)
    pp = np.rad2deg(fc.pitch)
    ep = np.rad2deg(fc.eang)
    ax[1].plot(past - t0, np.rad2deg(sp.pitch), color=C_GREY, lw=1.2)
    ax[1].fill_between(fc.tau, pp - ep, pp + ep, color=C_C, alpha=0.18, lw=0)
    ax[1].plot(fc.tau, pp, color=C_C, lw=1.8)
    ax[1].plot(fc.tau, np.rad2deg(st.pitch), color="black", lw=1, ls=":")
    for s in (-1, 1):
        ax[1].axhline(s * lim, color=C_BAD, ls="--", lw=1)
    quiet = (np.abs(fc.roll) + fc.eang < deck.roll_max) & (np.abs(fc.pitch) + fc.eang < deck.pitch_max)
    for a_ in ax:
        a_.fill_between(fc.tau, 0, 1, where=quiet, transform=a_.get_xaxis_transform(), color="#2e8b57", alpha=0.10, lw=0)
        a_.axvline(0, color="black", lw=0.8)
    ax[1].text(5.9, lim * 1.05, "ngưỡng sàn yên ±1,5°", color=C_BAD, ha="right", fontsize=8, va="bottom")
    ax[1].set_ylabel("pitch (°)")
    ax[1].set_xlabel("thời gian so với lúc dự báo (s)  —  nền xanh lá = cửa sổ được dự báo yên kể cả dải bất định")
    fig.suptitle(f"Dự báo chuyển động sàn từ số đo có nhiễu (AR + conformal), biển cấp 4", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "F3_forecast_conformal")


# ---------------------------------------------------------------- F4: phân bố tốc độ chạm
def fig_touchdown(out):
    Rw = json.loads((V5 / "raw.json").read_text())
    arbs = [("pilot_only", "(a)"), ("cbf", "(b′)"), ("threshold", "(b)"), ("recoverable", "(c)"), ("autopilot_only", "(d)")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, sea in zip(axs, SEAS):
        data, cols = [], []
        for a, lab in arbs:
            v = np.array([r["v_close"] for r in Rw if r["arbiter"] == a and r["sea"] == sea and r["landed"]])
            data.append(np.clip(v, -0.2, 3.0))
            cols.append(C_C if a == "recoverable" else (C_B if a == "threshold" else C_GREY))
        parts = ax.violinplot(data, showextrema=False, widths=0.85)
        for b, c in zip(parts["bodies"], cols):
            b.set_facecolor(c)
            b.set_alpha(0.55)
        for i, v in enumerate(data):
            q1, med, q3 = np.percentile(v, [5, 50, 95])
            ax.vlines(i + 1, q1, q3, color="black", lw=1)
            ax.plot(i + 1, med, "o", color="white", mec="black", ms=4)
            hq = np.mean([(not r["quiet_td"]) for r in Rw if r["arbiter"] == arbs[i][0] and r["sea"] == sea and r["landed"]])
            ax.text(i + 1, 2.85, f"{100 * hq:.0f}%", ha="center", fontsize=8, color=C_BAD)
        ax.axhline(1.0, color=C_BAD, ls="--", lw=1)
        ax.set_xticks(range(1, 6), [l for _, l in arbs])
        ax.set_title(SEA_LAB[sea])
    axs[0].set_ylabel("tốc độ khép lúc chạm (m/s)")
    axs[0].text(0.6, 1.04, "ngưỡng chạm cứng 1,0 m/s", color=C_BAD, fontsize=8)
    axs[2].text(5.4, 2.85, "← % chạm khi sàn lắc", fontsize=8, color=C_BAD, va="center")
    fig.suptitle("Phân bố tốc độ chạm (5–95%, chấm = trung vị) — (c) chạm êm như autopilot, không có đuôi nguy hiểm",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, out, "F4_touchdown_velocity")


# ---------------------------------------------------------------- F5: theo kiểu phi công, có CI
def fig_by_pilot(out):
    S = json.loads((V5 / "summary.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
    w = 0.38
    for j, sea in enumerate(SEAS):
        for i, (key, ylab, sc) in enumerate([("hard", "chạm cứng (%)", 100), ("pilot_landed", "phi công tự hạ (%)", 100)]):
            ax = axs[i, j]
            for k, (a, col, lab) in enumerate([("threshold", C_B, "(b) chuyển cứng"), ("recoverable", C_C, "(c) đề xuất")]):
                m = np.array([S[f"{sea}/{p}/{a}"][key] for p in P4]) * sc
                x = np.arange(4) + (k - 0.5) * w
                ax.bar(x, m[:, 0], w, color=col, alpha=0.85, label=lab)
                ax.errorbar(x, m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt="none", ecolor="black", lw=0.8, capsize=2)
            ax.set_xticks(range(4), P4)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(SEA_LAB[sea])
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Theo từng kiểu phi công (500 lần hạ mỗi cột, thanh = khoảng tin cậy Wilson 95%)", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "F5_by_pilot")


# ---------------------------------------------------------------- F6: ablation
def fig_ablation(out):
    def avg(d, a, key):
        S = json.loads((d / "summary.json").read_text())
        return [100 * np.mean([S[f"{s}/{p}/{a}"][key][0] for p in P4]) for s in SEAS]
    def mdu(d, a):
        S = json.loads((d / "summary.json").read_text())
        return max(S[f"{s}/{p}/{a}"]["max_du"][0] for s in SEAS for p in P4)
    rows = [("(c) đầy đủ", R / "2026-12-06_M12_fair", "recoverable"),
            ("bỏ dự báo sàn", R / "2026-12-06_M13_abl_nopred", "recoverable"),
            ("bỏ dải bất định", R / "2026-12-06_M13_abl_noband", "recoverable"),
            ("bỏ pha trộn α", R / "2026-12-06_M13_abl_noblend", "recoverable"),
            ("bỏ tín hiệu GO", R / "2026-12-06_M13_abl_nocue", "recoverable"),
            ("bỏ phân loại lý do", R / "2026-12-06_M13_abl_noreason", "recoverable"),
            ("(b+) ngưỡng + GO + 60 s", R / "2026-12-06_mc_v4", "threshold_plus")]
    labs = [r[0] for r in rows]
    hard5 = [avg(d, a, "hard")[2] for _, d, a in rows]
    selfm = [np.mean(avg(d, a, "pilot_landed")) for _, d, a in rows]
    du = [mdu(d, a) for _, d, a in rows]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, vals, t, fmt in [(axs[0], hard5, "Chạm cứng ở SS5 (%)", "{:.1f}"),
                             (axs[1], selfm, "Phi công tự hạ, TB 3 cấp biển (%)", "{:.0f}"),
                             (axs[2], du, "Bước nhảy lệnh lớn nhất (m/s²)", "{:.1f}")]:
        cols = [C_C if i == 0 else (C_B if labs[i].startswith("(b+)") else C_GREY) for i in range(len(rows))]
        ax.barh(y, vals, color=cols, alpha=0.85)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=8)
        ax.set_title(t, fontsize=10)
        ax.axvline(vals[0], color=C_C, lw=0.8, ls=":")
    axs[0].set_yticks(y, labs)
    fig.suptitle("Ablation: dự báo gánh an toàn, pha trộn gánh độ mượt, GO + phân loại lý do gánh quyền tự chủ của phi công",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, out, "F6_ablation")


# ---------------------------------------------------------------- F7: độ bền theo lỗi dự báo
def fig_robust(out):
    def avg(d, a, key):
        S = json.loads((d / "summary.json").read_text())
        return 100 * np.mean([S[f"{s}/{p}/{a}"][key][0] for s in SEAS for p in P4])
    sig = [5, 15, 30]
    dirs = {5: R / "2026-12-06_M12_fair", 15: R / "2026-12-06_M13_robust_sig0.15", 30: R / "2026-12-06_M13_robust_sig0.3"}
    nob = {5: R / "2026-12-06_M13_abl_noband", 15: R / "2026-12-06_M13_robust_sig0.15_noband", 30: R / "2026-12-06_M13_robust_sig0.3_noband"}
    series = [("(c) dải 2σ cố định", lambda s: (dirs[s], "recoverable"), C_C, "-"),
              ("(c) không dải", lambda s: (nob[s], "recoverable"), C_C, ":"),
              ("(b) chuyển cứng", lambda s: (dirs[s], "threshold"), C_B, "-"),
              ("(d) autopilot (dải 2σ)", lambda s: (dirs[s], "autopilot_only"), C_GREY, "-")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for lab, f, col, ls in series:
        axs[0].plot(sig, [avg(*f(s), "landed") for s in sig], color=col, ls=ls, marker="o", label=lab)
        axs[1].plot(sig, [avg(*f(s), "hard") for s in sig], color=col, ls=ls, marker="o", label=lab)
    # điểm dự báo thật + conformal
    ar = avg(V5, "recoverable", "landed"), avg(V5, "recoverable", "hard")
    for k in range(2):
        axs[k].plot([12], [ar[k]], marker="*", ms=16, color=C_C, ls="none", label="(c) AR thật + conformal ε=0,2" if k == 0 else None)
        axs[k].set_xlabel("lỗi dự báo tại 1 s (% độ lệch chuẩn sàn)")
        axs[k].set_xticks([5, 12, 15, 30], ["5", "AR\n≈12", "15", "30"])
    axs[0].set_ylabel("hạ được trong 90 s (%)")
    axs[1].set_ylabel("chạm cứng (%)")
    axs[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Dải 2σ cố định quá bảo thủ khi dự báo kém; dải conformal hiệu chỉnh giữ được cả an toàn lẫn khả năng hạ",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, out, "F7_robustness")


# ---------------------------------------------------------------- F8: sai số dự báo theo tầm
def fig_predictor(out):
    E = json.loads((R / "2026-12-06_M18_colab" / "m18_eval.json").read_text())
    ds = E["ds"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, ch, nm in [(axs[0], 0, "heave"), (axs[1], 2, "pitch")]:
        for k, lab, col, ls in [("ar", "AR (M17)", C_B, "-"), ("mlp", "MLP (M18)", C_C, "-"), ("gru", "GRU (M18)", C_C, ":")]:
            r = np.mean([np.array(E["rmse_over_std"][s][k])[:, ch] for s in SEAS], axis=0)
            tau = np.arange(len(r)) * ds
            ax.plot(tau, 100 * r, color=col, ls=ls, lw=1.8, label=lab)
        ax.plot(tau, 100 * (0.05 * tau + 0.01), color=C_GREY, ls="--", lw=1.2, label="oracle + lỗi tổng hợp (giả định ban đầu)")
        ax.set_title(nm)
        ax.set_xlabel("tầm dự báo (s)")
    axs[0].set_ylabel("RMSE (% độ lệch chuẩn của kênh)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Sai số dự báo trên sàn kiểm tra (TB 3 cấp biển): MLP nhỉnh hơn AR ở tầm 2–5 s", fontweight="bold")
    fig.tight_layout()
    save(fig, out, "F8_predictor_error")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_episode(out, "normal", "ss4", 18, "F1a_episode_normal_ss4",
                "Phi công bình thường, biển cấp 4: (b) giành quyền 3 lần rồi autopilot hạ; (c) can thiệp 1 lần ngắn, phi công tự hạ")
    fig_episode(out, "hasty", "ss5", 142, "F1b_episode_hasty_ss5",
                "Phi công hạ vội, biển cấp 5: (b) giành quyền muộn và chạm cứng; (c) chặn kịp")
    fig_recoverable_slice(out)
    fig_forecast(out)
    fig_touchdown(out)
    fig_by_pilot(out)
    fig_ablation(out)
    fig_robust(out)
    fig_predictor(out)
