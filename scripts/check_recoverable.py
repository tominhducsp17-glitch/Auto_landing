"""M5 — kiểm chứng tập phục hồi được bằng mô phỏng.

Lấy mẫu trạng thái (h, v_rel, u_act, lệnh phi công đang giữ), gắn nhãn bằng
  (c) rollout có dự báo (giành quyền ngay, α tăng từ 0), và
  (b′) biên dừng giải tích h_s ≥ 0.
Sau đó chạy THẬT 3 s trên sàn thật (dự báo cập nhật 50 Hz, trễ lực đẩy, α ramp) với bộ cứu tương ứng,
đếm thất bại: chạm với tốc độ khép > v_hard, hoặc chạm khi sàn không yên (chỉ với c).
Dùng: python scripts/check_recoverable.py --n 10000
"""
import argparse
import json
import math
import time
from multiprocessing import Pool

import numpy as np

from autoland.config import load_config, make_result_dir
from autoland.deck.motion import DeckMotion
from autoland.deck.predictor import OraclePredictor
from autoland.safety.recoverable import SafetyParams, cbf_lower_bound, rollout_margin, stopping_margin
from autoland.vehicle.vertical import VerticalUAV


def simulate(cfg, deck, pred, t0, z0, vz0, u0, u_pilot, mode, p, A_deck, T=3.0):
    """mode 'c': bộ cứu + α ramp; mode 'b': lọc CBF max(u_pilot, u_cbf). Trả (fail_v, fail_q, contact)."""
    dt = cfg["sim"]["dt"]
    uav = VerticalUAV(cfg, z0, vz0)
    uav.u_act = u0
    r = cfg["arbiters"]["recoverable"]["alpha_rate"]
    gamma = cfg["arbiters"]["cbf"]["gamma"]
    a_eff = p.a_brk - A_deck
    alpha, fc = 0.0, None
    for k in range(int(T / dt)):
        t = t0 + k * dt
        st = deck.state(t)
        if k % 2 == 0:
            fc = pred.forecast(t)
        if mode == "c":
            alpha = min(1.0, alpha + r * dt)
            u_b = p.g + fc.zdd[0] + 4.0 * (fc.zd[0] + fc.ezd[0] + p.climb_v - uav.vz)
            u_b = min(max(u_b, p.u_min), p.g + p.a_brk)
            u = alpha * u_b + (1 - alpha) * u_pilot
        else:
            lb = cbf_lower_bound(uav.z - st.z, uav.vz - st.zd, float(st.zdd), p.g, p.v_land, a_eff, gamma)
            u = max(u_pilot, min(lb, p.u_max))
        h_old, vz_old = uav.z - st.z, uav.vz
        uav.step(u, dt)
        st1 = deck.state(t + dt)
        h_new = uav.z - st1.z
        if h_new <= 0:
            f = h_old / (h_old - h_new) if h_old > h_new else 1.0
            tc = t + f * dt
            closing = float(deck.state(tc).zd) - (vz_old + f * (uav.vz - vz_old))
            return closing > cfg["touchdown"]["v_hard"], not bool(deck.is_quiet(tc)), True
    return False, False, False


def work(seed):
    cfg = load_config()
    rng = np.random.default_rng(10_000 + seed)
    deck = DeckMotion.from_config(cfg, np.random.default_rng(seed))
    pred = OraclePredictor(deck, cfg, np.random.default_rng(50_000 + seed))
    p = SafetyParams.from_config(cfg, deck.roll_max, deck.pitch_max)
    A = deck.acc_bound()
    t0 = float(rng.uniform(5, 60))
    pred._advance(t0)
    fc = pred.forecast(t0)
    st = deck.state(t0)
    h = float(rng.uniform(0.05, 3.0))
    v_rel = float(rng.uniform(-2.5, 1.0))
    z, vz = float(st.z) + h, float(st.zd) + v_rel
    u0 = p.g + float(rng.uniform(-2, 2))
    u_pilot = p.g + float(rng.uniform(-3, 1))
    t1 = time.perf_counter()
    m_c, _ = rollout_margin(z, vz, u0, 0.0, u_pilot, fc, p, 0.0, 0.0, cfg["arbiters"]["recoverable"]["alpha_rate"])
    dt_call = time.perf_counter() - t1
    hs = stopping_margin(h, v_rel, p.v_land, p.a_brk - A)
    # 2 lần chạy thật độc lập (copy trạng thái predictor để công bằng)
    import copy
    fv_c, fq_c, _ = simulate(cfg, deck, copy.deepcopy(pred), t0, z, vz, u0, u_pilot, "c", p, A)
    fv_b, fq_b, _ = simulate(cfg, deck, copy.deepcopy(pred), t0, z, vz, u0, u_pilot, "b", p, A)
    return dict(m_c=m_c, hs=hs, fail_c=fv_c or fq_c, fail_c_v=fv_c, fail_b_v=fv_b, dt_call=dt_call, h=h, v_rel=v_rel)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    a = ap.parse_args()
    with Pool(14) as pool:
        R = pool.map(work, range(a.n), chunksize=50)
    m = np.array([r["m_c"] for r in R]); hs = np.array([r["hs"] for r in R])
    fc_ = np.array([r["fail_c"] for r in R]); fb = np.array([r["fail_b_v"] for r in R])
    lab_c, lab_b = m >= 0, hs >= 0
    near_out = (m < 0) & (m > -0.3)
    res = {
        "n": a.n,
        "c_labeled_recoverable": int(lab_c.sum()),
        "c_failures_among_recoverable": int((lab_c & fc_).sum()),
        "c_failure_rate_near_outside(-0.3<m<0)": float(fc_[near_out].mean()) if near_out.any() else None,
        "b_labeled_safe": int(lab_b.sum()),
        "b_velocity_failures_among_safe": int((lab_b & fb).sum()),
        "accepted_by_c_rejected_by_b": int((lab_c & ~lab_b).sum()),
        "accepted_by_b_rejected_by_c": int((lab_b & ~lab_c).sum()),
        "rollout_call_ms_median": float(np.median([r["dt_call"] for r in R]) * 1e3),
    }
    print(json.dumps(res, indent=2))
    d = make_result_dir("M5_check_recoverable", load_config())
    (d / "summary.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(d / "samples.npz", m=m, hs=hs, fail_c=fc_, fail_b=fb,
                        h=[r["h"] for r in R], v_rel=[r["v_rel"] for r in R])
    print(d)
