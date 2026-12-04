"""Tập phục hồi được kênh đứng.

1) Không dự báo (baseline b′, dạng IIT Kanpur 2026):
   h_s = h − ((v⁻)² − v_L²)₊ / (2 a_eff),  v⁻ = max(0, −v_rel),  a_eff = a_brk − A_deck
   và bộ lọc CBF  ḣ_s + γ h_s ≥ 0  →  cận dưới cho u.

2) Có dự báo + bất định (đề xuất c): mô phỏng tiến (rollout) kịch bản
   "phi công giữ lệnh trong τ_hold → α tăng với tốc độ r → bộ cứu" trên dải dự báo trên của sàn,
   có cả trễ lực đẩy. An toàn nếu: không chạm trong horizon, hoặc chạm với tốc độ khép ≤ v_L
   VÀ sàn được dự báo yên (kể cả dải bất định) tại lúc chạm.
   Biên (margin): v_L − v_khép (nếu chạm), v_L + khe hở nhỏ nhất (nếu không chạm), âm nếu chạm khi sàn không yên.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..deck.predictor import Forecast


@dataclass
class SafetyParams:
    g: float
    u_min: float
    u_max: float
    tau_u: float
    v_land: float
    a_brk: float          # gia tốc ròng lên tối đa bộ cứu được dùng
    climb_v: float
    dt: float
    T: float
    rmax: float           # rad, đã trừ biên
    pmax: float
    d_buf: float = 0.05
    band_scale: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict, rmax_rad: float, pmax_rad: float) -> "SafetyParams":
        v, s = cfg["vehicle"], cfg["safety"]
        g = v["g"]
        u_max = v["u_max_g"] * g
        qm = math.radians(s["quiet_margin_deg"])
        return cls(g=g, u_min=v["u_min_g"] * g, u_max=u_max, tau_u=v["tau_u"], v_land=s["v_land"],
                   a_brk=s["brake_frac"] * (u_max - g), climb_v=s["climb_v"], dt=s["rollout_dt"],
                   T=s["rollout_T"], rmax=rmax_rad - qm, pmax=pmax_rad - qm,
                   d_buf=s.get("contact_buffer", 0.05), band_scale=s.get("band_scale", 1.0))


# ---------------- (1) không dự báo ----------------
def stopping_margin(h: float, v_rel: float, v_land: float, a_eff: float) -> float:
    vm = max(0.0, -v_rel)
    return h - max(0.0, vm * vm - v_land * v_land) / (2.0 * a_eff)


def cbf_lower_bound(h: float, v_rel: float, zdd_pad: float, g: float, v_land: float,
                    a_eff: float, gamma: float) -> float:
    """Cận dưới của u để ḣ_s + γ h_s ≥ 0 (−inf nếu không ràng buộc)."""
    vm = max(0.0, -v_rel)
    if vm <= v_land:
        return -math.inf
    hs = stopping_margin(h, v_rel, v_land, a_eff)
    # ḣ_s = v_rel + v⁻ a_rel / a_eff ,  a_rel = u − g − z̈_pad
    a_rel_min = (-gamma * hs - v_rel) * a_eff / vm
    return g + zdd_pad + a_rel_min


# ---------------- (2) có dự báo ----------------
def _prep(fc: Forecast, p: SafetyParams):
    """Chuẩn bị mảng Python thuần (nhanh hơn chỉ số numpy trong vòng lặp nhỏ), cache trên fc."""
    key = "_safety_cache"
    c = getattr(fc, key, None)
    if c is None:
        k = p.band_scale
        quiet = (np.abs(fc.roll) + k * fc.eang < p.rmax) & (np.abs(fc.pitch) + k * fc.eang < p.pmax)
        c = dict(zu=(fc.z + k * fc.ez + p.d_buf).tolist(), zdu=(fc.zd + k * fc.ezd).tolist(), zdd=fc.zdd.tolist(),
                 quiet=quiet.tolist(), dtf=float(fc.tau[1] - fc.tau[0]), n=len(fc.tau))
        setattr(fc, key, c)
    return c


def rollout_margin(z: float, vz: float, u_act: float, alpha0: float, u_pilot: float,
                   fc: Forecast, p: SafetyParams, t_offset: float, tau_hold: float,
                   alpha_rate: float, kd: float = 4.0) -> tuple[float, dict]:
    """Biên an toàn của kịch bản: giữ α=alpha0 và lệnh phi công u_pilot trong tau_hold, rồi α↑ tới 1.

    t_offset: thời gian kể từ lúc lập dự báo fc (giám sát có thể chạy giữa hai lần dự báo).
    """
    c = _prep(fc, p)
    dt, dtf, n = p.dt, c["dtf"], c["n"]
    steps = int(p.T / dt)
    zu, zdu, zdd, quiet = c["zu"], c["zdu"], c["zdd"], c["quiet"]
    g, u_lo, u_brk = p.g, p.u_min, p.g + p.a_brk
    lag = 1.0 - math.exp(-dt / p.tau_u) if p.tau_u > 0 else 1.0
    a = alpha0
    min_gap = math.inf
    for k in range(steps):
        tau = k * dt
        i = min(int((t_offset + tau) / dtf + 0.5), n - 1)
        gap = z - zu[i]
        if gap <= 0.0:
            closing = zdu[i] - vz
            if not quiet[i]:
                return -0.5 - max(0.0, closing), {"contact": True, "quiet": False, "tau": tau, "closing": closing}
            return p.v_land - closing, {"contact": True, "quiet": True, "tau": tau, "closing": closing}
        if gap < min_gap:
            min_gap = gap
        if tau >= tau_hold:
            a = min(1.0, a + alpha_rate * dt)
        u_b = g + zdd[i] + kd * (zdu[i] + p.climb_v - vz)
        u_b = u_lo if u_b < u_lo else (u_brk if u_b > u_brk else u_b)
        u_c = a * u_b + (1.0 - a) * u_pilot
        u_c = u_lo if u_c < u_lo else (p.u_max if u_c > p.u_max else u_c)
        u_act += (u_c - u_act) * lag
        vz += (u_act - g) * dt
        z += vz * dt
    return p.v_land + min_gap, {"contact": False, "min_gap": min_gap}


def pilot_intent_rollout(z: float, vz: float, u_act: float, u_pilot: float, fc: Forecast, p: SafetyParams,
                         t_offset: float, tau_hold: float, kd: float = 2.0,
                         v_rel_cmd: float | None = None, quiet_slack: float = 0.0,
                         horizon: float | None = None) -> tuple[bool, dict]:
    """Dự đoán ý định phi công (không cứu): giữ lệnh hiện tại trong tau_hold, sau đó giữ vận tốc TƯƠNG ĐỐI đã đạt.
    Trả (True, info) nếu phi công sẽ chạm MỀM (≤ v_L, theo dải trên) vào sàn được dự báo YÊN trong horizon.
    Dùng để trả quyền đúng lúc phi công đang muốn hạ vào một cửa sổ an toàn."""
    c = _prep(fc, p)
    dt, dtf, n = p.dt, c["dtf"], c["n"]
    zu, zdu, zdd, quiet = c["zu"], c["zdu"], c["zdd"], c["quiet"]
    zd_mean = fc.zd
    lag = 1.0 - math.exp(-dt / p.tau_u) if p.tau_u > 0 else 1.0
    v_rel_hold = None
    for k in range(int((p.T if horizon is None else horizon) / dt)):
        tau = k * dt
        i = min(int((t_offset + tau) / dtf + 0.5), n - 1)
        if z - zu[i] <= 0.0:
            closing = zdu[i] - vz
            j = min(i + int(quiet_slack / dtf + 0.5), n - 1)
            q_ok = all(quiet[i:j + 1])            # sàn còn yên thêm quiet_slack sau lúc chạm
            ok = q_ok and closing <= p.v_land
            return ok, {"contact": True, "quiet": q_ok, "closing": closing, "tau": tau}
        if tau < tau_hold:
            u_c = u_pilot
        else:
            if v_rel_hold is None:
                v_rel_hold = vz - float(zd_mean[i]) if v_rel_cmd is None else v_rel_cmd
            u_c = p.g + zdd[i] + kd * (float(zd_mean[i]) + v_rel_hold - vz)
        u_c = min(max(u_c, p.u_min), p.u_max)
        u_act += (u_c - u_act) * lag
        vz += (u_act - p.g) * dt
        z += vz * dt
    return False, {"contact": False}
