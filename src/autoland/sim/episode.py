"""Vòng lặp một lần hạ cánh (1D). Dùng chung mô hình sàn, dự báo, phi công, autopilot, arbiter."""
from __future__ import annotations

import numpy as np

from ..arbiter.base import Arbiter, Obs
from ..autopilot.vertical import VerticalAutopilot
from ..deck.motion import DeckMotion
from ..deck.predictor import OraclePredictor
from ..vehicle.vertical import VerticalUAV


def episode_rngs(seed: int):
    ss = np.random.SeedSequence(seed)
    deck_s, pred_s, pilot_s, init_s = ss.spawn(4)
    return (np.random.default_rng(deck_s), np.random.default_rng(pred_s),
            np.random.default_rng(pilot_s), np.random.default_rng(init_s))


def run_episode(cfg: dict, seed: int, arbiter: Arbiter, pilot=None, log: bool = False, backend: str = "1d",
                mj_model=None) -> dict:
    """backend '1d' (numpy) hoặc '3d' (MuJoCo: quadrotor đầy đủ + sàn 3 bậc tự do; dùng lại nguyên arbiter/phi công/autopilot)."""
    r_deck, r_pred, r_pilot, r_init = episode_rngs(seed)
    deck = DeckMotion.from_config(cfg, r_deck)
    if cfg["predictor"].get("type", "oracle") == "ar":
        from ..deck.ar_predictor import ARPredictor
        pred = ARPredictor(deck, cfg, r_pred)
    else:
        pred = OraclePredictor(deck, cfg, r_pred)
    s = cfg["sim"]
    dt, sup_every = s["dt"], max(1, int(round(s["supervisor_dt"] / s["dt"])))
    h0 = r_init.uniform(*s["h0"])
    st0 = deck.state(0.0)
    vz0 = float(r_init.uniform(*s["v0"]))
    if backend == "3d":
        from ..mj.uav3d import MjUAV
        uav = MjUAV(cfg, float(st0.z) + h0, vz0, deck, model=mj_model)
    else:
        uav = VerticalUAV(cfg, float(st0.z) + h0, vz0)
    ap = VerticalAutopilot(cfg, deck.roll_max, deck.pitch_max)
    if pilot is not None:
        pilot.reset(r_pilot)
    arbiter.reset()
    if hasattr(arbiter, "bind_deck"):
        arbiter.bind_deck(deck)

    v_hard = cfg["touchdown"]["v_hard"]
    n_max = int(s["t_max"] / dt)
    logs = {k: [] for k in ("t", "z", "vz", "z_pad", "u", "u_pilot", "u_auto", "alpha", "margin", "cue", "quiet")} if log else None
    out = None
    alpha_prev, u_prev = 0.0, uav.g
    switches, int_alpha, int_dev, max_du = 0, 0.0, 0.0, 0.0
    mode_prev = "PILOT"
    fc = None
    a_out = None
    for n in range(n_max):
        t = n * dt
        st = deck.state(t)
        cue = a_out.info.get("cue") if a_out is not None else None
        obs = Obs(t, uav.z, uav.vz, uav.u_act, float(st.z), float(st.zd), float(st.zdd),
                  bool(deck.is_quiet(t)), cue)
        if n % sup_every == 0:
            fc = pred.forecast(t)
        ap.mode = arbiter.auto_mode
        u_auto = ap.command(t, uav.z, uav.vz, uav.u_act, fc)
        u_pilot = pilot.command(obs) if pilot is not None else u_auto
        if n % sup_every == 0 or a_out is None:
            a_out = arbiter.step(obs, fc, u_pilot, u_auto, sup_every * dt)
            u = a_out.u
        else:  # giữa hai chu kỳ giám sát: giữ α, trộn lại lệnh mới
            u = a_out.alpha * u_auto + (1 - a_out.alpha) * u_pilot
        u = uav.clip(u)
        # chỉ số
        if a_out.mode != "PILOT" and mode_prev == "PILOT":
            switches += 1
        if a_out.alpha != alpha_prev or (a_out.mode != mode_prev):
            max_du = max(max_du, abs(u - u_prev))
        mode_prev, alpha_prev = a_out.mode, a_out.alpha
        int_alpha += a_out.alpha * dt
        int_dev += abs(u - u_pilot) * dt
        u_prev = u
        if log and backend == "3d":
            logs.setdefault("pose", []).append(uav.d.qpos[uav.qa:uav.qa + 7].copy())
        if log:
            for k, v in zip(logs, (t, uav.z, uav.vz, float(st.z), u, u_pilot, u_auto, a_out.alpha, a_out.margin,
                                   float(bool(a_out.info.get("cue"))), float(obs.quiet_now))):
                logs[k].append(v)
        h_old = uav.z - float(st.z)
        z_old, vz_old = uav.z, uav.vz
        uav.step(u, dt)
        if backend == "3d":
            if uav.contact is not None:        # tiếp xúc chân càng–sàn thật trong MuJoCo
                tc, closing = uav.contact["t"], uav.contact["closing"]
                quiet = bool(deck.is_quiet(tc))
                out = dict(landed=True, t_td=tc, v_close=closing, quiet_td=quiet, alpha_td=a_out.alpha,
                           hard_v=closing > v_hard, hard_q=not quiet)
                break
            continue
        st1 = deck.state(t + dt)
        h_new = uav.z - float(st1.z)
        if h_new <= 0.0:
            f = h_old / (h_old - h_new) if h_old > h_new else 1.0
            tc = t + f * dt
            stc = deck.state(tc)
            vz_c = vz_old + f * (uav.vz - vz_old)
            closing = float(stc.zd) - vz_c     # >0: drone lao vào sàn
            quiet = bool(deck.is_quiet(tc))
            out = dict(landed=True, t_td=tc, v_close=closing, quiet_td=quiet, alpha_td=a_out.alpha,
                       hard_v=closing > v_hard, hard_q=not quiet)
            break
    if out is None:
        out = dict(landed=False, t_td=float("nan"), v_close=float("nan"), quiet_td=False, alpha_td=float("nan"),
                   hard_v=False, hard_q=False)
    out.update(seed=seed, hard=out["hard_v"] or out["hard_q"], timeout=not out["landed"],
               success=out["landed"] and not (out["hard_v"] or out["hard_q"]),
               switches=switches, int_alpha=int_alpha, int_dev=int_dev, max_du=max_du,
               u_bounds_ok=True)
    out["pilot_landed"] = bool(out["landed"] and out["alpha_td"] < 0.5)
    if log:
        out["log"] = {k: np.asarray(v) for k, v in logs.items()}
    return out
