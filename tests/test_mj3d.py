"""Backend MuJoCo 3D (Pha 3): treo ổn định, phát hiện chạm, episode hạ được và khớp 1D."""
import pytest

mujoco = pytest.importorskip("mujoco")

from autoland.config import load_config
from autoland.deck.motion import DeckMotion
from autoland.mj.uav3d import MjUAV
from autoland.sim.episode import episode_rngs, run_episode
from autoland.sim.factory import make_arbiter, make_pilot


def _deck(cfg, seed=0):
    return DeckMotion.from_config(cfg, episode_rngs(seed)[0])


def test_hover_open_loop():
    cfg = load_config(overrides={"sea_state": "ss4"})
    u = MjUAV(cfg, 3.0, 0.0, _deck(cfg))
    for _ in range(200):
        u.step(u.g, 0.01)
    assert abs(u.z - 3.0) < 0.01 and abs(u.u_act - u.g) < 1e-6


def test_contact_detected_near_deck():
    cfg = load_config(overrides={"sea_state": "ss4"})
    deck = _deck(cfg)
    u = MjUAV(cfg, 0.6, 0.0, deck)
    for _ in range(1000):
        u.step(u.g + 3.0 * (-0.4 - u.vz), 0.01)
        if u.contact:
            break
    assert u.contact is not None
    h = u.z - float(deck.state(u.contact["t"]).z)
    assert abs(h) < 0.03          # khe hở giải tích lúc chạm (sàn nghiêng vài độ, chân cách tâm 0,22 m)


def test_episode_3d_matches_1d_autopilot():
    cfg = load_config(overrides={"sea_state": "ss3"})
    r1 = run_episode(cfg, 0, make_arbiter("autopilot_only", cfg), make_pilot("normal", cfg))
    r3 = run_episode(cfg, 0, make_arbiter("autopilot_only", cfg), make_pilot("normal", cfg), backend="3d")
    assert r3["landed"] and not r3["hard"]
    assert abs(r3["t_td"] - r1["t_td"]) < 0.5
