import numpy as np
from autoland.config import load_config
from autoland.sim.episode import run_episode
from autoland.arbiter.base import AutopilotOnly


def test_autopilot_lands_and_reproducible():
    cfg = load_config()
    a = run_episode(cfg, 3, AutopilotOnly(), log=True)
    b = run_episode(cfg, 3, AutopilotOnly(), log=True)
    assert a["landed"] and not a["hard"]
    assert np.array_equal(a["log"]["z"], b["log"]["z"])
    u = a["log"]["u"]
    g = cfg["vehicle"]["g"]
    assert u.min() >= cfg["vehicle"]["u_min_g"] * g - 1e-9 and u.max() <= cfg["vehicle"]["u_max_g"] * g + 1e-9
