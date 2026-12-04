import numpy as np
import pytest
from autoland.config import load_config
from autoland.sim.episode import run_episode
from autoland.sim.factory import make_arbiter, make_pilot


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recoverable_alpha_rate_and_smooth(seed):
    cfg = load_config()
    r = run_episode(cfg, seed, make_arbiter("recoverable", cfg), make_pilot("hasty", cfg), log=True)
    a = r["log"]["alpha"]
    rate = cfg["arbiters"]["recoverable"]["alpha_rate"]
    assert np.max(np.abs(np.diff(a))) <= rate * cfg["sim"]["supervisor_dt"] + 1e-9
    assert r["max_du"] < 2.0          # chuyển quyền không giật (so với ~5–9 m/s² của chuyển cứng)
    assert r["landed"] and not r["hard"]


def test_threshold_is_hard_switch():
    cfg = load_config()
    r = run_episode(cfg, 0, make_arbiter("threshold", cfg), make_pilot("hasty", cfg), log=True)
    assert set(np.unique(r["log"]["alpha"])) <= {0.0, 1.0}


def test_cbf_never_lowers_pilot_command():
    cfg = load_config()
    r = run_episode(cfg, 0, make_arbiter("cbf", cfg), make_pilot("hasty", cfg), log=True)
    L = r["log"]
    g = cfg["vehicle"]["g"]
    lo, hi = cfg["vehicle"]["u_min_g"] * g, cfg["vehicle"]["u_max_g"] * g
    assert np.all(L["u"] >= np.clip(L["u_pilot"], lo, hi) - 1e-9)
