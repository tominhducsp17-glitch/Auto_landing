import numpy as np
from autoland.arbiter.base import Obs
from autoland.config import load_config
from autoland.deck.motion import DeckMotion
from autoland.deck.predictor import OraclePredictor
from autoland.pilots.models import SimPilot


def test_pilot_delay():
    cfg = load_config(overrides={"pilots": {"normal": {"noise": 0.0, "delay": [0.5, 0.5], "waits_quiet": False}}})
    p = SimPilot("normal", cfg)
    p.reset(np.random.default_rng(0))
    us = []
    for n in range(200):
        t = n * 0.01
        v_rel = 0.0 if t < 0.5 else -2.0        # bậc thang vận tốc tại t=0.5
        us.append(p.command(Obs(t, 10.0, v_rel, 9.81, 0.0, 0.0, 0.0, True)))
    us = np.array(us)
    k = np.flatnonzero(np.abs(np.diff(us)) > 1.0)[0] + 1
    assert abs(k * 0.01 - 1.0) <= 0.011          # phản ứng sau 0.5 + 0.5 s


def test_band_coverage():
    cfg = load_config()
    cov = []
    for s in range(20):
        rng = np.random.default_rng(s)
        deck = DeckMotion.from_config(cfg, rng)
        pr = OraclePredictor(deck, cfg, np.random.default_rng(100 + s))
        for t in np.arange(0, 200, 2.0):
            fc = pr.forecast(t)
            z = deck.state(t + fc.tau).z
            cov.append(np.mean(np.abs(z - fc.z)[1:] <= fc.ez[1:]))
    assert np.mean(cov) >= 0.93


def test_zero_error_is_oracle():
    cfg = load_config(overrides={"predictor": {"sigma_rel": 0.0}})
    deck = DeckMotion.from_config(cfg, np.random.default_rng(1))
    pr = OraclePredictor(deck, cfg, np.random.default_rng(2))
    fc = pr.forecast(3.0)
    st = deck.state(3.0 + fc.tau)
    assert np.allclose(fc.z - st.z, 0.0, atol=0.011 * deck.heave.std * 3)  # chỉ còn sàn 1% (dải), mean = oracle
