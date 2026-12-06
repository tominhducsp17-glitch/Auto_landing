"""M17: bộ dự báo AR trên số đo có nhiễu + dải conformal."""
import numpy as np

from autoland.config import load_config
from autoland.deck.ar_predictor import ARPredictor, load_calibration
from autoland.deck.motion import DeckMotion
from autoland.sim.episode import episode_rngs, run_episode
from autoland.sim.factory import make_arbiter, make_pilot

OV = {"sea_state": "ss4", "sea_override": {"n_components": 50}, "predictor": {"type": "ar", "ar": {"eps": 0.2}},
      "safety": {"band_scale": 1.0}}


def test_ar_forecast_error_reasonable():
    cfg = load_config(overrides=OV)
    E = []
    for seed in range(2):
        rd, rp, _, _ = episode_rngs(seed)
        deck = DeckMotion.from_config(cfg, rd)
        pr = ARPredictor(deck, cfg, rp, cal=None)
        for t in np.arange(0, 30, 1.0):
            fc = pr.forecast(t)
            E.append((fc.z[20] - deck.state(t + fc.tau[20]).z) / deck.heave.std)   # τ = 1 s
    assert np.sqrt(np.mean(np.square(E))) < 0.3


def test_calibration_present_and_episode_runs():
    cfg = load_config(overrides=OV)
    assert load_calibration(cfg) is not None
    r = run_episode(cfg, 1, make_arbiter("recoverable", cfg), make_pilot("normal", cfg))
    assert r["landed"] and not r["hard"]
