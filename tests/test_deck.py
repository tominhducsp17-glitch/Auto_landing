import numpy as np
import pytest
from autoland.config import load_config
from autoland.deck.motion import DeckMotion
from autoland.deck.spectrum import spectral_hs


@pytest.mark.parametrize("hs,tp", [(0.65, 8.0), (1.0, 9.0)])
def test_spectrum_hs(hs, tp):
    assert abs(spectral_hs(hs, tp) - hs) / hs < 0.02


@pytest.mark.parametrize("ss", ["ss3", "ss4", "ss5"])
def test_heave_std_and_derivatives(ss):
    cfg = load_config(overrides={"sea_state": ss})
    deck = DeckMotion.from_config(cfg, np.random.default_rng(1))
    t = np.arange(0, 1800, 0.05)
    st = deck.state(t)
    assert abs(4 * st.z.std() - cfg["sea"]["heave"]["hs"]) / cfg["sea"]["heave"]["hs"] < 0.10
    h = 1e-5
    num = (deck.state(t[:200] + h).z - deck.state(t[:200] - h).z) / (2 * h)
    assert np.max(np.abs(num - st.zd[:200])) < 1e-6
    numa = (deck.state(t[:200] + h).zd - deck.state(t[:200] - h).zd) / (2 * h)
    assert np.max(np.abs(numa - st.zdd[:200])) < 1e-6
    assert np.max(np.abs(st.zdd)) <= deck.acc_bound() + 1e-12


def test_seed_reproducible():
    cfg = load_config()
    a = DeckMotion.from_config(cfg, np.random.default_rng(7)).state(np.arange(0, 10, 0.1)).z
    b = DeckMotion.from_config(cfg, np.random.default_rng(7)).state(np.arange(0, 10, 0.1)).z
    assert np.array_equal(a, b)
