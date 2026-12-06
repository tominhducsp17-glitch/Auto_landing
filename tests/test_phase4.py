"""Pha 4: (b+), ablation 'không dự báo', settle khi ép hạ."""
from autoland.config import load_config
from autoland.sim.episode import run_episode
from autoland.sim.factory import make_arbiter, make_pilot


def test_threshold_plus_emits_cue():
    cfg = load_config(overrides={"sea_state": "ss3"})
    r = run_episode(cfg, 3, make_arbiter("threshold_plus", cfg), make_pilot("normal", cfg), log=True)
    assert r["landed"]
    assert r["log"]["cue"].max() == 1.0          # (b+) có hiển thị GO


def test_persistence_ablation_runs():
    cfg = load_config(overrides={"sea_state": "ss4", "arbiters": {"recoverable": {"forecast": "persistence"}}})
    r = run_episode(cfg, 5, make_arbiter("recoverable", cfg), make_pilot("normal", cfg))
    assert r["landed"]


def test_hasty_forced_landing_settles():
    """Ca hasty SS3 seed 89 từng chạm 1,36 m/s dưới autopilot (ép hạ khi đang bổ nhào); sau sửa phải mềm."""
    cfg = load_config(overrides={"sea_state": "ss3"})
    r = run_episode(cfg, 89, make_arbiter("recoverable", cfg), make_pilot("hasty", cfg))
    assert r["landed"] and not r["hard"]
