import numpy as np
from autoland.config import load_config
from autoland.vehicle.vertical import VerticalUAV
from autoland.autopilot.vertical import quintic, eval_quintic


def test_hover_and_bounds():
    cfg = load_config(overrides={"vehicle": {"tau_u": 0.0}})
    uav = VerticalUAV(cfg, 5.0)
    for _ in range(500):
        uav.step(uav.g, 0.01)
    assert abs(uav.z - 5.0) < 1e-9 and abs(uav.vz) < 1e-9
    uav.step(1e6, 0.01)
    assert uav.u_act == uav.u_max
    uav.step(-1e6, 0.01)
    assert uav.u_act == uav.u_min


def test_min_thrust_fall_matches_analytic():
    cfg = load_config(overrides={"vehicle": {"tau_u": 0.0}})
    uav = VerticalUAV(cfg, 10.0)
    dt, T = 1e-4, 1.0
    for _ in range(int(T / dt)):
        uav.step(0.0, dt)
    a = uav.u_min - uav.g
    assert abs(uav.vz - a * T) < 1e-6 and abs(uav.z - (10 + 0.5 * a * T * T)) < 1e-3


def test_quintic_boundary():
    c = quintic(1.0, 0.2, -0.1, -0.5, -0.3, 0.05, 2.5)
    p, v, a = eval_quintic(c, 2.5)
    assert np.allclose([p, v, a], [-0.5, -0.3, 0.05])
