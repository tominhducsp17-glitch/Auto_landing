"""UAV 1D kênh đứng: z̈ = u_act − g, u_act bám u_cmd (đã bão hoà) qua trễ bậc 1."""
from __future__ import annotations


class VerticalUAV:
    def __init__(self, cfg: dict, z0: float, vz0: float = 0.0):
        v = cfg["vehicle"]
        self.g = v["g"]
        self.u_min = v["u_min_g"] * self.g
        self.u_max = v["u_max_g"] * self.g
        self.tau = v["tau_u"]
        self.z, self.vz = z0, vz0
        self.u_act = self.g

    def clip(self, u: float) -> float:
        return min(max(u, self.u_min), self.u_max)

    def step(self, u_cmd: float, dt: float) -> None:
        u_c = self.clip(u_cmd)
        if self.tau > 0:
            self.u_act += (u_c - self.u_act) * min(dt / self.tau, 1.0)
        else:
            self.u_act = u_c
        a = self.u_act - self.g
        # Euler bán ẩn
        self.vz += a * dt
        self.z += self.vz * dt
