"""M9 — Điều khiển cascaded 3D.

Vòng ngoài: kênh đứng nhận thẳng lệnh gia tốc lực đẩy đứng u (từ bộ phân xử, đúng nghĩa như 1D: z̈ = u − g);
            kênh ngang giữ x, y trên tâm sàn bằng PD (autopilot luôn giữ x, y, yaw).
Vòng trong: lực đẩy tổng T = m‖a_des‖, hướng trục thân b3 theo a_des; điều khiển tư thế hình học trên SO(3) (PD).
"""
from __future__ import annotations

import numpy as np


def _vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


class Controller3D:
    def __init__(self, cfg: dict):
        m3 = cfg.get("vehicle3d", {})
        v = cfg["vehicle"]
        self.m = m3.get("mass", 1.5)
        self.J = np.array(m3.get("inertia", [0.03, 0.03, 0.05]))
        self.g = v["g"]
        self.t_min, self.t_max = v["u_min_g"] * self.g * self.m, v["u_max_g"] * self.g * self.m
        c = m3.get("ctrl", {})
        self.kp_xy, self.kd_xy, self.a_xy_max = c.get("kp_xy", 4.0), c.get("kd_xy", 3.2), c.get("a_xy_max", 2.0)
        wn, zeta = c.get("att_wn", 20.0), c.get("att_zeta", 0.9)
        self.kR = self.J * wn ** 2
        self.kW = 2 * zeta * wn * self.J
        self.tq_max = m3.get("torque_max", 2.0)
        self.xy_ref = np.zeros(2)
        self.yaw_ref = 0.0

    def outer(self, pos, vel, u_vert: float) -> np.ndarray:
        """Gia tốc lực đẩy mong muốn (thế giới), = [a_x, a_y, u]."""
        a_xy = self.kp_xy * (self.xy_ref - pos[:2]) - self.kd_xy * vel[:2]
        n = np.linalg.norm(a_xy)
        if n > self.a_xy_max:
            a_xy *= self.a_xy_max / n
        return np.array([a_xy[0], a_xy[1], u_vert])

    def inner(self, a_des: np.ndarray, R: np.ndarray, omega: np.ndarray) -> tuple[float, np.ndarray]:
        """Trả (lực đẩy T [N], mô-men thân [N·m]). Lực đẩy chọn để thành phần ĐỨNG = m·u (giống 1D)."""
        a_des = a_des.copy()
        a_des[2] = max(a_des[2], 0.5)
        b3d = a_des / np.linalg.norm(a_des)
        b1c = np.array([np.cos(self.yaw_ref), np.sin(self.yaw_ref), 0.0])
        b2d = np.cross(b3d, b1c)
        b2d /= np.linalg.norm(b2d)
        Rd = np.column_stack([np.cross(b2d, b3d), b2d, b3d])
        eR = 0.5 * _vee(Rd.T @ R - R.T @ Rd)
        tau = -self.kR * eR - self.kW * omega + np.cross(omega, self.J * omega)
        tau = np.clip(tau, -self.tq_max, self.tq_max)
        cos_t = max(R[2, 2], 0.5)
        T = float(np.clip(self.m * a_des[2] / cos_t, self.t_min, self.t_max))
        return T, tau
