"""UAV 3D trên MuJoCo, cùng giao diện với VerticalUAV (z, vz, u_act, g, clip, step) để dùng lại nguyên vòng lặp episode,
bộ phân xử, phi công và autopilot. Thêm: lái sàn theo mô hình sóng mỗi bước con, phát hiện tiếp xúc chân càng–sàn.
"""
from __future__ import annotations

import numpy as np

from .controller3d import Controller3D
from .scene import DECK0, FOOT_DROP, build_xml


class MjUAV:
    def __init__(self, cfg: dict, z0: float, vz0: float, deck, model=None):
        import mujoco
        self.mj = mujoco
        v = cfg["vehicle"]
        self.g = v["g"]
        self.u_min, self.u_max = v["u_min_g"] * self.g, v["u_max_g"] * self.g
        self.model = model if model is not None else mujoco.MjModel.from_xml_string(build_xml(cfg))
        self.d = mujoco.MjData(self.model)
        self.deck = deck
        self.ctrl = Controller3D(cfg)
        self.m = self.ctrl.m
        self.ts = self.model.opt.timestep
        m = self.model
        self.j_heave = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "heave")]
        self.j_roll = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "roll")]
        self.j_pitch = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pitch")]
        self.v_heave = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "heave")]
        self.v_roll = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "roll")]
        self.v_pitch = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pitch")]
        jd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drone")
        self.qa, self.va = m.jnt_qposadr[jd], m.jnt_dofadr[jd]
        self.pad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad")
        self.feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"foot{i}") for i in range(4)}
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.t = 0.0
        self._set_deck(0.0)
        self.d.qpos[self.qa:self.qa + 3] = [0.0, 0.0, z0 + FOOT_DROP + DECK0]
        self.d.qpos[self.qa + 3:self.qa + 7] = [1, 0, 0, 0]
        self.d.qvel[self.va + 2] = vz0
        self.d.act[0] = self.m * self.g          # lực đẩy ban đầu = treo
        mujoco.mj_forward(self.model, self.d)
        self.contact = None

    # --- giao diện giống VerticalUAV ---
    @property
    def z(self) -> float:
        return float(self.d.qpos[self.qa + 2]) - FOOT_DROP - DECK0

    @property
    def vz(self) -> float:
        return float(self.d.qvel[self.va + 2])

    @property
    def R(self) -> np.ndarray:
        return self.d.xmat[self.body].reshape(3, 3).copy()

    @property
    def u_act(self) -> float:
        return float(self.d.act[0]) * float(self.R[2, 2]) / self.m

    def clip(self, u: float) -> float:
        return min(max(u, self.u_min), self.u_max)

    def _set_deck(self, t: float) -> None:
        st = self.deck.state(t)
        r, rd, p, pd = self.deck.angles(t)
        d = self.d
        d.qpos[self.j_heave], d.qvel[self.v_heave] = float(st.z), float(st.zd)
        d.qpos[self.j_roll], d.qvel[self.v_roll] = r, rd
        d.qpos[self.j_pitch], d.qvel[self.v_pitch] = p, pd

    def _check_contact(self):
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if (c.geom1 == self.pad and c.geom2 in self.feet) or (c.geom2 == self.pad and c.geom1 in self.feet):
                return True
        return False

    def step(self, u_cmd: float, dt: float) -> None:
        mj, d = self.mj, self.d
        n = max(1, int(round(dt / self.ts)))
        u = self.clip(u_cmd)
        for _ in range(n):
            pos = d.qpos[self.qa:self.qa + 3]
            vel = d.qvel[self.va:self.va + 3]
            R = d.xmat[self.body].reshape(3, 3)
            omega = d.qvel[self.va + 3:self.va + 6]          # vận tốc góc khung thân (freejoint)
            a_des = self.ctrl.outer(pos, vel, u)
            T, tau = self.ctrl.inner(a_des, R, omega)
            d.ctrl[0] = T
            d.ctrl[1:4] = tau
            vz_before = float(d.qvel[self.va + 2])
            mj.mj_step(self.model, d)
            self.t += self.ts
            self._set_deck(self.t)
            mj.mj_forward(self.model, d)
            if self.contact is None and self._check_contact():
                zd = float(self.deck.state(self.t).zd)
                self.contact = dict(t=self.t, closing=zd - vz_before)
                return
