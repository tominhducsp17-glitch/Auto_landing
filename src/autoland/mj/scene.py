"""M8 — Scene MuJoCo: quadrotor tự dựng (khớp tự do) + sàn tàu có khớp z/roll/pitch, lái động học theo mô hình sóng.

Quy ước toạ độ (khớp với 1D):
  - mặt sàn (tâm) ở độ cao DECK0 + heave; 1D dùng z_pad = heave.
  - "độ cao" UAV trong 1D = đáy chân càng; ở 3D: z_uav = z_COM − FOOT_DROP − DECK0.
Chỉ chân càng (feet) va chạm với mặt sàn (pad); mọi geom khác chỉ để nhìn.
"""
from __future__ import annotations

DECK0 = 1.6          # m, độ cao mặt sàn trung bình so với mặt nước
FOOT_DROP = 0.16     # m, từ COM xuống đáy chân càng
FOOT_R = 0.02
ARM = 0.42


def build_xml(cfg: dict, offwidth: int = 1280, offheight: int = 960) -> str:
    v = cfg["vehicle"]
    m3 = cfg.get("vehicle3d", {})
    mass = m3.get("mass", 1.5)
    ixx, iyy, izz = m3.get("inertia", [0.03, 0.03, 0.05])
    g = v["g"]
    t_min, t_max = v["u_min_g"] * g * mass, v["u_max_g"] * g * mass
    tq = m3.get("torque_max", 2.0)
    tau = v["tau_u"]
    ts = m3.get("timestep", 0.002)
    fz = -(FOOT_DROP - FOOT_R)
    feet = "\n".join(
        f'      <geom name="foot{i}" type="sphere" pos="{sx * 0.22} {sy * 0.22} {fz}" size="{FOOT_R}" '
        f'contype="1" conaffinity="0" rgba="0.15 0.15 0.15 1" solref="0.01 1" friction="1 0.01 0.001"/>'
        for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]))
    legs = "\n".join(
        f'      <geom type="capsule" fromto="{sx * 0.12} {sy * 0.12} -0.06 {sx * 0.22} {sy * 0.22} {fz}" size="0.015" '
        f'contype="0" conaffinity="0" rgba="0.2 0.2 0.2 1" mass="0"/>'
        for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)])
    rotors = "\n".join(
        f'      <geom name="r{i + 1}" type="cylinder" pos="{sx * ARM} {sy * ARM} 0.06" size="0.2 0.008" '
        f'contype="0" conaffinity="0" rgba="0.15 0.49 0.88 0.55" mass="0"/>'
        for i, (sx, sy) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]))
    return f"""
<mujoco model="autoland3d">
  <option timestep="{ts}" gravity="0 0 -{g}" integrator="implicitfast"/>
  <visual><global offwidth="{offwidth}" offheight="{offheight}"/><quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.62 0.78 0.92" rgb2="0.95 0.97 1" width="256" height="256"/>
    <texture name="sea" type="2d" builtin="checker" rgb1="0.10 0.33 0.52" rgb2="0.12 0.37 0.57" width="256" height="256"/>
    <material name="sea" texture="sea" texrepeat="40 40" reflectance="0.15"/>
    <texture name="pad" type="2d" builtin="checker" rgb1="0.22 0.24 0.27" rgb2="0.25 0.27 0.30" width="64" height="64"/>
    <material name="pad" texture="pad" texrepeat="6 6"/>
  </asset>
  <worldbody>
    <light pos="4 -6 12" dir="-0.3 0.5 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <geom type="plane" size="80 80 0.1" material="sea" contype="0" conaffinity="0"/>
    <body name="deck" pos="0 0 {DECK0}">
      <joint name="heave" type="slide" axis="0 0 1" damping="0"/>
      <joint name="roll" type="hinge" axis="1 0 0"/>
      <joint name="pitch" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="5000" diaginertia="5000 5000 5000"/>
      <geom name="pad" type="box" pos="0 0 -0.03" size="2.2 2.0 0.03" material="pad" contype="0" conaffinity="1"
            solref="0.01 1" friction="1 0.01 0.001"/>
      <geom type="box" pos="0 0 -0.9" size="5 2.2 0.84" rgba="0.55 0.57 0.60 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" pos="0 0 0.002" size="0.9 0.002" rgba="0.95 0.78 0.1 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="cylinder" pos="0 0 0.004" size="0.8 0.002" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="box" pos="-4.2 0 0.6" size="0.6 1.6 0.6" rgba="0.75 0.77 0.80 1" contype="0" conaffinity="0" mass="0"/>
    </body>
    <body name="drone" pos="0 0 {DECK0 + 6}">
      <freejoint name="drone"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
      <site name="thrust" pos="0 0 0"/>
      <geom name="core" type="box" pos="0 0 0" size="0.16 0.16 0.06" rgba="0.15 0.49 0.88 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="capsule" fromto="-{ARM} -{ARM} 0.02 {ARM} {ARM} 0.02" size="0.025" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="capsule" fromto="-{ARM} {ARM} 0.02 {ARM} -{ARM} 0.02" size="0.025" rgba="0.2 0.2 0.2 1" contype="0" conaffinity="0" mass="0"/>
{rotors}
{legs}
{feet}
    </body>
  </worldbody>
  <actuator>
    <general name="thrust" site="thrust" gear="0 0 1 0 0 0" ctrllimited="true" ctrlrange="{t_min} {t_max}"
             dyntype="filter" dynprm="{tau}" gaintype="fixed" biastype="none"/>
    <general name="tx" site="thrust" gear="0 0 0 1 0 0" ctrllimited="true" ctrlrange="-{tq} {tq}"/>
    <general name="ty" site="thrust" gear="0 0 0 0 1 0" ctrllimited="true" ctrlrange="-{tq} {tq}"/>
    <general name="tz" site="thrust" gear="0 0 0 0 0 1" ctrllimited="true" ctrlrange="-{tq / 2} {tq / 2}"/>
  </actuator>
</mujoco>
"""
