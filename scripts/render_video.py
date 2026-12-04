"""Video MuJoCo (MVP): phát lại quỹ đạo 1D của nhiều arbiter cạnh nhau, cùng seed (cùng sóng, cùng phi công).
MuJoCo chỉ dùng để dựng cảnh (mocap), động lực học vẫn là mô phỏng 1D của prototype.

Dùng: MUJOCO_GL=egl python scripts/render_video.py --pilot normal --sea ss4 --seed 36 \
          --arbiters threshold,recoverable --name video_normal_ss4
Kết quả: results/<ngày>_<name>/{<name>.mp4, poster.png, config_used.yaml}
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autoland.config import load_config, make_result_dir
from autoland.deck.motion import DeckMotion
from autoland.sim.episode import episode_rngs, run_episode
from autoland.sim.factory import make_arbiter, make_pilot

LABELS = {"pilot_only": "(a) Phi công thuần", "threshold": "(b) Chuyển cứng theo ngưỡng",
          "cbf": "(b′) CBF không dự báo", "recoverable": "(c) Đề xuất: tập phục hồi được + dự báo",
          "autopilot_only": "(d) Autopilot thuần"}
C_PILOT = np.array([0x25, 0x7d, 0xe0]) / 255     # xanh: phi công
C_AUTO = np.array([0xf4, 0x72, 0x30]) / 255      # cam: autopilot
# mô tả cấp sóng: Hs heave theo configs/sea/*.yaml; % thời gian sàn yên đo ở M1
SEA_DESC = {"ss3": "SS3 — biển cấp 3 (êm): sóng ~0,35 m, sàn yên 82% thời gian",
            "ss4": "SS4 — biển cấp 4 (vừa): sóng ~0,65 m, sàn yên 54% thời gian",
            "ss5": "SS5 — biển cấp 5 (động): sóng ~1,0 m, sàn yên 35% thời gian"}
PILOT_VI = {"normal": "bình thường", "hasty": "hấp tấp", "hesitant": "do dự", "dropout": "mất lệnh tạm thời"}
DECK0 = 1.6      # độ cao mặt sàn trung bình so với mặt nước (m)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

SCENE = f"""
<mujoco>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/>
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
    <geom type="plane" size="80 80 0.1" material="sea"/>
    <body name="ship" mocap="true" pos="0 0 {DECK0}">
      <geom type="box" pos="0 0 -0.9" size="5 2.2 0.85" rgba="0.55 0.57 0.60 1"/>
      <geom type="box" pos="0 0 -0.03" size="2.2 2.0 0.03" material="pad"/>
      <geom type="cylinder" pos="0 0 0.002" size="0.9 0.002" rgba="0.95 0.78 0.1 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" pos="0 0 0.004" size="0.8 0.002" rgba="0.22 0.24 0.27 1" contype="0" conaffinity="0"/>
      <geom type="box" pos="-4.2 0 0.6" size="0.6 1.6 0.6" rgba="0.75 0.77 0.80 1"/>
    </body>
    <body name="drone" mocap="true" pos="0 0 6">
      <geom name="core" type="box" pos="0 0 0.16" size="0.16 0.16 0.06" rgba="0.15 0.49 0.88 1"/>
      <geom type="capsule" fromto="-0.42 -0.42 0.18 0.42 0.42 0.18" size="0.025" rgba="0.2 0.2 0.2 1"/>
      <geom type="capsule" fromto="-0.42 0.42 0.18 0.42 -0.42 0.18" size="0.025" rgba="0.2 0.2 0.2 1"/>
      <geom name="r1" type="cylinder" pos="0.42 0.42 0.22" size="0.2 0.008" rgba="0.15 0.49 0.88 0.55"/>
      <geom name="r2" type="cylinder" pos="-0.42 0.42 0.22" size="0.2 0.008" rgba="0.15 0.49 0.88 0.55"/>
      <geom name="r3" type="cylinder" pos="0.42 -0.42 0.22" size="0.2 0.008" rgba="0.15 0.49 0.88 0.55"/>
      <geom name="r4" type="cylinder" pos="-0.42 -0.42 0.22" size="0.2 0.008" rgba="0.15 0.49 0.88 0.55"/>
      <geom type="capsule" fromto="0.12 0.12 0.1 0.22 0.22 0.0" size="0.015" rgba="0.2 0.2 0.2 1"/>
      <geom type="capsule" fromto="-0.12 0.12 0.1 -0.22 0.22 0.0" size="0.015" rgba="0.2 0.2 0.2 1"/>
      <geom type="capsule" fromto="0.12 -0.12 0.1 0.22 -0.22 0.0" size="0.015" rgba="0.2 0.2 0.2 1"/>
      <geom type="capsule" fromto="-0.12 -0.12 0.1 -0.22 -0.22 0.0" size="0.015" rgba="0.2 0.2 0.2 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def simulate(cfg, seed, arb_name, pilot_name, backend="1d"):
    r = run_episode(cfg, seed, make_arbiter(arb_name, cfg), make_pilot(pilot_name, cfg), log=True, backend=backend)
    deck = DeckMotion.from_config(cfg, episode_rngs(seed)[0])   # cùng rng -> cùng sóng
    st = deck.state(r["log"]["t"])
    r["log"]["roll"], r["log"]["pitch"] = np.asarray(st.roll), np.asarray(st.pitch)
    return r


class Panel:
    def __init__(self, res, arb, W, H, cfg=None, backend="1d"):
        self.r, self.arb, self.L = res, arb, res["log"]
        self.b3 = backend == "3d"
        if self.b3:     # dựng lại đúng mô hình vật lý 3D rồi đặt trạng thái đã log (quadrotor nghiêng thật, x/y thật)
            from autoland.mj.scene import build_xml
            self.m = mujoco.MjModel.from_xml_string(build_xml(cfg))
        else:
            self.m = mujoco.MjModel.from_xml_string(SCENE)
        self.d = mujoco.MjData(self.m)
        self.ren = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0, 0, DECK0 + 2.6]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 12.5, 90, -8
        self.cores = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("core", "r1", "r2", "r3", "r4")]
        self.n_end = len(self.L["t"]) - 1
        self.alpha_hist = []
        self.takeovers, self.prev_auto = 0, False

    def frame(self, t):
        L = self.L
        k = min(int(round(t / (L["t"][1] - L["t"][0]))), self.n_end)
        done = t >= L["t"][self.n_end] and self.r["landed"]
        zp, roll, pitch = L["z_pad"][k], L["roll"][k], L["pitch"][k]
        z = L["z"][k] if not done else zp
        if self.b3:
            self.d.qpos[0:3] = [zp, roll, pitch]
            self.d.qpos[3:10] = L["pose"][k]
            z = L["z"][k]
        q = np.zeros(4)
        mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.0]), "xyz")
        if not self.b3:
            self.d.mocap_pos[0] = [0, 0, DECK0 + zp]
            self.d.mocap_quat[0] = q
            self.d.mocap_pos[1] = [0, 0, DECK0 + z]
            self.d.mocap_quat[1] = q if done else [1, 0, 0, 0]
        a = float(L["alpha"][k])
        c = (1 - a) * C_PILOT + a * C_AUTO
        for i, g in enumerate(self.cores):
            self.m.geom_rgba[g, :3] = c
        mujoco.mj_forward(self.m, self.d)
        hh = max(z - zp, 0.0)                     # camera bám: khung giữa drone và sàn, zoom theo độ cao
        self.cam.lookat[:] = [0, 0, DECK0 + zp + 0.72 * hh + 0.35]
        self.cam.distance, self.cam.elevation = 4.8 + 1.35 * hh, -8
        self.ren.update_scene(self.d, self.cam)
        img = Image.fromarray(self.ren.render())
        auto = a > 0.5
        if auto and not self.prev_auto:
            self.takeovers += 1
        self.prev_auto = auto
        self.alpha_hist.append(a)
        return self.overlay(img, k, a, z - zp, done)

    def overlay(self, img, k, a, h, done):
        L, W = self.L, img.width
        dr = ImageDraw.Draw(img, "RGBA")
        f, fb, fs = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONTB, 19), ImageFont.truetype(FONT, 14)
        dr.rectangle([0, 0, W, 150], fill=(255, 255, 255, 215))
        dr.text((12, 8), LABELS[self.arb], font=fb, fill=(25, 25, 25))
        who = "PHI CÔNG" if a <= 0.0 else ("AUTOPILOT" if a >= 1.0 else f"PHA TRỘN α={a:.2f}")
        col = tuple(int(255 * x) for x in (1 - a) * C_PILOT + a * C_AUTO)
        dr.text((12, 38), "Điều khiển:", font=f, fill=(60, 60, 60))
        if self.arb == "recoverable" and np.isfinite(L["margin"][k]) and not done:
            mg = float(L["margin"][k])
            dr.text((W - 12, 40), f"biên an toàn {mg:+.2f}", font=f, anchor="ra",
                    fill=(0, 150, 100) if mg >= 0 else (200, 50, 50))
        dr.rectangle([112, 38, 112 + 200, 60], fill=col)
        dr.text((120, 39), who, font=f, fill=(255, 255, 255))
        v_cl = -(L["vz"][k] - (L["z_pad"][min(k + 1, self.n_end)] - L["z_pad"][k]) / (L["t"][1] - L["t"][0]))
        dr.text((12, 68), f"t = {L['t'][k]:5.1f} s    h = {max(h, 0):4.2f} m    v_khép = {v_cl:+.2f} m/s",
                font=f, fill=(25, 25, 25))
        quiet = L["quiet"][k] > 0.5
        dr.text((12, 96), "Sàn:", font=f, fill=(60, 60, 60))
        dr.text((60, 96), "YÊN" if quiet else "ĐANG LẮC", font=fb, fill=(0, 150, 100) if quiet else (200, 50, 50))
        dr.text((230, 96), f"Số lần giành quyền: {self.takeovers}", font=f, fill=(25, 25, 25))
        if self.arb == "recoverable" and L["cue"][k] > 0.5 and not done:
            dr.rounded_rectangle([W - 90, 92, W - 14, 122], 6, fill=(0, 150, 100))
            dr.text((W - 72, 95), "GO", font=fb, fill=(255, 255, 255))
        # dải α theo thời gian
        n = len(self.alpha_hist)
        x0, x1, y0, y1 = 12, W - 12, 128, 144
        dr.rectangle([x0, y0, x1, y1], fill=(235, 235, 235))
        span = max(getattr(self, "n_total", n), 1)
        px = (x1 - x0) / span
        for i in range(n):
            aa = self.alpha_hist[i]
            cc = tuple(int(255 * x) for x in (1 - aa) * C_PILOT + aa * C_AUTO)
            dr.rectangle([x0 + px * i, y0, x0 + px * (i + 1), y1], fill=cc)
        if done:
            r = self.r
            soft = not r["hard"]
            txt = (f"CHẠM {'MỀM' if soft else 'CỨNG'}: v_khép {r['v_close']:.2f} m/s, sàn {'yên' if r['quiet_td'] else 'đang lắc'}"
                   f"\n{'phi công tự hạ' if r['pilot_landed'] else 'autopilot hạ'}, sau {r['t_td']:.1f} s")
            dr.rectangle([0, img.height - 62, W, img.height], fill=(0, 150, 100, 225) if soft else (200, 50, 50, 225))
            dr.multiline_text((12, img.height - 56), txt, font=f, fill=(255, 255, 255), spacing=4)
        dr.text((W - 12, img.height - (80 if done else 20)), "xanh = phi công · cam = autopilot", font=fs,
                fill=(255, 255, 255), anchor="rs")
        return np.asarray(img)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="normal")
    ap.add_argument("--sea", default="ss4")
    ap.add_argument("--seed", type=int, default=36)
    ap.add_argument("--arbiters", default="threshold,recoverable")
    ap.add_argument("--name", default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--W", type=int, default=640)
    ap.add_argument("--H", type=int, default=600)
    ap.add_argument("--backend", default="1d", choices=["1d", "3d"])
    a = ap.parse_args()
    arbs = a.arbiters.split(",")
    name = a.name or f"video_{a.pilot}_{a.sea}_s{a.seed}"
    cfg = load_config(overrides={"sea_state": a.sea})
    res = {arb: simulate(cfg, a.seed, arb, a.pilot, a.backend) for arb in arbs}
    for arb, r in res.items():
        print(f"{arb}: landed={r['landed']} t_td={r['t_td']:.1f} v={r['v_close']:.2f} quiet={r['quiet_td']} "
              f"hard={r['hard']} pilot_landed={r['pilot_landed']} switches={r['switches']}")
    d = make_result_dir(name, {**cfg, "video": vars(a)})
    panels = [Panel(res[arb], arb, a.W, a.H, cfg, a.backend) for arb in arbs]
    T = max(r["log"]["t"][-1] for r in res.values()) + 2.5
    head_f = ImageFont.truetype(FONTB, 18)
    out = d / f"{name}.mp4"
    with imageio.get_writer(out, fps=a.fps, codec="libx264", quality=7, macro_block_size=8) as w:
        n_fr = int(T * a.fps / a.speed)
        for p in panels:
            p.n_total = n_fr
        for i in range(n_fr):
            t = i * a.speed / a.fps
            fr = np.concatenate([p.frame(t) for p in panels], axis=1)
            head = Image.new("RGB", (fr.shape[1], 40), (25, 25, 25))
            hd = ImageDraw.Draw(head)
            hd.text((12, 9), SEA_DESC.get(a.sea, a.sea.upper()), font=head_f, fill=(242, 166, 0))
            hd.text((fr.shape[1] - 12, 9), f"phi công {PILOT_VI.get(a.pilot, a.pilot)} · seed {a.seed} · {'MuJoCo 3D' if a.backend == '3d' else 'phát lại 1D'}",
                    font=head_f, fill=(240, 240, 240), anchor="ra")
            fr = np.concatenate([np.asarray(head), fr], axis=0)
            w.append_data(fr)
            if i == n_fr - 1:
                Image.fromarray(fr).save(d / "poster.png")
    print(out)
