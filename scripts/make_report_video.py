"""Ghép các video so sánh thành 1 video báo cáo: thẻ mở đầu -> (thẻ giới thiệu + clip) × N -> thẻ kết quả Monte Carlo.
Dùng: python scripts/make_report_video.py results/<ngày>_mc_v3 <dir_video_1> <dir_video_2> ... --out results/<ngày>_report_video
Mỗi dir_video chứa đúng 1 file .mp4 do render_video.py sinh ra; chú thích lấy từ CAPTIONS (theo tên thư mục) nếu có.
"""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONTB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BG, FG, MUTED, ACC = (24, 26, 30), (240, 240, 240), (170, 175, 185), (242, 166, 0)

CAPTIONS = {
    "normal_ss4": ("Phi công bình thường, sóng cấp 4",
                   ["(b) chuyển cứng theo ngưỡng trên trạng thái hiện tại: giành quyền nhiều lần, lệnh giật,",
                    "    cuối cùng autopilot phải hạ.",
                    "(c) đề xuất: chỉ can thiệp khi kịch bản 'phi công giữ lệnh thêm 0,3 s' rời tập phục hồi được",
                    "    (tính trên dải dự báo sóng); pha trộn α mượt; tín hiệu GO báo cửa sổ sàn yên -> phi công tự hạ."]),
    "normal_ss5": ("Phi công bình thường, sóng cấp 5 (biển động, sàn chỉ yên ~35% thời gian)",
                   ["Cùng so sánh ở điều kiện khó hơn: (b) giành quyền 3 lần rồi giao autopilot;",
                    "(c) can thiệp 1 lần ngắn, phi công tự hạ vào cửa sổ sàn yên được dự báo."]),
    "hasty_ss5": ("Phi công hấp tấp (lao nhanh, không chờ sàn yên), sóng cấp 5",
                  ["(b) không có dự báo nên giành quyền muộn: chạm khi sàn đang lắc -> chạm cứng.",
                   "(c) thấy trước nguy cơ trên dải dự báo, giữ drone chờ cửa sổ yên -> chạm mềm."]),
}


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


def card(W, H, title, lines, sub=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8, H], fill=ACC)
    y = 90
    d.text((60, y), title, font=font(34, True), fill=FG)
    y += 70
    if sub:
        d.text((60, y), sub, font=font(20), fill=ACC)
        y += 50
    for ln in lines:
        d.text((60, y), ln, font=font(21), fill=FG if not ln.startswith("  ") else MUTED)
        y += 36
    return np.asarray(im)


def mc_card(W, H, S):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8, H], fill=ACC)
    d.text((60, 40), "Monte Carlo: 30 000 lần hạ (5 logic × 4 kiểu phi công × 3 cấp sóng × 500)", font=font(26, True), fill=FG)
    d.text((60, 82), "Trung bình theo 4 kiểu phi công; cùng seed giữa các logic.", font=font(18), fill=MUTED)
    arbs = [("pilot_only", "(a) phi công thuần"), ("threshold", "(b) chuyển cứng"), ("cbf", "(b′) CBF không dự báo"),
            ("recoverable", "(c) đề xuất"), ("autopilot_only", "(d) autopilot thuần")]
    pilots = ["normal", "hasty", "hesitant", "dropout"]
    cols = ["Chạm cứng %", "Phi công tự hạ %", "∫α (s)", "Bước nhảy lệnh max"]
    x0, xs = 60, [380, 560, 760, 900]
    y = 130
    for sea in ["ss3", "ss4", "ss5"]:
        d.text((x0, y), sea.upper(), font=font(20, True), fill=ACC)
        for x, c in zip(xs, cols):
            d.text((x + 120, y), c, font=font(16), fill=MUTED, anchor="ra" if False else "la")
        y += 30
        for a, lab in arbs:
            g = lambda m: np.mean([S[f"{sea}/{p}/{a}"][m][0] for p in pilots])
            vals = [f"{100 * g('hard'):.1f}", f"{100 * g('pilot_landed'):.0f}" if a != "autopilot_only" else "–",
                    f"{g('int_alpha'):.1f}", f"{g('max_du'):.2f}"]
            col = ACC if a == "recoverable" else FG
            d.text((x0 + 20, y), lab, font=font(18, a == "recoverable"), fill=col)
            for x, v in zip(xs, vals):
                d.text((x + 120, y), v, font=font(18, a == "recoverable"), fill=col)
            y += 26
        y += 14
    return np.asarray(im)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mc_dir")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    clips = [next(Path(v).glob("*.mp4")) for v in a.videos]
    W, H = imageio.get_reader(clips[0]).get_meta_data()["size"]
    S = json.loads((Path(a.mc_dir) / "summary.json").read_text())
    path = out / "auto_landing_prototype_report.mp4"
    with imageio.get_writer(path, fps=a.fps, codec="libx264", quality=7, macro_block_size=8) as w:
        def hold(fr, sec):
            for _ in range(int(sec * a.fps)):
                w.append_data(fr)
        hold(card(W, H, "Auto Landing — prototype 1D",
                  ["Chuyển quyền an toàn và mượt giữa phi công và autopilot khi quadrotor hạ cánh",
                   "trên sàn tàu dao động theo sóng.",
                   "",
                   "Bộ giám sát (c): tập phục hồi được, có điều kiện theo dự báo chuyển động sàn (có dải bất định),",
                   "pha trộn lệnh có giới hạn tốc độ, hysteresis khi trả quyền, tín hiệu GO cho phi công.",
                   "",
                   "  Video: phát lại mô phỏng 1D (kênh đứng) trong MuJoCo; trái = (b) baseline, phải = (c) đề xuất.",
                   "  Màu drone: xanh = phi công điều khiển, cam = autopilot (pha trộn = màu trung gian)."]), 7)
        for v, clip in zip(a.videos, clips):
            key = next((k for k in CAPTIONS if k in Path(v).name), None)
            title, lines = CAPTIONS.get(key, (Path(v).name, []))
            hold(card(W, H, title, lines, sub=Path(v).name.split("video_")[-1]), 5)
            for fr in imageio.get_reader(clip):
                w.append_data(fr)
        hold(mc_card(W, H, S), 10)
    print(path)
