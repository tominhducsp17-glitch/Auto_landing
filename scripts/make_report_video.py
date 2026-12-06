"""Ghép các video so sánh (render_video.py) thành 1 video báo cáo KHỔ DỌC: các cặp (b)|(c) xếp chồng, phát đồng thời;
clip ngắn hơn giữ khung cuối. Mở đầu bằng 1 thẻ tóm tắt ngắn.
Dùng: python scripts/make_report_video.py results/<ngày>_mc_v3 <dir_video_1> ... --out results/<ngày>_report_video [--baseline cbf]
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


def font(sz, bold=False):
    return ImageFont.truetype(FONTB if bold else FONT, sz)


BASE = {"cbf": ("(b′)", "(b′) CBF không dự báo"), "threshold": ("(b)", "(b) chuyển cứng")}


def intro_card(W, H, S, base="cbf", title="Auto Landing — prototype 1D"):
    """Thẻ duy nhất: bài toán 1 câu, ý tưởng (c), cách đọc video, 3 con số chính từ Monte Carlo."""
    P = ["normal", "hasty", "hesitant", "dropout"]
    m = lambda sea, a, k: 100 * np.mean([S[f"{sea}/{p}/{a}"][k][0] for p in P])
    mx = lambda a, k: max(S[f"{s}/{p}/{a}"][k][0] for s in ("ss3", "ss4", "ss5") for p in P)
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    y = H // 2 - 470
    d.text((70, y), title, font=font(52, True), fill=FG); y += 100
    for ln in ["Chuyển quyền phi công ↔ autopilot khi drone hạ",
               "cánh xuống sàn tàu dao động theo sóng."]:
        d.text((70, y), ln, font=font(32), fill=FG); y += 48
    y += 40
    d.text((70, y), "(c) đề xuất", font=font(34, True), fill=ACC); y += 60
    for ln in ["Giành quyền chỉ khi dự báo sóng (có dải bất định)",
               "cho thấy sắp rời tập phục hồi được; pha trộn mượt;",
               "báo GO khi sắp có cửa sổ sàn yên."]:
        d.text((70, y), ln, font=font(30), fill=FG); y += 46
    y += 40
    bs, bl = BASE[base]
    n_tot = sum(v["n"] for v in S.values())
    d.text((70, y), f"Monte Carlo 1D, {n_tot:,} lần hạ — {bl} vs (c)".replace(",", " "), font=font(30, True), fill=FG); y += 60
    seas = {"ss3": "Chạm cứng, biển cấp 3 (SS3)", "ss4": "Chạm cứng, biển cấp 4 (SS4)", "ss5": "Chạm cứng, biển cấp 5 (SS5)"}
    rows = [(lab, f"{m(s_, base, 'hard'):.1f}%", f"{m(s_, 'recoverable', 'hard'):.1f}%") for s_, lab in seas.items()]
    rows.append(("Bước nhảy lệnh lớn nhất", f"{mx(base, 'max_du'):.1f} m/s²", f"{mx('recoverable', 'max_du'):.1f} m/s²"))
    d.text((760, y), bs, font=font(28, True), fill=MUTED)
    d.text((980, y), "(c)", font=font(28, True), fill=ACC); y += 50
    for lab, b, c in rows:
        d.text((70, y), lab, font=font(28), fill=FG)
        d.text((760, y), b, font=font(28), fill=MUTED)
        d.text((980, y), c, font=font(28, True), fill=ACC)
        y += 50
    y += 50
    for ln in ["SS3/SS4/SS5 = cấp trạng thái biển (sea state) 3/4/5:",
               "  êm → động; sóng ~0,35 / 0,65 / 1,0 m; sàn yên 82 / 54 / 35% thời gian.",
               f"Video: 3 tình huống, trái = {bs}, phải = (c), cùng sóng + cùng phi công.",
               "Drone xanh = phi công điều khiển, cam = autopilot."]:
        d.text((70, y), ln, font=font(25), fill=MUTED); y += 40
    return np.asarray(im)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mc_dir")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--title", default="Auto Landing — prototype 1D")
    ap.add_argument("--speed", type=float, default=1.2, help="tua nhanh toàn video (ffmpeg setpts)")
    ap.add_argument("--baseline", default="cbf", choices=list(BASE))
    ap.add_argument("--intro", type=float, default=6.0, help="giây cho thẻ mở đầu (0 = bỏ)")
    ap.add_argument("--replace-intro", default=None,
                    help="mp4 báo cáo đã có: chỉ thay thẻ mở đầu bằng số liệu mới (không cần các clip gốc)")
    a = ap.parse_args()
    if a.replace_intro:
        src = Path(a.replace_intro)
        rd = imageio.get_reader(src)
        fps = rd.get_meta_data()["fps"]
        n_card = int(round(a.intro * a.fps / a.speed))       # số khung thẻ trong video đã tua
        S = json.loads((Path(a.mc_dir) / "summary.json").read_text())
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / src.name
        tmp = path.with_suffix(".new.mp4")
        with imageio.get_writer(tmp, fps=fps, codec="libx264", quality=7, macro_block_size=8) as wr:
            card = None
            for i, fr in enumerate(rd):
                if card is None:
                    card = intro_card(fr.shape[1], fr.shape[0], S, a.baseline, a.title)
                wr.append_data(card if i < n_card else fr)
        tmp.replace(path)
        print(path, f"thay {n_card} khung đầu")
        raise SystemExit

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    readers = [imageio.get_reader(next(Path(v).glob("*.mp4"))) for v in a.videos]
    lens = [r.count_frames() for r in readers]
    its = [iter(r) for r in readers]
    last = [next(it) for it in its]
    h, w = last[0].shape[:2]
    W, H = w, h * len(readers)
    S = json.loads((Path(a.mc_dir) / "summary.json").read_text())
    n = max(lens)
    path = out / "auto_landing_prototype_report.mp4"
    with imageio.get_writer(path, fps=a.fps, codec="libx264", quality=7, macro_block_size=8) as wr:
        if a.intro > 0:
            card = intro_card(W, H, S, a.baseline, a.title)
            for _ in range(int(a.intro * a.fps)):
                wr.append_data(card)
        for i in range(n):
            if i > 0:
                for j, it in enumerate(its):
                    if i < lens[j]:
                        last[j] = next(it, last[j])      # clip ngắn hơn: giữ khung cuối
            fr = np.concatenate([f[:, :w] for f in last], axis=0)
            wr.append_data(fr)
            if i == n - 1:
                Image.fromarray(fr).save(out / "poster.png")
    if a.speed != 1.0:
        import subprocess
        import imageio_ffmpeg
        tmp = path.with_suffix(".tmp.mp4")
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-i", str(path), "-filter:v",
                        f"setpts=PTS/{a.speed}", "-r", str(a.fps), "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-an", str(tmp)], check=True)
        tmp.replace(path)
    print(path, f"{W}x{H}", f"{(n + a.intro * a.fps) / a.fps / a.speed:.0f}s")
