# Auto_landing

Chuyển quyền an toàn và mượt giữa phi công và autopilot khi quadrotor hạ cánh trên sàn dao động theo sóng.
Bộ giám sát dựa trên **tập phục hồi được có điều kiện theo dự báo chuyển động sàn (có lượng hoá bất định)**,
pha trộn lệnh có giới hạn tốc độ, hysteresis khi trả quyền.

## Trạng thái
**Báo cáo tiến độ đầy đủ (bài toán, phương pháp, kết quả, hạn chế, bước tiếp theo): [REPORT.md](REPORT.md).**

Prototype 1D (kênh đứng, numpy): Monte Carlo 30 000 lần hạ (5 logic × 4 kiểu phi công × 3 cấp sóng × 500), kết quả ở
`results/2026-12-05_mc_v3/` (summary.md, mc_overview.png). Video MuJoCo phát lại quỹ đạo 1D, (b) và (c) cạnh nhau.
Backend MuJoCo 3D (quadrotor đầy đủ + sàn 3 bậc tự do) dùng lại nguyên bộ phân xử; kết cục khớp 1D ở 93–96% episode.

| Logic | Mô tả |
|---|---|
| (a) | Phi công thuần |
| (b) | Chuyển cứng theo ngưỡng trên trạng thái hiện tại |
| (b′) | Bộ lọc CBF stopping-margin không dự báo (dạng IIT Kanpur 2026) |
| **(c)** | **Đề xuất**: giành quyền khi kịch bản "phi công giữ lệnh τ giây rồi mới cứu" rời tập phục hồi được (rollout trên dải dự báo); pha trộn α; trả quyền có hysteresis |
| (d) | Autopilot thuần (tham chiếu) |

Kết quả từng mốc nằm trong `results/<ngày>_<tên>/` (kèm config đã dùng + git hash).

## Cấu trúc
```
src/autoland/  deck/ (phổ JONSWAP, chuyển động sàn, bộ dự báo + dải bất định)
               vehicle/ (UAV 1D)  pilots/ (phi công giả lập 4 kiểu)  autopilot/ (chọn thời điểm chạm theo dự báo)
               safety/ (tập phục hồi được)  arbiter/ (a, b, b′, c, d — dùng chung 1D/3D)  sim/ (episode, factory)
               mj/ (MuJoCo 3D: scene, controller3d, uav3d)
configs/       base.yaml + sea/ss3|ss4|ss5.yaml   (mọi tham số)
scripts/       run_mc.py, plot_mc.py, plot_episode.py, check_recoverable.py, quick_stats.py, render_video.py, make_report_video.py, check_3d_vs_1d.py
tests/         pytest
```

## Chạy
```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python scripts/plot_episode.py --arbiter recoverable --pilot hasty --sea ss4 --seed 0
.venv/bin/python scripts/check_recoverable.py --n 10000          # kiểm chứng tập phục hồi được
.venv/bin/python scripts/run_mc.py --name mc_base                 # Monte Carlo đầy đủ
.venv/bin/python scripts/plot_mc.py results/<ngày>_mc_base
uv pip install --python .venv/bin/python -e ".[video]"
MUJOCO_GL=egl .venv/bin/python scripts/render_video.py --pilot normal --sea ss4 --seed 14   # video (b) vs (c)
```
