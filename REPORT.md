# Báo cáo tiến độ — Auto Landing (prototype 1D + MuJoCo 3D)

*Cập nhật 2026-12-05. File này tóm tắt toàn bộ những gì đã làm, để người đọc (hoặc trợ lý AI đọc repo) nắm được dự án đang ở đâu.
Mọi con số dưới đây lấy từ các lần chạy có lưu trong `results/` (kèm `config_used.yaml` và git hash).*

---

## 1. Bài toán

Quadrotor hạ cánh xuống sàn tàu dao động theo sóng (nhấp nhô + lắc ngang + lắc dọc). Phi công điều khiển, có thể mắc lỗi
(trễ, run tay, hấp tấp, do dự, mất lệnh tạm thời). Autopilot có thể hạ an toàn nhưng người vận hành muốn giữ quyền chủ động.

**Câu hỏi:** khi nào bộ giám sát nên giành quyền từ phi công, trả lại khi nào, và chuyển thế nào cho **an toàn** (không chạm
cứng, không chạm khi sàn đang lắc) mà vẫn **mượt** (không giật lệnh) và **ít can thiệp** (phi công tự hạ được càng nhiều càng tốt)?

**Cách đóng khung:** điều khiển giám sát / runtime assurance kiểu Simplex: một bộ điều khiển "tin cậy" (autopilot) làm lưới an
toàn cho một bộ điều khiển "không tin cậy" (phi công). Đây không phải nghiên cứu HRI.

## 2. Ý tưởng chính của bộ giám sát đề xuất (c)

1. **Tập phục hồi được có điều kiện theo dự báo sàn.** Ở mỗi chu kỳ 50 Hz, bộ giám sát mô phỏng nhanh (rollout) kịch bản:
   *"phi công giữ nguyên lệnh hiện tại thêm τ_look = 0,3 s, sau đó α tăng dần và bộ cứu nhận quyền"*. Rollout chạy trên **cận
   trên của dải dự báo** chuyển động sàn (dự báo + dải bất định 2σ, nhân 1,25, cộng đệm 5 cm), có tính trễ lực đẩy và giới hạn lực
   đẩy. Trạng thái **an toàn** nếu trong 3 s tới không chạm sàn, hoặc chạm với tốc độ khép ≤ 0,8 m/s *và* sàn được dự báo yên.
   Biên an toàn âm thì giành quyền.
2. **Phân loại lý do giành quyền.**
   - *Sắp chạm khi sàn đang lắc*: autopilot chỉ **chặn đà hạ** (treo thấp 0,5 m) rồi trả quyền ngay khi ý định của phi công
     (dự đoán bằng rollout) sẽ đưa drone chạm mềm vào cửa sổ sàn yên.
   - *Sắp chạm quá nhanh*: autopilot **cứu** (giữ 1,2 m trên đỉnh dải dự báo), trả quyền theo hysteresis + dwell (biên > 0,3
     liên tục 0,5 s).
3. **Pha trộn α có giới hạn tốc độ** (0→1 trong 0,2 s): lệnh ra là u = α·u_auto + (1−α)·u_pilot, nên không có bước nhảy lệnh.
4. **Tín hiệu GO cho phi công** (kiểu đèn báo hạ cánh trên tàu): bật khi dự báo cho thấy nếu phi công bắt đầu hạ (sau thời gian
   phản ứng 1 s, với 0,45 m/s) thì sẽ chạm mềm vào sàn yên.
5. **Quy tắc dự phòng:** sau 3 lần giành quyền do tốc độ, hoặc giữ quyền liên tục quá 8 s (15 s nếu lý do là sàn lắc), hoặc quá
   60 s chưa hạ, thì autopilot hạ luôn. Trước khi hạ, autopilot cứu xong (tốc độ khép < 0,3 m/s) rồi mới chuyển sang hạ.

**Điểm khác các baseline:** (b) chỉ nhìn trạng thái hiện tại; (b′) có biên dừng giải tích nhưng không có dự báo sàn, nên không
biết thời điểm sàn yên. (c) kết hợp **dự báo có bất định + rollout có trễ cơ cấu + pha trộn mượt + gợi ý thời điểm cho phi công**.

## 3. Mô hình prototype 1D (kênh đứng)

| Thành phần | Mô hình | Code |
|---|---|---|
| Sóng / sàn | Phổ JONSWAP rời rạc thành 5 sóng sin mỗi kênh (heave, roll, pitch). Sàn "yên" khi \|roll\| < 2,5° và \|pitch\| < 1,5° (ngưỡng theo STANAG 4154). Ba cấp sóng SS3/SS4/SS5: Hs heave 0,35 / 0,65 / 1,0 m; tỉ lệ thời gian sàn yên 82% / 54% / 35% | `src/autoland/deck/` |
| Bộ dự báo | "Oracle + lỗi": chuyển động thật cộng lỗi Ornstein–Uhlenbeck tăng theo tầm dự báo (5% std tại 1 s), horizon 6 s, dải k = 2σ. Độ phủ đo được: 95,4% | `deck/predictor.py` |
| UAV | z̈ = u − g, u ∈ [0,3g; 1,6g], trễ lực đẩy bậc 1 τ = 0,08 s | `vehicle/vertical.py` |
| Autopilot | Chọn thời điểm chạm theo dự báo (sàn yên trong ±0,3 s, gần đỉnh sóng), quỹ đạo bậc 5, bám feedforward + PD; có các chế độ hold / arrest / land | `autopilot/vertical.py` |
| Phi công giả lập | 4 kiểu: **normal**, **hasty** (lao nhanh, không chờ sàn yên, không theo GO), **hesitant** (chậm, hay dừng giữa chừng), **dropout** (mất lệnh 1 s). Có trễ phản ứng, nhiễu OU, vòng vận tốc ổn định theo trễ | `pilots/models.py` |
| Tập phục hồi được | Rollout biên an toàn; dự đoán ý định phi công | `safety/recoverable.py` |
| Bộ phân xử | (a), (b), (b′), (c), (d), dùng chung giao diện cho 1D và 3D sau này | `arbiter/` |

Chạm **cứng** = tốc độ khép > 1,0 m/s **hoặc** chạm khi sàn không yên.

## 4. Các logic so sánh

| | Logic | Mô tả |
|---|---|---|
| (a) | Phi công thuần | Không giám sát |
| (b) | Chuyển cứng theo ngưỡng | Giành quyền nếu tốc độ khép > 0,9 m/s ở h < 1 m, hoặc h < 0,5 m mà sàn đang lắc; trả quyền khi tốc độ khép < 0,4 và h > 1,5 m. Có cùng quy tắc dự phòng K = 3 / 8 s và cùng cách "cứu xong rồi mới hạ" như (c) |
| (b′) | Lọc CBF biên dừng, không dự báo | u = max(u_pilot, u_cbf), với h_s = h − (v² − v_L²)₊ / (2a), bảo thủ theo gia tốc sàn lớn nhất |
| **(c)** | **Đề xuất** | Mục 2 |
| (d) | Autopilot thuần | Tham chiếu |

## 5. Kết quả

### 5.1 Kiểm chứng tập phục hồi được (M5)
`results/2026-12-05_M5_check_recoverable/summary.json`: lấy mẫu 10 000 trạng thái, gán nhãn, rồi chạy thật 3 s với dự báo cập
nhật 50 Hz.
- (c): 8 952 trạng thái được nhãn "phục hồi được" → **0 thất bại**. Ngay ngoài biên (−0,3 < m < 0): 5,6% thất bại, tức là tập
  không quá bảo thủ.
- (b′): 9 555 trạng thái được nhãn "an toàn" → 62 thất bại về tốc độ (không mô hình trễ lực đẩy), chưa tính chạm khi sàn lắc.
- Một lần rollout mất khoảng 0,15 ms, dư sức chạy thời gian thực ở 50 Hz.

### 5.2 Monte Carlo (kết quả chính)
`results/2026-12-05_mc_v3/` gồm: 5 logic × 4 kiểu phi công × 3 cấp sóng × 500 lần = **30 000 lần hạ**, cùng seed giữa các logic
(so sánh cặp). Tỉ lệ có khoảng tin cậy Wilson 95%, đại lượng liên tục có bootstrap; bảng đầy đủ ở `summary.md`, biểu đồ ở
`mc_overview.png`.

**Trung bình theo 4 kiểu phi công:**

| Cấp sóng | Logic | Chạm cứng % | Hạ được % | Phi công tự hạ % | Số lần giành quyền | ∫α dt (s) | Bước nhảy lệnh max (m/s²) |
|---|---|---|---|---|---|---|---|
| SS3 | (a) phi công thuần | 48.5 | 100.0 | 100 | 0.00 | 0.0 | 0.00 |
| SS3 | (b) chuyển cứng | 0.4 | 100.0 | 21 | 1.05 | 10.0 | 4.96 |
| SS3 | (b′) CBF không dự báo | 17.2 | 100.0 | 96 | 1.06 | 0.3 | 1.55 |
| SS3 | **(c) đề xuất** | 0.9 | 100.0 | 73 | 1.93 | 2.0 | 0.58 |
| SS3 | (d) autopilot thuần | 0.0 | 100.0 | 0 | – | 9.8 | 2.61 |
| SS4 | (a) phi công thuần | 66.5 | 100.0 | 100 | 0.00 | 0.0 | 0.00 |
| SS4 | (b) chuyển cứng | 1.0 | 100.0 | 10 | 2.18 | 16.6 | 6.31 |
| SS4 | (b′) CBF không dự báo | 42.2 | 100.0 | 97 | 1.93 | 0.3 | 3.63 |
| SS4 | **(c) đề xuất** | 0.2 | 100.0 | 67 | 3.21 | 5.4 | 0.67 |
| SS4 | (d) autopilot thuần | 0.0 | 100.0 | 0 | – | 14.5 | 2.61 |
| SS5 | (a) phi công thuần | 79.7 | 100.0 | 100 | 0.00 | 0.0 | 0.00 |
| SS5 | (b) chuyển cứng | 1.8 | 92.8 | 4 | 2.60 | 32.9 | 6.76 |
| SS5 | (b′) CBF không dự báo | 59.1 | 100.0 | 96 | 2.64 | 0.3 | 4.75 |
| SS5 | **(c) đề xuất** | 0.2 | 88.3 | 45 | 4.69 | 17.0 | 0.79 |
| SS5 | (d) autopilot thuần | 0.0 | 96.0 | 0 | – | 33.1 | 2.61 |

*"Phi công tự hạ" = lúc chạm α < 0,5, kể cả khi chạm cứng; với (a) và (b′) phần lớn là chạm cứng. "Hạ được" = chạm sàn trong
90 s. Với (d), bước nhảy lệnh max là lúc autopilot nhận lệnh ban đầu.*

**(b) và (c) theo từng kiểu phi công:**

| Cấp sóng | Phi công | Chạm cứng % (b) | Chạm cứng % (c) [CI 95%] | Tự hạ % (b) | Tự hạ % (c) | ∫α (b) | ∫α (c) | Δu max (b) | Δu max (c) |
|---|---|---|---|---|---|---|---|---|---|
| SS3 | normal | 0.4 | 0.0 [0.0; 0.8] | 20 | 96 | 10.1 | 0.6 | 4.74 | 0.38 |
| SS3 | hasty | 0.0 | 3.6 [2.3; 5.6] | 0 | 3 | 12.7 | 6.4 | 6.84 | 1.05 |
| SS3 | hesitant | 0.8 | 0.0 [0.0; 0.8] | 44 | 96 | 6.8 | 0.5 | 3.40 | 0.38 |
| SS3 | dropout | 0.2 | 0.0 [0.0; 0.8] | 18 | 95 | 10.3 | 0.7 | 4.88 | 0.51 |
| SS4 | normal | 0.4 | 0.0 [0.0; 0.8] | 8 | 95 | 16.9 | 1.5 | 5.78 | 0.53 |
| SS4 | hasty | 2.0 | 0.2 [0.0; 1.1] | 0 | 3 | 18.5 | 15.4 | 8.61 | 1.02 |
| SS4 | hesitant | 1.4 | 0.4 [0.1; 1.4] | 27 | 78 | 13.7 | 2.8 | 4.94 | 0.51 |
| SS4 | dropout | 0.2 | 0.2 [0.0; 1.1] | 7 | 92 | 17.2 | 2.0 | 5.92 | 0.62 |
| SS5 | normal | 0.2 | 0.2 [0.0; 1.1] | 2 | 68 | 33.6 | 8.5 | 6.24 | 0.72 |
| SS5 | hasty | 6.4 | 0.0 [0.0; 0.8] | 0 | 3 | 34.3 | 37.9 | 8.98 | 1.03 |
| SS5 | hesitant | 0.4 | 0.2 [0.0; 1.1] | 9 | 43 | 29.8 | 12.5 | 5.57 | 0.65 |
| SS5 | dropout | 0.0 | 0.4 [0.1; 1.4] | 2 | 67 | 33.8 | 9.0 | 6.24 | 0.77 |

**Đọc kết quả:**
- **So với (b) chuyển cứng.** Mức an toàn tương đương: chạm cứng ≤ 0,4% ở 11/12 ô với (c), 8/12 ô với (b). (c) tốt hơn rõ ở
  hasty SS5 (0% so với 6,4%) và kém hơn ở hasty SS3 (3,6% so với 0%). Với ba kiểu phi công không hấp tấp, (c) **để phi công tự
  hạ nhiều hơn nhiều** (43–96% so với 2–44%) và **can thiệp ít hơn 2–17 lần** (∫α). Với mọi kiểu phi công, **lệnh mượt hơn 6–13
  lần** (bước nhảy lệnh 0,4–1,0 so với 3,4–9,0 m/s²).
- **So với (b′) CBF không dự báo.** (b′) can thiệp rất ít nhưng chạm cứng 17–59%, gần như toàn bộ do chạm khi sàn đang lắc: không
  có dự báo thì không biết lúc nào sàn yên. Đây là lợi thế cốt lõi của việc đưa dự báo sàn vào tập phục hồi được.
- **So với (d) autopilot thuần.** (d) an toàn tuyệt đối trong mô phỏng nhưng phi công không còn quyền. (c) giữ được an toàn gần
  bằng (d) mà phi công vẫn tự hạ được phần lớn các lần.

### 5.3 Video
`scripts/render_video.py` phát lại quỹ đạo 1D trong cảnh MuJoCo (sàn tàu nhấp nhô và lắc, drone đổi màu theo người điều khiển),
đặt (b) và (c) cạnh nhau với cùng sóng, cùng phi công, cùng seed. `scripts/make_report_video.py` ghép 3 tình huống thành một
video khổ dọc (1280×1920, 36 s): 1 thẻ tóm tắt, sau đó 6 cảnh phát đồng thời (3 hàng, mỗi hàng (b) | (c)). File mp4 không đưa lên
git vì dung lượng; khung cuối ở `results/2026-12-05_report_video/poster.png`. Ba tình huống:
- `video_normal_ss4_s14`: (b) giành quyền 3 lần rồi autopilot hạ; (c) can thiệp 1 lần ngắn, phi công tự hạ.
- `video_normal_ss5_s56`: tương tự ở sóng cấp 5.
- `video_hasty_ss5_s110`: (b) giành quyền muộn và chạm khi sàn đang lắc (chạm cứng); (c) chạm mềm.

### 5.4 Mô phỏng MuJoCo 3D (Pha 3: M8–M11)
Bộ phân xử, phi công giả lập, autopilot và bộ dự báo **dùng lại nguyên code 1D**; chỉ thay mô hình phương tiện
(`run_episode(..., backend="3d")`).
- **Scene (M8, `src/autoland/mj/scene.py`):** quadrotor 1,5 kg dựng bằng MJCF (khớp tự do; lực đẩy tổng có trễ bậc 1
  τ = 0,08 s và cùng giới hạn [0,3g; 1,6g] như 1D; 3 mô-men thân). Sàn là thân có 3 khớp (heave, roll, pitch), mỗi bước 2 ms được
  đặt đúng vị trí và vận tốc theo mô hình sóng, nên tiếp xúc có vận tốc thật. Chỉ 4 chân càng va chạm với mặt sàn; chạm được phát
  hiện từ tiếp xúc MuJoCo. Kiểm tra: treo 10 s lệch 0 cm; khi bị ép xuống sàn, xuyên < 6 mm và nảy < 2 cm (gồm cả hình học sàn
  nghiêng).
- **Điều khiển (M9, `mj/controller3d.py`):** kênh đứng nhận thẳng lệnh u từ bộ phân xử (cùng nghĩa với 1D); kênh ngang giữ x, y trên
  tâm sàn bằng PD; tư thế điều khiển hình học trên SO(3). Bậc thang 1 m: theo z vọt lố 0,3%, xác lập 1,3 s; theo x vọt lố 0,7%,
  xác lập 1,7 s; khi hạ trên sàn SS4, lệch x, y gần 0.
- **Khớp 1D ↔ 3D (M10, `scripts/check_3d_vs_1d.py`):** 50 seed × 4 logic × 2 kiểu phi công (normal, hasty) cho mỗi cấp sóng.
  Kết cục (hạ được, chạm cứng, phi công tự hạ) trùng nhau ở **96% (SS3), 95% (SS4), 93% (SS5)** số episode. Tỉ lệ tổng gần như
  giữ nguyên: (c) với phi công normal 0% chạm cứng trên cả 3D. `results/2026-12-05_M10_3d_vs_1d_ss*/summary.md`.
- **Video 3D (M11):** `scripts/render_video.py --backend 3d` dựng lại đúng mô hình vật lý và phát trạng thái đã log (drone nghiêng,
  x, y và tiếp xúc thật); overlay thêm biên an toàn còn lại của (c). Ba tình huống như mục 5.3 cho cùng kết cục trên 3D; ca hasty,
  (b) chạm còn mạnh hơn (1,49 m/s). Video ghép: `results/2026-12-05_report_video_3d/` (mp4 không đưa lên git; có poster.png).

## 6. Hạn chế hiện tại và bước tiếp theo

**Hạn chế (prototype):** Monte Carlo lớn mới chạy trên 1D (3D mới kiểm khớp 50 seed/cấu hình); sàn chưa có chuyển động ngang
(surge/sway/yaw); bộ dự báo là "oracle + lỗi tổng hợp", chưa phải bộ dự báo học từ dữ liệu;
phi công là mô hình giả lập; tham số chưa tối ưu.

**Đã biết, sẽ xử lý ở bản đầy đủ:**
1. Phi công **hasty** gần như không tự hạ được dưới (c) (~3%) và bị giành quyền 4–6 lần mỗi lần hạ. Ở SS3, (c) còn 3,6% chạm cứng
   (bản trước với τ_look = 0,7 s là ~0%, nhưng khi đó phi công thường chỉ tự hạ được 0–15%). Hướng xử lý: τ_look theo lý do
   giành quyền hoặc theo tốc độ hạ.
2. SS5: phi công tự hạ 43–68%; cửa sổ sàn yên ngắn nên tín hiệu GO hiếm khi bật. Quy tắc "60 s chưa hạ thì autopilot hạ" nên đổi
   thành mốc theo pin.
3. Tín hiệu GO và quy tắc 60 s hiện chỉ có ở (c); khi viết bài sẽ thêm biến thể (b) có cùng các cơ chế này để so sánh tách bạch.

**Bước tiếp theo:** Monte Carlo trên 3D; sàn 6 bậc tự do; bộ dự báo thực tế hơn (học từ chuỗi sóng); thí nghiệm độ nhạy (sai số dự báo, trễ phi công, τ_look); sau đó viết bài.

## 7. Lịch sử kết quả

| Thư mục | Nội dung |
|---|---|
| `results/2026-12-05_M2_autopilot_only/` | Autopilot thuần: 0 chạm cứng; hạ được 100 / 100 / 95% ở SS3/4/5 |
| `results/2026-12-05_M5_check_recoverable/` | Kiểm chứng tập phục hồi được (mục 5.1) |
| `results/2026-12-05_mc_base/` | MC đầu tiên (τ_look = 0,7 s, chưa có GO / phân loại lý do). Đã cũ |
| `results/2026-12-05_mc_v2/` | Chạy lại (c) sau cải tiến. Đã cũ (b chưa sửa) |
| **`results/2026-12-05_mc_v3/`** | **Kết quả hiện hành**: chạy lại (b) sau khi sửa "cứu xong rồi mới hạ", ghép với (c) của v2. Các baseline (a), (b′), (d) không đổi giữa các phiên bản (đã kiểm tra tái lập 72/72 episode trùng khớp) |
| `results/2026-12-05_video_*/`, `results/2026-12-05_report_video/` | Video phát lại 1D (poster + config) |
| `results/2026-12-05_M10_3d_vs_1d_ss3|ss4|ss5/` | Khớp kết cục 1D ↔ 3D (mục 5.4) |
| `results/2026-12-05_video3d_*/`, `results/2026-12-05_report_video_3d/` | Video MuJoCo 3D |

## 8. Chạy lại

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev,video]"
.venv/bin/python -m pytest -q                                   # 19 test
.venv/bin/python scripts/check_recoverable.py --n 10000         # mục 5.1
.venv/bin/python scripts/run_mc.py --name mc                    # mục 5.2 (30 000 lần, ~15–20 phút / 14 luồng)
.venv/bin/python scripts/plot_mc.py results/<ngày>_mc
MUJOCO_GL=egl .venv/bin/python scripts/render_video.py --pilot normal --sea ss4 --seed 14
.venv/bin/python scripts/check_3d_vs_1d.py --n 50 --sea ss4      # mục 5.4 (khớp 1D ↔ 3D)
MUJOCO_GL=egl .venv/bin/python scripts/render_video.py --backend 3d --pilot normal --sea ss4 --seed 14
```
Mọi tham số ở `configs/base.yaml` (+ `configs/sea/ss*.yaml`). Ghi đè từ dòng lệnh: `--set arbiters.recoverable.tau_look=0.5`.
