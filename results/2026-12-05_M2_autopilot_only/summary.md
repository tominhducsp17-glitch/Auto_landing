# M2 — autopilot thuần (dự báo oracle + lỗi danh định σ_rel=0.05, dải 2σ), 2026-12-05

| SS | N | Hạ được (≤90 s) | Chạm cứng | v_close trung vị / max (m/s) | t chạm trung vị (s) | ms/episode |
|---|---|---|---|---|---|---|
| ss3 | 100 | 1.00 | 0.000 | 0.30 / 0.33 | 9.4 | 132 |
| ss4 | 100 | 1.00 | 0.000 | 0.31 / 0.52 | 12.7 | 220 |
| ss5 | 100 | 0.95 | 0.000 | 0.32 / 0.64 | 23.7 | 487 |

Seed 0..99, h0 ∈ [5, 8] m. Sửa lỗi "bỏ dở kế hoạch" (giữ cam kết thời điểm chạm) trước khi chạy bảng này.
