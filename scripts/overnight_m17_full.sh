#!/usr/bin/env bash
# MC đầy đủ cho M17 (chạy qua đêm, ~1,5–2 giờ, 8 tiến trình, ưu tiên thấp):
#   1) bộ dự báo AR + conformal ε=0,2 trên sàn 50 thành phần — kết quả chính mới
#   2) oracle trên cùng sàn 50 thành phần — đối chứng
# Dùng: bash scripts/overnight_m17_full.sh   (log: results/overnight_m17.log)
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=results/overnight_m17.log
N=${N:-500}
{
  echo "== bắt đầu $(date)"
  nice -n 10 $PY scripts/run_mc.py --name mc_v5_ar_eps0.2 --n $N --workers 8 \
      --set sea_override.n_components=50 predictor.type=ar predictor.ar.eps=0.2 safety.band_scale=1.0
  nice -n 10 $PY scripts/run_mc.py --name mc_v5_oracle_n50 --n $N --workers 8 --set sea_override.n_components=50
  echo "== xong $(date)"
} > "$LOG" 2>&1
