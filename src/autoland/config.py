"""Nạp cấu hình yaml, ghép sea state, lưu config + git hash vào thư mục kết quả."""
from __future__ import annotations

import copy
import datetime as _dt
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Đọc base.yaml (hoặc path), áp overrides, rồi gắn mục `sea` từ configs/sea/<sea_state>.yaml."""
    path = Path(path) if path else CONFIG_DIR / "base.yaml"
    cfg = yaml.safe_load(path.read_text())
    if overrides:
        cfg = deep_merge(cfg, overrides)
    sea_name = cfg["sea_state"]
    sea = yaml.safe_load((CONFIG_DIR / "sea" / f"{sea_name}.yaml").read_text())
    cfg["sea"] = deep_merge(sea, cfg.get("sea_override", {}) or {})
    return cfg


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def make_result_dir(name: str, cfg: dict, base: Path | None = None) -> Path:
    base = base or ROOT / "results"
    d = base / f"{_dt.date.today().isoformat()}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"git": git_hash(), "created": _dt.datetime.now().isoformat(timespec="seconds")}
    (d / "config_used.yaml").write_text(yaml.safe_dump({"meta": meta, **cfg}, sort_keys=False, allow_unicode=True))
    return d
