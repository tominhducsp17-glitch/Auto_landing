import yaml
from autoland.config import load_config, make_result_dir


def test_load_and_save(tmp_path):
    cfg = load_config(overrides={"sea_state": "ss3"})
    assert cfg["sea"]["name"] == "ss3"
    d = make_result_dir("t", cfg, base=tmp_path)
    back = yaml.safe_load((d / "config_used.yaml").read_text())
    assert back["vehicle"] == cfg["vehicle"] and "git" in back["meta"]
