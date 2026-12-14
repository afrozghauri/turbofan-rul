"""End-to-end smoke test: train every model on tiny synthetic data, reload, predict."""
import json

import yaml

from rul import explain, train
from rul.config import DEFAULT_CONFIG
from rul.data import load_subset
from rul.predictors import load_predictor


def _config(tmp_path, synth_dir):
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg.update(data_dir=str(synth_dir), artifacts_dir=str(tmp_path / "art"), reports_dir=str(tmp_path / "rep"))
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_train_explain_and_reload(tmp_path, synth_dir):
    cfg_path = _config(tmp_path, synth_dir)
    meta = train.main(["--config", str(cfg_path), "--quick", "--tune"])
    assert set(meta["models"]) == {"linear", "xgboost", "cnn", "lstm"}
    assert not set(meta["train_units"]) & set(meta["val_units"])

    out = explain.main(["--config", str(cfg_path)])
    assert "sensor_importance" in out and "alerts" in out

    _, test, _ = load_subset(synth_dir, "FD001")
    engine = test[test["unit"] == 1]
    for name in meta["models"]:
        pred = load_predictor(tmp_path / "art" / "FD001", name).predict_history(engine)
        assert len(pred) == len(engine)
        assert pred["rul_pred"].between(0, meta["rul_cap"]).all()
    assert json.loads((tmp_path / "art" / "FD001" / "metadata.json").read_text())["best_model"] in meta["models"]


def test_multi_condition_subset(tmp_path, synth_dir):
    cfg_path = _config(tmp_path, synth_dir)
    meta = train.main(["--config", str(cfg_path), "--dataset", "FD002", "--quick", "--models", "linear", "xgboost"])
    assert meta["dataset"] == "FD002" and len(meta["sensors"]) > 0
