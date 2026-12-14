"""Deployable predictors: raw sensor history in -> RUL (+ band) per cycle out.

Each predictor bundles EVERYTHING needed at inference time -- the fitted
normaliser, the feature settings and the model -- so the Streamlit app (or any
other caller) only has to do:

    pred = load_predictor(artifact_dir, "xgboost")
    out  = pred.predict_history(raw_df)   # columns: unit, cycle, rul_pred, rul_lo, rul_hi

Bundling avoids the classic deployment bug where the app preprocesses data
slightly differently from training.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .data import sort_rows
from .features import add_rolling_features
from .models.deep import build_network, predict_network
from .preprocessing import ConditionNormalizer
from .sequences import make_sequences

TABULAR = {"linear", "xgboost"}
SEQUENCE = {"cnn", "lstm"}


class TabularRULPredictor:
    def __init__(self, name: str, normalizer: ConditionNormalizer, windows: list[int],
                 use_cycle: bool, model, rul_cap: float, quantile_model=None,
                 quantiles: tuple[float, float] = (0.1, 0.9)) -> None:
        self.name = name
        self.normalizer = normalizer
        self.windows = list(windows)
        self.use_cycle = use_cycle
        self.model = model
        self.rul_cap = rul_cap
        self.quantile_model = quantile_model
        self.quantiles = tuple(quantiles)

    @property
    def sensors(self) -> list[str]:
        return self.normalizer.sensors_

    def features(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        normed = self.normalizer.transform(sort_rows(raw))
        return add_rolling_features(normed, self.sensors, self.windows, self.use_cycle)

    def predict_history(self, raw: pd.DataFrame) -> pd.DataFrame:
        table, cols = self.features(raw)
        X = table[cols]
        out = table[["unit", "cycle"]].copy()
        pred = np.clip(self.model.predict(X), 0, self.rul_cap)
        out["rul_pred"] = pred
        if self.quantile_model is not None:
            q = np.clip(self.quantile_model.predict(X), 0, self.rul_cap)
            # quantile models are trained separately, so make sure lo <= pred <= hi
            out["rul_lo"] = np.minimum(q[:, 0], pred)
            out["rul_hi"] = np.maximum(q[:, -1], pred)
        else:
            out["rul_lo"] = np.nan
            out["rul_hi"] = np.nan
        return out

    def predict_last(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Prediction at the most recent cycle of each engine."""
        out = self.predict_history(raw)
        return out.loc[out.groupby("unit")["cycle"].idxmax()].reset_index(drop=True)

    def save(self, directory: Path) -> Path:
        path = Path(directory) / f"{self.name}.joblib"
        joblib.dump(self, path)
        return path


class SequenceRULPredictor:
    def __init__(self, name: str, normalizer: ConditionNormalizer, seq_len: int,
                 arch: dict, rul_cap: float, mc_samples: int = 50,
                 quantiles: tuple[float, float] = (0.1, 0.9)) -> None:
        self.name = name
        self.normalizer = normalizer
        self.seq_len = seq_len
        self.arch = dict(arch)
        self.rul_cap = rul_cap
        self.mc_samples = mc_samples
        self.quantiles = tuple(quantiles)
        self.network = build_network(name, len(normalizer.sensors_), self.arch)

    @property
    def sensors(self) -> list[str]:
        return self.normalizer.sensors_

    def sequences(self, raw: pd.DataFrame, target_col: str | None = None, last_only: bool = False):
        normed = self.normalizer.transform(sort_rows(raw))
        return make_sequences(normed, self.sensors, self.seq_len, target_col, last_only)

    def predict_last(self, raw: pd.DataFrame, mc_samples: int | None = None) -> pd.DataFrame:
        """Prediction at the most recent cycle of each engine (cheap: one window per engine)."""
        return self.predict_history(raw, mc_samples, last_only=True)

    def predict_history(self, raw: pd.DataFrame, mc_samples: int | None = None,
                        last_only: bool = False) -> pd.DataFrame:
        seq = self.sequences(raw, last_only=last_only)
        mc = self.mc_samples if mc_samples is None else mc_samples
        mean, samples = predict_network(self.network, seq["X"], self.rul_cap, mc_samples=mc)
        point, _ = predict_network(self.network, seq["X"], self.rul_cap)  # deterministic estimate
        out = pd.DataFrame({"unit": seq["unit"], "cycle": seq["cycle"]})
        out["rul_pred"] = np.clip(point, 0, self.rul_cap)
        if samples is not None:
            lo, hi = np.quantile(samples, self.quantiles, axis=0)
            out["rul_lo"] = np.clip(np.minimum(lo, point), 0, self.rul_cap)
            out["rul_hi"] = np.clip(np.maximum(hi, point), 0, self.rul_cap)
        else:
            out["rul_lo"] = np.nan
            out["rul_hi"] = np.nan
        return out

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        torch.save(self.network.state_dict(), directory / f"{self.name}.pt")
        meta = {k: v for k, v in self.__dict__.items() if k != "network"}
        path = directory / f"{self.name}.joblib"
        joblib.dump(meta, path)
        return path

    @classmethod
    def load(cls, directory: Path, name: str) -> "SequenceRULPredictor":
        directory = Path(directory)
        meta = joblib.load(directory / f"{name}.joblib")
        obj = cls.__new__(cls)
        obj.__dict__.update(meta)
        obj.network = build_network(name, len(obj.normalizer.sensors_), obj.arch)
        state = torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True)
        obj.network.load_state_dict(state)
        obj.network.eval()
        return obj


def load_predictor(directory: str | Path, name: str):
    directory = Path(directory)
    if name in SEQUENCE:
        return SequenceRULPredictor.load(directory, name)
    return joblib.load(directory / f"{name}.joblib")


def available_models(directory: str | Path) -> list[str]:
    meta_path = Path(directory) / "metadata.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())["models"]
    return [p.stem for p in Path(directory).glob("*.joblib")]
