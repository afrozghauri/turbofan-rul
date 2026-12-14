"""Evaluation metrics.

RMSE treats a prediction that is 20 cycles too early the same as one that is 20
cycles too late. In maintenance those are NOT the same:

* too EARLY (predict 30 left, really 50 left) -> you service the engine a bit
  soon and waste some life. Annoying, but safe.
* too LATE (predict 50 left, really 30 left) -> the engine may fail in service.

NASA's PHM08 scoring function encodes this asymmetry. With d = predicted - true:
    s = exp(-d/13) - 1   if d < 0  (early)
    s = exp( d/10) - 1   if d >= 0 (late, grows faster)
Lower is better; the per-engine scores are summed.
"""
from __future__ import annotations

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_pred - y_true)))


def nasa_score(y_true, y_pred) -> float:
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(s))


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
        "n": int(len(y_true)),
    }
