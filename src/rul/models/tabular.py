"""Tabular models: a linear baseline and gradient-boosted trees.

* Linear regression is the honest baseline: if a fancy model cannot beat it,
  the fancy model is not earning its complexity.
* XGBoost captures non-linear interactions between the rolling features
  (e.g. "slope of s11 is high AND std of s4 is rising").
* A second XGBoost with a *quantile* loss predicts the 10th and 90th
  percentiles of RUL, which gives the uncertainty band shown in the app.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def make_linear() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])


def make_xgb(params: dict, seed: int = 42) -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        **params,
    )


def make_xgb_quantile(params: dict, quantiles: list[float], seed: int = 42) -> XGBRegressor:
    """One model, several quantiles (supported natively since XGBoost 2.0)."""
    return XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=np.asarray(quantiles, dtype=float),
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        **params,
    )
