"""Rolling-window features for the tabular models (linear regression, XGBoost).

A single sensor reading is noisy. Degradation shows up as a slow *trend*, so for
every sensor and every window size w we compute, using only the last w cycles:

    mean   -> the smoothed level
    std    -> how jumpy the signal is
    slope  -> least-squares trend (units per cycle): is it drifting, and how fast?
plus
    diff   -> cycle-to-cycle change of the short rolling mean (rate of change)

All windows are *causal*: the feature at cycle t only looks at cycles <= t of the
same engine. That matches real life (you cannot see the future) and is checked
by a unit test.

Implementation note: the slope of y on t over a window has the closed form
    slope = (n*Σty - Σt*Σy) / (n*Σt² - (Σt)²)
so one grouped rolling *sum* per window gives mean, std and slope for every
sensor at once -- much faster than calling np.polyfit for each window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import LABEL_COLS


def _grouped_rolling_sum(frame: pd.DataFrame, units: pd.Series, window: int) -> pd.DataFrame:
    rolled = frame.groupby(units.to_numpy(), sort=False).rolling(window, min_periods=1).sum()
    return rolled.reset_index(level=0, drop=True).sort_index()


def add_rolling_features(
    df: pd.DataFrame,
    sensors: list[str],
    windows: list[int],
    use_cycle: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (table, feature_columns). `df` must hold unit, cycle and sensors."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    units = df["unit"]
    t = df["cycle"].astype(float)

    feats: dict[str, pd.Series] = {}
    if use_cycle:
        feats["cycle_feat"] = t
    for s in sensors:
        feats[s] = df[s]

    for w in windows:
        base = {"n": pd.Series(1.0, index=df.index), "t": t, "tt": t * t}
        for s in sensors:
            y = df[s]
            base[f"y_{s}"] = y
            base[f"yy_{s}"] = y * y
            base[f"ty_{s}"] = t * y
        sums = _grouped_rolling_sum(pd.DataFrame(base), units, w)
        n, st, stt = sums["n"], sums["t"], sums["tt"]
        denom = n * stt - st**2
        for s in sensors:
            sy, syy, sty = sums[f"y_{s}"], sums[f"yy_{s}"], sums[f"ty_{s}"]
            mean = sy / n
            var = ((syy - sy**2 / n) / (n - 1).where(n > 1)).clip(lower=0)
            slope = ((n * sty - st * sy) / denom.where(denom > 1e-9)).fillna(0.0)
            feats[f"{s}_mean{w}"] = mean
            feats[f"{s}_std{w}"] = np.sqrt(var).fillna(0.0)
            feats[f"{s}_slope{w}"] = slope

    w0 = min(windows)
    for s in sensors:
        feats[f"{s}_diff"] = feats[f"{s}_mean{w0}"].groupby(units.to_numpy()).diff().fillna(0.0)

    feature_cols = list(feats.keys())
    keep = ["unit", "cycle"] + [c for c in LABEL_COLS + ["condition"] if c in df.columns]
    table = pd.concat([df[keep], pd.DataFrame(feats)], axis=1)
    return table, feature_cols
