"""Operating-condition normalisation and sensor selection.

Why normalise *per operating condition*?
In FD002/FD004 the engine flies at 6 different settings (altitude, Mach,
throttle). A sensor such as fan-inlet temperature jumps by hundreds of units
when the setting changes -- that jump has nothing to do with wear. If we
z-score each sensor *within its own condition*, those jumps vanish and only the
slow degradation trend is left for the model to learn.

The class follows the scikit-learn `fit` / `transform` pattern on purpose:
statistics are learned on training engines only and then re-used unchanged on
validation / test / app data, so no information leaks from evaluation data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import ID_COLS, OP_COLS, SENSOR_COLS

LABEL_COLS = ["rul", "rul_true"]


class ConditionNormalizer:
    def __init__(
        self,
        n_conditions: int = 1,
        std_threshold: float = 1e-4,
        min_abs_corr: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.n_conditions = n_conditions
        self.std_threshold = std_threshold
        self.min_abs_corr = min_abs_corr
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, target_col: str = "rul") -> "ConditionNormalizer":
        if self.n_conditions > 1:
            # Scale op settings first: op1 spans ~0-42 while op2 spans ~0-0.84,
            # and K-means uses Euclidean distance.
            self.cluster_ = make_pipeline(
                StandardScaler(),
                KMeans(n_clusters=self.n_conditions, n_init=10, random_state=self.seed),
            ).fit(df[OP_COLS].to_numpy())
        else:
            self.cluster_ = None

        cond = self.assign_conditions(df)
        grouped = df[SENSOR_COLS].groupby(cond)
        self.means_ = grouped.mean()
        self.stds_ = grouped.std(ddof=0)

        normed = self._normalize(df[SENSOR_COLS], cond)
        within_std = self.stds_.max(axis=0)  # largest within-condition spread
        with warnings.catch_warnings():  # constant sensors -> undefined correlation (NaN -> 0)
            warnings.simplefilter("ignore")
            corr = normed.corrwith(df[target_col], method="spearman").abs().fillna(0.0)

        keep = (within_std > self.std_threshold) & (corr >= self.min_abs_corr)
        self.sensors_ = [s for s in SENSOR_COLS if keep[s]]
        self.sensor_report_ = pd.DataFrame(
            {"within_condition_std": within_std, "abs_spearman_corr": corr, "kept": keep}
        )
        if not self.sensors_:
            raise RuntimeError("No informative sensors left; check thresholds in config.yaml")
        return self

    # ------------------------------------------------------------ transform
    def assign_conditions(self, df: pd.DataFrame) -> np.ndarray:
        if self.cluster_ is None:
            return np.zeros(len(df), dtype=int)
        return self.cluster_.predict(df[OP_COLS].to_numpy())

    def _normalize(self, sensors: pd.DataFrame, cond: np.ndarray) -> pd.DataFrame:
        mu = self.means_.loc[cond, sensors.columns].to_numpy()
        sd = self.stds_.loc[cond, sensors.columns].to_numpy()
        sd = np.where(sd < 1e-12, 1.0, sd)  # constant sensor -> avoid divide-by-zero
        return pd.DataFrame((sensors.to_numpy() - mu) / sd, columns=sensors.columns, index=sensors.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return unit, cycle, condition, the kept sensors (normalised) and any labels."""
        cond = self.assign_conditions(df)
        out = df[ID_COLS].copy()
        out["condition"] = cond
        normed = self._normalize(df[SENSOR_COLS], cond)
        out[self.sensors_] = normed[self.sensors_]
        for col in LABEL_COLS:
            if col in df.columns:
                out[col] = df[col].to_numpy()
        return out

    def fit_transform(self, df: pd.DataFrame, target_col: str = "rul") -> pd.DataFrame:
        return self.fit(df, target_col).transform(df)
