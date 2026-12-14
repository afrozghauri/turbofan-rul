"""Turning RUL predictions into a maintenance decision.

Rule: raise an alert for an engine the first time its predicted RUL has been
<= THRESHOLD for PERSISTENCE consecutive cycles.

Why persistence? Predictions wobble from cycle to cycle. Requiring a few
consecutive low readings stops one noisy prediction from grounding an aircraft.

How do we judge a threshold? On validation engines we know the real failure
time, so for each engine we measure the *lead time* = true cycles left when the
alert fired:
    lead < min_lead          -> "late"   (too little time to act; dangerous)
    min_lead <= lead <= max  -> "on time"
    lead > max_lead          -> "early"  (useful life wasted)
    never alerted            -> "missed" (worst case)
We sweep thresholds and pick the one with the most on-time alerts, breaking
ties toward fewer late/missed alerts (safety first), then toward the middle of
the tied range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def first_alert(pred: pd.DataFrame, threshold: float, persistence: int = 1,
                column: str = "rul_pred") -> pd.DataFrame:
    """For each unit: the cycle at which the alert first fires (NaN if never)."""
    rows = []
    for unit, g in pred.sort_values(["unit", "cycle"]).groupby("unit"):
        below = (g[column].to_numpy() <= threshold).astype(int)
        run = np.convolve(below, np.ones(persistence, dtype=int), mode="full")[: len(below)]
        hits = np.flatnonzero(run >= persistence)
        rows.append({"unit": unit, "alert_cycle": float(g["cycle"].iloc[hits[0]]) if len(hits) else np.nan})
    return pd.DataFrame(rows)


def evaluate_rule(pred: pd.DataFrame, truth: pd.DataFrame, threshold: float, persistence: int,
                  min_lead: float, max_lead: float, column: str = "rul_pred") -> tuple[dict, pd.DataFrame]:
    """`truth` needs unit, cycle, rul_true for full run-to-failure engines."""
    alerts = first_alert(pred, threshold, persistence, column)
    # cycle + true RUL is the same number on every row of an engine: its failure cycle
    fail_cycle = (truth["cycle"] + truth["rul_true"]).groupby(truth["unit"]).first().rename("failure_cycle")
    df = alerts.merge(fail_cycle, left_on="unit", right_index=True)
    df["lead_time"] = df["failure_cycle"] - df["alert_cycle"]
    status = np.select(
        [df["alert_cycle"].isna(), df["lead_time"] < min_lead, df["lead_time"] > max_lead],
        ["missed", "late", "early"], default="on_time",
    )
    df["status"] = status
    n = len(df)
    summary = {
        "threshold": float(threshold),
        "persistence": int(persistence),
        "on_time_rate": float(np.mean(status == "on_time")),
        "late_rate": float(np.mean(status == "late")),
        "early_rate": float(np.mean(status == "early")),
        "missed_rate": float(np.mean(status == "missed")),
        "median_lead_time": float(np.nanmedian(df["lead_time"])) if df["lead_time"].notna().any() else float("nan"),
        "n_engines": int(n),
    }
    return summary, df


def sweep_thresholds(pred: pd.DataFrame, truth: pd.DataFrame, thresholds, persistence: int,
                     min_lead: float, max_lead: float, column: str = "rul_pred") -> pd.DataFrame:
    rows = [evaluate_rule(pred, truth, t, persistence, min_lead, max_lead, column)[0] for t in thresholds]
    return pd.DataFrame(rows)


def choose_threshold(sweep: pd.DataFrame) -> float:
    """Best on-time rate, then fewest late/missed. If several thresholds tie,
    take the MIDDLE of that plateau: it is the most robust choice, with room for
    error on both sides (the lowest tied value sits right next to the
    "too late" cliff, the highest next to "too early")."""
    s = sweep.assign(unsafe=sweep["late_rate"] + sweep["missed_rate"])
    best = s[np.isclose(s["on_time_rate"], s["on_time_rate"].max())]
    best = best[np.isclose(best["unsafe"], best["unsafe"].min())].sort_values("threshold")
    return float(best["threshold"].iloc[(len(best) - 1) // 2])
