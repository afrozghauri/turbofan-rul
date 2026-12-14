"""Reading the NASA C-MAPSS text files and building RUL labels.

File format (space separated, no header, 26 columns):
    unit, cycle, op_setting_1..3, sensor_1..21

* train_FD00x.txt : every engine is run until it FAILS (run-to-failure).
* test_FD00x.txt  : every engine is cut off at some point BEFORE failure.
* RUL_FD00x.txt   : the true remaining cycles of each test engine at its last row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["unit", "cycle"]
OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLS = ID_COLS + OP_COLS + SENSOR_COLS
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def read_cmapss_txt(path: str | Path) -> pd.DataFrame:
    """Read one C-MAPSS file into a tidy DataFrame with named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1, how="all")  # the raw files end each line with spaces
    if df.shape[1] < len(RAW_COLS):
        raise ValueError(f"{path}: expected {len(RAW_COLS)} columns, found {df.shape[1]}")
    df = df.iloc[:, : len(RAW_COLS)]
    df.columns = RAW_COLS
    df[ID_COLS] = df[ID_COLS].astype(int)
    return sort_rows(df)


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows must be ordered by engine then time: rolling features depend on it."""
    return df.sort_values(ID_COLS).reset_index(drop=True)


def load_subset(data_dir: str | Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (train, test, true_rul_at_end_of_each_test_engine)."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
    data_dir = Path(data_dir)
    files = {k: data_dir / f"{k}_{subset}.txt" for k in ("train", "test", "RUL")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing data files:\n  " + "\n  ".join(missing)
            + "\nRun `python scripts/download_data.py` first (see README)."
        )
    train = read_cmapss_txt(files["train"])
    test = read_cmapss_txt(files["test"])
    rul = pd.read_csv(files["RUL"], sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)
    n_test_units = test["unit"].nunique()
    if len(rul) != n_test_units:
        raise ValueError(f"RUL file has {len(rul)} rows but test set has {n_test_units} engines")
    return train, test, rul


def add_train_rul(df: pd.DataFrame, cap: float) -> pd.DataFrame:
    """Train engines run to failure, so RUL = last_cycle - current_cycle.

    `rul_true` is the real value; `rul` is the capped (piecewise-linear) target
    the models learn.
    """
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul_true"] = (last - df["cycle"]).astype(float)
    df["rul"] = df["rul_true"].clip(upper=cap)
    return df


def add_test_rul(df: pd.DataFrame, rul_at_end: np.ndarray, cap: float) -> pd.DataFrame:
    """Test engines stop early; the RUL file tells us how many cycles were left
    at the final row, so RUL at any row = rul_at_end + (last_cycle - cycle)."""
    df = df.copy()
    units = np.sort(df["unit"].unique())
    end_rul = pd.Series(rul_at_end, index=units)
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul_true"] = df["unit"].map(end_rul) + (last - df["cycle"])
    df["rul"] = df["rul_true"].clip(upper=cap)
    return df


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per engine: its most recent cycle (what the test set is scored on)."""
    idx = df.groupby("unit")["cycle"].idxmax()
    return df.loc[idx].sort_values("unit").reset_index(drop=True)


def split_units(units: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ENGINE IDs (not rows) into train / validation.

    Splitting rows at random would put cycle 100 of engine 7 in training and
    cycle 101 of engine 7 in validation. Those rows are almost identical, so the
    validation score would look great while the model is really just
    memorising engines -- that is data leakage.
    """
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    shuffled = rng.permutation(units)
    n_val = max(1, int(round(len(units) * val_fraction)))
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])
