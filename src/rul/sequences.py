"""Turn per-engine time series into fixed-length windows for the CNN / LSTM.

The tabular models get hand-made trend features. The sequence models instead
see the raw (normalised) sensor history -- the last L cycles -- and learn their
own temporal patterns.

For every cycle t of an engine we build the window [t-L+1 ... t]. Early cycles
(t < L) do not have L cycles of history, so the window is padded at the front
by repeating the first reading. This gives one prediction per cycle, exactly
like the tabular models, and lets us handle short test engines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def make_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int,
    target_col: str | None = None,
    last_only: bool = False,
) -> dict[str, np.ndarray]:
    """Return dict with X (N, L, F), y (N,) or None, unit (N,), cycle (N,)."""
    xs, ys, units, cycles = [], [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        arr = g[feature_cols].to_numpy(dtype=np.float32)
        pad = np.repeat(arr[:1], seq_len - 1, axis=0)
        padded = np.concatenate([pad, arr], axis=0)
        # (T, F, L) -> (T, L, F)
        windows = sliding_window_view(padded, seq_len, axis=0).transpose(0, 2, 1)
        sel = slice(len(arr) - 1, len(arr)) if last_only else slice(None)
        xs.append(windows[sel])
        units.append(np.full(len(arr), unit)[sel])
        cycles.append(g["cycle"].to_numpy()[sel])
        if target_col is not None:
            ys.append(g[target_col].to_numpy(dtype=np.float32)[sel])
    return {
        "X": np.ascontiguousarray(np.concatenate(xs)),
        "y": np.concatenate(ys) if ys else None,
        "unit": np.concatenate(units),
        "cycle": np.concatenate(cycles),
    }
