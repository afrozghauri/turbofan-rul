"""Generate a small *fake* dataset in the exact C-MAPSS file format.

Used for: unit tests, the GitHub Actions CI run, and trying the pipeline before
the real data is downloaded. It is NOT a substitute for the NASA data -- never
report results from it.

Each engine gets a random lifetime. A hidden health index degrades
exponentially; informative sensors follow it (some up, some down) plus noise.
Like the real data, some sensors are constant/useless, and in multi-condition
mode the operating setting shifts every sensor's baseline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import RAW_COLS

# (op1, op2, op3) cluster centres similar to FD002/FD004
CONDITIONS = np.array([
    [0.0, 0.0, 100.0], [10.0, 0.25, 100.0], [20.0, 0.7, 100.0],
    [25.0, 0.62, 60.0], [35.0, 0.84, 100.0], [42.0, 0.84, 100.0],
])
CONSTANT = {1, 5, 10, 16, 18, 19}
NOISE_ONLY = {6}


def _engine(rng, unit: int, life: int, n_cond: int, sens_dir, sens_gain, base) -> np.ndarray:
    t = np.arange(1, life + 1)
    h = np.exp(4.0 * (t / life) ** 2) - 1.0          # degradation: ~0 early, steep at the end
    h = h / h[-1]
    cond = rng.integers(0, n_cond, size=life) if n_cond > 1 else np.zeros(life, dtype=int)
    ops = CONDITIONS[cond] + rng.normal(0, [0.002, 0.0002, 0.0], size=(life, 3))
    sensors = np.empty((life, 21))
    for j in range(21):
        s = j + 1
        level = base[j] * (1 + 0.15 * cond)          # operating condition shifts the baseline
        if s in CONSTANT:
            sensors[:, j] = base[j] if n_cond == 1 else level
        elif s in NOISE_ONLY:
            sensors[:, j] = level + rng.normal(0, 0.01, life)
        else:
            sensors[:, j] = level + sens_dir[j] * sens_gain[j] * h + rng.normal(0, 0.35 * sens_gain[j], life)
    return np.column_stack([np.full(life, unit), t, ops, sensors])


def make_synthetic_subset(out_dir: str | Path, subset: str = "FD001", n_train: int = 60,
                          n_test: int = 30, n_conditions: int = 1, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_dir = rng.choice([-1.0, 1.0], size=21)
    sens_gain = rng.uniform(0.5, 3.0, size=21)
    base = rng.uniform(10, 600, size=21)

    train = [_engine(rng, u, int(rng.integers(130, 300)), n_conditions, sens_dir, sens_gain, base)
             for u in range(1, n_train + 1)]
    test, rul = [], []
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 300))
        full = _engine(rng, u, life, n_conditions, sens_dir, sens_gain, base)
        cut = int(rng.integers(40, life - 5))
        test.append(full[:cut])
        rul.append(life - cut)

    def write(arrs, name):
        df = pd.DataFrame(np.vstack(arrs), columns=RAW_COLS)
        df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
        df.to_csv(out_dir / name, sep=" ", header=False, index=False, float_format="%.4f")

    write(train, f"train_{subset}.txt")
    write(test, f"test_{subset}.txt")
    pd.Series(rul).to_csv(out_dir / f"RUL_{subset}.txt", header=False, index=False)
    return out_dir
