import numpy as np
import pandas as pd

from rul.data import add_test_rul, add_train_rul, load_subset, split_units
from rul.features import add_rolling_features
from rul.preprocessing import ConditionNormalizer
from rul.sequences import make_sequences


def test_load_and_labels(synth_dir):
    train, test, rul = load_subset(synth_dir, "FD001")
    assert train.shape[1] == 26 and test["unit"].nunique() == len(rul)
    train = add_train_rul(train, cap=125)
    last = train.groupby("unit").tail(1)
    assert (last["rul_true"] == 0).all()               # RUL is 0 at failure
    assert train["rul"].max() == 125                    # capped
    test = add_test_rul(test, rul, cap=125)
    assert np.allclose(test.groupby("unit").tail(1)["rul_true"].to_numpy(), rul)


def test_split_is_by_engine():
    tr, va = split_units(np.arange(1, 101), 0.2, seed=0)
    assert len(va) == 20 and not set(tr) & set(va)


def test_normalizer_drops_flat_sensors_and_handles_conditions(synth_dir):
    train, _, _ = load_subset(synth_dir, "FD002")
    train = add_train_rul(train, 125)
    norm = ConditionNormalizer(n_conditions=6).fit(train)
    for s in ["s1", "s5", "s10", "s16", "s18", "s19"]:
        assert s not in norm.sensors_
    out = norm.transform(train)
    # after per-condition z-scoring each condition is centred at ~0
    means = out.groupby("condition")[norm.sensors_].mean().abs().to_numpy()
    assert means.max() < 1e-6


def test_rolling_features_are_causal():
    """Features at cycle t must not change when future cycles are removed."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"unit": 1, "cycle": np.arange(1, 61), "s2": rng.normal(size=60)})
    full, cols = add_rolling_features(df, ["s2"], [5, 10])
    cut, _ = add_rolling_features(df.iloc[:40], ["s2"], [5, 10])
    pd.testing.assert_frame_equal(full.iloc[:40][cols].reset_index(drop=True), cut[cols], check_exact=False)


def test_slope_matches_numpy_polyfit():
    df = pd.DataFrame({"unit": 1, "cycle": np.arange(1, 31), "s2": 3.0 * np.arange(1, 31) + 7.0})
    df.loc[[4, 9], "s2"] += 5  # add some bumps so it's not trivially linear
    table, _ = add_rolling_features(df, ["s2"], [10])
    expected = np.polyfit(df["cycle"].iloc[10:20], df["s2"].iloc[10:20], 1)[0]
    assert np.isclose(table["s2_slope10"].iloc[19], expected)


def test_sequences_shape_and_padding():
    df = pd.DataFrame({"unit": [1] * 5 + [2] * 8, "cycle": list(range(1, 6)) + list(range(1, 9)),
                       "a": np.arange(13, dtype=float), "rul": np.arange(13, dtype=float)})
    seq = make_sequences(df, ["a"], seq_len=4, target_col="rul")
    assert seq["X"].shape == (13, 4, 1)
    assert np.all(seq["X"][0, :, 0] == 0)               # first window = first value repeated
    assert np.all(seq["X"][4, :, 0] == [1, 2, 3, 4])    # last window of unit 1
    last = make_sequences(df, ["a"], seq_len=4, last_only=True)
    assert last["X"].shape == (2, 4, 1)
