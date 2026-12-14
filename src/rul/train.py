"""Train, evaluate and save every model for one C-MAPSS subset.

    python -m rul.train                          # FD001, default settings
    python -m rul.train --dataset FD004 --tune   # + XGBoost grouped-CV search
    python -m rul.train --models xgboost lstm    # only some models
    python -m rul.train --quick                  # tiny run to check the setup

Pipeline:
 1. load raw files, build RUL labels (capped at rul_cap)
 2. split TRAIN engines into train / validation BY ENGINE
 3. fit the condition normaliser + sensor selection on train engines only
 4. fit linear, XGBoost (+ quantile model), 1D-CNN, LSTM
 5. score each on validation (all cycles) and on the official test set
    (last cycle per engine, the standard C-MAPSS protocol)
 6. pick the best model by VALIDATION RMSE, save everything + reports
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import artifact_dir, load_config, n_conditions_for, report_dir, resolve, set_seed
from .data import RAW_COLS, add_test_rul, add_train_rul, last_cycle_rows, load_subset, split_units
from .features import add_rolling_features
from .metrics import evaluate
from .models.deep import train_network
from .models.tabular import make_linear, make_xgb, make_xgb_quantile
from .predictors import SEQUENCE, SequenceRULPredictor, TabularRULPredictor
from .reporting import plot_model_comparison, plot_test_predictions, plot_training_curves, results_markdown
from .tuning import build_folds, make_normalizer, tune_sequence_model, tune_xgboost

ALL_MODELS = ["linear", "xgboost", "cnn", "lstm"]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="path to config.yaml")
    p.add_argument("--dataset", default=None, choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--data-dir", default=None, help="override data_dir from the config")
    p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    p.add_argument("--tune", action="store_true", help="grouped-CV random search for XGBoost")
    p.add_argument("--tune-deep", action="store_true", help="grouped-CV search for CNN/LSTM (slow on CPU)")
    p.add_argument("--quick", action="store_true", help="few epochs / iterations: smoke test only")
    return p.parse_args(argv)


def apply_quick(cfg: dict) -> None:
    for kind in ("cnn", "lstm"):
        cfg["models"][kind]["train"].update(epochs=3, patience=2)
        cfg["models"][kind]["search_iter"] = 1
        cfg["models"][kind]["mc_samples"] = 10
    cfg["models"]["xgboost"]["params"]["n_estimators"] = 100
    cfg["models"]["xgboost"]["search_iter"] = 2
    cfg["validation"]["cv_folds"] = 3


def score(predictor, val_raw: pd.DataFrame, test_raw: pd.DataFrame, cap: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Validation: every cycle of held-out engines. Test: last cycle per engine."""
    if predictor.name in SEQUENCE:
        val_pred = predictor.predict_history(val_raw, mc_samples=0)
    else:
        val_pred = predictor.predict_history(val_raw)
    val = val_pred.merge(val_raw[["unit", "cycle", "rul", "rul_true"]], on=["unit", "cycle"])
    test_last = predictor.predict_last(test_raw)
    test = test_last.merge(last_cycle_rows(test_raw)[["unit", "cycle", "rul", "rul_true"]], on=["unit", "cycle"])

    vm, tm = evaluate(val["rul"], val["rul_pred"]), evaluate(test["rul"], test["rul_pred"])
    row = {
        "model": predictor.name,
        "val_rmse": vm["rmse"],
        "val_mae": vm["mae"],
        "test_rmse": tm["rmse"],
        "test_mae": tm["mae"],
        "test_nasa_score": tm["nasa_score"],
        "test_rmse_uncapped_truth": evaluate(test["rul_true"], test["rul_pred"])["rmse"],
        "test_band_coverage": float(((test["rul"] >= test["rul_lo"]) & (test["rul"] <= test["rul_hi"])).mean())
        if test["rul_lo"].notna().all() else np.nan,
    }
    return row, val, test


def main(argv=None) -> dict:
    args = parse_args(argv)
    cfg = load_config(args.config, dataset=args.dataset, data_dir=args.data_dir)
    if args.quick:
        apply_quick(cfg)
    set_seed(cfg["seed"])
    cap = float(cfg["rul_cap"])
    art, rep = artifact_dir(cfg), report_dir(cfg)
    t0 = time.time()

    # 1. data ---------------------------------------------------------------
    print(f"== {cfg['dataset']} | loading data from {resolve(cfg['data_dir'])}")
    train_raw, test_raw, rul_end = load_subset(resolve(cfg["data_dir"]), cfg["dataset"])
    train_raw = add_train_rul(train_raw, cap)
    test_raw = add_test_rul(test_raw, rul_end, cap)

    # 2. split by engine ------------------------------------------------------
    tr_units, va_units = split_units(train_raw["unit"].unique(), cfg["validation"]["val_fraction"], cfg["seed"])
    tr = train_raw[train_raw["unit"].isin(tr_units)].reset_index(drop=True)
    va = train_raw[train_raw["unit"].isin(va_units)].reset_index(drop=True)
    print(f"   train engines {len(tr_units)} | val engines {len(va_units)} | test engines {test_raw['unit'].nunique()}")

    # 3. preprocessing (fit on train engines only) ---------------------------
    normalizer = make_normalizer(cfg).fit(tr)
    normalizer.sensor_report_.to_csv(rep / "sensor_selection.csv")
    dropped = [s for s in normalizer.sensor_report_.index if s not in normalizer.sensors_]
    print(f"   conditions: {n_conditions_for(cfg)} | kept sensors ({len(normalizer.sensors_)}): {normalizer.sensors_}")
    print(f"   dropped sensors: {dropped}")

    folds = build_folds(tr, cfg) if (args.tune or args.tune_deep) else None
    rows, test_preds, histories, best_params = [], {}, {}, {}

    # 4a. tabular models ------------------------------------------------------
    fcfg = cfg["features"]
    if {"linear", "xgboost"} & set(args.models):
        tab, cols = add_rolling_features(normalizer.transform(tr), normalizer.sensors_, fcfg["windows"], fcfg["use_cycle"])
        X, y = tab[cols], tab["rul"]
        print(f"   tabular features: {len(cols)} columns x {len(X)} rows")

    if "linear" in args.models:
        print("-- linear regression")
        pred = TabularRULPredictor("linear", normalizer, fcfg["windows"], fcfg["use_cycle"], make_linear().fit(X, y), cap)
        pred.save(art)
        row, _, test = score(pred, va, test_raw, cap)
        rows.append(row), test_preds.update(linear=test)

    if "xgboost" in args.models:
        print("-- XGBoost")
        xcfg = cfg["models"]["xgboost"]
        params = dict(xcfg["params"])
        if args.tune:
            print(f"   tuning with {cfg['validation']['cv_folds']}-fold GroupKFold ...")
            params, table = tune_xgboost(folds, cfg)
            table.to_csv(rep / "tuning_xgboost.csv", index=False)
        best_params["xgboost"] = params
        model = make_xgb(params, cfg["seed"]).fit(X, y)
        qmodel = make_xgb_quantile(params, xcfg["quantiles"], cfg["seed"]).fit(X, y)
        pred = TabularRULPredictor("xgboost", normalizer, fcfg["windows"], fcfg["use_cycle"], model, cap,
                                   quantile_model=qmodel, quantiles=tuple(xcfg["quantiles"]))
        pred.save(art)
        row, _, test = score(pred, va, test_raw, cap)
        rows.append(row), test_preds.update(xgboost=test)

    # 4b. sequence models ----------------------------------------------------
    seq_len = cfg["sequence"]["length"]
    for kind in [m for m in ("cnn", "lstm") if m in args.models]:
        print(f"-- {kind.upper()}")
        mcfg = cfg["models"][kind]
        arch, train_params = dict(mcfg["arch"]), dict(mcfg["train"])
        if args.tune_deep:
            arch, train_params, table = tune_sequence_model(kind, folds, cfg)
            table.to_csv(rep / f"tuning_{kind}.csv", index=False)
        best_params[kind] = {"arch": arch, "train": train_params}
        pred = SequenceRULPredictor(kind, normalizer, seq_len, arch, cap, mcfg["mc_samples"],
                                    tuple(cfg["models"]["xgboost"]["quantiles"]))
        trs, vas = pred.sequences(tr, "rul"), pred.sequences(va, "rul")
        histories[kind] = train_network(pred.network, trs["X"], trs["y"], vas["X"], vas["y"],
                                        target_scale=cap, seed=cfg["seed"], **train_params)
        pred.save(art)
        row, _, test = score(pred, va, test_raw, cap)
        rows.append(row), test_preds.update({kind: test})

    # 5-6. report & save ------------------------------------------------------
    metrics = pd.DataFrame(rows)
    best = metrics.sort_values("val_rmse").iloc[0]["model"]
    metrics.to_csv(rep / "metrics.csv", index=False)
    (rep / "results.md").write_text(results_markdown(metrics, cfg["dataset"], best), encoding="utf-8")
    for name, df in test_preds.items():
        df.to_csv(rep / f"test_predictions_{name}.csv", index=False)
    plot_test_predictions(test_preds, rep / "test_predictions.png")
    plot_training_curves(histories, rep / "training_curves.png")
    plot_model_comparison(metrics, rep / "model_comparison.png")

    # a few raw test engines so the app has something to demo with
    test_raw[test_raw["unit"].isin(sorted(test_raw["unit"].unique())[:5])][RAW_COLS].to_csv(
        art / "sample_engines.csv", index=False)

    meta = {
        "dataset": cfg["dataset"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": metrics["model"].tolist(),
        "best_model": best,
        "rul_cap": cap,
        "sensors": normalizer.sensors_,
        "train_units": [int(u) for u in tr_units],
        "val_units": [int(u) for u in va_units],
        "params": best_params,
        "alerts": cfg["alerts"],
        "metrics": json.loads(metrics.to_json(orient="records")),
        "quick_run": bool(args.quick),
    }
    (art / "metadata.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")

    print("\n" + metrics.round(2).to_string(index=False))
    print(f"\nbest model by validation RMSE: {best}")
    print(f"artifacts -> {art}\nreports   -> {rep}\n({time.time() - t0:.0f}s)")
    return meta


if __name__ == "__main__":
    main()
