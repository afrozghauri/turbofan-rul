"""Explainability (SHAP) and maintenance-alert analysis. Run AFTER `rul.train`.

    python -m rul.explain                  # FD001, alert analysis with the best model
    python -m rul.explain --model lstm     # alert analysis for a specific model

Outputs in reports/<dataset>/:
    shap_beeswarm.png        every feature, every test engine
    shap_sensor_importance.png   SHAP summed back to the 14-ish physical sensors
    shap_waterfall_engine_<id>.png   one engine's prediction, explained
    shap_top_sensors_per_engine.csv  which sensors drive EACH prediction
    alert_threshold_sweep.csv / .png, alert_lead_times.png, alert_report.json
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from .alerts import choose_threshold, evaluate_rule, sweep_thresholds  # noqa: E402
from .config import artifact_dir, load_config, report_dir, resolve  # noqa: E402
from .data import add_test_rul, add_train_rul, load_subset  # noqa: E402
from .predictors import SEQUENCE, load_predictor  # noqa: E402
from .reporting import plot_alert_sweep, plot_lead_times, sensor_of  # noqa: E402


def sensor_level_shap(values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Add up SHAP values of all features built from the same sensor.

    s11, s11_mean5, s11_slope15 ... all describe sensor 11, so their SHAP
    values (which are additive) can be summed into one number per sensor.
    """
    df = pd.DataFrame(values, columns=feature_names)
    return df.T.groupby([sensor_of(f) for f in feature_names]).sum().T


def run_shap(predictor, test_raw: pd.DataFrame, rep) -> pd.DataFrame:
    table, cols = predictor.features(test_raw)
    last = table.loc[table.groupby("unit")["cycle"].idxmax()].reset_index(drop=True)
    X = last[cols]
    explainer = shap.TreeExplainer(predictor.model)
    sv = explainer(X)

    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP: feature impact on predicted RUL (test engines)")
    plt.tight_layout()
    plt.savefig(rep / "shap_beeswarm.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    per_sensor = sensor_level_shap(sv.values, cols)
    importance = per_sensor.abs().mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(importance) + 1.2))
    ax.barh(importance.index, importance.values, color="#1f77b4")
    ax.set_xlabel("mean |SHAP| (cycles of RUL)")
    ax.set_title("Which sensors drive the predictions?")
    fig.tight_layout()
    fig.savefig(rep / "shap_sensor_importance.png", dpi=130)
    plt.close(fig)

    # per-engine explanation: top 3 sensors pushing RUL up or down
    rows = []
    preds = predictor.model.predict(X)
    for i, unit in enumerate(last["unit"]):
        contrib = per_sensor.iloc[i].sort_values(key=np.abs, ascending=False)
        top = [f"{s} ({v:+.1f})" for s, v in contrib.head(3).items()]
        rows.append({"unit": int(unit), "predicted_rul": float(preds[i]), "base_value": float(sv.base_values[i]),
                     "top_sensors (contribution in cycles)": ", ".join(top)})
    per_engine = pd.DataFrame(rows)
    per_engine.to_csv(rep / "shap_top_sensors_per_engine.csv", index=False)

    worst = int(np.argmin(preds))
    plt.figure()
    shap.plots.waterfall(sv[worst], max_display=12, show=False)
    plt.title(f"Engine {int(last['unit'].iloc[worst])}: why is predicted RUL low?")
    plt.tight_layout()
    plt.savefig(rep / f"shap_waterfall_engine_{int(last['unit'].iloc[worst])}.png", dpi=130, bbox_inches="tight")
    plt.close("all")
    return importance.sort_values(ascending=False)


def run_alerts(predictor, val_raw: pd.DataFrame, cfg: dict, rep) -> dict:
    a = cfg["alerts"]
    if predictor.name in SEQUENCE and a["use_lower_bound"]:
        pred = predictor.predict_history(val_raw)
    elif predictor.name in SEQUENCE:
        pred = predictor.predict_history(val_raw, mc_samples=0)
    else:
        pred = predictor.predict_history(val_raw)
    column = "rul_lo" if a["use_lower_bound"] and pred["rul_lo"].notna().all() else "rul_pred"

    sweep = sweep_thresholds(pred, val_raw, a["sweep"], a["persistence"], a["min_lead"], a["max_lead"], column)
    chosen = choose_threshold(sweep)
    summary, detail = evaluate_rule(pred, val_raw, chosen, a["persistence"], a["min_lead"], a["max_lead"], column)
    sweep.to_csv(rep / "alert_threshold_sweep.csv", index=False)
    detail.to_csv(rep / "alert_per_engine.csv", index=False)
    plot_alert_sweep(sweep, chosen, rep / "alert_threshold_sweep.png")
    plot_lead_times(detail, a["min_lead"], a["max_lead"], rep / "alert_lead_times.png")
    report = {"model": predictor.name, "signal": column, "chosen": summary,
              "rule": f"alert when {column} <= {chosen:g} cycles for {a['persistence']} consecutive cycles"}
    (rep / "alert_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", default=None, choices=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--data-dir", default=None)
    p.add_argument("--model", default=None, help="model for the alert analysis (default: best)")
    args = p.parse_args(argv)

    cfg = load_config(args.config, dataset=args.dataset, data_dir=args.data_dir)
    art, rep = artifact_dir(cfg), report_dir(cfg)
    meta = json.loads((art / "metadata.json").read_text())
    cap = meta["rul_cap"]

    train_raw, test_raw, rul_end = load_subset(resolve(cfg["data_dir"]), cfg["dataset"])
    train_raw = add_train_rul(train_raw, cap)
    test_raw = add_test_rul(test_raw, rul_end, cap)
    val_raw = train_raw[train_raw["unit"].isin(meta["val_units"])].reset_index(drop=True)

    out = {}
    if "xgboost" in meta["models"]:
        print("-- SHAP on XGBoost (test engines, last cycle)")
        importance = run_shap(load_predictor(art, "xgboost"), test_raw, rep)
        out["sensor_importance"] = importance.round(3).to_dict()
        print(importance.round(2).to_string())
    else:
        print("   (skipping SHAP: XGBoost model not trained)")

    name = args.model or meta["best_model"]
    print(f"-- alert rule analysis on validation engines with '{name}'")
    report = run_alerts(load_predictor(art, name), val_raw, cfg, rep)
    out["alerts"] = report
    c = report["chosen"]
    print(f"   {report['rule']}")
    print(f"   on time {c['on_time_rate']:.0%} | early {c['early_rate']:.0%} | late {c['late_rate']:.0%} "
          f"| missed {c['missed_rate']:.0%} | median lead {c['median_lead_time']:.0f} cycles")
    print(f"reports -> {rep}")
    return out


if __name__ == "__main__":
    main()
