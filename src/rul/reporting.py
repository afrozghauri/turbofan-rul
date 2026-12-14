"""Matplotlib figures and the markdown results table written to reports/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed (servers / CI)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"linear": "#8c8c8c", "xgboost": "#1f77b4", "cnn": "#2ca02c", "lstm": "#d62728"}


def plot_test_predictions(test_preds: dict[str, pd.DataFrame], path: Path) -> None:
    """True vs predicted RUL on the test engines, sorted by true RUL."""
    n = len(test_preds)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n), sharex=True, squeeze=False)
    for ax, (name, df) in zip(axes[:, 0], test_preds.items()):
        d = df.sort_values("rul").reset_index(drop=True)
        ax.plot(d.index, d["rul"], color="black", lw=1.5, label="true RUL (capped)")
        ax.scatter(d.index, d["rul_pred"], s=12, color=COLORS.get(name, "C0"), label=f"{name} prediction")
        if d["rul_lo"].notna().all():
            ax.fill_between(d.index, d["rul_lo"], d["rul_hi"], color=COLORS.get(name, "C0"), alpha=0.15, label="80% band")
        ax.set_ylabel("RUL (cycles)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1, 0].set_xlabel("test engines (sorted by true RUL)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_training_curves(histories: dict[str, dict], path: Path) -> None:
    if not histories:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, h in histories.items():
        c = COLORS.get(name, None)
        ax.plot(h["train_rmse"], color=c, ls="--", label=f"{name} train")
        ax.plot(h["val_rmse"], color=c, label=f"{name} validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Sequence model training curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_model_comparison(metrics: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = metrics["model"].tolist()
    colors = [COLORS.get(n, "C0") for n in names]
    axes[0].bar(names, metrics["test_rmse"], color=colors)
    axes[0].set_title("Test RMSE (lower is better)")
    axes[1].bar(names, metrics["test_nasa_score"], color=colors)
    axes[1].set_title("Test NASA score (lower is better)")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def results_markdown(metrics: pd.DataFrame, dataset: str, best: str) -> str:
    lines = [
        f"## Results on {dataset} (official test set, last cycle of each engine)",
        "",
        "| Model | Val RMSE | Test RMSE | Test MAE | Test NASA score | 80% band coverage |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in metrics.iterrows():
        cov = "–" if pd.isna(r.get("test_band_coverage")) else f"{r['test_band_coverage']:.0%}"
        star = " ⭐" if r["model"] == best else ""
        lines.append(
            f"| {r['model']}{star} | {r['val_rmse']:.2f} | {r['test_rmse']:.2f} | {r['test_mae']:.2f} "
            f"| {r['test_nasa_score']:.1f} | {cov} |"
        )
    lines += ["", f"⭐ = selected model (lowest **validation** RMSE; the test set is never used to choose)."]
    return "\n".join(lines) + "\n"


def sensor_of(feature: str) -> str:
    """'s11_slope15' -> 's11', 'cycle_feat' -> 'cycle'."""
    return "cycle" if feature.startswith("cycle") else feature.split("_")[0]


def plot_alert_sweep(sweep: pd.DataFrame, chosen: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, label, c in [("on_time_rate", "on time", "#2ca02c"), ("early_rate", "too early", "#ff7f0e"),
                          ("late_rate", "too late", "#d62728"), ("missed_rate", "missed", "black")]:
        ax.plot(sweep["threshold"], sweep[col], marker="o", label=label, color=c)
    ax.axvline(chosen, color="grey", ls=":", label=f"chosen = {chosen:g}")
    ax.set_xlabel("alert threshold (predicted RUL, cycles)")
    ax.set_ylabel("share of validation engines")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_lead_times(detail: pd.DataFrame, min_lead: float, max_lead: float, path: Path) -> None:
    lead = detail["lead_time"].dropna()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(lead, bins=np.arange(0, max(lead.max(), max_lead) + 10, 5), color="#1f77b4", alpha=0.8)
    ax.axvspan(min_lead, max_lead, color="#2ca02c", alpha=0.1, label="on-time window")
    ax.set_xlabel("true cycles left when the alert fired (lead time)")
    ax.set_ylabel("engines")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
