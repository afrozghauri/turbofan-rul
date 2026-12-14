"""Hyperparameter tuning with GROUPED cross-validation.

GroupKFold puts every row of an engine into the same fold, so the model is
always scored on engines it has never seen -- the same situation as the real
test set. Ordinary KFold would leak near-duplicate rows across folds and pick
hyperparameters that overfit.

Leakage is also avoided *inside* each fold: the normaliser (condition means,
sensor selection) is re-fitted on that fold's training engines only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, ParameterSampler

from .config import n_conditions_for
from .features import add_rolling_features
from .metrics import rmse
from .models.deep import build_network, predict_network, train_network
from .models.tabular import make_xgb
from .preprocessing import ConditionNormalizer
from .sequences import make_sequences


@dataclass
class Fold:
    normalizer: ConditionNormalizer
    train_norm: pd.DataFrame
    val_norm: pd.DataFrame


def make_normalizer(cfg: dict) -> ConditionNormalizer:
    p = cfg["preprocessing"]
    return ConditionNormalizer(
        n_conditions=n_conditions_for(cfg),
        std_threshold=float(p["sensor_std_threshold"]),
        min_abs_corr=float(p["min_abs_corr"]),
        seed=cfg["seed"],
    )


def build_folds(train_raw: pd.DataFrame, cfg: dict) -> list[Fold]:
    gkf = GroupKFold(n_splits=cfg["validation"]["cv_folds"])
    folds = []
    for tr_idx, va_idx in gkf.split(train_raw, groups=train_raw["unit"]):
        tr, va = train_raw.iloc[tr_idx], train_raw.iloc[va_idx]
        norm = make_normalizer(cfg).fit(tr)
        folds.append(Fold(norm, norm.transform(tr), norm.transform(va)))
    return folds


def _sample(space: dict, n_iter: int, seed: int) -> list[dict]:
    space = {k: list(v) for k, v in space.items()}
    total = int(np.prod([len(v) for v in space.values()]))
    return list(ParameterSampler(space, n_iter=min(n_iter, total), random_state=seed))


def tune_xgboost(folds: list[Fold], cfg: dict, verbose: bool = True) -> tuple[dict, pd.DataFrame]:
    xcfg = cfg["models"]["xgboost"]
    fcfg = cfg["features"]
    # build each fold's feature tables once and reuse them for every candidate
    tables = []
    for f in folds:
        tr, cols = add_rolling_features(f.train_norm, f.normalizer.sensors_, fcfg["windows"], fcfg["use_cycle"])
        va, _ = add_rolling_features(f.val_norm, f.normalizer.sensors_, fcfg["windows"], fcfg["use_cycle"])
        tables.append((tr[cols], tr["rul"], va[cols], va["rul"]))

    rows = []
    for i, cand in enumerate(_sample(xcfg["search_space"], xcfg["search_iter"], cfg["seed"])):
        params = {**xcfg["params"], **cand}
        scores = []
        for X_tr, y_tr, X_va, y_va in tables:
            model = make_xgb(params, cfg["seed"]).fit(X_tr, y_tr)
            scores.append(rmse(y_va, np.clip(model.predict(X_va), 0, cfg["rul_cap"])))
        rows.append({**cand, "cv_rmse_mean": float(np.mean(scores)), "cv_rmse_std": float(np.std(scores))})
        if verbose:
            print(f"  [xgb {i + 1:2d}] {cand} -> CV RMSE {np.mean(scores):.2f} ± {np.std(scores):.2f}")
    results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best = {k: results.iloc[0][k] for k in xcfg["search_space"]}
    best = {k: (int(v) if float(v).is_integer() and k in {"n_estimators", "max_depth", "min_child_weight"} else float(v))
            for k, v in best.items()}
    return {**xcfg["params"], **best}, results


def tune_sequence_model(kind: str, folds: list[Fold], cfg: dict, verbose: bool = True) -> tuple[dict, dict, pd.DataFrame]:
    """Small random search for the CNN/LSTM. Expensive on CPU, so it is opt-in."""
    mcfg = cfg["models"][kind]
    seq_len = cfg["sequence"]["length"]
    arch_keys = set(mcfg["arch"])
    rows = []
    for i, cand in enumerate(_sample(mcfg["search_space"], mcfg["search_iter"], cfg["seed"])):
        arch = {**mcfg["arch"], **{k: v for k, v in cand.items() if k in arch_keys}}
        train = {**mcfg["train"], **{k: v for k, v in cand.items() if k not in arch_keys}}
        scores = []
        for f in folds:
            s = f.normalizer.sensors_
            tr = make_sequences(f.train_norm, s, seq_len, "rul")
            va = make_sequences(f.val_norm, s, seq_len, "rul")
            net = build_network(kind, len(s), arch)
            train_network(net, tr["X"], tr["y"], va["X"], va["y"], target_scale=cfg["rul_cap"],
                          seed=cfg["seed"], verbose=False, **train)
            pred, _ = predict_network(net, va["X"], cfg["rul_cap"])
            scores.append(rmse(va["y"], np.clip(pred, 0, cfg["rul_cap"])))
        rows.append({**cand, "cv_rmse_mean": float(np.mean(scores)), "cv_rmse_std": float(np.std(scores))})
        if verbose:
            print(f"  [{kind} {i + 1}] {cand} -> CV RMSE {np.mean(scores):.2f}")
    results = pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)
    best = results.iloc[0].to_dict()
    arch = {**mcfg["arch"], **{k: best[k] for k in mcfg["search_space"] if k in arch_keys}}
    train = {**mcfg["train"], **{k: best[k] for k in mcfg["search_space"] if k not in arch_keys}}
    for d in (arch, train):
        for k, v in d.items():
            if isinstance(v, float) and v.is_integer() and k in {"hidden_size", "num_layers", "head_hidden", "hidden", "epochs", "batch_size", "patience"}:
                d[k] = int(v)
    return arch, train, results
