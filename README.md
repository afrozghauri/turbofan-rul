# Predictive Maintenance: Remaining Useful Life Estimation for Turbofan Engines

An end-to-end machine-learning project that predicts **how many operating cycles an aircraft engine has left before failure** (its Remaining Useful Life, RUL) from multivariate sensor time series, using NASA's **C-MAPSS** turbofan degradation dataset.

![tests](https://github.com/afrozghauri/turbofan-rul/actions/workflows/tests.yml/badge.svg)

**What's inside**

| Stage | What it does |
|---|---|
| Data pipeline | Drops uninformative sensors, normalises each sensor **per operating condition**, builds causal rolling-window features (mean, std, slope, rate of change) |
| Models | Linear regression baseline, XGBoost, 1D-CNN and LSTM (PyTorch) |
| Evaluation | RMSE plus NASA's asymmetric scoring function (late predictions cost more than early ones) |
| No leakage | Train/validation split **by engine**, hyperparameters tuned with **GroupKFold**, preprocessing re-fitted inside every fold |
| Explainability | SHAP values, summed back to the physical sensors, for every prediction |
| Decision rule | Maintenance alert when predicted RUL stays below a threshold. The threshold is tuned on validation engines by measuring alert lead times. |
| Deployment | Streamlit app: upload an engine's sensor history and get the RUL curve with an uncertainty band, alert status and a SHAP explanation |

---

## Results (FD001)

Scored on the official test set (100 engines, last observed cycle of each), with RUL capped at 125:

| Model | Val RMSE | Test RMSE | Test MAE | Test NASA score | 80% band coverage |
|---|---|---|---|---|---|
| Linear regression (baseline) | 14.99 | 15.48 | 12.71 | 368.8 | – |
| **XGBoost** ⭐ | **11.99** | **11.93** | **8.62** | **213.8** | 70% |
| 1D-CNN | 15.65 | 16.42 | 12.49 | 551.7 | 54% |
| LSTM | 13.51 | 14.78 | 10.50 | 505.9 | 66% |

⭐ = selected model, chosen by the lowest **validation** RMSE. The test set is never used to make choices. XGBoost hyperparameters were tuned with 5-fold GroupKFold; the best candidate reached a CV RMSE of 12.28 ± 0.70.

![Test predictions](reports/FD001/test_predictions.png)

**Findings**

* **XGBoost on hand-made trend features beat both deep models** here: about 20% lower RMSE than the LSTM and less than half its NASA score. On a dataset of only 80 training engines, well-designed features gave the tree model the same information the sequence models had to learn from scratch.
* **All models are accurate near failure and less accurate early in life.** For engines with fewer than about 30 cycles left, predictions sit close to the truth. That is the region where accuracy matters for maintenance decisions.
* **The uncertainty bands are too narrow.** A true 80% band should contain the real RUL for about 80% of engines. The bands here cover only 54–70%, so they are optimistic (see Limitations).
* **The sensors that matter most** (by SHAP) are s4, s15, s11 and s3 (temperatures and pressures in the compressor and turbine sections), together with the cycle count. Sensor s6 passed the selection filter but gets almost zero SHAP importance, which supports dropping it.

![Sensor importance](reports/FD001/shap_sensor_importance.png)

**Maintenance alert rule.** The rule tuned on the 20 validation engines is *alert when predicted RUL ≤ 25 cycles for 3 consecutive cycles*. Every validation engine was flagged on time (between 10 and 60 cycles before failure), with a median warning of 23 cycles. Twenty engines is a small sample, so treat this as a sanity check rather than a guarantee.

![Alert threshold sweep](reports/FD001/alert_threshold_sweep.png)

All generated files (per-engine SHAP explanations, tuning results, alert details) are in [`reports/FD001/`](reports/FD001/).

---

## Quick start

```bash
git clone https://github.com/afrozghauri/turbofan-rul.git
cd turbofan-rul
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python scripts/download_data.py      # NASA C-MAPSS -> data/raw/CMAPSSData/
python -m rul.train --tune           # train + evaluate all 4 models on FD001 (~8 min on a laptop CPU)
python -m rul.explain                # SHAP figures + alert-threshold analysis
streamlit run app/streamlit_app.py   # interactive demo
```

Other subsets: `python -m rul.train --dataset FD004 --tune`, then `python -m rul.explain --dataset FD004`.

The script first tries NASA's official link. At the time of writing that link returns "Access Denied", so the script falls back to a GitHub mirror of the same files. The row counts, engine counts and test RUL values of the mirror were checked against the official release. If both fail, download the dataset by hand (links are in `scripts/download_data.py`) and unzip it so that `data/raw/CMAPSSData/train_FD001.txt` exists. To try the pipeline offline, `python scripts/download_data.py --synthetic` writes a small **fake** dataset in the same format. Use it only for testing and never report numbers from it.

---

## The dataset

C-MAPSS simulates a fleet of turbofan engines. Each engine starts with an unknown amount of wear and degrades until it fails.

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 (HPC) |
| FD002 | 260 | 259 | 6 | 1 (HPC) |
| FD003 | 100 | 100 | 1 | 2 (HPC, fan) |
| FD004 | 249 | 248 | 6 | 2 (HPC, fan) |

Each row is one cycle (flight) of one engine: `unit, cycle, 3 operational settings, 21 sensors`. Training engines run **until failure**. Test engines stop at some point before failure, and `RUL_FD00x.txt` gives the true number of cycles they had left. The standard protocol scores the prediction at each test engine's **last** cycle.

---

## How it works (and why)

### 1. Target: piecewise-linear RUL
For training engines, RUL = last cycle − current cycle. This is **capped at 125 cycles**. Early in life an engine is healthy and its sensors are flat, so no model can tell 250 cycles left from 200. The cap tells the model: "while healthy, just say *plenty*", and the countdown starts once degradation becomes visible.

### 2. Sensor selection
Several sensors never change (for example s1, s5, s10, s16, s18 and s19 in FD001). Sensors are dropped if they are flat within each operating condition or have almost no rank (Spearman) correlation with RUL. This is learned from **training engines only** (see `reports/<dataset>/sensor_selection.csv`).

### 3. Normalisation per operating condition
In FD002/FD004 the engines fly at 6 different settings, and changing the setting shifts every sensor far more than wear does. The 3 operational settings are clustered with K-means, and each sensor is then z-scored *within its own cluster*. This removes the jumps caused by the operating condition and leaves the slow degradation trend.

### 4. Rolling-window features (tabular models)
For every kept sensor and window $w \in \{5, 15, 30\}$: rolling **mean** (level), **std** (noise) and least-squares **slope** (trend), plus the cycle-to-cycle **difference** of the short mean (rate of change). All windows are **causal**: a feature at cycle $t$ only uses cycles $\le t$. A unit test checks this. The slope uses the closed form

$$\text{slope}=\frac{n\sum t y-\sum t\sum y}{n\sum t^2-\left(\sum t\right)^2}$$

so one grouped rolling sum gives every slope at once, with no per-window `polyfit`.

### 5. Models
* **Linear regression** is the baseline that every other model has to beat.
* **XGBoost** learns non-linear interactions between trend features. A second XGBoost with a *quantile* loss predicts the 10th and 90th percentiles, which gives the uncertainty band.
* **1D-CNN / LSTM** (PyTorch) see the raw normalised sensor window of the last 30 cycles and learn their own temporal features. Early stopping uses validation engines. The uncertainty band comes from **Monte-Carlo dropout** (50 stochastic forward passes).

The final model is chosen by **validation** RMSE. The test set is only used to report results, never to make choices.

### 6. Avoiding data leakage
Consecutive cycles of one engine are almost identical. If rows were split at random, cycle 100 of engine 7 could land in training and cycle 101 in validation, and the scores would look much better than they really are. So:
* train/validation are split **by engine**;
* hyperparameters are tuned with **GroupKFold** (groups = engines);
* inside each fold the normaliser and sensor selection are **re-fitted** on that fold's training engines only.

### 7. Metrics
RMSE, plus NASA's PHM08 score with $d = \hat{y} - y$:

$$s=\sum_i \begin{cases} e^{-d_i/13}-1, & d_i<0 \ \text{(early)}\\ e^{d_i/10}-1, & d_i\ge 0 \ \text{(late)}\end{cases}$$

A late prediction is penalised more heavily, because an engine that fails in service costs far more than one serviced a little early.

### 8. Explainability
`TreeExplainer` computes SHAP values for every XGBoost prediction. SHAP values add up, so the contributions of `s11`, `s11_mean5`, `s11_slope15`, … are summed into one number per **physical sensor**. The script writes a global sensor ranking, a waterfall chart for the most critical engine, and a CSV listing the top 3 sensors behind *each* test engine's prediction.

### 9. From prediction to decision
The alert rule flags an engine when its predicted RUL is ≤ *T* for 3 consecutive cycles. The persistence requirement stops a single noisy prediction from triggering an alert. *T* is chosen on validation engines (whose failure time is known) by sweeping thresholds and measuring the **lead time** of each alert:

* *too late*: fewer than 10 cycles left when the alert fires;
* *on time*: 10 to 60 cycles left;
* *too early*: more than 60 cycles left, which wastes useful life;
* *missed*: the alert never fires.

The rule picks the threshold with the most on-time alerts. If several thresholds tie, it takes the middle of the tied range, which leaves room for error on both sides.

---

## Project structure

```
turbofan-rul/
├── app/streamlit_app.py        # interactive demo
├── configs/config.yaml         # every setting in one place
├── scripts/download_data.py    # fetch NASA data (or --synthetic)
├── src/rul/
│   ├── data.py                 # read C-MAPSS files, RUL labels, engine split
│   ├── preprocessing.py        # condition clustering, normalisation, sensor selection
│   ├── features.py             # causal rolling features (vectorised)
│   ├── sequences.py            # sliding windows for CNN/LSTM
│   ├── models/tabular.py       # linear, XGBoost, quantile XGBoost
│   ├── models/deep.py          # 1D-CNN, LSTM, training loop, MC dropout
│   ├── predictors.py           # deployable bundles: raw history -> RUL + band
│   ├── tuning.py               # GroupKFold random search
│   ├── metrics.py              # RMSE, MAE, NASA score
│   ├── alerts.py               # alert rule, lead-time evaluation, threshold sweep
│   ├── reporting.py            # figures + results table
│   ├── train.py                # `python -m rul.train`
│   ├── explain.py              # `python -m rul.explain`
│   └── synthetic.py            # fake data in C-MAPSS format for tests/CI
├── tests/                      # pytest: leakage/causality checks, metrics, end-to-end smoke test
├── reports/                    # generated metrics & figures (commit these)
└── artifacts/                  # trained models (git-ignored)
```

## Tests

```bash
pytest
```

The tests run on a tiny synthetic dataset, so they need no download. They cover RUL labelling, splitting by engine, sensor dropping, per-condition normalisation, **causality of rolling features**, slope correctness against `np.polyfit`, sequence padding, NASA score asymmetry, the alert logic and a full train → explain → reload → predict run. GitHub Actions runs them on every push.

## Limitations and possible next steps

* C-MAPSS is **simulated** data. Real engine data has maintenance events, missing values and sensor drift.
* Monte-Carlo dropout bands are known to be **too narrow** (they under-cover). Check `test_band_coverage` in `metrics.csv`. Conformal prediction would give calibrated intervals.
* The CNN and LSTM were trained with default settings. Running `--tune-deep` (slow on a CPU) or training on a GPU would probably narrow the gap to XGBoost.
* Possible extensions: attention/Transformer models, health-index approaches, and training a single model on all four subsets.

## License

Code: MIT. The data is provided by the NASA Ames Prognostics Center of Excellence (PCoE).

Data set citation: A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

Method reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008.
