"""Streamlit app: upload an engine's sensor history -> predicted RUL with an
uncertainty band, a maintenance alert, and a SHAP explanation.

Run from the project root:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rul.alerts import first_alert
from rul.config import load_config, resolve
from rul.data import RAW_COLS, SENSOR_COLS, read_cmapss_txt
from rul.predictors import SEQUENCE, load_predictor
from rul.reporting import sensor_of

st.set_page_config(page_title="Turbofan RUL", page_icon="✈️", layout="wide")
CFG = load_config()
ARTIFACTS = resolve(CFG["artifacts_dir"])


# ----------------------------------------------------------------- helpers
@st.cache_resource(show_spinner="Loading model ...")
def get_predictor(dataset: str, name: str):
    return load_predictor(ARTIFACTS / dataset, name)


def trained_datasets() -> list[str]:
    if not ARTIFACTS.exists():
        return []
    return sorted(p.name for p in ARTIFACTS.iterdir() if (p / "metadata.json").exists())


def parse_upload(uploaded) -> pd.DataFrame:
    """Accept the raw C-MAPSS .txt format or a CSV with named columns."""
    raw = uploaded.getvalue()
    if uploaded.name.lower().endswith(".txt"):
        return read_cmapss_txt(io.BytesIO(raw))
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = [c.strip().lower() for c in df.columns]
    if "unit" not in df.columns:
        df.insert(0, "unit", 1)
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df[RAW_COLS].sort_values(["unit", "cycle"]).reset_index(drop=True)


@st.cache_data(show_spinner="Predicting ...")
def predict(dataset: str, name: str, engine: pd.DataFrame) -> pd.DataFrame:
    return get_predictor(dataset, name).predict_history(engine)


# ----------------------------------------------------------------- sidebar
st.sidebar.title("✈️ Turbofan RUL")
datasets = trained_datasets()
if not datasets:
    st.error("No trained models found. Run `python -m rul.train` first (see README).")
    st.stop()

dataset = st.sidebar.selectbox("Dataset / trained model set", datasets)
meta = json.loads((ARTIFACTS / dataset / "metadata.json").read_text())
models = meta["models"]
model_name = st.sidebar.selectbox("Model", models, index=models.index(meta["best_model"]),
                                  help="Default = best model on validation engines")

alert_report = resolve(CFG["reports_dir"]) / dataset / "alert_report.json"
default_thr = float(meta["alerts"]["threshold"])
if alert_report.exists():
    default_thr = float(json.loads(alert_report.read_text())["chosen"]["threshold"])
threshold = st.sidebar.slider("Alert threshold (cycles)", 5, 100, int(default_thr),
                              help="Tuned on validation engines by `python -m rul.explain`")
persistence = st.sidebar.slider("Consecutive cycles below threshold", 1, 10, int(meta["alerts"]["persistence"]))

if meta.get("quick_run"):
    st.sidebar.warning("These models came from a --quick smoke-test run.")

# ----------------------------------------------------------------- input
st.title("Remaining Useful Life estimation")
st.caption("Upload an engine's sensor history (C-MAPSS format) to see how many cycles it has left.")

src = st.radio("Data source", ["Sample test engines", "Upload a file"], horizontal=True)
if src == "Upload a file":
    up = st.file_uploader("C-MAPSS .txt (space separated, 26 columns) or .csv with columns "
                          "unit, cycle, op1-op3, s1-s21", type=["txt", "csv"])
    if up is None:
        st.info("Waiting for a file ...")
        st.stop()
    try:
        data = parse_upload(up)
    except Exception as exc:  # show a friendly message instead of a stack trace
        st.error(f"Could not read the file: {exc}")
        st.stop()
else:
    sample_path = ARTIFACTS / dataset / "sample_engines.csv"
    data = pd.read_csv(sample_path)

unit = st.selectbox("Engine (unit)", sorted(data["unit"].unique()))
engine = data[data["unit"] == unit].reset_index(drop=True)

# ----------------------------------------------------------------- predict
pred = predict(dataset, model_name, engine)
alert = first_alert(pred, threshold, persistence)["alert_cycle"].iloc[0]
last = pred.iloc[-1]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Cycles observed", int(last["cycle"]))
c2.metric("Predicted RUL", f"{last['rul_pred']:.0f} cycles")
if not np.isnan(last["rul_lo"]):
    c3.metric("80% interval", f"{last['rul_lo']:.0f} – {last['rul_hi']:.0f}")
if np.isnan(alert):
    c4.success("✅ No maintenance alert")
else:
    c4.error(f"🔧 Alert since cycle {int(alert)}")

fig = go.Figure()
if pred["rul_lo"].notna().all():
    fig.add_trace(go.Scatter(x=pred["cycle"], y=pred["rul_hi"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=pred["cycle"], y=pred["rul_lo"], fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(31,119,180,0.2)", name="80% band"))
fig.add_trace(go.Scatter(x=pred["cycle"], y=pred["rul_pred"], name="predicted RUL", line=dict(color="#1f77b4", width=2)))
fig.add_hline(y=threshold, line_dash="dot", line_color="red", annotation_text="alert threshold")
if not np.isnan(alert):
    fig.add_vline(x=alert, line_dash="dash", line_color="red", annotation_text="alert")
fig.update_layout(xaxis_title="cycle", yaxis_title="RUL (cycles)", height=420, margin=dict(t=30))
st.plotly_chart(fig, width="stretch")
st.caption(f"RUL is capped at {meta['rul_cap']:.0f} cycles: early in life all healthy engines look the same, "
           "so the model only starts counting down once degradation is visible.")

# ----------------------------------------------------------------- explain
left, right = st.columns(2)
with left:
    st.subheader("Sensor trends")
    predictor = get_predictor(dataset, model_name)
    default = predictor.sensors[:3]
    chosen = st.multiselect("Sensors", SENSOR_COLS, default=default)
    if chosen:
        normed = predictor.normalizer.transform(engine)
        sfig = go.Figure()
        for s in chosen:
            y = normed[s] if s in normed.columns else (engine[s] - engine[s].mean()) / (engine[s].std() or 1)
            sfig.add_trace(go.Scatter(x=engine["cycle"], y=y, name=s, mode="lines"))
        sfig.update_layout(yaxis_title="normalised value (z-score)", height=350, margin=dict(t=10))
        st.plotly_chart(sfig, width="stretch")

with right:
    st.subheader("Why this prediction? (SHAP, latest cycle)")
    if "xgboost" in models:
        import shap

        xgb = get_predictor(dataset, "xgboost")
        table, cols = xgb.features(engine)
        X_last = table[cols].iloc[[-1]]
        sv = shap.TreeExplainer(xgb.model)(X_last)
        contrib = pd.Series(sv.values[0], index=cols).groupby([sensor_of(c) for c in cols]).sum()
        contrib = contrib.reindex(contrib.abs().sort_values().index).tail(10)
        bfig = go.Figure(go.Bar(x=contrib.values, y=contrib.index, orientation="h",
                                marker_color=np.where(contrib.values < 0, "#d62728", "#2ca02c")))
        bfig.update_layout(xaxis_title="effect on predicted RUL (cycles)", height=350, margin=dict(t=10))
        st.plotly_chart(bfig, width="stretch")
        st.caption(f"Explains the XGBoost model. Baseline (average) RUL {float(sv.base_values[0]):.0f}; "
                   "red bars pull the prediction down (sensor looks worn), green push it up.")
    else:
        st.info("Train the XGBoost model to see SHAP explanations.")

with st.expander("Raw predictions"):
    st.dataframe(pred.round(2), width="stretch")
    st.download_button("Download CSV", pred.to_csv(index=False), file_name=f"rul_unit_{unit}.csv")
