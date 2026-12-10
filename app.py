"""Streamlit dashboard for the fraud project.

Run from the project root:

    streamlit run app.py

Pages
-----
* Upload & score        : upload a CSV, validate it, score it, show risk bands
* Risk bands & threshold: threshold slider with live TP / FP / FN / cost
* Single-row explanation: SHAP top features for one transaction
* Model metrics         : validation / holdout numbers from champion_config.json
* Data insights         : quick aggregates over the demo data
* About                 : dataset, split and limitations

All project logic is imported from `scripts_folder/src`. Until the model
artifacts exist (see README "Quick start"), the app runs in a clearly labelled
MOCK mode with synthetic demo data so the pages can be reviewed early.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts_folder"))

st.set_page_config(page_title="Payment Fraud Detection", page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------- imports
try:
    from src.config import DEMO_DIR, MODELS_DIR, REPORTS_DIR, TARGET
    from src.data import validate_schema
    from src.decision import DEFAULT_COST_CFG, decide, review_queue, threshold_sweep
    from src.metrics import compute_metrics
    from src.model import predict_proba
    SRC_OK = True
except Exception as exc:  # pragma: no cover - environment problem surfaced in UI
    SRC_OK = False
    SRC_ERROR = str(exc)

MODEL_FILES = ["feature_columns.json", "preprocessor.joblib",
               "tuned_xgb_undersample.joblib", "train_medians.npy"]
MODEL_READY = SRC_OK and all((MODELS_DIR / f).exists() for f in MODEL_FILES)


def mock_proba(df: pd.DataFrame) -> np.ndarray:
    """Deterministic placeholder scorer used ONLY until real artifacts exist."""
    amt = pd.to_numeric(df.get("TransactionAmt", pd.Series(0, index=df.index)), errors="coerce").fillna(0).to_numpy(dtype=float)
    z = np.log1p(np.clip(amt, 0, None)) - 4.0
    return np.clip(1.0 / (1.0 + np.exp(-z)), 0.01, 0.95)


def mock_labelled_demo(n: int = 2000) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    amt = rng.lognormal(mean=4.0, sigma=1.0, size=n).round(2)
    hour = rng.randint(0, 24, size=n)
    score = 1.0 / (1.0 + np.exp(-(np.log1p(amt) - 4.2 + rng.randn(n) * 0.6)))
    y = (rng.rand(n) < np.clip(score * 0.35, 0, 0.9)).astype(int)
    return pd.DataFrame({
        "TransactionID": np.arange(1, n + 1),
        "TransactionDT": np.arange(n),
        "TransactionAmt": amt,
        "ProductCD": rng.choice(["W", "C", "R", "H", "S"], size=n),
        "tx_hour": hour,
        TARGET: y,
        "score": score,
    })


def load_labelled_source() -> tuple[pd.DataFrame, str]:
    """Return (df with TARGET + score/proba, source label) for the risk page."""
    demo_path = DEMO_DIR / "demo_2000.csv"
    if MODEL_READY and demo_path.exists():
        df = pd.read_csv(demo_path, low_memory=False)
        feats = df.drop(columns=[TARGET], errors="ignore")
        df = df.copy()
        df["score"] = predict_proba(feats)
        return df, "data/demo/demo_2000.csv scored by the final model"
    pred_path = REPORTS_DIR / "predictions_holdout.csv"
    if pred_path.exists():
        df = pd.read_csv(pred_path, low_memory=False)
        col = "proba_calibrated" if "proba_calibrated" in df.columns else "score_raw"
        df = df.rename(columns={col: "score"})
        return df, f"reports/predictions_holdout.csv ({col})"
    return mock_labelled_demo(), "MOCK synthetic demo (run train_model.py for real data)"


@st.cache_data(show_spinner=False)
def cached_labelled_source() -> tuple[pd.DataFrame, str]:
    return load_labelled_source()


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ Payment Fraud Detection")
st.sidebar.caption("IEEE-CIS · DEPI Data Science & AI track")
if not MODEL_READY:
    st.sidebar.warning("MOCK mode — model artifacts not found yet. "
                       "Run prepare_clean_data.py + train_model.py (see README).")
else:
    st.sidebar.success("Model artifacts loaded.")
page = st.sidebar.radio("Page", ["Upload & score", "Risk bands & threshold",
                                 "Single-row explanation", "Model metrics",
                                 "Data insights", "About"])

# ---------------------------------------------------------------- pages
if page == "Upload & score":
    st.header("Upload & score")
    st.write("Upload a merged transaction CSV (same columns as `train_transaction.csv` "
             "joined with identity). Required columns: TransactionDT, TransactionAmt, ProductCD, card1.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    demo_path = DEMO_DIR / "demo_2000.csv"
    use_demo = st.checkbox("Or score the built-in demo file (data/demo/demo_2000.csv)") if demo_path.exists() else False

    df = None
    if uploaded is not None:
        df = pd.read_csv(uploaded, low_memory=False)
    elif use_demo:
        df = pd.read_csv(demo_path, low_memory=False)

    if df is not None:
        if SRC_OK:
            ok, report = validate_schema(df)
            st.success("Schema OK") if ok else st.error(f"Schema problems: {report['errors']}")
            with st.expander("Validation report"):
                st.json(report)
        feats = df.drop(columns=[TARGET], errors="ignore")
        proba = predict_proba(feats) if MODEL_READY else mock_proba(feats)
        thr = st.slider("Flag threshold", 0.0, 1.0, 0.3, step=0.01)
        bands = decide(proba, thr)
        out = df.copy()
        out["fraud_probability"] = proba
        out["risk_band"] = bands["risk_band"].to_numpy()
        out["flagged"] = bands["flagged"].to_numpy()
        st.metric("Rows scored", len(out))
        st.metric("Flagged for review", int(out["flagged"].sum()))
        st.dataframe(out.head(200), use_container_width=True)
        st.download_button("Download scored CSV", out.to_csv(index=False).encode(),
                           file_name="scored_transactions.csv", mime="text/csv")
    else:
        st.info("Upload a CSV above (or tick the demo file once train_model.py has run).")

elif page == "Risk bands & threshold":
    st.header("Risk bands & threshold")
    df, source = cached_labelled_source()
    st.caption(f"Source: {source}")
    y = df[TARGET].to_numpy() if TARGET in df.columns else np.zeros(len(df), dtype=int)
    proba = df["score"].to_numpy(dtype=float)
    amt = pd.to_numeric(df.get("TransactionAmt", 0), errors="coerce").fillna(0).to_numpy(dtype=float)
    thr = st.slider("Threshold", 0.0, 1.0, 0.3, step=0.01)
    m = compute_metrics(y, proba, thr) if len(np.unique(y)) > 1 else {}
    cols = st.columns(5)
    for c, label, key in zip(cols, ["TP", "FP", "FN", "Precision", "Recall"],
                             ["tp", "fp", "fn", "precision", "recall"]):
        c.metric(label, f"{m.get(key, 0):.3f}" if isinstance(m.get(key), float) else m.get(key, 0))
    sweep = threshold_sweep(y, proba, amount=amt)
    row = sweep.iloc[(sweep["threshold"] - thr).abs().argsort().iloc[0]]
    st.metric("Estimated cost at this threshold (assumptions: review = 5, missed fraud = amount)",
              f"{row['cost']:,.0f}")
    st.line_chart(sweep.set_index("threshold")[["precision", "recall"]])
    q = review_queue(proba, amt, threshold=thr)
    st.subheader("Review queue (highest expected loss = probability × amount first)")
    st.dataframe(q.head(50), use_container_width=True)

elif page == "Single-row explanation":
    st.header("Single-row explanation (SHAP)")
    st.caption("Feature names are anonymised by the dataset (V, C, D, M, id columns): "
               "explanations say which factors influenced the model, never a business reason.")
    df, source = cached_labelled_source()
    idx = st.number_input("Row position in the demo source", min_value=0,
                          max_value=max(0, len(df) - 1), value=0, step=1)
    row = df.iloc[int(idx)]
    st.write(f"TransactionAmt = {row.get('TransactionAmt', 'n/a')} · score = {row['score']:.4f}"
             + (f" · isFraud = {int(row[TARGET])}" if TARGET in df.columns else ""))
    if MODEL_READY:
        try:
            from src.explain import explain
            feats = df.drop(columns=[TARGET, "score"], errors="ignore")
            ex = explain(feats, [feats.index[int(idx)]], top_k=10)
            chart = ex.assign(abs_shap=ex["shap_value"].abs()).sort_values("abs_shap", ascending=False)
            st.bar_chart(chart.set_index("feature")["shap_value"])
            st.dataframe(ex, use_container_width=True)
        except Exception as exc:
            st.error(f"SHAP explanation unavailable: {exc}")
    else:
        st.info("SHAP needs the trained model artifacts. Run train_model.py first; "
                "the explanation will then appear here (precompute ~20 rows if it is slow).")

elif page == "Model metrics":
    st.header("Model metrics")
    cfg_path = MODELS_DIR / "champion_config.json"
    if cfg_path.exists():
        import json
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for split in ["validation", "holdout"]:
            if split in cfg:
                st.subheader(split.capitalize())
                st.json({k: cfg[split].get(k) for k in
                         ["precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "tp", "fp", "fn", "tn"]})
        st.caption(cfg.get("note", ""))
    else:
        st.info("No champion_config.json yet — run `python scripts_folder/scripts/machine_learning/"
                "train_model.py` and the validation/holdout metrics will appear here.")

elif page == "Data insights":
    st.header("Data insights")
    df, source = cached_labelled_source()
    st.caption(f"Source: {source}")
    if TARGET in df.columns:
        st.metric("Fraud rate", f"{df[TARGET].mean():.2%}")
        if "ProductCD" in df.columns:
            st.bar_chart(df.groupby("ProductCD")[TARGET].mean().rename("fraud_rate"))
        if "tx_hour" in df.columns:
            st.bar_chart(df.groupby("tx_hour")[TARGET].mean().rename("fraud_rate_by_hour"))
    st.write("Amount distribution")
    st.line_chart(pd.to_numeric(df.get("TransactionAmt", pd.Series(dtype=float)), errors="coerce")
                  .describe().rename("amount").to_frame().T)

else:  # About
    st.header("About this prototype")
    st.markdown(
        "- **Dataset:** IEEE-CIS Fraud Detection (Kaggle), chronological split 70/10/20 by `TransactionDT`.\n"
        "- **Model:** tuned XGBoost with under-sampling + calibration on validation.\n"
        "- **Purpose:** decision support for investigators — ranked risk scores and explanations.\n"
        "- **Limitations:** academic prototype only; scores are not proof of fraud; features are anonymised; "
        "cost values are assumptions; no claims about Egyptian banking data.\n"
        "- See `README.md`, `DATA_DICTIONARY.md` and `TEAM_TASKS.md` in the repository."
    )
