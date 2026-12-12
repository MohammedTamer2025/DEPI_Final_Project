"""M5 dashboard: score transactions, review the riskiest, see model metrics.

Run from the project root:

    streamlit run app.py

Everything reads paths from ``scripts_folder/src/config.py``; the champion is the
CatBoost + LightGBM ensemble written by ``train_ensemble.py``. If the artifacts are
missing, the app says so instead of crashing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts_folder"))

from src.config import (AMOUNT_COL, DEMO_DIR, ENSEMBLE_CONFIG_FILE, FIGURES_DIR,  # noqa: E402
                        ID_COL, MODELS_DIR, REPORTS_DIR, TARGET, TIME_COL)
from src.data import validate_schema  # noqa: E402
from src.decision import DEFAULT_COST_CFG, decide, review_queue  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.model import get_model, predict_proba  # noqa: E402

st.set_page_config(page_title="Fraud detection - ensemble champion", layout="wide")


@st.cache_data
def load_csv(path: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, **kwargs)


@st.cache_resource
def load_model():
    return get_model()


@st.cache_resource
def load_config() -> dict:
    path = MODELS_DIR / ENSEMBLE_CONFIG_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


cfg = load_config()
try:
    model = load_model()
    MODEL_ERROR = None
except Exception as exc:  # artifacts missing or incompatible
    model, MODEL_ERROR = None, f"{type(exc).__name__}: {exc}"

default_threshold = float(cfg.get("thresholds", {}).get("min_cost", 0.5))
review_cost = DEFAULT_COST_CFG["review_cost"]

st.sidebar.title("Fraud detection")
st.sidebar.caption("CatBoost + LightGBM ensemble champion")
page = st.sidebar.radio("Page", ["Score transactions", "Review queue", "Model metrics",
                                 "Data insights", "About"])

if MODEL_ERROR:
    st.sidebar.error("Model artifacts are not loadable. Run:\n\n"
                     "`python scripts_folder/scripts/machine_learning/train_ensemble.py`")
    st.sidebar.code(MODEL_ERROR[:400])


def load_demo() -> pd.DataFrame:
    return load_csv(str(DEMO_DIR / "demo_2000.csv"))


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    raw = df.drop(columns=[TARGET], errors="ignore")
    proba = predict_proba(raw)
    out = raw[[c for c in (ID_COL, TIME_COL, AMOUNT_COL) if c in raw.columns]].copy()
    out["proba_calibrated"] = proba
    out["risk_band"] = decide(proba, default_threshold)["risk_band"].to_numpy()
    if TARGET in df.columns:
        out[TARGET] = df[TARGET].to_numpy()
    return out


# ---------------------------------------------------------------- score page
if page == "Score transactions":
    st.title("Score transactions")
    st.caption("Upload a CSV (same columns as the cleaned data) or use the 2,000-row demo "
               "holdout slice. Probabilities are calibrated; threshold from validation.")

    uploaded = st.file_uploader("Transaction file (CSV)", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded, low_memory=False)
        st.info(f"Loaded upload: {len(df):,} rows x {df.shape[1]} columns")
    else:
        df = load_demo()
        st.info(f"Using demo holdout slice: {len(df):,} rows (data/demo/demo_2000.csv)")

    ok, report = validate_schema(df)
    if not ok:
        st.error("The file does not pass the schema check:")
        for err in report["errors"]:
            st.write(f"- {err}")
        st.stop()
    for warn in report.get("warnings", []):
        st.warning(warn)

    threshold = st.slider("Decision threshold (flag if probability >= threshold)", 0.0, 1.0,
                          default_threshold, 0.005,
                          help="Defaults to the minimum-cost threshold chosen on validation.")
    if model is None:
        st.stop()

    scored = score_frame(df)
    scored["risk_band"] = decide(scored["proba_calibrated"].to_numpy(), threshold)["risk_band"]
    scored["flagged"] = scored["proba_calibrated"] >= threshold

    st.subheader("Results")
    left, right = st.columns([2, 1])
    with left:
        st.dataframe(scored.sort_values("proba_calibrated", ascending=False),
                     width="stretch", height=420)
        st.download_button("Download scored rows (CSV)",
                           scored.to_csv(index=False).encode("utf-8"),
                           file_name="scored_transactions.csv", mime="text/csv")
    with right:
        band_counts = scored["risk_band"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        st.metric("Rows above threshold", f"{int(scored['flagged'].sum()):,}",
                  delta=pct(scored["flagged"].mean()))
        st.bar_chart(band_counts.rename("rows"))

    if TARGET in df.columns:
        y = df[TARGET].to_numpy()
        p = scored["proba_calibrated"].to_numpy()
        m = compute_metrics(y, p, threshold)
        amount = df[AMOUNT_COL].to_numpy(dtype=float) if AMOUNT_COL in df.columns else None
        missed = amount[(~scored["flagged"].to_numpy()) & (y == 1)].sum() if amount is not None else 0.0
        cost = float(missed + review_cost * scored["flagged"].sum())
        st.subheader("At this threshold (labelled holdout rows)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("PR-AUC", f"{m['pr_auc']:.3f}")
        c2.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        c3.metric("Precision", f"{m['precision']:.3f}")
        c4.metric("Recall", f"{m['recall']:.3f}")
        c5.metric("TP / FP / FN", f"{m['tp']} / {m['fp']} / {m['fn']}")
        st.caption(f"Total cost = missed fraud amounts + {review_cost:.0f} per flagged row "
                   f"= {cost:,.0f} (cost values are project assumptions).")

    st.subheader("Why is one transaction flagged?")
    options = scored.sort_values("proba_calibrated", ascending=False).head(200).index.tolist()
    row = st.selectbox("Pick a row (index, riskiest 200 first)", options,
                       format_func=lambda i: f"row {i} - probability "
                                             f"{scored.loc[i, 'proba_calibrated']:.4f}")
    top_k = st.slider("Number of features", 3, 15, 8)
    from src.explain import explain  # local import keeps the other pages fast
    raw = df.drop(columns=[TARGET], errors="ignore")
    try:
        contributions = explain(raw, [row], top_k=top_k).sort_values("shap_value")
        st.bar_chart(contributions.set_index("feature")["shap_value"])
        display = contributions[["feature", "value", "shap_value"]].copy()
        display["value"] = display["value"].map(
            lambda v: f"{v:.4g}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v))
        st.dataframe(display, width="stretch", hide_index=True)
        st.caption("SHAP values are in log-odds; positive pushes the row toward fraud. "
                   "For a single row the history features are recomputed from that row only.")
    except Exception as exc:
        st.warning(f"Explanation unavailable: {type(exc).__name__}: {exc}")

# ---------------------------------------------------------------- queue page
elif page == "Review queue":
    st.title("Review queue")
    st.caption("Ranks transactions by expected loss = probability x amount, so big "
               "suspicious payments come before small almost-certain frauds.")
    if model is None:
        st.stop()
    df = load_demo()
    scored = score_frame(df)
    amount = df[AMOUNT_COL].to_numpy(dtype=float)
    capacity = st.slider("Review capacity (% of rows)", 0.5, 5.0, 1.0, 0.5)
    queue = review_queue(scored["proba_calibrated"].to_numpy(), amount,
                         cost_cfg={"capacity_fraction": capacity / 100.0}, limit=100)
    show = queue.copy()
    show["TransactionID"] = scored[ID_COL].to_numpy()[show["row_index"].to_numpy()]
    st.dataframe(show[["rank_by_expected_loss", "TransactionID", "score", "amount",
                       "expected_loss", "risk_band", "flagged"]],
                 width="stretch", height=460)
    st.download_button("Download queue (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="review_queue.csv", mime="text/csv")

# -------------------------------------------------------------- metrics page
elif page == "Model metrics":
    st.title("Model metrics")
    metrics_path = REPORTS_DIR / "metrics_table.csv"
    if metrics_path.exists():
        table = load_csv(str(metrics_path))
        st.subheader("Metrics table (validation chooses the threshold; holdout is reported once)")
        st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.warning("reports/metrics_table.csv is missing. Run `evaluate_model.py`.")

    cols = st.columns(3)
    for col, name, caption in [
        (cols[0], "pr_curve_holdout.png", "Precision-Recall - holdout"),
        (cols[1], "roc_curve_holdout.png", "ROC - holdout"),
        (cols[2], "reliability_holdout.png", "Calibration (reliability) - holdout"),
    ]:
        path = FIGURES_DIR / name
        if path.exists():
            col.image(str(path), caption=caption, width="stretch")
        else:
            col.info(f"{name} is missing; run `evaluate_model.py`.")

    calib_path = REPORTS_DIR / "calibration.json"
    if calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
        st.subheader("Calibration check")
        st.json(calib)
    if cfg:
        st.subheader("Champion config")
        st.json({k: cfg.get(k) for k in ("model", "weights", "calibration", "thresholds",
                                         "validation", "holdout")})

# ------------------------------------------------------------- insights page
elif page == "Data insights":
    st.title("Data insights")
    df = load_demo()
    if TARGET not in df.columns:
        st.info("The demo file has no isFraud column.")
        st.stop()
    st.caption(f"Demo slice: {len(df):,} rows, fraud rate {pct(df[TARGET].mean())}.")

    hour = (df[TIME_COL] // 3600 % 24).astype(int)
    hour.name = "hour of day"
    by_hour = df.groupby(hour)[TARGET].agg(["mean", "count"])
    st.subheader("Fraud rate by hour of day")
    st.bar_chart(by_hour["mean"].rename("fraud rate"))

    if "ProductCD" in df.columns:
        by_product = df.groupby("ProductCD")[TARGET].agg(["mean", "count"]).sort_values("mean")
        st.subheader("Fraud rate by product code")
        st.bar_chart(by_product["mean"].rename("fraud rate"))
        st.dataframe(by_product.rename(columns={"mean": "fraud_rate", "count": "rows"}),
                     width="stretch")

    st.subheader("Transaction amount")
    st.caption(f"median = {df[AMOUNT_COL].median():.2f}, "
               f"mean = {df[AMOUNT_COL].mean():.2f}, "
               f"max = {df[AMOUNT_COL].max():.2f}")
    hist = pd.cut(np.log1p(df[AMOUNT_COL]), bins=20).value_counts().sort_index()
    hist.index = hist.index.astype(str)          # Altair cannot serialise Interval labels
    hist.index.name = "log1p(amount) bin"
    st.bar_chart(hist.rename("transactions"))

    if TARGET in df.columns:
        st.subheader("Fraud vs amount")
        bands = pd.qcut(df[AMOUNT_COL], 5, duplicates="drop")
        by_band = df.groupby(bands, observed=True)[TARGET].agg(["mean", "count"])
        by_band.index = by_band.index.astype(str)   # Altair cannot serialise Interval labels
        by_band.index.name = "amount band"
        st.bar_chart(by_band["mean"].rename("fraud rate"))
        st.caption("Amount bands are quintiles of TransactionAmt; rows per band: "
                   + ", ".join(f"{int(n):,}" for n in by_band["count"]))

# ------------------------------------------------------------------ about page
else:
    st.title("About this project")
    st.markdown(
        """
**Goal.** Flag fraudulent card transactions early enough to review them, and explain
each alert. Models were trained on the public IEEE-CIS Fraud Detection data (anonymised
Vesta transactions), not on real Egyptian banking data.

**Champion.** A CatBoost + LightGBM ensemble: both base models are fitted on the train
split (early stopping on validation), their probabilities are averaged with weights chosen
on validation, then calibrated on validation only. The holdout is touched once.

**Honest metrics.** Fraud is only ~3.5% of rows, so **PR-AUC** is the primary metric
(ROC-AUC is reported next to it). Thresholds come from validation:
minimum total cost, 1% review capacity, or F2.

**Cost assumptions.** A missed fraud costs the transaction amount; one manual review
costs 5 units; capacity is 1% of transactions. These are illustrative assumptions,
documented in `cost_assumptions.md` - not real bank numbers.

**Limitations.** History features for a fresh upload are computed inside that upload only
(past rows of the batch), so scores for a single row differ slightly from batch scores.
Anonymised features (V, C, D) limit business interpretation. This is a course project,
not a production fraud engine.
        """
    )
    st.caption("Repository layout: data/ (splits), models/ (artifacts), reports/ (metrics, "
               "figures), scripts_folder/ (library + scripts), Notebooks/ (training work).")
