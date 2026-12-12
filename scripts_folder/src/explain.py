"""Reference version of the M3 `explain` contract (native XGBoost SHAP, no extra library)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

from .model import get_model


def explain(raw_df: pd.DataFrame, row_ids, top_k: int = 10) -> pd.DataFrame:
    """DataFrame[row_id, feature, value, shap_value] for the chosen rows (index labels).

    shap_value is in log-odds of the model score. Feature names are anonymised (V, C, D...).
    """
    model = get_model()
    subset = raw_df.loc[list(row_ids)]
    if hasattr(model, "explain_contributions"):  # ensemble champion (CatBoost + LightGBM)
        contrib, X = model.explain_contributions(subset)
        names = model.features
        value = lambda i, j: X.iloc[i, j]
    else:  # legacy single XGBoost model
        X = model.build_matrix(subset, filled=True)
        final_pipeline = getattr(model, "final_pipeline", None)
        pipeline = final_pipeline if final_pipeline is not None else model.pipeline
        if final_pipeline is not None:
            X = X[:, model.kept_indices]
        names = getattr(model, "selected_feature_names", model.feature_names)
        booster = pipeline.named_steps["model"].get_booster()
        contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]   # last column = bias
        value = lambda i, j: X[i, j]

    rows = []
    for i, row_id in enumerate(subset.index):
        top = np.argsort(-np.abs(contrib[i]))[:top_k]
        for j in top:
            rows.append({"row_id": row_id, "feature": names[j],
                         "value": value(i, j), "shap_value": float(contrib[i, j])})
    return pd.DataFrame(rows)
