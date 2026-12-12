"""Inference for the CatBoost + LightGBM ensemble champion.

Both base models consume the raw feature frame (455 columns listed in
``models/ensemble_config.json``) with categorical columns kept as strings.  The
blend is ``w_cat * p_cat + w_lgb * p_lgb``; a calibrator fitted on validation
turns the blend into usable probabilities.  The feature list and weights come
from the fitted config, so a retrain needs no code change here.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .config import (ENSEMBLE_CALIBRATOR_FILE, ENSEMBLE_CATEGORIES_FILE,
                     ENSEMBLE_CATBOOST_FILE, ENSEMBLE_CONFIG_FILE, ENSEMBLE_LGBM_FILE,
                     MODELS_DIR, RESIDUAL_FILE)
from .features import engineer_features


def ensemble_ready(models_dir=MODELS_DIR) -> bool:
    return all((models_dir / name).exists() for name in
               (ENSEMBLE_LGBM_FILE, ENSEMBLE_CATBOOST_FILE, ENSEMBLE_CONFIG_FILE))


class EnsembleModel:
    """Loads the ensemble artifacts once and scores raw transaction rows."""

    def __init__(self, models_dir=MODELS_DIR):
        d = models_dir
        cfg = json.loads((d / ENSEMBLE_CONFIG_FILE).read_text(encoding="utf-8"))
        self.features = list(cfg["features"])
        self.cat_cols = [c for c in cfg.get("cat_cols", []) if c in self.features]
        weights = cfg.get("weights", {})
        self.w_cat = float(weights.get("catboost", 0.25))
        self.w_lgb = float(weights.get("lightgbm", 0.75))
        self.lgbm = joblib.load(d / ENSEMBLE_LGBM_FILE)
        self.catboost = CatBoostClassifier().load_model(str(d / ENSEMBLE_CATBOOST_FILE))
        self.calibrator = (joblib.load(d / ENSEMBLE_CALIBRATOR_FILE)
                           if (d / ENSEMBLE_CALIBRATOR_FILE).exists() else None)
        self.categories = (json.loads((d / ENSEMBLE_CATEGORIES_FILE).read_text(encoding="utf-8"))
                           if (d / ENSEMBLE_CATEGORIES_FILE).exists() else {})
        self.residual = joblib.load(d / RESIDUAL_FILE) if (d / RESIDUAL_FILE).exists() else None

    def build_features(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = engineer_features(raw_df, self.residual)
        X = df.reindex(columns=self.features).copy()
        for col in self.cat_cols:
            X[col] = X[col].astype("string").fillna("__missing__").astype(str)
        for col in self.features:
            if col not in self.cat_cols:
                X[col] = pd.to_numeric(X[col], errors="coerce").astype("float32")
        return X

    def _lgb_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self.cat_cols:
            categories = self.categories.get(col, [])
            known = X[col].isin(categories)
            X[col] = pd.Categorical(X[col].where(known), categories=categories)
        return X

    def _catboost_pool(self, X: pd.DataFrame) -> Pool:
        return Pool(X, cat_features=self.cat_cols)

    def raw_scores(self, raw_df: pd.DataFrame) -> np.ndarray:
        X = self.build_features(raw_df)
        p_cat = self.catboost.predict_proba(self._catboost_pool(X))[:, 1]
        p_lgb = self.lgbm.predict_proba(self._lgb_matrix(X))[:, 1]
        return self.w_cat * p_cat + self.w_lgb * p_lgb

    def predict_proba(self, raw_df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        scores = self.raw_scores(raw_df)
        if calibrated and self.calibrator is not None:
            return self.calibrator.predict(scores)
        return scores

    def explain_contributions(self, raw_df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Weighted SHAP contributions (log-odds) for each row and feature."""
        X = self.build_features(raw_df)
        lgb_contrib = self.lgbm.booster_.predict(self._lgb_matrix(X), pred_contrib=True)[:, :-1]
        cat_contrib = self.catboost.get_feature_importance(
            self._catboost_pool(X), type="ShapValues")[:, :-1]
        return self.w_lgb * lgb_contrib + self.w_cat * cat_contrib, X
