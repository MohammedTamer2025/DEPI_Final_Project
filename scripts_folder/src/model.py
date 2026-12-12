"""Model loading and `predict_proba` (M2 contract). Preprocessing is inside."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import (CALIBRATOR_FILE, FEATURE_COLUMNS_FILE, MEDIANS_FILE, MODEL_FILE,
                     MODELS_DIR, PREPROCESSOR_FILE, RESIDUAL_FILE)
from .ensemble import EnsembleModel, ensemble_ready
from .features import engineer_features
from .preprocessing import impute_with_medians


class FraudModel:
    """Loads the saved artifacts once; turns raw rows into (calibrated) fraud probabilities."""

    def __init__(self, models_dir=MODELS_DIR):
        d = models_dir
        self.columns = json.loads((d / FEATURE_COLUMNS_FILE).read_text(encoding="utf-8"))
        self.prep = joblib.load(d / PREPROCESSOR_FILE)
        self.medians = np.load(d / MEDIANS_FILE)
        self.pipeline = joblib.load(d / MODEL_FILE)
        self.calibrator = joblib.load(d / CALIBRATOR_FILE) if (d / CALIBRATOR_FILE).exists() else None
        self.residual = joblib.load(d / RESIDUAL_FILE) if (d / RESIDUAL_FILE).exists() else None
        self.feature_names = np.asarray(self.prep.get_feature_names_out(), dtype=object)

    def build_matrix(self, raw_df: pd.DataFrame, filled: bool = True) -> np.ndarray:
        df = engineer_features(raw_df, self.residual)
        features = self.columns["features"]
        frame = df.reindex(columns=features)
        for col in self.columns["numeric"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")
        X = np.asarray(self.prep.transform(frame), dtype=np.float32)
        return impute_with_medians(X, self.medians) if filled else X

    def raw_scores(self, raw_df: pd.DataFrame) -> np.ndarray:
        X = self.build_matrix(raw_df, filled=True)
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, raw_df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        scores = self.raw_scores(raw_df)
        if calibrated and self.calibrator is not None:
            return self.calibrator.predict(scores)
        return scores


@lru_cache(maxsize=1)
def get_model():
    """Ensemble champion when its artifacts exist; legacy XGBoost otherwise."""
    if ensemble_ready():
        return EnsembleModel()
    return FraudModel()


def predict_proba(raw_df: pd.DataFrame) -> np.ndarray:
    """Contract: raw merged rows -> fraud probability per row (np.ndarray[n]).

    Probabilities are calibrated when models/calibrator.joblib exists; otherwise they
    are the raw scores of the under-sampled model (NOT real probabilities).
    """
    return get_model().predict_proba(raw_df)
