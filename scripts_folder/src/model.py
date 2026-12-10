"""Model loading and `predict_proba` (M2 contract). Preprocessing is inside."""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import (CALIBRATOR_FILE, FEATURE_COLUMNS_FILE, FINAL_CALIBRATOR_FILE,
                     FINAL_MASK_FILE, FINAL_MODEL_FILE, MEDIANS_FILE, MODEL_FILE,
                     MODELS_DIR, PREPROCESSOR_FILE, RESIDUAL_FILE)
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
        # Final drift-pruned model takes over when its artifacts exist.
        self.final_pipeline = None
        self.kept_indices = None
        self.final_calibrator = None
        if (d / FINAL_MODEL_FILE).exists() and (d / FINAL_MASK_FILE).exists():
            self.final_pipeline = joblib.load(d / FINAL_MODEL_FILE)
            mask = json.loads((d / FINAL_MASK_FILE).read_text(encoding="utf-8"))
            self.kept_indices = np.asarray(mask["kept_indices"], dtype=int)
            if (d / FINAL_CALIBRATOR_FILE).exists():
                self.final_calibrator = joblib.load(d / FINAL_CALIBRATOR_FILE)
        self.selected_feature_names = (
            self.feature_names[self.kept_indices] if self.kept_indices is not None else self.feature_names
        )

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
        if self.final_pipeline is not None:
            return self.final_pipeline.predict_proba(X[:, self.kept_indices])[:, 1]
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, raw_df: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        scores = self.raw_scores(raw_df)
        calibrator = self.final_calibrator
        if calibrator is None and self.final_pipeline is None:
            calibrator = self.calibrator
        if calibrated and calibrator is not None:
            if hasattr(calibrator, "predict"):
                return calibrator.predict(scores)
        return scores


@lru_cache(maxsize=1)
def get_model() -> FraudModel:
    return FraudModel()


def predict_proba(raw_df: pd.DataFrame) -> np.ndarray:
    """Contract: raw merged rows -> fraud probability per row (np.ndarray[n]).

    Probabilities are calibrated when models/calibrator.joblib exists; otherwise they
    are the raw scores of the under-sampled model (NOT real probabilities).
    """
    return get_model().predict_proba(raw_df)
