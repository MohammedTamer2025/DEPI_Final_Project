
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "outputs" / "lightgbm" / "models"
PREPROCESSING_DIR = PROJECT_ROOT / "Notebooks" / "machine_learning"

sys.path.insert(0, str(PREPROCESSING_DIR))

from preprocessing import impute_with_medians, to_matrix

model = joblib.load(MODEL_DIR / "champion_model.pkl")
preprocessor = joblib.load(MODEL_DIR / "preprocessor.pkl")
medians = joblib.load(MODEL_DIR / "medians.pkl")
feature_columns = joblib.load(MODEL_DIR / "feature_columns.pkl")
feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")


def predict_proba(raw_df: pd.DataFrame) -> np.ndarray:
    """
    Return fraud probabilities for the input transactions.

    Input:
        raw_df: Cleaned transaction DataFrame before model preprocessing.

    Output:
        1D NumPy array containing fraud probabilities.
    """

    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("raw_df must be a pandas DataFrame.")

    required_columns = feature_columns["features"]
    missing_columns = [
        col for col in required_columns
        if col not in raw_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required feature columns: {missing_columns}"
        )

    X = raw_df[required_columns]
    X_transformed = preprocessor.transform(X)

    X_matrix, current_feature_names = to_matrix(
        preprocessor,
        X_transformed
    )

    if not np.array_equal(current_feature_names, feature_names):
        raise ValueError("Feature names or order do not match the trained model.")

    X_matrix = impute_with_medians(X_matrix, medians)

    if not np.isfinite(X_matrix).all():
        raise ValueError("Input contains NaN or infinite values after preprocessing.")

    probabilities = model.predict_proba(X_matrix)[:, 1]

    return probabilities
