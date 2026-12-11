
"""
Train the final LightGBM fraud detection champion on Train + Validation
and save all inference artifacts.

Run from the project root:
    python scripts/train_lightgbm.py
"""

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Paths and imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
NOTEBOOK_DIR = PROJECT_ROOT / "Notebooks" / "machine_learning"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lightgbm"
MODEL_DIR = OUTPUT_DIR / "models"

sys.path.insert(0, str(NOTEBOOK_DIR))

from preprocessing import (
    get_feature_columns,
    build_preprocessor,
    fit_medians,
    impute_with_medians,
    to_matrix,
)


# --------------------------------------------------
# 2. Load and validate data
# --------------------------------------------------

print("Loading cleaned datasets...")

train_df = pd.read_csv(DATA_DIR / "train_cleaned.csv", low_memory=False)
valid_df = pd.read_csv(DATA_DIR / "valid_cleaned.csv", low_memory=False)

TARGET = "isFraud"

for name, df in [("Train", train_df), ("Validation", valid_df)]:
    if TARGET not in df.columns:
        raise ValueError(f"{TARGET} is missing from {name} data.")

    if df[TARGET].isna().any():
        raise ValueError(f"{name} contains missing target values.")

    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError(f"{name} target must contain only 0 and 1.")

if set(train_df.columns) != set(valid_df.columns):
    raise ValueError("Train and Validation columns do not match.")

print("Train shape:", train_df.shape)
print("Validation shape:", valid_df.shape)


# --------------------------------------------------
# 3. Combine Train + Validation
# --------------------------------------------------

print("\nCombining Train and Validation...")

train_valid_df = pd.concat(
    [train_df, valid_df],
    axis=0,
    ignore_index=True,
)

X_raw = train_valid_df.drop(columns=[TARGET])
y = train_valid_df[TARGET].astype("int8")

print("Combined shape:", train_valid_df.shape)
print("Training samples:", len(X_raw))
print("Fraud rate:", f"{y.mean():.4%}")


# --------------------------------------------------
# 4. Feature selection
# --------------------------------------------------

print("\nSelecting features...")

columns = get_feature_columns(train_valid_df)
feature_cols = columns["features"]

X_raw = X_raw[feature_cols]

print("Selected features:", len(feature_cols))


# --------------------------------------------------
# 5. Fit preprocessing on Train + Validation
# --------------------------------------------------

print("\nFitting preprocessor...")

preprocessor = build_preprocessor(columns)
X_transformed = preprocessor.fit_transform(X_raw)

X_matrix, feature_names = to_matrix(
    preprocessor,
    X_transformed,
)

medians = fit_medians(X_matrix)
X_matrix = impute_with_medians(X_matrix, medians)

if not np.isfinite(X_matrix).all():
    raise ValueError("Training matrix contains NaN or infinite values.")

print("Final matrix shape:", X_matrix.shape)
print("Missing or infinite values:", not np.isfinite(X_matrix).all())


# --------------------------------------------------
# 6. Calculate class imbalance weight
# --------------------------------------------------

n_negative = int((y == 0).sum())
n_positive = int((y == 1).sum())

if n_positive == 0:
    raise ValueError("Training data contains no fraud samples.")

scale_pos_weight = n_negative / n_positive

print("Legitimate transactions:", n_negative)
print("Fraudulent transactions:", n_positive)
print("Scale pos weight:", scale_pos_weight)


# --------------------------------------------------
# 7. Train the final Champion
# --------------------------------------------------

champion_params = {
    "objective": "binary",
    "n_estimators": 4000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 12,
    "min_child_samples": 100,
    "reg_lambda": 5.0,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "scale_pos_weight": scale_pos_weight,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
}

print("\nTraining LightGBM Champion...")
start_time = time.perf_counter()

champion_model = lgb.LGBMClassifier(**champion_params)
champion_model.fit(X_matrix, y)

training_time = time.perf_counter() - start_time

print("Training completed.")
print("Fitted trees:", champion_model.n_estimators_)
print(f"Training time: {training_time:.2f} seconds")


# --------------------------------------------------
# 8. Save model and preprocessing artifacts
# --------------------------------------------------

print("\nSaving model artifacts...")

joblib.dump(champion_model, MODEL_DIR / "champion_model.pkl")
joblib.dump(preprocessor, MODEL_DIR / "preprocessor.pkl")
joblib.dump(medians, MODEL_DIR / "medians.pkl")
joblib.dump(columns, MODEL_DIR / "feature_columns.pkl")
joblib.dump(feature_names, MODEL_DIR / "feature_names.pkl")

model_config = {
    "model_name": "LightGBM",
    "champion_id": "LGBM_010_Subsampling",
    "validation_ap": 0.666001406895392,
    "n_estimators": 4000,
    "n_features": int(len(feature_names)),
    "scale_pos_weight": float(scale_pos_weight),
    "parameters": champion_params,
    "training_data": "Train + Validation",
    "test_used_for_training": False,
    "random_state": 42,
    "training_time_seconds": round(training_time, 2),
}

with open(MODEL_DIR / "model_config.json", "w") as f:
    json.dump(model_config, f, indent=4)

print("\nSaved artifacts:")
for path in sorted(MODEL_DIR.iterdir()):
    if path.is_file():
        print("-", path.name)

print("\nOne-command LightGBM training completed successfully.")
