"""Clean the raw data and add the engineered features.

Input : data/raw/*.csv        (the four original Kaggle files)
Output: data/cleaned/*_cleaned.csv   (train / valid / holdout / test, feature-ready)
        models/amount_residual.joblib (so uploads get the same amount residual)
        reports/missing_summary.csv, reports/data_audit.json

Run from the project root:

    python scripts_folder/scripts/data_analysis/prepare_clean_data.py

Same steps and same code as Notebooks/data_analysis/03_cleaning_and_feature_engineering.ipynb
(the shared functions live in src/features.py and src/data.py).
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import CLEAN_DIR, MODELS_DIR, REPORTS_DIR, RESIDUAL_FILE, TARGET, TIME_COL  # noqa: E402
from src.data import load_and_merge  # noqa: E402
from src.features import (AmountResidualModel, add_amount_features, add_history_features,  # noqa: E402
                          add_missing_features, add_time_features, assert_history_is_past_only)


def time_split(df: pd.DataFrame):
    """70% oldest rows for training, next 10% validation, newest 20% holdout."""
    df = df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)
    train_end = int(df[TIME_COL].quantile(0.70))
    valid_end = int(df[TIME_COL].quantile(0.80))

    train_part = df[df[TIME_COL] <= train_end].copy()
    valid_part = df[(df[TIME_COL] > train_end) & (df[TIME_COL] <= valid_end)].copy()
    holdout_part = df[df[TIME_COL] > valid_end].copy()

    assert train_part[TIME_COL].max() < valid_part[TIME_COL].min()
    assert valid_part[TIME_COL].max() < holdout_part[TIME_COL].min()
    return train_part, valid_part, holdout_part, (train_end, valid_end)


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("== reading and merging raw files ==")
    train = load_and_merge("train")
    test = load_and_merge("test")
    print("train:", train.shape, "| test:", test.shape)

    missing = pd.DataFrame({
        "train_missing_pct": (train.isna().mean() * 100).round(1),
        "test_missing_pct": (test.isna().mean() * 100).round(1),
    })
    missing.to_csv(REPORTS_DIR / "missing_summary.csv")

    total_inf = 0
    for df in (train, test):
        total_inf += int(np.isinf(df.select_dtypes(include=[np.number])).sum().sum())
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print("infinite values replaced:", total_inf)

    print("== chronological split ==")
    train_part, valid_part, holdout_part, cutoffs = time_split(train)
    frames = {"train": train_part, "valid": valid_part, "holdout": holdout_part, "test": test}
    print("cut-offs:", cutoffs)
    for name, df in frames.items():
        frauds = int(df[TARGET].sum()) if TARGET in df else "n/a"
        print(f"{name:8s} rows={len(df):>7,}  frauds={frauds}")

    print("== feature engineering ==")
    for df in frames.values():
        add_time_features(df)
        add_amount_features(df)
        add_missing_features(df)
    frames = add_history_features(frames)
    assert_history_is_past_only(frames)

    residual = AmountResidualModel().fit(frames["train"])     # fitted on train only
    for df in frames.values():
        residual.transform(df)
    joblib.dump(residual, MODELS_DIR / RESIDUAL_FILE)

    print("== writing cleaned CSVs ==")
    for name, df in frames.items():
        path = CLEAN_DIR / f"{name}_cleaned.csv"
        df.to_csv(path, index=False)
        print(f"{path.name:22s} {df.shape[0]:>7,} x {df.shape[1]:<3} {path.stat().st_size / 1e6:7.1f} MB")

    labelled = [frames["train"], frames["valid"], frames["holdout"]]
    audit = {
        # train_* / fraud_* describe the 70% TRAINING SPLIT only; full_* the whole labelled file.
        "full_rows": int(sum(len(f) for f in labelled)),
        "full_fraud_count": int(sum(f[TARGET].sum() for f in labelled)),
        "full_fraud_rate": float(sum(f[TARGET].sum() for f in labelled) / sum(len(f) for f in labelled)),
        "train_rows": int(len(frames["train"])),
        "valid_rows": int(len(frames["valid"])),
        "holdout_rows": int(len(frames["holdout"])),
        "test_rows": int(len(frames["test"])),
        "train_columns": int(frames["train"].shape[1]),
        "fraud_count": int(frames["train"][TARGET].sum()),
        "fraud_rate": float(frames["train"][TARGET].mean()),
        "valid_fraud_rate": float(frames["valid"][TARGET].mean()),
        "holdout_fraud_rate": float(frames["holdout"][TARGET].mean()),
        "identity_coverage_train": float(frames["train"]["has_identity"].mean()),
        "identity_coverage_test": float(frames["test"]["has_identity"].mean()),
        "train_dt_min": int(frames["train"][TIME_COL].min()),
        "train_dt_max": int(frames["train"][TIME_COL].max()),
        "test_dt_min": int(frames["test"][TIME_COL].min()),
        "test_dt_max": int(frames["test"][TIME_COL].max()),
        "cutoff_train_valid": int(cutoffs[0]),
        "cutoff_valid_holdout": int(cutoffs[1]),
    }
    with open(REPORTS_DIR / "data_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit, fh, indent=2)

    del frames, train, test
    gc.collect()
    print("done. cleaned files are in", CLEAN_DIR)


if __name__ == "__main__":
    main()
