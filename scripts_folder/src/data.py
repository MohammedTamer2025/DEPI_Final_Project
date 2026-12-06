"""Raw loading, the processed-data contract and upload validation (M1 contracts)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import (FEATURE_COLUMNS_FILE, ID_COL, MODELS_DIR, RAW_DIR, REQUIRED_COLUMNS,
                     TARGET, TEXT_COLUMNS, TIME_COL)
from .features import engineered_columns
from .preprocessing import read_cleaned


# ---- raw files (used by scripts/data_analysis/prepare_clean_data.py) ---------
def read_transactions(path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    dtypes = {}
    for col in header:
        if col in (ID_COL, TIME_COL):
            dtypes[col] = "int64"
        elif col == TARGET:
            dtypes[col] = "int8"
        elif col in TEXT_COLUMNS:
            dtypes[col] = "object"
        else:
            dtypes[col] = "float32"
    return pd.read_csv(path, dtype=dtypes, low_memory=False)


def read_identity(path) -> pd.DataFrame:
    ident = pd.read_csv(path, low_memory=False)
    ident.columns = [col.replace("-", "_") for col in ident.columns]
    for col in ident.columns:
        if col == ID_COL:
            ident[col] = ident[col].astype("int64")
        elif pd.api.types.is_float_dtype(ident[col]):
            ident[col] = ident[col].astype("float32")
        elif pd.api.types.is_integer_dtype(ident[col]):
            ident[col] = pd.to_numeric(ident[col], downcast="integer")
        else:
            ident[col] = ident[col].astype("string")
    return ident


def load_and_merge(which: str) -> pd.DataFrame:
    if which == "train":
        tx_path, id_path = RAW_DIR / "train_transaction.csv", RAW_DIR / "train_identity.csv"
    elif which == "test":
        tx_path, id_path = RAW_DIR / "test_transaction.csv", RAW_DIR / "test_identity.csv"
    else:
        raise ValueError("which must be 'train' or 'test'")

    tx = read_transactions(tx_path)
    ident = read_identity(id_path).drop_duplicates(subset=ID_COL, keep="first")
    df = tx.merge(ident, on=ID_COL, how="left", validate="one_to_one", sort=False)
    has_identity = (df["id_01"].notna().astype("int8") if "id_01" in df.columns
                    else pd.Series(0, index=df.index, dtype="int8"))
    return pd.concat([df, has_identity.rename("has_identity")], axis=1)


# ---- contract: load_processed ------------------------------------------------
def load_processed():
    """Return X (features before encoding), y, and splits {train, val, test}.

    `test` is the 20% chronological HOLDOUT. Evaluate it once, after the model and
    the threshold are frozen. splits hold row positions into X and y.
    """
    columns = json.loads((MODELS_DIR / FEATURE_COLUMNS_FILE).read_text(encoding="utf-8"))
    parts, labels, bounds, start = [], [], {}, 0
    for split, name in (("train", "train"), ("val", "valid"), ("test", "holdout")):
        df = read_cleaned(name)
        parts.append(df[columns["features"]])
        labels.append(df[TARGET])
        bounds[split] = np.arange(start, start + len(df))
        start += len(df)
    X = pd.concat(parts, ignore_index=True)
    y = pd.concat(labels, ignore_index=True)
    return X, y, bounds


# ---- contract: validate_schema -------------------------------------------------
def validate_schema(raw_df: pd.DataFrame):
    """Check an uploaded table. Returns (ok, report). Never raises on bad input."""
    errors, warnings_ = [], []
    report = {"n_rows": int(len(raw_df)), "n_columns": int(raw_df.shape[1]),
              "errors": errors, "warnings": warnings_}

    if len(raw_df) == 0:
        errors.append("the file has no rows")
        return False, report

    cols = [str(c).replace("-", "_") for c in raw_df.columns]
    df = raw_df.copy()
    df.columns = cols

    missing_required = [c for c in REQUIRED_COLUMNS if c not in cols]
    report["missing_required"] = missing_required
    if missing_required:
        errors.append(f"missing required columns: {missing_required}")

    for col in (TIME_COL, "TransactionAmt"):
        if col in cols:
            numeric = pd.to_numeric(df[col], errors="coerce")
            bad = int(numeric.isna().sum())
            if bad:
                errors.append(f"{col} has {bad} missing or non-numeric values")
    if "TransactionAmt" in cols:
        negative = int((pd.to_numeric(df["TransactionAmt"], errors="coerce") < 0).sum())
        if negative:
            errors.append(f"TransactionAmt has {negative} negative values")

    already = [c for c in engineered_columns() if c in cols and c != "uid"]
    if already:
        warnings_.append(f"columns created by the pipeline will be recomputed: {already[:5]}...")

    path = MODELS_DIR / FEATURE_COLUMNS_FILE
    if path.exists():
        columns = json.loads(path.read_text(encoding="utf-8"))
        raw_features = [c for c in columns["features"] if c not in engineered_columns()]
        absent = [c for c in raw_features if c not in cols]
        report["absent_model_columns"] = len(absent)
        report["share_model_columns_present"] = round(1 - len(absent) / max(1, len(raw_features)), 3)
        if absent:
            warnings_.append(f"{len(absent)} model columns are absent and will be treated as missing")
        text = set(columns["categorical"])
        bad_numeric = []
        for col in columns["numeric"]:
            if col in cols and col not in engineered_columns():
                series = df[col]
                converted = pd.to_numeric(series, errors="coerce")
                if (converted.isna() & series.notna()).any():
                    bad_numeric.append(col)
        if bad_numeric:
            warnings_.append(f"non-numeric text found in numeric columns (treated as missing): {bad_numeric[:5]}")
        _ = text
    else:
        warnings_.append("models/feature_columns.json not found: only required columns were checked")

    return len(errors) == 0, report
