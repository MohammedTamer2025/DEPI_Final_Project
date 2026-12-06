"""Preprocessing used for training and for the app (same code, same result)."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .config import (CLEAN_DIR, HIGH_CARDINALITY, ID_COL, LOW_CARDINALITY, MISSING,
                     TARGET, TEXT_COLUMNS, TIME_COL)


def read_cleaned(name: str) -> pd.DataFrame:
    """Read data/cleaned/<name>_cleaned.csv with memory-friendly dtypes."""
    path = CLEAN_DIR / f"{name}_cleaned.csv"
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


class ToString(BaseEstimator, TransformerMixin):
    """sklearn encoders reject pandas' nullable string dtype, so convert to object."""

    def fit(self, X, y=None):
        self.columns_ = list(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X[self.columns_].astype("string").fillna(MISSING).astype(object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace a category with how often it appeared in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.counts_ = {}
        for col in self.columns_:
            values = X[col].astype("string").fillna(MISSING)
            self.counts_[col] = values.value_counts().to_dict()
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros((len(X), len(self.columns_)), dtype=np.float32)
        for j, col in enumerate(self.columns_):
            values = X[col].astype("string").fillna(MISSING)
            out[:, j] = values.map(self.counts_[col]).fillna(0.0).to_numpy(dtype=np.float32)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.columns_], dtype=object)


def get_feature_columns(train_df: pd.DataFrame) -> dict:
    """Which columns feed the model, and how each one is encoded."""
    drop = {ID_COL, TARGET, TIME_COL, "uid"}

    v_cols = [c for c in train_df.columns if c.startswith("V") and c[1:].isdigit()]
    drop |= {c for c in v_cols if train_df[c].isna().mean() > 0.95}

    for col in train_df.columns:
        if col not in drop and train_df[col].nunique(dropna=True) <= 1:
            drop.add(col)

    features = [c for c in train_df.columns if c not in drop]

    low = [c for c in LOW_CARDINALITY if c in features]
    high = [c for c in HIGH_CARDINALITY if c in features]
    known = set(low) | set(high)

    for col in features:
        if col in known:
            continue
        if train_df[col].dtype == object or pd.api.types.is_string_dtype(train_df[col]):
            if train_df[col].nunique(dropna=True) <= 30:
                low.append(col)
            else:
                high.append(col)

    categorical = set(low) | set(high)
    numeric = [c for c in features if c not in categorical]
    return {
        "features": features,
        "numeric": numeric,
        "categorical": sorted(categorical),
        "low_cardinality": low,
        "high_cardinality": high,
        "dropped": sorted(drop),
    }


def build_preprocessor(columns: dict) -> ColumnTransformer:
    """numeric: NaN kept (trees learn from missingness); categories: ordinal / frequency."""
    transformers = []
    if columns["numeric"]:
        transformers.append(("num", "passthrough", columns["numeric"]))
    if columns["low_cardinality"]:
        transformers.append((
            "low_card",
            Pipeline([
                ("to_string", ToString()),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ]),
            columns["low_cardinality"],
        ))
    if columns["high_cardinality"]:
        transformers.append((
            "high_card",
            Pipeline([("to_string", ToString()), ("frequency", FrequencyEncoder())]),
            columns["high_cardinality"],
        ))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0,
                             verbose_feature_names_out=False)


def fit_medians(X_train) -> np.ndarray:
    """Column medians of the TRAIN matrix, for models that cannot take NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(X_train, axis=0)
    return np.nan_to_num(medians, nan=0.0).astype(np.float32)


def impute_with_medians(X, medians) -> np.ndarray:
    return np.where(np.isnan(X), medians, X).astype(np.float32, copy=False)


def to_matrix(prep, X):
    matrix = np.asarray(X, dtype=np.float32)
    names = np.asarray(prep.get_feature_names_out(), dtype=object)
    return matrix, names


def make_input_template(train_df: pd.DataFrame, columns: dict) -> pd.DataFrame:
    """One typical row (training medians / most common categories) for the app form."""
    row = {}
    for col in columns["features"]:
        series = train_df[col]
        if col in columns["categorical"]:
            mode = series.mode(dropna=True)
            row[col] = mode.iloc[0] if len(mode) else MISSING
        else:
            row[col] = float(series.median())
    return pd.DataFrame([row])
