"""Feature engineering. Identical logic to 03_cleaning_and_feature_engineering.ipynb."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import TIME_COL

ENTITY_KEYS = ["card1", "addr1", "P_emaildomain", "DeviceInfo", "uid"]
WINDOWS = {"1d": 86400, "7d": 7 * 86400}
_KEY_STRIDE = np.int64(1) << 32

HISTORY_SUFFIXES = ["count_1d", "count_7d", "days_since_prev"]
ROW_FEATURES = ["tx_hour", "tx_dow", "log_amount", "amount_is_round",
                "identity_missing_count", "v_missing_count", "has_identity"]
RESIDUAL_FEATURES = ["amt_residual", "amt_abs_residual"]


def engineered_columns() -> list[str]:
    """Names of every column the pipeline creates (a raw upload must not contain them)."""
    hist = [f"{k}_{s}" for k in ENTITY_KEYS for s in HISTORY_SUFFIXES]
    return ROW_FEATURES + RESIDUAL_FEATURES + hist + ["uid"]


# ---- row-level features ---------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df[TIME_COL].astype("int64")
    df["tx_hour"] = ((dt // 3600) % 24).astype("int8")
    df["tx_dow"] = ((dt // 86400) % 7).astype("int8")
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    amount = pd.to_numeric(df["TransactionAmt"], errors="coerce")
    df["log_amount"] = np.log1p(amount).astype("float32")
    df["amount_is_round"] = ((amount % 1) == 0).astype("int8")
    return df


def add_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    identity_cols = [c for c in df.columns if c.startswith("id_")]
    identity_cols += [c for c in ("DeviceType", "DeviceInfo") if c in df.columns]
    v_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    df["identity_missing_count"] = df[identity_cols].isna().sum(axis=1).astype("int16")
    df["v_missing_count"] = df[v_cols].isna().sum(axis=1).astype("int16")
    return df


# ---- history features (past only) -----------------------------------------
def make_uid(df: pd.DataFrame) -> pd.Series:
    """Rough customer id: same card, same address, same first-seen day.

    D1 counts days back to the card's first transaction, so (day - D1) is constant
    for one customer while D1 itself changes on every purchase.
    """
    day = (df[TIME_COL].to_numpy(dtype="int64") // 86400).astype("float64")
    start_day = pd.Series(day - df["D1"].to_numpy(dtype="float64"), index=df.index)
    return (
        df["card1"].astype("string") + "|"
        + df["addr1"].astype("string").fillna("NA") + "|"
        + start_day.astype("Int64").astype("string")
    )


def key_codes(values: pd.Series) -> np.ndarray:
    codes, _ = pd.factorize(values.astype("string"), use_na_sentinel=True)
    return codes.astype("int64")


def entity_history(codes: np.ndarray, times: np.ndarray) -> dict:
    """Past-only features for rows already sorted by time (stable)."""
    n = len(codes)
    composite = codes * _KEY_STRIDE + times
    order = np.argsort(composite, kind="stable")
    sorted_comp = composite[order]
    position = np.empty(n, dtype=np.int64)
    position[order] = np.arange(n)

    out = {}
    for label, seconds in WINDOWS.items():
        first_in_window = np.searchsorted(sorted_comp, composite - seconds, side="left")
        out[f"count_{label}"] = position - first_in_window

    sorted_codes, sorted_times = codes[order], times[order]
    gap = np.full(n, np.nan)
    same_entity = sorted_codes[1:] == sorted_codes[:-1]
    gap[1:] = np.where(same_entity, (sorted_times[1:] - sorted_times[:-1]) / 86400.0, np.nan)
    days_since = np.empty(n)
    days_since[order] = gap
    out["days_since_prev"] = days_since
    return out


def compute_history(stacked: pd.DataFrame) -> pd.DataFrame:
    times = stacked[TIME_COL].to_numpy(dtype="int64")
    columns = {}
    for key in ENTITY_KEYS:
        codes = key_codes(stacked[key])
        missing = codes < 0
        for name, values in entity_history(codes, times).items():
            values = values.astype("float32")
            values[missing] = np.nan
            columns[f"{key}_{name}"] = values
    return pd.DataFrame(columns, index=stacked.index)


def build_stacked(frames: dict) -> pd.DataFrame:
    parts = []
    for name, df in frames.items():
        part = df[["card1", "addr1", "P_emaildomain", "DeviceInfo", "D1", TIME_COL]].copy()
        part["uid"] = make_uid(df)
        part["_split"] = name
        part["_row"] = np.arange(len(df))
        parts.append(part)
    stacked = pd.concat(parts, ignore_index=True)
    return stacked.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)


def add_history_features(frames: dict) -> dict:
    """All splits are stacked in time order; each row only sees earlier rows."""
    stacked = build_stacked(frames)
    history = compute_history(stacked)
    keyed = pd.concat([stacked[["_split", "_row"]], history], axis=1)
    for name, df in frames.items():
        part = keyed[keyed["_split"] == name].set_index("_row").reindex(range(len(df)))
        for col in history.columns:
            df[col] = part[col].to_numpy()
    return frames


def assert_history_is_past_only(frames: dict, n_rows: int = 100_000) -> None:
    """Leakage test: the history of early rows must not change when future rows are added."""
    stacked = build_stacked(frames)
    n_rows = min(n_rows, len(stacked) // 2)
    past_only = compute_history(stacked.iloc[:n_rows])
    with_future = compute_history(stacked.iloc[:2 * n_rows]).iloc[:n_rows]
    pd.testing.assert_frame_equal(past_only, with_future, check_exact=True)
    print(f"OK: history of the first {n_rows:,} rows is identical with and without the future")


# ---- amount residual -------------------------------------------------------
AMOUNT_NUMERIC = [
    "card1", "card2", "addr1", "dist1", "dist2",
    "C1", "C2", "C13", "C14", "D1", "D2", "D15",
    "tx_hour", "tx_dow", "has_identity", "identity_missing_count",
]
AMOUNT_CATEGORICAL = ["ProductCD", "card4", "card6", "M4"]


class AmountResidualModel:
    """Ridge model of log(amount) from context; the residual says how unusual an amount is.

    Fitted on the training split only, then saved so uploads get the same residual.
    """

    def fit(self, train: pd.DataFrame):
        self.numeric_cols_ = [c for c in AMOUNT_NUMERIC if c in train.columns]
        self.categorical_cols_ = [c for c in AMOUNT_CATEGORICAL if c in train.columns]
        self.category_codes_ = {}
        for col in self.categorical_cols_:
            values = pd.unique(train[col].astype("string").fillna("__missing__"))
            self.category_codes_[col] = {value: i for i, value in enumerate(values)}

        X = self._matrix(train)
        self.medians_ = X.median()
        self.model_ = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
        self.model_.fit(X.fillna(self.medians_), train["log_amount"].to_numpy(dtype=np.float32))
        return self

    def _matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        data = {}
        for col in self.numeric_cols_:
            if col in df.columns:
                data[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float32)
            else:
                data[col] = np.full(len(df), np.nan, dtype=np.float32)
        for col in self.categorical_cols_:
            if col in df.columns:
                values = df[col].astype("string").fillna("__missing__")
                data[col] = values.map(self.category_codes_[col]).fillna(-1).to_numpy(dtype=np.float32)
            else:
                data[col] = np.full(len(df), -1.0, dtype=np.float32)
        return pd.DataFrame(data, index=df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        predicted = self.model_.predict(self._matrix(df).fillna(self.medians_)).astype("float32")
        df["amt_residual"] = (df["log_amount"] - predicted).astype("float32")
        df["amt_abs_residual"] = np.abs(df["amt_residual"]).astype("float32")
        return df


# ---- one call for uploaded (raw) data ---------------------------------------
_NUMERIC_NEEDED = ["card1", "addr1", "D1", "TransactionAmt"]


def engineer_features(raw: pd.DataFrame, residual_model: AmountResidualModel | None = None) -> pd.DataFrame:
    """Raw merged transaction+identity rows -> the same engineered columns as training.

    History features are computed inside the uploaded batch (past rows of the batch only);
    a card that has no earlier row in the batch gets 0 counts and missing recency.
    """
    df = raw.copy()
    df.columns = [str(c).replace("-", "_") for c in df.columns]
    df = df.drop(columns=[c for c in engineered_columns() if c in df.columns])

    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce").astype("int64")
    for col in _NUMERIC_NEEDED:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    for col in ("P_emaildomain", "DeviceInfo"):
        if col not in df.columns:
            df[col] = pd.Series([None] * len(df), index=df.index, dtype="object")

    df["has_identity"] = (df["id_01"].notna().astype("int8") if "id_01" in df.columns
                          else pd.Series(0, index=df.index, dtype="int8"))
    add_time_features(df)
    add_amount_features(df)
    add_missing_features(df)
    df = add_history_features({"batch": df})["batch"]
    if residual_model is not None:
        residual_model.transform(df)
    else:
        for col in RESIDUAL_FEATURES:
            df[col] = np.float32(np.nan)
    return df
