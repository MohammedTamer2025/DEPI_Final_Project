"""Train the champion model, calibrate it, and write everything the app and teammates need.

Input : data/cleaned/{train,valid,holdout}_cleaned.csv   (from prepare_clean_data.py)
        models/tuned_best_params.json                     (optional: from the tuning notebook search)

Output (models/):
    preprocessor.joblib, feature_columns.json, train_medians.npy, input_template.csv
    tuned_xgb_undersample.joblib   under-sampled XGBoost (fitted on TRAIN only)
    calibrator.joblib              Platt calibration (fitted on VALIDATION only)
    champion_config.json           thresholds, parameters, validation + holdout numbers
Output (reports/):
    predictions_valid.csv, predictions_holdout.csv   (hand-off files for evaluation / decision work)
    calibration.json
Output (data/demo/):
    demo_2000.csv     2,000 consecutive raw holdout rows, no engineered columns, for the app demo

Run from the repository root (one command):

    python scripts_folder/scripts/machine_learning/train_model.py

The baseline comparison and the hyper-parameter search stay in the ML notebooks.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import cloudpickle
import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src.preprocessing as preprocessing  # noqa: E402
from src.calibration import PlattCalibrator  # noqa: E402
from src.config import (AMOUNT_COL, CALIBRATOR_FILE, DEFAULT_UNDER_RATIO, DEFAULT_XGB_PARAMS,  # noqa: E402
                        DEMO_DIR, FEATURE_COLUMNS_FILE, CHAMPION_CONFIG_FILE, ID_COL, MEDIANS_FILE,
                        MODEL_FILE, MODELS_DIR, N_JOBS, PREPROCESSOR_FILE, RANDOM_STATE,
                        REPORTS_DIR, TARGET, TEMPLATE_FILE, TIME_COL, TUNED_PARAMS_FILE)
from src.features import engineered_columns  # noqa: E402
from src.metrics import compute_metrics, threshold_for_f2  # noqa: E402
from src.preprocessing import (build_preprocessor, fit_medians, get_feature_columns,  # noqa: E402
                               impute_with_medians, make_input_template, read_cleaned, to_matrix)

INT_PARAMS = {"n_estimators", "min_child_weight", "max_depth"}


def load_params() -> tuple[dict, float, str]:
    path = MODELS_DIR / TUNED_PARAMS_FILE
    if path.exists():
        tuned = json.loads(path.read_text(encoding="utf-8"))
        return tuned["xgb_params"], float(tuned["under_ratio"]), f"models/{TUNED_PARAMS_FILE}"
    return DEFAULT_XGB_PARAMS, DEFAULT_UNDER_RATIO, "defaults in src/config.py"


def build_model(params: dict, under_ratio: float) -> ImbPipeline:
    clean = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in params.items()}
    return ImbPipeline([
        ("under", RandomUnderSampler(sampling_strategy=under_ratio, random_state=RANDOM_STATE)),
        ("model", XGBClassifier(tree_method="hist", n_jobs=N_JOBS, random_state=RANDOM_STATE, **clean)),
    ])


def save_predictions(name: str, df: pd.DataFrame, raw_score, proba) -> None:
    out = df[[ID_COL, TIME_COL, AMOUNT_COL, TARGET]].copy()
    out["score_raw"] = raw_score
    out["proba_calibrated"] = proba
    out.to_csv(REPORTS_DIR / f"predictions_{name}.csv", index=False)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    print("== preprocessing (fitted on train only) ==")
    train_df = read_cleaned("train")
    columns = get_feature_columns(train_df)
    prep = build_preprocessor(columns)
    X_train, _ = to_matrix(prep, prep.fit_transform(train_df[columns["features"]]))
    y_train = train_df[TARGET].to_numpy(dtype=np.int8)
    medians = fit_medians(X_train)
    make_input_template(train_df, columns).to_csv(MODELS_DIR / TEMPLATE_FILE, index=False)
    print(f"features: {len(columns['features'])}  matrix: {X_train.shape}")
    del train_df
    gc.collect()

    valid_df = read_cleaned("valid")
    holdout_df = read_cleaned("holdout")
    X_valid, _ = to_matrix(prep, prep.transform(valid_df[columns["features"]]))
    X_holdout, _ = to_matrix(prep, prep.transform(holdout_df[columns["features"]]))
    y_valid = valid_df[TARGET].to_numpy(dtype=np.int8)
    y_holdout = holdout_df[TARGET].to_numpy(dtype=np.int8)

    # Store the custom transformers by value so the app can load the file without this repo's code.
    cloudpickle.register_pickle_by_value(preprocessing)
    with open(MODELS_DIR / PREPROCESSOR_FILE, "wb") as fh:
        cloudpickle.dump(prep, fh)
    np.save(MODELS_DIR / MEDIANS_FILE, medians)
    (MODELS_DIR / FEATURE_COLUMNS_FILE).write_text(json.dumps(columns, indent=2), encoding="utf-8")

    print("== training the champion ==")
    params, under_ratio, source = load_params()
    print("parameters from:", source)
    model = build_model(params, under_ratio)
    t0 = time.perf_counter()
    model.fit(impute_with_medians(X_train, medians), y_train)
    print(f"fit time: {time.perf_counter() - t0:.0f}s")
    joblib.dump(model, MODELS_DIR / MODEL_FILE)

    s_valid = model.predict_proba(impute_with_medians(X_valid, medians))[:, 1]
    s_holdout = model.predict_proba(impute_with_medians(X_holdout, medians))[:, 1]

    print("== calibration (validation only) and threshold ==")
    calibrator = PlattCalibrator().fit(s_valid, y_valid)
    joblib.dump(calibrator, MODELS_DIR / CALIBRATOR_FILE)
    p_valid, p_holdout = calibrator.predict(s_valid), calibrator.predict(s_holdout)

    thr_raw = threshold_for_f2(y_valid, s_valid)             # chosen on validation
    thr_cal = float(calibrator.predict(np.array([thr_raw]))[0])
    m_val_raw, m_val_cal = compute_metrics(y_valid, s_valid, thr_raw), compute_metrics(y_valid, p_valid, thr_cal)
    m_hold_raw, m_hold_cal = compute_metrics(y_holdout, s_holdout, thr_raw), compute_metrics(y_holdout, p_holdout, thr_cal)

    calibration = {
        "method": "Platt scaling on logit(score), fitted on validation",
        "brier_validation": {"raw": m_val_raw["brier"], "calibrated": m_val_cal["brier"]},
        "brier_holdout": {"raw": m_hold_raw["brier"], "calibrated": m_hold_cal["brier"]},
        "mean_score_validation": {"raw": float(s_valid.mean()), "calibrated": float(p_valid.mean()),
                                  "actual_fraud_rate": float(y_valid.mean())},
        "mean_score_holdout": {"raw": float(s_holdout.mean()), "calibrated": float(p_holdout.mean()),
                               "actual_fraud_rate": float(y_holdout.mean())},
        "note": "holdout numbers are for reporting only; nothing was fitted on them",
    }
    (REPORTS_DIR / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    champion_config = {
        "model": "XGBoost + random under-sampling (tuned)",
        "input": "filled (train medians)",
        "xgb_params": params, "under_ratio": under_ratio, "params_source": source,
        "fitted_on": "train split only (first 70% by time)",
        "calibrated": True,
        "threshold_f2_raw": thr_raw, "threshold_f2_calibrated": thr_cal,
        "validation": m_val_cal, "holdout": m_hold_cal,
        "note": "holdout is for reporting; threshold and calibrator were fitted on validation",
    }
    (MODELS_DIR / CHAMPION_CONFIG_FILE).write_text(json.dumps(champion_config, indent=2, default=float), encoding="utf-8")

    print("== hand-off files ==")
    save_predictions("valid", valid_df, s_valid, p_valid)
    save_predictions("holdout", holdout_df, s_holdout, p_holdout)

    raw_cols = [c for c in holdout_df.columns if c not in engineered_columns()]
    holdout_df = holdout_df.sort_values(TIME_COL, kind="mergesort")
    holdout_df[raw_cols].head(2000).to_csv(DEMO_DIR / "demo_2000.csv", index=False)

    print(f"holdout PR-AUC {m_hold_cal['pr_auc']:.4f}  ROC-AUC {m_hold_cal['roc_auc']:.4f}  "
          f"precision {m_hold_cal['precision']:.3f}  recall {m_hold_cal['recall']:.3f}")
    print(f"Brier holdout raw {m_hold_raw['brier']:.4f} -> calibrated {m_hold_cal['brier']:.4f}")
    print("done. artifacts are in", MODELS_DIR)


if __name__ == "__main__":
    main()
