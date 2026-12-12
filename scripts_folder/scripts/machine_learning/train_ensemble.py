"""Train the CatBoost + LightGBM ensemble champion.

Recipe:
    score = w_cat * CatBoost + (1 - w_cat) * LightGBM
    probability = calibrator(score)          # calibrator fitted on validation only

Both base models are fitted on the TRAIN split only (early stopping on
validation), the blend weight is chosen on validation PR-AUC, the calibrator is
fitted on validation, and the holdout is evaluated once at the end.

CatBoost uses Logloss for GPU early stopping (GPU AUC/PR-AUC metrics are not
available); the blend is still selected with validation PR-AUC. LightGBM runs
on CPU. The LightGBM fit API warning is filtered to keep PowerShell log runs
from reporting a false command failure.

Run from the repository root:

    python scripts_folder/scripts/machine_learning/train_ensemble.py

Legacy/reproduction runs (write somewhere else, keep the current artifacts):

    python scripts_folder/scripts/machine_learning/train_ensemble.py \
        --data-dir path/to/old/cleaned --out-dir runs/legacy_cleaned --skip-demo

Input : <data-dir>/{train,valid,holdout}_cleaned.csv
        outputs/ensemble/ensemble_config.json  (feature list + categorical columns)
Output: <out-dir>/models/   ensemble_{lgbm.joblib,catboost.cbm,calibrator.joblib,
                            config.json,categories.json}
        <out-dir>/reports/  predictions_{valid,holdout}.csv, calibration.json,
                            data_manifest.json
        data/demo/demo_2000.csv   (only for the default run, unless --skip-demo)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.calibration import PlattCalibrator  # noqa: E402
from src.config import (  # noqa: E402
    AMOUNT_COL, ENSEMBLE_CALIBRATOR_FILE, ENSEMBLE_CATBOOST_FILE,
    ENSEMBLE_CATEGORIES_FILE, ENSEMBLE_CONFIG_FILE, ENSEMBLE_LGBM_FILE, ID_COL,
    RANDOM_STATE, TARGET, TIME_COL,
)
from src.decision import choose_threshold_by_cost, threshold_for_capacity  # noqa: E402
from src.features import engineered_columns  # noqa: E402
from src.metrics import compute_metrics, threshold_for_f2  # noqa: E402

warnings.filterwarnings(
    "ignore", message=r"The argument 'eval_set' is deprecated.*",
    category=Warning, module=r"lightgbm\.sklearn",
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REF_CONFIG = PROJECT_ROOT / "outputs" / "ensemble" / "ensemble_config.json"
DEMO_DIR = PROJECT_ROOT / "data" / "demo"
SPLITS = ("train", "valid", "holdout")


# --------------------------------------------------
# 1. Helper functions
# --------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "cleaned",
                   help="folder containing {train,valid,holdout}_cleaned.csv")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT,
                   help="root for the written models/ and reports/ folders")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                   help="CatBoost device: auto tries GPU then CPU (default)")
    p.add_argument("--skip-demo", action="store_true",
                   help="do not overwrite data/demo/demo_2000.csv")
    p.add_argument("--demo-rows", type=int, default=2000,
                   help="number of holdout rows for the demo file")
    return p.parse_args()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def gpu_info() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "nvidia-smi returned no rows"
    except Exception as exc:  # pragma: no cover - depends on the machine
        return f"no GPU info ({exc})"


def load_split(data_dir: Path, name: str, usecols) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{name}_cleaned.csv", low_memory=False, usecols=usecols)
    return df.sort_values(TIME_COL, kind="mergesort").reset_index(drop=True)


def prepare(df: pd.DataFrame, features: list[str], cat_cols: list[str]) -> pd.DataFrame:
    X = df.reindex(columns=features).copy()
    for col in cat_cols:
        if col in X:
            X[col] = X[col].astype("string").fillna("__missing__").astype(str)
    for col in features:
        if col not in cat_cols:
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float32")
    return X


def lgb_matrix(X: pd.DataFrame, cat_cols: list[str], categories: dict) -> pd.DataFrame:
    X = X.copy()
    for col in cat_cols:
        if col in X:
            known = X[col].isin(categories[col])
            X[col] = pd.Categorical(X[col].where(known), categories=categories[col])
    return X


def fit_catboost(X_tr, y_tr, X_va, y_va, cat_cols, device: str):
    params = dict(iterations=3000, learning_rate=0.03, depth=7, l2_leaf_reg=8.0,
                  loss_function="Logloss", eval_metric="Logloss", random_seed=RANDOM_STATE,
                  early_stopping_rounds=150, use_best_model=True, verbose=200,
                  allow_writing_files=False)
    tasks = {"auto": ("GPU", "CPU"), "gpu": ("GPU",), "cpu": ("CPU",)}[device]
    last_error = None
    for task in tasks:
        try:
            cb = CatBoostClassifier(task_type=task, **params)
            cb.fit(Pool(X_tr, y_tr, cat_features=cat_cols),
                   eval_set=Pool(X_va, y_va, cat_features=cat_cols))
            print(f"CatBoost fitted on {task}: best_iteration={cb.get_best_iteration()}")
            return cb
        except Exception as exc:  # GPU unavailable / driver mismatch -> next option
            last_error = exc
            print(f"CatBoost {task} failed: {str(exc)[:200]}")
    raise RuntimeError("CatBoost training failed on every requested device") from last_error


def fit_lightgbm(X_tr, y_tr, X_va, y_va, cat_cols):
    model = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63,
                               colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
                               reg_alpha=1.0, reg_lambda=5.0, random_state=RANDOM_STATE,
                               n_jobs=-1, verbose=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)],
              categorical_feature=cat_cols)
    print(f"LightGBM fitted: best_iteration={model.best_iteration_}")
    return model


def blend(p_cat, p_lgb, w_cat: float) -> np.ndarray:
    return w_cat * np.asarray(p_cat) + (1.0 - w_cat) * np.asarray(p_lgb)


def build_manifest(data_dir: Path, frames: dict[str, pd.DataFrame]) -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"

    def portable(path: Path) -> str:
        try:
            return path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return path.as_posix()

    splits = {}
    for name in SPLITS:
        path = data_dir / f"{name}_cleaned.csv"
        df = frames[name]
        n_columns = int(len(pd.read_csv(path, nrows=0).columns))
        splits[name] = {
            "file": portable(path),
            "rows": int(len(df)),
            "columns": n_columns,
            "fraud_count": int(df[TARGET].sum()),
            "fraud_rate": float(df[TARGET].mean()),
            "dt_min": int(df[TIME_COL].min()),
            "dt_max": int(df[TIME_COL].max()),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        }
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "data_dir": portable(data_dir),
        "splits": splits,
        "note": "hashes identify the exact cleaned files used for these artifacts",
    }


def main() -> None:
    # --------------------------------------------------
    # 2. Paths and run options
    # --------------------------------------------------
    args = parse_args()
    t0 = time.perf_counter()
    data_dir = args.data_dir.resolve()
    out_dir = args.out_dir.resolve()
    models_dir = out_dir / "models"
    reports_dir = out_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"data dir : {data_dir}")
    print(f"out dir  : {out_dir}")
    print(f"GPU      : {gpu_info()}")

    # --------------------------------------------------
    # 3. Load model recipe and cleaned splits
    # --------------------------------------------------
    ref = json.loads(REF_CONFIG.read_text(encoding="utf-8"))
    features, cat_cols = ref["features"], ref["cat_cols"]
    cat_cols = [c for c in cat_cols if c in features]
    usecols = sorted(set(features + [TARGET, ID_COL, TIME_COL, AMOUNT_COL]))
    print(f"features={len(features)} categorical={len(cat_cols)}")

    print("== loading cleaned splits ==")
    frames = {name: load_split(data_dir, name, usecols) for name in SPLITS}
    train_df, valid_df, holdout_df = frames["train"], frames["valid"], frames["holdout"]

    # --------------------------------------------------
    # 4. Prepare model features
    # --------------------------------------------------
    X_train = prepare(train_df, features, cat_cols)
    X_valid = prepare(valid_df, features, cat_cols)
    X_holdout = prepare(holdout_df, features, cat_cols)
    y_train = train_df[TARGET].to_numpy(dtype=np.int8)
    y_valid = valid_df[TARGET].to_numpy(dtype=np.int8)
    y_holdout = holdout_df[TARGET].to_numpy(dtype=np.int8)
    print(f"train={X_train.shape} valid={X_valid.shape} holdout={X_holdout.shape}")

    categories = {
        col: sorted(pd.concat([X_train[col], X_valid[col]], ignore_index=True).unique().tolist())
        for col in cat_cols
    }
    Xtr_l = lgb_matrix(X_train, cat_cols, categories)
    Xva_l = lgb_matrix(X_valid, cat_cols, categories)

    # --------------------------------------------------
    # 5. Fit base models on train; use validation for early stopping
    # --------------------------------------------------
    print("== fitting base models on train only ==")
    cb = fit_catboost(X_train, y_train, X_valid, y_valid, cat_cols, args.device)
    lgbm = fit_lightgbm(Xtr_l, y_train, Xva_l, y_valid, cat_cols)

    p_cat_valid = cb.predict_proba(Pool(X_valid, cat_features=cat_cols))[:, 1]
    p_lgb_valid = lgbm.predict_proba(Xva_l)[:, 1]
    print(f"base valid PR-AUC: cat={average_precision_score(y_valid, p_cat_valid):.5f} "
          f"lgb={average_precision_score(y_valid, p_lgb_valid):.5f}")

    # --------------------------------------------------
    # 6. Select blend weight and calibrate on validation only
    # --------------------------------------------------
    w_cat, best_ap = 0.5, -1.0
    for w in np.linspace(0, 1, 21):
        ap = average_precision_score(y_valid, blend(p_cat_valid, p_lgb_valid, float(w)))
        if ap > best_ap:
            w_cat, best_ap = round(float(w), 2), ap
    p_valid_raw = blend(p_cat_valid, p_lgb_valid, w_cat)
    print(f"blend weights: cat={w_cat:.2f} lgb={1 - w_cat:.2f} | valid PR-AUC={best_ap:.5f} "
          f"ROC-AUC={roc_auc_score(y_valid, p_valid_raw):.5f}")

    print("== calibration (validation only) ==")
    fit_idx, check_idx = train_test_split(np.arange(len(y_valid)), test_size=0.5,
                                          random_state=RANDOM_STATE, stratify=y_valid)
    platt = PlattCalibrator().fit(p_valid_raw[fit_idx], y_valid[fit_idx])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_valid_raw[fit_idx], y_valid[fit_idx])
    b_platt = brier_score_loss(y_valid[check_idx], platt.predict(p_valid_raw[check_idx]))
    b_iso = brier_score_loss(y_valid[check_idx], iso.predict(p_valid_raw[check_idx]))
    method = "platt" if b_platt <= b_iso else "isotonic"
    if method == "platt":
        calibrator = PlattCalibrator().fit(p_valid_raw, y_valid)
    else:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(p_valid_raw, y_valid)
    p_valid = calibrator.predict(p_valid_raw)
    print(f"calibration: platt={b_platt:.5f} isotonic={b_iso:.5f} -> {method}")

    # --------------------------------------------------
    # 7. Score holdout once and choose thresholds on validation
    # --------------------------------------------------
    print("== holdout (once, nothing fitted on it) ==")
    p_cat_hold = cb.predict_proba(Pool(X_holdout, cat_features=cat_cols))[:, 1]
    p_lgb_hold = lgbm.predict_proba(lgb_matrix(X_holdout, cat_cols, categories))[:, 1]
    p_holdout_raw = blend(p_cat_hold, p_lgb_hold, w_cat)
    p_holdout = calibrator.predict(p_holdout_raw)

    amount_valid = valid_df[AMOUNT_COL].to_numpy(dtype=float)
    thr_cost, _ = choose_threshold_by_cost(y_valid, p_valid, amount=amount_valid)
    thr_cap = threshold_for_capacity(p_valid, 0.01)
    thr_f2 = threshold_for_f2(y_valid, p_valid)

    # --------------------------------------------------
    # 8. Record metrics, model settings and data manifest
    # --------------------------------------------------
    manifest = build_manifest(data_dir, frames)
    config = {
        "model": "CatBoost + LightGBM ensemble (weighted average, raw categorical features)",
        "weights": {"catboost": w_cat, "lightgbm": round(1.0 - w_cat, 2)},
        "fitted_on": "train split only; early stopping on validation",
        "params": {
            "catboost": {"iterations": 3000, "learning_rate": 0.03, "depth": 7, "l2_leaf_reg": 8.0,
                         "device": cb.get_param("task_type") or "CPU",
                         "device_requested": args.device,
                         "gpu_info": gpu_info(),
                         "best_iteration": int(cb.get_best_iteration())},
            "lightgbm": {"n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 63,
                         "best_iteration": int(lgbm.best_iteration_ or 0)},
        },
        "calibration": {"method": method,
                        "brier_second_half_valid": {"platt": float(b_platt), "isotonic": float(b_iso)},
                        "fitted_on": "validation only"},
        "thresholds": {"min_cost": float(thr_cost), "capacity_1pct": float(thr_cap), "f2": float(thr_f2)},
        "validation": {
            "min_cost": compute_metrics(y_valid, p_valid, thr_cost),
            "capacity_1pct": compute_metrics(y_valid, p_valid, thr_cap),
            "f2": compute_metrics(y_valid, p_valid, thr_f2),
        },
        "holdout": {
            "min_cost": compute_metrics(y_holdout, p_holdout, thr_cost),
            "capacity_1pct": compute_metrics(y_holdout, p_holdout, thr_cap),
            "f2": compute_metrics(y_holdout, p_holdout, thr_f2),
        },
        "features": features, "cat_cols": cat_cols,
        "data_manifest": manifest,
        "note": "holdout reported once; calibration and thresholds fitted on validation only",
    }

    # --------------------------------------------------
    # 9. Save model and evaluation artifacts
    # --------------------------------------------------
    print("== saving artifacts ==")
    joblib.dump(lgbm, models_dir / ENSEMBLE_LGBM_FILE)
    cb.save_model(str(models_dir / ENSEMBLE_CATBOOST_FILE))
    joblib.dump(calibrator, models_dir / ENSEMBLE_CALIBRATOR_FILE)
    (models_dir / ENSEMBLE_CATEGORIES_FILE).write_text(
        json.dumps(categories, indent=2), encoding="utf-8")
    (models_dir / ENSEMBLE_CONFIG_FILE).write_text(
        json.dumps(config, indent=2, default=float), encoding="utf-8")
    (reports_dir / "data_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    for split, df, raw, cal in [("valid", valid_df, p_valid_raw, p_valid),
                                ("holdout", holdout_df, p_holdout_raw, p_holdout)]:
        out = df[[ID_COL, TIME_COL, AMOUNT_COL, TARGET]].copy()
        out["score_raw"] = raw
        out["proba_calibrated"] = cal
        out.to_csv(reports_dir / f"predictions_{split}.csv", index=False)

    calibration = {
        "method": method,
        "brier_validation": {"raw": float(brier_score_loss(y_valid, p_valid_raw)),
                             "calibrated": float(brier_score_loss(y_valid, p_valid))},
        "brier_holdout": {"raw": float(brier_score_loss(y_holdout, p_holdout_raw)),
                          "calibrated": float(brier_score_loss(y_holdout, p_holdout))},
        "note": "holdout numbers are for reporting only; nothing was fitted on them",
    }
    (reports_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    # --------------------------------------------------
    # 10. Save dashboard demo slice and print run summary
    # --------------------------------------------------
    if out_dir == PROJECT_ROOT and not args.skip_demo:
        DEMO_DIR.mkdir(parents=True, exist_ok=True)
        raw_cols = set(engineered_columns())
        demo = pd.read_csv(data_dir / "holdout_cleaned.csv", low_memory=False,
                           usecols=lambda c: c not in raw_cols)
        demo.sort_values(TIME_COL, kind="mergesort").head(args.demo_rows).to_csv(
            DEMO_DIR / "demo_2000.csv", index=False)
        print(f"demo: {DEMO_DIR / 'demo_2000.csv'} ({args.demo_rows} rows)")

    h = config["holdout"]["min_cost"]
    print(f"FINAL holdout PR-AUC={h['pr_auc']:.4f} ROC-AUC={h['roc_auc']:.4f} "
          f"precision={h['precision']:.3f} recall={h['recall']:.3f} (min-cost threshold)")
    print(f"capacity threshold={thr_cap:.4f} -> holdout {config['holdout']['capacity_1pct']}")
    print(f"done in {time.perf_counter() - t0:.0f}s. artifacts in {out_dir}")


if __name__ == "__main__":
    main()
