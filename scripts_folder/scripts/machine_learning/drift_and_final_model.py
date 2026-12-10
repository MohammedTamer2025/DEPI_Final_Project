"""M2: drift analysis + final drift-pruned model.

Steps
-----
1. Adversarial validation inside TRAIN: a classifier tries to tell early rows
   from late rows. Its AUC measures drift; its gain importances rank the
   drifting (encoded) features.
2. Drop-k experiment: retrain the champion recipe without the top-k drifting
   features and score it on VALIDATION and on a forward-chaining block
   (last 20% of train, trained on the first 80%). Choose k on validation.
3. Final model: refit without the drifting columns, compare Platt vs isotonic
   calibration (fit on first half of validation, Brier on second half, then
   refit the winner on all of validation), choose thresholds on validation,
   report the holdout once. Overwrites reports/predictions_{valid,holdout}.csv
   (champion copies are backed up as predictions_*_champion.csv).

Outputs (models/): final_xgb_undersample.joblib, final_feature_mask.json,
    final_calibrator.joblib, final_config.json
Outputs (reports/): drift_adversarial_importance.csv, drift_dropk_results.csv,
    drift_summary.json, predictions_{valid,holdout}.csv

Run from the repository root (after train_model.py):

    python scripts_folder/scripts/machine_learning/drift_and_final_model.py
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.calibration import PlattCalibrator  # noqa: E402
from src.config import (AMOUNT_COL, CHAMPION_CONFIG_FILE, DEFAULT_UNDER_RATIO,  # noqa: E402
                        DEFAULT_XGB_PARAMS, FINAL_CALIBRATOR_FILE, FINAL_CONFIG_FILE,
                        FINAL_MASK_FILE, FINAL_MODEL_FILE, ID_COL, MODELS_DIR,
                        N_JOBS, RANDOM_STATE, REPORTS_DIR, TARGET, TIME_COL)
from src.decision import choose_threshold_by_cost, threshold_for_capacity  # noqa: E402
from src.metrics import compute_metrics, threshold_for_f2  # noqa: E402
from src.model import FraudModel  # noqa: E402

INT_PARAMS = {"n_estimators", "min_child_weight", "max_depth"}
DROP_KS = [0, 5, 10, 20, 40]


def original_column(encoded: str) -> str:
    return encoded[:-5] if encoded.endswith("_freq") else encoded


def build_pipe(params: dict, under_ratio: float) -> ImbPipeline:
    clean = {k: (int(v) if k in INT_PARAMS else float(v)) for k, v in params.items()}
    return ImbPipeline([
        ("under", RandomUnderSampler(sampling_strategy=under_ratio, random_state=RANDOM_STATE)),
        ("model", XGBClassifier(tree_method="hist", n_jobs=N_JOBS, random_state=RANDOM_STATE, **clean)),
    ])


def pr_auc(y, p) -> float:
    return float(average_precision_score(y, p))


def main() -> None:
    t_start = time.perf_counter()
    model = FraudModel()  # champion artifacts + preprocessor
    names = list(model.feature_names)
    print(f"encoded features: {len(names)}")

    # ---- matrices (filled with train medians, same as champion) ----
    print("== building matrices ==")
    frames = {}
    for split, name in [("train", "train"), ("valid", "valid"), ("holdout", "holdout")]:
        from src.preprocessing import read_cleaned
        df = read_cleaned(name)
        X = model.build_matrix(df, filled=True)
        frames[split] = (df, X)
        print(f"{split}: {X.shape}")

    train_df, X_train = frames["train"]
    valid_df, X_valid = frames["valid"]
    holdout_df, X_holdout = frames["holdout"]
    y_train = train_df[TARGET].to_numpy()
    y_valid = valid_df[TARGET].to_numpy()
    y_holdout = holdout_df[TARGET].to_numpy()

    # ---- 1) adversarial validation: early vs late rows inside train ----
    print("== adversarial validation (early vs late in train) ==")
    n = len(X_train)
    period = (np.arange(n) >= n // 2).astype(int)
    rng = np.random.RandomState(RANDOM_STATE)
    idx = rng.permutation(n)
    cut = int(0.8 * n)
    tr_idx, te_idx = idx[:cut], idx[cut:]
    adv = XGBClassifier(tree_method="hist", n_estimators=150, max_depth=6, learning_rate=0.1,
                        subsample=0.9, colsample_bytree=0.7, n_jobs=N_JOBS, random_state=RANDOM_STATE)
    adv.fit(X_train[tr_idx], period[tr_idx])
    adv_pred = adv.predict_proba(X_train[te_idx])[:, 1]
    adv_auc = float(roc_auc_score(period[te_idx], adv_pred))
    print(f"adversarial AUC (0.5 = no drift): {adv_auc:.4f}")

    gain = adv.get_booster().get_score(importance_type="gain")
    imp_rows = []
    for key, val in gain.items():
        j = int(key[1:])
        imp_rows.append({"encoded_index": j, "feature_encoded": names[j],
                         "original_column": original_column(names[j]), "gain": float(val)})
    imp = pd.DataFrame(imp_rows).sort_values("gain", ascending=False).reset_index(drop=True)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    imp.to_csv(REPORTS_DIR / "drift_adversarial_importance.csv", index=False)
    drift_order = imp["encoded_index"].to_numpy()
    print("top drifting features:")
    print(imp.head(15)[["feature_encoded", "gain_share"]].to_string(index=False))

    # ---- champion params ----
    params, under_ratio = dict(DEFAULT_XGB_PARAMS), DEFAULT_UNDER_RATIO
    champ_path = MODELS_DIR / CHAMPION_CONFIG_FILE
    if champ_path.exists():
        champ = json.loads(champ_path.read_text(encoding="utf-8"))
        params, under_ratio = champ["xgb_params"], float(champ["under_ratio"])

    # ---- 2) drop-k experiment (validation + forward block) ----
    print("== drop-k experiment ==")
    fwd_cut = int(0.8 * n)
    X_tr_sub, y_tr_sub = X_train[:fwd_cut], y_train[:fwd_cut]
    X_fw, y_fw = X_train[fwd_cut:], y_train[fwd_cut:]
    results = []
    for k in DROP_KS:
        drop = set(drift_order[:k].tolist())
        kept = np.array([j for j in range(len(names)) if j not in drop])
        pipe = build_pipe(params, under_ratio)
        pipe.fit(X_train[:, kept], y_train)
        pv = pipe.predict_proba(X_valid[:, kept])[:, 1]
        pipe_fw = build_pipe(params, under_ratio)
        pipe_fw.fit(X_tr_sub[:, kept], y_tr_sub)
        pf = pipe_fw.predict_proba(X_fw[:, kept])[:, 1]
        row = {"k": k, "valid_pr_auc": pr_auc(y_valid, pv), "forward_pr_auc": pr_auc(y_fw, pf)}
        results.append(row)
        print(f"k={k:>2}: valid PR-AUC={row['valid_pr_auc']:.4f}  forward PR-AUC={row['forward_pr_auc']:.4f}")
        del pipe, pipe_fw
        gc.collect()
    res = pd.DataFrame(results)
    res.to_csv(REPORTS_DIR / "drift_dropk_results.csv", index=False)

    best_valid = res["valid_pr_auc"].max()
    chosen_k = int(res.loc[res["valid_pr_auc"] >= best_valid - 0.001, "k"].min())
    print(f"chosen k={chosen_k} (smallest k within 0.001 of best validation PR-AUC {best_valid:.4f})")
    drop_idx = drift_order[:chosen_k]
    kept_idx = np.array([j for j in range(len(names)) if j not in set(drop_idx.tolist())])

    # ---- 3) final model ----
    print("== training final model ==")
    final_pipe = build_pipe(params, under_ratio)
    final_pipe.fit(X_train[:, kept_idx], y_train)
    s_valid = final_pipe.predict_proba(X_valid[:, kept_idx])[:, 1]
    s_holdout = final_pipe.predict_proba(X_holdout[:, kept_idx])[:, 1]

    # calibration comparison: fit on first half of validation, Brier on second half
    half = len(s_valid) // 2
    platt = PlattCalibrator().fit(s_valid[:half], y_valid[:half])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(s_valid[:half], y_valid[:half])
    b_platt = float(brier_score_loss(y_valid[half:], platt.predict(s_valid[half:])))
    b_iso = float(brier_score_loss(y_valid[half:], iso.predict(s_valid[half:])))
    method = "platt" if b_platt <= b_iso else "isotonic"
    print(f"calibration (2nd half of validation) Brier: platt={b_platt:.5f} isotonic={b_iso:.5f} -> {method}")
    if method == "platt":
        calibrator = PlattCalibrator().fit(s_valid, y_valid)
    else:
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(s_valid, y_valid)
    p_valid = calibrator.predict(s_valid)
    p_holdout = calibrator.predict(s_holdout)

    # thresholds on validation (calibrated scale)
    thr_cost, _ = choose_threshold_by_cost(y_valid, p_valid, amount=valid_df[AMOUNT_COL].to_numpy(dtype=float))
    thr_cap = threshold_for_capacity(p_valid, 0.01)
    thr_f2_raw = threshold_for_f2(y_valid, s_valid)
    thr_f2 = float(calibrator.predict(np.array([thr_f2_raw]))[0])

    def report(y, p):
        return {
            "min_cost": compute_metrics(y, p, thr_cost),
            "capacity_1pct": compute_metrics(y, p, thr_cap),
            "f2": compute_metrics(y, p, thr_f2),
        }

    final_config = {
        "model": "XGBoost + random under-sampling (tuned params), drift-pruned",
        "chosen_k": chosen_k,
        "dropped_features_encoded": [names[j] for j in drop_idx],
        "dropped_original_columns": [original_column(names[j]) for j in drop_idx],
        "xgb_params": params, "under_ratio": under_ratio,
        "fitted_on": "train split only (first 70% by time)",
        "calibration": {"method": method, "brier_second_half_valid": {"platt": b_platt, "isotonic": b_iso},
                        "fitted_on": "validation only"},
        "thresholds_from_validation": {"min_cost": float(thr_cost), "capacity_1pct": float(thr_cap),
                                       "f2_raw": float(thr_f2_raw), "f2_calibrated": thr_f2},
        "validation": report(y_valid, p_valid),
        "holdout": report(y_holdout, p_holdout),
        "holdout_raw_brier": float(brier_score_loss(y_holdout, np.clip(s_holdout, 0, 1))),
        "note": "holdout reported once for the final model; nothing fitted on it",
    }
    joblib.dump(final_pipe, MODELS_DIR / FINAL_MODEL_FILE)
    joblib.dump(calibrator, MODELS_DIR / FINAL_CALIBRATOR_FILE)
    (MODELS_DIR / FINAL_MASK_FILE).write_text(json.dumps({
        "kept_indices": kept_idx.tolist(),
        "kept_features": [names[j] for j in kept_idx],
        "dropped_indices": drop_idx.tolist(),
        "chosen_k": chosen_k,
    }, indent=2), encoding="utf-8")
    (MODELS_DIR / FINAL_CONFIG_FILE).write_text(json.dumps(final_config, indent=2, default=float), encoding="utf-8")

    # predictions hand-off files (back up champion copies on first run)
    for split, df, raw, cal in [("valid", valid_df, s_valid, p_valid), ("holdout", holdout_df, s_holdout, p_holdout)]:
        target_path = REPORTS_DIR / f"predictions_{split}.csv"
        backup = REPORTS_DIR / f"predictions_{split}_champion.csv"
        if target_path.exists() and not backup.exists():
            shutil.copy(target_path, backup)
        out = df[[ID_COL, TIME_COL, AMOUNT_COL, TARGET]].copy()
        out["score_raw"] = raw
        out["proba_calibrated"] = cal
        out.to_csv(target_path, index=False)

    drift_summary = {
        "adversarial_auc": adv_auc,
        "top_drifting_features": imp.head(20)["feature_encoded"].tolist(),
        "dropk_results": results,
        "chosen_k": chosen_k,
        "final_holdout_pr_auc_calibrated": final_config["holdout"]["min_cost"]["pr_auc"],
        "champion_holdout_pr_auc_reference": 0.5030,
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
    }
    (REPORTS_DIR / "drift_summary.json").write_text(json.dumps(drift_summary, indent=2, default=float), encoding="utf-8")

    h = final_config["holdout"]["min_cost"]
    print(f"FINAL holdout PR-AUC={h['pr_auc']:.4f} ROC-AUC={h['roc_auc']:.4f} "
          f"precision={h['precision']:.3f} recall={h['recall']:.3f} (at min-cost threshold)")
    print(f"capacity threshold={thr_cap:.4f} -> holdout {final_config['holdout']['capacity_1pct']}")
    print("done. final artifacts in", MODELS_DIR)


if __name__ == "__main__":
    main()
