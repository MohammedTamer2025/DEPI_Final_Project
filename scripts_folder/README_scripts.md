# Scripts and shared code (`scripts_folder`)

This folder is the script mirror of the project pipeline. The tutorial notebooks are in `Notebooks/` and do not import this code.

Run every command from the **repository root** (the folder that contains `data/`, `Notebooks/` and `scripts_folder/`):

```bash
pip install -r requirements.txt
python scripts_folder/scripts/data_analysis/prepare_clean_data.py
python scripts_folder/scripts/machine_learning/train_ensemble.py
python scripts_folder/scripts/machine_learning/evaluate_model.py
python scripts_folder/tests/smoke_test.py
```

`src/config.py` finds the repository root by itself, so `data/`, `models/` and `reports/` are always the ones in the repository root, wherever you start the command from.

## What each script does

| Script | Input | Main outputs |
|---|---|---|
| `scripts/data_analysis/prepare_clean_data.py` | `data/raw/*.csv` | `data/cleaned/{train,valid,holdout,test}_cleaned.csv`, `models/amount_residual.joblib`, `reports/missing_summary.csv`, `reports/data_audit.json` |
| `scripts/machine_learning/train_model.py` | cleaned CSVs, `models/tuned_best_params.json` (optional) | legacy single XGBoost: `tuned_xgb_undersample.joblib`, `calibrator.joblib`, `champion_config.json`; predictions and demo CSV |
| `scripts/machine_learning/train_ensemble.py` | cleaned CSVs, `outputs/ensemble/ensemble_config.json` | **champion**: `models/ensemble_lgbm.joblib`, `ensemble_catboost.cbm`, `ensemble_calibrator.joblib`, `ensemble_config.json`, `ensemble_categories.json`; `reports/predictions_{valid,holdout}.csv`, `reports/calibration.json`, `reports/data_manifest.json`; `data/demo/demo_2000.csv` |
| `scripts/machine_learning/evaluate_model.py` | the prediction CSVs above | `reports/metrics_table.csv`, `reports/figures/{pr_curve,roc_curve,reliability}_holdout.png`, `reports/error_analysis_{fp,fn}.csv` |
| `tests/smoke_test.py` | the artifacts above | pass or fail for each contract function |
| `tests/test_decision_metrics.py` | synthetic arrays | unit tests for `compute_metrics` and the M4 decision helpers |

## The functions teammates call (`src/`)

| Function | File | Owner |
|---|---|---|
| `load_processed()` -> X, y, splits | `src/data.py` | done |
| `validate_schema(raw_df)` -> (ok, report) | `src/data.py` | done |
| `predict_proba(raw_df)` -> array (preprocessing/calibration inside; ensemble when its artifacts exist) | `src/model.py`, `src/ensemble.py` | done |
| `compute_metrics(y_true, proba, threshold)` -> dict | `src/metrics.py` | done |
| `explain(raw_df, row_ids, top_k=10)` -> DataFrame (ensemble SHAP or XGBoost fallback) | `src/explain.py` | done |
| `decide(proba, threshold, cost_cfg)` -> DataFrame | `src/decision.py` | done |
| `threshold_sweep(y_true, proba, cost_cfg)` -> DataFrame | `src/decision.py` | done |
| `threshold_for_capacity`, `choose_threshold_by_cost`, `review_queue` | `src/decision.py` | M4 |

Other files: `src/config.py` (paths and constants), `src/features.py` (feature engineering), `src/preprocessing.py` (encoders and medians), `src/calibration.py` (Platt scaling), `src/ensemble.py` (CatBoost + LightGBM champion).

## Notes

- `train_ensemble.py` is the champion trainer. It fits CatBoost and LightGBM on train only (early stopping on validation), chooses the blend weight on validation PR-AUC, then calibrates on validation only. The holdout is reported once.
- Reproducing a different cleaned build without overwriting the champion:
  `train_ensemble.py --data-dir other/cleaned --out-dir runs/legacy_cleaned --skip-demo`,
  then `evaluate_model.py --run-dir runs/legacy_cleaned --data-dir other/cleaned`.
  `--device auto|gpu|cpu` controls the CatBoost device (`auto` tries GPU then CPU and
  logs why it fell back). Each run writes `reports/data_manifest.json` with row counts,
  fraud counts, time ranges, file sizes and SHA-256 hashes of the cleaned inputs.
- `train_model.py` is the earlier single-XGBoost path with tuned parameters; it still works as a fallback and writes `champion_config.json`.
- The model is fitted on the train split only. The calibrator and the thresholds are fitted on validation only. The holdout is for reporting.
- Cost values are assumptions (`cost_assumptions.md`): missed fraud = transaction amount, review = 5, default capacity = 1%.
- For an uploaded file, history features are computed inside the uploaded batch, so scores differ slightly from the training-time scores.
- Check that the first run on the real data gives a holdout PR-AUC near the reported value in `evaluation_report.md`.
