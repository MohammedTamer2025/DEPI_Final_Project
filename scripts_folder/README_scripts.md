# Scripts and shared code (`scripts_folder`)

This folder is the script mirror of the project pipeline. The tutorial notebooks are in `Notebooks/` and do not import this code.

Run every command from the **repository root** (the folder that contains `data/`, `Notebooks/` and `scripts_folder/`):

```bash
pip install -r requirements.txt
python scripts_folder/scripts/data_analysis/prepare_clean_data.py
python scripts_folder/scripts/machine_learning/train_model.py
python scripts_folder/tests/smoke_test.py
```

`src/config.py` finds the repository root by itself, so `data/`, `models/` and `reports/` are always the ones in the repository root, wherever you start the command from.

## What each script does

| Script | Input | Main outputs |
|---|---|---|
| `scripts/data_analysis/prepare_clean_data.py` | `data/raw/*.csv` | `data/cleaned/{train,valid,holdout,test}_cleaned.csv`, `models/amount_residual.joblib`, `reports/missing_summary.csv`, `reports/data_audit.json` |
| `scripts/machine_learning/train_model.py` | cleaned CSVs, `models/tuned_best_params.json` (optional) | `models/preprocessor.joblib`, `feature_columns.json`, `train_medians.npy`, `input_template.csv`, `tuned_xgb_undersample.joblib`, `calibrator.joblib`, `champion_config.json`; `reports/predictions_valid.csv`, `reports/predictions_holdout.csv`, `reports/calibration.json`; `data/demo/demo_2000.csv` |
| `tests/smoke_test.py` | the files above | pass or fail for each contract function |

## The functions teammates call (`src/`)

| Function | File | Owner |
|---|---|---|
| `load_processed()` -> X, y, splits | `src/data.py` | done |
| `validate_schema(raw_df)` -> (ok, report) | `src/data.py` | done |
| `predict_proba(raw_df)` -> array (preprocessing and calibration inside) | `src/model.py` | M2 verifies and extends |
| `compute_metrics(y_true, proba, threshold)` -> dict | `src/metrics.py` | M3 verifies and extends |
| `explain(raw_df, row_ids, top_k=10)` -> DataFrame | `src/explain.py` | M3 (reference version) |
| `decide(proba, threshold, cost_cfg)` -> DataFrame | `src/decision.py` | M4 (reference version) |
| `threshold_sweep(y_true, proba, cost_cfg)` -> DataFrame | `src/decision.py` | M4 (reference version) |

Other files: `src/config.py` (paths and constants), `src/features.py` (feature engineering), `src/preprocessing.py` (encoders and medians), `src/calibration.py` (Platt scaling).

## Notes

- `train_model.py` reads the tuned parameters from `models/tuned_best_params.json` when present, otherwise from `DEFAULT_XGB_PARAMS` in `src/config.py`. The baseline comparison and the parameter search live in `Notebooks/machine_learning/02_baselines_updated.ipynb`.
- The model is fitted on the train split only. The calibrator and the threshold are fitted on validation only. The holdout is for reporting.
- `train_model.py` writes `champion_config.json`. It never touches a `final_config.json` written by the drift and final-evaluation notebooks.
- For an uploaded file, history features are computed inside the uploaded batch, so scores differ slightly from the training-time scores.
- Check that the first run on the real data gives a tuned holdout PR-AUC near 0.50 (the notebook value is 0.505).
