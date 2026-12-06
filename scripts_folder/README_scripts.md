# Scripts and shared code (`scripts_folder`)

This folder is the standalone/script mirror of the project pipeline (separate from the tutorial notebooks in `notebooks/`).

Run commands from the **project root** (`Fraud_Detection_Project/`), in this order:

```bash
pip install -r requirements.txt
python scripts_folder/scripts/data_analysis/prepare_clean_data.py
python scripts_folder/scripts/machine_learning/train_model.py
python scripts_folder/tests/smoke_test.py
```

## What each script does

| Script | Input | Main outputs |
|---|---|---|
| `scripts_folder/scripts/data_analysis/prepare_clean_data.py` | `data/raw/*.csv` | `data/cleaned/{train,valid,holdout,test}_cleaned.csv`, `models/amount_residual.joblib`, `reports/missing_summary.csv`, `reports/data_audit.json` |
| `scripts_folder/scripts/machine_learning/train_model.py` | cleaned CSVs + saved tuned params (optional) | preprocessor/model/calibrator/config artifacts in `models/`, prediction CSVs and calibration report in `reports/`, demo CSV in `data/demo/` |
| `scripts_folder/tests/smoke_test.py` | project artifacts/code contracts | pass/fail smoke validation of the main pipeline pieces |

## `src/` package (shared code)

| File | Purpose |
|---|---|
| `src/config.py` | paths and constants |
| `src/features.py` | feature engineering (time/amount/missing/history/residual) |
| `src/preprocessing.py` | feature-column selection, encoders/preprocessor, medians/template helpers |
| `src/data.py` | raw loading/merge and schema helpers |
| `src/model.py` | scoring helper (`predict_proba`) |
| `src/metrics.py` | metrics and threshold helpers |
| `src/calibration.py` | Platt calibration |
| `src/decision.py` | decision/threshold sweep helpers |
| `src/explain.py` | explanation helper (SHAP/XGBoost-based) |

## Notes

- `train_model.py` reads tuned params from `models/tuned_best_params.json` when present; otherwise it falls back to defaults in `src/config.py`.
- Fit on train only; calibrate/choose thresholds on validation only; report holdout once.
- For uploaded/demo scoring, history features are computed within the provided batch (so scores may differ slightly from training-time history).
