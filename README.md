# Fraud Detection Project (IEEE-CIS)

Binary fraud classifier for card transactions (IEEE-CIS Kaggle data), built for the DEPI Data Science & AI track. The training data has 590,540 transactions, of which 20,663 are fraud (3.50%). The real test set is a **later period** with no labels, so model selection uses a **chronological** validation split (never a random shuffle).

The project is **CSV-only** and notebook-first:

- `data/raw/` holds the four original Kaggle CSV files (not committed).
- `data/cleaned/` holds the cleaned, feature-engineered CSVs (`train/valid/holdout/test`), rebuilt by the code.
- `Notebooks/` are self-contained tutorials. They do **not** import the project scripts.
- `scripts_folder/` is a scriptable mirror of the same pipeline (`src/` package, two scripts, a smoke test).

## Status and team

| Part | Status |
|---|---|
| Data loading, EDA, cleaning, feature engineering (`Notebooks/data_analysis/`) | Finished |
| Preprocessing, baselines, stratified CV, SMOTE comparison, tuning (`Notebooks/machine_learning/`) | Finished |
| `scripts_folder/` pipeline and contract functions (`predict_proba`, `validate_schema`, `load_processed`, `compute_metrics`, `decide`, `threshold_sweep`, `explain`) | Finished |
| Final champion (CatBoost + LightGBM ensemble), calibration, risk/cost thresholds | Finished |
| Evaluation, explanation, risk bands and cost analysis | Finished |
| Streamlit dashboard (`app.py`) | Finished |
| README, model card, evaluation report, cost assumptions | Finished |

The data and baseline work (member 1) is finished. Four members remain. Who does what is in [`TEAM_TASKS.md`](TEAM_TASKS.md).

## Quick start

Run from the repository root.

```bash
pip install -r requirements.txt
```

Put the four Kaggle CSVs in `data/raw/` (see `data/README.md`). Then choose one way to build everything.

**Option A: notebooks (explained step by step)**

| Order | Notebook | Writes |
|---|---|---|
| 1 | `Notebooks/data_analysis/01_data_loading_and_quality.ipynb` | `reports/missing_summary.csv`, `reports/data_audit.json`, a figure in `reports/figures/` |
| 2 | `Notebooks/data_analysis/02_exploratory_analysis.ipynb` | nine `eda_*.png` figures in `reports/figures/` |
| 3 | `Notebooks/data_analysis/03_cleaning_and_feature_engineering.ipynb` | `data/cleaned/*_cleaned.csv`, `reports/data_audit.json`, `amount_residual_by_class.png` |
| 4 | `Notebooks/machine_learning/01_preprocessing.ipynb` | `models/preprocessor.joblib`, `feature_columns.json`, `train_medians.npy`, `input_template.csv` |
| 5 | `Notebooks/machine_learning/02_baselines_updated.ipynb` | `models/baselines/*.joblib`, `models/tuned_xgb_undersample.joblib`, `models/tuned_best_params.json`, `reports/baseline_comparison.csv`, `reports/baseline_metrics.json`, `reports/tuning_results.csv`, baseline and tuned figures |

Run them in this order, each from top to bottom. Notebook 3 (history features) and notebook 5 (SMOTE and tuning) are the slow ones.

**Option B: scripts (one command per stage)**

```bash
python scripts_folder/scripts/data_analysis/prepare_clean_data.py      # raw CSVs -> data/cleaned + models/amount_residual.joblib
python scripts_folder/scripts/machine_learning/train_ensemble.py       # champion + calibration + predictions + demo CSV
python scripts_folder/scripts/machine_learning/evaluate_model.py       # metrics table, PR/reliability figures, error analysis
python scripts_folder/tests/smoke_test.py                              # contract checks
```

The scripts do not redo the baseline comparison or the hyper-parameter search. `train_ensemble.py` rebuilds the CatBoost + LightGBM champion from the cleaned CSVs; it reads the feature list and categorical columns from `outputs/ensemble/ensemble_config.json` (written by `Notebooks/machine_learning/06_Ensemble.ipynb`).

Useful trainer flags: `--data-dir` / `--out-dir` point at another cleaned build and
write a separate `models/` + `reports/` set, `--device {auto,gpu,cpu}` controls the
CatBoost device (`auto` tries the GPU and falls back to CPU with a logged reason), and
`--skip-demo` protects `data/demo/demo_2000.csv`. Every run writes
`reports/data_manifest.json` (rows, fraud counts, time ranges, file sizes, SHA-256),
so the exact cleaned files behind a score are recorded. `evaluate_model.py` takes the
matching `--run-dir` / `--data-dir`.

**What is committed and what is not.** The cleaned data (about 1.5 GB) and the `.joblib` model files are rebuilt by running the code and are ignored by git. Figures, JSON, CSV reports and `.npy` files are small and should be committed after a run. Share the `.joblib` files through a release asset or a shared drive.

## Data (4 CSV files)

| File | Rows x Cols | What it contains | Notes |
|---|---:|---|---|
| `train_transaction.csv` | 590,540 x 394 | transaction fields + `isFraud` | main labeled table |
| `train_identity.csv` | 144,233 x 41 | device/browser/network identity | covers ~24.4% of train rows |
| `test_transaction.csv` | 506,691 x 393 | same transaction fields, no label | later period |
| `test_identity.csv` | 141,907 x 41 | identity for test period | `id-01..id-38` renamed to `id_01..id_38` before merge |

Identity is left-joined on `TransactionID` so every transaction is kept. `has_identity` records whether an identity row existed.

## Chronological split

Split by `TransactionDT` (a time proxy), not at random:

| Split | Rows | Fraud rate | Purpose |
|---|---:|---:|---|
| Train | 413,378 | 3.52% | fit encoders and models |
| Validation | 59,054 | 3.49% | select model, thresholds, calibration |
| Holdout | 118,108 | 3.44% | final report |
| Test (Kaggle) | 506,691 | n/a | later-period scoring only |

Random mixing inflates metrics because fraud is time-dependent and entities repeat. Here, stratified CV is optimistic (about 0.69 PR-AUC) compared with chronological validation (about 0.58-0.61) and the holdout (about 0.49-0.52).

## Feature engineering

`data/cleaned/*_cleaned.csv` holds the merged data plus 24 added columns (`has_identity` + 23 engineered). Full definitions are in section 5 of `DATA_DICTIONARY.md`.

| Group | Columns |
|---|---|
| Time | `tx_hour`, `tx_dow` |
| Amount | `log_amount`, `amount_is_round` |
| Missingness | `identity_missing_count`, `v_missing_count` |
| Past-only history (5 entities x 3) | `<entity>_count_1d`, `<entity>_count_7d`, `<entity>_days_since_prev` for `card1`, `addr1`, `P_emaildomain`, `DeviceInfo`, `uid` |
| Amount residual | `amt_residual`, `amt_abs_residual` |

History features use earlier rows only (a leakage test checks this). The amount residual model is fitted on train only.

## Preprocessing

- The feature list is stored in `models/feature_columns.json` (454 model features: 418 numeric, 25 low-cardinality categorical, 11 high-cardinality categorical; dropped: `TransactionDT`, `TransactionID`, `V107`, `isFraud`, `uid`).
- Low-cardinality categoricals are ordinal-encoded. High-cardinality categoricals use train-frequency encoding.
- Trees keep raw NaN values. A median-filled copy (train medians, `models/train_medians.npy`) is used for models that need filled input (logistic regression, resampled XGBoost, the tuned model).

## Model selection rule

- **Primary metric:** validation PR-AUC. ROC-AUC is reported next to it but never overrides it.
- **Holdout:** reported for every model, but not used to pick a model, a threshold or a hyper-parameter. Selection uses validation and forward-chaining time blocks.
- **Accuracy is not used.** A majority-class model is about 96.5% accurate and catches no fraud.
- Under-sampled models give scores that are **not calibrated probabilities**. Calibrate on validation before using them as probabilities or in cost calculations.

## Results (from saved notebook artifacts)

### Baselines (selection by validation PR-AUC)
Source: `reports/baseline_comparison.csv`, `reports/baseline_metrics.json`.

| Model | Val PR-AUC | Val ROC-AUC | Holdout PR-AUC | Holdout ROC-AUC | Fit (s) |
|---|---:|---:|---:|---:|---:|
| xgb_undersample | **0.5856** | 0.9197 | 0.4890 | 0.8951 | 11.5 |
| xgb_smotenc | 0.5845 | 0.9087 | 0.4807 | 0.8843 | 411.2 |
| hist_gradient_boosting | 0.5809 | **0.9216** | 0.4781 | 0.8935 | 58.2 |
| xgb_under_smotenc | 0.5771 | 0.9146 | 0.4872 | 0.8935 | 76.6 |
| xgboost_filled (control) | 0.5746 | 0.9168 | 0.4764 | 0.8916 | 34.4 |
| xgboost (raw NaN) | 0.5717 | 0.9159 | 0.4890 | 0.8946 | 30.7 |
| logistic_regression | 0.4836 | 0.8725 | 0.4024 | 0.8548 | 37.5 |
| random_forest | 0.4817 | 0.8791 | 0.4345 | 0.8633 | 64.8 |
| decision_tree | 0.4029 | 0.8360 | 0.3569 | 0.8061 | 174.9 |
| dummy | 0.0349 | 0.5000 | 0.0344 | 0.5000 | 0.0 |

PR-AUC and ROC-AUC leaders differ (`xgb_undersample` wins PR-AUC, `hist_gradient_boosting` wins ROC-AUC); we choose by PR-AUC. SMOTE-NC gave no gain over under-sampling and was about 35x slower.

### Tuned model (random search, 40 trials, re-checked on time blocks)
Source: `models/tuned_best_params.json`.

- Parameters: `n_estimators=200, max_depth=8, learning_rate=0.1, subsample=1.0, colsample_bytree=0.5, min_child_weight=1, reg_lambda=5.0`, `under_ratio=0.1`
- Validation: PR-AUC **0.6109**, ROC-AUC **0.9267**
- Holdout: PR-AUC **0.5051**, ROC-AUC **0.9012**

### Champion: CatBoost + LightGBM ensemble
Source: `models/ensemble_config.json`, `reports/metrics_table.csv`, `evaluation_report.md`.

- Recipe: `0.25 * CatBoost + 0.75 * LightGBM` (weight chosen on validation PR-AUC), Platt calibration on validation.
- Fitted on train only (early stopping on validation); holdout scored once.
- Validation: PR-AUC **0.6627**, ROC-AUC **0.9392**.
- **Holdout: PR-AUC 0.5344, ROC-AUC 0.9095**, Brier 0.02226.
- Operating points from validation: minimum cost (0.0278) catches 80.8% of holdout fraud at 16.7% precision; 1% capacity (0.9157) gives 89.9% precision at 21.8% recall; F2 (0.1309) gives 39.2% precision at 58.7% recall.
- Base models on the same validation split: CatBoost 0.6252, LightGBM 0.6589.

This improves on the tuned single XGBoost (holdout PR-AUC 0.5051) and is fully reproducible with `train_ensemble.py`. Cost values are assumptions (see `cost_assumptions.md`).

### Reference result of the project owner (notebooks not in this repository)
The owner's drift-pruned and calibrated model reached a holdout PR-AUC of 0.5239 and ROC-AUC of 0.9131. The drift and final-evaluation notebooks are deliberately **not committed**. Treat this paragraph as a historical reference, not as a reproducible result of the repository; the cleaned data has since been rebuilt, so older numbers move.

## Dashboard (Streamlit)

```bash
streamlit run app.py
```

Pages: **Score transactions** (upload a CSV or the 2,000-row demo slice, adjust the threshold, see risk bands, live precision/recall and the cost model, and per-row contributions), **Review queue** (ranked by expected loss = probability x amount), **Model metrics** (validation/holdout table, PR curve, reliability curve, champion config), **Data insights**, and **About**.

The dashboard calls the project functions (`predict_proba`, `decide`, `review_queue`, `explain`) and reads only local artifacts. If the ensemble artifacts are missing it shows the exact command that rebuilds them instead of crashing.

## Repository structure

```text
DEPI_Final_Project/
├── app.py                    # Streamlit dashboard (5 pages)
├── README.md
├── TEAM_TASKS.md             # task contracts
├── model_card.md             # champion card
├── evaluation_report.md      # M3 report
├── cost_assumptions.md       # M4 assumptions
├── DATA_DICTIONARY.md
├── requirements.txt
├── .streamlit/config.toml
├── Project_Doc/              # planning, literature review, requirements (PDF)
├── data/
│   ├── README.md
│   ├── raw/                  # 4 Kaggle CSVs (not committed)
│   ├── cleaned/              # rebuilt, not committed
│   └── demo/                 # demo_2000.csv for the dashboard
├── Notebooks/
│   ├── data_analysis/        # 01, 02, 03
│   └── machine_learning/     # 01 .. 06 (06 = ensemble champion)
├── models/                   # artifacts rebuilt by the scripts
├── reports/                  # metrics, figures, predictions
└── scripts_folder/
    ├── README_scripts.md
    ├── requirements.txt
    ├── scripts/{data_analysis,machine_learning}/
    ├── src/
    └── tests/
```

## Check your run

After running the scripts on the real data, `train_ensemble.py` should land close to the numbers in `evaluation_report.md` (validation PR-AUC about 0.66, holdout about 0.53). A large gap means a difference between the script and the documented recipe that must be found before anyone builds on it.

## Limitations

- A single uploaded row has no customer history. For an uploaded file, history features are computed inside the uploaded batch, so scores differ slightly from training-time scores.
- Fraud patterns drift over time: the validation-to-holdout drop (about 0.61 to 0.50 PR-AUC) is larger than the gap between the top models. Recalibrate and monitor thresholds on recent data.
- The Kaggle test set has no labels.
- Cost values used for risk decisions are assumptions, not bank-validated figures. No claims are made about Egyptian banking data.
- Feature names are anonymised (V, C, D, M, id columns), so explanations say "factor X influenced the model", never a business reason.
