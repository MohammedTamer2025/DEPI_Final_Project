# Fraud Detection Project (IEEE-CIS)

Binary fraud classifier for card transactions (IEEE-CIS style). The training data has 590,540 transactions, of which 20,663 are fraud (3.50%). Because the real test set is a **later period** with no labels, model selection is done on a **chronological** validation split (never a random shuffle), and the holdout is reported once.

The project is intentionally tutorial-first and **CSV-only**:

- `data/raw/` holds the four original Kaggle CSV files.
- `data/cleaned/` holds cleaned, feature-engineered CSVs (`train/valid/holdout/test`).
- Notebooks are self-contained tutorials (they do **not** import project scripts).
- `scripts_folder/` contains a standalone, scriptable mirror of the pipeline (`src/` package + scripts + smoke test).

## Data (4 CSV files)

| File | Rows x Cols | What it contains | Notes |
|---|---:|---|---|
| `train_transaction.csv` | 590,540 x 394 | transaction fields + `isFraud` | main labeled table |
| `train_identity.csv` | 144,233 x 41 | device/browser/network identity | covers ~24.4% of train rows |
| `test_transaction.csv` | 506,691 x 393 | same transaction fields, no label | later period |
| `test_identity.csv` | 141,907 x 41 | identity for test period | `id-01..id-38` renamed to `id_01..id_38` before merge |

Identity is left-joined on `TransactionID` so every transaction is kept. `has_identity` records whether an identity row existed (absence can be informative).

## Chronological split (no leakage)

Split is by `TransactionDT` (time proxy), not random:

| Split | Rows | Fraud rate | Purpose |
|---|---:|---:|---|
| Train | 413,378 | 3.52% | fit encoders/model |
| Validation | 59,054 | 3.49% | select model/threshold (time-ordered) |
| Holdout | 118,108 | 3.44% | final report (touched once) |
| Test (Kaggle) | 506,691 | n/a | later-period scoring only (no labels) |

Why not random split? Fraud is time-dependent and entities repeat. Random mixing inflates metrics. In this project, stratified CV is optimistic (~0.69 PR-AUC) vs chronological validation (~0.58-0.61) vs holdout (~0.49-0.52).

## Feature engineering (cleaned CSVs)

`data/cleaned/*_cleaned.csv` contains the merged/cleaned data plus engineered features. Added columns (24): `has_identity` + 23 engineered features:

| Group | Columns |
|---|---|
| Time | `tx_hour`, `tx_dow` |
| Amount | `log_amount`, `amount_is_round` |
| Missingness | `identity_missing_count`, `v_missing_count` |
| Past-only history (5 entities x 3) | `<entity>_count_1d`, `<entity>_count_7d`, `<entity>_days_since_prev` for `card1`, `addr1`, `P_emaildomain`, `DeviceInfo`, `uid` |
| Amount residual | `amt_residual`, `amt_abs_residual` |

History features are computed using past rows only (no future leakage). The amount residual model is fit on train only.

## Preprocessing / feature matrix

- Feature selection is defined by `models/feature_columns.json` (454 model features total: 418 numeric, 25 low-cardinality categorical, 11 high-cardinality categorical; dropped: `TransactionDT`, `TransactionID`, `V107`, `isFraud`, `uid`).
- Low-cardinality categoricals are ordinal-encoded; high-cardinality categoricals use train-frequency encoding.
- Trees can use raw NaN values; a median-filled matrix (train medians only, `models/train_medians.npy`) is used for models that require filled input (e.g. logistic regression / resampled XGBoost).
- `models/preprocessor.joblib` and `models/input_template.csv` are saved for consistent scoring.

## Model selection rule (important)

- **Primary metric:** validation PR-AUC (best for rare fraud / imbalanced data).
- **Also reported:** ROC-AUC (ranking ability) — shown alongside PR-AUC, but not used to override PR-AUC when they disagree.
- **Holdout:** reported once, never used for selection/tuning.
- **Accuracy is not used** (a majority-class model is ~96.5% accurate but catches no fraud).

## Results (from saved artifacts)

### Baseline comparison (chronological validation selection)
Source: `reports/baseline_comparison.csv` / `reports/baseline_metrics.json` (best baseline by validation PR-AUC = `xgb_undersample`).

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

**Interpretation:** PR-AUC and ROC-AUC leaders differ (`xgb_undersample` wins PR-AUC; `hist_gradient_boosting` wins ROC-AUC). We choose by PR-AUC. Resampling/SMOTE gave no meaningful gain over class weighting (and SMOTENC was much slower).

### Tuned model (selected by time-aware CV + chronological validation)
Source: `models/tuned_best_params.json` (`xgb_undersample`, tuned).

- Params: `n_estimators=200, max_depth=8, learning_rate=0.1, subsample=1.0, colsample_bytree=0.5, min_child_weight=1, reg_lambda=5.0`, `under_ratio=0.1`
- Validation: PR-AUC **0.6109**, ROC-AUC **0.9267**
- Holdout (reported once): PR-AUC **0.5051**, ROC-AUC **0.9012**

### Final drift-pruned + calibrated model (holdout reported once)
Source: `models/final_config.json` / `reports/final_metrics.json`.

- Model: XGBoost (under-sampled, tuned), drift-pruned (10 columns dropped), median-filled input
- Calibration: isotonic, fit on forward-chaining OOF scores (train+valid); thresholds chosen on calibrated OOF scores
- Holdout: PR-AUC **0.5239**, ROC-AUC **0.9131** (Brier raw 0.02364 -> calibrated 0.02198)
- Example operating points (holdout): `capacity_1pct` threshold 0.8585 -> precision 0.879, recall 0.260, flagged 1,200; `f2` threshold 0.1207 -> precision 0.323, recall 0.659

## Notebooks (tutorials)

Data analysis (`notebooks/data_analysis/`):
- `01_data_loading_and_quality.ipynb` — load/merge, schema/quality checks, missingness, duplicates/outliers, basic distributions.
- `02_exploratory_analysis.ipynb` — fraud behavior/EDA visuals and grouped rates.
- `03_cleaning_and_feature_engineering.ipynb` — cleaning, chronological split, feature engineering, write cleaned CSVs.

Machine learning (`notebooks/machine_learning/`):
- `01_preprocessing.ipynb` — build preprocessing/feature matrix (fit on train only).

Notebooks do not import from `scripts_folder/`.

## Scripts (standalone mirror)

Run from the project root (`Fraud_Detection_Project/`):

```bash
pip install -r requirements.txt

# 1) Build cleaned CSVs + amount-residual artifact
python scripts_folder/scripts/data_analysis/prepare_clean_data.py

# 2) Train champion + calibrate + write model/report artifacts
python scripts_folder/scripts/machine_learning/train_model.py

# 3) Smoke test (contracts/end-to-end checks)
python scripts_folder/tests/smoke_test.py
```

Key code:
- `scripts_folder/src/` — config, features, preprocessing, data loading, model/calibration/metrics/decision/explain utilities.
- `scripts_folder/scripts/data_analysis/prepare_clean_data.py` — raw CSVs -> `data/cleaned/*.csv` + residual model.
- `scripts_folder/scripts/machine_learning/train_model.py` — trains/calibrates/writes model + predictions/demo artifacts (see script header for exact outputs).

> Note: the `scripts_folder` pipeline is the script/package mirror; the notebooks document the same concepts step-by-step. If you change modeling logic, keep the corresponding notebook/script artifacts consistent.

## Dashboard (Streamlit)

```bash
streamlit run app.py
```

Pages:
- **Score a transaction** — manual form scoring with a saved baseline model and adjustable threshold.
- **Model performance** — baseline comparison and holdout metrics/plots.
- **Data insights** — Plotly charts (class balance, amount/time patterns, drift, category rates, missingness).
- **About** — dataset and validation notes.

The dashboard uses local saved artifacts/models and cleaned CSVs. It does not import project training scripts.

## Project structure (actual)

```text
Fraud_Detection_Project/
├── app.py
├── README.md
├── DATA_DICTIONARY.md
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── data/
│   ├── README.md
│   ├── raw/                  # 4 Kaggle CSVs (not committed)
│   └── cleaned/              # train/valid/holdout/test cleaned CSVs (rebuilt)
├── notebooks/
│   ├── data_analysis/
│   │   ├── 01_data_loading_and_quality.ipynb
│   │   ├── 02_exploratory_analysis.ipynb
│   │   └── 03_cleaning_and_feature_engineering.ipynb
│   ├── machine_learning/
│   │   └── 01_preprocessing.ipynb
│   └── old/
├── models/                   # saved preprocessors/models/configs (rebuilt)
├── reports/                  # metrics/figures/summaries (rebuilt)
└── scripts_folder/
    ├── README_scripts.md
    ├── requirements.txt
    ├── scripts/
    │   ├── data_analysis/prepare_clean_data.py
    │   └── machine_learning/train_model.py
    ├── src/
    └── tests/smoke_test.py
```

## Limitations / next steps

- The dashboard form cannot reconstruct true customer history for a single manual row; production scoring should compute history features from real prior transactions.
- Fraud patterns drift over time; recalibrate/monitor thresholds on recent data.
- The Kaggle test set has no labels (scoring only).
- Next steps: cost-sensitive threshold tuning by business segment, monitoring, and deployment hardening.
