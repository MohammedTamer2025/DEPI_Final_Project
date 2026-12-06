# Data folder

Only **CSV** is used. Nothing here is committed: the raw files are large and the cleaned files are rebuilt by the code.

```text
data/
├── raw/        the four Kaggle CSVs (you download these)
└── cleaned/    four CSVs produced by the cleaning step
```

## Get the raw data

1. Download the IEEE-CIS Fraud Detection files from Kaggle:
   <https://www.kaggle.com/c/ieee-fraud-detection/data>
2. Put these four files in `data/raw/`:

   - `train_transaction.csv`
   - `train_identity.csv`
   - `test_transaction.csv`
   - `test_identity.csv`

## Build the cleaned data

From the repository root:

```bash
python scripts_folder/scripts/data_analysis/prepare_clean_data.py
```

This writes `data/cleaned/{train,valid,holdout,test}_cleaned.csv`.

Added columns (24 total: `has_identity` + 23 engineered features):

| Group | Columns |
|---|---|
| Identity flag | `has_identity` |
| Time | `tx_hour`, `tx_dow` |
| Amount | `log_amount`, `amount_is_round` |
| Missingness | `identity_missing_count`, `v_missing_count` |
| History (past-only, 5 entities x 3) | `<entity>_count_1d`, `<entity>_count_7d`, `<entity>_days_since_prev` for `card1`, `addr1`, `P_emaildomain`, `DeviceInfo`, `uid` |
| Amount residual | `amt_residual`, `amt_abs_residual` |

The split is chronological: first 70% of `TransactionDT` is train, the next 10% is validation, the last 20% is holdout. The external test period stays whole.

## Then train / score

```bash
python scripts_folder/scripts/machine_learning/train_model.py
streamlit run app.py
```

The notebooks in `Notebooks/data_analysis/` walk through the same cleaning and feature engineering step by step. Running notebooks 01 to 03 gives the same cleaned CSVs as the script; running the ML notebooks writes the models into `models/` and the figures into `reports/figures/`.

The demo file `data/demo/demo_2000.csv` (2,000 consecutive raw holdout rows for the dashboard) is written by `train_model.py`.
