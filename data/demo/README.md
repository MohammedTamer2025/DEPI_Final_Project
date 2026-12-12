# Demo data

`demo_2000.csv` is **not training data**. It is a convenience slice for the
Streamlit dashboard and the smoke test.

- Source: the first 2,000 rows (chronological) of `data/cleaned/holdout_cleaned.csv`.
- Columns: raw transaction/identity columns only. The engineered history features
  are **not** stored, because the app recomputes them inside the uploaded batch
  (past rows only) exactly as it does for any other upload.
- Labels: the `isFraud` column is kept so the dashboard can show live
  precision/recall on this slice. It is the holdout label, never used for fitting.

`train_ensemble.py` writes this file on the default run (use `--skip-demo` to keep
the existing file). It is small enough to commit so the dashboard works without the
~1.5 GB cleaned CSVs.
