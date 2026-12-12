# Team tasks: what is left

> **Status:** all four remaining parts (M2–M5) are implemented in this repository.
> The champion is the **CatBoost + LightGBM ensemble** (`0.25 / 0.75`, Platt calibration)
> built by `scripts_folder/scripts/machine_learning/train_ensemble.py`; holdout PR-AUC is
> **0.5344** (ROC-AUC 0.9095). See `evaluation_report.md`, `model_card.md` and
> `cost_assumptions.md`. The task lists below are kept as the original contracts.

The data analysis and baseline modelling (member 1) are finished: cleaned data, features, baselines, the SMOTE comparison and hyper-parameter tuning. Four members remain: **M2, M3, M4, M5**. The member-1 owner is available as reviewer.

Read `README.md` first, then run the pipeline once (README, "Quick start"). The code you call is in `scripts_folder/src/` (see `scripts_folder/README_scripts.md`).

## Assumptions to know before you start

- The split is 70 / 10 / 20 by `TransactionDT` (train / validation / holdout), not 70 / 15 / 15.
- The champion is the CatBoost + LightGBM ensemble; the earlier tuned XGBoost with under-sampling is the fallback. Holdout PR-AUC of the champion is about 0.53.
- Model scores are calibrated on validation (Platt) before they are used as probabilities.
- The holdout is for the final report. No threshold, calibration or parameter is chosen on it.
- All cost values are assumptions. No claims about Egyptian banking data. Features are anonymised.
- Drift analysis is out of scope for this delivery; no drift artifacts are produced.

## M2: drift, final model and packaging

1. Run `prepare_clean_data.py` and `train_model.py` on the real data. Check the tuned holdout PR-AUC is near 0.50 (notebook value 0.505). Report any gap.
2. Write the **drift analysis** notebook: adversarial validation (early versus late rows inside train), the most drifting features, a drop-k experiment on validation and forward-chaining blocks, optional recency weighting.
3. Write the **final model** notebook or extend `train_model.py`: refit without the drifting columns, calibrate (isotonic or Platt) on validation, choose the threshold on validation, and report the holdout once.
4. Make sure `predict_proba(raw_df)` in `src/model.py` uses the final model with preprocessing inside; time it on 1,000 rows.
5. Write `model_card.md`: data, split, model, metrics, limits, calibration.
6. Done when: one command trains the final model and `python scripts_folder/tests/smoke_test.py` passes.

## M3: evaluation and explanation

1. Start from `reports/predictions_valid.csv` and `reports/predictions_holdout.csv` (label, amount, raw score, calibrated probability). Swap in the final model's files when M2 delivers them.
2. Verify `compute_metrics` in `src/metrics.py` (precision, recall, F1, PR-AUC, FPR, tp, fp, fn, tn) and add a test.
3. Make the precision-recall curve and a metrics table for the dashboard.
4. Error analysis: the top false positives and false negatives, with a short reading (amount, hour, product, history).
5. Extend `explain()` in `src/explain.py` (native XGBoost SHAP, top 10 features); add a calibration check (reliability curve, Brier).
6. Write `evaluation_report.md`. Evaluate the holdout once, after the model is frozen. State that earlier notebooks already scored the holdout.

## M4: risk bands and cost

1. Write `cost_assumptions.md`: cost of a missed fraud (the transaction amount) and of a manual review (a fixed value, for example 5). Label them as assumptions.
2. Review and extend `decide()` and `threshold_sweep()` in `src/decision.py`: risk bands (Low, Medium, High), flagged rows, rank, and cost per threshold.
3. Choose the threshold on validation by minimum cost; add a capacity option (for example "review 1% of transactions").
4. Make the review queue sorted by probability times amount.
5. Report the effect of the chosen threshold on the holdout (no re-picking). Write the demo script (the threshold trade-off story).

## M5: dashboard and integration

1. `app.py` is a stub. Build the pages: upload and score, risk bands with a threshold slider (live TP / FP / FN / cost), explanation of single rows, metrics, data insights.
2. Import the functions from `scripts_folder/src` (`validate_schema`, `predict_proba`, `decide`, `threshold_sweep`, `explain`, `compute_metrics`); start on mock data if a function is not ready.
3. Use `data/demo/demo_2000.csv` for the demo. If SHAP is slow, precompute it for about 20 demo rows.
4. Make a smoke test of the full path and a clean run from a fresh clone. Keep the model files out of git and share them through a release asset or a shared drive.
5. Take screenshots, assemble the slides, tag `v1.0`.

## Everyone

- Small branches and small pull requests; the reviewer answers within one hour.
- No hard-coded paths: use `src/config.py`. Fixed random seed.
- Numbers in the README and slides come from the reports, and only after the holdout is evaluated.
- Each person writes the slides for their part and joins the timed demo rehearsal.

## Shared contracts

| Function | Returns |
|---|---|
| `load_processed()` | `X`, `y`, `splits{train, val, test}` (`test` = holdout) |
| `validate_schema(raw_df)` | `(ok, report)` |
| `predict_proba(raw_df)` | array of fraud probabilities |
| `compute_metrics(y_true, proba, threshold)` | dict with precision, recall, f1, pr_auc, fpr, tp, fp, fn, tn |
| `explain(raw_df, row_ids, top_k=10)` | DataFrame[row_id, feature, value, shap_value] |
| `decide(proba, threshold, cost_cfg)` | DataFrame[score, risk_band, rank, flagged] |
| `threshold_sweep(y_true, proba, cost_cfg)` | DataFrame[threshold, tp, fp, fn, tn, precision, recall, cost] |
