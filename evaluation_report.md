# Evaluation Report — Final Model (M3)

## Protocol (read this first)

- Chronological split by `TransactionDT`: train 413,378 (70%) / validation 59,054 (10%) /
  holdout 118,108 (20%). Model and hyper-parameter selection used **validation PR-AUC**;
  calibration and thresholds were fitted on **validation only**.
- **Single-evaluation caveat:** the earlier baseline/tuning notebooks and the champion script
  already scored the holdout during development, so the holdout is not a pristine one-shot test
  for the project as a whole. What this report guarantees is narrower: the **final drift-pruned
  model was frozen first**, then its holdout numbers below were produced once
  (`drift_and_final_model.py`), with no threshold, calibration or feature choice fitted on it.
- Primary metrics: Precision, Recall, F1, **PR-AUC**, ROC-AUC, FPR and the confusion counts.
  Accuracy is never used (a majority-class dummy is ~96.5% accurate and catches no fraud).
  All numbers are reproducible from `reports/metrics_table.csv`, `models/final_config.json`
  and `models/champion_config.json`; the evaluation script is
  `scripts_folder/scripts/machine_learning/evaluate_model.py`.

## Headline results (final model)

| Split | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (at chosen min-cost threshold) | 0.117 | 0.896 | 0.208 | 0.6148 | 0.9243 | 0.243 | 1,846 | 13,865 | 215 | 43,128 |
| Holdout (same threshold, not re-picked) | 0.105 | 0.873 | 0.188 | 0.5029 | 0.8989 | 0.264 | 3,548 | 30,131 | 516 | 83,913 |

The validation→holdout PR-AUC drop (0.61 → 0.50) is the temporal-drift effect also measured by
adversarial validation inside train (AUC 0.9839). It is larger than the gaps between top models,
so threshold/calibration maintenance matters more than small model tweaks.

Precision–recall curve (holdout): `reports/figures/pr_curve_holdout.png`.

## Threshold trade-off (holdout; thresholds chosen on validation)

| Rule | Threshold | Precision | Recall | F1 | Flagged | Reading |
|---|---:|---:|---:|---:|---:|---|
| Minimum assumed cost | 0.0161 | 0.105 | 0.873 | 0.188 | 33,679 (28.5%) | Optimal only under the stated cost assumptions (review = 5, missed fraud = amount); the review load is operationally unrealistic. |
| Capacity 1% | 0.8763 | 0.895 | 0.246 | 0.386 | 1,116 (0.9%) | Feasible review queue: catches about a quarter of fraud at ~90% precision. Recommended operational rule. |
| F2-optimal | 0.1425 | 0.368 | 0.539 | 0.437 | 5,949 (5.0%) | Balanced recall-weighted compromise. |

**Bottom line for the demo:** at the capacity threshold (0.876) we catch **24.6%** of holdout fraud
while reviewing **1,116** of 118,108 transactions at 89.5% precision; at the F2 threshold we catch
**53.9%** while reviewing 5,949. Cost parameters are assumptions — see `cost_assumptions.md`.

## Calibration check

Under-sampled raw scores are not probabilities. Brier score on the holdout improves from
0.0247 (raw) to **0.0231** (Platt-calibrated), and the reliability curve
(`reports/figures/reliability_holdout.png`) shows the calibrated scores tracking the diagonal
much more closely. Platt vs isotonic was a tie on second-half validation Brier
(0.022240 vs 0.022242), so Platt was kept for simplicity.

## Error analysis (at the min-cost threshold, holdout)

- False positives: 30,131 (median amount 100, mean calibrated score 0.077).
- False negatives: 516 (median amount 59, mean calibrated score 0.009).
- Reading: the missed frauds are predominantly **low-amount, low-score** transactions — exactly
  the stealthy tail a single global threshold cannot separate without flooding review.
  Conversely, the FP mass is driven by the very low min-cost threshold, not by model ranking
  (PR-AUC 0.50); at the capacity threshold FP collapses to 117.
- Top examples with context columns are saved in `reports/error_analysis_fp.csv` and
  `reports/error_analysis_fn.csv` for investigator-style review.

## Explainability (SHAP)

`explain()` uses native XGBoost SHAP (no extra library), top 10 features per transaction.
Example for the highest-scoring demo transaction (prob ≈ 0.996, truly fraud):
`reports/figures/shap_top_transaction.png` — dominated by `V258`, `C1`, `V257`, `V187`.
The dashboard shows the same chart per selected row. **Caveat:** dataset features are anonymised
(V/C/D/M/id columns), so SHAP attributes tell us *which factors moved the model*, never a
business-readable reason, and never proof of fraudulent intent.

![SHAP top transaction](reports/figures/shap_top_transaction.png)

## Verification performed

- `compute_metrics` verified against a hand-computed example and covered by
  `scripts_folder/tests/test_decision_metrics.py` (passing).
- Full contract smoke test on real artifacts passes:
  `python scripts_folder/tests/smoke_test.py` → `ALL SMOKE TESTS PASSED`
  (validate_schema, predict_proba with preprocessing + final mask + calibration inside,
  compute_metrics, decide/threshold_sweep, explain, load_processed).
- Inference timing: 1,000 rows in 1.20 s.

## Limitations

Strong temporal drift; anonymised features limit explanation readability; uploaded-batch history
features differ slightly from training-time scores; cost/shared numbers are assumptions;
results come from the public IEEE-CIS data and make **no claim** about Egyptian banking data.
This is an academic decision-support prototype, not a production blocker.
