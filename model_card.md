# Model Card — Final Fraud Detection Model (M2)

## Model summary

| Item | Value |
|---|---|
| Task | Binary classification (`isFraud`) on IEEE-CIS card transactions |
| Algorithm | XGBoost (`tree_method=hist`) + random under-sampling (`under_ratio=0.1`) |
| Parameters | `n_estimators=200, max_depth=8, learning_rate=0.1, subsample=1.0, colsample_bytree=0.5, min_child_weight=1, reg_lambda=5.0` |
| Input features | 454 encoded features after preprocessing; **434 used** by the final model (20 drifting features dropped, see below) |
| Calibration | Platt scaling on logit(score), fitted on validation only |
| Operating thresholds | chosen on validation only (see table below) |
| Inference entry point | `predict_proba(raw_df)` in `scripts_folder/src/model.py` (preprocessing + mask + calibration inside) |
| Speed | 1,000 rows in **1.20 s** (≈834 rows/s) measured on demo data with the final artifacts |

## Data and split

- Source: IEEE-CIS Fraud Detection (Kaggle), 590,540 labeled transactions, 3.50% fraud.
- Chronological split by `TransactionDT` — never shuffled:
  train 413,378 (70%) / validation 59,054 (10%) / holdout 118,108 (20%).
  Encoders, medians, the amount-residual model and the classifier are fitted on **train only**;
  calibration and thresholds on **validation only**; the holdout is reported, never fitted on.
- Feature engineering (past-only history per card/addr/email/device/uid, amount residual,
  missingness counts) is documented in `DATA_DICTIONARY.md` and `README.md`.

## Drift handling

- Adversarial validation inside train (early half vs late half): **AUC 0.9839** — very strong
  temporal drift, so feature stability matters more than small validation gains.
- Drop-k experiment (`reports/drift_dropk_results.csv`): validation PR-AUC by k =
  0 → 0.6109, 5 → 0.6128, 10 → 0.6044, **20 → 0.6148**, 40 → 0.5956. Chosen k = 20
  (smallest k within 0.001 of the best validation score).
- Dropped encoded features: `M8, V145, id_35, id_38, M9, id_17, V127, C7,
  P_emaildomain_count_7d, dist1, DeviceInfo_count_1d, V4, V152, DeviceInfo_count_7d,
  V150, D3, P_emaildomain_freq, addr1_count_7d, V16, uid_count_7d`
  (`reports/drift_adversarial_importance.csv`).

## Calibration choice

Platt vs isotonic were compared honestly (fit on first half of validation, Brier on second half):
Platt 0.022240 vs isotonic 0.022242 — effectively tied, Platt selected and refit on all validation.
On the holdout, Brier improves from 0.0247 (raw under-sampled scores) to **0.0231** (calibrated).
Raw scores from an under-sampled model are **not** probabilities; always use `predict_proba`.

## Thresholds (all chosen on validation)

| Rule | Threshold (calibrated) | Meaning |
|---|---|---|
| Minimum cost | 0.0161 | Minimizes assumed cost (missed fraud = amount, review = 5). Flags ~28% of holdout — theoretically optimal under the assumptions, operationally unrealistic. |
| Capacity 1% | 0.8763 | Flags the riskiest ~1% — matches a feasible daily review capacity. |
| F2-optimal | 0.1425 | Maximizes F2 on validation (recall-weighted). |

## Results (holdout, final model, reported once after freezing)

| Rule | Precision | Recall | F1 | PR-AUC | ROC-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimum cost | 0.105 | 0.873 | 0.188 | 0.5029 | 0.8989 | 3,548 | 30,131 | 516 |
| Capacity 1% | 0.895 | 0.246 | 0.386 | 0.5029 | 0.8989 | 999 | 117 | 3,065 |
| F2 | 0.368 | 0.539 | 0.437 | 0.5029 | 0.8989 | 2,189 | 3,760 | 1,875 |

Validation PR-AUC (final model): 0.6148. Champion (no drift pruning) holdout PR-AUC: 0.5030 —
drift pruning is neutral on this holdout in our run; its value is robustness/decay resistance,
and the validation gain (+0.004). Champion and final numbers both come from committed reports
(`reports/metrics_table.csv`, `models/final_config.json`, `models/champion_config.json`).

## How to reproduce

```bash
python scripts_folder/scripts/data_analysis/prepare_clean_data.py
python scripts_folder/scripts/machine_learning/train_model.py            # champion
python scripts_folder/scripts/machine_learning/drift_and_final_model.py  # final model
python scripts_folder/tests/smoke_test.py                                # contract checks
```

`predict_proba(raw_df)` automatically prefers the final artifacts
(`models/final_xgb_undersample.joblib` + `final_feature_mask.json` + `final_calibrator.joblib`)
when present, and falls back to the champion otherwise.

## Limitations

- Strong temporal drift (adversarial AUC 0.98): validation→holdout PR-AUC drops 0.61 → 0.50.
  Recalibrate and re-tune thresholds on recent data before any real use.
- For an uploaded file, history features are computed inside the uploaded batch, so scores
  differ slightly from training-time scores; a single row has no customer history.
- Feature names are anonymised (V/C/D/M/id): SHAP explains model influence, not a business reason.
- Cost values are assumptions (`cost_assumptions.md`), not bank-validated figures.
- Academic prototype only. No claims about Egyptian banking data. Scores are decision support,
  never proof of fraud, and must never auto-block a real transaction.
