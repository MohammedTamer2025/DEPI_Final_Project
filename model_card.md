# Model Card — CatBoost + LightGBM Ensemble (Fraud Detection)

## 1. Model Overview
- **Model:** weighted average of a CatBoost classifier and a LightGBM classifier
  (`0.25 * p_catboost + 0.75 * p_lightgbm`), followed by Platt calibration.
- **Task:** binary classification — `isFraud`.
- **Champion artifacts:** `models/ensemble_catboost.cbm`, `models/ensemble_lgbm.joblib`,
  `models/ensemble_calibrator.joblib`, `models/ensemble_config.json`,
  `models/ensemble_categories.json`.
- **Training script:** `scripts_folder/scripts/machine_learning/train_ensemble.py`.

## 2. Dataset and Splitting
- **Dataset:** IEEE-CIS Fraud Detection (anonymised transactions), 590,540 labelled rows.
- **Split strategy:** chronological 70% / 10% / 20% by `TransactionDT`.
- **Train:** 413,378 rows (3.52% fraud) — fits the base models.
- **Validation:** 59,054 rows (3.49%) — early stopping, blend weight, calibration and
  thresholds.
- **Holdout:** 118,108 rows (3.44%) — scored once, after everything was frozen.
- **Kaggle test set:** later period, no labels, not used for evaluation.

## 3. Features
- **455 features** (454 cleaned/engineered + `TransactionAmt`; `TransactionID`,
  `TransactionDT`, `uid`, `isFraud` excluded).
- **31 categorical features** (ProductCD, card4, card6, e-mail domains, M1–M9,
  id_12…id_38, DeviceType, DeviceInfo) are passed natively to both models.
- Remaining features are numeric (transaction, card, address, V/C/D columns, time,
  missingness, past-only entity history, amount residual).
- Category vocabularies are saved in `models/ensemble_categories.json` so inference
  encodes exactly like training.

## 4. Training Configuration

| Base model | Parameters |
|---|---|
| CatBoost | `iterations=3000`, `learning_rate=0.03`, `depth=7`, `l2_leaf_reg=8.0`, `loss=Logloss`, GPU, `random_seed=42`, early stopping 150 (best iteration 2999) |
| LightGBM | `n_estimators=2000`, `learning_rate=0.03`, `num_leaves=63`, `colsample_bytree=0.8`, `subsample=0.8`, `subsample_freq=1`, `reg_alpha=1.0`, `reg_lambda=5.0`, `random_seed=42`, early stopping 100 (best iteration 1364) |

- Both base models are fitted on the **train split only**; validation is used only for
  early stopping.
- The blend weight is chosen on validation PR-AUC (grid 0–1 in 0.05 steps).
- Calibration: Platt (logistic on the blend logit) fitted on validation. Isotonic was
  compared on a held-out half of validation and was slightly worse.
- Thresholds are chosen on validation: minimum cost, 1% review capacity, and F2.

## 5. Model Selection and Performance
- Primary metric: **validation PR-AUC**.
- Validation PR-AUC: **0.6627** (ROC-AUC 0.9392).
- Base models on the same validation split: CatBoost 0.6252, LightGBM 0.6589.
- **Holdout PR-AUC: 0.5344**, **holdout ROC-AUC: 0.9095**, Brier 0.02226.
- Previous tuned single XGBoost: holdout PR-AUC 0.5051 / ROC-AUC 0.9012.

> These artifacts are trained on the restored earlier cleaned build. The previous
> build gave validation PR-AUC 0.6603 and holdout PR-AUC 0.5322, within about 0.002 of
> the numbers here (see `reports/legacy_vs_current.md`). The old
> `outputs/ensemble/ensemble_config.json` (valid AP 0.704, weights 0.55/0.45) is not
> reproducible from this repository; it came from saved validation predictions whose
> producing models are not in the repo, and its final models fit on train + validation,
> so the figure cannot be verified and may be optimistic. This card reports the
> leakage-safe numbers.

## 6. Decision Thresholds (from validation)

| Rule | Threshold | Holdout precision | Holdout recall |
|---|---:|---:|---:|
| Minimum cost (review = 5, miss = amount) | 0.0278 | 0.167 | 0.808 |
| Capacity 1% | 0.9157 | 0.899 | 0.218 |
| F2 | 0.1309 | 0.392 | 0.587 |

Cost values are **project assumptions** (see `cost_assumptions.md`), not bank data.

## 7. Inference
- **Interface:** `predict_proba(raw_df)` in `scripts_folder/src/model.py`; when the
  ensemble artifacts exist it routes to `EnsembleModel` in `src/ensemble.py`.
- Raw engineerable columns are rebuilt inside the model (`src/features.py`), category
  vocabularies are applied, both base models score, the blend is calibrated, and one
  probability per row is returned.
- Explanations: `explain(raw_df, row_ids)` in `src/explain.py` returns weighted SHAP
  contributions of the two base models (log-odds) when the ensemble is active.
- The dashboard (`app.py`) uses the same functions, so the app and scripts cannot drift
  apart.

## 8. Limitations and Considerations
- History features require earlier rows in the same upload; a single uploaded row gets
  no cross-batch history, so its score can differ slightly from the training-time score.
- The validation-to-holdout PR-AUC drop (0.663 → 0.534) reflects time drift; thresholds
  and calibration should be refreshed on recent labelled data.
- Anonymised features (V, C, D) limit business interpretation of SHAP values.
- The ensemble does not reach the old 0.704 notebook figure, and that figure should not
  be quoted: the notebook mixes saved predictions of unknown provenance and fits its
  final models on train + validation. The leakage-safe reproducible range is about
  0.53 holdout PR-AUC on either cleaned build.
- Not production-ready: no monitoring, no automatic retraining, no audit trail.
