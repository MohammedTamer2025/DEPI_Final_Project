# Cleaned-data reproducibility check

*Run on 2026-12-11. The restored-build run was promoted to the official artifacts on
2026-12-12. Same code, same seed, same split and hyper-parameters; only the cleaned-data
build differs.*

The earlier build of `data/cleaned/` was restored to the repository. The champion
recipe was retrained on it into `runs/legacy_cleaned/`, compared with the previous
run, and then promoted to `models/` + `reports/`. The official numbers now come from
the restored build, so the shipped artifacts match the cleaned CSVs on disk.

## Results

| Quantity | Previous build | Restored build (official) |
|---|---:|---:|
| CatBoost base, validation PR-AUC | 0.6218 | 0.6252 |
| LightGBM base, validation PR-AUC | 0.6571 | 0.6589 |
| Blend weights (CatBoost / LightGBM) | 0.25 / 0.75 | 0.25 / 0.75 |
| **Validation PR-AUC** | **0.6603** | **0.6627** |
| Validation ROC-AUC | 0.9377 | 0.9392 |
| **Holdout PR-AUC** | **0.5322** | **0.5344** |
| Holdout ROC-AUC | 0.9087 | 0.9095 |
| Holdout Brier (calibrated) | 0.02228 | 0.02226 |
| CatBoost best iteration | 2999 | 2999 |
| LightGBM best iteration | 1233 | 1364 |

The two builds agree to about 0.002 PR-AUC on both validation and holdout. That is
well inside the run-to-run variation of the early-stopping/blend/threshold steps, so
the cleaned-data rebuild is **not** the cause of the older 0.704 validation score.

## Why the old 0.704 is not a result of this repository

`Notebooks/machine_learning/06_Ensemble.ipynb` (the source of
`outputs/ensemble/ensemble_config.json`) blended **saved** validation predictions
(`outputs/catboost/models/cb_valid_preds.npy`, `outputs/catboost/valid_probs_lgb.npy`)
whose producing models are not in the repository, and its final models are fit on
**train + validation**. A validation prediction coming from a train+validation model is
optimistic, because validation was part of its training data, so the 0.704 figure
cannot be verified from the repository. The committed pipeline avoids that: both base
models fit on train only, everything else is fitted on validation, and the holdout is
scored once. The reproducible range is therefore **0.53 holdout PR-AUC**, not 0.704.

## Reproduce

```bash
python scripts_folder/scripts/machine_learning/train_ensemble.py \
    --data-dir data/cleaned --out-dir runs/legacy_cleaned --skip-demo
python scripts_folder/scripts/machine_learning/evaluate_model.py \
    --run-dir runs/legacy_cleaned --data-dir data/cleaned
```

`reports/data_manifest.json` (and the copy embedded in
`models/ensemble_config.json`) records the exact files used: row counts, fraud counts,
time ranges, sizes and SHA-256. `runs/` is ignored by git.
