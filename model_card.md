# Model Card — LightGBM Fraud Detection

## 1. Model Overview
- **Model:** LightGBM Classifier
- **Task:** Binary Classification
- **Target:** `isFraud`
- **Champion:** `LGBM_010_Subsampling`

## 2. Dataset and Splitting
- **Dataset:** IEEE-CIS Fraud Detection
- **Split strategy:** Chronological 70% / 10% / 20%
- **Final training data:** Train + Validation
- **Holdout:** Kept separate and not used for training.
- **Test used for training:** No

## 3. Features
- **Number of features:** 455
- Features include transaction information, identity information, time-based features, missingness indicators, historical behavior, and amount residual features.
- Preprocessing and feature alignment are handled inside the inference pipeline.

## 4. Training Configuration

| Parameter | Value |
|---|---:|
| `objective` | binary |
| `n_estimators` | 4000 |
| `learning_rate` | 0.05 |
| `num_leaves` | 63 |
| `max_depth` | 12 |
| `min_child_samples` | 100 |
| `reg_lambda` | 5.0 |
| `colsample_bytree` | 0.8 |
| `subsample` | 0.8 |
| `subsample_freq` | 1 |
| `scale_pos_weight` | 27.4615 |
| `random_state` | 42 |
| `n_jobs` | -1 |

## 5. Model Selection
- **Champion experiment:** `LGBM_010_Subsampling`
- **Validation Average Precision (AP):** 0.6660
- The champion was selected using Validation AP.
- The best XGBoost experiment achieved Validation AP of approximately 0.6499.
- The reported Validation AP is the model-selection result, not a final Holdout evaluation.

## 6. Inference
- **Interface:** `predict_proba(raw_df)`
- Returns one fraud probability per input transaction.
- Preprocessing is included in the inference pipeline.
- Input should be cleaned transaction data before model-specific preprocessing.
- Tested on the full Validation set:
  - Predictions: 59,054
  - Output shape: `(59054,)`
  - All predictions are finite and within [0, 1].
  
  ### Inference Performance

- Validation samples: 59,054
- Batch size: 10,000
- Benchmark runs: 5 (after warm-up)
- Average inference time: 5.133 seconds
- Median inference time: 4.989 seconds
- Average latency per transaction: 0.0869 ms
- Throughput: 11,504 transactions/second

The benchmark measures the complete `predict_proba` pipeline, including preprocessing and model inference.

## 7. Limitations and Considerations
- The model reached the 4,000-estimator limit.
- Training AP was close to 1.0 while Validation AP was 0.6660, indicating a potential overfitting gap.
- Performance should be evaluated on the untouched Holdout set before making claims about generalization.
- The classification threshold should be selected separately based on the intended business trade-off between catching fraud and false alarms.

