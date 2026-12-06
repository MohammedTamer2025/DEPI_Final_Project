"""Evaluation metrics. `compute_metrics` is the M3 contract."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             fbeta_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from .config import PRECISION_TARGET, TOP_K_FRACTION


def threshold_for_f2(y_true, scores, beta: float = 2.0) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    p, r = precision[:-1], recall[:-1]
    fbeta = (1 + beta ** 2) * p * r / (beta ** 2 * p + r + 1e-12)
    return float(thresholds[int(np.nanargmax(fbeta))])


def threshold_for_precision(y_true, scores, target: float = PRECISION_TARGET) -> float:
    precision, _, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    mask = precision[:-1] >= target
    if not mask.any():
        return float(thresholds[int(np.nanargmax(precision[:-1]))])
    return float(thresholds[mask].min())


def recall_at_precision(y_true, scores, target: float = PRECISION_TARGET) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    mask = precision[:-1] >= target
    if not mask.any():
        return 0.0
    return float(recall[:-1][mask].max())


def compute_metrics(y_true, proba, threshold: float) -> dict:
    """Contract: dict with precision, recall, f1, pr_auc, fpr, tp, fp, fn, tn (plus extras)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    k = max(1, int(len(proba) * TOP_K_FRACTION))
    top_idx = np.argsort(proba)[-k:]
    has_both = len(np.unique(y_true)) == 2

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, proba)) if has_both else float("nan"),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        # extras used by the notebooks
        "roc_auc": float(roc_auc_score(y_true, proba)) if has_both else float("nan"),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "brier": float(brier_score_loss(y_true, np.clip(proba, 0, 1))),
        "accuracy": float((y_pred == y_true).mean()),
        "n_flagged": int(y_pred.sum()),
        "fp_per_1000": float(fp / len(y_true) * 1000),
        "recall_at_precision_80": recall_at_precision(y_true, proba),
        "top_1pct_precision": float(y_true[top_idx].mean()),
    }
