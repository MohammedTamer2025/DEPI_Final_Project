"""Reference versions of the M4 contracts. M4 owns and extends these."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_COST_CFG = {
    "review_cost": 5.0,            # assumption: cost of one manual review (currency units)
    "fraud_cost_fixed": 100.0,     # assumption: loss of a missed fraud when no amount is given
    "medium_fraction": 0.5,        # Medium band starts at this fraction of the threshold
}


def decide(proba, threshold: float, cost_cfg: dict | None = None) -> pd.DataFrame:
    """score, risk_band (Low/Medium/High), rank (1 = riskiest), flagged."""
    cfg = {**DEFAULT_COST_CFG, **(cost_cfg or {})}
    proba = np.asarray(proba, dtype=float)
    medium_cut = threshold * cfg["medium_fraction"]
    band = np.where(proba >= threshold, "High", np.where(proba >= medium_cut, "Medium", "Low"))
    rank = (-proba).argsort(kind="stable").argsort(kind="stable") + 1
    return pd.DataFrame({"score": proba, "risk_band": band, "rank": rank,
                         "flagged": proba >= threshold})


def threshold_sweep(y_true, proba, cost_cfg: dict | None = None, amount=None,
                    n_thresholds: int = 99) -> pd.DataFrame:
    """For each threshold: confusion counts, precision, recall and total cost.

    cost = missed frauds (their amount, or fraud_cost_fixed) + review_cost per flagged row.
    """
    cfg = {**DEFAULT_COST_CFG, **(cost_cfg or {})}
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    loss = np.asarray(amount, dtype=float) if amount is not None else np.full(len(y), cfg["fraud_cost_fixed"])

    rows = []
    for t in np.unique(np.quantile(p, np.linspace(0.0, 0.999, n_thresholds))):
        flag = p >= t
        tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum())
        fn = int((~flag & (y == 1)).sum()); tn = int((~flag & (y == 0)).sum())
        cost = float(loss[(~flag) & (y == 1)].sum() + cfg["review_cost"] * flag.sum())
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": tp / (tp + fp) if tp + fp else 0.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0, "cost": cost})
    return pd.DataFrame(rows)
