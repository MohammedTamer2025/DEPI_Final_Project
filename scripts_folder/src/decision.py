"""M4 contracts: risk bands, threshold choice by cost, capacity and review queue.

`decide` and `threshold_sweep` keep their original contract (the smoke test
asserts their exact columns). The added helpers extend them without breaking
that contract. Cost values are assumptions (see cost_assumptions.md).
"""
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


# ---- M4 extensions -------------------------------------------------------------

def threshold_for_capacity(proba, capacity_fraction: float = 0.01) -> float:
    """Threshold that flags roughly the top `capacity_fraction` of rows.

    Example: capacity_fraction=0.01 means the review team can manually review
    about 1% of transactions, so the riskiest 1% are flagged.
    """
    if not 0 < capacity_fraction < 1:
        raise ValueError("capacity_fraction must be between 0 and 1")
    p = np.asarray(proba, dtype=float)
    return float(np.quantile(p, 1.0 - capacity_fraction))


def choose_threshold_by_cost(y_true, proba, amount=None, cost_cfg: dict | None = None,
                             n_thresholds: int = 99):
    """Pick the threshold with minimum total cost on the given (validation) data.

    Returns (threshold, sweep_df). Fit this on validation only; apply the chosen
    threshold to the holdout without re-picking it there.
    """
    sweep = threshold_sweep(y_true, proba, cost_cfg=cost_cfg, amount=amount,
                            n_thresholds=n_thresholds)
    best = sweep.loc[sweep["cost"].idxmin()]
    return float(best["threshold"]), sweep


def review_queue(proba, amount, threshold: float | None = None,
                 cost_cfg: dict | None = None, limit: int | None = None) -> pd.DataFrame:
    """Investigator queue sorted by expected loss = probability x amount.

    Columns: row_index, score, amount, expected_loss, risk_band, flagged,
    rank_by_expected_loss (1 = review first). If threshold is None, bands are
    computed against the capacity threshold for the top 1%.
    """
    cfg = {**DEFAULT_COST_CFG, **(cost_cfg or {})}
    p = np.asarray(proba, dtype=float)
    amt = np.asarray(amount, dtype=float)
    if len(p) != len(amt):
        raise ValueError("proba and amount must have the same length")
    if threshold is None:
        threshold = threshold_for_capacity(p, cfg.get("capacity_fraction", 0.01))
    dec = decide(p, threshold, cost_cfg=cfg)
    out = pd.DataFrame({
        "row_index": np.arange(len(p)),
        "score": p,
        "amount": amt,
        "expected_loss": p * amt,
        "risk_band": dec["risk_band"].to_numpy(),
        "flagged": dec["flagged"].to_numpy(),
    })
    out = out.sort_values("expected_loss", ascending=False, kind="mergesort").reset_index(drop=True)
    out["rank_by_expected_loss"] = np.arange(1, len(out) + 1)
    if limit is not None:
        out = out.head(limit)
    return out
