"""Unit tests for compute_metrics (M3) and the M4 decision helpers.

Runnable directly (no pytest needed):

    python scripts_folder/tests/test_decision_metrics.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision import (choose_threshold_by_cost, decide, review_queue,  # noqa: E402
                          threshold_for_capacity, threshold_sweep)
from src.metrics import compute_metrics  # noqa: E402

Y = np.array([0, 0, 1, 1, 0, 1])
P = np.array([0.1, 0.4, 0.9, 0.6, 0.2, 0.3])
AMT = np.array([10.0, 20, 30, 40, 50, 60])


def test_compute_metrics_known_values():
    m = compute_metrics(Y, P, 0.5)
    assert {"precision", "recall", "f1", "pr_auc", "fpr", "tp", "fp", "fn", "tn"} <= set(m)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 1, 3)
    assert m["precision"] == 1.0 and abs(m["recall"] - 2 / 3) < 1e-9
    assert abs(m["f1"] - 0.8) < 1e-9 and m["fpr"] == 0.0
    assert 0.9 < m["pr_auc"] < 0.95


def test_decide_contract_columns_and_bands():
    d = decide(P, 0.5)
    assert list(d.columns) == ["score", "risk_band", "rank", "flagged"]  # smoke-test contract
    assert list(d["risk_band"]) == ["Low", "Medium", "High", "High", "Low", "Medium"]
    assert d["rank"].min() == 1 and int(d["flagged"].sum()) == 2


def test_threshold_sweep_cost_recomputation():
    sweep = threshold_sweep(Y, P, amount=AMT)
    assert {"threshold", "tp", "fp", "fn", "tn", "precision", "recall", "cost"} <= set(sweep.columns)
    for _, row in sweep.iterrows():
        flag = P >= row["threshold"]
        expected = float(AMT[(~flag) & (Y == 1)].sum() + 5.0 * flag.sum())  # review_cost = 5 (assumption)
        assert abs(row["cost"] - expected) < 1e-9
        assert row["tp"] + row["fn"] == int(Y.sum())


def test_choose_threshold_by_cost_is_sweep_minimum():
    thr, sweep = choose_threshold_by_cost(Y, P, amount=AMT)
    assert abs(thr - float(sweep.loc[sweep["cost"].idxmin(), "threshold"])) < 1e-12


def test_capacity_threshold_flags_about_one_percent():
    rng = np.random.RandomState(42)
    p = rng.rand(10000)
    thr = threshold_for_capacity(p, 0.01)
    flagged_share = float((p >= thr).mean())
    assert 0.008 < flagged_share < 0.012


def test_review_queue_sorted_by_expected_loss():
    q = review_queue(P, AMT, threshold=0.5)
    losses = q["expected_loss"].to_numpy()
    assert np.all(np.diff(losses) <= 0)  # descending
    assert losses[0] == max(P * AMT)
    assert q["rank_by_expected_loss"].iloc[0] == 1
    assert list(q.columns) == ["row_index", "score", "amount", "expected_loss",
                               "risk_band", "flagged", "rank_by_expected_loss"]


if __name__ == "__main__":
    test_compute_metrics_known_values()
    test_decide_contract_columns_and_bands()
    test_threshold_sweep_cost_recomputation()
    test_choose_threshold_by_cost_is_sweep_minimum()
    test_capacity_threshold_flags_about_one_percent()
    test_review_queue_sorted_by_expected_loss()
    print("ALL DECISION/METRICS TESTS PASSED")
