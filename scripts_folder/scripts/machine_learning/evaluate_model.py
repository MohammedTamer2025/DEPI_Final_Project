"""M3 evaluation: metrics table, PR curve, calibration check, error analysis.

Input : <run-dir>/reports/predictions_{valid,holdout}.csv   (from train_ensemble.py)
        <run-dir>/models/ensemble_config.json
        <data-dir>/holdout_cleaned.csv (a few columns, for error reading)
Output: <run-dir>/reports/metrics_table.csv
        <run-dir>/reports/figures/{pr_curve_holdout,roc_curve_holdout,reliability_holdout}.png
        <run-dir>/reports/error_analysis_{fp,fn}.csv

The operating threshold is chosen on VALIDATION by minimum cost
(cost_assumptions.md: missed fraud = amount, review = 5) and then applied to
the holdout once, without re-picking. Capacity-1% and F2 thresholds are reported
alongside for comparison.

Run from the repository root:

    python scripts_folder/scripts/machine_learning/evaluate_model.py

Evaluate a legacy/reproduction run:

    python scripts_folder/scripts/machine_learning/evaluate_model.py \
        --run-dir runs/legacy_cleaned --data-dir path/to/old/cleaned
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (brier_score_loss, precision_recall_curve, roc_auc_score,
                             roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import TARGET  # noqa: E402
from src.decision import choose_threshold_by_cost, threshold_for_capacity  # noqa: E402
from src.metrics import compute_metrics, threshold_for_f2  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=PROJECT_ROOT,
                   help="folder holding models/ and reports/ from train_ensemble.py")
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "cleaned",
                   help="folder containing holdout_cleaned.csv")
    return p.parse_args()


def load_config(models_dir: Path) -> dict:
    for name in ("ensemble_config.json", "final_config.json", "champion_config.json"):
        path = models_dir / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> None:
    args = parse_args()
    reports_dir = args.run_dir.resolve() / "reports"
    models_dir = args.run_dir.resolve() / "models"
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    valid = pd.read_csv(reports_dir / "predictions_valid.csv", low_memory=False)
    holdout = pd.read_csv(reports_dir / "predictions_holdout.csv", low_memory=False)
    cfg = load_config(models_dir)

    y_v = valid[TARGET].to_numpy()
    p_v = valid["proba_calibrated"].to_numpy(dtype=float)
    a_v = valid["TransactionAmt"].to_numpy(dtype=float)
    y_h = holdout[TARGET].to_numpy()
    p_h = holdout["proba_calibrated"].to_numpy(dtype=float)
    r_h = holdout["score_raw"].to_numpy(dtype=float)

    thr_cost, _ = choose_threshold_by_cost(y_v, p_v, amount=a_v)
    thr_cap = float(cfg.get("thresholds", {}).get("capacity_1pct",
                                                  threshold_for_capacity(p_v, 0.01)))
    thr_f2 = cfg.get("thresholds", {}).get("f2", cfg.get("threshold_f2_calibrated"))
    if thr_f2 is None:
        thr_f2 = threshold_for_f2(y_v, p_v)
    thr_f2 = float(thr_f2)

    rows = [
        {"split": "valid", "score": "calibrated", "threshold_rule": "min_cost_on_valid",
         **compute_metrics(y_v, p_v, thr_cost)},
        {"split": "holdout", "score": "calibrated", "threshold_rule": "min_cost_on_valid",
         **compute_metrics(y_h, p_h, thr_cost)},
        {"split": "holdout", "score": "calibrated", "threshold_rule": "capacity_1pct_on_valid",
         **compute_metrics(y_h, p_h, thr_cap)},
        {"split": "holdout", "score": "calibrated", "threshold_rule": "f2_on_valid",
         **compute_metrics(y_h, p_h, thr_f2)},
    ]
    table = pd.DataFrame(rows)
    keep = ["split", "score", "threshold_rule", "threshold", "precision", "recall", "f1",
            "pr_auc", "roc_auc", "fpr", "tp", "fp", "fn", "tn", "brier"]
    table[keep].to_csv(reports_dir / "metrics_table.csv", index=False)
    print(table[keep].to_string(index=False))
    print(f"\nthresholds from validation: min_cost={thr_cost:.6f} "
          f"capacity_1pct={thr_cap:.6f} f2={thr_f2:.6f}")

    # --- PR curve (holdout, calibrated) ---
    precision, recall, _ = precision_recall_curve(y_h, p_h)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {compute_metrics(y_h, p_h, thr_cost)['pr_auc']:.4f}")
    plt.axhline(y_h.mean(), color="gray", linestyle="--", label="random baseline")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend()
    plt.title("Precision-Recall curve - holdout (calibrated)")
    plt.tight_layout()
    plt.savefig(figures_dir / "pr_curve_holdout.png", dpi=150)
    plt.close()

    # --- ROC curve (holdout, calibrated) ---
    fpr, tpr, _ = roc_curve(y_h, p_h)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(y_h, p_h):.4f}")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="random baseline")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend()
    plt.title("ROC curve - holdout (calibrated)")
    plt.tight_layout()
    plt.savefig(figures_dir / "roc_curve_holdout.png", dpi=150)
    plt.close()

    # --- calibration check (holdout) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in [("raw", r_h), ("calibrated", p_h)]:
        frac_pos, mean_pred = calibration_curve(y_h, np.clip(scores, 0, 1), n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o",
                label=f"{name} (Brier={brier_score_loss(y_h, np.clip(scores, 0, 1)):.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraud rate")
    ax.set_title("Reliability curve - holdout"); ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "reliability_holdout.png", dpi=150)
    plt.close()

    # --- error analysis ---
    cols = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "tx_hour", "card4", "card6"]
    extra = pd.read_csv(args.data_dir.resolve() / "holdout_cleaned.csv",
                        usecols=lambda c: c in cols, low_memory=False)
    h = holdout.merge(extra, on="TransactionID", how="left", suffixes=("", "_clean"))
    flag = p_h >= thr_cost
    fp = h[(y_h == 0) & flag].assign(error="false_positive").sort_values("proba_calibrated", ascending=False)
    fn = h[(y_h == 1) & ~flag].assign(error="false_negative").sort_values("proba_calibrated")
    fp.head(50).to_csv(reports_dir / "error_analysis_fp.csv", index=False)
    fn.head(50).to_csv(reports_dir / "error_analysis_fn.csv", index=False)
    print(f"\nfalse positives on holdout: {len(fp)} | false negatives: {len(fn)}")
    if len(fp):
        print(f"FP median amount={fp['TransactionAmt'].median():.1f} mean score={fp['proba_calibrated'].mean():.3f}")
    if len(fn):
        print(f"FN median amount={fn['TransactionAmt'].median():.1f} mean score={fn['proba_calibrated'].mean():.3f}")
    print(f"wrote {reports_dir}/metrics_table.csv, {figures_dir}/pr_curve_holdout.png, "
          f"{figures_dir}/roc_curve_holdout.png, "
          f"{figures_dir}/reliability_holdout.png, {reports_dir}/error_analysis_{{fp,fn}}.csv")


if __name__ == "__main__":
    main()
