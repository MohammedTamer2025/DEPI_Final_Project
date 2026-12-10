"""M3 evaluation: metrics table, PR curve, calibration check, error analysis.

Input : reports/predictions_valid.csv, reports/predictions_holdout.csv
        (written by train_model.py; swap in the final model's files later)
        data/cleaned/holdout_cleaned.csv (only a few columns, for error reading)
Output: reports/metrics_table.csv
        reports/figures/pr_curve_holdout.png, reliability_holdout.png
        reports/error_analysis_fp.csv, reports/error_analysis_fn.csv

The operating threshold is chosen on VALIDATION by minimum cost
(cost_assumptions.md: missed fraud = amount, review = 5) and then applied to
the holdout once, without re-picking. The F2 threshold stored by train_model.py
is reported alongside for comparison.

Run from the repository root:

    python scripts_folder/scripts/machine_learning/evaluate_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import CLEAN_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, TARGET  # noqa: E402
from src.decision import choose_threshold_by_cost  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402


def load_predictions(name: str) -> pd.DataFrame:
    df = pd.read_csv(REPORTS_DIR / f"predictions_{name}.csv", low_memory=False)
    return df


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    valid = load_predictions("valid")
    holdout = load_predictions("holdout")

    y_v = valid[TARGET].to_numpy()
    p_v = valid["proba_calibrated"].to_numpy(dtype=float)
    a_v = valid["TransactionAmt"].to_numpy(dtype=float)
    y_h = holdout[TARGET].to_numpy()
    p_h = holdout["proba_calibrated"].to_numpy(dtype=float)
    r_h = holdout["score_raw"].to_numpy(dtype=float)
    a_h = holdout["TransactionAmt"].to_numpy(dtype=float)

    thr_cost, _ = choose_threshold_by_cost(y_v, p_v, amount=a_v)

    cfg_path = MODELS_DIR / "final_config.json"  # final model wins when present
    if not cfg_path.exists():
        cfg_path = MODELS_DIR / "champion_config.json"
    thr_f2 = None
    if cfg_path.exists():
        thr_f2 = json.loads(cfg_path.read_text(encoding="utf-8")).get("threshold_f2_calibrated")

    rows = [
        {"split": "valid", "score": "calibrated", "threshold_rule": "min_cost_on_valid",
         **compute_metrics(y_v, p_v, thr_cost)},
        {"split": "holdout", "score": "calibrated", "threshold_rule": "min_cost_on_valid",
         **compute_metrics(y_h, p_h, thr_cost)},
        {"split": "holdout", "score": "raw", "threshold_rule": "min_cost_on_valid_calibrated_value",
         **compute_metrics(y_h, r_h, thr_cost)},
    ]
    if thr_f2 is not None:
        rows.append({"split": "holdout", "score": "calibrated", "threshold_rule": "f2_on_valid",
                     **compute_metrics(y_h, p_h, float(thr_f2))})
    table = pd.DataFrame(rows)
    keep = ["split", "score", "threshold_rule", "precision", "recall", "f1", "pr_auc",
            "roc_auc", "fpr", "tp", "fp", "fn", "tn", "brier"]
    table[keep].to_csv(REPORTS_DIR / "metrics_table.csv", index=False)
    print(table[keep].to_string(index=False))
    print(f"\nchosen threshold (min cost on validation): {thr_cost:.6f}")
    if thr_f2 is not None:
        print(f"F2 threshold from train_model.py (comparison only): {float(thr_f2):.6f}")

    # --- PR curve (holdout, calibrated) ---
    precision, recall, _ = precision_recall_curve(y_h, p_h)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {compute_metrics(y_h, p_h, thr_cost)['pr_auc']:.4f}")
    plt.axhline(y_h.mean(), color="gray", linestyle="--", label="random baseline")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend()
    plt.title("Precision-Recall curve - holdout (calibrated)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pr_curve_holdout.png", dpi=150)
    plt.close()

    # --- calibration check (holdout) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in [("raw", r_h), ("calibrated", p_h)]:
        frac_pos, mean_pred = calibration_curve(y_h, np.clip(scores, 0, 1), n_bins=10, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{name} (Brier={brier_score_loss(y_h, np.clip(scores,0,1)):.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed fraud rate")
    ax.set_title("Reliability curve - holdout"); ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "reliability_holdout.png", dpi=150)
    plt.close()

    # --- error analysis ---
    cols = ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "tx_hour", "card4", "card6"]
    extra = pd.read_csv(CLEAN_DIR / "holdout_cleaned.csv", usecols=lambda c: c in cols, low_memory=False)
    h = holdout.merge(extra, on="TransactionID", how="left", suffixes=("", "_clean"))
    flag = p_h >= thr_cost
    fp = h[(y_h == 0) & flag].assign(error="false_positive").sort_values("proba_calibrated", ascending=False)
    fn = h[(y_h == 1) & ~flag].assign(error="false_negative").sort_values("proba_calibrated")
    fp.head(50).to_csv(REPORTS_DIR / "error_analysis_fp.csv", index=False)
    fn.head(50).to_csv(REPORTS_DIR / "error_analysis_fn.csv", index=False)
    print(f"\nfalse positives on holdout: {len(fp)} | false negatives: {len(fn)}")
    if len(fp):
        print(f"FP median amount={fp['TransactionAmt'].median():.1f} mean score={fp['proba_calibrated'].mean():.3f}")
    if len(fn):
        print(f"FN median amount={fn['TransactionAmt'].median():.1f} mean score={fn['proba_calibrated'].mean():.3f}")
    print("wrote reports/metrics_table.csv, reports/figures/pr_curve_holdout.png, "
          "reports/figures/reliability_holdout.png, reports/error_analysis_{fp,fn}.csv")


if __name__ == "__main__":
    main()
