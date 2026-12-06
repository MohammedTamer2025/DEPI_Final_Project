"""Smoke test of the contracts. Run after prepare_clean_data.py and train_model.py:

    python scripts_folder/tests/smoke_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEMO_DIR, TARGET  # noqa: E402
from src.data import load_processed, validate_schema  # noqa: E402
from src.decision import decide, threshold_sweep  # noqa: E402
from src.explain import explain  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.model import predict_proba  # noqa: E402

demo = pd.read_csv(DEMO_DIR / "demo_2000.csv", low_memory=False)

ok, report = validate_schema(demo)
assert ok, report
bad_ok, bad_report = validate_schema(demo.drop(columns=["TransactionAmt"]))
assert not bad_ok and bad_report["missing_required"] == ["TransactionAmt"]
print("validate_schema: OK", {k: report[k] for k in ("n_rows", "n_columns")})

proba = predict_proba(demo.drop(columns=[TARGET]))
assert proba.shape == (len(demo),) and np.all((proba >= 0) & (proba <= 1))
print(f"predict_proba: OK  mean={proba.mean():.4f}  max={proba.max():.3f}")

y = demo[TARGET].to_numpy()
m = compute_metrics(y, proba, 0.5)
assert {"precision", "recall", "f1", "pr_auc", "fpr", "tp", "fp", "fn", "tn"} <= set(m)
print("compute_metrics: OK  pr_auc=%.3f" % m["pr_auc"])

d = decide(proba, 0.3)
assert list(d.columns) == ["score", "risk_band", "rank", "flagged"] and d["rank"].min() == 1
sweep = threshold_sweep(y, proba, amount=demo["TransactionAmt"])
assert {"threshold", "tp", "fp", "fn", "tn", "precision", "recall", "cost"} <= set(sweep.columns)
print("decide / threshold_sweep: OK")

top = demo.index[np.argsort(-proba)[:3]]
ex = explain(demo.drop(columns=[TARGET]), top, top_k=10)
assert list(ex.columns) == ["row_id", "feature", "value", "shap_value"] and len(ex) == 30
print("explain: OK")

X, y_all, splits = load_processed()
assert len(X) == len(y_all) == sum(len(v) for v in splits.values())
print("load_processed: OK", {k: len(v) for k, v in splits.items()})
print("ALL SMOKE TESTS PASSED")
