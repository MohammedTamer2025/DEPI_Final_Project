"""Turn the under-sampled model's scores into probabilities that match real fraud rates."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """Logistic regression on the logit of the raw score, fitted on VALIDATION only.

    Under-sampling shifts the base rate; in logit space that is (almost) a constant
    offset, which this model learns. The ranking of the scores never changes.
    """

    def fit(self, scores, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000)
        self.lr_.fit(_logit(scores).reshape(-1, 1), np.asarray(y))
        return self

    def predict(self, scores) -> np.ndarray:
        return self.lr_.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
