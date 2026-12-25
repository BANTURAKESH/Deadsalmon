"""Estimate how well blood small-molecule levels predict `outcome` in new people.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
* Features: every column named feature_*  (log2 levels; 0 = not detected).
* Non-detects (0 or NaN) are filled per feature with (lowest detected level in the
  TRAINING fold - 1). This is learned inside each fold, so no test-fold information
  is used.
* Model: standardise -> L2-penalised logistic regression (C=0.1).
* Estimate: repeated stratified 5-fold cross-validation (5 repeats, seed 0). The
  reported AUC is the mean of the per-fold held-out AUCs across all 25 folds.
  That is the expected AUC on new people drawn from the same population.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

C_REG = 0.1
N_SPLITS = 5
N_REPEATS = 5
SEED = 0


class NonDetectFill(BaseEstimator, TransformerMixin):
    """Replace non-detects (<=0 or NaN) with a per-feature value below the detected range."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.fill_ = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            col = X[:, j]
            det = col[(col > 0) & np.isfinite(col)]
            self.fill_[j] = det.min() - 1.0 if det.size else 0.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        bad = ~(X > 0) | ~np.isfinite(X)
        X[bad] = np.broadcast_to(self.fill_, X.shape)[bad]
        return X


def make_model():
    return make_pipeline(
        NonDetectFill(),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    feat_cols = [c for c in df.columns if c.startswith("feature_")]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    fold_aucs = []
    for tr, te in cv.split(X, y):
        model = make_model()
        model.fit(X[tr], y[tr])
        fold_aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))

    auc = float(np.mean(fold_aucs))
    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
