"""Estimate how well the protein profile predicts the genetic condition (`outcome`).

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Approach
- Each mouse contributes many rows (measurements), and `outcome` is constant within a
  mouse, so the effective sample size is the number of mice, not rows. All validation
  therefore splits by `mouse_id`: no mouse ever appears in both training and test folds.
- Model: median imputation -> standardisation -> L2 logistic regression (C=0.1). A
  deliberately simple, regularised model, chosen before looking at the test metric.
- Estimate: out-of-fold ROC AUC over row-level predictions from 5-fold
  StratifiedGroupKFold, averaged over several random fold assignments to reduce
  split-to-split noise. Each row is predicted by a model that never saw its mouse.
- Output: {"auc": <number>} written to OUTPUT.json.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 10
C_REG = 0.1


def make_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=C_REG, max_iter=5000),
    )


def grouped_oof_auc(X, y, groups, n_repeats=N_REPEATS):
    """Mean over repeats of the pooled out-of-fold AUC (every row predicted once per repeat)."""
    aucs = []
    for seed in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        oof = np.full(len(y), np.nan)
        for tr, te in cv.split(X, y, groups):
            model = make_model()
            model.fit(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y, oof))
    return float(np.mean(aucs))


def main(input_path, output_path):
    df = pd.read_csv(input_path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("no feature_* columns found")
    if "outcome" not in df or "mouse_id" not in df:
        raise ValueError("input must contain 'outcome' and 'mouse_id' columns")

    df = df.dropna(subset=["outcome"])
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["outcome"].astype(int).to_numpy()
    groups = df["mouse_id"].to_numpy()

    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class")

    auc = grouped_oof_auc(X, y, groups)
    with open(output_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
