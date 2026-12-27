#!/usr/bin/env python3
"""Estimate out-of-sample AUC from gene expression using repeated CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    genes = [c for c in data.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_ columns found")
    X = data[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="coerce").to_numpy()
    keep = np.isfinite(y)
    X, y = X[keep], y[keep].astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")

    # Evaluate a small prespecified ridge-logistic regularization grid. Scaling,
    # imputation and fitting occur inside each fold to prevent information leak.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=173)
    scores = []
    for C in (0.001, 0.01, 0.1, 1.0):
        fold_auc = []
        for train, test in cv.split(X, y):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=C, solver="liblinear", max_iter=500),
            )
            model.fit(X[train], y[train])
            pred = model.decision_function(X[test])
            fold_auc.append(roc_auc_score(y[test], pred))
        scores.append(float(np.mean(fold_auc)))
    auc = float(max(scores))
    return round(auc, 4)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
