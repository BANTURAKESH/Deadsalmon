#!/usr/bin/env python3
"""Estimate voice-feature discrimination with repeated stratified cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate(path):
    data = pd.read_csv(path)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    cols = [c for c in data.columns if c.startswith("feature_")]
    if not cols or len(np.unique(y)) != 2:
        raise ValueError("Input needs feature_* columns and both outcome classes")
    x = data[cols].apply(pd.to_numeric, errors="coerce")
    # Repeated held-out folds reduce dependence on any one split. All preprocessing
    # is fitted inside each training fold; the recording identifier is never used.
    fold_scores = []
    for seed in (31, 47, 59, 71, 83):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(x, y):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.01, max_iter=2000, solver="liblinear"),
            )
            model.fit(x.iloc[train], y[train])
            pred[test] = model.decision_function(x.iloc[test])
        fold_scores.append(roc_auc_score(y, pred))
    return float(np.mean(fold_scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
