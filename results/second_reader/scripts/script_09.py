#!/usr/bin/env python3
"""Estimate image-feature classification AUC with repeated stratified CV."""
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


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        raise ValueError("Input must contain feature_ columns")
    keep = data["outcome"].notna()
    X = data.loc[keep, feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data.loc[keep, "outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both classes, encoded as 0 and 1")

    # A regularized linear model is stable with many correlated image features.
    # Each preprocessing step is fit inside each training fold.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=2026)
    aucs = []
    for train, test in cv.split(X, y):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"),
        )
        model.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
    return float(np.mean(aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
