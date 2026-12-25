#!/usr/bin/env python3
"""Estimate held-out AUC for protein features in a CSV with outcome labels."""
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


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    y = data["outcome"].to_numpy()
    # Only protein feature columns are predictors; identifiers must not leak.
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols:
        feature_cols = [c for c in data.columns if c not in ("outcome", "sample_id")]
    X = data[feature_cols].apply(pd.to_numeric, errors="coerce")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Regularized linear discrimination is stable for correlated protein panels;
    # repeated folds reduce sensitivity to a particular train/test partition.
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, solver="liblinear", random_state=17),
    )
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2026)
    scores = []
    for train, test in cv.split(X, y):
        model.fit(X.iloc[train], y[train])
        scores.append(roc_auc_score(y[test], model.predict_proba(X.iloc[test])[:, 1]))
    auc = float(np.mean(scores))
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
