#!/usr/bin/env python3
"""Estimate out-of-sample ROC AUC from acoustic features."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    columns = [c for c in data.columns if c.startswith("feature_")]
    if not columns:
        raise ValueError("No feature_ columns found")
    X = data[columns].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    k = min(50, X.shape[1])
    scores = []
    # All preprocessing and feature selection are fit on training folds only.
    # Repetition reduces dependence on one arbitrary split.
    for repeat in range(10):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=104 + repeat)
        for train, test in cv.split(X, y):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                SelectKBest(score_func=f_classif, k=k),
                LogisticRegression(C=0.1, max_iter=2000, solver="liblinear"),
            )
            model.fit(X.iloc[train], y[train])
            probability = model.predict_proba(X.iloc[test])[:, 1]
            scores.append(roc_auc_score(y[test], probability))
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
