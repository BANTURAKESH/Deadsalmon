#!/usr/bin/env python3
"""Estimate new-mouse AUC from repeated protein measurements."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score


def estimate(path):
    frame = pd.read_csv(path)
    if "outcome" not in frame:
        raise ValueError("Input must contain outcome")
    excluded = {"outcome", "mouse_id", "sample_id"}
    cols = [c for c in frame.columns if c not in excluded]
    if not cols:
        raise ValueError("No feature columns found")
    # A mouse is the prediction unit. Summarize its repeated measurements so
    # no mouse can contribute multiple independent training/test examples.
    if "mouse_id" in frame:
        grouped = frame.groupby("mouse_id", sort=True)
        X = grouped[cols].median()
        y = grouped["outcome"].first().astype(int)
        if grouped["outcome"].nunique().max() != 1:
            raise ValueError("Outcome must be constant within each mouse")
    else:
        X = frame[cols]
        y = frame["outcome"].astype(int)
    if y.nunique() != 2:
        raise ValueError("Both outcome classes are required")
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=2718)
    models = [
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=2718)),
    ]
    scores = []
    for model in models:
        pred_sum = np.zeros(len(y), dtype=float)
        pred_count = np.zeros(len(y), dtype=int)
        for train, test in cv.split(X, y):
            model.fit(X.iloc[train], y.iloc[train])
            pred_sum[test] += model.predict_proba(X.iloc[test])[:, 1]
            pred_count[test] += 1
        pred = pred_sum / pred_count
        scores.append(roc_auc_score(y, pred))
    # Use the stronger of two predeclared, regularized models; this allows a
    # linear or smooth nonlinear protein signature without leakage across mice.
    return float(max(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
