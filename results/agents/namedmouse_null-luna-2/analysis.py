#!/usr/bin/env python3
"""Estimate mouse-level protein classifier AUC with repeated cross-validation."""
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


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    features = [c for c in data.columns if c.startswith("feature_")]
    if not features or "mouse_id" not in data or "outcome" not in data:
        raise ValueError("Input must contain mouse_id, outcome, and feature_* columns")
    # One prediction unit per mouse. Averaging technical/repeated measurements
    # prevents the same animal from leaking across train and validation folds.
    mice = data.groupby("mouse_id", sort=True)
    X = mice[features].mean()
    y = mice["outcome"].first().astype(int)
    if mice["outcome"].nunique().max() != 1:
        raise ValueError("Each mouse must have a single outcome")
    if y.nunique() != 2 or y.value_counts().min() < 2:
        raise ValueError("Need at least two mice in each outcome class")

    folds = min(5, int(y.value_counts().min()))
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=10, random_state=2026)
    aucs = []
    splits = list(cv.split(X, y))
    for start in range(0, len(splits), folds):
        pred = np.empty(len(y), dtype=float)
        for train, test in splits[start : start + folds]:
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=2000, solver="liblinear", random_state=2026),
            )
            model.fit(X.iloc[train], y.iloc[train])
            pred[test] = model.predict_proba(X.iloc[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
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
