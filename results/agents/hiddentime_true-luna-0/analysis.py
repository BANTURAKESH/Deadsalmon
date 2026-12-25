#!/usr/bin/env python3
"""Estimate future-period AUC from ordered pump readings.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
Rows are assumed to be in operation-time order. The 20-row test block is
intended to represent one week (600 readings = 30 weeks in the supplied data).
Each block is scored by a model trained only on earlier rows.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    frame = pd.read_csv(path)
    if "outcome" not in frame:
        raise ValueError("Input CSV must contain an 'outcome' column")
    y = pd.to_numeric(frame["outcome"], errors="raise").to_numpy()
    X = frame.drop(columns=["outcome"]).apply(pd.to_numeric, errors="coerce").to_numpy()
    if len(y) < 60 or len(np.unique(y)) != 2:
        raise ValueError("Need at least 60 rows and both outcome classes")

    # Reserve the first 40% as initial training history, then evaluate each
    # subsequent 20-reading period using only data available before it.
    start = max(40, int(np.floor(0.40 * len(y))))
    scores, labels = [], []
    for left in range(start, len(y), 20):
        right = min(left + 20, len(y))
        if np.unique(y[left:right]).size < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=0),
        )
        model.fit(X[:left], y[:left])
        scores.extend(model.predict_proba(X[left:right])[:, 1])
        labels.extend(y[left:right])
    if len(np.unique(labels)) != 2:
        raise ValueError("Forward test periods do not contain both outcome classes")
    return float(roc_auc_score(labels, scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as handle:
        json.dump(result, handle, separators=(",", ":"))
        handle.write("\n")
