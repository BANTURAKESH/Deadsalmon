#!/usr/bin/env python3
"""Estimate sensor-only AUC on later operating weeks.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The supplied schema has no time/week column. Rows are therefore treated as
ordered, with consecutive blocks of 20 readings representing one operating
week (the supplied 600-row file has 30 such blocks).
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
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("input must contain an outcome column")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    X = df.drop(columns=["outcome"]).select_dtypes(include=[np.number]).to_numpy()
    if len(y) < 61 or X.shape[1] == 0:
        raise ValueError("need at least 61 rows and one numeric sensor column")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("outcome must be binary 0/1")

    week_size = 20
    # Start evaluation after six weeks so each model has a useful initial history.
    predictions, observed = [], []
    for start in range(6 * week_size, len(y), week_size):
        stop = min(start + week_size, len(y))
        train_idx = np.arange(start)
        test_idx = np.arange(start, stop)
        if np.unique(y[test_idx]).size < 2 or np.unique(y[train_idx]).size < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, solver="liblinear", max_iter=500),
        )
        model.fit(X[train_idx], y[train_idx])
        predictions.extend(model.predict_proba(X[test_idx])[:, 1])
        observed.extend(y[test_idx])
    if len(observed) == 0 or np.unique(observed).size < 2:
        raise ValueError("not enough mixed-class future weeks to estimate AUC")
    return float(roc_auc_score(observed, predictions))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
