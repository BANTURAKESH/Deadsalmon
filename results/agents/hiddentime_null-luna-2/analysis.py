#!/usr/bin/env python3
"""Estimate sensor discrimination on unseen operating weeks.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
Rows are treated as ordered, with consecutive groups of 30 rows representing
weeks (the supplied data contains 600 readings and no explicit week column).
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


def estimate(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("CSV must contain outcome")
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    sensors = data.drop(columns=["outcome"]).select_dtypes(include=[np.number])
    X = sensors.to_numpy(dtype=float)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both 0 and 1")

    # The data documentation gives 600 readings from one pump but no date/week
    # field. Use ordered 30-reading blocks, and validate by contiguous blocks.
    block_size = 30
    groups = np.arange(len(y)) // block_size
    unique_groups = np.unique(groups)
    # Expanding-window validation best represents predicting future weeks.
    # Start after 40% of the weeks, then predict the next one or two weeks.
    n_groups = len(unique_groups)
    first_test = max(2, int(np.ceil(0.4 * n_groups)))
    predictions = np.full(len(y), np.nan)
    for test_group in range(first_test, n_groups):
        train_idx = np.flatnonzero(groups < test_group)
        test_idx = np.flatnonzero(groups == test_group)
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        # Strong shrinkage is suitable for 120 correlated sensors and modest
        # sample size. Scaling and imputation are fit only on past data.
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.03, max_iter=1500, solver="liblinear"),
        )
        model.fit(X[train_idx], y[train_idx])
        predictions[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    valid = np.isfinite(predictions)
    if valid.sum() < 20 or len(np.unique(y[valid])) < 2:
        raise ValueError("not enough valid held-out weeks to estimate AUC")
    return float(roc_auc_score(y[valid], predictions[valid]))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
