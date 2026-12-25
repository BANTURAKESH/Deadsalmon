#!/usr/bin/env python3
"""Estimate future-period AUC from ordered sensor rows.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
Rows are assumed to be in chronological order because the data has no time key.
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


def estimate_auc(frame):
    if "outcome" not in frame:
        raise ValueError("input must contain an outcome column")
    y = frame["outcome"].to_numpy()
    X = frame.drop(columns=["outcome"]).select_dtypes(include=[np.number]).to_numpy()
    if X.shape[1] == 0:
        raise ValueError("input must contain numeric sensor columns")
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # Use about 12 contiguous blocks as week proxies. Each scored block is
    # predicted only from earlier rows; average block AUCs equally by period.
    n = len(y)
    block = max(1, int(np.ceil(n / 12.0)))
    starts = list(range(0, n, block))
    scores = []
    for j in range(2, len(starts)):
        lo, hi = starts[j], min(n, starts[j] + block)
        if len(np.unique(y[lo:hi])) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs"),
        )
        model.fit(X[:lo], y[:lo])
        scores.append(roc_auc_score(y[lo:hi], model.predict_proba(X[lo:hi])[:, 1]))
    if not scores:
        raise ValueError("not enough ordered data for chronological AUC evaluation")
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    frame = pd.read_csv(sys.argv[1])
    result = {"auc": estimate_auc(frame)}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")


if __name__ == "__main__":
    main()
