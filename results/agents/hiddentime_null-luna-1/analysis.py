#!/usr/bin/env python3
"""Estimate future-week sensor AUC with expanding-window validation."""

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
    data = pd.read_csv(path)
    if "outcome" not in data.columns:
        raise ValueError("Input CSV must contain an 'outcome' column")
    y = data["outcome"].to_numpy()
    X = data.drop(columns=["outcome"]).to_numpy(dtype=float)

    # Each test fold is a later contiguous block. Training only uses earlier
    # rows, matching deployment to future operating weeks and preventing
    # information from a later period leaking into training.
    n = len(y)
    n_splits = min(5, max(2, n // 30))
    test_size = n // (n_splits + 1)
    first_test = n - n_splits * test_size
    scores = []
    for fold in range(n_splits):
        start = first_test + fold * test_size
        end = min(start + test_size, n)
        if start == 0 or np.unique(y[:start]).size < 2 or np.unique(y[start:end]).size < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, solver="liblinear"),
        )
        model.fit(X[:start], y[:start])
        scores.append(roc_auc_score(y[start:end], model.predict_proba(X[start:end])[:, 1]))
    if not scores:
        raise ValueError("Not enough labeled rows for forward AUC validation")
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")


if __name__ == "__main__":
    main()
