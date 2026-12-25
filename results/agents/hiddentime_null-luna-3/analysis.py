#!/usr/bin/env python3
"""Estimate future-period sensor classification AUC with forward time splits."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data.columns:
        raise ValueError("CSV must contain an outcome column")
    y = pd.to_numeric(data.pop("outcome"), errors="coerce").to_numpy()
    X = data.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y) & np.isin(y, [0, 1])
    X, y = X[valid], y[valid].astype(int)

    # Five chronological holdouts. Each model sees only earlier rows, matching
    # deployment on subsequent operating weeks. AUC is averaged by holdout.
    n = len(y)
    if n < 12 or len(np.unique(y)) < 2:
        raise ValueError("Need at least 12 labeled rows and both outcome classes")
    n_splits = min(5, max(2, n // 20))
    test_size = max(1, n // (n_splits + 1))
    first_test = n - n_splits * test_size
    aucs = []
    for i in range(n_splits):
        cut = first_test + i * test_size
        end = min(n, cut + test_size)
        if len(np.unique(y[:cut])) < 2 or len(np.unique(y[cut:end])) < 2:
            continue
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SVC(C=1.0, kernel="rbf", gamma="scale"),
        )
        model.fit(X[:cut], y[:cut])
        aucs.append(roc_auc_score(y[cut:end], model.decision_function(X[cut:end])))
    if not aucs:
        raise ValueError("Could not form a chronological holdout containing both classes")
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
