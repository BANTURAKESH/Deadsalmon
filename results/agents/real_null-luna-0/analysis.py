#!/usr/bin/env python3
"""Estimate out-of-sample AUC from a CSV of voice features and binary outcome."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def estimate_auc(input_path):
    data = pd.read_csv(input_path)
    if "outcome" not in data:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_columns = [c for c in data.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input CSV must contain feature_ columns")

    x = data[feature_columns].apply(pd.to_numeric, errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain exactly two classes")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        SVC(C=1.0, gamma="scale"),
    )
    # Independent shuffled partitions reduce dependence on a single split.
    aucs = []
    for seed in range(50, 55):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = cross_val_predict(
            model, x, y, cv=cv, method="decision_function", n_jobs=1
        )
        aucs.append(roc_auc_score(y, scores))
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
