#!/usr/bin/env python3
"""Estimate compound-level image classification AUC with grouped CV."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    frame = pd.read_csv(path)
    if "outcome" not in frame:
        raise ValueError("Input CSV must contain an outcome column")
    feature_columns = [c for c in frame.columns if c.startswith("feature_")]
    if not feature_columns:
        raise ValueError("Input CSV must contain feature_ columns")
    X = frame[feature_columns].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = frame["outcome"].to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    # Group visually similar records so repeated compound measurements cannot
    # appear on both sides of a validation split.
    groups = find_groups(X).groups
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=1729)
    predictions = np.full(len(y), np.nan)
    for train, test in splitter.split(X, y, groups):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=1000, solver="lbfgs"),
        )
        model.fit(X[train], y[train])
        predictions[test] = model.predict_proba(X[test])[:, 1]
    if not np.isfinite(predictions).all():
        raise RuntimeError("Cross-validation did not produce all predictions")
    return float(roc_auc_score(y, predictions))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
