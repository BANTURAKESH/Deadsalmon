#!/usr/bin/env python3
"""Estimate held-out ROC AUC for image features predicting compound class.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold


def estimate_auc(path):
    frame = pd.read_csv(path)
    if "outcome" not in frame:
        raise ValueError("Input CSV must contain an 'outcome' column")
    feature_cols = [c for c in frame.columns if c.startswith("feature_")]
    if not feature_cols:
        feature_cols = [c for c in frame.columns if c not in ("outcome", "sample_id")]
    if not feature_cols:
        raise ValueError("No feature columns found")

    y = pd.to_numeric(frame["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("'outcome' must contain exactly two classes")
    x = frame[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    x[~np.isfinite(x)] = np.nan

    # Repeated stratified folds provide a less noisy estimate than one split.
    # Clip extreme measurement artifacts using training-fold quantiles only.
    n_splits = min(5, int(np.bincount(pd.factorize(y)[0]).min()))
    if n_splits < 2:
        raise ValueError("At least two examples per outcome class are required")
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=5, random_state=42)
    fold_aucs = []
    for train, test in cv.split(x, y):
        train_x, test_x = x[train].copy(), x[test].copy()
        with np.errstate(all="ignore"):
            low = np.nanquantile(train_x, 0.01, axis=0)
            high = np.nanquantile(train_x, 0.99, axis=0)
            med = np.nanmedian(train_x, axis=0)
        low = np.where(np.isfinite(low), low, 0.0)
        high = np.where(np.isfinite(high), high, low)
        med = np.where(np.isfinite(med), med, 0.0)
        train_x = np.clip(train_x, low, high)
        test_x = np.clip(test_x, low, high)
        train_x = np.where(np.isnan(train_x), med, train_x)
        test_x = np.where(np.isnan(test_x), med, test_x)

        mean = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
        train_x = (train_x - mean) / scale
        test_x = (test_x - mean) / scale

        model = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
        model.fit(train_x, y[train])
        fold_aucs.append(roc_auc_score(y[test], model.predict_proba(test_x)[:, 1]))
    return float(np.mean(fold_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"auc": auc}, out)
        out.write("\n")


if __name__ == "__main__":
    main()
