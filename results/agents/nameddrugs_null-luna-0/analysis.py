#!/usr/bin/env python3
"""Estimate how well cell image features predict compound class on unseen compounds."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    data = pd.read_csv(path)
    feature_cols = [c for c in data.columns if c.startswith("feature_")]
    if not feature_cols or "outcome" not in data or "compound_id" not in data:
        raise ValueError("CSV must contain outcome, compound_id, and feature_* columns")
    y = data["outcome"].astype(int).to_numpy()
    groups = data["compound_id"].astype(str).to_numpy()
    X = data[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    # Repeated grouped folds reduce dependence on one arbitrary split. Clip only
    # from training-fold quantiles to keep extreme measurement artifacts in check.
    aucs = []
    for seed in (812, 2718, 941):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            lo = np.nanquantile(X[train], 0.005, axis=0)
            hi = np.nanquantile(X[train], 0.995, axis=0)
            x_train = np.clip(X[train], lo, hi)
            x_test = np.clip(X[test], lo, hi)
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.03, max_iter=1500, class_weight="balanced"),
            )
            model.fit(x_train, y[train])
            pred[test] = model.predict_proba(x_test)[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump(result, output)
