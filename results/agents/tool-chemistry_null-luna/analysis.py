#!/usr/bin/env python3
"""Estimate out-of-person AUC from blood chemistry features."""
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


def model(c):
    # Scaling and imputation are fit only on each training partition.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=float(c), max_iter=1500, solver="liblinear"),
    )


def estimate_auc(path):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    if "outcome" not in df or len(feature_cols) == 0:
        raise ValueError("Input must contain outcome and feature_* columns")
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both classes")

    groups = np.asarray(find_groups(X).groups)
    # Repeated, group-stratified outer folds reduce dependence on one split.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=137)
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=271)
    c_grid = (0.01, 0.1, 1.0, 10.0)
    all_scores = []
    for repeat in range(3):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=137 + repeat)
        pred = np.full(len(y), np.nan)
        for train, test in splitter.split(X, y, groups):
            # Select regularization using only the outer training groups.
            inner_scores = []
            for c in c_grid:
                fold_auc = []
                for it, iv in inner.split(X[train], y[train], groups[train]):
                    if len(np.unique(y[train][it])) < 2 or len(np.unique(y[train][iv])) < 2:
                        continue
                    m = model(c)
                    m.fit(X[train][it], y[train][it])
                    fold_auc.append(roc_auc_score(y[train][iv], m.predict_proba(X[train][iv])[:, 1]))
                inner_scores.append(np.mean(fold_auc) if fold_auc else -np.inf)
            chosen_c = c_grid[int(np.argmax(inner_scores))]
            fitted = model(chosen_c)
            fitted.fit(X[train], y[train])
            pred[test] = fitted.predict_proba(X[test])[:, 1]
        valid = np.isfinite(pred)
        all_scores.append(roc_auc_score(y[valid], pred[valid]))
    return float(np.mean(all_scores))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")
