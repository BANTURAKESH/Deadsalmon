#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with nested CV.

Usage: python3 analysis.py INPUT.csv OUTPUT.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def model(k):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        SelectKBest(score_func=f_classif, k=k),
        StandardScaler(),
        LogisticRegression(C=0.1, max_iter=2000, solver="liblinear"),
    )


def estimate_auc(path):
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    genes = [c for c in data.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* expression columns found")
    X = data[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    # Feature selection and imputation are refit within every training fold.
    candidates = [k for k in (10, 20, 40, 80, 160, 320) if k <= X.shape[1]]
    if not candidates:
        candidates = [X.shape[1]]
    counts = np.bincount(y.astype(int), minlength=2)
    n_splits = min(5, int(counts.min()))
    if n_splits < 2:
        raise ValueError("At least two examples of each outcome are required")

    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=5, random_state=123)
    aucs = []
    for train, test in outer.split(X, y):
        inner_splits = min(4, int(np.bincount(y[train].astype(int), minlength=2).min()))
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=7)
        mean_scores = []
        for k in candidates:
            scores = []
            for fit_idx, val_idx in inner.split(X[train], y[train]):
                fitted = model(k).fit(X[train][fit_idx], y[train][fit_idx])
                scores.append(roc_auc_score(y[train][val_idx], fitted.predict_proba(X[train][val_idx])[:, 1]))
            mean_scores.append(float(np.mean(scores)))
        chosen_k = candidates[int(np.argmax(mean_scores))]
        fitted = model(chosen_k).fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], fitted.predict_proba(X[test])[:, 1]))
    return float(np.mean(aucs))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    result = {"auc": estimate_auc(sys.argv[1])}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(result, f)
        f.write("\n")
