#!/usr/bin/env python3
"""Estimate gene-expression classification AUC with nested cross-validation."""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    # Sparse expression matrices can contain constant genes in a fold; f_classif
    # assigns these no useful score, so keep the output quiet about them.
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.feature_selection")
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.feature_selection")
    data = pd.read_csv(path)
    if "outcome" not in data:
        raise ValueError("Input must contain an outcome column")
    cols = [c for c in data.columns if c.startswith("gene_")]
    if not cols:
        raise ValueError("No gene_ columns found")
    X = data[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(data["outcome"], errors="raise").to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain two classes")
    # Repeated stratified outer CV gives every row a held-out prediction per repeat.
    n_splits = min(5, int(np.bincount(y.astype(int)).min()))
    if n_splits < 2:
        raise ValueError("Need at least two examples of each outcome")
    repeats = 3
    outer = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=repeats,
                                    random_state=1337)
    scores = np.full((repeats, len(y)), np.nan)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    grid = {"select__k": [10, 25, 50, 100, 250, 500, "all"],
            "model__C": [0.001, 0.01, 0.1, 1.0, 10.0]}
    for i, (train, test) in enumerate(outer.split(X, y)):
        rep = i // n_splits
        inner = StratifiedKFold(n_splits=min(4, int(np.bincount(y[train].astype(int)).min())),
                                shuffle=True, random_state=900 + i)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                              n_jobs=-1, refit=True, error_score="raise")
        search.fit(X[train], y[train])
        scores[rep, test] = search.predict_proba(X[test])[:, 1]
    aucs = [roc_auc_score(y, row) for row in scores]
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
