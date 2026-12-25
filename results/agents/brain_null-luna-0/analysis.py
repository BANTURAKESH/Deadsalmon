#!/usr/bin/env python3
"""Estimate out-of-sample ROC AUC from gene expression using nested CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("Input must contain an outcome column")
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    if not gene_cols:
        raise ValueError("Input must contain gene_ columns")
    X = df[gene_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df["outcome"], errors="coerce").to_numpy()
    valid = np.isfinite(y)
    X, y = X[valid], y[valid].astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both binary classes")

    # All imputation, feature selection, and scaling occur within training folds.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000)),
    ])
    ks = [k for k in (10, 50, 200) if k <= X.shape[1]] + ["all"]
    grid = {"select__k": ks, "model__C": (0.1, 1.0, 10.0)}
    n_splits = min(4, int(np.bincount(y).min()))
    if n_splits < 2:
        raise ValueError("Need at least two observations in each outcome class")

    # Repeated outer folds reduce dependence on a lucky partition; inner CV tunes
    # feature count and regularization without using outer validation labels.
    repeat_aucs = []
    for rep in range(3):
        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=1701 + rep)
        pred = np.full(len(y), np.nan)
        for fold, (tr, te) in enumerate(outer.split(X, y)):
            inner_splits = min(4, int(np.bincount(y[tr]).min()))
            inner = StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                    random_state=9001 + rep * 10 + fold)
            search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                                  n_jobs=1, refit=True, error_score="raise")
            search.fit(X[tr], y[tr])
            pred[te] = search.predict_proba(X[te])[:, 1]
        repeat_aucs.append(roc_auc_score(y, pred))
    return float(np.mean(repeat_aucs))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    auc = estimate_auc(sys.argv[1])
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
