#!/usr/bin/env python3
"""Estimate out-of-sample AUC for progression from gene expression."""
import argparse
import json
import sys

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
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if len(y) < 30 or np.bincount(y.astype(int)).min() < 5:
        raise ValueError("Too few samples or too few examples in an outcome class")

    # Every preprocessing and feature-selection step is refit inside each fold.
    # Inner CV selects regularization and the number of genes; outer CV estimates
    # performance on held-out patients. Repeated folds reduce split sensitivity.
    min_class = int(np.bincount(y.astype(int)).min())
    inner_splits = min(4, min_class - 1)
    outer_splits = min(5, min_class)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=1000,
                                      class_weight=None, random_state=1701)),
    ])
    choices = sorted(set(min(k, X.shape[1]) for k in (10, 50, 200, X.shape[1])))
    grid = {"select__k": choices, "model__C": [0.01, 0.1, 1.0, 10.0]}
    outer = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=3, random_state=91027)
    aucs = []
    for train, test in outer.split(X, y):
        inner = StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                random_state=1701 + len(aucs))
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X[train], y[train])
        aucs.append(roc_auc_score(y[test], search.predict_proba(X[test])[:, 1]))
    return float(np.mean(aucs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv")
    parser.add_argument("output_json")
    args = parser.parse_args()
    auc = estimate_auc(args.input_csv)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
