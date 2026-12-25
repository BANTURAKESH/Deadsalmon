#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with nested cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def estimate_auc(path):
    df = pd.read_csv(path)
    if "outcome" not in df:
        raise ValueError("Input must contain an outcome column")
    y = pd.to_numeric(df["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    # Only gene columns are predictors; identifiers and any other metadata are excluded.
    genes = [c for c in df.columns if c.startswith("gene_")]
    if not genes:
        raise ValueError("No gene_* columns found")
    X = df[genes].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    n = len(y)
    min_class = int(np.bincount(y.astype(int)).min())
    outer_splits = min(5, min_class)
    if outer_splits < 2:
        raise ValueError("Need at least two samples in each outcome class")

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(score_func=f_classif)),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000,
                                      class_weight="balanced", random_state=17)),
    ])
    # Conservative grid suited to p >> n; all selection and scaling occur within folds.
    ks = sorted(set(min(k, X.shape[1]) for k in (10, 25, 50, 100, 200, 500)))
    grid = {"select__k": ks, "model__C": [0.003, 0.03, 0.3, 3.0]}
    repeats = 5
    outer = RepeatedStratifiedKFold(n_splits=outer_splits, n_repeats=repeats,
                                    random_state=2026)
    predictions = np.zeros((repeats, n), dtype=float)
    counts = np.zeros((repeats, n), dtype=int)
    for fold_no, (tr, te) in enumerate(outer.split(X, y)):
        repeat_no = fold_no // outer_splits
        inner_n = min(4, int(np.bincount(y[tr].astype(int)).min()))
        inner = StratifiedKFold(n_splits=inner_n, shuffle=True,
                                random_state=8100 + fold_no)
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=inner,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(X[tr], y[tr])
        predictions[repeat_no, te] = search.predict_proba(X[te])[:, 1]
        counts[repeat_no, te] += 1
    if not np.all(counts == 1):
        raise RuntimeError("Cross-validation did not predict every sample exactly once per repeat")
    # Average ranking performance across independent repeated outer partitions.
    aucs = [roc_auc_score(y, predictions[r]) for r in range(repeats)]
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
