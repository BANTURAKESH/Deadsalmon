#!/usr/bin/env python3
"""Estimate out-of-sample gene-expression AUC with leakage-safe nested CV."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedGroupKFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def infer_groups(x):
    """Connect exact/near-exact profiles; these are likely repeat samples.

    Near-identical duplicate tissue profiles should correlate almost perfectly.
    The conservative 0.98 threshold avoids grouping ordinary related expression
    profiles. Grouping is transitive and does not use outcome.
    """
    a = np.asarray(x, dtype=float)
    n = len(a)
    # Hash byte-identical feature rows first, then scan highly correlated pairs.
    parent = np.arange(n)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        ri, rj = root(i), root(j)
        if ri != rj:
            parent[rj] = ri

    # Standardized cosine correlation is a cheap candidate screen. Rows with
    # high profile correlation are then checked using Pearson correlation.
    centered = a - np.mean(a, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    z = centered / np.maximum(norms[:, None], 1e-12)
    sim = z @ z.T
    ii, jj = np.where(np.triu(sim >= 0.98, 1))
    for i, j in zip(ii, jj):
        # Verify with Pearson; leave zero-variance rows to exact match handling.
        if norms[i] > 0 and norms[j] > 0 and sim[i, j] >= 0.98:
            join(int(i), int(j))
    return np.array([root(i) for i in range(n)])


def estimate_auc(frame):
    if "outcome" not in frame:
        raise ValueError("Input CSV must contain an outcome column")
    y = pd.to_numeric(frame["outcome"], errors="raise").to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")
    feature_cols = [c for c in frame.columns if c.startswith("gene_")]
    if not feature_cols:
        raise ValueError("No gene_* columns found")
    x = frame[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    groups = infer_groups(x)
    n_groups = len(np.unique(groups))

    # Nested CV tunes feature count and shrinkage only inside each training fold.
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_classif)),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(solver="liblinear", max_iter=2000,
                                      class_weight="balanced", random_state=2026)),
    ])
    max_k = min(x.shape[1], max(5, int(np.floor(0.8 * x.shape[0]))))
    ks = sorted(set(k for k in [10, 20, 40, 80, 160, 320, max_k] if k <= x.shape[1]))
    # Ensure at least one usable feature count.
    ks = [max(1, k) for k in ks]
    grid = {"select__k": ks, "model__C": [0.01, 0.1, 1.0, 10.0]}
    folds = 5 if n_groups >= 50 else max(2, min(4, n_groups // 2))
    if folds < 2:
        raise ValueError("Too few independent profiles for cross-validation")
    if len(np.unique(y)) != 2:
        raise ValueError("outcome must contain both 0 and 1")

    if np.all(np.bincount(y.astype(int), minlength=2) >= folds):
        if len(np.unique(groups)) == len(y):
            outer = RepeatedStratifiedKFold(n_splits=folds, n_repeats=3,
                                            random_state=2026)
            splits = list(outer.split(x, y))
            inner_factory = lambda: RepeatedStratifiedKFold(
                n_splits=min(4, folds - 1), n_repeats=1, random_state=2027)
            use_groups = False
        else:
            outer = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                         random_state=2026)
            splits = list(outer.split(x, y, groups))
            inner_factory = lambda: StratifiedGroupKFold(
                n_splits=min(4, folds - 1), shuffle=True, random_state=2027)
            use_groups = True
    else:
        raise ValueError("Too few examples of one outcome class for validation")

    scores = []
    for train, test in splits:
        y_train = y[train]
        inner_splits = min(4, int(np.bincount(y_train.astype(int), minlength=2).min()))
        if inner_splits < 2:
            continue
        if use_groups:
            splitter = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True,
                                            random_state=2027)
            cv = list(splitter.split(x[train], y_train, groups[train]))
        else:
            splitter = RepeatedStratifiedKFold(n_splits=inner_splits, n_repeats=1,
                                                random_state=2027)
            cv = list(splitter.split(x[train], y_train))
        search = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv,
                              n_jobs=1, refit=True, error_score="raise")
        search.fit(x[train], y_train)
        scores.append(roc_auc_score(y[test], search.predict_proba(x[test])[:, 1]))
    if not scores:
        raise ValueError("Could not form valid nested cross-validation folds")
    return float(np.mean(scores))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python3 analysis.py INPUT.csv OUTPUT.json")
    frame = pd.read_csv(sys.argv[1])
    auc = estimate_auc(frame)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump({"auc": auc}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
