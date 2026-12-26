#!/usr/bin/env python3
"""Estimate how well the protein profile predicts the genetic condition (`outcome`) in NEW mice.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has one row per tissue measurement. Several rows come from the same mouse (repeat
measurements), so ordinary random splits would put one mouse in both training and test data and
inflate the AUC. Rows are therefore grouped into inferred mice with deadsalmon's find_groups (it
uses features only, never the outcome), and all cross-validation splits keep each group whole.
The regularisation strength is chosen by an inner grouped CV inside each outer training fold, so
the outer test folds are never used for tuning. The reported AUC is the mean over repeated outer
grouped CV runs of the pooled out-of-fold AUC.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import find_groups

N_REPEATS = 5       # repeated outer CV with different random fold assignments
N_OUTER = 5         # outer folds (test mice)
N_INNER = 3         # inner folds used only to choose C
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0]


def load(path):
    df = pd.read_csv(path)
    if "outcome" not in df.columns:
        raise ValueError("input has no 'outcome' column")
    y = pd.to_numeric(df["outcome"], errors="raise").astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("outcome must contain both 0 and 1")

    X = df[[c for c in df.columns if c.startswith("feature_")]].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() > 0.5]          # drop mostly-missing proteins
    X = X.loc[:, X.std(skipna=True) > 0]          # drop constant proteins

    # drop columns that are copies of an earlier column (e.g. feature_0007 == feature_0001)
    corr = X.corr(min_periods=30).abs()
    keep = []
    for col in X.columns:
        if all(not (corr.loc[col, k] > 0.999) for k in keep):
            keep.append(col)
    X = X[keep]
    return X, y


def make_model(C):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=C, max_iter=5000),
    )


def choose_C(X, y, groups, seed):
    best_C, best_auc = C_GRID[0], -np.inf
    for C in C_GRID:
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(N_INNER, shuffle=True, random_state=seed).split(X, y, groups):
            m = make_model(C).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        if auc > best_auc:
            best_C, best_auc = C, auc
    return best_C


def grouped_outer_auc(X, y, groups, seed):
    oof = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed).split(X, y, groups):
        C = choose_C(X[tr], y[tr], groups[tr], seed)
        m = make_model(C).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    warnings.filterwarnings("ignore")
    X_df, y = load(in_path)
    X = X_df.to_numpy(dtype=float)
    groups = np.asarray(find_groups(X_df).groups)
    print(f"rows={len(y)} proteins={X.shape[1]} inferred_mice={len(np.unique(groups))}", file=sys.stderr)

    aucs = [grouped_outer_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    print("per-repeat grouped AUC:", [round(a, 4) for a in aucs], file=sys.stderr)

    with open(out_path, "w") as f:
        json.dump({"auc": round(float(np.mean(aucs)), 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
