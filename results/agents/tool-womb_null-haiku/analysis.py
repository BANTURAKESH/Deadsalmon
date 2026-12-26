"""Predict `outcome` from gene expression and estimate AUC on new patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are single cells and several cells can come from one patient, but no column says which.
To avoid scoring a model on cells from patients it was trained on, rows are grouped by a guess
of shared individual (deadsalmon.find_groups, from the measurements only) and all CV splits keep
each group whole. Everything that touches the labels (scaling, the regularisation strength) is
chosen inside the training folds only.
"""

import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from deadsalmon import find_groups

warnings.filterwarnings("ignore")

C_GRID = [0.001, 0.01, 0.1, 1.0]
N_OUTER = 5
N_INNER = 3
REPEATS = 3


def make_model(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def splits(y, groups, n_splits, seed):
    """Stratified splits that never put one group in both train and test."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def pick_C(X, y, groups, seed):
    """Choose C by inner grouped CV on the training part only."""
    n_groups = len(np.unique(groups))
    n_inner = max(2, min(N_INNER, n_groups))
    best_C, best_auc = C_GRID[0], -np.inf
    for C in C_GRID:
        aucs = []
        for tr, va in splits(y, groups, n_inner, seed):
            if len(np.unique(y[va])) < 2:
                continue
            m = make_model(C).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]))
        score = np.mean(aucs) if aucs else -np.inf
        if score > best_auc:
            best_C, best_auc = C, score
    return best_C


def grouped_cv_auc(X, y, groups):
    """Repeated grouped outer CV. Returns the mean pooled out-of-fold AUC over repeats."""
    n_groups = len(np.unique(groups))
    n_outer = max(2, min(N_OUTER, n_groups))
    repeat_aucs = []
    for rep in range(REPEATS):
        oof = np.full(len(y), np.nan)
        for tr, te in splits(y, groups, n_outer, rep):
            C = pick_C(X[tr], y[tr], groups[tr], rep)
            m = make_model(C).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        repeat_aucs.append(roc_auc_score(y, oof))
    return float(np.mean(repeat_aucs)), repeat_aucs


def main(in_path, out_path):
    df = pd.read_csv(in_path)
    gene_cols = [c for c in df.columns if c.startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)

    groups = np.asarray(find_groups(X).groups)
    auc, repeat_aucs = grouped_cv_auc(X, y, groups)

    with open(out_path, "w") as fh:
        json.dump({"auc": round(auc, 4)}, fh)
    print(f"grouped CV AUC {auc:.4f} (repeats: {[round(a, 4) for a in repeat_aucs]})", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
