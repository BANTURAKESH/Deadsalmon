"""Estimate how well gene expression predicts `outcome` on new patients.

Usage:  python3 analysis.py INPUT.csv OUTPUT.json

Method
------
1. Read the CSV; genes are every column whose name starts with "gene_",
   the label is the `outcome` column (0/1).
2. The samples are not independent: many samples are near-duplicates of a
   single other sample with the same outcome (mutual nearest neighbours in
   expression correlation, the usual signature of one donor contributing two
   brain regions). Random K-fold CV would let the model see a donor in
   training and then test on that donor's other sample, which inflates AUC.
   So we build groups from mutual-nearest-neighbour pairs using expression
   only (no labels) and use group-aware cross-validation.
3. Model: standardise genes, then L2 logistic regression (C=1), trained
   inside each fold, so no information leaks from the held-out fold.
4. AUC = pooled out-of-fold AUC, averaged over several random group-to-fold
   assignments. This is the estimate reported as `auc`.

Output: {"auc": <float>}
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

N_SPLITS = 5
N_REPEATS = 25
C_REG = 1.0


def load(path):
    df = pd.read_csv(path)
    gene_cols = [c for c in df.columns if str(c).startswith("gene_")]
    X = df[gene_cols].to_numpy(dtype=float)
    y = df["outcome"].to_numpy().astype(int)
    return X, y


def donor_like_groups(X):
    """Group samples linked as mutual nearest neighbours (label-free)."""
    n = X.shape[0]
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    C = np.corrcoef(Z)
    np.fill_diagonal(C, -np.inf)
    if n < 2:
        return np.arange(n)
    nn = np.argmax(C, axis=1)
    rows, cols = [], []
    for i in range(n):
        j = nn[i]
        if nn[j] == i and i < j:
            rows.append(i)
            cols.append(j)
    if not rows:
        return np.arange(n)
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, groups = connected_components(A, directed=False)
    return groups


def grouped_oof_auc(X, y, groups, seed):
    """Out-of-fold predictions with group-aware folds; returns pooled AUC."""
    rng = np.random.default_rng(seed)
    n_groups = groups.max() + 1
    shuffled = rng.permutation(n_groups)[groups]
    n_splits = min(N_SPLITS, len(np.unique(shuffled)))
    oof = np.zeros(len(y))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C_REG, max_iter=5000))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, shuffled):
        if len(np.unique(y[tr])) < 2:
            oof[te] = 0.5
            continue
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof)


def main(in_path, out_path):
    X, y = load(in_path)
    if len(np.unique(y)) < 2:
        raise ValueError("outcome has only one class; AUC undefined")
    groups = donor_like_groups(X)
    aucs = [grouped_oof_auc(X, y, groups, seed) for seed in range(N_REPEATS)]
    auc = float(np.mean(aucs))
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)
    return auc


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
