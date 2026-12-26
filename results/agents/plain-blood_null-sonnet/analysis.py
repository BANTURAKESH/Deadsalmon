"""Predict `outcome` from gene expression and estimate AUC on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient ID, but one person can contribute several samples. If those
samples are split between training and test, the model can recognise the person
instead of the disease. So we (1) infer which samples come from the same person from
expression similarity, and (2) keep each inferred person entirely in one fold.
The inference uses expression only, never the outcome.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REPEATS = 10
N_FOLDS = 5
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def load(path):
    df = pd.read_csv(path)
    genes = [c for c in df.columns if c.startswith("gene_")]
    X = df[genes].to_numpy(float)
    if np.isnan(X).any():  # per-gene median; uses no outcome information
        X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    return X, df["outcome"].to_numpy(int)


def infer_people(X):
    """Cluster samples that are unusually alike once broad expression programmes are removed."""
    n = len(X)
    sd = X.std(axis=0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(axis=0)) / sd[sd > 0]
    # The largest components are shared by many people and hide individual similarity.
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(10, n // 10)
    C = np.corrcoef(Z - (U[:, :k] * S[:k]) @ Vt[:k])
    off = C[np.triu_indices(n, 1)]
    # Unrelated pairs scatter symmetrically around zero, so the negative tail shows
    # how large a correlation arises by chance.
    threshold = max(0.2, -np.quantile(off, 0.001))
    D = np.clip(1 - C, 0, None)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - threshold, "distance")


def make_model(C):
    """L2 logistic regression on all genes."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def pick_c(X, y, groups):
    """Choose the penalty using only the training people (inner grouped CV, log loss)."""
    splits = list(StratifiedGroupKFold(4, shuffle=True, random_state=0).split(X, y, groups))
    loss = []
    for C in C_GRID:
        pred = np.zeros(len(y))
        for train, test in splits:
            pred[test] = make_model(C).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        loss.append(log_loss(y, pred))
    return C_GRID[int(np.argmin(loss))]


def cv_auc(X, y, groups, repeats=N_REPEATS):
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        pred = np.zeros(len(y))
        for train, test in cv.split(X, y, groups):
            model = make_model(pick_c(X[train], y[train], groups[train])).fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(in_path, out_path):
    X, y = load(in_path)
    groups = infer_people(X)
    auc = cv_auc(X, y, groups)
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
