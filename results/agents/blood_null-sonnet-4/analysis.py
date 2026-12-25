"""Estimate the AUC for predicting `outcome` from gene expression in NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no patient identifier, but it can hold several samples per person.
If those are split between training and test folds, a model can recognise the
person and the AUC is badly inflated. So:
  1. infer which samples come from the same person from expression similarity
     (the outcome is not used for this);
  2. cross-validate with each inferred person kept entirely in one fold.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FACTORS = 10   # dominant expression factors removed before matching samples
N_REPEATS = 10   # repeated cross-validation, to reduce dependence on the split


def load(path):
    data = pd.read_csv(path)
    genes = data.filter(regex=r"^gene_")
    genes = genes.fillna(genes.median()).fillna(0)
    return genes.to_numpy(float), data["outcome"].to_numpy(int)


def infer_people(X):
    """Label samples so that likely repeat samples of one person share a label."""
    n = len(X)
    sd = X.std(0)
    Z = (X - X.mean(0))[:, sd > 0] / sd[sd > 0]
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_FACTORS, n // 10)
    R = (U[:, k:] * s[k:]) @ Vt[k:]          # what is left is more individual
    R -= R.mean(1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    C = R @ R.T
    off = C[np.triu_indices(n, 1)]
    noise = 1.4826 * np.median(np.abs(off - np.median(off)))
    threshold = max(0.2, 3.5 * noise)        # well above unrelated-pair scatter
    D = np.clip(1 - (C + C.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    return fcluster(tree, 1 - threshold, criterion="distance")


def model():
    # Fixed in advance (no tuning on the test folds).
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.01, max_iter=5000))


def grouped_cv_auc(X, y, groups, repeats=N_REPEATS):
    """Mean AUC of the pooled out-of-fold predictions over repeated splits."""
    per_class = [len(np.unique(groups[y == c])) for c in (0, 1)]
    n_splits = min(5, *per_class)
    if n_splits < 2:
        raise ValueError("need at least two people in each outcome class")
    aucs = []
    for seed in range(repeats):
        pred = np.full(len(y), np.nan)
        cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            pred[test] = model().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    X, y = load(input_path)
    groups = infer_people(X)
    auc = grouped_cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred people, AUC {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
