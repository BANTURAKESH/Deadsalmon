#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC of predicting `outcome` from gene expression for NEW PATIENTS.

The data can hold several samples per person but has no patient ID. Samples from
one person share a fingerprint, so a random train/test split lets a model
recognise people instead of disease. We therefore
  1. infer person groups from expression only (labels are never used),
  2. cross-validate with each group kept entirely in train or in test.
The model and its settings are fixed in advance (no tuning on the test folds).
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_FACTORS = 10   # large shared factors (batch, cell mix, ...) removed before matching
Z_CUT = 4.0      # robust SDs above the typical pair correlation to link two samples
N_REPEATS = 20
N_FOLDS = 5


def infer_groups(X):
    """Label-free grouping of samples that look like they come from one person."""
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_FACTORS, n // 5)
    R = Z - (U[:, :k] * S[:k]) @ Vt[:k]
    R = (R - R.mean(0)) / R.std(0)
    C = np.corrcoef(R)
    pairs = C[np.triu_indices(n, 1)]
    med = np.median(pairs)
    cut = med + Z_CUT * 1.4826 * np.median(np.abs(pairs - med))
    dist = np.clip(1 - pairs, 0, None)
    return fcluster(linkage(dist, "average"), 1 - cut, criterion="distance")


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000))


def grouped_cv_auc(X, y, groups, repeats=N_REPEATS):
    aucs = []
    for seed in range(repeats):
        cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in cv.split(X, y, groups):
            model = make_model().fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def load(path):
    df = pd.read_csv(path)
    genes = df.filter(regex=r"^gene_")
    X = genes.fillna(genes.median()).fillna(0).to_numpy(float)
    return X, df["outcome"].to_numpy(int)


def main(in_path, out_path):
    X, y = load(in_path)
    groups = infer_groups(X)
    auc = grouped_cv_auc(X, y, groups)
    sizes = np.bincount(groups)[1:]
    print(f"{len(y)} samples, {len(sizes)} inferred people, "
          f"{int((sizes > 1).sum())} with repeats; grouped CV AUC = {auc:.3f}")
    with open(out_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
