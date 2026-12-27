#!/usr/bin/env python3
"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Predict `outcome` from gene expression, keeping cells that look like they come from the
same individual on the same side of each train/test split.

No column identifies the individual, so groups are INFERRED (without using the outcome):
  1. split cells into broad types (k-means on the leading principal components);
  2. subtract each type's mean profile, so that what is left is mostly not cell type;
  3. spectral clustering of a nearest-neighbour graph of those residuals.
The AUC is averaged over several choices of the number of types and over fold seeds.
Inferred groups are imperfect, so the AUC may well be optimistic.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")

CELLS_PER_GROUP = 13      # an assumption: the true number of individuals is unknown
TYPE_COUNTS = (3, 4, 5, 6)
FOLD_SEEDS = (0, 1, 2)
NEIGHBOURS = 8


def infer_groups(X, pcs, n_types, n_groups):
    n = len(X)
    types = KMeans(n_types, n_init=10, random_state=0).fit_predict(pcs[:, :n_types])
    R = X.copy()
    for t in np.unique(types):
        R[types == t] -= X[types == t].mean(0)
    R -= R.mean(1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-12
    C = R @ R.T
    np.fill_diagonal(C, -np.inf)
    nearest = np.argsort(-C, axis=1)[:, :min(NEIGHBOURS, n - 1)]
    W = np.zeros((n, n))
    rows = np.arange(n)[:, None]
    W[rows, nearest] = np.clip(C[rows, nearest], 1e-6, 1)
    return SpectralClustering(n_groups, affinity="precomputed",
                              random_state=0).fit_predict(W + W.T)


def grouped_auc(X, y, groups, seed):
    n_splits = min(5, len(np.unique(groups)))
    pred = np.full(len(y), np.nan)
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    for train, test in splitter.split(X, y, groups):
        if len(np.unique(y[train])) < 2:
            pred[test] = y[train].mean()
            continue
        model = LogisticRegression(C=0.003, max_iter=3000)
        pred[test] = model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return roc_auc_score(y, pred)


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    genes = [c for c in data.columns if c.startswith("gene_")]
    X = data[genes].fillna(0).to_numpy(float)
    y = data["outcome"].to_numpy(int)
    U, S, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    pcs = U * S
    n_groups = min(len(y), max(10, round(len(y) / CELLS_PER_GROUP)))
    aucs = []
    for n_types in TYPE_COUNTS:
        groups = infer_groups(X, pcs, n_types, n_groups)
        aucs += [grouped_auc(X, y, groups, seed) for seed in FOLD_SEEDS]
    auc = float(np.mean(aucs))
    print(f"grouped CV AUC {auc:.3f} (range {min(aucs):.3f}-{max(aucs):.3f}, "
          f"{n_groups} inferred groups)")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
