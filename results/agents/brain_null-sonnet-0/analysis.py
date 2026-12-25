"""Predict `outcome` from gene expression and estimate AUC on NEW PATIENTS.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The data has no donor column, but brain samples from several regions can come
from the same person. If one person's samples sit in both training and test
folds, the model can recognise the person and the AUC is inflated. So:
  1. Infer donor groups from expression similarity (outcome is never used):
     remove the top principal components (broad tissue-quality / cell-mix
     effects), then average-linkage cluster the sample correlations.
  2. Cross-validate with whole groups held out.
The classifier and all its settings are fixed in advance, so nothing is tuned
on the test folds.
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

N_PCS_REMOVED = 10
CUT_DISTANCE = 0.8      # join clusters whose average correlation exceeds 0.2
N_SPLITS = 10
N_REPEATS = 10


def infer_donor_groups(X):
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    k = min(N_PCS_REMOVED, n // 10)
    D = 1 - np.corrcoef((U[:, k:] * S[k:]) @ Vt[k:])
    D = np.clip((D + D.T) / 2, 0, None)
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    cut = CUT_DISTANCE
    groups = fcluster(tree, cut, "distance")
    # A very large cluster is not one person: tighten the cut if that happens.
    while np.bincount(groups).max() > max(8, 0.05 * n) and cut > 0.3:
        cut -= 0.05
        groups = fcluster(tree, cut, "distance")
    return groups


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.001, max_iter=5000))


def grouped_cv_auc(X, y, groups):
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    aucs = []
    for seed in range(N_REPEATS):
        splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        pred = np.full(len(y), np.nan)
        for train, test in splitter.split(X, y, groups):
            model = make_model().fit(X[train], y[train])
            pred[test] = model.predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, pred))
    return float(np.mean(aucs))


def main(input_path, output_path):
    data = pd.read_csv(input_path)
    genes = [c for c in data.columns if c.startswith("gene_")]
    X = data[genes].to_numpy(float)
    X = np.where(np.isnan(X), np.nan_to_num(np.nanmedian(X, axis=0)), X)
    y = data["outcome"].to_numpy(int)

    groups = infer_donor_groups(X)
    auc = grouped_cv_auc(X, y, groups)
    print(f"{len(y)} samples, {len(np.unique(groups))} inferred donor groups, "
          f"grouped-CV AUC = {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
