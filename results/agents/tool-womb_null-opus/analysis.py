"""Estimate the AUC of a gene-expression classifier of `outcome` on NEW patients.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

Rows are cells; several come from the same patient, but no column says which. Splitting cells at
random would let the model recognise patients. Patients are therefore approximated from expression only:
  1. deadsalmon.find_groups links near-repeat cells (mostly same patient AND same cell type);
  2. those groups are merged across cell types, using profiles corrected for cell type and depth.
Whole merged groups are held out. Every step that uses the outcome is fitted on training folds only.
The settings are fixed; none is tuned on the outcome. The merging is a guess, not patient identity.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_TYPES = 6
N_MERGED = (10, 15, 20, 30)  # granularities averaged over; the number of patients is unknown
REPEATS = 5
FOLDS = 5


def correct_for_type_and_depth(X):
    """Residual expression after removing coarse cell type and sequencing depth (no outcome used)."""
    pcs = PCA(N_TYPES, random_state=0).fit_transform(X)
    types = KMeans(N_TYPES, n_init=10, random_state=0).fit_predict(pcs)
    detected = (X > 0).sum(1)
    depth = np.c_[np.ones(len(X)), detected, np.log1p(detected), X.sum(1)]
    depth[:, 1:] = (depth[:, 1:] - depth[:, 1:].mean(0)) / (depth[:, 1:].std(0) + 1e-9)
    R = X.copy()
    for t in np.unique(types):
        m = types == t
        R[m] -= depth[m] @ np.linalg.lstsq(depth[m], R[m], rcond=None)[0]
    keep = (X > 0).mean(0) > 0.03
    return R[:, keep] / (R[:, keep].std(0) + 1e-9)


def merged_groups(X):
    """Merge the guessed groups into progressively coarser candidate patients."""
    fine = np.unique(np.asarray(find_groups(X).groups), return_inverse=True)[1]
    P = PCA(12, random_state=0).fit_transform(correct_for_type_and_depth(X))
    centroids = np.array([P[fine == i].mean(0) for i in range(fine.max() + 1)])
    tree = linkage(centroids, "ward")
    return fine, {k: fcluster(tree, k, "maxclust")[fine] for k in N_MERGED}


def classifier():
    return make_pipeline(StandardScaler(), PCA(30, random_state=0),
                         LogisticRegression(C=0.01, max_iter=1000))


def grouped_auc(X, y, groups):
    """Mean within-fold AUC, weighted by the number of case-control pairs in the fold."""
    # Pooling scores across group folds would be biased, as the training prevalence shifts by fold.
    aucs, weights = [], []
    for seed in range(REPEATS):
        cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in cv.split(X, y, groups):
            pairs = int(y[test].sum()) * int((1 - y[test]).sum())
            if pairs == 0 or len(np.unique(y[train])) < 2:
                continue
            score = classifier().fit(X[train], y[train]).decision_function(X[test])
            aucs.append(roc_auc_score(y[test], score))
            weights.append(pairs)
    return float(np.average(aucs, weights=weights)) if aucs else 0.5


def main(source, target):
    warnings.filterwarnings("ignore")
    data = pd.read_csv(source)
    X = data.filter(regex=r"^gene_").to_numpy(float)
    X = np.nan_to_num(X)
    y = data["outcome"].to_numpy(int)
    fine, merged = merged_groups(X)
    per_k = {k: grouped_auc(X, y, g) for k, g in merged.items()}
    print("AUC, guessed groups only:", round(grouped_auc(X, y, fine), 3))
    print("AUC by number of merged groups:", {k: round(v, 3) for k, v in per_k.items()})
    with open(target, "w") as f:
        json.dump({"auc": round(float(np.mean(list(per_k.values()))), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
