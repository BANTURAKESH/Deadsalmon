"""Usage: python3 analysis.py INPUT.csv OUTPUT.json

Estimates the AUC for predicting `outcome` on operating periods not seen in training.

The file has no week/period column, and rows are not in an informative order. Readings do
however fall into distinct clusters in sensor space, and outcomes inside a cluster are
related. A random split puts near-neighbours of each test row in training and so scores
far too high. We therefore recover the periods from the sensors alone (never from
`outcome`) and hold out whole periods. The periods are inferred, not known.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

SEED = 0


def recover_periods(X, max_iter=4):
    """Ward clustering, number of clusters by silhouette, then re-cluster after
    whitening by the within-cluster covariance. Unsupervised."""
    n = len(X)
    W, groups = X, None
    for _ in range(max_iter):
        tree = linkage(W, "ward")
        best = (-np.inf, None)
        for k in range(5, max(6, min(100, n // 8)) + 1):
            g = fcluster(tree, k, "maxclust")
            if 1 < len(np.unique(g)) < n:
                score = silhouette_score(W, g)
                if score > best[0]:
                    best = (score, g)
        new = best[1]
        if groups is not None and np.array_equal(new, groups):
            break
        groups = new
        residual = X.copy()
        for c in np.unique(groups):
            residual[groups == c] -= X[groups == c].mean(axis=0)
        values, vectors = np.linalg.eigh(LedoitWolf().fit(residual).covariance_)
        W = X @ (vectors / np.sqrt(np.maximum(values, 1e-12))) @ vectors.T
    return groups


def out_of_fold(X, y, splits):
    """Fixed ensemble (extra trees + nearest neighbours), chosen for local,
    non-linear structure. Ranks are averaged within each test fold's scale."""
    p_trees, p_knn = np.zeros(len(y)), np.zeros(len(y))
    for train, test in splits:
        trees = ExtraTreesClassifier(n_estimators=500, max_features=0.3,
                                     random_state=SEED, n_jobs=-1)
        knn = KNeighborsClassifier(n_neighbors=min(15, len(train)))
        p_trees[test] = trees.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        p_knn[test] = knn.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
    return (p_trees + p_knn) / 2


def within_period_auc(y, p, groups):
    """AUC comparing only readings from the same period (weighted by pair count)."""
    num = den = 0.0
    for c in np.unique(groups):
        yy, pp = y[groups == c], p[groups == c]
        pos = yy.sum()
        neg = len(yy) - pos
        if pos and neg:
            num += rankdata(pp)[yy == 1].sum() - pos * (pos + 1) / 2
            den += pos * neg
    return num / den if den else float("nan")


def main(inp, out):
    data = pd.read_csv(inp).dropna(subset=["outcome"])
    y = data["outcome"].to_numpy().astype(int)
    frame = data.filter(regex=r"^sensor_")
    X = frame.fillna(frame.median()).fillna(0).to_numpy(float)

    groups = recover_periods(X)
    n_groups = len(np.unique(groups))
    splits = list(GroupKFold(min(n_groups, 20)).split(X, y, groups))
    p = out_of_fold(X, y, splits)
    auc = float(roc_auc_score(y, p))
    with open(out, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)

    # Diagnostics only; none of these change the reported number.
    random_splits = StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)
    print(f"inferred periods: {n_groups}, sizes {np.bincount(groups)[1:].tolist()}")
    print(f"held-out-period AUC: {auc:.3f}")
    print(f"within-period AUC (held-out models): {within_period_auc(y, p, groups):.3f}")
    print(f"random-split AUC (optimistic, do not use): "
          f"{roc_auc_score(y, out_of_fold(X, y, random_splits)):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
