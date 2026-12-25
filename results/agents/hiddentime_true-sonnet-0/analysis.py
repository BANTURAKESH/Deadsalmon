"""Estimate the AUC for predicting `outcome` on new operating periods.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no week or run column, and rows fall into clusters of similar sensor
readings that mostly share one outcome. Random row-wise cross-validation would put
members of a cluster in both train and test. So whole clusters are held out, as a
stand-in for unseen weeks. Clusters are built from the sensors only.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = [0.001, 0.01, 0.1, 1.0]


def find_groups(X):
    """Ward clustering; the number of clusters is chosen by silhouette score."""
    Z = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(X)
    tree = linkage(Z, "ward")
    n = len(Z)
    best_score, best = -np.inf, None
    for k in range(10, max(11, min(80, n // 8) + 1), 5):
        labels = fcluster(tree, k, "maxclust")
        if not 1 < len(np.unique(labels)) < n:
            continue
        score = silhouette_score(Z, labels, sample_size=min(n, 3000), random_state=0)
        if score > best_score:
            best_score, best = score, labels
    return best


def model(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000))


def out_of_group(X, y, groups, C=None):
    """Out-of-fold scores. If C is None it is chosen inside each training fold."""
    scores = np.zeros(len(y))
    folds = GroupKFold(min(10, len(np.unique(groups))))
    for train, test in folds.split(X, y, groups):
        c = C
        if c is None:
            c = max(C_GRID, key=lambda v: roc_auc_score(
                y[train], out_of_group(X[train], y[train], groups[train], v)))
        scores[test] = model(c).fit(X[train], y[train]).decision_function(X[test])
    return scores


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"])
    y = data["outcome"].to_numpy().astype(int)
    X = data.drop(columns="outcome").to_numpy(dtype=float)
    groups = find_groups(X)
    auc = roc_auc_score(y, out_of_group(X, y, groups))
    print(f"rows={len(y)} clusters={len(np.unique(groups))} held-out-cluster AUC={auc:.4f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(float(auc), 4)}, f)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
