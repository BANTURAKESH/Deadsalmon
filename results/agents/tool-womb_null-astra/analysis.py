"""Estimate discrimination on held-out expression clusters."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def evaluate(x, y):
    _, membership = np.unique(find_groups(x).groups, return_inverse=True)
    # Square-root normalized counts temper highly expressed genes.
    x = np.sqrt(np.maximum(0, np.expm1(x)))
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    centers = np.zeros((membership.max() + 1, x.shape[1]))
    np.add.at(centers, membership, x)
    centers /= np.bincount(membership)[:, None]
    tree = linkage(centers, method="ward")
    kernel = x @ x.T
    nearest = np.argsort(-kernel, axis=1)[:, :6]
    # Use several cluster resolutions because donor boundaries are unknown.
    scores = []
    sizes = np.unique(np.minimum([10, 20, 40], len(centers)))
    for clusters in cut_tree(tree, n_clusters=sizes).T:
        groups = clusters[membership]
        folds = []
        for train, test in GroupKFold(5).split(x, y, groups):
            # Also exclude close neighbors across cluster boundaries.
            train = np.setdiff1d(train, nearest[test])
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            # Kernel ridge classifier with unpenalized intercept.
            k = kernel[np.ix_(train, train)]
            cross = kernel[np.ix_(test, train)]
            mean = k.mean(axis=0)
            k = k - mean - mean[:, None] + mean.mean()
            cross = cross - mean - cross.mean(axis=1, keepdims=True) + mean.mean()
            weights = np.linalg.solve(k + np.eye(len(train)), y[train] - y[train].mean())
            folds.append(roc_auc_score(y[test], cross @ weights))
        if folds:
            scores.append(float(np.mean(folds)))
    return scores


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    scores = evaluate(data.filter(regex=r"^gene_\d+$").to_numpy(float),
                      data["outcome"].to_numpy())
    if not scores:
        raise ValueError("No evaluable folds with both outcomes")
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(np.mean(scores))}, output)
