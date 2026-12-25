"""Estimate within-cohort discrimination on unseen expression clusters."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import rankdata


def cohorts(x):
    # Use expression alone to define validation blocks at a large Ward gap.
    tree = linkage(x, method="ward")
    heights = tree[:, 2]
    i = np.argmax(np.diff(heights))
    if heights[i + 1] > 1.4 * heights[i]:
        return fcluster(tree, heights[i], criterion="distance")
    return np.zeros(len(x), dtype=int)


def evaluate(x, y, permutations=999):
    groups = cohorts(x)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    if len(blocks) < 2 or any(np.unique(y[b]).size < 2 for b in blocks):
        # Without usable clusters, validate on random patient folds.
        from sklearn.model_selection import StratifiedKFold
        cv = StratifiedKFold(min(5, np.bincount(y).min()), shuffle=True, random_state=42)
        blocks = [test for _, test in cv.split(x, y)]
        groups = np.zeros(len(y), dtype=int)

    # Condition on each block's prevalence. Column zero is the actual fit.
    rng = np.random.default_rng(42)
    labels = np.tile(y[:, None], (1, permutations + 1))
    for b in blocks:
        labels[b, 1:] = rng.permuted(labels[b, 1:], axis=0)

    results = []
    for test in blocks:
        train = np.setdiff1d(np.arange(len(y)), test)
        residual = x[train].copy()
        for g in np.unique(groups[train]):
            mask = groups[train] == g
            residual[mask] -= residual[mask].mean(axis=0)
        # Linear centroid classifier with group offsets removed in training.
        # Factor X_test @ (residual.T @ labels_train) for fast refits.
        scores = (x[test] @ residual.T) @ labels[train]
        positive = labels[test]
        n = positive.sum(axis=0)
        ranks = rankdata(scores, axis=0)
        u = (ranks * positive).sum(axis=0) - n * (n + 1) / 2
        results.append(u / (n * (len(test) - n)))
    auc = np.mean(results, axis=0)
    p = (1 + np.sum(auc[1:] >= auc[0])) / len(auc)
    return float(auc[0]), float(p), np.array(results)[:, 0]


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    auc, p, folds = evaluate(x, data["outcome"].to_numpy(dtype=int))
    print("Fold AUCs", folds, "Permutation p", p)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
