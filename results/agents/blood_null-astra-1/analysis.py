"""Estimate single-visit discrimination with likely repeat visits held together."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold


def infer_groups(x, cutoff=0.18):
    # Expression alone determines blocks. Regularized partial correlations
    # attenuate broad expression factors that obscure likely repeat visits.
    z = x - x.mean(axis=0)
    gram = z @ z.T
    scale = np.median(gram.diagonal())
    # Stabilize the constant direction lost through centering, plus ridge.
    precision = np.linalg.inv(gram + scale * (1 + 0.1 * np.eye(len(x))))
    partial = -precision / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))
    return connected_components(partial > cutoff, directed=False)[1]


def estimate(x, y, groups):
    # Dual linear ridge classifier with equal total weight per inferred person.
    kernel = x @ x.T / x.shape[1]
    ids, counts = np.unique(groups, return_counts=True)
    weights = 1 / counts[groups]
    scores = []
    for seed in range(20):
        folds = KFold(min(5, len(ids)), shuffle=True, random_state=seed)
        for _, held in folds.split(ids):
            test = np.isin(groups, ids[held])
            train = ~test
            if np.unique(y[test]).size < 2:
                continue
            w = weights[train]
            # Center both training and test features at the training mean.
            k = kernel[:, train]
            k = k - k[train].T @ (w / w.sum())
            k -= (k @ (w / w.sum()))[:, None]
            target = y[train] - np.average(y[train], weights=w)
            ridge = np.median(k[train].diagonal())
            coef = np.linalg.solve(k[train] + np.diag(ridge / w), target)
            scores.append(roc_auc_score(y[test], k[test] @ coef,
                                        sample_weight=weights[test]))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    auc = estimate(genes, data.outcome.to_numpy(), infer_groups(genes))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
