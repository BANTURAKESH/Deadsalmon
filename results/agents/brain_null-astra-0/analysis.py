"""Estimate single-sample discrimination with inferred donor groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


def proxy_groups(x):
    # Unsupervised split design only. Remove broad expression patterns
    # to reveal unusually similar profiles across tissue samples.
    z = StandardScaler().fit_transform(x)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    k = min(12, len(s) // 4)
    residual = z - (u[:, :k] * s[:k]) @ vt[:k]
    tree = linkage(residual, method="average", metric="correlation")
    # In the supplied data, pairs and triples form above correlation
    # 0.25, then merging resumes below 0.19.
    return fcluster(tree, 1 - 0.22, criterion="distance")


def estimate(x, y, groups):
    splits = GroupShuffleSplit(n_splits=200, test_size=0.25, random_state=42)
    aucs = []
    for train, test in splits.split(x, y, groups):
        positive = y[test] == 1
        if positive.all() or not positive.any() or np.ptp(y[train]) == 0:
            continue
        scaler = StandardScaler().fit(x[train])
        a = scaler.transform(x[train])
        b = scaler.transform(x[test])
        # Linear ridge classifier in dual form, fixed unit penalty
        # for the kernel normalized by number of genes.
        kernel = (a @ a.T) / x.shape[1]
        weights = np.linalg.solve(kernel + np.eye(len(train)),
                                  y[train] - y[train].mean())
        scores = b @ (a.T @ weights) / x.shape[1]
        # Compare cases and controls scored by the same fitted model.
        diff = scores[positive, None] - scores[~positive]
        aucs.append((diff > 0).mean() + 0.5 * (diff == 0).mean())
    if not aucs:
        raise ValueError("No grouped split contained both diagnoses in each set")
    return float(np.mean(aucs))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    auc = estimate(genes, data["outcome"].to_numpy(), proxy_groups(genes))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
