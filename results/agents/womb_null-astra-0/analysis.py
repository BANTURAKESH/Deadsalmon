"""Gene-only nearest-centroid classifier with a cluster holdout sensitivity analysis."""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage


def expression_tree(x):
    # Outcome-blind blocking only. Downweight high counts and remove broad
    # expression gradients so local similarities can influence the blocks.
    z = np.sqrt(np.expm1(x))
    z -= z.mean(axis=0)
    u = np.linalg.eigh(z @ z.T)[1][:, -3:]
    z -= u @ (u.T @ z)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return linkage(z, method="ward")


def blocked_auc(x, y, groups):
    # Compare every case/control cell pair from distinct blocks using the
    # same training set for both scores. No cross-fold calibration needed.
    wins = pairs = 0
    for i, j in combinations(np.unique(groups), 2):
        left, right = groups == i, groups == j
        train = ~(left | right)
        if np.unique(y[train]).size < 2:
            continue
        # Difference in squared distances to training class means, up to
        # a positive scale and a constant that cancel in pair comparisons.
        direction = x[train & y].mean(0) - x[train & ~y].mean(0)
        scores = x @ direction
        for a, b in [(left, right), (right, left)]:
            diff = scores[a & y, None] - scores[b & ~y]
            wins += np.count_nonzero(diff > 0) + 0.5 * np.count_nonzero(diff == 0)
            pairs += diff.size
    return wins / pairs if pairs else np.nan


def estimate(frame):
    x = frame.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy(dtype=bool)
    tree = expression_tree(x)
    # No patient identifiers. Average across several coarse cuts to reduce
    # dependence on a single assumed resolution. These are not patient IDs.
    estimates = [blocked_auc(x, y, cut_tree(tree, n_clusters=k).ravel())
                 for k in (5, 8, 10)]
    if not np.isfinite(estimates).any():
        raise ValueError("No evaluable case-control pairs")
    return float(np.nanmean(estimates))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
