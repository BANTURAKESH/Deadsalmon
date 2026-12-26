"""Estimate new-patient AUC by repeated grouped cross-validation."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def groups(x, cutoff=0.17):
    # Split construction only. Regularized partial correlations suppress
    # shared expression patterns to identify possible repeat visits.
    z = x - x.mean(0)
    k = z @ z.T
    reg = max(0.12 * k.diagonal().mean(), 1e-10)
    h = np.linalg.inv(k + reg * np.eye(len(x)))
    s = np.sqrt(h.diagonal())
    return connected_components(-h / s[:, None] / s > cutoff, directed=False)[1]


def evaluate(x, y, g, repeats=20):
    # Columns of y can include permutations for a separate null check.
    sizes = np.bincount(g)
    weights = 1.0 / sizes[g]
    wins = np.zeros(y.shape[1])
    pairs = np.zeros_like(wins)
    for seed in range(repeats):
        folds = KFold(min(5, len(sizes)), shuffle=True, random_state=seed)
        for _, held in folds.split(sizes):
            test = np.isin(g, held)
            train = ~test
            wt = weights[train]
            center = wt / wt.sum()
            mean = center @ x[train]
            a = x[train] - mean
            b = x[test] - mean
            # Dual ridge classifier with equal total weight per group.
            k = a @ a.T
            penalty = max(0.5 * k.diagonal().mean(), 1e-10)
            k.flat[::len(a)+1] += penalty / wt
            target = y[train] - center @ y[train]
            score = (b @ a.T) @ np.linalg.solve(k, target)
            # Compare only distinct groups scored by the same model.
            i, j = np.triu_indices(test.sum(), 1)
            keep = g[test][i] != g[test][j]
            i, j = i[keep], j[keep]
            diff = y[test][i] - y[test][j]
            weight = (weights[test][i] * weights[test][j])[:, None]
            pairs += (weight * abs(diff)).sum(0)
            wins += (weight * diff * np.sign(score[i] - score[j])).sum(0)
    return 0.5 + 0.5 * wins / pairs


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=float)
    with threadpool_limits(limits=1):
        auc = evaluate(x, y[:, None], groups(x))[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
