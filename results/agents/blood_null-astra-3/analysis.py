"""Single-visit prediction with inferred patient groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.linalg import solve


def infer_groups(x):
    # Partial correlations between samples suppress shared expression factors.
    # Use no labels. The constant term accounts for the shared mean.
    z = x - x.mean(axis=0)
    gram = z @ z.T
    scale = np.median(np.linalg.eigvalsh(gram))
    precision = np.linalg.inv(gram + scale * (0.3 * np.eye(len(x)) + 8))
    sd = np.sqrt(precision.diagonal())
    similarity = -precision / np.outer(sd, sd)
    # Valley between background similarities and likely repeat visits.
    return connected_components(similarity > 0.16, directed=False)[1]


def evaluate(x, groups, labels):
    # Each column is one outcome vector, allowing permutation checks.
    sizes = np.bincount(groups)
    weights = 1 / sizes[groups]
    rng = np.random.default_rng(724)
    total = np.zeros(labels.shape[1])
    pairs = np.zeros_like(total)
    for _ in range(20):
        for held in np.array_split(rng.permutation(len(sizes)), 5):
            test = np.isin(groups, held)
            train = ~test
            w = weights[train]
            center = np.average(x[train], axis=0, weights=w)
            a = x[train] - center
            # Weighted ridge regression in dual form. The intercept drops
            # out of all within-fold score comparisons.
            target = labels[train] - np.average(labels[train], axis=0, weights=w)
            kernel = a @ a.T + np.diag(2000 / w)
            coef = solve(kernel, target, assume_a='pos')
            scores = ((x[test] - center) @ a.T) @ coef
            # Give each group equal weight and exclude within-group pairs.
            i, j = np.where(groups[test, None] != groups[test][None, :])
            y = labels[test]
            wt = weights[test]
            mass = (wt[i] * wt[j])[:, None] * y[i] * (1 - y[j])
            diff = scores[i] - scores[j]
            total += (mass * ((diff > 0) + 0.5 * (diff == 0))).sum(axis=0)
            pairs += mass.sum(axis=0)
    return total / pairs


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r'^gene_[0-9]+$').to_numpy(dtype=float)
    y = data['outcome'].to_numpy(dtype=float)
    auc = evaluate(x, infer_groups(x), y[:, None])[0]
    with open(destination, 'w') as out:
        json.dump({'auc': float(auc)}, out, allow_nan=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
