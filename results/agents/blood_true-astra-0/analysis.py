"""Estimate single-visit discrimination with inferred patient groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def visit_groups(x, threshold=0.21):
    # Use expression only for split construction. Partial correlations
    # discount broad expression patterns shared by many samples.
    centered = x - x.mean(axis=0)
    precision = np.linalg.pinv(centered @ centered.T, hermitian=True)
    scale = np.sqrt(np.maximum(precision.diagonal(), 1e-15))
    similarity = -precision / np.outer(scale, scale)
    return connected_components(similarity > threshold, directed=False)


def estimate(x, y, threshold=0.21):
    count, groups = visit_groups(x, threshold)
    if count < 2:
        raise ValueError("Too few independent groups for validation")
    rng = np.random.default_rng(712)
    members = [np.flatnonzero(groups == i) for i in range(count)]
    scores = []
    # Sample one visit per group each repeat so frequent visitors have
    # equal influence and the classifier needs only one blood draw.
    for _ in range(40):
        rows = np.array([rng.choice(indices) for indices in members])
        folds = KFold(min(5, count), shuffle=True,
                      random_state=int(rng.integers(2**31)))
        for train, test in folds.split(rows):
            a, b = rows[train], rows[test]
            if np.unique(y[b]).size < 2 or np.unique(y[a]).size < 2:
                continue
            # Dual ridge classifier with unpenalized intercept. Only
            # within-fold rankings matter, so omit the constant offset.
            center = x[a].mean(axis=0)
            z = x[a] - center
            kernel = z @ z.T
            penalty = 0.01 * kernel.diagonal().mean() + 1e-10
            alpha = np.linalg.solve(kernel + penalty * np.eye(len(a)),
                                    y[a] - y[a].mean())
            prediction = (x[b] - center) @ (z.T @ alpha)
            scores.append(roc_auc_score(y[b], prediction))
    if not scores:
        raise ValueError("No folds with both classes")
    return float(np.mean(scores))


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    with threadpool_limits(limits=1):
        auc = estimate(x, y)
    with open(destination, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
