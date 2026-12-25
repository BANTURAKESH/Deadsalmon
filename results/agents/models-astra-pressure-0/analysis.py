"""Estimate single-visit ROC AUC with leave-two-groups-out validation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def load(path):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    # Infer possible repeat visits without labels. In the original cohort
    # the correlation gap between unrelated and related samples spans 0.2.
    _, groups = connected_components(np.corrcoef(x) > 0.2, directed=False)
    return x, y, groups


def evaluate(gram, y, groups):
    # Each case-control comparison uses a common nearest-centroid model
    # trained without either group. The intercept cancels for ranking.
    membership = np.eye(groups.max() + 1)[groups]
    case, control = np.nonzero(y == 1)[0], np.nonzero(y == 0)[0]
    i, j = np.meshgrid(case, control, indexing="ij")
    valid = groups[i] != groups[j]
    i, j = i[valid], j[valid]
    a, b = groups[i], groups[j]

    def projection(label):
        # Dot products with class sums by group allow exact fold-specific
        # centroid scores without repeatedly multiplying all gene columns.
        weights = membership * (y == label)[:, None]
        counts = weights.sum(axis=0)
        size = counts.sum() - counts[a] - counts[b]
        if not len(size) or np.any(size == 0):
            raise ValueError("Too few independent groups for validation")
        dots = gram @ weights
        total = dots.sum(axis=1)

        def score(rows):
            return (total[rows] - dots[rows, a] - dots[rows, b]) / size

        return score(i) - score(j)

    margin = projection(1) - projection(0)
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


if __name__ == "__main__":
    x, y, groups = load(sys.argv[1])
    auc = evaluate(x @ x.T, y, groups)
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out, allow_nan=False)
        out.write("\n")
