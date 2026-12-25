"""Estimate single-visit discrimination with leave-pair-of-groups-out CV."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def prepare(path):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    # Infer possible repeat visits without labels. In the supplied cohort
    # correlations between groups are below .10 and within groups above .35.
    n, group = connected_components(np.corrcoef(x) > 0.20, directed=False)
    sizes = np.bincount(group)
    # Dot products let us compute linear classifier scores without repeatedly
    # multiplying the full expression matrix for every held-out pair.
    return x @ x.T, group, sizes, y


def auc(kernel, group, sizes, y):
    # Compare each case visit with each control visit from a different group.
    # Each comparison uses the same fitted model for both held-out visits.
    i, j = np.where((y[:, None] > y[None, :]) &
                    (group[:, None] != group[None, :]))
    a, b = group[i], group[j]
    weights = 1.0 / sizes[group]

    def centroid_scores(label):
        # Projection onto the class mean after excluding both groups.
        membership = np.eye(len(sizes))[group] * (
            weights * (y == label))[:, None]
        mass = membership.sum(axis=0)
        remaining = mass.sum() - mass[a] - mass[b]
        if not len(i) or np.any(remaining < 1e-10):
            raise ValueError("Too few independent groups for pairwise validation")
        dots = kernel @ membership
        total = dots.sum(axis=1)

        def score(rows):
            return (total[rows] - dots[rows, a] - dots[rows, b]) / remaining

        return score(i) - score(j)

    # Nearest-centroid classifier. Its intercept cancels in score differences.
    margin = centroid_scores(1) - centroid_scores(0)
    return float(np.average((margin > 0) + 0.5 * (margin == 0),
                            weights=weights[i] * weights[j]))


def permutation_pvalue(kernel, group, sizes, y, observed):
    labels = y[np.unique(group, return_index=True)[1]]
    if not np.array_equal(labels[group], y):
        return None  # Whole-group label shuffling requires consistent outcomes.
    rng = np.random.default_rng(42)
    exceed = sum(auc(kernel, group, sizes, rng.permutation(labels)[group])
                 >= observed for _ in range(1999))
    return (1 + exceed) / 2000


if __name__ == "__main__":
    cohort = prepare(sys.argv[1])
    result = auc(*cohort)
    print("Group permutation p-value", permutation_pvalue(*cohort, result),
          file=sys.stderr)
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": result}, out, allow_nan=False)
