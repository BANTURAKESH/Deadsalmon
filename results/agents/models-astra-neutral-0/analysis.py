"""Estimate single-visit discrimination on previously unseen patients."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def load(path):
    data = pd.read_csv(path)
    genes = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    # Infer likely repeat visits without using outcomes. The cutoff lies
    # between the background and repeat-visit correlations in this cohort.
    _, groups = connected_components(np.corrcoef(genes) > 0.2, directed=False)
    return genes, data["outcome"].to_numpy(), groups


def estimate(kernel, outcome, groups):
    # Leave one positive and one negative group out together. Each test
    # comparison uses the same fitted classifier for both visits.
    pos = np.flatnonzero(outcome == 1)
    neg = np.flatnonzero(outcome == 0)
    gp, gn = groups[pos, None], groups[None, neg]
    valid = gp != gn
    scores = []
    for train in (pos, neg):
        # Class centroid score x @ mean(train). Sum inner products by
        # group so both held-out groups can be removed for every pair.
        membership = groups[train, None] == np.arange(groups.max() + 1)
        counts = membership.sum(axis=0)
        sums = kernel[:, train] @ membership.astype(float)
        total = sums.sum(axis=1)
        size = len(train) - counts[gp] - counts[gn]

        def score(rows):
            return (total[rows] - sums[rows, gp] - sums[rows, gn]) / np.maximum(size, 1)

        valid &= size > 0
        scores.append(score(pos[:, None]) - score(neg[None, :]))

    # Rank by projection onto the positive minus negative centroid.
    margin = (scores[0] - scores[1])[valid]
    if not margin.size:
        raise ValueError("Too few independent groups to estimate AUC")
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


if __name__ == "__main__":
    x, y, group = load(sys.argv[1])
    auc = estimate(x @ x.T, y, group)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
