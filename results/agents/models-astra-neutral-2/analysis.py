"""Estimate single-visit AUC by leaving out pairs of inferred patients."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def prepare(frame):
    x = frame.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy(dtype=int)
    # On the original cohort correlations split below .08 and above .31.
    # Use expression alone to link likely repeat visits.
    _, groups = connected_components(np.corrcoef(x) > 0.20, directed=False)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    # For each positive-negative comparison exclude BOTH entire groups.
    # The linear classifier scores visits by projection onto the difference
    # of training class means. Precompute dot products to reuse across fits.
    return x @ x.T, y, groups, members


def estimate(gram, y, groups, members):
    membership = np.eye(len(members))[groups]
    pos = membership * y[:, None]
    neg = membership - pos
    counts = np.stack([neg.sum(axis=0), pos.sum(axis=0)])
    dots = np.stack([gram @ neg, gram @ pos])
    totals = dots.sum(axis=2)
    sizes = counts.sum(axis=1)
    wins = comparisons = 0
    for a in np.flatnonzero(counts[1]):
        i = members[a][y[members[a]] == 1]
        for b in np.flatnonzero(counts[0]):
            if a == b:
                continue
            j = members[b][y[members[b]] == 0]
            rows = np.concatenate([i, j])
            means = ((totals[:, rows] - dots[:, rows, a] - dots[:, rows, b])
                     / (sizes - counts[:, a] - counts[:, b])[:, None])
            scores = means[1] - means[0]
            diff = scores[:len(i), None] - scores[len(i):]
            wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            comparisons += diff.size
    return float(wins / comparisons)


def permutation_pvalue(gram, y, groups, members):
    """Supplementary one-sided test for the original constant-label groups."""
    labels = y[[idx[0] for idx in members]]
    assert np.array_equal(labels[groups], y)
    observed = estimate(gram, y, groups, members)
    rng = np.random.default_rng(42)
    exceedances = sum(
        estimate(gram, rng.permutation(labels)[groups], groups, members) >= observed
        for _ in range(999)
    )
    return (1 + exceedances) / 1000


if __name__ == "__main__":
    auc = estimate(*prepare(pd.read_csv(sys.argv[1])))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
