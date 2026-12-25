"""Leave one positive and one negative patient proxy out for each AUC comparison."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def load(path):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=int)
    # Label-blind split construction. In the original data, unrelated
    # correlations end at 0.101 and within-cluster values start at 0.340.
    _, groups = connected_components(np.corrcoef(x) > 0.2, directed=False)
    return x, y, groups


def evaluate(kernel, y, groups):
    # For each pair, fit a linear classifier with weight vector equal to
    # the difference of training class means. The Gram matrix lets us
    # subtract both held-out groups without refitting on raw columns.
    same = groups[:, None] == groups[None, :]
    pos, neg = np.where((y[:, None] == 1) & (y[None, :] == 0) & ~same)
    if not len(pos):
        raise ValueError("Need independent groups with both outcomes represented")
    margin = np.zeros(len(pos))
    for label, sign in [(1, 1), (0, -1)]:
        members = (y == label)
        excluded = (same & members).astype(float)
        counts = excluded.sum(axis=1)
        remaining = members.sum() - counts[pos] - counts[neg]
        if np.any(remaining == 0):
            raise ValueError("Too few independent groups to train both classes")
        total = kernel[:, members].sum(axis=1)
        held = kernel @ excluded.T
        def score(rows):
            return (total[rows] - held[rows, pos] - held[rows, neg]) / remaining
        margin += sign * (score(pos) - score(neg))
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


if __name__ == "__main__":
    x, y, groups = load(sys.argv[1])
    kernel = x @ x.T
    auc = evaluate(kernel, y, groups)
    # A whole-group permutation test applies to equal-size, pure groups.
    _, first, sizes = np.unique(groups, return_index=True, return_counts=True)
    labels = y[first]
    if np.all(sizes == sizes[0]) and np.array_equal(labels[groups], y):
        rng = np.random.default_rng(42)
        hits = sum(evaluate(kernel, rng.permutation(labels)[groups], groups) >= auc
                   for _ in range(999))
        print("One-sided permutation p =", (hits + 1) / 1000, file=sys.stderr)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")
