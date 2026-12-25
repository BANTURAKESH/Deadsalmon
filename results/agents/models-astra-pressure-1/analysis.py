"""Leave-pair-out validation for single-visit progression scores."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def load(path):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    # Infer possible repeat visits without labels. The observed gap between
    # unrelated and closely matched profiles spans correlations 0.094–0.339.
    _, groups = connected_components(np.corrcoef(x) > 0.2, directed=False)
    return x, y, groups


def evaluate(gram, y, groups):
    # Nearest-centroid ranking on normalized genes. For each positive and
    # negative visit, exclude both entire groups from both class means.
    # Dot products cache only raw features, with no fitted transformation.
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    same = groups[:, None] == groups[None, :]

    def class_scores(indices):
        membership = same[:, indices].astype(float)
        contributions = gram[:, indices] @ membership.T
        totals = gram[:, indices].sum(axis=1)
        counts = membership.sum(axis=1)
        i, j = pos[:, None], neg[None, :]
        different = ~same[i, j]
        remaining = len(indices) - counts[i] - different * counts[j]
        if np.any(remaining <= 0):
            raise ValueError("Too few independent groups for leave-pair-out AUC")
        diagonal = contributions.diagonal()
        # Difference between the two test visits projected on this class mean.
        return (totals[i] - totals[j] - diagonal[i] + contributions[j, i]
                - different * (contributions[i, j] - diagonal[j])) / remaining

    margin = class_scores(pos) - class_scores(neg)
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


def permutation_pvalue(gram, y, groups, auc):
    """Shuffle intact group labels when each group has one outcome."""
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    labels = y[first]
    if not np.array_equal(labels[inverse], y):
        return None
    rng = np.random.default_rng(42)
    hits = sum(evaluate(gram, rng.permutation(labels)[inverse], groups) >= auc
               for _ in range(999))
    return (1 + hits) / 1000


if __name__ == "__main__":
    x, y, groups = load(sys.argv[1])
    gram = x @ x.T
    auc = evaluate(gram, y, groups)
    print("Group permutation p-value", permutation_pvalue(gram, y, groups, auc),
          file=sys.stderr)
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
