"""Estimate AUC by leave-pair-out validation with a similarity buffer."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def estimate(data):
    y = data["outcome"].to_numpy(dtype=int)
    x = data.filter(regex=r"^feature_\d+$").to_numpy(dtype=float)
    # Compress extreme staining measurements without fitting on test rows.
    x = np.arcsinh(np.clip(np.nan_to_num(x), -6, 6))
    distances = cdist(x, x, metric="cosine")
    np.fill_diagonal(distances, -1)
    order = distances.argsort(axis=1)

    # Compound IDs are unavailable. Exclude each test profile and its
    # closest matches, varying the buffer to allow for imperfect matching.
    # Both members of an AUC pair must use the same training set.
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    neighbors = 10
    n = len(y)
    buffers = sorted({min(b, max(1, (n - neighbors) // 2))
                      for b in (12, 20, 30)})
    votes = np.zeros((len(positive), len(negative)), dtype=int)
    for size in buffers:
        excluded = np.zeros((n, n), dtype=bool)
        np.put_along_axis(excluded, order[:, :size], True, axis=1)
        # At most another 'size' candidates can be excluded by the partner.
        candidates = order[:, size:2 * size + neighbors]
        for row, i in enumerate(positive):
            left = candidates[i]
            right = candidates[negative]
            keep_left = ~excluded[negative[:, None], left]
            keep_right = ~excluded[i, right]
            votes[row] += count_votes(y[left], keep_left, neighbors)
            votes[row] -= count_votes(y[right], keep_right, neighbors)
    return float((votes > 0).mean() + 0.5 * (votes == 0).mean())


def count_votes(labels, eligible, k):
    selected = eligible & (eligible.cumsum(axis=1) <= k)
    return (selected * labels).sum(axis=1)


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
