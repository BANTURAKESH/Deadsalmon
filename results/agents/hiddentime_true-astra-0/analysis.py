"""Estimate sensor discrimination on separated stretches of operation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import roc_auc_score


def inferred_order(x):
    # A slowly moving process traces a path in sensor space. Project
    # branches of the spanning tree onto its longest path by hop count.
    # This unlabeled proxy is used only for constructing validation folds.
    tree = minimum_spanning_tree(squareform(pdist(x)))
    hops = shortest_path(tree, directed=False, unweighted=True)
    left, right = np.unravel_index(hops.argmax(), hops.shape)
    return np.argsort(hops[left] - hops[right])


def estimate(x, y, folds=5, gap=60):
    order = inferred_order(x)
    x, y = x[order], y[order]
    positions = np.arange(len(y))
    scores = []
    # Typical sensor distances approach their long-lag level after
    # roughly 60 positions. Leave that buffer on each side of a block.
    gap = min(gap, len(y) // 10)
    for test in np.array_split(positions, folds):
        train = (positions < test[0] - gap) | (positions > test[-1] + gap)
        if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
            continue
        # Nearest-centroid classifier on the common sensor scale.
        # The constant offset cancels when ranking within a fold.
        direction = x[train & (y == 1)].mean(0) - x[train & (y == 0)].mean(0)
        scores.append(roc_auc_score(y[test], x[test] @ direction))
    if not scores:
        raise ValueError("No separated fold has both classes in train and test")
    return float(np.mean(scores))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    data = pd.read_csv(source)
    sensors = data.filter(regex=r"^sensor_[0-9]+$").to_numpy(dtype=float)
    auc = estimate(sensors, data["outcome"].to_numpy())
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
