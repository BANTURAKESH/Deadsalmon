"""Estimate generalization across separated stretches of pump operation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def trajectory(x):
    # Nearby readings form a long chain. Use distance along its spanning
    # tree from a diameter endpoint as a proxy for time, for splitting only.
    tree = minimum_spanning_tree(cdist(x, x))
    distances = shortest_path(tree, directed=False, indices=0)
    position = shortest_path(tree, directed=False, indices=distances.argmax())
    return np.argsort(position)


def scores(x, y):
    order = trajectory(x)
    # Direction is unknown. Evaluate expanding histories from both ends.
    # At about 80 steps pairwise distances approach their long-lag level.
    gap = min(80, len(order) // 6)
    for sequence in (order, order[::-1]):
        blocks = np.array_split(sequence, 5)
        for test in blocks[2:]:
            start = np.flatnonzero(sequence == test[0])[0]
            train = sequence[:start - gap]
            if np.unique(y[test]).size < 2:
                continue
            if np.unique(y[train]).size < 2:
                yield 0.5
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01))
            model.fit(x[train], y[train])
            yield roc_auc_score(y[test], model.decision_function(x[test]))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^sensor_").to_numpy(dtype=float)
    aucs = list(scores(x, data["outcome"].to_numpy()))
    if not aucs:
        raise ValueError("No test block contains both states")
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(np.mean(aucs))}, output)
