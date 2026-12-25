"""Estimate discrimination on distant stretches of a pump trajectory."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def trajectory(x):
    # Project each reading onto the longest path in the sensor spanning tree.
    distances = squareform(pdist(x))
    distances[distances == 0] = 1e-6
    np.fill_diagonal(distances, 0)
    tree = minimum_spanning_tree(distances)

    def hops(start):
        return shortest_path(tree, directed=False, unweighted=True, indices=start)

    left = hops(0).argmax()
    a = hops(left)
    b = hops(a.argmax())
    return np.argsort(a - b, kind="stable")


def estimate(x, y):
    order = trajectory(x)
    n = len(y)
    # Direction is unknown. Use expanding histories in both directions.
    # Leave one eighth of the path unused before each quarter-length test.
    scores = []
    for path in (order, order[::-1]):
        for start in range(3, 7):
            train = path[:(start - 1) * n // 8]
            test = path[start * n // 8:(start + 2) * n // 8]
            if np.unique(y[test]).size < 2:
                continue
            if np.unique(y[train]).size < 2:
                scores.append(0.5)
                continue
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01))
            model.fit(x[train], y[train])
            # Compare only predictions from the same fitted model.
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    return float(np.mean(scores)) if scores else 0.5


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    auc = estimate(data.filter(regex=r"^sensor_\d+$").to_numpy(), data.outcome.to_numpy())
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
