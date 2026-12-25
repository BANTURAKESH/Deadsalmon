"""Blocked validation along a sensor-derived approximation of time."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def load(path):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^sensor_\d+$").to_numpy(dtype=float)
    # The similarity tree resembles a path with short side branches.
    # Distance from an endpoint approximates position up to reversal.
    distance = np.clip(1 - np.corrcoef(x), 1e-6, 2)
    np.fill_diagonal(distance, 0)
    tree = minimum_spanning_tree(distance)
    hops = shortest_path(tree, directed=False, unweighted=True)
    endpoint = np.argmax(hops) // len(x)
    order = np.argsort(hops[endpoint], kind="stable")
    return x[order], data.outcome.to_numpy()[order]


def evaluate(x, y, gap=70):
    # Sensor similarity falls near baseline after about 70 positions.
    # Only compare pairs scored by the same model.
    index = np.arange(len(y))
    total = pairs = 0
    for test in np.array_split(index, 5):
        train = (index < test[0] - gap) | (index > test[-1] + gap)
        positives = y[test].sum()
        weight = positives * (len(test) - positives)
        if not weight:
            continue
        auc = 0.5
        if np.unique(y[train]).size == 2:
            scaler = StandardScaler().fit(x[train])
            model = LogisticRegression(C=0.01, solver="liblinear", random_state=0)
            model.fit(scaler.transform(x[train]), y[train])
            scores = model.decision_function(scaler.transform(x[test]))
            auc = roc_auc_score(y[test], scores)
        total += weight * auc
        pairs += weight
    if not pairs:
        raise ValueError("No test block contains both states")
    return float(total / pairs)


if __name__ == "__main__":
    result = evaluate(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
