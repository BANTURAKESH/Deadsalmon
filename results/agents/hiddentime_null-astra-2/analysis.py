"""Estimate transfer to distant operating periods without timestamp labels."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def operating_order(x):
    # Spectral seriation of a chain of similar readings. Only the split
    # design uses this graph. Its direction has no calendar interpretation.
    distance = cdist(x, x, "sqeuclidean")
    nearest = np.partition(distance, 1, axis=1)[:, 1]
    scale = max(float(np.median(nearest)), 1e-12)
    affinity = np.exp(-2 * distance / scale)
    _, vectors = eigh(laplacian(affinity), subset_by_index=[1, 1])
    return vectors[:, 0].argsort()


def estimate(frame):
    x = frame.filter(regex=r"^sensor_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    order = operating_order(x)
    x, y = x[order], y[order]
    positions = np.arange(len(y))
    # Sensor similarity decays over roughly 100 positions in the supplied
    # data. Leave a full block as a buffer on each side of every test set.
    gap = len(y) // 5
    scores = []
    for test in np.array_split(positions, 5):
        train = (positions < test[0] - gap) | (positions > test[-1] + gap)
        if np.unique(y[test]).size < 2:
            continue  # No positive-negative pairs to rank.
        if np.unique(y[train]).size < 2:
            scores.append(0.5)  # Constant prediction.
            continue
        model = LogisticRegression(C=0.01, max_iter=1000)
        model.fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No held-out block contains both outcomes")
    return float(np.mean(scores))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    auc = estimate(pd.read_csv(source))
    with open(destination, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")
