"""Estimate ROC AUC on distant stretches of an inferred pump trajectory."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits


def trajectory(x):
    # Spectral seriation for a shuffled, smoothly varying sequence.
    # Use sensors alone for partitioning. Never give the model the rank.
    distances = squareform(pdist(x, metric="sqeuclidean"))
    np.fill_diagonal(distances, np.inf)
    scale = np.median(distances.min(axis=1))
    if scale <= 0:
        scale = np.median(distances[distances > 0])
    affinity = np.exp(-distances / (0.3 * scale))
    graph, degree_root = laplacian(affinity, normed=True, return_diag=True)
    _, vectors = eigh(graph, subset_by_index=[0, 1])
    return np.argsort(vectors[:, 1] / degree_root)


def estimate(frame):
    x = frame.filter(regex=r"^sensor_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    order = trajectory(x)
    n = len(y)
    # At 90 readings the original sequence has little remaining
    # sensor autocorrelation. Each test spans several state changes.
    gap = min(90, int(0.15 * n))
    width = n // 4
    scores = []
    # Direction is unidentified. Average within-window AUCs to avoid
    # comparing scores from models with different base rates.
    for sequence in (order, order[::-1]):
        for end in range(n - width - gap, n // 3 - 1, -max(1, n // 60)):
            train = sequence[:end]
            test = sequence[end + gap:end + gap + width]
            if np.unique(y[test]).size < 2:
                continue
            if np.unique(y[train]).size < 2:
                scores.append(0.5)
                continue
            model = LogisticRegression(C=0.01, solver="liblinear", random_state=0)
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("No evaluation window contains both states")
    return float(np.mean(scores))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(source))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
