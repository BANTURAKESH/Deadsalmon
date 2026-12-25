"""Estimate recording AUC with inferred speaker groups."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC


def nearby(x, binary, metric):
    distances = cdist(x, x, metric)
    if binary is not None:
        distances[binary[:, None] != binary] = np.inf
    # Correct for speakers in unusually dense or sparse regions.
    scale = np.sort(distances, axis=1)[:, 3:13].mean(axis=1)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1)
    distances /= np.sqrt(np.outer(scale, scale))
    np.fill_diagonal(distances, np.inf)
    return distances.argsort(axis=1)[:, :2]


def speaker_groups(x):
    # Only split construction sees all recordings. No outcomes are used.
    n = len(x)
    ranks = (rankdata(x, axis=0) - 0.5) / n
    # The sole balanced binary measurement appears stable across repeats.
    binary = None
    for col in x.T:
        _, counts = np.unique(col, return_counts=True)
        if len(counts) == 2 and counts.min() >= 13:
            binary = col
            break
    first = nearby(ranks, binary, "cityblock")[:, 0]
    rows = np.arange(n)
    mutual = (first[first] == rows) & (rows < first)
    # Use mutual neighbors to estimate within-speaker variation.
    # Downweight directions that vary substantially between repeats.
    z = ndtri(ranks)
    delta = z[mutual] - z[first[mutual]]
    cov = delta.T @ delta / max(len(delta), 1)
    chol = np.linalg.cholesky(cov + 0.25 * np.eye(x.shape[1]))
    whitened = np.linalg.solve(chol, z.T).T
    neighbors = nearby(whitened, binary, "sqeuclidean")
    # Assume three takes per speaker. Keep ambiguous links together too.
    graph = np.zeros((n, n), dtype=bool)
    graph[rows[:, None], neighbors] = True
    return connected_components(graph, directed=False)[1]


def estimate(x, y, groups):
    scores = []
    for seed in range(10):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            # Empirical percentiles fitted on training recordings only.
            a = (rankdata(x[train], axis=0) - 0.5) / len(train)
            b = np.column_stack([
                np.searchsorted(sorted_col, col[test]) + np.searchsorted(sorted_col, col[test], side="right")
                for sorted_col, col in zip(np.sort(x[train], axis=0).T, x.T)
            ]) / (2 * len(train))
            model = SVC(C=2, kernel="rbf").fit(a, y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(b)))
    if not scores:
        raise ValueError("No usable grouped folds")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]).sort_values("sample_id")
    features = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    labels = data["outcome"].to_numpy()
    auc = estimate(features, labels, speaker_groups(features))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
