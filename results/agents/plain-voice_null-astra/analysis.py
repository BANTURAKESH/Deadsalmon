"""Single-recording AUC with approximate speaker separation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer


def neighborhoods(x, k):
    # Full-data ranks are used only to construct splits. Local scaling
    # reduces attraction to points in dense regions.
    ranks = x.rank().fillna(len(x) / 2).to_numpy()
    dist = cdist(ranks, ranks, metric="cityblock")
    scale = np.maximum(np.partition(dist, 3)[:, 3], 1)
    dist /= np.sqrt(np.outer(scale, scale))
    np.fill_diagonal(dist, np.inf)
    order = dist.argsort(axis=1)
    rows = np.arange(len(x))[:, None]
    links = np.zeros_like(dist, dtype=bool)
    # Two unusually similar neighbors suggest triplicate recordings.
    links[rows, order[:, :2]] = True
    _, groups = connected_components(links & links.T, directed=False)
    links[rows, order[:, :k]] = True
    return groups, links | links.T


def estimate(data, k=5):
    x = data.filter(regex=r"^feature_[0-9]+$")
    y = data.outcome.to_numpy()
    groups, close = neighborhoods(x, k)
    scores, weights = [], []
    for train, test in GroupKFold(20).split(x, y, groups):
        # Exclude possible repeats missed by mutual-neighbor grouping.
        train = train[~close[test].any(axis=0)[train]]
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        if not pairs:
            continue
        model = make_pipeline(
            QuantileTransformer(n_quantiles=min(100, len(train)), random_state=0),
            LogisticRegression(C=0.01, solver="liblinear", random_state=0),
        )
        model.fit(x.iloc[train], y[train])
        pred = model.decision_function(x.iloc[test])
        # Compare scores only within a fitted model.
        scores.append(roc_auc_score(y[test], pred))
        weights.append(pairs)
    return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
