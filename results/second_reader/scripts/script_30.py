"""Estimate ECG discrimination with similarity groups as proxy patient IDs."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer


def proxy_groups(x):
    # Only split construction sees all ECGs. Reduce the influence of blocks
    # of correlated measurements using a ridge-regularized whitening metric.
    z = x.rank(pct=True).fillna(0.5).to_numpy()
    z = z - z.mean(axis=0)
    gram = z @ z.T
    kernel = np.linalg.solve(gram + 20 * np.eye(len(z)), gram)
    norm = np.sqrt(np.maximum(kernel.diagonal(), 1e-12))
    similarity = kernel / np.outer(norm, norm)
    np.fill_diagonal(similarity, -np.inf)
    # Keep nearest neighbors and additional strong links together, including
    # chains of recordings. The cosine cutoff is a heuristic for this dataset.
    edges = similarity > 0.21
    edges[np.arange(len(z)), similarity.argmax(axis=1)] = True
    groups = connected_components(edges, directed=False)[1]
    if np.bincount(groups).max() > len(z) / 5:
        # Avoid a giant component when the similarity distribution shifts.
        edges[:] = False
        edges[np.arange(len(z)), similarity.argmax(axis=1)] = True
        groups = connected_components(edges, directed=False)[1]
    return groups


def estimate(x, y, groups):
    scores = []
    for seed in range(10):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            # Fit empirical percentiles only on training ECGs. Missing values
            # map to the middle of the distribution.
            scale = QuantileTransformer(n_quantiles=min(100, len(train)),
                                        random_state=seed)
            a = np.nan_to_num(scale.fit_transform(x.iloc[train]) - 0.5)
            b = np.nan_to_num(scale.transform(x.iloc[test]) - 0.5)
            model = LogisticRegression(C=0.03).fit(a, y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(b)))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    features = data.filter(regex=r"^feature_[0-9]+$")
    auc = estimate(features, data.outcome.to_numpy(), proxy_groups(features))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
