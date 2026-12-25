"""Estimate recording AUC with proxy groups because patient IDs are absent."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits


def proxy_groups(features):
    # Only split construction uses the full, unlabeled feature matrix.
    ranks = features.rank(pct=True).fillna(0.5).to_numpy()
    distances = squareform(pdist(ranks))
    # Emphasize measurements stable across mutual nearest-neighbor triples.
    nearest = np.sort(distances.argsort(axis=1)[:, :3], axis=1)
    triples, counts = np.unique(nearest, axis=0, return_counts=True)
    if sum(counts == 3) >= 10:
        within = ranks[triples[counts == 3]].var(axis=1).mean(axis=0)
        ratio = within / np.maximum(ranks.var(axis=0), 1e-10)
        distances = squareform(pdist(ranks / (0.12 + ratio)))
    # Normalize for differences in local density.
    scale = np.maximum(np.partition(distances, 10)[:, 10], 1e-10)
    distances /= scale[:, None]
    distances = distances + distances.T
    tree = linkage(squareform(distances), method="average")
    groups = fcluster(tree, max(10, len(features) // 9), criterion="maxclust")
    np.fill_diagonal(distances, np.inf)
    return groups, distances.argsort(axis=1)


def evaluate(features, y, groups, neighbors, purge=3):
    scores, weights = [], []
    for train, test in GroupKFold(10).split(features, y, groups):
        train = np.setdiff1d(train, neighbors[test, :purge])
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        if not pairs:
            continue
        transform = QuantileTransformer(n_quantiles=min(100, len(train)),
                                        random_state=42)
        model = LogisticRegression(C=0.01, solver="liblinear")
        model.fit(transform.fit_transform(features[train]) - 0.5, y[train])
        prediction = model.decision_function(transform.transform(features[test]) - 0.5)
        scores.append(roc_auc_score(y[test], prediction))
        weights.append(pairs)
    # Compare cases and controls scored by the same fitted model.
    return float(np.average(scores, weights=weights))


def main(source, destination):
    data = pd.read_csv(source).sort_values("sample_id")
    features = data.filter(regex=r"^feature_")
    groups, neighbors = proxy_groups(features)
    auc = evaluate(features.to_numpy(), data.outcome.to_numpy(), groups, neighbors)
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
