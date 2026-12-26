import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def evaluate(x, y, splits):
    scores, weights = [], []
    for train, test in splits:
        pos = y[test].sum()
        pairs = pos * (len(test) - pos)
        if not pairs or np.unique(y[train]).size < 2:
            continue
        scaler = StandardScaler().fit(x[train])
        a = scaler.transform(x[train]).clip(-4, 4)
        b = scaler.transform(x[test]).clip(-4, 4)
        model = SVC(C=1, class_weight="balanced").fit(a, y[train])
        scores.append(roc_auc_score(y[test], model.decision_function(b)))
        weights.append(pairs)
    # Compare only predictions made by the same fitted classifier.
    return float(np.average(scores, weights=weights))


def splits(features):
    # Outcome-blind split construction only. Ranks limit outlier influence.
    groups = np.asarray(find_groups(features.to_numpy()).groups)
    ranks = features.rank(pct=True).to_numpy()
    distance = cdist(ranks, ranks)
    np.fill_diagonal(distance, np.inf)
    neighbors = distance.argsort(axis=1)[:, :5]
    rng = np.random.default_rng(273)
    for _ in range(3):
        for block in np.array_split(rng.permutation(np.unique(groups)), 12):
            held = np.isin(groups, block)
            eligible = ~held
            # Guard against missed repeats in either direction.
            eligible[neighbors[held].ravel()] = False
            eligible[held[neighbors].any(axis=1)] = False
            yield np.flatnonzero(eligible), np.flatnonzero(held)


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    features = data.filter(regex=r"^feature_").astype(float)
    auc = evaluate(features.to_numpy(), data.outcome.to_numpy(), splits(features))
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out)
