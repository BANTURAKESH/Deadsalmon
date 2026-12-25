"""Recording AUC with approximate speaker separation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC


def speaker_groups(x):
    # The dimensions resemble the Parkinson speech dataset with three
    # recordings per person. This is an assumption, not a patient key.
    ranks = x.rank(pct=True).fillna(.5).to_numpy()
    dist = cdist(ranks, ranks, 'cityblock')
    binary = x.loc[:, x.nunique() == 2]
    if binary.shape[1] == 1:
        dist += dist.mean() * cdist(binary, binary, 'hamming')
    # Adjust for local density before matching triples.
    radius = np.sort(dist)[:, min(6, len(x)-1)]
    dist -= (radius[:, None] + radius[None, :]) / 2
    np.fill_diagonal(dist, np.inf)
    groups = np.full(len(x), -1)
    for g in range(len(x)//3):
        active = np.flatnonzero(groups < 0)
        a, b = np.argpartition(dist[active], 1, axis=1)[:, :2].T
        cost = dist[active, a] + dist[active, b] + dist[a, b]
        i = cost.argmin()
        rows = [active[i], a[i], b[i]]
        groups[rows] = g
        dist[:, rows] = np.inf
    groups[groups < 0] = len(x)//3
    return groups


def evaluate(x, y, groups, purge=0):
    # Omit the binary attribute, which could represent demographic data.
    features = x.loc[:, x.nunique() > 2].to_numpy()
    if purge:
        ranks = x.rank(pct=True).fillna(.5)
        nearest = cdist(ranks, ranks, 'cityblock').argsort(axis=1)[:, 1:purge+1]
    scores = []
    for train, test in GroupKFold(5).split(features, y, groups):
        if purge:
            train = np.setdiff1d(train, nearest[test])
        if len(np.unique(y[test])) < 2:
            continue
        transform = QuantileTransformer(n_quantiles=min(100, len(train)), random_state=42)
        fit = transform.fit_transform(features[train])
        held = transform.transform(features[test])
        model = SVC(C=2, gamma='scale')
        model.fit(np.nan_to_num(fit, nan=.5), y[train])
        pred = model.decision_function(np.nan_to_num(held, nan=.5))
        scores.append(roc_auc_score(y[test], pred))
    return np.mean(scores)


def main(source, target):
    data = pd.read_csv(source)
    x = data.filter(regex=r'^feature_')
    y = data.outcome.to_numpy()
    # Guard against likely repeats assigned to different triples.
    auc = evaluate(x, y, speaker_groups(x), purge=2)
    with open(target, 'w') as stream:
        json.dump({'auc': float(auc)}, stream, allow_nan=False)


if __name__ == '__main__':
    main(*sys.argv[1:])
