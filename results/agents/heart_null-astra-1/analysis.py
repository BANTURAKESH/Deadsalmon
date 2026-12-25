"""Estimate ECG discrimination with similarity groups as patient proxies."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


def recording_groups(x):
    # Use all unlabeled recordings only to define the split. Count each
    # distinct measurement once and put different units on a common scale.
    ranks = x.T.drop_duplicates().T.rank(pct=True).fillna(0.5)
    distance = cdist(ranks, ranks, metric="cityblock")
    np.fill_diagonal(distance, np.inf)
    nearest = distance <= distance.min(axis=1, keepdims=True)
    top_two = distance <= np.partition(distance, 1, axis=1)[:, 1:2]
    # Include reciprocal second neighbors to capture possible triplets.
    links = nearest | (top_two & top_two.T)
    return connected_components(links, directed=False)[1]


def estimate(data):
    x = data.filter(regex=r"^feature_[0-9]+$")
    y = data.outcome.to_numpy()
    groups = recording_groups(x)
    scores = []
    for seed in range(5):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            features = x.iloc[train].T.drop_duplicates().index
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(n_estimators=160, random_state=seed),
            )
            model.fit(x.loc[train, features], y[train])
            probability = model.predict_proba(x.loc[test, features])[:, 1]
            # Compare only scores produced by the same fitted model.
            scores.append(roc_auc_score(y[test], probability))
    return float(np.mean(scores))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    auc = estimate(pd.read_csv(source))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
