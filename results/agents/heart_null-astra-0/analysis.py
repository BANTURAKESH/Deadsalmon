"""Estimate ROC AUC with similar recordings held out together."""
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
    # For splitting only. Emphasize continuous measurements over repeated
    # discrete counts. Ranks put different measurement units on equal scales.
    distinct = x.nunique()
    continuous = x.loc[:, distinct > 0.12 * len(x)]
    if continuous.empty:
        continuous = x.loc[:, distinct > 1]
    ranks = continuous.rank(pct=True).fillna(0.5)
    distances = cdist(ranks, ranks, metric="cityblock")
    np.fill_diagonal(distances, np.inf)
    # Keep every recording with its closest match, including transitive links.
    # This can merge different people or miss repeats without patient IDs.
    edges = distances == distances.min(axis=1, keepdims=True)
    return connected_components(edges, directed=False)[1]


def estimate_auc(data):
    x = data.filter(regex=r"^feature_\d+$")
    y = data["outcome"].to_numpy()
    groups = recording_groups(x)
    scores = []
    for seed in range(5):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(cv.split(x, y, groups)):
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesClassifier(n_estimators=256, random_state=5 * seed + fold),
            )
            model.fit(x.iloc[train], y[train])
            predictions = model.predict_proba(x.iloc[test])[:, 1]
            # Compare scores from the same fitted model within each fold.
            scores.append(roc_auc_score(y[test], predictions))
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate_auc(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
