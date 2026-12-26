"""Recording AUC with inferred speaker groups and neighbor exclusion."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC


def speaker_groups(x):
    # Full-file ranks are only used to design splits. Ridge whitening
    # reduces the influence of blocks of correlated measurements.
    z = x.rank(pct=True).to_numpy()
    z = (z - z.mean(axis=0)) * np.sqrt(12)
    gram = z @ z.T / z.shape[1]
    k = np.linalg.solve(gram + 10 * np.eye(len(x)), gram)
    scale = np.sqrt(k.diagonal().clip(min=1e-12))
    distance = np.maximum(1 - k / np.outer(scale, scale), 0)
    tree = linkage(squareform(distance, checks=False), method="average")
    # The two strongest matches suggest about three recordings per person.
    groups = fcluster(tree, max(2, len(x) // 3), criterion="maxclust")
    np.fill_diagonal(distance, np.inf)
    return groups, distance.argsort(axis=1)


def estimate(x, y, neighbors=6):
    groups, order = speaker_groups(x)
    # Exclude whole groups linked by a close match in either direction.
    near = np.zeros((len(x), len(x)), dtype=bool)
    np.put_along_axis(near, order[:, :neighbors], True, axis=1)
    near = near | near.T
    scores, weights = [], []
    for seed in range(3):
        cv = GroupKFold(n_splits=min(20, len(np.unique(groups))),
                        shuffle=True, random_state=seed)
        for train, test in cv.split(x, y, groups):
            excluded = np.unique(groups[near[test].any(axis=0)])
            train = train[~np.isin(groups[train], excluded)]
            pairs = y[test].sum() * (len(test) - y[test].sum())
            if not pairs:
                continue
            model = make_pipeline(
                QuantileTransformer(n_quantiles=min(100, len(train)), random_state=0),
                SVC(C=2, class_weight="balanced"),
            )
            model.fit(x.iloc[train], y[train])
            pred = model.decision_function(x.iloc[test])
            # Compare only scores produced by the same fitted model.
            scores.append(roc_auc_score(y[test], pred))
            weights.append(pairs)
    return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    features = data.filter(regex=r"^feature_")
    auc = estimate(features, data.outcome.to_numpy())
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out)
