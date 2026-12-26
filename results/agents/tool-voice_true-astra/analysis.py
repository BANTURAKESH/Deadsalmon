"""Estimate recording-level AUC with approximate speaker separation."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits


def estimate(data, neighbors=5):
    x = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    y = data.outcome.to_numpy()
    groups = np.asarray(find_groups(x).groups)

    # Use ranks only for matching here. The model learns its own
    # transformation from the retained training rows in each fold.
    ranks = pd.DataFrame(x).rank(pct=True).to_numpy()
    distance = cdist(ranks, ranks, metric="sqeuclidean")
    np.fill_diagonal(distance, np.inf)
    closest = distance.argsort(axis=1)[:, :neighbors]
    scores = np.empty(len(y))
    folds = StratifiedGroupKFold(20, shuffle=True, random_state=42)
    for train, test in folds.split(x, y, groups):
        # The inferred groups can miss repeats. Also exclude the
        # acoustically closest recordings to each held-out recording.
        train = np.setdiff1d(train, closest[test].ravel())
        transform = QuantileTransformer(n_quantiles=min(100, len(train)))
        features = transform.fit_transform(x[train])
        model = LogisticRegression(C=0.01, max_iter=500)
        model.fit(features, y[train])
        scores[test] = model.decision_function(transform.transform(x[test]))
    return float(roc_auc_score(y, scores))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
