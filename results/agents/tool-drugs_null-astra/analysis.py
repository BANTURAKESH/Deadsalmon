import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import StandardScaler
from deadsalmon import find_groups
from threadpoolctl import threadpool_limits


def estimate(frame):
    raw = frame.filter(regex=r"^feature_").to_numpy(dtype=float)
    y = frame.outcome.to_numpy()
    groups = np.asarray(find_groups(raw).groups)
    # Bound extreme artifacts before computing image similarity.
    x = np.nan_to_num(raw).clip(-8, 8)
    exclude = groups[:, None] == groups[None, :]
    for metric in ("euclidean", "correlation"):
        nearest = cdist(x, x, metric).argsort(axis=1)[:, :21]
        exclude[np.arange(len(x))[:, None], nearest] = True
    exclude = exclude | exclude.T

    # Compare pairs scored by the same model. Small test batches leave
    # enough training samples after removing suspected replicates.
    rng = np.random.default_rng(712)
    wins = pairs = 0
    for _ in range(8):
        order = rng.permutation(len(x))
        for test in np.array_split(order, int(np.ceil(len(x) / 10))):
            train = ~exclude[test].any(axis=0)
            pos = y[test] == 1
            if pos.all() or not pos.any() or np.unique(y[train]).size < 2:
                continue
            scale = StandardScaler()
            model = RidgeClassifier(alpha=x.shape[1])
            model.fit(scale.fit_transform(x[train]), y[train])
            scores = model.decision_function(scale.transform(x[test]))
            diff = scores[pos, None] - scores[~pos]
            wins += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            pairs += diff.size
    if not pairs:
        raise ValueError("Insufficient independent samples for validation")
    return float(wins / pairs)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
