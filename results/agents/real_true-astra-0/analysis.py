"""Estimate recording AUC using acoustic groups as proxies for patients."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC


def estimate(frame, guard=2):
    y = frame["outcome"].to_numpy()
    features = frame.filter(regex=r"^feature_\d+$")
    # The binary field may be demographic. Use it only for matching.
    binary = features.nunique() == 2
    x = features.loc[:, ~binary].to_numpy(dtype=float)

    # Global ranks only define splits, balancing different measurement units.
    ranks = features.loc[:, ~binary].rank(pct=True).fillna(0.5).to_numpy()
    tags = features.loc[:, binary].fillna(-1).to_numpy()
    z = np.column_stack((ranks, tags * np.sqrt(x.shape[1] / 8)))
    groups = fcluster(linkage(z, method="ward"), max(10, len(y) // 8),
                      criterion="maxclust")
    distances = cdist(z, z)
    np.fill_diagonal(distances, np.inf)
    neighbors = distances.argsort(axis=1)[:, :guard]

    scores = []
    for seed in range(5):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            # Exclude likely repeats even across cluster boundaries.
            train = np.setdiff1d(train, neighbors[test].ravel())
            if min(np.unique(y[idx]).size for idx in (test, train)) < 2:
                continue
            transform = QuantileTransformer(n_quantiles=min(100, len(train)),
                                            random_state=0)
            a = np.nan_to_num(transform.fit_transform(x[train]), nan=0.5)
            b = np.nan_to_num(transform.transform(x[test]), nan=0.5)
            model = SVC(C=3, class_weight="balanced")
            model.fit(a, y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(b)))
    if not scores:
        raise ValueError("Too few independent groups to estimate AUC")
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
