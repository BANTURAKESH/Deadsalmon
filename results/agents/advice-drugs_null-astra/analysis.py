"""Estimate sample AUC with inferred replicate groups and neighbor exclusion."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def split_design(x):
    # Partial whitening limits the influence of correlated measurements.
    # These unlabeled transformations are used only to design splits.
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    distances = np.mean([
        pdist(u * (s / np.hypot(s, scale)), metric="cosine")
        for scale in (4, 15, 50)
    ], axis=0)
    distances = np.nan_to_num(distances, nan=1.0).clip(0, 2)
    # Neighbor agreement drops after about five neighbors. Allow varying
    # cluster sizes and guard against split clusters with a wider buffer.
    count = max(2, round(len(x) / 6))
    groups = cut_tree(linkage(distances, method="average"),
                      n_clusters=count).ravel()
    matrix = squareform(distances)
    np.fill_diagonal(matrix, np.inf)
    near = np.zeros_like(matrix, dtype=bool)
    k = min(10, len(x) // 20)
    np.put_along_axis(near, matrix.argsort(axis=1)[:, :k], True, axis=1)
    return groups, near | near.T


@threadpool_limits.wrap(limits=1)
def estimate(data):
    # Bound extreme measurement artifacts without fitting a global scaler.
    x = data.filter(regex=r"^feature_").fillna(0).to_numpy(float).clip(-8, 8)
    y = data["outcome"].to_numpy()
    groups, near = split_design(x)
    ids = np.unique(groups)
    scores, weights = [], []
    for seed in range(5):
        folds = KFold(min(15, len(ids)), shuffle=True, random_state=seed)
        for _, held in folds.split(ids):
            test = np.isin(groups, ids[held])
            train = ~test & ~near[test].any(axis=0)
            if np.unique(y[train]).size < 2 or np.unique(y[test]).size < 2:
                continue
            model = LogisticRegression(C=0.01, max_iter=500)
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
            # Compare only predictions from the same fitted model.
            positives = int(y[test].sum())
            weights.append(positives * (test.sum() - positives))
    return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
