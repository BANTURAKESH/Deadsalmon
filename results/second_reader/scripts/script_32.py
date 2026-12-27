"""Estimate new-compound AUC using image similarity as a proxy for identity."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def estimate(frame):
    y = frame["outcome"].to_numpy()
    # Bound extreme measurements and compress tails without fitting on test data.
    x = frame.filter(regex=r"^feature_\d+$").fillna(0).to_numpy(dtype=float)
    x = np.arcsinh(np.clip(x, -10, 10))

    # Only split construction uses the full unlabeled matrix. Partially whiten
    # profiles so a few high-variance morphology axes don't dominate similarity.
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    profiles = u * np.sqrt(s)
    distances = cdist(profiles, profiles, metric="cosine")
    distances = np.nan_to_num(distances, nan=1.0)
    np.fill_diagonal(distances, 0)
    # Aim for about six samples per group, allowing variable cluster sizes.
    count = min(len(x), max(10, len(x) // 6))
    groups = AgglomerativeClustering(
        n_clusters=count, metric="precomputed", linkage="average"
    ).fit_predict(distances)
    # Buffer across cluster boundaries. Twelve neighbors cover twice the
    # assumed group size. Neither quantity is a known replicate count.
    neighbors = distances.argsort(axis=1)[:, :1 + min(12, len(x) // 50)]
    scores, weights = [], []
    for seed in range(10):
        folds = KFold(10, shuffle=True, random_state=seed)
        for _, held in folds.split(np.arange(count)):
            test = np.isin(groups, held)
            train = ~test
            train[neighbors[test].ravel()] = False
            positives = y[test].sum()
            pairs = positives * (test.sum() - positives)
            if not pairs or np.unique(y[train]).size < 2:
                continue
            model = RidgeClassifier(alpha=500, solver="cholesky")
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
            weights.append(pairs)
    # Compare only predictions made by the same model.
    return float(np.average(scores, weights=weights))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
