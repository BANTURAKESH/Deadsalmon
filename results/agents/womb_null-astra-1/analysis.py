"""Estimate discrimination under expression-cluster holdout.""" 
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits


def estimate(data):
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    # Stabilize low counts and normalize profile length.
    x = np.sqrt(np.expm1(x))
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    # Only the split construction uses all profiles. These groups are
    # expression neighborhoods, not verified patient identities.
    centered = x - x.mean(axis=0)
    values, vectors = np.linalg.eigh(centered @ centered.T)
    embedding = vectors[:, -15:] * np.maximum(values[-15:], 0)**0.25
    scores = []
    for seed in range(10):
        groups = KMeans(n_clusters=20, n_init=10, random_state=seed).fit_predict(embedding)
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if min(np.unique(y[i]).size for i in (train, test)) < 2:
                continue
            model = LogisticRegression(C=1, max_iter=500)
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    return float(np.mean(scores))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = estimate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)

