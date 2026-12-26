"""Estimate measurement ROC AUC with inferred replicate groups held out."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


def replicate_groups(x):
    # Only for split construction. Estimate technical variation from local
    # differences and downweight directions along which replicates vary.
    z = ((x - x.mean()) / x.std()).fillna(0).to_numpy().clip(-4, 4)
    w = z
    for step in range(4):
        distances = cdist(w, w)
        np.fill_diagonal(distances, np.inf)
        if step == 3:
            break
        neighbors = distances.argsort(axis=1)[:, :4]
        diff = (z[:, None] - z[neighbors]).reshape(-1, z.shape[1])
        cov = diff.T @ diff / len(diff) + .01 * (z.T @ z) / len(z)
        values, vectors = np.linalg.eigh(cov)
        w = (z @ vectors) / np.sqrt(values.clip(min=1e-8))

    # Six neighbors connect the recurring 9- and 6-row subclusters.
    # Keep larger connected components intact to avoid splitting mice.
    edges = distances <= np.partition(distances, 5)[:, 5, None]
    return connected_components(edges, directed=False)[1]


def evaluate(x, y, groups):
    scores = []
    for seed in range(20):
        # Randomize group assignment independently of outcomes.
        shuffled = np.random.default_rng(seed).permutation(groups.max() + 1)[groups]
        for train, test in GroupKFold(5).split(x, y, shuffled):
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            a, b = x.iloc[train], x.iloc[test]
            mean, sd = a.mean(), a.std().replace(0, np.nan)
            a = ((a - mean) / sd).fillna(0).clip(-4, 4)
            b = ((b - mean) / sd).fillna(0).clip(-4, 4)
            model = RidgeClassifier(alpha=300).fit(a, y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(b)))
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    features = data.filter(regex=r"^feature_\d+$")
    auc = evaluate(features, data.outcome.to_numpy(), replicate_groups(features))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
