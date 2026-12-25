"""Estimate discrimination for a tissue sample from an unseen donor."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier


def proxy_groups(x, cutoff=0.18):
    # Partial correlations discount broad expression patterns shared by
    # many tissues. Use these links only for splitting and weighting.
    gram = x @ x.T
    precision = np.linalg.inv(gram + 1e-6 * gram.diagonal().mean() * np.eye(len(x)))
    scale = np.sqrt(precision.diagonal())
    similarity = -precision / np.outer(scale, scale)
    return connected_components(similarity > cutoff, directed=False)[1]


def evaluate(x, y, groups):
    # Compare scores within held-out sets and weight groups equally.
    weights = 1 / np.bincount(groups)[groups]
    splits = GroupShuffleSplit(n_splits=100, test_size=0.25, random_state=42)
    aucs = []
    for train, test in splits.split(x, y, groups):
        if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
            continue
        model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=x.shape[1]))
        model.fit(x[train], y[train], ridgeclassifier__sample_weight=weights[train])
        scores = model.decision_function(x[test])
        aucs.append(roc_auc_score(y[test], scores, sample_weight=weights[test]))
    if not aucs:
        raise ValueError("No valid two-class grouped splits")
    return float(np.mean(aucs))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    auc = evaluate(x, y, proxy_groups(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
