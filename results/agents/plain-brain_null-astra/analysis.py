"""Estimate single-sample AUC with likely repeated donors held out together."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import RidgeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def donor_blocks(x, threshold=0.10):
    # For split assignment only. Compress dominant shared expression modes
    # to expose more localized similarities between tissue samples.
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    profiles = u * s**0.25
    profiles /= np.maximum(np.linalg.norm(profiles, axis=1, keepdims=True), 1e-12)
    # Chain possible matches conservatively, even if this merges donors.
    edges = profiles @ profiles.T > threshold
    return connected_components(edges, directed=False)[1]


def estimate(x, y, groups):
    scores = []
    for seed in range(20):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, groups):
            if np.unique(y[test]).size < 2 or np.unique(y[train]).size < 2:
                continue
            model = make_pipeline(StandardScaler(), RidgeClassifier(alpha=x.shape[1]))
            model.fit(x[train], y[train])
            scores.append(roc_auc_score(y[test], model.decision_function(x[test])))
    if not scores:
        raise ValueError("Insufficient independent groups for validation")
    return float(np.mean(scores))


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy()
    with threadpool_limits(limits=1):
        auc = estimate(x, y, donor_blocks(x))
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
