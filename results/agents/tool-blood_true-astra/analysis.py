"""Estimate discrimination on unseen patients from visit-level measurements."""
import json
import sys

import numpy as np
import pandas as pd
from deadsalmon import find_groups
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def visit_groups(x):
    # Use unlabeled similarities only for blocking, never as model inputs.
    guess = np.asarray(find_groups(x).groups)
    linked = guess[:, None] == guess
    # Partial correlations downweight broad expression patterns that can
    # mask similarities between visits. Merge uncertain links conservatively.
    z = StandardScaler().fit_transform(x)
    precision = np.linalg.inv(z @ z.T / z.shape[1] + 0.15 * np.eye(len(z)))
    scale = np.sqrt(precision.diagonal())
    partial = -precision / np.outer(scale, scale)
    for cutoff in (0.12, 0.15, 0.2, np.inf):
        count, groups = connected_components(linked | (partial > cutoff),
                                             directed=False)
        if count >= 5 and np.bincount(groups).max() <= len(x) / 5:
            return groups
    return groups


def evaluate(x, y):
    groups = visit_groups(x)
    sizes = np.bincount(groups)
    weights = 1.0 / sizes[groups]
    rng = np.random.default_rng(732)
    scores = []
    for _ in range(20):
        for held in np.array_split(rng.permutation(len(sizes)), 5):
            test = np.isin(groups, held)
            train = ~test
            if min(np.unique(y[m]).size for m in (train, test)) < 2:
                continue
            scaler = StandardScaler().fit(x[train], sample_weight=weights[train])
            model = RidgeClassifier(alpha=0.1 * x.shape[1], solver="cholesky")
            model.fit(scaler.transform(x[train]), y[train],
                      sample_weight=weights[train])
            pred = model.decision_function(scaler.transform(x[test]))
            scores.append(roc_auc_score(y[test], pred, sample_weight=weights[test]))
    if not scores:
        raise ValueError("No usable two-class group splits")
    return float(np.mean(scores))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    with threadpool_limits(limits=1):
        auc = evaluate(data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float),
                       data.outcome.to_numpy())
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
