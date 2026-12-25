"""Repeated grouped validation of a linear ridge classifier."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score


def proxy_groups(x, threshold=0.18):
    # Partial correlations suppress factors shared across many visits.
    # Use this label-free calculation only to define validation groups.
    z = x - x.mean(axis=0)
    precision = np.linalg.pinv(z @ z.T, hermitian=True, rcond=1e-10)
    scale = np.sqrt(np.maximum(precision.diagonal(), 1e-30))
    similarity = -precision / np.outer(scale, scale)
    return connected_components(similarity > threshold, directed=False)[1]


def evaluate(x, y, groups):
    sizes = np.bincount(groups)
    weights = 1 / sizes[groups]
    kernel = x @ x.T / x.shape[1]
    results = []
    for seed in range(30):
        for _, held in KFold(5, shuffle=True, random_state=seed).split(sizes):
            mask = np.isin(groups, held)
            train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
            if np.unique(y[test]).size < 2:
                continue
            # Dual ridge with equal group weights and unpenalized intercept.
            # Center on training samples and scale penalty to mean variance.
            w = weights[train]
            p = w / w.sum()
            k = kernel[:, train]
            k = k - p @ k[train]
            k -= (k @ p)[:, None]
            gram = k[train]
            penalty = max(p @ gram.diagonal(), 1e-10)
            alpha = np.linalg.solve(gram + np.diag(penalty / w),
                                    y[train] - p @ y[train])
            results.append(roc_auc_score(y[test], k[test] @ alpha,
                                         sample_weight=weights[test]))
    return float(np.mean(results))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data.outcome.to_numpy()
    auc = evaluate(x, y, proxy_groups(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
