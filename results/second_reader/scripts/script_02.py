"""Estimate discrimination with a buffer around held-out image profiles."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import normalize


def prepare(frame):
    x = frame.filter(regex=r"^feature_").to_numpy(float)
    x = np.arcsinh(np.nan_to_num(np.clip(x, -20, 20)))
    # Use unlabeled profiles to define exclusions only. Partial whitening
    # reduces the influence of highly correlated blocks of measurements.
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    profiles = normalize(u * (s / np.sqrt(s**2 + len(x) / 2)))
    similarity = profiles @ profiles.T
    np.fill_diagonal(similarity, -np.inf)
    neighbors = np.argsort(-similarity, axis=1)
    return x, frame.outcome.to_numpy(), neighbors


def estimate(x, y, neighbors, buffer=12):
    # Small test folds leave enough examples after removing near neighbors.
    cv = RepeatedStratifiedKFold(n_splits=min(20, np.bincount(y).min()),
                                n_repeats=5, random_state=42)
    scores = []
    for train, test in cv.split(x, y):
        train = np.setdiff1d(train, neighbors[test, :buffer])
        if len(np.unique(y[train])) < 2:
            continue
        # Linear ridge classifier with training-only centering and scaling.
        z = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 0.1)
        a = z[train]
        target = y[train] - y[train].mean()
        weights = solve(a.T @ a + len(train) * np.eye(a.shape[1]),
                        a.T @ target, assume_a="pos")
        scores.append(roc_auc_score(y[test], z[test] @ weights))
    return float(np.mean(scores))


if __name__ == "__main__":
    auc = estimate(*prepare(pd.read_csv(sys.argv[1])))
    with open(sys.argv[2], "w") as out:
        json.dump({"auc": auc}, out, allow_nan=False)
        out.write("\n")
