"""Mouse-level leave-pair-out AUC for a ridge classifier."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
import numpy as np
import pandas as pd


def profiles(path):
    data = pd.read_csv(path)
    proteins = [c for c in data if c.startswith("feature_")]
    mice = data.groupby("mouse_id")
    if not mice.outcome.nunique().eq(1).all():
        raise ValueError("Expected one outcome per mouse")
    return mice[proteins].mean().to_numpy(), mice.outcome.first().to_numpy(dtype=float)


def pair_weights(x):
    # Cache linear weights for score differences, reusable for shuffled labels.
    n = len(x)
    i, j = np.triu_indices(n, 1)
    weights = np.zeros((len(i), n))
    for k, (a, b) in enumerate(zip(i, j)):
        train = np.ones(n, dtype=bool)
        train[[a, b]] = False
        t = x[train]
        count = np.isfinite(t).sum(axis=0)
        mean = np.nansum(t, axis=0) / np.maximum(count, 1)
        centered = np.nan_to_num(x - mean)  # training mean imputation
        scale = centered[train].std(axis=0)
        keep = scale > 0
        z = centered[:, keep] / scale[keep]
        design = z[train]
        # Dual ridge regression with penalty 10. The intercept cancels.
        gram = design @ design.T + 10 * np.eye(len(t))
        weights[k, train] = np.linalg.solve(gram, design @ (z[a] - z[b]))
    return i, j, weights


def auc(labels, pairs):
    i, j, weights = pairs
    difference = labels[i] - labels[j]
    margin = difference * (weights @ labels)
    return 0.5 + 0.5 * np.sign(margin).sum(axis=0) / np.abs(difference).sum(axis=0)


if __name__ == "__main__":
    x, y = profiles(sys.argv[1])
    score = auc(y, pair_weights(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(score)}, output, allow_nan=False)
        output.write("\n")
