"""Estimate new-person ROC AUC from samples lacking participant IDs."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def levels(x):
    detected = x != 0
    means = x.sum(axis=0) / detected.sum(axis=0).clip(min=1)
    return np.where(detected, x - means, 0)


def similarity(x, rank):
    # Remove dominant shared variation to compare finer sample fingerprints.
    a = x - x.mean(axis=0)
    u, s, v = np.linalg.svd(a, full_matrices=False)
    residual = a - (u[:, :rank] * s[:rank]) @ v[:rank]
    return np.nan_to_num(np.corrcoef(residual))


def groups(x, ranks=((6, 8),)):
    # Only linkage uses all rows. No outcomes enter the matching.
    edges = np.zeros((len(x), len(x)), dtype=bool)
    for raw, centered in ranks:
        score = similarity(x, raw) + similarity(levels(x), centered)
        np.fill_diagonal(score, -10)
        edges[linear_sum_assignment(-score)] = True
    return connected_components(edges, directed=False)[1]


def ridge_weights(train, test):
    # Combine detection and abundance, with equal total training variance.
    mean = train.sum(0) / (train != 0).sum(0).clip(min=1)
    kernel = 0
    cross = 0
    for a, b in [(train, test), (levels(train), np.where(test != 0, test - mean, 0))]:
        b = b - a.mean(0)
        a = a - a.mean(0)
        scale = max(np.sum(a * a) / len(a), 1e-12)
        kernel += a @ a.T / scale
        cross += b @ a.T / scale
    return np.linalg.solve(kernel + 2 * np.eye(len(train)), cross.T).T


def estimate(x, y, group):
    # For matched pairs, shuffle whole outcome pairs as a null check.
    labels = y[:, None]
    if np.all(np.bincount(group) == 2):
        pairs = np.argsort(group).reshape(-1, 2)
        rng = np.random.default_rng(123)
        labels = np.repeat(labels, 1000, axis=1)
        for i in range(1, labels.shape[1]):
            labels[pairs, i] = y[rng.permutation(pairs)]
    scores = []
    for seed in range(20):
        folds = GroupKFold(5, shuffle=True, random_state=seed)
        for train, test in folds.split(x, y, group):
            weights = ridge_weights(x[train], x[test])
            prediction = weights @ (labels[train] - labels[train].mean(0))
            # Mann-Whitney form of AUC, separately for each label vector.
            ranks = rankdata(prediction, axis=0)
            n = labels[test].sum(0)
            wins = (ranks * labels[test]).sum(0) - n * (n + 1) / 2
            with np.errstate(invalid="ignore"):
                scores.append(wins / (n * (len(test) - n)))
    auc = np.nanmean(scores, axis=0)
    if len(auc) > 1:
        print("Pair permutation p =", np.mean(auc >= auc[0]), file=sys.stderr)
    return float(auc[0])


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    x = data.filter(regex=r"^feature_").to_numpy(dtype=float)
    with threadpool_limits(limits=1):
        auc = estimate(x, data.outcome.to_numpy(), groups(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
