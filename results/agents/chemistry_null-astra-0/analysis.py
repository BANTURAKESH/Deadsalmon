"""Repeated grouped CV with chemistry-based proxy pairs."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def similarity(x):
    # Partial correlations suppress broad patterns shared by many specimens.
    gram = x @ x.T
    gram.flat[::len(x)+1] += 0.1 * x.var(axis=0).sum() + 1e-8
    precision = np.linalg.inv(gram)
    return -precision / np.sqrt(np.outer(precision.diagonal(), precision.diagonal()))


def infer_groups(levels, detected):
    # Only split construction uses all profiles. Allow weak matches to opt out.
    score = similarity(levels) + similarity(detected)
    np.fill_diagonal(score, 0.08)
    links = np.zeros_like(score)
    links[linear_sum_assignment(-score)] = 1
    return connected_components(links, directed=False)[1]


def evaluate(x, labels, groups):
    # Each column is a labeling, allowing simultaneous permutation checks.
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    ids = np.unique(groups)
    for seed in range(10):
        for _, held in KFold(5, shuffle=True, random_state=seed).split(ids):
            test = np.isin(groups, ids[held])
            center = x[~test].mean(axis=0)
            train = x[~test] - center
            # Dual ridge classifier with penalty scaled by training variance.
            kernel = train @ train.T
            kernel.flat[::len(train)+1] += kernel.trace() / len(train) + 1e-8
            target = labels[~test]
            coef = np.linalg.solve(kernel, target - target.mean(axis=0))
            prediction = ((x[test] - center) @ train.T) @ coef
            truth = labels[test]
            n = truth.sum(axis=0)
            # Mann-Whitney AUC, comparing only scores from the same fit.
            wins += (truth * rankdata(prediction, axis=0)).sum(axis=0) - n*(n+1)/2
            pairs += n * (len(truth) - n)
    return wins / pairs


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r"^feature_\d+$").to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=float)
    detected = (x > 0).astype(float)
    # Fixed log2 value below the observed detection limit.
    levels = np.where(detected, x, 12.5)
    groups = infer_groups(levels, detected)
    # Shuffle whole outcome vectors among groups of equal size.
    rng = np.random.default_rng(42)
    labels = np.tile(y[:, None], (1, 1000))
    sizes = np.bincount(groups)
    for size in np.unique(sizes):
        rows = np.array([np.flatnonzero(groups == i)
                         for i in np.flatnonzero(sizes == size)])
        for j in range(1, labels.shape[1]):
            labels[rows, j] = y[rng.permutation(rows)]
    scores = evaluate(levels, labels, groups)
    auc = scores[0]
    print("Grouped permutation p =", np.mean(scores >= auc), file=sys.stderr)
    with open(destination, "w") as stream:
        json.dump({"auc": float(auc)}, stream, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
