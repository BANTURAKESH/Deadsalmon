"""Estimate compound-level ROC AUC with repeated nested cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def auc(y, scores):
    # Each column is a separate labeling of the same compounds.
    positives = y.sum(axis=0)
    pairs = positives * (len(y) - positives)
    wins = (rankdata(scores, axis=0) * y).sum(axis=0)
    wins -= positives * (positives + 1) / 2
    return np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0)


def candidates(profiles, train, test, labels):
    for x in profiles:
        center = x[train].mean(axis=0)
        scale = x[train].std(axis=0)
        z = ((x - center) / np.where(scale > 0, scale, 1)).clip(-5, 5)
        z -= z[train].mean(axis=0)
        # Dual ridge classifier with an unpenalized intercept. Reuse the
        # decomposition across penalties and shuffled outcomes.
        gram = z[train] @ z[train].T / z.shape[1]
        cross = z[test] @ z[train].T / z.shape[1]
        values, vectors = np.linalg.eigh(gram)
        y = labels[train]
        projected = vectors.T @ (y - y.mean(axis=0))
        basis = cross @ vectors
        for penalty in (0.0001, 0.01, 0.1, 1.0):
            yield basis @ (projected / (values[:, None] + penalty)) + y.mean(axis=0)


@threadpool_limits.wrap(limits=1)
def evaluate(data, permutations=0):
    groups = data.groupby("compound_id")
    if not groups.outcome.nunique().eq(1).all():
        raise ValueError("Expected one outcome per compound")
    y = groups.outcome.first().to_numpy(dtype=float)
    features = groups[data.filter(regex="^feature_").columns.tolist()]
    profiles = [features.median().to_numpy(), features.mean().to_numpy()]
    rng = np.random.default_rng(731)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    results = []
    # Label-independent folds let the null runs repeat the entire selection
    # procedure on exactly the same splits as the observed labels.
    for repeat in range(10):
        outer = KFold(5, shuffle=True, random_state=42 + repeat)
        for train, test in outer.split(y):
            validation = []
            inner = KFold(4, shuffle=True, random_state=100 + repeat)
            for fit, val in inner.split(train):
                pred = candidates(profiles, train[fit], train[val], labels)
                validation.append([auc(labels[train[val]], p) for p in pred])
            best = np.nanmean(validation, axis=0).argmax(axis=0)
            predictions = np.stack(list(candidates(profiles, train, test, labels)))
            scores = predictions[best, :, np.arange(labels.shape[1])].T
            results.append(auc(labels[test], scores))
    return np.nanmean(results, axis=0)


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    estimate = evaluate(pd.read_csv(source))[0]
    with open(destination, "w") as output:
        json.dump({"auc": float(estimate)}, output, allow_nan=False)
