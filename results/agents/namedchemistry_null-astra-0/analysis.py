"""Estimate person-level discrimination by repeated held-out ranking."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.model_selection import RepeatedKFold


def features(x, train_rows):
    # Standardize detected levels using training samples alone. A zero
    # contributes the training mean level and a separate nondetection flag.
    seen = np.isfinite(x) & (x != 0)
    a = np.where(seen, x, 0)
    n = seen[train_rows].sum(axis=0).clip(min=1)
    mean = a[train_rows].sum(axis=0) / n
    centered = np.where(seen, a - mean, 0)
    sd = np.sqrt((centered[train_rows] ** 2).sum(axis=0) / n)
    levels = (centered / np.where(sd > 1e-8, sd, 1)).clip(-5, 5)
    return np.column_stack((levels, 2.0 * seen))


def evaluate(data, permutations=0):
    person, ids = pd.factorize(data.person_id, sort=True)
    y = data.groupby("person_id").outcome.first().loc[ids].to_numpy(float)
    x = data.filter(regex=r"^feature_\d+$").to_numpy(float)
    averaging = (np.arange(len(ids))[:, None] == person).astype(float)
    averaging /= averaging.sum(axis=1, keepdims=True)

    # Splits are label-independent so the same fits can be evaluated
    # efficiently for permuted person labels as extra response columns.
    rng = np.random.default_rng(381)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    splits = RepeatedKFold(n_splits=5, n_repeats=10, random_state=876)
    for train, test in splits.split(y):
        z = averaging @ features(x, np.isin(person, train))
        z -= z[train].mean(axis=0)
        # Linear ridge classifier in dual form, with penalty set to
        # the average squared training profile norm.
        gram = z[train] @ z[train].T
        penalty = max(gram.trace() / len(train), 1e-8)
        gram += penalty * np.eye(len(train))
        weights = solve(gram, z[train] @ z[test].T, assume_a="pos")
        scores = weights.T @ (labels[train] - labels[train].mean(axis=0))
        # Compare only people scored by the same model.
        positive = labels[test].sum(axis=0)
        wins += (rankdata(scores, axis=0) * labels[test]).sum(axis=0)
        wins -= positive * (positive + 1) / 2
        pairs += positive * (len(test) - positive)
    return wins / pairs


if __name__ == "__main__":
    auc = evaluate(pd.read_csv(sys.argv[1]))[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
