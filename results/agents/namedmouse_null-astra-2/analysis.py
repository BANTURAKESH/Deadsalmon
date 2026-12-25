"""Estimate mouse-level AUC from repeated tissue measurements."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold


def load(path):
    data = pd.read_csv(path)
    proteins = data.filter(regex=r"^feature_[0-9]+$").columns
    mice = data.groupby("mouse_id")
    if not mice.outcome.nunique().eq(1).all():
        raise ValueError("Expected one outcome per mouse")
    return mice[proteins].mean().to_numpy(), mice.outcome.first().to_numpy()


def predict(train, labels, test):
    # Training means impute missing proteins. Drop unobserved columns.
    keep = np.isfinite(train).any(axis=0)
    train, test = train[:, keep], test[:, keep]
    mean = np.nanmean(train, axis=0)
    train = np.nan_to_num(train - mean)
    test = np.nan_to_num(test - mean)
    scale = train.std(axis=0)
    scale[scale < 1e-12] = 1
    train, test = train / scale, test / scale

    # Ridge classifier with an unpenalized intercept and fixed L2 penalty.
    gram = train.T @ train
    weights = np.linalg.solve(gram + 10 * np.eye(len(gram)),
                              train.T @ (labels - labels.mean()))
    return test @ weights + labels.mean()


def estimate(x, y):
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
    wins = pairs = 0
    for train, test in folds.split(x, y):
        scores = predict(x[train], y[train], x[test])
        # Compare only mice scored by the same held-out fold model.
        diff = scores[y[test] == 1, None] - scores[y[test] == 0]
        wins += np.sum(diff > 0) + 0.5 * np.sum(diff == 0)
        pairs += diff.size
    return float(wins / pairs)


if __name__ == "__main__":
    auc = estimate(*load(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output)
