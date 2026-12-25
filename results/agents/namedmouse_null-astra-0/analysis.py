"""Estimate mouse-level ROC AUC for a ridge classifier."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits


def profiles(path):
    data = pd.read_csv(path, dtype={"mouse_id": str})
    mice = data.groupby("mouse_id")
    if data.mouse_id.isna().any() or not data.outcome.isin([0, 1]).all():
        raise ValueError("Each measurement needs a mouse ID and binary outcome")
    if not mice.outcome.nunique().eq(1).all():
        raise ValueError("Inconsistent outcomes within a mouse")
    proteins = data.columns[data.columns.str.startswith("feature_")]
    return mice[list(proteins)].mean().to_numpy(), mice.outcome.first().to_numpy()


@threadpool_limits.wrap(limits=1)
def evaluate(x, y, permutations=0):
    # Label-independent folds let us reuse the same ridge fit operator
    # for an optional permutation test of the entire validation procedure.
    rng = np.random.default_rng(421)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    cv = RepeatedKFold(n_splits=5, n_repeats=30, random_state=838)
    for train, test in cv.split(x):
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        a = scaler.fit_transform(imputer.fit_transform(x[train]))
        b = scaler.transform(imputer.transform(x[test]))
        # Dual ridge regression with an unpenalized intercept. The intercept
        # cancels when ranking two mice scored by the same fitted model.
        kernel = a @ a.T + 10.0 * np.eye(len(train))
        weights = np.linalg.solve(kernel, a @ b.T).T
        scores = weights @ (labels[train] - labels[train].mean(axis=0))
        i, j = np.triu_indices(len(test), 1)
        direction = labels[test[i]].astype(float) - labels[test[j]]
        margin = direction * (scores[i] - scores[j])
        valid = direction != 0
        pairs += valid.sum(axis=0)
        wins += (margin > 0).sum(axis=0) + 0.5 * ((margin == 0) & valid).sum(axis=0)
    if np.any(pairs == 0):
        raise ValueError("Too few mice for held-out positive-negative comparisons")
    return wins / pairs


if __name__ == "__main__":
    auc = evaluate(*profiles(sys.argv[1]))[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
        output.write("\n")
