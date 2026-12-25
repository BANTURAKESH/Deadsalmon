"""Estimate discrimination for a new patient using their available ECGs."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def evaluate(path, permutations=0):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Expected one outcome per patient")
    x = patients[list(data.filter(regex="^feature_"))].median().to_numpy()
    y = patients.outcome.first().to_numpy(dtype=float)
    rng = np.random.default_rng(731)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    # Label-independent splits allow the same folds for the permutation test.
    cv = RepeatedKFold(n_splits=5, n_repeats=15, random_state=42)
    for train, test in cv.split(x):
        scaler = StandardScaler().fit(x[train])
        # Zero after scaling imputes the training mean.
        z = np.nan_to_num(scaler.transform(x)).clip(-4, 4)
        a = z[train]
        target = labels[train]
        # Dual ridge regression, with the same solve for all shuffled targets.
        gram = a @ a.T
        gram.flat[::len(train) + 1] += x.shape[1]
        weights = np.linalg.solve(gram, target - target.mean(axis=0))
        scores = (z[test] @ a.T) @ weights
        # Compare only patients scored by the same fitted model.
        i, j = np.triu_indices(len(test), 1)
        diff = labels[test[i]] - labels[test[j]]
        margin = diff * (scores[i] - scores[j])
        pairs += (diff != 0).sum(axis=0)
        wins += (margin > 0).sum(axis=0)
        wins += 0.5 * ((margin == 0) & (diff != 0)).sum(axis=0)
    return wins / pairs


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = evaluate(sys.argv[1])[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
