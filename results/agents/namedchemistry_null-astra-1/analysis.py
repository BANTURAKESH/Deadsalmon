"""Estimate person-level ROC AUC using repeated cross-validation."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def evaluate(path, permutations=0):
    data = pd.read_csv(path)
    ids = data.person_id
    y = data.groupby(ids).outcome.first().to_numpy()
    x = data.filter(regex=r"^feature_").replace(0, np.nan)
    levels = x.groupby(ids).mean().to_numpy()
    detected = x.notna().groupby(ids).mean().to_numpy()

    # Use identical label-independent splits for observed and shuffled labels.
    rng = np.random.default_rng(123)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    for seed in range(10):
        for train, test in KFold(5, shuffle=True, random_state=seed).split(y):
            # Estimate detected-level means on training people only.
            # Undetected values get the mean, with detection encoded separately.
            count = np.isfinite(levels[train]).sum(axis=0)
            mean = np.nansum(levels[train], axis=0) / count.clip(min=1)
            values = np.nan_to_num(levels - mean)
            values[:, count < 2] = 0
            features = np.column_stack((values, detected))
            features -= features[train].mean(axis=0)

            # Linear ridge classifier in dual form with a fixed penalty
            # relative to the average squared training vector length.
            kernel = features @ features.T
            gram = kernel[np.ix_(train, train)]
            penalty = max(np.diag(gram).mean(), 1e-10)
            targets = labels[train] - labels[train].mean(axis=0)
            weights = np.linalg.solve(gram + penalty * np.eye(len(train)), targets)
            scores = kernel[np.ix_(test, train)] @ weights

            # Compare only people scored by the same fitted model.
            a, b = np.triu_indices(len(test), 1)
            diff = labels[test[a]] - labels[test[b]]
            margin = diff * (scores[a] - scores[b])
            pairs += (diff != 0).sum(axis=0)
            wins += (margin > 0).sum(axis=0)
            wins += 0.5 * ((margin == 0) & (diff != 0)).sum(axis=0)
    return wins / pairs


if __name__ == "__main__":
    auc = evaluate(sys.argv[1])[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
