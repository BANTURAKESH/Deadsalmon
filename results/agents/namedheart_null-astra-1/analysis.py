"""Estimate single-ECG discrimination with equal weight per patient."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import QuantileTransformer


def evaluate(data, permutations=0):
    patients, group = np.unique(data.patient_id, return_inverse=True)
    y = data.groupby("patient_id").outcome.first().loc[patients].to_numpy()
    x = data.filter(regex=r"^feature_\d+$").to_numpy(dtype=float)
    weight = 1 / np.bincount(group)[group]
    rng = np.random.default_rng(73)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(permutations)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    # Label-independent splits allow the same fits for shuffled patient labels.
    splits = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    for train, test in splits.split(patients):
        a = np.flatnonzero(np.isin(group, train))
        b = np.flatnonzero(np.isin(group, test))
        # Collapse duplicate channels using training data only.
        columns = pd.DataFrame(x[a]).T.drop_duplicates().index
        xa, xb = x[a][:, columns], x[b][:, columns]
        scale = QuantileTransformer(n_quantiles=50, random_state=0)
        u = np.nan_to_num(scale.fit_transform(xa) - 0.5)
        v = np.nan_to_num(scale.transform(xb) - 0.5)
        # Dual ridge classifier. Missing measurements have neutral rank.
        center = np.average(u, axis=0, weights=weight[a])
        u -= center
        v -= center
        gram = u @ u.T
        penalty = max(np.trace(gram) / len(a), 1e-8)
        gram += np.diag(penalty / weight[a])
        target = labels[group[a]] - labels[train].mean(axis=0)
        scores = np.linalg.solve(gram, u @ v.T).T @ target

        # Weighted Mann-Whitney statistic, comparing scores within each fold.
        order = scores.argsort(axis=0)
        positive = labels[group[b][order], np.arange(labels.shape[1])]
        w = weight[b][order]
        pos, neg = w * positive, w * (1 - positive)
        count = pos.sum(axis=0) * neg.sum(axis=0)
        correct = (pos * neg.cumsum(axis=0)).sum(axis=0)
        sorted_scores = np.take_along_axis(scores, order, axis=0)
        for j in np.flatnonzero((np.diff(sorted_scores, axis=0) == 0).any(axis=0)):
            diff = scores[:, j, None] - scores[:, j]
            p = labels[group[b], j]
            correct[j] = (weight[b] * p) @ (0.5 + 0.5 * np.sign(diff)) @ (weight[b] * (1-p))
        wins += correct
        pairs += count
    return wins / pairs


if __name__ == "__main__":
    auc = evaluate(pd.read_csv(sys.argv[1]))[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
