"""Estimate discrimination on new mice from repeated protein measurements."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def infer_mice(x):
    # Assume 15 measurements per mouse. Use this transform only for matching.
    logs = np.log(x.clip(lower=1e-4))
    z = ((logs - logs.mean()) / logs.std()).fillna(0).clip(-3, 3)
    u, s, _ = np.linalg.svd(z.to_numpy(), full_matrices=False)
    # Remove the dominant intensity trend. Missingness patterns frequently
    # recur in multiples of 15 and help distinguish mice.
    fingerprints = np.c_[u[:, 1:] * s[1:], 3 * x.isna().to_numpy()]
    left, right = np.triu_indices(len(x), 1)
    groups = np.arange(len(x))
    sizes = np.ones(len(x), dtype=int)
    count = len(x)
    for edge in np.argsort(pdist(fingerprints)):
        a, b = groups[left[edge]], groups[right[edge]]
        if a != b and sizes[a] + sizes[b] <= 15:
            groups[groups == b] = a
            sizes[a] += sizes[b]
            count -= 1
            if count * 15 == len(x):
                break
    return groups


def evaluate(x, y):
    # Fit ridge classifiers for actual and permuted mouse labels together.
    rng = np.random.default_rng(43)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(999)])
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    cv = RepeatedKFold(n_splits=5, n_repeats=20, random_state=42)
    for train, test in cv.split(x):
        scaler = StandardScaler().fit(x[train])
        # Zero on the standardized scale imputes the training mean.
        a = np.nan_to_num(scaler.transform(x[train]))
        b = np.nan_to_num(scaler.transform(x[test]))
        a -= a.mean(axis=0)
        targets = labels[train] - labels[train].mean(axis=0)
        # Dual ridge solution. The intercept cancels in pair comparisons.
        scores = (b @ a.T) @ np.linalg.solve(a @ a.T + 50 * np.eye(len(a)), targets)
        i, j = np.triu_indices(len(test), 1)
        direction = labels[test[i]] - labels[test[j]]
        margin = direction * (scores[i] - scores[j])
        valid = direction != 0
        wins += (margin > 0).sum(axis=0) + 0.5 * ((margin == 0) & valid).sum(axis=0)
        pairs += valid.sum(axis=0)
    # Weight within-fold AUCs by the number of positive-negative pairs.
    auc = wins / pairs
    print("One-sided permutation p =", np.mean(auc >= auc[0]))
    return float(auc[0])


def main(source, destination):
    data = pd.read_csv(source)
    x = data.filter(regex=r"^feature_[0-9]+$")
    groups = infer_mice(x)
    outcomes = data.outcome.groupby(groups)
    print("Inferred mice:", outcomes.ngroups, "Mixed groups:", (outcomes.nunique() > 1).sum())
    profiles = x.groupby(groups).median().to_numpy()
    y = (outcomes.mean().to_numpy() >= 0.5).astype(int)
    auc = evaluate(profiles, y)
    with open(destination, "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
