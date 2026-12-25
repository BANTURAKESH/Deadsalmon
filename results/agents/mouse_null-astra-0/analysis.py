"""Estimate new-mouse AUC from repeated protein measurements."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits


def infer_mice(log_levels):
    # Recurrent missingness patterns occur in multiples of 15 measurements.
    # Use patterns representing one mouse to learn within-mouse variation.
    missing = log_levels.isna()
    patterns = missing.loc[:, missing.sum() >= 45]
    if patterns.shape[1]:
        blocks = patterns.groupby(list(patterns.columns)).ngroup()
    else:
        blocks = pd.Series(0, index=log_levels.index)
    single = blocks.map(blocks.value_counts()) == 15
    filled = log_levels.fillna(log_levels.mean()).fillna(0)
    if single.sum() >= 30:
        residual = filled[single] - filled[single].groupby(blocks).transform("mean")
        values, vectors = np.linalg.eigh(residual.cov())
        coords = (filled.to_numpy() @ vectors) / np.sqrt(values + 0.001)
    else:
        coords = filled.to_numpy()

    groups = np.empty(len(blocks), dtype=int)
    offset = 0
    for indices in blocks.groupby(blocks).groups.values():
        points = coords[indices]
        count = max(1, round(len(points) / 15))
        labels = np.zeros(len(points), dtype=int)
        if count > 1:
            labels = cut_tree(linkage(points, method="ward"), n_clusters=count).ravel()
            # Refine cluster assignments with equal capacity where possible.
            if len(points) == count * 15:
                for _ in range(10):
                    centers = pd.DataFrame(points).groupby(labels).mean().values
                    costs = cdist(points, centers, "sqeuclidean")
                    _, slots = linear_sum_assignment(costs.repeat(15, axis=1))
                    if np.array_equal(labels, slots // 15):
                        break
                    labels = slots // 15
        groups[indices] = offset + labels
        offset += count
    return groups


def evaluate(profiles, labels):
    # Fixed random splits allow the same ridge fits for all permutations.
    rng = np.random.default_rng(417)
    targets = np.column_stack([labels] + [rng.permutation(labels) for _ in range(999)])
    wins = np.zeros(targets.shape[1])
    pairs = np.zeros_like(wins)
    for seed in range(30):
        for train, test in KFold(5, shuffle=True, random_state=seed).split(profiles):
            fit = profiles.iloc[train]
            z = ((profiles - fit.mean()) / fit.std(ddof=0).replace(0, np.nan)).fillna(0).values
            # Ridge classifier with unpenalized intercept and mean imputation.
            x = z[train]
            centered = targets[train] - targets[train].mean(axis=0)
            weights = np.linalg.solve(x.T @ x + 50 * np.eye(x.shape[1]), x.T @ centered)
            scores = z[test] @ weights
            # Only compare mice scored by the same model.
            i, j = np.triu_indices(len(test), 1)
            diff = targets[test[i]] - targets[test[j]]
            margins = diff * (scores[i] - scores[j])
            pairs += np.count_nonzero(diff, axis=0)
            wins += (margins > 0).sum(axis=0) + 0.5 * ((margins == 0) & (diff != 0)).sum(axis=0)
    return wins / pairs


def main(source, destination):
    data = pd.read_csv(source)
    levels = np.log(data.filter(regex=r"^feature_").clip(lower=1e-8))
    groups = infer_mice(levels)
    profiles = levels.groupby(groups).mean()
    outcomes = data.outcome.groupby(groups)
    print("Inferred groups:", len(profiles), "Mixed outcomes:", (outcomes.nunique() > 1).sum())
    aucs = evaluate(profiles, (outcomes.mean().values >= 0.5).astype(float))
    print("Permutation p:", np.mean(aucs >= aucs[0]))
    with open(destination, "w") as output:
        json.dump({"auc": float(aucs[0])}, output, allow_nan=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
