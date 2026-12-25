"""Estimate within-plate discrimination on unseen assay plates."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def evaluate(data, permutations=999):
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float, copy=True)
    y = data["outcome"].to_numpy(dtype=float)
    plates = data.sample_id.str.rsplit("-", n=1).str[0].to_numpy()
    groups = [np.flatnonzero(plates == p) for p in np.unique(plates)]
    if len(groups) < 2:
        raise ValueError("Plate holdout requires at least two plates")

    # Column zero is observed. Shuffle only within plates to preserve
    # the association between plate and progression under the null.
    rng = np.random.default_rng(42)
    labels = np.repeat(y[:, None], permutations + 1, axis=1)
    for idx in groups:
        labels[idx, 1:] = rng.permuted(labels[idx, 1:], axis=0)

    aucs = []
    for test in groups:
        train = np.setdiff1d(np.arange(len(y)), test)
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        if not pairs:
            continue

        # Fit a linear classifier on within-plate expression and outcome
        # deviations. Its direction is a weighted average of training
        # plates' case-minus-control gene means. All genes share a scale.
        features = x[train].copy()
        targets = labels[train].copy()
        for plate in np.unique(plates[train]):
            rows = plates[train] == plate
            features[rows] -= features[rows].mean(axis=0)
            targets[rows] -= targets[rows].mean(axis=0)

        # Equivalent to x[test] @ (features.T @ targets), with fewer
        # operations for many permutations. No test labels enter scores.
        scores = (x[test] @ features.T) @ targets
        ranks = rankdata(scores, axis=0, method="average")
        wins = (ranks * labels[test]).sum(axis=0) - positives * (positives + 1) / 2
        aucs.append(wins / pairs)

    if not aucs:
        raise ValueError("No plate contains both outcomes")
    mean_auc = np.mean(aucs, axis=0)
    p_value = np.mean(mean_auc >= mean_auc[0])
    return float(mean_auc[0]), float(p_value)


if __name__ == "__main__":
    auc, p = evaluate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
    print(f"Mean held-out plate AUC {auc:.6f}, one-sided permutation p={p:.3f}")
