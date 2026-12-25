"""Estimate discrimination on patients from an unseen assay plate."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def evaluate(filename, permutations=0):
    data = pd.read_csv(filename)
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=float)
    plates = data.sample_id.str.split("-").str[0]
    groups = list(data.groupby(plates).indices.values())
    rng = np.random.default_rng(3201)

    # Column zero holds observed outcomes. Optional null draws preserve
    # each plate prevalence and repeat the entire fitting procedure.
    labels = np.tile(y[:, None], (1, permutations + 1))
    for idx in groups:
        if permutations:
            labels[idx, 1:] = rng.permuted(labels[idx, 1:], axis=0)

    results = []
    for test in groups:
        if np.unique(y[test]).size < 2:
            continue
        weights = np.zeros((x.shape[1], labels.shape[1]))
        for train in groups:
            if train is test:
                continue
            # Linear classifier using within-plate gene/outcome covariance.
            centered = x[train] - x[train].mean(axis=0)
            weights += centered.T @ (labels[train] - labels[train].mean(axis=0))

        # Compare patients only within the held-out plate.
        ranks = rankdata(x[test] @ weights, axis=0)
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        results.append(((ranks * labels[test]).sum(axis=0)
                        - positives * (positives + 1) / 2) / pairs)
    if not results or len(groups) < 2:
        raise ValueError("Need multiple plates and at least one mixed-outcome plate")
    return np.mean(results, axis=0)


if __name__ == "__main__":
    auc = evaluate(sys.argv[1])[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output, allow_nan=False)
        output.write("\n")
