"""Estimate within-plate discrimination on unseen assay plates."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def evaluate(data, permutations=0):
    x = data.filter(regex=r"^gene_").to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=float)
    plates = data.sample_id.str.rsplit("-", n=1).str[0]
    groups = list(data.groupby(plates).indices.values())
    rng = np.random.default_rng(702)
    labels = np.tile(y, (permutations + 1, 1))
    for idx in groups:
        labels[1:, idx] = rng.permuted(labels[1:, idx], axis=1)

    concordant = np.zeros(len(labels))
    pairs = 0
    for test in groups:
        positives = int(y[test].sum())
        count = positives * (len(test) - positives)
        if not count:
            continue
        train = np.setdiff1d(np.arange(len(y)), test)
        # Remove training plate offsets. A test plate offset shifts
        # all linear scores equally and does not affect their ranks.
        residuals = x[train].copy()
        for plate in plates.iloc[train].unique():
            mask = plates.to_numpy()[train] == plate
            residuals[mask] -= residuals[mask].mean(axis=0)
        scale = residuals.std(axis=0)
        scale[scale == 0] = 1
        # Standardized centroid difference up to a positive constant.
        # Factor the product to reuse similarities across permutations.
        similarity = (residuals / scale) @ (x[test] / scale).T
        scores = labels[:, train] @ similarity
        ranks = rankdata(scores, axis=1)
        concordant += (ranks * labels[:, test]).sum(axis=1) - positives * (positives + 1) / 2
        pairs += count
    if not pairs or len(groups) < 2:
        raise ValueError("Need multiple plates and at least one mixed-outcome plate")
    return concordant / pairs


if __name__ == "__main__":
    auc = evaluate(pd.read_csv(sys.argv[1]))[0]
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output)
