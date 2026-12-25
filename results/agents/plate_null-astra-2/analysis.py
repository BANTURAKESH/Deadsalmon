"""Estimate within-plate discrimination on unseen assay plates."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def evaluate(path, permutations=1999):
    data = pd.read_csv(path)
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=float)
    plates = data["sample_id"].str.split("-").str[0].to_numpy()
    groups = [np.flatnonzero(plates == p) for p in np.unique(plates)]
    if len(groups) < 2:
        raise ValueError("Need at least two plates for validation")

    # Row zero is observed. Shuffle independently within plates to preserve
    # the association between assay batch and progression under the null.
    rng = np.random.default_rng(817)
    labels = np.tile(y, (permutations + 1, 1))
    residual = np.zeros_like(labels)
    for idx in groups:
        labels[1:, idx] = rng.permuted(labels[1:, idx], axis=1)
        residual[:, idx] = labels[:, idx] - y[idx].mean()

    aucs = []
    for test in groups:
        npos = y[test].sum()
        nneg = len(test) - npos
        if not npos or not nneg:
            continue
        train = np.setdiff1d(np.arange(len(y)), test)
        # Linear classifier with weights X_train.T @ residual_train.
        # Centering training labels per plate cancels additive plate shifts.
        # Reassociate the products to score all permutations efficiently.
        scores = residual[:, train] @ (x[train] @ x[test].T)
        ranks = rankdata(scores, axis=1, method="average")
        u = (ranks * labels[:, test]).sum(axis=1) - npos * (npos + 1) / 2
        aucs.append(u / (npos * nneg))
    if not aucs:
        raise ValueError("No plate contains both outcomes")
    estimates = np.mean(aucs, axis=0)
    p = np.mean(estimates >= estimates[0])
    return float(estimates[0]), float(p), np.array(aucs)[:, 0]


if __name__ == "__main__":
    auc, p_value, folds = evaluate(sys.argv[1])
    print("Plate AUCs", folds, "One-sided permutation p", p_value)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
