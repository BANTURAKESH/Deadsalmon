"""Estimate discrimination within an unseen expression group."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


def evaluate(x, y):
    # Use expression alone to define validation blocks. The four clear
    # groups in the study occupy three principal directions.
    centered = x - x.mean(axis=0)
    _, vectors = np.linalg.eigh(centered @ centered.T)
    groups = KMeans(4, n_init=20, random_state=42).fit_predict(vectors[:, -3:])
    blocks = [np.flatnonzero(groups == i) for i in np.unique(groups)]

    # Column zero is observed. Refit under permutations that preserve
    # progression prevalence in each group.
    rng = np.random.default_rng(124)
    labels = np.tile(y[:, None], (1, 1001))
    residual = x.copy()
    for idx in blocks:
        labels[idx, 1:] = rng.permuted(labels[idx, 1:], axis=0)
        residual[idx] -= x[idx].mean(axis=0)

    aucs = []
    for test in blocks:
        cases = y[test].sum()
        controls = len(test) - cases
        if not cases or not controls:
            continue
        train = np.setdiff1d(np.arange(len(y)), test)
        # Linear classifier weighted by within-group gene/outcome
        # covariance. Only training groups contribute to the weights.
        # Multiply in kernel order to fit all permutations efficiently.
        scores = (x[test] @ residual[train].T) @ labels[train]
        ranks = rankdata(scores, axis=0)
        wins = (ranks * labels[test]).sum(axis=0) - cases * (cases + 1) / 2
        aucs.append(wins / (cases * controls))

    if not aucs:
        raise ValueError("No group contains both outcomes")
    means = np.mean(aucs, axis=0)
    return float(means[0]), float(np.mean(means >= means[0]))


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    genes = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    with threadpool_limits(limits=1):
        auc, p = evaluate(genes, data["outcome"].to_numpy(dtype=float))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
    print(f"Within-group permutation p = {p:.3f}")
