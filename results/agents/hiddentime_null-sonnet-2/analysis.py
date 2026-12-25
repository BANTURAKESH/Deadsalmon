"""Estimate how well the sensors predict `outcome` on operating periods not seen in training.

Usage: python3 analysis.py INPUT.csv OUTPUT.json

The file has no week or run column, but readings fall into tight blocks in sensor space and
the outcome is nearly constant within a block. A random train/test split puts readings from
the same block on both sides, so a model can just recognise the block (AUC near 0.99).
Here the blocks are recovered from the sensors alone (the outcome is never used for this),
and every reading is scored by a model that did not see any reading from its block.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def find_blocks(X):
    """Gaussian clusters with one shared within-cluster covariance; block count chosen by BIC."""
    n = len(X)
    sd = X.std(0)
    Z = (X[:, sd > 0] - X[:, sd > 0].mean(0)) / sd[sd > 0]
    p = Z.shape[1]

    def whitener(residuals):
        ev, V = np.linalg.eigh(LedoitWolf(assume_centered=True).fit(residuals).covariance_)
        return V / np.sqrt(ev), np.log(ev).sum()

    # First guess of within-block noise: differences between each reading and its neighbours.
    sq = (Z ** 2).sum(1)
    dist = sq[:, None] + sq[None] - 2 * Z @ Z.T
    np.fill_diagonal(dist, np.inf)
    nn = np.argsort(dist, axis=1)
    start, logdet = whitener(np.vstack([Z - Z[nn[:, k]] for k in range(3)]) / np.sqrt(2))

    best_bic = n * whitener(Z)[1]  # one block, i.e. no block structure
    best = np.arange(n)

    def evaluate(k):
        nonlocal best_bic, best
        W = start
        for _ in range(3):
            labels = fcluster(linkage(Z @ W, "ward"), k, "maxclust") - 1
            sums = np.zeros((labels.max() + 1, p))
            np.add.at(sums, labels, Z)
            W, ld = whitener(Z - (sums / np.bincount(labels)[:, None])[labels])
        sizes = np.bincount(labels)
        bic = n * ld + len(sizes) * p * np.log(n) - 2 * (sizes * np.log(sizes / n)).sum()
        if bic < best_bic:
            best_bic, best = bic, labels

    top = min(150, n // 4)
    coarse = list(range(5, top + 1, 5))
    for k in coarse:
        evaluate(k)
    if best.max() < n - 1:
        centre = best.max() + 1
        for k in range(max(2, centre - 4), min(top, centre + 4) + 1):
            if k != centre:
                evaluate(k)
    return best


def main(input_path, output_path):
    data = pd.read_csv(input_path).dropna(subset=["outcome"])
    y = data["outcome"].to_numpy().astype(int)
    features = data.drop(columns="outcome")
    X = features.fillna(features.median()).fillna(0).to_numpy(float)

    blocks = find_blocks(X)
    n_blocks = len(np.unique(blocks))
    if n_blocks == len(y):
        print("No block structure found; using stratified 10-fold.")
        splits = StratifiedKFold(10, shuffle=True, random_state=0).split(X, y)
    else:
        print(f"Found {n_blocks} blocks; holding out whole blocks.")
        splits = GroupKFold(min(n_blocks, 50)).split(X, y, blocks)

    score = np.zeros(len(y))
    for train, test in splits:
        model = make_pipeline(StandardScaler(), SVC())
        score[test] = model.fit(X[train], y[train]).decision_function(X[test])

    auc = float(roc_auc_score(y, score))
    print(f"AUC = {auc:.3f}")
    with open(output_path, "w") as f:
        json.dump({"auc": round(auc, 4)}, f)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 analysis.py INPUT.csv OUTPUT.json")
    main(sys.argv[1], sys.argv[2])
