"""Estimate discrimination between new patients assayed on the same plate."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def evaluate(data, permutations=1999):
    x = data.filter(regex=r"^gene_\d+$").to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=float)
    plates = data["sample_id"].str.rsplit("-", n=1).str[0].to_numpy()
    groups = [np.flatnonzero(plates == p) for p in np.unique(plates)]
    if len(groups) < 2:
        raise ValueError("Plate validation requires at least two plates")

    # Column zero is observed. Shuffle only within plates to preserve
    # the relationship between plate and progression in every null fit.
    rng = np.random.default_rng(42)
    labels = np.empty((len(y), permutations + 1))
    residuals = np.empty_like(labels)
    for idx in groups:
        labels[idx, 0] = y[idx]
        labels[idx, 1:] = rng.permuted(
            np.tile(y[idx, None], (1, permutations)), axis=0
        )
        residuals[idx] = labels[idx] - y[idx].mean()

    # Linear nearest-centroid direction after removing training plate
    # means. Since residuals sum to zero per plate, X.T @ residuals
    # automatically cancels each plate's gene offsets.
    gram = x @ x.T
    wins = np.zeros(permutations + 1)
    pairs = 0
    for test in groups:
        positives = int(y[test].sum())
        negatives = len(test) - positives
        if not positives or not negatives:
            continue
        train = np.flatnonzero(plates != plates[test[0]])
        scores = gram[np.ix_(test, train)] @ residuals[train]
        # Rank only within held-out plates, weighting each comparable
        # positive-negative pair equally and giving ties half credit.
        ranks = rankdata(scores, axis=0)
        wins += (ranks * labels[test]).sum(axis=0) - positives * (positives + 1) / 2
        pairs += positives * negatives
    if not pairs:
        raise ValueError("No within-plate outcome comparisons available")
    return float(wins[0] / pairs), float(np.mean(wins >= wins[0]))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    auc, p_value = evaluate(pd.read_csv(source))
    print(f"Within-plate permutation p = {p_value:.4f}")
    with open(destination, "w", encoding="utf-8") as output:
        json.dump({"auc": auc}, output)
        output.write("\n")
