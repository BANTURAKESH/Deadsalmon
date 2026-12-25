"""Estimate within-plate discrimination on unseen assay plates."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold


def evaluate(data):
    x = data.filter(regex=r"^gene_[0-9]+$").to_numpy(dtype=float)
    y = data.outcome.to_numpy(dtype=int)
    plates = data.sample_id.str.rsplit("-", n=1).str[0].to_numpy()
    groups = np.unique(plates)
    rng = np.random.default_rng(42)
    if len(groups) > 1:
        folds = LeaveOneGroupOut().split(x, y, plates)
        # Column zero is observed. Preserve plate prevalence in 999 null runs.
        labels = np.tile(y[:, None], (1, 1000))
        for group in groups:
            idx = plates == group
            labels[idx, 1:] = rng.permuted(labels[idx, 1:], axis=0)
    else:
        # A single plate permits only a same-batch estimate.
        k = min(5, np.bincount(y, minlength=2).min())
        folds = StratifiedKFold(k, shuffle=True, random_state=42).split(x, y)
        labels = y[:, None]

    results = []
    weights = []
    for train, test in folds:
        positives = y[test].sum()
        pairs = positives * (len(test) - positives)
        if not pairs:
            continue

        # Removing training plate means fits an unpenalized intercept per plate.
        features = x[train].copy()
        targets = labels[train].astype(float)
        for group in np.unique(plates[train]):
            mask = plates[train] == group
            features[mask] -= features[mask].mean(axis=0)
            targets[mask] -= targets[mask].mean(axis=0)

        # Dual ridge classifier with penalty equal to mean squared sample norm.
        # The same linear map refits all shuffled labels.
        gram = features @ features.T
        penalty = max(gram.diagonal().mean(), 1e-10)
        mapping = np.linalg.solve(gram + penalty * np.eye(len(train)),
                                  features @ x[test].T).T
        scores = mapping @ targets
        # A constant intercept cannot affect ranks within the held-out plate.
        ranks = rankdata(scores, axis=0)
        wins = (ranks * labels[test]).sum(axis=0) - positives * (positives + 1) / 2
        results.append(wins / pairs)
        weights.append(pairs)

    if not results:
        raise ValueError("Within-plate AUC requires both outcomes on a plate.")
    aucs = np.average(results, axis=0, weights=weights)
    print("Fold AUCs", [float(row[0]) for row in results])
    if len(aucs) > 1:
        print("One-sided permutation p", np.mean(aucs >= aucs[0] - 1e-12))
    return float(aucs[0])


if __name__ == "__main__":
    auc = evaluate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
        output.write("\n")
