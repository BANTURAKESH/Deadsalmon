"""Estimate recording AUC with acoustic neighbors excluded as proxy repeats."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import RepeatedKFold
from sklearn.svm import SVC


def evaluate(frame, exclusions=(8,)):
    x = frame.filter(regex=r"^feature_[0-9]+$").to_numpy(dtype=float)
    y = frame["outcome"].to_numpy()
    n = len(y)
    # Use unlabeled ranks for split construction only. Equalize feature scales
    # without letting extreme observations dominate the neighbor search.
    ranks = pd.DataFrame(x).rank().to_numpy()
    distances = cdist(ranks, ranks)
    np.fill_diagonal(distances, np.inf)
    order = distances.argsort(axis=1).argsort(axis=1)
    proximity = np.minimum(order, order.T)
    np.fill_diagonal(proximity, -1)
    splits = RepeatedKFold(n_splits=30, n_repeats=4, random_state=473)
    results = []
    for k in exclusions:
        wins = pairs = 0
        for _, test in splits.split(x):
            # Exclude matches in either direction, including exact duplicates.
            train = np.flatnonzero(proximity[test].min(axis=0) >= k)
            if np.unique(y[train]).size < 2 or np.unique(y[test]).size < 2:
                continue
            # Fit the empirical CDF on training recordings alone.
            reference = np.sort(x[train], axis=0)
            z = np.empty((len(train) + len(test), x.shape[1]))
            for col, (ref, values) in enumerate(zip(reference.T, x[np.r_[train, test]].T)):
                z[:, col] = (ref.searchsorted(values) +
                             ref.searchsorted(values, side="right")) / (2 * len(train))
            model = SVC(C=2, kernel="rbf", class_weight="balanced")
            model.fit(z[:len(train)], y[train])
            scores = model.decision_function(z[len(train):])
            # Compare only predictions from the same fitted model.
            delta = scores[y[test] == 1, None] - scores[y[test] == 0]
            wins += (delta > 0).sum() + 0.5 * (delta == 0).sum()
            pairs += delta.size
        results.append(float(wins / pairs))
    return results


if __name__ == "__main__":
    auc, = evaluate(pd.read_csv(sys.argv[1]))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
