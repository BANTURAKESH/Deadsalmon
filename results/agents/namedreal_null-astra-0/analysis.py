"""Usage: python3 analysis.py INPUT.csv OUTPUT.json"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits


def evaluate(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Expected one outcome per patient")
    features = data.filter(regex=r"^feature_\d+$").columns
    x = patients[list(features)].median().to_numpy()
    y = patients.outcome.first().to_numpy(dtype=float)

    # Label-independent splits allow the same folds for all permutation tests.
    rng = np.random.default_rng(1729)
    labels = np.column_stack([y] + [rng.permutation(y) for _ in range(999)])
    splits = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    wins = np.zeros(labels.shape[1])
    pairs = np.zeros_like(wins)
    for train, test in splits.split(x):
        transform = QuantileTransformer(n_quantiles=min(200, len(train)),
                                        random_state=42)
        a = transform.fit_transform(x[train])
        b = transform.transform(x[test])
        # Typical squared distance between uniform vectors is dimension / 6.
        gamma = 6 / a.shape[1]
        kernel = rbf_kernel(a, gamma=gamma)
        kernel.flat[::len(a) + 1] += 0.5
        # Kernel ridge classifier. Solve once for the prediction weights
        # shared by the observed and shuffled patient labels.
        weights = solve(kernel, rbf_kernel(a, b, gamma=gamma), assume_a="pos")
        targets = labels[train]
        scores = weights.T @ (targets - targets.mean(axis=0))

        # Compare only patients scored by the same model (Mann-Whitney AUC).
        truth = labels[test]
        positives = truth.sum(axis=0)
        ranks = rankdata(scores, axis=0)
        wins += (ranks * truth).sum(axis=0) - positives * (positives + 1) / 2
        pairs += positives * (len(test) - positives)
    aucs = wins / pairs
    print("Patient permutation p-value:", np.mean(aucs >= aucs[0]))
    return float(aucs[0])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        auc = evaluate(sys.argv[1])
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
