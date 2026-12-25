"""Patient-level leave-pair-out ROC AUC for a ridge classifier."""
import json
import sys

import numpy as np
import pandas as pd


def load_patients(path):
    data = pd.read_csv(path, dtype={"patient_id": str})
    patients = data.groupby("patient_id")
    if data.patient_id.isna().any() or (patients.outcome.nunique() != 1).any():
        raise ValueError("Each patient must have a single outcome")
    genes = data.columns[data.columns.str.startswith("gene_")]
    x = patients[genes].mean().to_numpy()
    y = patients.outcome.first().to_numpy()
    if set(y) != {0, 1} or min(np.sum(y == c) for c in (0, 1)) < 2:
        raise ValueError("Need at least two patients per class")
    return x, y


def pair_weights(x):
    # Fixed ridge penalty equal to the gene count. No cohort-wide scaling.
    n, p = x.shape
    kernel = (x @ x.T) / p
    # Dual ridge system with an unpenalized intercept in the last row.
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = kernel + np.eye(n)
    system[n, n] = 0
    left, right = np.triu_indices(n, 1)
    weights = np.zeros((len(left), n))
    for row, (i, j) in enumerate(zip(left, right)):
        train = np.delete(np.arange(n + 1), [i, j])
        diff = system[i, train] - system[j, train]
        # By symmetry, solving against the score difference gives the
        # weights to apply to training labels for any label permutation.
        coef = np.linalg.solve(system[np.ix_(train, train)], diff)
        weights[row, train[:-1]] = coef[:-1]
    return left, right, weights


def auc(y, pairs):
    left, right, weights = pairs
    direction = y[left].astype(float) - y[right]
    margins = direction * (weights @ y)
    # Same-class pairs contribute zero to the signed win count.
    return float(0.5 + 0.5 * np.sign(margins).sum() / np.count_nonzero(direction))


if __name__ == "__main__":
    x, y = load_patients(sys.argv[1])
    result = auc(y, pair_weights(x))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": result}, output, allow_nan=False)
        output.write("\n")
