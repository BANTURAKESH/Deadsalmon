"""Estimate patient-level AUC by leaving out each case-control pair."""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if patients.outcome.nunique().ne(1).any():
        raise ValueError("Inconsistent diagnosis within patient")
    genes = data.filter(regex=r"^gene_\d+$").columns
    return patients[genes].mean().to_numpy(), patients.outcome.first().to_numpy()


def ridge_matrix(x):
    # Linear ridge classifier with an unpenalized intercept. Fixed penalty
    # of one per gene on the supplied log2 scale.
    gram = x @ x.T / x.shape[1]
    inv = np.linalg.inv(gram + np.eye(len(x)))
    sums = inv.sum(axis=1)
    return inv - np.outer(sums, sums) / sums.sum()


def pair_auc(matrix, y):
    # For held-out indices S the exact deleted residuals are
    # solve(matrix[S,S], (matrix @ y)[S]) by block elimination.
    # Expand the 2x2 solve to evaluate all pairs without refitting.
    i = np.flatnonzero(y == 1)[:, None]
    j = np.flatnonzero(y == 0)
    a = matrix[i, i]
    b = matrix[i, j]
    c = matrix[j, j]
    residual = matrix @ y
    difference = 1 - ((c + b) * residual[i] - (a + b) * residual[j]) / (a*c - b*b)
    return float(np.mean(np.where(abs(difference) < 1e-12, 0.5, difference > 0)))


def permutation_p(matrix, y, observed, draws=9999):
    rng = np.random.default_rng(42)
    hits = sum(pair_auc(matrix, rng.permutation(y)) >= observed for _ in range(draws))
    return (hits + 1) / (draws + 1)


if __name__ == "__main__":
    x, y = load(sys.argv[1])
    matrix = ridge_matrix(x)
    auc = pair_auc(matrix, y)
    print("Patient permutation p =", permutation_p(matrix, y, auc))
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": auc}, output, allow_nan=False)
