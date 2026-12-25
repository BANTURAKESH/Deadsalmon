"""Patient-level leave-pair-out AUC for a linear ridge classifier."""
import json
import sys

import numpy as np
import pandas as pd


def load(path):
    data = pd.read_csv(path)
    patients = data.groupby("patient_id")
    if not patients.outcome.nunique().eq(1).all():
        raise ValueError("Expected one diagnosis per patient")
    genes = data.filter(regex=r"^gene_").columns
    return patients[genes].mean().to_numpy(), patients.outcome.first().to_numpy()


def evaluate(x, labels):
    # Dual ridge system with unpenalized intercept and fixed regularization.
    n, p = x.shape
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = x @ x.T / p + 0.1 * np.eye(n)
    system[n, n] = 0
    q = np.linalg.inv(system)[:n, :n]

    # For held-out pair H, block elimination gives test residuals
    # inv(q[H,H]) @ (q @ y)[H], exactly as refitting without both patients.
    i, j = np.triu_indices(n, 1)
    a, b, c = q[i, i], q[i, j], q[j, j]
    det = a * c - b * b
    alpha = q @ labels
    diff = labels[i] - labels[j]
    predicted_diff = diff - ((c + b) * alpha[i] - (a + b) * alpha[j]) / det
    wins = np.sign(diff * predicted_diff)
    return 0.5 + 0.5 * wins.sum() / np.count_nonzero(diff)


if __name__ == "__main__":
    features, outcome = load(sys.argv[1])
    auc = evaluate(features, outcome)
    with open(sys.argv[2], "w") as output:
        json.dump({"auc": float(auc)}, output)
